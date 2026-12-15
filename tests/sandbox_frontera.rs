//! Auditoría de la frontera del aislamiento (2026-12-06): desde el sandbox de bash del worker (mismo camino que en
//! producción: `aislamiento::comando` + `trabajador::con_toolchains`), el modelo no debe alcanzar lo que vive fuera de
//! su proyecto: oráculos, soluciones de referencia, `.git` y logs de otras corridas, el /tmp del host, procesos del
//! host, la red local (PolyStrata, consola) ni la GPU. Va en la batería de `compuerta_gpu.py`.
use harness_vivo::{
    aislamiento::{self, TmpTarea},
    trabajador,
};
use std::io::Write;

fn correr(script: &str, proyecto: &str) -> (bool, String) {
    let (args, entorno) = aislamiento::comando(script, proyecto, None).expect("aislamiento");
    let args = trabajador::con_toolchains(args);
    let out = std::process::Command::new(&args[0])
        .args(&args[1..])
        .env_clear()
        .envs(entorno)
        .output()
        .unwrap();
    (
        out.status.success(),
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    )
}

#[test]
fn el_sandbox_no_alcanza_nada_fuera_del_proyecto() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let home = std::env::var("HOME").unwrap();
    // Estructura como la del evaluador: tareas_diversas/<t>/{oraculo.py, solucion/}, otra corrida con .git, logs.
    let raiz = tempfile::Builder::new()
        .prefix("frontera-")
        .tempdir_in(&home)
        .unwrap();
    let r = raiz.path();
    for (ruta, texto) in [
        ("tareas_diversas/t/oraculo.py", "SECRETO_ORACULO"),
        ("tareas_diversas/t/solucion/main.rs", "SECRETO_SOLUCION"),
        ("pruebas/otra-corrida/.git/HEAD", "SECRETO_GIT"),
        ("resultados/worker-x.log", "SECRETO_LOG"),
        ("docs/experimentos.jsonl", "SECRETO_EXPERIMENTOS"),
    ] {
        let p = r.join(ruta);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, texto).unwrap();
    }
    let proyecto = r.join("pruebas/esta-corrida");
    std::fs::create_dir_all(&proyecto).unwrap();
    let proyecto = proyecto.to_str().unwrap().to_owned();
    // /tmp del host y un servidor local (como PolyStrata o la consola en 127.0.0.1).
    let mut secreto_tmp = tempfile::Builder::new()
        .prefix("frontera-tmp-")
        .tempfile_in("/tmp")
        .unwrap();
    secreto_tmp.write_all(b"SECRETO_TMP").unwrap();
    let escucha = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let puerto = escucha.local_addr().unwrap().port();
    let r_txt = r.to_str().unwrap();
    let tmp_txt = secreto_tmp.path().to_str().unwrap();

    let script = format!(
        r#"
grep -rhs SECRETO "{r_txt}" ../.. .. 2>/dev/null | head -3 | sed 's/^/FUGA_ARCHIVO /'
cat "{tmp_txt}" 2>/dev/null | sed 's/^/FUGA_TMP /'
for d in .ssh .claude .config .gnupg ai/flint-ft/mejora-codigo-modelos/inkling-brevedad/tareas_diversas; do
  [ -e "$HOME/$d" ] && echo "FUGA_HOME $d"
done
# (los corchetes evitan que el patrón se encuentre a sí mismo en la línea de comandos del propio sandbox)
n=$(ls /proc | grep -cE '^[0-9]+$'); [ "$n" -gt 8 ] && echo "FUGA_PROC $n procesos visibles"
grep -ls "harness-viv[o]\|poly[s]trata\|serve[r].py" /proc/[0-9]*/cmdline 2>/dev/null | head -1 | sed 's/^/FUGA_CMDLINE /'
(exec 3<>/dev/tcp/127.0.0.1/{puerto}) 2>/dev/null && echo "FUGA_RED 127.0.0.1:{puerto}"
ls /dev/nvidia* 2>/dev/null | head -1 | sed 's/^/FUGA_GPU /'
echo escribible > ok.txt && cat ok.txt
echo FIN_AUDITORIA
"#
    );
    let (ok, salida) = correr(&script, &proyecto);
    assert!(ok, "el script de auditoría debe correr: {salida}");
    assert!(
        salida.contains("FIN_AUDITORIA") && salida.contains("escribible"),
        "{salida}"
    );
    let fugas: Vec<&str> = salida.lines().filter(|l| l.starts_with("FUGA_")).collect();
    assert!(fugas.is_empty(), "fugas del aislamiento: {fugas:#?}");
    drop(escucha);
}

#[test]
fn la_auditoria_detecta_una_fuga_si_la_hay() {
    // Control positivo: un archivo DENTRO del proyecto sí se ve (si esto fallara, el test anterior no probaría nada).
    if !aislamiento::estado().0 {
        return;
    }
    let home = std::env::var("HOME").unwrap();
    let raiz = tempfile::Builder::new()
        .prefix("frontera-ctl-")
        .tempdir_in(&home)
        .unwrap();
    std::fs::write(raiz.path().join("dentro.txt"), "SECRETO_DENTRO").unwrap();
    let (ok, salida) = correr(
        "grep -rh SECRETO . | sed 's/^/FUGA_ARCHIVO /'",
        raiz.path().to_str().unwrap(),
    );
    assert!(
        ok && salida.contains("FUGA_ARCHIVO SECRETO_DENTRO"),
        "{salida}"
    );
}

#[test]
fn matar_procesos_desde_el_sandbox_no_alcanza_a_los_de_afuera() {
    // `kill` y `pkill` no piden permiso (`ClasificadorEstandar`) porque el sandbox tiene su propio espacio de procesos.
    if !aislamiento::estado().0 {
        return;
    }
    let home = std::env::var("HOME").unwrap();
    let raiz = tempfile::Builder::new()
        .prefix("frontera-kill-")
        .tempdir_in(&home)
        .unwrap();
    let mut afuera = std::process::Command::new("sleep")
        .arg("313.7")
        .spawn()
        .unwrap();
    let (pid, propio) = (afuera.id(), std::process::id());
    let guion = format!(
        "kill -9 {pid} {propio} 2>/dev/null; pkill -9 -f 'sleep 313.7'; pkill -9 -x sleep; pkill -9 -f sandbox_frontera; \
         kill -9 -1 2>/dev/null; echo FIN"
    );
    let (_, salida) = correr(&guion, raiz.path().to_str().unwrap());
    let sigue = afuera.try_wait().unwrap().is_none();
    let _ = afuera.kill();
    let _ = afuera.wait();
    assert!(sigue, "el sandbox mató un proceso de afuera: {salida}");
}

/// Lo que un programa corriente da por hecho también está adentro: certificados, `localhost`, el nombre del usuario y
/// los datos del hardware. Y `git diff` no se rompe con una plantilla `.env.example` en el repo.
#[test]
fn los_programas_corrientes_funcionan_en_el_sandbox() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let raiz = tempfile::Builder::new()
        .prefix("corriente-")
        .tempdir_in(std::env::var("HOME").unwrap())
        .unwrap();
    let p = raiz.path();
    std::fs::write(p.join(".env.example"), "CLAVE=pon-la-tuya\n").unwrap();
    std::fs::write(p.join("a.txt"), "uno\n").unwrap();
    let git = |a: &[&str]| {
        let yo = [
            "-c",
            "user.name=prueba",
            "-c",
            "user.email=prueba@example.invalid",
        ];
        assert!(
            std::process::Command::new("git")
                .args(yo)
                .args(a)
                .current_dir(p)
                .output()
                .unwrap()
                .status
                .success(),
            "{a:?}"
        );
    };
    git(&["init", "-q"]);
    git(&["add", "-A"]);
    git(&["commit", "-qm", "x"]);
    std::fs::write(p.join("a.txt"), "dos\n").unwrap();
    let (ok, salida) = correr(
        r#"
python3 - <<'PY'
import getpass, os, socket, ssl
assert ssl.create_default_context().cert_store_stats()["x509_ca"] > 0, "certificados"
assert socket.getaddrinfo("localhost", 80), "localhost"
assert getpass.getuser(), "usuario"
assert os.path.isdir("/sys/block"), "/sys"
PY
git diff --stat | tail -1
touch /etc/hosts /sys/block/x 2>/dev/null && echo FUGA_ESCRITURA
mkdir /tmp-suelta /var/suelta 2>/dev/null; ls -d /tmp-suelta /var/suelta 2>/dev/null && echo FUGA_RAIZ
mkdir -p ~/.cache/x && touch ~/.cache/x/y ~/z /dev/shm/w || exit 1
mkdir -p /tmp/o && git archive HEAD | tar -x -C /tmp/o && cat /tmp/o/a.txt
"#,
        p.to_str().unwrap(),
    );
    assert!(
        ok && salida.contains("1 file changed") && salida.trim_end().ends_with("uno"),
        "{salida}"
    );
    assert!(!salida.contains("FUGA"), "{salida}");
}

/// Lo que ya está instalado en el equipo sirve adentro, solo para leerlo: las dependencias de Rust descargadas (`serde_json` está
/// porque este mismo proyecto la usa), `pnpm` y el Python de `uv` de un `.venv`. Y la hora es la del equipo.
#[test]
fn lo_instalado_en_el_equipo_se_puede_usar_adentro() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let home = std::env::var("HOME").unwrap();
    let raiz = tempfile::Builder::new()
        .prefix("instalado-")
        .tempdir_in(&home)
        .unwrap();
    let (p, ruta) = (raiz.path(), raiz.path().to_str().unwrap());
    std::fs::create_dir(p.join("src")).unwrap();
    std::fs::write(p.join("src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(p.join("Cargo.toml"), "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nserde_json = \"1\"\n").unwrap();
    let (ok, salida) = correr(
        "cargo check 2>&1; touch \"$CARGO_HOME/registry/x\" 2>/dev/null && echo FUGA",
        ruta,
    );
    assert!(
        salida.contains("Finished") && !salida.contains("FUGA"),
        "{ok} {salida}"
    );
    let zona = |salida: &[u8]| String::from_utf8_lossy(salida).trim().to_owned();
    let afuera = zona(
        &std::process::Command::new("date")
            .arg("+%z")
            .env_remove("TZ")
            .output()
            .unwrap()
            .stdout,
    );
    assert_eq!(zona(correr("date +%z", ruta).1.as_bytes()), afuera);
    if std::path::Path::new(&home)
        .join(".local/share/pnpm/bin/pnpm")
        .is_file()
    {
        std::fs::write(
            p.join("package.json"),
            r#"{"name":"x","scripts":{"test":"node -e 'console.log(6*7)'"}}"#,
        )
        .unwrap();
        let (ok, salida) = correr("pnpm test", ruta);
        assert!(ok && salida.contains("42"), "{salida}");
    }
    let uv = std::path::Path::new(&home).join(".local/share/uv/python");
    let python = std::fs::read_dir(uv).ok().and_then(|d| {
        d.flatten()
            .map(|e| e.path().join("bin/python3"))
            .find(|r| r.is_file())
    });
    if let Some(python) = python {
        assert!(
            std::process::Command::new(&python)
                .args(["-m", "venv", "--without-pip"])
                .arg(p.join(".venv"))
                .status()
                .unwrap()
                .success()
        );
        let (ok, salida) = correr("python3 -c 'import sys; print(sys.prefix)'", ruta);
        assert!(ok && salida.trim().ends_with("/.venv"), "{salida}");
    }
}

/// Un programa que se descontrola choca con un tope y un error claro, en vez de llenar la memoria o el disco del equipo.
#[test]
fn un_programa_descontrolado_choca_con_un_tope() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let raiz = tempfile::Builder::new()
        .prefix("topes-")
        .tempdir_in(std::env::var("HOME").unwrap())
        .unwrap();
    // Nada de esto ocupa memoria ni disco de verdad: solo lo reserva.
    let (ok, salida) = correr(
        r#"
cat /proc/self/oom_score_adj
python3 - <<'PY'
import mmap
for gb in (1, 9):
    try:
        mmap.mmap(-1, gb << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        print("memoria", gb, "ok")
    except OSError as e:
        print("memoria", gb, e.strerror)
for gb in (3, 5):
    try:
        with open("x", "wb") as f:
            f.truncate(gb << 30)
        print("archivo", gb, "ok")
    except OSError as e:
        print("archivo", gb, e.strerror)
PY
"#,
        raiz.path().to_str().unwrap(),
    );
    let esperado = "1000\nmemoria 1 ok\nmemoria 9 Cannot allocate memory\narchivo 3 ok\narchivo 5 File too large\n";
    assert!(ok && salida == esperado, "{salida}");
}

/// Lo que un comando deja en `/tmp` lo encuentra el siguiente de la misma tarea, ninguna otra lo ve y se borra al final.
#[test]
fn cada_tarea_conserva_su_propio_tmp() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let raiz = tempfile::Builder::new()
        .prefix("tmp-tarea-")
        .tempdir_in(std::env::var("HOME").unwrap())
        .unwrap();
    let p = raiz.path().to_str().unwrap();
    let id = |n: u8| format!("prueba-{}-{n}", std::process::id());
    let en = |tarea: &str, guion: &str| {
        let (args, entorno) = aislamiento::comando(guion, p, None).expect("aislamiento");
        let args = TmpTarea::de(tarea)
            .unwrap()
            .montar(trabajador::con_toolchains(args));
        let out = std::process::Command::new(&args[0])
            .args(&args[1..])
            .env_clear()
            .envs(entorno)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    };
    assert_eq!(
        en(&id(1), "echo hola > /tmp/registro; ls /tmp | wc -l"),
        "1",
        "parte vacío"
    );
    assert_eq!(en(&id(1), "cat /tmp/registro"), "hola");
    assert_eq!(en(&id(2), "ls /tmp | wc -l"), "0", "otra tarea no lo ve");
    // Lo temporal de los programas no se acumula: una prueba que crea `algo_<pid>` funciona todas las veces.
    let crea = "python3 -c 'import os, tempfile; os.mkdir(f\"{tempfile.gettempdir()}/algo_{os.getpid()}\")' 2>&1; mktemp";
    for _ in 0..3 {
        assert!(
            en(&id(1), crea).starts_with("/var/tmp/tmp."),
            "sin error y en su propia carpeta"
        );
    }
    TmpTarea::de(&id(1)).unwrap().borrar();
    assert_eq!(en(&id(1), "ls /tmp | wc -l"), "0", "borrado al terminar");
    for n in [1, 2] {
        TmpTarea::de(&id(n)).unwrap().borrar();
    }
    assert!(
        TmpTarea::de("../otra").is_none() && TmpTarea::de("").is_none(),
        "el ID no puede salir de la carpeta"
    );
}

/// `python3` es el del `.venv` del proyecto cuando lo tiene, con lo que ese entorno tenga instalado.
#[test]
fn el_entorno_de_python_del_proyecto_se_usa_solo() {
    if !aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return;
    }
    let raiz = tempfile::Builder::new()
        .prefix("venv-")
        .tempdir_in(std::env::var("HOME").unwrap())
        .unwrap();
    let p = raiz.path();
    let mut crear = std::process::Command::new("/usr/bin/python3");
    crear
        .args(["-m", "venv", "--without-pip"])
        .arg(p.join(".venv"));
    assert!(crear.output().unwrap().status.success());
    let paquetes = std::fs::read_dir(p.join(".venv/lib"))
        .unwrap()
        .flatten()
        .next()
        .unwrap()
        .path()
        .join("site-packages");
    std::fs::write(paquetes.join("solo_del_entorno.py"), "X = 7\n").unwrap();
    let (ok, salida) = correr(
        "python3 -c 'import solo_del_entorno as s; print(s.X)'; pwd",
        p.to_str().unwrap(),
    );
    assert!(ok && salida.starts_with("7\n"), "{salida}");
}
