//! Errores de herramientas que eran del harness y no del modelo (2026-12-12). Cada prueba repite, con el trabajador y el
//! sandbox reales, un caso medido en las trazas.
use anyhow::Result;
use harness_vivo::{
    aislamiento,
    contexto::Politica,
    motor::{ConversacionNativa, FabricaMotores, Futuro, Motor, RespuestaAcotada, Solicitud},
    oop::CapacidadesMotor,
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Clone, Default)]
struct Guion {
    llamadas: Arc<Mutex<std::collections::VecDeque<Value>>>,
}

impl FabricaMotores for Guion {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for Guion {
    fn capacidades(&self) -> CapacidadesMotor {
        CapacidadesMotor {
            herramientas_nativas: true,
            ventana_tokens: Some(32_768),
            ..Default::default()
        }
    }
    fn responder<'a>(&'a self, _: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            let v = self.llamadas.lock().unwrap().pop_front();
            Ok(v.expect("falta una llamada en el guion").to_string())
        })
    }
    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _: Option<u32>,
        _: &'a ConversacionNativa,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move { Ok(RespuestaAcotada::from(self.responder(s).await?)) })
    }
}

struct Banco {
    _dir: tempfile::TempDir,
    proyecto: PathBuf,
    db: Almacen,
    sesion: String,
    guion: Guion,
}

impl Banco {
    /// El proyecto va dentro de home, que es lo que exige el aislamiento para ejecutar `bash`.
    fn nuevo() -> Result<Self> {
        let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR"))?;
        let proyecto = dir.path().join("proyecto");
        for (ruta, texto) in [
            ("a.txt", "hola\n"),
            ("src/main.rs", "fn main() {}\n"),
            ("src/red/http.rs", "// http\n"),
            ("target/release/basura.rlib", ""),
        ] {
            let p = proyecto.join(ruta);
            std::fs::create_dir_all(p.parent().unwrap())?;
            std::fs::write(p, texto)?;
        }
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        // Motor con herramientas nativas (nadie se conecta: responde el guion).
        let motor = MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "prueba".into(),
        };
        db.crear_raiz("raiz", &proyecto, motor, 32_768, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        Ok(Self {
            _dir: dir,
            proyecto,
            db,
            sesion,
            guion: Guion::default(),
        })
    }

    /// Ejecuta las llamadas en una tarea y devuelve, por cada una, si falló y lo que leyó el modelo.
    async fn correr(&mut self, llamadas: &[(&str, Value)]) -> Result<Vec<(bool, String)>> {
        self.guion.llamadas.lock().unwrap().extend(
            llamadas
                .iter()
                .map(|(n, a)| json!({"accion": "herramienta", "nombre": n, "argumentos": a})),
        );
        let objetivo = "Revisa el proyecto";
        let tarea = self
            .db
            .encolar(&self.sesion, objetivo, 40, 3, ahora(), ahora() + 3600)?
            .id;
        let w = Trabajador::nuevo(
            Arc::new(self.guion.clone()),
            Politica::nueva(None, 100)?,
            Duration::from_secs(60),
        )?;
        for _ in llamadas {
            w.procesar_uno(&mut self.db).await?;
        }
        let mut pasos = self.db.recientes_tarea(&tarea, "herramienta", 40)?;
        pasos.extend(self.db.recientes_tarea(&tarea, "fallo_herramienta", 40)?);
        pasos.sort_by_key(|e| e.id);
        pasos
            .iter()
            .map(|e| {
                let v: Value = serde_json::from_str(&e.contenido)?;
                let fallo = e.tipo == "fallo_herramienta";
                let texto = v[if fallo { "error" } else { "salida" }]
                    .as_str()
                    .unwrap_or_default();
                Ok((fallo, texto.to_owned()))
            })
            .collect()
    }
}

fn bash(comando: &str) -> (&'static str, Value) {
    ("bash", json!({ "comando": comando }))
}

fn sin_sandbox() -> bool {
    let (ok, motivo) = aislamiento::estado();
    if !ok {
        eprintln!("sin bubblewrap, se omite: {motivo}");
    }
    !ok
}

#[tokio::test]
async fn pkill_no_mata_la_terminal_que_lo_corre() -> Result<()> {
    if sin_sandbox() {
        return Ok(());
    }
    let r = Banco::nuevo()?
        .correr(&[
            bash("pkill -f 'release/kvlite' 2>/dev/null; sleep 0.2; echo SIGUE"),
            // Y sigue cerrando lo que sí debe cerrar.
            bash("sleep 47 & sleep 0.2; pkill -f 'sleep 47'; sleep 0.2; jobs -r | wc -l; echo FIN"),
        ])
        .await?;
    assert_eq!(r[0], (false, "SIGUE\n".into()));
    assert!(!r[1].0 && r[1].1.contains("0\nFIN"), "{:?}", r[1]);
    Ok(())
}

/// Caso real de kvlite (3 de 6 corridas): `cat <&3` espera que el servidor cierre la conexión. Antes se perdían 120 s y
/// todo lo ya escrito, así que el modelo no sabía qué petición se quedó pegada.
#[tokio::test]
async fn un_comando_colgado_vuelve_pronto_y_con_lo_que_alcanzo_a_escribir() -> Result<()> {
    if sin_sandbox() {
        return Ok(());
    }
    let servidor = "import socket,time\ns=socket.create_server(('127.0.0.1',7899))\nc,_=s.accept()\n\
                    c.sendall(b'HTTP/1.1 200 OK\\r\\n\\r\\n')\ntime.sleep(300)";
    let guion = format!(
        "python3 -c \"{servidor}\" & sleep 0.7\necho PRIMERA\nexec 3<>/dev/tcp/127.0.0.1/7899\ncat <&3\necho NUNCA"
    );
    let inicio = std::time::Instant::now();
    let r = Banco::nuevo()?.correr(&[bash(&guion)]).await?;
    let (fallo, texto) = &r[0];
    assert!(
        *fallo && texto.starts_with("proceso detenido por estar quieto 20 s"),
        "{texto}"
    );
    assert!(
        texto.contains("PRIMERA\nHTTP/1.1 200 OK") && !texto.contains("NUNCA"),
        "{texto}"
    );
    assert!(
        texto.contains("[harness] Lo detuve porque no escribía ni usaba CPU"),
        "{texto}"
    );
    assert!(
        inicio.elapsed() < Duration::from_secs(40),
        "{:?}",
        inicio.elapsed()
    );
    Ok(())
}

#[test]
fn fuera_de_home_el_fallo_dice_que_ningun_comando_servira() {
    let fallo = aislamiento::comando("ls", "/tmp", Some((true, String::new())))
        .unwrap_err()
        .1;
    assert!(
        fallo.starts_with("Ningún comando de bash puede correr en esta tarea: "),
        "{fallo}"
    );
    assert!(fallo.contains("Otro comando dará lo mismo"), "{fallo}");
}

#[tokio::test]
async fn el_comando_se_comporta_igual_que_con_bash_c() -> Result<()> {
    if sin_sandbox() {
        return Ok(());
    }
    let r = Banco::nuevo()?
        .correr(&[
            bash("echo \"comillas 'simples' y \\\"dobles\\\" $((1+1))\"\ncat <<'E'\n$HOME `x`\nE"),
            bash("echo uno\nnoexiste_xyz\nexit 5"),
            bash("env | grep -c HARNESS_COMANDO || true; echo \"${HARNESS_COMANDO:-vacia}\""),
            bash("python3 - <<'E'\nimport sys\nprint(len(sys.stdin.read()))\nE"),
        ])
        .await?;
    assert_eq!(
        r[0],
        (
            false,
            "comillas 'simples' y \"dobles\" 2\n$HOME `x`\n".into()
        )
    );
    assert!(
        r[1].0
            && r[1].1.starts_with("exit status: 5.\nstdout:\nuno\n")
            && r[1].1.contains("line 2: noexiste_xyz: command not found"),
        "{:?}",
        r[1]
    );
    assert_eq!(r[2], (false, "0\nvacia\n".into()));
    assert_eq!(r[3], (false, "0\n".into()));
    Ok(())
}

#[tokio::test]
async fn listar_acepta_patrones_con_carpetas_sin_salir_del_proyecto() -> Result<()> {
    let mut b = Banco::nuevo()?;
    let afuera = b._dir.path().join("afuera");
    std::fs::create_dir_all(&afuera)?;
    std::fs::write(afuera.join("secreto.txt"), "x")?;
    std::os::unix::fs::symlink(&afuera, b.proyecto.join("enlace"))?;
    let r = b
        .correr(&[
            ("listar", json!({"ruta": ".", "patron": "**/*"})),
            ("listar", json!({"ruta": "", "patron": "src/**/*.rs"})),
            ("listar", json!({"ruta": "target", "patron": "**/*.rlib"})),
            ("listar", json!({"patron": "*/*.txt"})),
            ("listar", json!({"ruta": "src", "patron": "../*"})),
            ("listar", json!({"patron": "/etc/*"})),
            ("listar", json!({"ruta": "", "patron": "."})),
        ])
        .await?;
    assert_eq!(
        r[0],
        (
            false,
            "a.txt\nenlace/\nsrc/\nsrc/main.rs\nsrc/red/\nsrc/red/http.rs\ntarget/\n\
             [sin entrar en target; para verlas, pídelas en ruta]"
                .into()
        )
    );
    assert_eq!(r[1], (false, "src/main.rs\nsrc/red/http.rs".into()));
    // Nombrada a propósito, la carpeta pesada se lista.
    assert_eq!(r[2], (false, "release/basura.rlib".into()));
    // El enlace simbólico apunta fuera del proyecto: su contenido no se muestra.
    assert!(!r[3].0 && !r[3].1.contains("secreto"), "{:?}", r[3]);
    for fuera in [&r[4], &r[5]] {
        assert!(
            fuera.0 && fuera.1.contains("no puede salir de ella"),
            "{fuera:?}"
        );
    }
    assert_eq!(r[6], (false, "a.txt\nenlace/\nsrc/\ntarget/".into()));
    Ok(())
}

#[tokio::test]
async fn leer_evento_desde_cero_es_desde_el_principio() -> Result<()> {
    let mut b = Banco::nuevo()?;
    let nota =
        b.db.encolar(&b.sesion, "Nota", 2, 1, ahora(), ahora() + 60)?;
    let reserva = b.db.reclamar(ahora(), 10)?.unwrap();
    b.db.completar(&reserva, "respuesta", "primera línea\nsegunda", true, 0)?;
    let id = b.db.recientes_tarea(&nota.id, "respuesta", 1)?[0].id;
    let r = b
        .correr(&[("leer_evento", json!({"id": id, "desde": 0}))])
        .await?;
    assert!(
        !r[0].0 && r[0].1.contains("primera línea\nsegunda"),
        "{:?}",
        r[0]
    );
    Ok(())
}

/// Al editar Rust salían dos avisos de compilación: uno por edición, sin mirar las pruebas, y otro cada seis cambios, que sí
/// las miraba. A veces se contradecían («compila sin errores» y «NO compila», 2026-12-13). Ahora hay uno y las incluye.
#[tokio::test]
async fn tras_editar_rust_hay_un_solo_aviso_y_mira_las_pruebas() -> Result<()> {
    if sin_sandbox() {
        return Ok(());
    }
    let mut b = Banco::nuevo()?;
    std::fs::write(
        b.proyecto.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )?;
    let prueba_rota = |i: usize| {
        let texto = format!(
            "fn main() {{}} // {i}\n\n#[cfg(test)]\nmod t {{\n    #[test]\n    fn p() {{\n        let _x: u8 = \"a\";\n    }}\n}}\n"
        );
        (
            "escribir_archivo",
            json!({"ruta": "src/main.rs", "contenido": texto}),
        )
    };
    let r = b
        .correr(&(0..7).map(prueba_rota).collect::<Vec<_>>())
        .await?;
    for (_, salida) in &r {
        assert!(
            salida.contains("cargo check tras esta edición: 1 error "),
            "{salida}"
        );
        assert!(!salida.contains("Compilé el proyecto por ti"), "{salida}");
    }
    Ok(())
}
