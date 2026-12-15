//! Pruebas de regresión de la auditoría integral 2026-12-07 (Lotes S, D, C y R).
//! Cada prueba cubre uno o más bugs verificados en `docs/auditoria-externa-20261207.md`.
use anyhow::Result;
use harness_vivo::{
    aislamiento, cierre, contrato,
    herramientas::{bash_protegido, buscar},
    interactivo::GestorProcesos,
    mejoras::{normalizar_rutas_proyecto, normalizar_salida},
    memoria::{
        Buscador, CandidatoPasaje, Codificador, FiltroFuente, PasajeVisto, TipoFuente,
        registrar_pasaje_conocimiento,
    },
    nucleo::{
        AlmacenNucleo, Cabeza, FilaCandidato, cerrar_tarea_en, decidir_retiro_con,
        filas_retirar_de_tarea,
    },
    oop::nucleo::{
        CandidatoPuntaje, Decision, Estrategia, Nucleo, Puntaje, RasgosPaso, ResultadoPuntuacion,
    },
    persistencia::Almacen,
    tipos::{Evento, MotorConfig, ahora},
};
use serde_json::json;
use std::{collections::HashSet, fs, sync::Arc};
use tempfile::tempdir;

#[test]
fn s_buscar_no_filtra_archivos_protegidos_con_glob_y_ordena_por_ruta() -> Result<()> {
    let dir = tempdir()?;
    let raiz = dir.path().canonicalize()?;
    fs::create_dir_all(raiz.join("secrets"))?;
    fs::write(raiz.join(".env"), "API_KEY=SECRETO_ENV\n")?;
    fs::write(raiz.join("privada.key"), "SECRETO_KEY\n")?;
    fs::write(raiz.join("secrets/token.txt"), "SECRETO_DIR\n")?;
    fs::write(raiz.join("z_publico.txt"), "SECRETO_PUBLICO_Z\n")?;
    fs::write(raiz.join("a_publico.txt"), "SECRETO_PUBLICO_A\n")?;
    let cwd = raiz.to_str().unwrap();

    // Intentos de bypass con `--glob` apuntando directamente a archivos protegidos.
    for glob in [".env", "*.key", "secrets/**"] {
        let out = buscar(
            &json!({"patron": "SECRETO", "ruta": ".", "glob": glob}),
            cwd,
        )
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        assert!(
            !out.contains("SECRETO_ENV")
                && !out.contains("SECRETO_KEY")
                && !out.contains("SECRETO_DIR"),
            "bypass con glob={glob}: {out}"
        );
    }

    // Orden determinista por ruta (`a_publico.txt` siempre antes que `z_publico.txt`).
    let pub_out = buscar(&json!({"patron": "SECRETO", "ruta": "."}), cwd)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let pos_a = pub_out.find("a_publico.txt").expect("falta a_publico.txt");
    let pos_z = pub_out.find("z_publico.txt").expect("falta z_publico.txt");
    assert!(pos_a < pos_z, "orden no determinista: {pub_out}");
    Ok(())
}

#[test]
fn s_bash_protegido_bloquea_lectores_alternativos_comillas_y_redirecciones() {
    for cmd in [
        "base64 .env",
        "tac secrets/clave.pem",
        "cat '.env'",
        "cat <.env",
        "python3 -c 'print(open(\".env\").read())'",
        "node -e 'console.log(require(\"fs\").readFileSync(\"priv.key\",\"utf8\"))'",
    ] {
        let motivo = bash_protegido(cmd);
        assert!(!motivo.is_empty(), "debió bloquear: {cmd}");
    }
    // Un comando normal de pruebas o lectura en src/ sigue permitido.
    assert!(bash_protegido("cargo test -- --nocapture").is_empty());
}

#[test]
fn s_aislamiento_soporta_symlink_roto_y_enmascara_credenciales_en_git() -> Result<()> {
    let (ok, _) = aislamiento::estado();
    if !ok {
        return Ok(());
    }
    // Crear proyecto temporal bajo $HOME/.cache/harness-vivo/pruebas para cumplir carpeta_valida.
    let cache = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .expect("HOME")
        .join(".cache/harness-vivo/pruebas");
    fs::create_dir_all(&cache)?;
    let dir = tempfile::tempdir_in(&cache)?;
    let raiz = dir.path().canonicalize()?;
    fs::create_dir_all(raiz.join(".git"))?;
    fs::write(
        raiz.join(".git/credentials"),
        "https://user:secret@example.com\n",
    )?;
    std::os::unix::fs::symlink("/no/existe/secreto.key", raiz.join("roto.key"))?;

    let (argv, _) =
        aislamiento::comando("true", raiz.to_str().unwrap(), Some((true, String::new())))
            .map_err(|(_, m)| anyhow::anyhow!(m))?;
    // Debe enmascarar `.git/credentials` con `/dev/null` y NO fallar ni intentar bindear `roto.key`.
    let cred = raiz.join(".git/credentials").to_string_lossy().into_owned();
    assert!(
        argv.windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == cred),
        "faltó enmascarar .git/credentials: {argv:?}"
    );
    let roto = raiz.join("roto.key").to_string_lossy().into_owned();
    assert!(
        !argv.iter().any(|a| a == &roto),
        "no debe intentar --ro-bind sobre symlink roto: {argv:?}"
    );
    Ok(())
}

#[test]
fn s_gestor_procesos_aisla_en_bwrap_sin_acceso_a_home() -> Result<()> {
    let (ok, _) = aislamiento::estado();
    if !ok {
        return Ok(());
    }
    let dir = tempdir()?;
    let gestor = GestorProcesos::nuevo(dir.path());
    let home = std::env::var("HOME").unwrap_or_default();
    let p = gestor.iniciar(
        &format!("test -d {home} && echo FUGA_HOME || echo AISLADO_OK"),
        None,
        Some("bwrap_check"),
    )?;
    let (info, salida) = gestor.esperar(&p.id, 3_000)?;
    assert!(
        salida.contains("AISLADO_OK") && !salida.contains("FUGA_HOME"),
        "proceso no quedó aislado ({info:?}): {salida}"
    );
    Ok(())
}

#[test]
fn d_normalizacion_no_corrompe_spec_y_normaliza_tiempos_tmp_y_tid_en_bash() {
    let spec = "El plazo es 500ms o 30s.\nRuta: /tmp/run-1/proyecto/src/main.rs\ntest b ... ok\ntest a ... ok\n";
    let proy = std::path::Path::new("/tmp/run-1/proyecto");
    let solo_rutas = normalizar_rutas_proyecto(spec, proy);
    assert!(
        solo_rutas.contains("500ms") && solo_rutas.contains("30s"),
        "{solo_rutas}"
    );
    assert!(solo_rutas.contains("./src/main.rs"), "{solo_rutas}");
    assert!(
        solo_rutas.find("test b").unwrap() < solo_rutas.find("test a").unwrap(),
        "leer_archivo no debe reordenar líneas"
    );

    let bash_out = "proceso excedió el plazo de 42 s en /tmp/tmp.Ab12Cd\n\
                    thread 'worker' (296) panicked at src/main.rs:10:5:\n\
                    test z ... ok\ntest a ... ok\nfinished in 0.42s\n";
    let norm = normalizar_salida(bash_out, proy);
    assert!(norm.contains("plazo de X s"), "{norm}");
    assert!(norm.contains("/tmp/tmp.X"), "{norm}");
    assert!(norm.contains("thread 'worker' (#) panicked"), "{norm}");
    assert!(norm.contains("finished in Xs"), "{norm}");
    assert!(
        norm.find("test a").unwrap() < norm.find("test z").unwrap(),
        "{norm}"
    );
}

#[test]
fn c_completar_max_pasos_1_y_reclamar_tarea_especifica() -> Result<()> {
    let dir = tempdir()?;
    let proyecto = dir.path().join("p");
    fs::create_dir_all(&proyecto)?;
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    let p = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 8192, false, false)?;
    let s1 = db.crear_sesion(&p.id, None)?;
    let s2 = db.crear_sesion(&p.id, None)?;
    let t_vieja = db.encolar(
        &s1.id,
        "tarea vieja en s1",
        4,
        0,
        ahora() - 10,
        ahora() + 3600,
    )?;
    let t_objetivo = db.encolar(&s2.id, "tarea nueva en s2", 1, 0, ahora(), ahora() + 3600)?;

    // `reclamar_tarea` reclama exactamente `t_objetivo` y deja intacta `t_vieja` en `s1`.
    let r = db
        .reclamar_tarea(&t_objetivo.id, ahora(), 60)?
        .expect("debió reclamar t_objetivo");
    assert_eq!(r.tarea.id, t_objetivo.id);
    assert_eq!(db.tarea(&t_vieja.id)?.estado, "en_cola");

    // Con `max_pasos == 1`, cerrar una respuesta válida la marca `completa`, NO `fallida/agotada`.
    db.completar(&r, "respuesta", "terminado en 1 paso", true, 0)?;
    assert_eq!(db.tarea(&t_objetivo.id)?.estado, "completa");
    Ok(())
}

#[test]
fn r_contrato_python_flags_redirecciones_y_archivo_log() {
    let spec = "# Herramienta\n```bash\npython3 app.py --log-file out.log --out=res.json --mode <fast|safe>\n```\n";
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("app.py"), "print('ok')\n").unwrap();
    let cmds = [
        "python3 app.py --help",
        "python3 app.py --version",
        "python3 app.py --mode fast >salida.txt 2>/dev/null",
    ];
    let prog = contrato::detectar_programa(dir.path(), spec, &cmds).expect("detecta python");
    let base = contrato::invocacion_base_programa(&cmds, &prog);
    assert_eq!(
        base.as_deref(),
        Some(&["--mode".to_owned(), "fast".to_owned()][..]),
        "base={base:?}"
    );

    let fl = contrato::flags(spec);
    let sondeos = contrato::sondeos(spec, &fl, base.as_deref());
    let guion = contrato::guion_programa(&prog, &sondeos);
    assert!(!guion.contains("./target/release/"), "{guion}");
    assert!(
        !guion.contains("--log-file \"$D\"") && !guion.contains("--log-file $D"),
        "--log-file no debe recibir un directorio: {guion}"
    );

    let salida_fallo = "===S0===\nRC=2\n---OUT---\n---ERR---\nerror de argumentos\n";
    let informe = contrato::informe_programa(salida_fallo, &prog, &sondeos, spec);
    assert!(
        informe.iter().all(|f| !f.contains("./target/release/")),
        "informe Python no debe anteponer ./target/release/: {informe:?}"
    );
}

struct CodificadorFijo;
impl Codificador for CodificadorFijo {
    fn identidad(&self) -> &str {
        "fijo-v1"
    }
    fn codificar(&self, textos: &[&str], _consulta: bool) -> Result<Vec<Vec<f32>>> {
        Ok(textos
            .iter()
            .map(|t| {
                let mut v = vec![0.0; 8];
                if t.to_lowercase().contains("wal") {
                    v[0] = 1.0;
                } else {
                    v[1] = 1.0;
                }
                v
            })
            .collect())
    }
}

#[test]
fn r_memoria_indexa_conocimiento_y_filtra_tipo_fuente_antes_de_limit() -> Result<()> {
    let dir = tempdir()?;
    let proyecto = dir.path().join("p");
    fs::create_dir_all(&proyecto)?;
    let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 8192, false, false)?;
    let sesion = db.crear_sesion(&perfil.id, None)?;
    let tarea = db.encolar(&sesion.id, "ingesta", 4, 0, ahora(), ahora() + 3600)?;

    // 1 PDF antiguo + 60 notas más recientes (superan MAX_CANDIDATOS_RERANKER = 50).
    registrar_pasaje_conocimiento(
        &db,
        &sesion.id,
        &tarea.id,
        &CandidatoPasaje::nuevo(
            "2026_manual_wal.pdf",
            "p4",
            TipoFuente::Pdf,
            "SQLite WAL permite lectores concurrentes con protocolo de escritura segura.",
            0.8,
        ),
    )?;
    for i in 0..60 {
        registrar_pasaje_conocimiento(
            &db,
            &sesion.id,
            &tarea.id,
            &CandidatoPasaje::nuevo(
                format!("nota_{i}.md"),
                "p1",
                TipoFuente::Nota,
                format!("Nota general {i} sobre protocolo de escritura en disco."),
                0.7,
            ),
        )?;
    }

    let buscador = Buscador::nuevo(Arc::new(CodificadorFijo), 0.5)?;
    let indexados = buscador.indexar(&db, &sesion.id, 16)?;
    assert!(indexados > 0, "debe indexar eventos de tipo 'conocimiento'");

    // Pedir solo PDFs debe encontrar el PDF antiguo aunque haya 60 notas más nuevas.
    let pdfs = buscador.buscar_conocimiento(
        &db,
        &sesion.id,
        "protocolo escritura",
        FiltroFuente::Pdf,
        10,
    )?;
    assert!(
        pdfs.iter().any(|p| p.doc_id == "2026_manual_wal.pdf"),
        "FiltroFuente::Pdf quedó ahogado por notas: {pdfs:?}"
    );
    Ok(())
}

#[test]
fn r_cierre_acepta_doc_con_digito_inicial_y_no_fuga_fuentes_entre_tareas() -> Result<()> {
    let citas = cierre::extraer_citas("Según 2026_informe.pdf#p3 el umbral se mantiene estable.");
    assert_eq!(citas.len(), 1);
    assert_eq!(citas[0].id_cita, "2026_informe.pdf#p3");

    let dir = tempdir()?;
    let proyecto = dir.path().join("p");
    fs::create_dir_all(&proyecto)?;
    let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 8192, false, false)?;
    let sesion = db.crear_sesion(&perfil.id, None)?;
    let t1 = db.encolar(&sesion.id, "tarea rag", 4, 0, ahora(), ahora() + 3600)?;
    let t2 = db.encolar(&sesion.id, "tarea codigo", 4, 0, ahora(), ahora() + 3600)?;

    let visto = PasajeVisto {
        id_cita: "2026_informe.pdf#p3".into(),
        doc_id: "2026_informe.pdf".into(),
        pagina: "p3".into(),
        tipo_fuente: TipoFuente::Pdf,
        texto: "El umbral se mantiene estable.".into(),
        puntaje_recall: 0.8,
        puntaje_reranker: 0.9,
        posicion_recall: 0,
        posicion_rerank: 0,
        vista: 1,
    };
    db.registrar_evento_tarea(
        &sesion.id,
        &t1.id,
        "fuente_vista",
        &serde_json::to_string(&visto)?,
    )?;

    // La tarea 2 no consultó fuentes: NO debe heredar `fuente_vista` de la tarea 1.
    assert_eq!(
        cierre::fuentes_vistas_de_tarea(&db, &sesion.id, &t1.id)?.len(),
        1
    );
    assert!(cierre::fuentes_vistas_de_tarea(&db, &sesion.id, &t2.id)?.is_empty());
    Ok(())
}

struct NucleoRetiroPromovido;
impl Nucleo for NucleoRetiroPromovido {
    fn nombre(&self) -> &'static str {
        "promovido_test"
    }
    fn decidir_tope(&self, _: &RasgosPaso, _: &str, _: u32) -> Decision<u32> {
        Decision {
            accion: 512,
            prob: 1.0,
            explorada: false,
            version: "v1".into(),
        }
    }
    fn decidir_estrategia(&self, _: &RasgosPaso, _: bool, _: &str, _: u32) -> Decision<Estrategia> {
        Decision {
            accion: Estrategia::Seguir,
            prob: 1.0,
            explorada: false,
            version: "v1".into(),
        }
    }
    fn puntuar_candidatos(
        &self,
        _: Cabeza,
        cands: &[CandidatoPuntaje],
        _: f64,
    ) -> ResultadoPuntuacion {
        ResultadoPuntuacion {
            version: "v1".into(),
            puntajes: cands
                .iter()
                .map(|c| Puntaje {
                    id: c.id.clone(),
                    score: 0.9,
                    elegido: true,
                    prob: 0.9,
                })
                .collect(),
            usa_modelo: true,
            umbral: 0.5,
        }
    }
}

#[test]
fn r_nucleo_sin_fuga_de_etiqueta_retiro_con_hito_y_dedup_specs() -> Result<()> {
    let dir = tempdir()?;
    let proyecto = dir.path().join("p");
    fs::create_dir_all(&proyecto)?;
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 8192, false, false)?;
    let sesion = db.crear_sesion(&perfil.id, None)?;
    let t = db.encolar(&sesion.id, "probar nucleo", 10, 0, ahora(), ahora() + 3600)?;

    // 1. `filas_retirar_de_tarea` tras un `hito` no entra en pánico aunque `ventana_inicio` reinicie.
    for i in 0..4 {
        db.registrar_evento_tarea(
            &sesion.id,
            &t.id,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":format!("f{i}.rs")},"salida":"ok"}).to_string(),
        )?;
    }
    db.registrar_evento_tarea(
        &sesion.id,
        &t.id,
        "decision",
        &json!({"ventana_inicio": 3}).to_string(),
    )?;
    db.registrar_evento_tarea(&sesion.id, &t.id, "hito", "avance parcial")?;
    db.registrar_evento_tarea(
        &sesion.id,
        &t.id,
        "herramienta",
        &json!({"nombre":"leer_archivo","argumentos":{"ruta":"nuevo.rs"},"salida":"ok"})
            .to_string(),
    )?;
    db.registrar_evento_tarea(
        &sesion.id,
        &t.id,
        "decision",
        &json!({"ventana_inicio": 1}).to_string(),
    )?;
    let (filas_ret, _) = filas_retirar_de_tarea(&db, &t.id, "demo", None, Some(&proyecto))?;
    assert!(!filas_ret.is_empty());

    // 2. `decidir_retiro_con` con modelo promovido deduplica `SPEC.md` ya activa y lecturas duplicadas.
    let ev_spec = |id: i64| {
        Evento {
        id,
        sesion: sesion.id.clone(),
        tarea: t.id.clone(),
        tipo: "herramienta".into(),
        contenido: json!({"nombre":"leer_archivo","argumentos":{"ruta":"SPEC.md","desde":1},"salida":"spec"}).to_string(),
        fecha: id,
    }
    };
    let activa = HashSet::from([("SPEC.md".to_owned(), 1u64)]);
    let d1 = decidir_retiro_con(
        &NucleoRetiroPromovido,
        &[ev_spec(1), ev_spec(2)],
        &activa,
        true,
        16_384,
    );
    assert!(
        d1.ids_fijados.is_empty(),
        "no debe fijar SPEC ya activa: {:?}",
        d1.ids_fijados
    );
    let d2 = decidir_retiro_con(
        &NucleoRetiroPromovido,
        &[ev_spec(1), ev_spec(2)],
        &HashSet::new(),
        true,
        16_384,
    );
    assert_eq!(
        d2.ids_fijados,
        vec![1],
        "no debe duplicar misma lectura SPEC: {:?}",
        d2.ids_fijados
    );

    // 3. `atribucion_fuentes` no filtra `verificado` en `x[5]` de `MemoriaRecuperar`.
    let atrib = json!({
        "aprobada": true,
        "atribuciones": [
            {
                "id_cita": "doc.pdf#p1", "doc_id": "doc.pdf", "pagina": "p1", "tipo_fuente": "pdf",
                "puntaje_recall": 0.42, "puntaje_reranker": 0.88,
                "posicion_recall": 1, "posicion_rerank": 0,
                "vista": true, "verificado": true, "ayudo": true,
                "motivo": "ok", "clave_anonima": "src_aaa"
            },
            {
                "id_cita": "doc.pdf#p2", "doc_id": "doc.pdf", "pagina": "p2", "tipo_fuente": "pdf",
                "puntaje_recall": 0.42, "puntaje_reranker": 0.88,
                "posicion_recall": 1, "posicion_rerank": 0,
                "vista": true, "verificado": false, "ayudo": false,
                "motivo": "no", "clave_anonima": "src_bbb"
            }
        ]
    });
    db.registrar_evento_tarea(&sesion.id, &t.id, "atribucion_fuentes", &atrib.to_string())?;
    let r = db.reclamar_tarea(&t.id, ahora(), 60)?.expect("reclamar");
    db.completar(&r, "respuesta", "ok", true, 0)?;
    let dir_n = tempdir()?;
    let alm = AlmacenNucleo::nuevo(dir_n.path());
    let _ = cerrar_tarea_en(&db, &t.id, &alm)?;
    let raw = fs::read_to_string(alm.ruta_datos(Cabeza::MemoriaRecuperar, "demo"))?;
    let filas: Vec<FilaCandidato> = raw
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    let f_pos = filas.iter().find(|f| f.id == "fuente:src_aaa").unwrap();
    let f_neg = filas.iter().find(|f| f.id == "fuente:src_bbb").unwrap();
    // Con idénticos rasgos previos a la decisión, ambos vectores `x` deben ser idénticos (sin fuga de `verificado`).
    assert_eq!(
        f_pos.x, f_neg.x,
        "target leakage detectado: {:?} vs {:?}",
        f_pos.x, f_neg.x
    );
    assert_eq!(f_pos.etiqueta, 1.0);
    assert_eq!(f_neg.etiqueta, 0.0);
    Ok(())
}
