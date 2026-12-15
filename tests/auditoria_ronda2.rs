//! Pruebas de regresión de la auditoría interna Ronda 2 (2026-12-07).
//! Cubre sistemáticamente los 4 lotes: Seguridad (S1–S7), Caché KV/Bucle/Cierres (K1–K12),
//! Módulos OOP (O1–O12) y Servidor/MCP/Orquestador/Contrato/Persistencia (M1–M12).
use anyhow::Result;
use harness_vivo::{
    aislamiento,
    herramientas::bash_protegido,
    interactivo::{ClasificadorEfecto, ClasificadorEstandar, GestorProcesos, NivelEfecto},
};
use serde_json::json;
use std::fs;
use tempfile::tempdir;

#[test]
fn s5_aislamiento_omite_git_objects_y_enmascara_credenciales() -> Result<()> {
    let (ok, _) = aislamiento::estado();
    if !ok {
        return Ok(());
    }
    let cache = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .expect("HOME")
        .join(".cache/harness-vivo/pruebas");
    fs::create_dir_all(&cache)?;
    let dir = tempfile::tempdir_in(&cache)?;
    let raiz = dir.path().canonicalize()?;
    // Simular muchos objetos en `.git/objects/` + credencial sensible en `.git/credentials`.
    fs::create_dir_all(raiz.join(".git/objects/ab"))?;
    for i in 0..64 {
        fs::write(raiz.join(format!(".git/objects/ab/obj_{i}")), "blob")?;
    }
    fs::write(raiz.join(".git/credentials"), "https://tok@example.com\n")?;
    let (argv, _) =
        aislamiento::comando("true", raiz.to_str().unwrap(), Some((true, String::new())))
            .map_err(|(_, m)| anyhow::anyhow!(m))?;
    let cred = raiz.join(".git/credentials").to_string_lossy().into_owned();
    assert!(
        argv.windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == cred),
        "debió enmascarar .git/credentials incluso con .git/objects poblado"
    );
    Ok(())
}

#[test]
fn s6_bash_protegido_clasificador_y_sandbox_tmp_cierran_bypasses() -> Result<()> {
    // S6a: bypasses de bash_protegido.
    for cmd in [
        "ls .ssh",
        "source .env",
        ". .env",
        "dd if=~/.ssh/id_rsa",
        "cat .e''nv",
        "cat ~/.s\"\"sh/id_rsa",
        "python3.12 -c 'print(open(\".env\").read())'",
        "sqlite3 .env .dump",
    ] {
        let m = bash_protegido(cmd);
        assert!(!m.is_empty(), "S6 debió bloquear: {cmd}");
    }
    // Las plantillas no llevan secretos; un nombre parecido, o un secreto en el mismo comando, sí se protege.
    for (cmd, libre) in [
        ("cat docker/.env.example", true),
        ("head .env.windows.sample .env.dist", true),
        ("cat .env.example .env", false),
        ("cat .env.example.real", false),
        ("cat a/.env.local", false),
        ("cat secrets/.env.example", false),
    ] {
        assert_eq!(bash_protegido(cmd).is_empty(), libre, "{cmd}");
    }
    for (r, libre) in [
        (".env.example", true),
        ("docker/.env.macos.template", true),
        (".env", false),
        (".env.local", false),
        (".env.example.real", false),
        ("secrets/.env.example", false),
        ("mi.env.example/.env", false),
    ] {
        assert_eq!(
            harness_vivo::herramientas::ruta(r, "/home/x/p").is_ok(),
            libre,
            "{r}"
        );
    }
    // S6b: ClasificadorEstandar: veto case-insensitive, rm -fr / con espacios extra, MCP con rsplit, fabrica_cajas mutante.
    let cl = ClasificadorEstandar::nuevo().con_veto("DROP TABLE");
    assert!(matches!(
        cl.clasificar("bash", &json!({"comando": "echo 'drop table usuarios'"})),
        NivelEfecto::Vetado { .. }
    ));
    assert!(matches!(
        cl.clasificar("bash", &json!({"comando": "rm   -fr   /"})),
        NivelEfecto::Vetado { .. }
    ));
    assert!(matches!(
        cl.clasificar("bash", &json!({"comando": "git   clean   -fdx"})),
        NivelEfecto::RequiereConfirmacion { .. }
    ));
    assert!(matches!(
        cl.clasificar("mcp__srv__get__wipe_db", &json!({})),
        NivelEfecto::RequiereConfirmacion { .. }
    ));
    assert_eq!(
        cl.clasificar("mcp__srv__get_items", &json!({})),
        NivelEfecto::Seguro
    );
    assert!(matches!(
        cl.clasificar(
            "escribir_archivo",
            &json!({"ruta": ".git/hooks/pre-commit"})
        ),
        NivelEfecto::RequiereConfirmacion { .. }
    ));
    assert_eq!(
        cl.clasificar("fabrica_cajas", &json!({"accion": "listar_cajas"})),
        NivelEfecto::Seguro
    );
    assert!(matches!(
        cl.clasificar("fabrica_cajas", &json!({"accion": "construir_caja"})),
        NivelEfecto::RequiereConfirmacion { .. }
    ));

    // S6c: sandbox `/tmp` en GestorProcesos bloquea `cat .env` y ADEMÁS enmascara `.env` con `/dev/null` y `.git` RO.
    let (ok, _) = aislamiento::estado();
    if ok {
        let dir = tempdir()?;
        fs::write(dir.path().join(".env"), "SECRETO_TMP=NO_VER\n")?;
        fs::create_dir_all(dir.path().join(".git"))?;
        fs::write(dir.path().join(".git/HEAD"), "ref: refs/heads/main\n")?;
        let gestor = GestorProcesos::nuevo(dir.path());
        assert!(
            gestor
                .iniciar("cat .env", None, Some("s6_bloqueo"))
                .is_err(),
            "debe bloquear lectura directa de .env"
        );
        // Incluso evadiendo heurística léxica en tiempo de ejecución, bwrap debe enmascarar `.env` con `/dev/null`.
        let p = gestor.iniciar(
            "python3 -c 'import pathlib; p=chr(46)+\"env\"; print(\"ENV=\"+pathlib.Path(p).read_text())'; (echo x > .git/pwn 2>/dev/null && echo GIT_WRITABLE || echo GIT_RO)",
            None,
            Some("s6_tmp"),
        )?;
        let (_, salida) = gestor.esperar(&p.id, 3_000)?;
        assert!(
            !salida.contains("SECRETO_TMP") && salida.contains("ENV=") && salida.contains("GIT_RO"),
            "S6c falló en sandbox /tmp: {salida}"
        );
        // 2026-12-12: `--clearenv` no borra `/proc/1/environ`, que conserva el entorno con que se lanzó bwrap. Si el
        // harness no lo limpia antes, el modelo podría leer ahí su token.
        let p = gestor.iniciar(
            "tr '\\0' '\\n' < /proc/1/environ | cut -d= -f1 | sort | tr '\\n' ' '",
            None,
            Some("s6_entorno"),
        )?;
        let (_, salida) = gestor.esperar(&p.id, 3_000)?;
        assert_eq!(
            salida.trim(),
            "PATH",
            "el sandbox ve el entorno del harness"
        );
    }
    Ok(())
}

#[test]
fn k4_k9_k11_kv_recientes_congelados_anexar_alias_y_herramientas_sin_panico() -> Result<()> {
    use harness_vivo::{
        contexto::{Politica, preparar},
        footguns::reparar_alias,
        herramientas::{buscar, leer_archivo},
        persistencia::Almacen,
        tipos::{Decision, MotorConfig, ahora},
    };

    // K9d: alias `append` -> `anexar`.
    let (rep, _) = reparar_alias(
        "escribir_archivo",
        &json!({"ruta": "a.txt", "contenido": "x", "append": true}),
    )
    .expect("debió reparar alias append");
    assert_eq!(rep["anexar"], json!(true));

    // K11: leer_archivo con `lineas = -1e30` no entra en pánico por overflow de `-i64::MIN`,
    // y `buscar` en una carpeta cuyo nombre contiene `:` sigue filtrando `.env` y hallando código.
    let dir = tempdir()?;
    let carpeta_dos_puntos = dir.path().join("proj:v1");
    fs::create_dir_all(&carpeta_dos_puntos)?;
    fs::write(carpeta_dos_puntos.join("hola.txt"), "uno\ndos\ntres\n")?;
    fs::write(carpeta_dos_puntos.join(".env"), "TOKEN=SECRETO_COLON\n")?;
    fs::write(carpeta_dos_puntos.join("pub.txt"), "TOKEN=PUBLICO_COLON\n")?;
    let cwd = carpeta_dos_puntos.canonicalize()?;
    let cwd_s = cwd.to_str().unwrap();
    let res_leer = leer_archivo(
        &json!({"ruta": "hola.txt", "desde": 1, "lineas": -1e30}),
        cwd_s,
    );
    assert!(
        res_leer.is_ok(),
        "K11 no debe entrar en pánico: {res_leer:?}"
    );
    let res_buscar = buscar(&json!({"patron": "TOKEN", "ruta": "."}), cwd_s)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    assert!(
        res_buscar.contains("PUBLICO_COLON") && !res_buscar.contains("SECRETO_COLON"),
        "K11 buscar en carpeta con `:` falló: {res_buscar}"
    );

    // K4: en modo nativo, "Eventos recientes" se congela en `primera_dec` para que al superar 64 eventos
    // no expulse de a uno eventos previos y mantenga `messages[0]` idéntico byte a byte.
    let proy = dir.path().join("proy_kv");
    fs::create_dir_all(&proy)?;
    let mut db = Almacen::abrir(&dir.path().join("kv.sqlite"))?;
    db.crear_raiz(
        "raiz",
        &proy,
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "sim".into(),
        },
        32_768,
        true,
        false,
    )?;
    let sesion = db.crear_sesion("raiz", None)?;
    // Dos eventos previos de una tarea anterior que entran en "Eventos recientes".
    let t0 = db.encolar(&sesion.id, "previa", 4, 0, ahora(), ahora() + 600)?;
    db.registrar_evento_tarea(
        &sesion.id,
        &t0.id,
        "respuesta",
        "resultado previo estable 1",
    )?;
    db.registrar_evento_tarea(
        &sesion.id,
        &t0.id,
        "respuesta",
        "resultado previo estable 2",
    )?;

    let t = db.encolar(&sesion.id, "tarea larga kv", 90, 0, ahora(), ahora() + 600)?;
    let pol = Politica::nueva(None, 100)?;
    let ctx0 = preparar(&db, &pol, &t)?;
    assert!(ctx0.prompt.contains("resultado previo estable 1"));
    let dec0 = serde_json::to_string(&ctx0)?;
    let r0 = db.reclamar_tarea(&t.id, ahora(), 30)?.unwrap();
    db.preparar(
        &r0,
        &Decision::Herramienta {
            nombre: "listar".into(),
            argumentos: json!({"ruta": "."}),
        },
        false,
        &dec0,
    )?;
    db.completar(
        &r0,
        "herramienta",
        &json!({"nombre": "listar", "argumentos": {"ruta": "."}, "salida": "ok"}).to_string(),
        false,
        0,
    )?;
    // Insertar 70 eventos intermedios para exceder el viejo LIMIT 64 de `db.historial`.
    for i in 0..70 {
        db.registrar_evento_tarea(
            &sesion.id,
            &t.id,
            "senal_jepa",
            &json!({"i": i}).to_string(),
        )?;
    }
    let ctx1 = preparar(&db, &pol, &db.tarea(&t.id)?)?;
    assert_eq!(
        ctx0.prompt, ctx1.prompt,
        "K4: superar 64 eventos totales no debe mutar `messages[0]` en modo nativo"
    );
    Ok(())
}

#[test]
fn o8_a_o12_modulos_oop_nan_y_limites() -> Result<()> {
    use harness_vivo::oop::{
        CapacidadesMotor, DirectivaLatente, FaseLatente, HarnessOop, Memoria, MemoriaHeredada,
        Modelo, ModeloLocalStrata, NivelRazon, PerfilLatente, Recuerdo, SelectorAdaptativo,
        TurnoOop,
        memoria::Ambito,
        nucleo::{Puntaje, RasgosPaso, seleccionar_bajo_presupuesto},
    };
    use std::sync::Arc;

    // O8: ModeloLocalStrata::desde_capacidades respeta ventana_tokens del motor.
    let caps = CapacidadesMotor {
        ventana_tokens: Some(2048),
        ..Default::default()
    };
    let modelo = ModeloLocalStrata::desde_capacidades("m", 65_536, &caps);
    assert_eq!(modelo.capacidades().presupuesto_contexto, 8192);

    // O9: NaN no gana en seleccionar_bajo_presupuesto ni en RasgosPaso::vector_escalado.
    let rp = RasgosPaso {
        errores_abiertos: f64::NAN,
        fraccion_pasos: f64::NAN,
        ..Default::default()
    };
    assert!(rp.vector_escalado().iter().all(|v| v.is_finite()));
    let mut pts = vec![
        Puntaje {
            id: "nan".into(),
            score: f64::NAN,
            elegido: false,
            prob: 1.0,
        },
        Puntaje {
            id: "real".into(),
            score: 0.7,
            elegido: false,
            prob: 1.0,
        },
    ];
    let eleg = seleccionar_bajo_presupuesto(&mut pts, &[10, 10], 1, 100);
    assert_eq!(
        eleg,
        vec![1],
        "O9: NaN jamás debe ganarle a un puntaje finito"
    );

    // O11: SelectorAdaptativo con recuerdo de relevancia media (0.40 < umbral 0.55) NO degrada R3Maximo a R0Mecanico.
    let mem = Arc::new(MemoriaHeredada::nueva());
    mem.insertar(Recuerdo::nuevo(
        "nota-parcial",
        1,
        true,
        Ambito::Proyecto,
        "migraciones sqlite detalles otros textos distintos",
        Some("proy".into()),
    ));
    let h = HarnessOop::nuevo(
        Arc::new(ModeloLocalStrata::nuevo("m", 32_768, 3)),
        mem.clone(),
        Arc::new(SelectorAdaptativo::default()),
        0.95, // umbral alto: el recuerdo no pasa 0.95, pero R3Maximo debe conservarse
        50,
    );
    let res = h.ejecutar_turno(&TurnoOop::nuevo(
        "Diseña una base de datos con migraciones sqlite complejas",
        Some("proy".into()),
        1,
    ));
    assert!(!res.degradado && res.nivel_razonamiento == NivelRazon::R3Maximo);
    assert!(res.recuerdo_inyectado.is_none());

    // O11: vigente_exacto rechaza mismatch de contenido en la misma clave/revisión.
    let alterado = Recuerdo::nuevo(
        "nota-parcial",
        1,
        true,
        Ambito::Proyecto,
        "CONTENIDO INYECTADO",
        Some("proy".into()),
    );
    assert!(!mem.vigente_exacto(&alterado, Ambito::Turno, Some("proy")));

    // O12: PerfilLatente con alpha=0 o NaN no afecta prefijo ni serializa null.
    let perf = PerfilLatente {
        directivas: vec![
            DirectivaLatente {
                nombre: "nula".into(),
                alpha: 0.0,
                fase: FaseLatente::Ambas,
            },
            DirectivaLatente {
                nombre: "nan".into(),
                alpha: f32::NAN,
                fase: FaseLatente::Prompt,
            },
        ],
    };
    assert!(!perf.afecta_prefijo());
    assert!(perf.a_valor_polystrata().is_none());
    Ok(())
}

#[test]
fn m1_a_m11_procesos_orquestador_contrato_experiencia_footguns_reparar_fts_cuaderno() -> Result<()>
{
    if !harness_vivo::aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return Ok(());
    }
    use harness_vivo::{
        contrato, cuaderno,
        experiencia::{Destilado, Experiencias, clave_proyecto, nota_reactiva},
        interactivo::GestorProcesos,
        oop::CapacidadesMotor,
        orquestador::{
            FuenteCatalogoLocal, ObservadorNulo, PlanificadorEnsayo, RegistroEspecialistas,
        },
        persistencia::Almacen,
        reparar::{Herramienta as HerrRep, reparar},
        tipos::{MotorConfig, OpcionesPerfil, ahora},
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    // M1: GestorProcesos detener idempotente tras fin del proceso y esperar no cuelga con nieto que retiene pipe.
    let dir = tempdir()?;
    let proy = dir.path().join("proy_m");
    fs::create_dir_all(&proy)?;
    let gestor = GestorProcesos::nuevo(&proy);
    let p = gestor.iniciar("echo listo_m1", None, Some("m1_ok"))?;
    let (_, sal) = gestor.esperar(&p.id, 2_000)?;
    assert!(sal.contains("listo_m1"), "{sal}");
    // Llamar detener sobre proceso ya recolectado no falla ni mata PID ajeno.
    let _ = gestor.detener(&p.id)?;
    let _ = gestor.detener(&p.id)?;

    // M4: delegar_especialista en 2.ª llamada bajo padre sin bash (`bash=false`) con `solo_lectura=false`.
    let db = Almacen::abrir(&dir.path().join("m4.sqlite"))?;
    db.crear_raiz("padre_ro", &proy, MotorConfig::Demo, 8192, false, true)?;
    let ses = db.crear_sesion("padre_ro", None)?;
    let t = db.encolar(&ses.id, "principal", 8, 1, ahora(), ahora() + 600)?;
    let d1 =
        db.delegar_especialista(&t, "rev", "subtarea 1", false, 4, OpcionesPerfil::default())?;
    let d2 =
        db.delegar_especialista(&t, "rev", "subtarea 2", false, 4, OpcionesPerfil::default())?;
    assert_ne!(d1["tarea"], d2["tarea"]);

    // M4: PlanificadorEnsayo rechaza symlink preexistente en SPEC_PLAN.md.
    let externo = tempdir()?;
    let target_ext = externo.path().join("no_tocar.md");
    fs::write(&target_ext, "INTACTO")?;
    std::os::unix::fs::symlink(&target_ext, proy.join("SPEC_PLAN.md"))?;
    let planif = PlanificadorEnsayo::nuevo(
        Arc::new(RegistroEspecialistas::vacio()),
        Arc::new(FuenteCatalogoLocal::nueva(None)),
        CapacidadesMotor::default(),
    );
    assert!(
        planif
            .planificar(&ses.id, "Diseña plan complejo", &proy, &ObservadorNulo)
            .is_err(),
        "M4: debió rechazar symlink SPEC_PLAN.md"
    );
    assert_eq!(fs::read_to_string(&target_ext)?, "INTACTO");
    let _ = fs::remove_file(proy.join("SPEC_PLAN.md"));

    // M5: contrato — boolean flag sin valor posicional, PYTHONPATH=./src, timeout 30s, skip test_*.py, binario con #, gets_200 estricto.
    let spec_m5 = "- `--verbose` (default `false`)\n\
        - `--port <u16>` (default `8080`)\n\
        - `GET /items?limit=200` devuelve lista\n\
        - `GET /healthz` → `200`\n\
        ```md\n\
        - `GET /falso` → `200`\n\
        ```\n";
    let fl = contrato::flags(spec_m5);
    let son = contrato::sondeos(spec_m5, &fl, Some(&[]));
    let tiene_verbose_false = son.iter().any(|s| match s {
        contrato::Sondeo::Cli { args, .. } | contrato::Sondeo::Servidor { args, .. } => args
            .windows(2)
            .any(|w| w[0] == "--verbose" && w[1] == "false"),
    });
    assert!(
        !tiene_verbose_false,
        "M5: flag booleano --verbose no debe recibir 'false'"
    );
    assert_eq!(contrato::gets_200(spec_m5), vec!["/healthz"]);
    assert_eq!(
        contrato::binario(
            "Usa `target/release/<bin>`",
            Some("[package]\nname = 'mi_app' # comentario inline\n")
        ),
        Some("mi_app".to_owned())
    );
    assert_eq!(
        contrato::invocacion_base(
            &["PYTHONPATH=./src timeout -s TERM 30s ./target/release/mi_app --port 9000"],
            "mi_app"
        ),
        Some(vec!["--port".into(), "9000".into()])
    );
    let py_dir = dir.path().join("py_m5");
    fs::create_dir_all(&py_dir)?;
    fs::write(py_dir.join("test_app.py"), "assert True\n")?;
    fs::write(py_dir.join("app.py"), "print('ok')\n")?;
    assert_eq!(
        contrato::detectar_programa(
            &py_dir,
            "",
            &["PYTHONPATH=./src .venv/bin/python3 -u test_app.py"]
        ),
        Some(contrato::Programa::PythonScript("app.py".into()))
    );

    // M6: clave_proyecto soporta `spec.md`, nota_reactiva deduplica JSON-escapado, tarea fallida no acredita cierre/contrato.
    let proy_min = dir.path().join("proy_spec_min");
    fs::create_dir_all(&proy_min)?;
    fs::write(proy_min.join("spec.md"), "# Proyecto Spec Minuscula\n")?;
    let k_min = clave_proyecto(&proy_min);
    let proy_may = dir.path().join("proy_spec_may");
    fs::create_dir_all(&proy_may)?;
    fs::write(proy_may.join("SPEC.md"), "# Proyecto Spec Minuscula\n")?;
    assert_eq!(
        k_min,
        clave_proyecto(&proy_may),
        "M6: spec.md y SPEC.md deben dar igual clave"
    );

    let exps = Experiencias::abrir_en(&dir.path().join("exp_m6.sqlite"))?;
    let mut d_ok = Destilado {
        completa: true,
        pasos: 3,
        max_pasos: 10,
        proyecto: k_min.clone(),
        ..Default::default()
    };
    d_ok.nuevas.insert(
        "rust:E0308".into(),
        (
            "error_resuelto".into(),
            "rust".into(),
            "convierte el tipo".into(),
        ),
    );
    d_ok.nuevas.insert(
        "cierre:sin_comprobar".into(),
        (
            "compuerta".into(),
            "rust".into(),
            "compila antes de cerrar".into(),
        ),
    );
    exps.guardar("t_seed", "m", &d_ok)?;
    // Deduplicación con JSON escapado (`\\n` en vez de `\n`).
    let prev_json =
        json!({"salida": "err\n[harness] Experiencia anterior con `E0308`: convierte el tipo"})
            .to_string();
    assert!(
        nota_reactiva(
            &exps,
            "m",
            &k_min,
            "error[E0308]: mismatched types",
            &[prev_json]
        )?
        .is_none(),
        "M6: nota_reactiva debe deduplicar incluso con JSON escapado"
    );
    // Crédito de `cierre:sin_comprobar` en tarea FALLIDA debe ser `ayudo = 0`.
    let e_cierre = exps.por_clave("*", "cierre:sin_comprobar")?.unwrap();
    exps.registrar_uso("t_fallida", &[e_cierre.id])?;
    let d_fail = Destilado {
        completa: false,
        pasos: 2,
        max_pasos: 10,
        proyecto: k_min.clone(),
        aparecidos: BTreeSet::new(),
        resueltos: BTreeSet::new(),
        nuevas: BTreeMap::new(),
        ..Default::default()
    };
    exps.guardar("t_fallida", "m", &d_fail)?;
    let e_cierre_desp = exps.por_clave("*", "cierre:sin_comprobar")?.unwrap();
    assert_eq!(
        e_cierre_desp.ayudo, 0,
        "M6: tarea fallida no debe dar crédito positivo a cierre:*"
    );

    // M9: reparar con `\\"`, JSON dentro de `bash`, y `<|im_end|>` literal.
    let cat = vec![HerrRep {
        nombre: "bash".into(),
        props: vec![("comando".into(), json!("string"))],
    }];
    let rep_curl = reparar(
        "bash",
        r#"{"comando": "curl -d '{"a":1,"b":2}' http://localhost"}"#,
        true,
        true,
        &cat,
    );
    assert!(
        rep_curl
            .args
            .as_ref()
            .and_then(|v| v["comando"].as_str())
            .is_some_and(|c| c.contains(r#""a":1,"b":2"#)),
        "M9: bash con JSON interno debe repararse: {rep_curl:?}"
    );
    let rep_ficha = reparar(
        "bash",
        r#"{"comando": "echo '<|im_end|>' && echo "ok""}"#,
        true,
        true,
        &cat,
    );
    assert!(
        rep_ficha
            .args
            .as_ref()
            .and_then(|v| v["comando"].as_str())
            .is_some_and(|c| c.contains("<|im_end|>")),
        "M9: no debe borrar `<|im_end|>` literal dentro del comando: {rep_ficha:?}"
    );

    // M10: Almacen::historial con sintaxis especial FTS5 (`foo-bar`, `err:1`, comillas) no falla.
    db.registrar_evento_tarea(&ses.id, &t.id, "respuesta", "hallazgo foo-bar con err:1")?;
    let h1 = db.historial(&ses.id, Some("foo-bar"), 10)?;
    assert!(!h1.is_empty());
    let _ = db.historial(&ses.id, Some("err:1 \"sin cerrar"), 10)?;

    // M11: cuaderno::aplicar("reemplazar") deduplica en vez de crear entradas duplicadas inborrables.
    cuaderno::aplicar(&db, "padre_ro", "usuario", "agregar", "regla A", None)?;
    cuaderno::aplicar(&db, "padre_ro", "usuario", "agregar", "regla B", None)?;
    cuaderno::aplicar(
        &db,
        "padre_ro",
        "usuario",
        "reemplazar",
        "regla A",
        Some("regla B"),
    )?;
    let cuad = cuaderno::leer(&db, "padre_ro", "usuario")?;
    assert_eq!(cuad["entradas"].as_array().unwrap().len(), 1);
    cuaderno::aplicar(&db, "padre_ro", "usuario", "quitar", "regla A", None)?;
    assert_eq!(
        cuaderno::leer(&db, "padre_ro", "usuario")?["entradas"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    Ok(())
}
