//! Pruebas de integración end-to-end del `LaboratorioEfimero`:
//! - El `Trabajador` principal invoca `ensayar_en_laboratorio`: toda la depuración con fallos
//!   intermedios ocurre en `lab.sqlite` y copia aislada (`bwrap`), sin contaminar los eventos ni
//!   el historial del padre (`user_version = 12` preservado), y luego el padre escribe la solución
//!   limpia en el árbol real.
//! - Promoción atómica (`promover: true`, `optimizar: true`) con checkpoints en la base del padre,
//!   limpieza de residuos debug, bloqueo de recursión anidada y registro bajo demanda en servidor.

use anyhow::Result;
use harness_vivo::{
    checkpoints,
    contexto::Politica,
    mcp::RegistroMcp,
    mejoras,
    motor::{FabricaMotores, Futuro, Motor, Solicitud},
    persistencia::Almacen,
    servidor::EstadoServidor,
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::TempDir;

#[derive(Clone)]
struct MotorEnrutado {
    padre: Arc<Mutex<VecDeque<String>>>,
    lab: Arc<Mutex<VecDeque<String>>>,
}

impl FabricaMotores for MotorEnrutado {
    fn crear(&self, _cfg: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for MotorEnrutado {
    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        let es_lab =
            s.prompt.contains("SUB-CONTEXTO EFÍMERO") || s.prompt.contains("PASADA DE LIMPIEZA");
        let cola = if es_lab {
            Arc::clone(&self.lab)
        } else {
            Arc::clone(&self.padre)
        };
        Box::pin(async move {
            let salida = cola.lock().unwrap().pop_front().unwrap_or_else(|| {
                json!({"accion": "finalizar", "respuesta": "completado"}).to_string()
            });
            Ok(salida)
        })
    }
}

fn llamada(nombre: &str, argumentos: Value) -> String {
    json!({
        "accion": "herramienta",
        "nombre": nombre,
        "argumentos": argumentos
    })
    .to_string()
}

fn respuesta(texto: &str) -> String {
    json!({
        "accion": "finalizar",
        "respuesta": texto
    })
    .to_string()
}

fn tempdir_en_home() -> Result<TempDir> {
    let base = PathBuf::from(std::env::var("HOME")?).join(".cache/harness-vivo/lab-tests");
    fs::create_dir_all(&base)?;
    Ok(tempfile::Builder::new()
        .prefix("it-lab-")
        .tempdir_in(&base)?)
}

#[tokio::test]
async fn worker_explora_y_depura_en_subcontexto_efimero_sin_manchar_contexto_principal()
-> Result<()> {
    if !harness_vivo::aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return Ok(());
    }
    assert!(mejoras::EXPERIMENTALES.contains(&"laboratorio_efimero"));
    assert!(mejoras::activa("laboratorio_efimero"));

    let dir = tempdir_en_home()?;
    let proyecto = dir.path().join("proyecto");
    fs::create_dir_all(&proyecto)?;
    fs::write(proyecto.join("calc.py"), "def fib(n):\n    return 0\n")?;
    let db_path = dir.path().join("estado.sqlite");
    let mut db = Almacen::abrir(&db_path)?;
    db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 32_768, true, false)?;
    let sesion = db.crear_sesion("raiz", None)?.id;

    // El sub-contexto comete 1 intento fallido en `bash` (ruido de depuración) y luego acierta.
    let cola_lab = VecDeque::from([
        llamada(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def fib(n):\n    return n - 1  # intento roto\n"}),
        ),
        llamada(
            "bash",
            json!({"comando": "python3 -c 'import calc; assert calc.fib(6)==8, \"FALLO_RUIDOSO_DE_PRUEBA\"'"}),
        ),
        llamada(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"}),
        ),
        llamada(
            "bash",
            json!({"comando": "python3 -c 'import calc; assert calc.fib(6)==8'"}),
        ),
        respuesta("Causa raíz: fib devolvía 0; solución iterativa O(n) verificada."),
    ]);

    // El padre: 1) delega exploración/depuración al laboratorio (`promover: false`),
    // 2) escribe la solución limpia real tras ver el informe destilado, 3) verifica y cierra.
    let cola_padre = VecDeque::from([
        llamada(
            "ensayar_en_laboratorio",
            json!({
                "objetivo": "Implementa fib(n) y comprueba fib(6)==8",
                "verificacion": "python3 -c 'import calc; assert calc.fib(6)==8'",
                "promover": false,
                "max_pasos": 6
            }),
        ),
        llamada(
            "escribir_archivo",
            json!({
                "ruta": "calc.py",
                "contenido": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
            }),
        ),
        llamada(
            "bash",
            json!({"comando": "python3 -c 'import calc; assert calc.fib(6)==8'"}),
        ),
        respuesta(
            "Implementé fib(n) iterativo verificado en calc.py tras depurarlo en el laboratorio efímero.",
        ),
    ]);

    let fabrica = Arc::new(MotorEnrutado {
        padre: Arc::new(Mutex::new(cola_padre)),
        lab: Arc::new(Mutex::new(cola_lab)),
    });

    let t_init = db.encolar(
        &sesion,
        "Arregla calc.py para que fib(6)==8",
        10,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let worker = Trabajador::nuevo(fabrica, Politica::nueva(None, 50)?, Duration::from_secs(60))?;
    let mut res = t_init;
    for _ in 0..16 {
        let Some(t_act) = worker.procesar_uno(&mut db).await? else {
            break;
        };
        res = t_act;
        if matches!(res.estado.as_str(), "completa" | "fallida" | "agotada") {
            break;
        }
    }
    assert_eq!(res.estado, "completa");

    // 1. El archivo real contiene la solución limpia final.
    let final_py = fs::read_to_string(proyecto.join("calc.py"))?;
    assert!(final_py.contains("for _ in range(n):"));

    // 2. El historial SQLite del PADRE NO contiene el ruido intermedio del sub-contexto.
    let eventos_padre = db.historial(&sesion, None, 100)?;
    assert!(
        eventos_padre
            .iter()
            .all(|e| !e.contenido.contains("FALLO_RUIDOSO_DE_PRUEBA")),
        "el ruido de depuración del sub-contexto no debe manchar la base ni el contexto del padre"
    );
    assert!(
        eventos_padre
            .iter()
            .all(|e| !e.contenido.contains("intento roto")),
        "los intentos fallidos del laboratorio no deben aparecer en el padre"
    );
    assert!(
        eventos_padre
            .iter()
            .any(|e| e.contenido.contains("ensayar_en_laboratorio")
                && e.contenido.contains("verificacion_ok=true")
                && e.contenido.contains("promovido=false")),
        "el padre debe recibir únicamente el informe destilado del laboratorio"
    );

    // 3. `user_version = 12` preservado sin migraciones.
    let conn = rusqlite::Connection::open(&db_path)?;
    let v: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    assert_eq!(v, 12);

    Ok(())
}

#[tokio::test]
async fn worker_promueve_limpio_con_checkpoint_bloquea_recursion_y_registra_en_servidor()
-> Result<()> {
    if !harness_vivo::aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return Ok(());
    }
    let dir = tempdir_en_home()?;
    let proyecto = dir.path().join("proyecto2");
    fs::create_dir_all(&proyecto)?;
    fs::write(proyecto.join("m.py"), "def triple(x):\n    return x\n")?;
    let db_path = dir.path().join("estado2.sqlite");
    let mut db = Almacen::abrir(&db_path)?;
    db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 32_768, true, false)?;
    let sesion = db.crear_sesion("raiz", None)?.id;

    // Pasada 1 del lab deja `# breakpoint()`; pasada 2 (limpieza) lo elimina y pasa en verde.
    let cola_lab = VecDeque::from([
        llamada(
            "escribir_archivo",
            json!({"ruta": "m.py", "contenido": "def triple(x):\n    # breakpoint()\n    return x * 3\n"}),
        ),
        llamada(
            "bash",
            json!({"comando": "python3 -c 'import m; assert m.triple(4)==12'"}),
        ),
        respuesta("Arreglado en primera pasada"),
        // Pasada de limpieza (`LimpiarYPromover`):
        llamada(
            "escribir_archivo",
            json!({"ruta": "m.py", "contenido": "def triple(x):\n    return x * 3\n"}),
        ),
        llamada(
            "bash",
            json!({"comando": "python3 -c 'import m; assert m.triple(4)==12'"}),
        ),
        respuesta("Solución limpia sin residuos de depuración"),
    ]);

    let cola_padre = VecDeque::from([
        llamada(
            "ensayar_en_laboratorio",
            json!({
                "objetivo": "Haz que triple(4)==12",
                "verificacion": "python3 -c 'import m; assert m.triple(4)==12'",
                "promover": true,
                "optimizar": true,
                "max_pasos": 6
            }),
        ),
        respuesta("Promoví la solución limpia y verificada desde el laboratorio efímero."),
    ]);

    let fabrica = Arc::new(MotorEnrutado {
        padre: Arc::new(Mutex::new(cola_padre)),
        lab: Arc::new(Mutex::new(cola_lab)),
    });

    let t_init = db.encolar(
        &sesion,
        "Corrige m.py usando el laboratorio con promoción limpia",
        6,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let worker = Trabajador::nuevo(fabrica, Politica::nueva(None, 50)?, Duration::from_secs(60))?;
    let mut res = t_init;
    for _ in 0..10 {
        let Some(t_act) = worker.procesar_uno(&mut db).await? else {
            break;
        };
        res = t_act;
        if matches!(res.estado.as_str(), "completa" | "fallida" | "agotada") {
            break;
        }
    }
    assert_eq!(res.estado, "completa");

    // El archivo real se promovió limpio, sin `# breakpoint()`.
    assert_eq!(
        fs::read_to_string(proyecto.join("m.py"))?,
        "def triple(x):\n    return x * 3\n"
    );

    // Se capturó checkpoint previo en SQLite del padre antes de sobrescribir `m.py`.
    let cps = checkpoints::listar(&db, &res.id, 20)?;
    assert!(
        cps.iter()
            .any(|c| c.herramienta == "laboratorio_efimero" && c.ruta == "m.py"),
        "la promoción debe registrar checkpoint en la base del padre: {cps:?}"
    );

    // Anti-recursión: un `Trabajador::en_laboratorio(true)` rechaza `ensayar_en_laboratorio`.
    let fabrica_rec = Arc::new(MotorEnrutado {
        padre: Arc::new(Mutex::new(VecDeque::from([
            llamada(
                "ensayar_en_laboratorio",
                json!({"objetivo": "intento recursivo"}),
            ),
            respuesta("entendido, sin recursión"),
        ]))),
        lab: Arc::new(Mutex::new(VecDeque::new())),
    });
    let sesion2 = db.crear_sesion("raiz", None)?.id;
    let t2_init = db.encolar(
        &sesion2,
        "probar antirecursion",
        4,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let worker_anidado = Trabajador::nuevo(
        fabrica_rec,
        Politica::nueva(None, 50)?,
        Duration::from_secs(30),
    )?
    .en_laboratorio(true);
    let mut r2 = t2_init;
    for _ in 0..6 {
        let Some(t_act) = worker_anidado.procesar_uno(&mut db).await? else {
            break;
        };
        r2 = t_act;
        if matches!(r2.estado.as_str(), "completa" | "fallida" | "agotada") {
            break;
        }
    }
    assert_eq!(r2.estado, "completa");
    assert!(
        db.historial(&sesion2, None, 20)?
            .iter()
            .any(|e| e.contenido.contains("laboratorio efímero anidado"))
    );

    // Registro en servidor: `ensayar_en_laboratorio` existe en catálogo pero INACTIVA por omisión (0 impacto KV).
    let estado = EstadoServidor::nuevo(db_path, proyecto, Arc::new(RegistroMcp::vacio()));
    let todas = estado.catalogo.listar_todas();
    assert!(
        todas
            .iter()
            .any(|h| h.nombre == "ensayar_en_laboratorio" && !h.activa),
        "ensayar_en_laboratorio debe registrarse inactiva (carga bajo demanda)"
    );

    Ok(())
}
