//! `adaptacion_film` de punta a punta: tareas en SQLite → aprende al cerrar → cambia la predicción siguiente.

use harness_vivo::{
    oop::{
        adaptador_regimen::EstadoAdaptador,
        jepa::{anticipa_bucle, aprender_de_tarea, predecir},
    },
    persistencia::Almacen,
    tipos::{MotorConfig, Tarea, ahora},
};
use serde_json::json;

/// 24 pasos: edita, compila con error, y sigue leyendo con el error abierto.
fn tarea_atascada(db: &mut Almacen, sesion: &str, n: usize) -> Tarea {
    let t = db
        .encolar(sesion, &format!("tarea {n}"), 48, 0, ahora(), ahora() + 600)
        .unwrap();
    for paso in 0..24 {
        let (tipo, v) = match paso % 4 {
            0 => (
                "herramienta",
                json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/a.rs"},"salida":"ok","huella":format!("e{paso}")}),
            ),
            1 => (
                "fallo_herramienta",
                json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"error":"error[E0425]: no existe\nerror: could not compile","huella":"c"}),
            ),
            _ => (
                "herramienta",
                json!({"nombre":"leer_archivo","argumentos":{"ruta":"src/a.rs"},"salida":"x","huella":format!("l{paso}")}),
            ),
        };
        db.registrar_evento_tarea(sesion, &t.id, tipo, &v.to_string())
            .unwrap();
    }
    let mut t = db.tarea(&t.id).unwrap();
    t.paso = 24;
    t
}

#[test]
fn aprende_al_cerrar_tareas_y_corrige_la_prediccion_siguiente() {
    // Esta prueba es de la v1: `cargo test` prende todas las experimentales (`.cargo/config.toml`), así que se apaga
    // la v2, que tiene su propia prueba. Único test de este binario: nadie lee los interruptores antes.
    unsafe { std::env::set_var("HARNESS_VIVO_DESACTIVAR", "jepa_adaptador_v2") };
    let dir = tempfile::tempdir().unwrap();
    let proyecto = dir.path().join("p");
    std::fs::create_dir(&proyecto).unwrap();
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite")).unwrap();
    db.crear_raiz("p1", &proyecto, MotorConfig::Demo, 8192, false, false)
        .unwrap();
    let sesion = db.crear_sesion("p1", None).unwrap().id;

    let nueva = tarea_atascada(&mut db, &sesion, 0);
    let antes = predecir(&db, &nueva).unwrap().unwrap().probabilidades;
    let mut ultima = String::new();
    for n in 1..=40 {
        ultima = tarea_atascada(&mut db, &sesion, n).id;
        aprender_de_tarea(&db, &ultima).unwrap();
    }
    let despues = predecir(&db, &nueva).unwrap().unwrap().probabilidades;
    assert!(
        despues[3] > antes[3],
        "tras 40 tareas atascadas debe subir la probabilidad de atasco: {antes:?} -> {despues:?}"
    );
    assert!((despues.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    // Cerrar dos veces la misma tarea no enseña dos veces.
    aprender_de_tarea(&db, &ultima).unwrap();
    let guardados = db.recientes_tarea(&ultima, "adaptador_jepa", 9).unwrap();
    assert_eq!(guardados.len(), 1);
    let estado: EstadoAdaptador = serde_json::from_str(&guardados[0].contenido).unwrap();
    assert_eq!((estado.modelo.as_str(), estado.tareas), ("demo", 40));
    // Cada modelo y cada red parten de cero.
    assert_eq!(
        EstadoAdaptador::de(&db, "demo", &estado.red).unwrap(),
        estado
    );
    assert_eq!(
        EstadoAdaptador::de(&db, "otro", &estado.red)
            .unwrap()
            .tareas,
        0
    );
    assert_eq!(
        EstadoAdaptador::de(&db, "demo", "otra red").unwrap().tareas,
        0
    );

    // Deja una señal por paso aunque el contexto se prepare dos veces.
    assert!(!anticipa_bucle(&db, &nueva).unwrap());
    assert!(!anticipa_bucle(&db, &nueva).unwrap());
    let senales = db.recientes_tarea(&nueva.id, "senal_jepa", 9).unwrap();
    assert_eq!(senales.len(), 1);
    assert!(
        senales[0].contenido.contains("\"frena\":false"),
        "{}",
        senales[0].contenido
    );
}
