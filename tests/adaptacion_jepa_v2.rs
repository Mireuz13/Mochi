//! `jepa_adaptador_v2` de punta a punta: con el interruptor, aprende al cerrar tareas con su propio estado y en pocas
//! tareas corrige la predicción siguiente. Archivo aparte porque los interruptores se leen una vez por proceso.

use harness_vivo::{
    oop::{
        adaptador_regimen_v2::AdaptadorV2,
        jepa::{aprender_de_tarea, predecir},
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
fn con_el_interruptor_aprende_en_pocas_tareas_y_guarda_su_propio_estado() {
    // `cargo test` ya prende todas las experimentales (`.cargo/config.toml`); se fija igual para no depender de eso.
    // Único test de este binario: nadie más lee los interruptores antes.
    unsafe { std::env::set_var("HARNESS_VIVO_ACTIVAR", "jepa_adaptador_v2") };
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
    for n in 1..=3 {
        ultima = tarea_atascada(&mut db, &sesion, n).id;
        aprender_de_tarea(&db, &ultima).unwrap();
    }
    let despues = predecir(&db, &nueva).unwrap().unwrap().probabilidades;
    assert!(
        despues[3] > antes[3] + 0.05,
        "tras 3 tareas atascadas debe subir la probabilidad de atasco: {antes:?} -> {despues:?}"
    );
    assert!((despues.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    // Una vez por tarea, en su propio evento; la v1 no se toca.
    aprender_de_tarea(&db, &ultima).unwrap();
    let guardados = db.recientes_tarea(&ultima, "adaptador_jepa_v2", 9).unwrap();
    assert_eq!(guardados.len(), 1);
    assert!(
        db.recientes_tarea(&ultima, "adaptador_jepa", 9)
            .unwrap()
            .is_empty()
    );
    let estado: AdaptadorV2 = serde_json::from_str(&guardados[0].contenido).unwrap();
    assert_eq!((estado.modelo.as_str(), estado.tareas), ("demo", 3));
    assert_eq!(AdaptadorV2::de(&db, "otro", &estado.red).unwrap().tareas, 0);
}
