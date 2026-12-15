//! Compuerta MDL de experiencias de punta a punta (proceso propio: fija HARNESS_VIVO_EXPERIENCIA sin tocar otras
//! pruebas). `.cargo/config.toml` enciende todas las experimentales: `experiencia`, `habilidad` y `memoria_mdl`.
use anyhow::Result;
use harness_vivo::{
    contexto::Politica,
    experiencia::Experiencias,
    motor::{FabricaMotores, Futuro, Motor, Solicitud},
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use serde_json::json;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Clone, Default)]
struct Espia {
    prompts: Arc<Mutex<Vec<String>>>,
}

impl FabricaMotores for Espia {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for Espia {
    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            self.prompts.lock().unwrap().push(s.prompt.to_owned());
            Ok(json!({"accion":"finalizar","respuesta":"listo"}).to_string())
        })
    }
}

#[tokio::test]
async fn la_compuerta_mdl_filtra_lo_que_llega_al_prompt() -> Result<()> {
    let base = tempfile::tempdir()?;
    let ruta_exp = base.path().join("exp.sqlite");
    // SAFETY: este binario de prueba tiene una sola prueba; nadie más lee el entorno en paralelo.
    unsafe { std::env::set_var("HARNESS_VIVO_EXPERIENCIA", &ruta_exp) };
    assert!(
        harness_vivo::mejoras::activa("memoria_mdl"),
        "la prueba supone ACTIVAR=todas"
    );

    drop(Experiencias::abrir_en(&ruta_exp)?); // crea el esquema (y migra columnas)
    let c = rusqlite::Connection::open(&ruta_exp)?;
    let t = ahora();
    let mala = format!("RECETA-MALA {}", "paso frágil y verboso; ".repeat(12));
    let nueva_larga = format!("NUEVA-LARGA {}", "sin evidencia todavía; ".repeat(20));
    // vista/ayudo para la compuerta v1 y n_eff/k_eff (γ = 0,95) para memoria_bf: las dos deben dar lo mismo aquí.
    for (clave, texto, vista, ayudo, n_eff, k_eff) in [
        ("estrategia:mala", mala.as_str(), 2, 0, 1.95, 0.0),
        (
            "estrategia:buena",
            "LECCION-PROBADA corre cargo test antes de cerrar",
            5,
            5,
            4.524,
            4.524,
        ),
        ("estrategia:nueva", nueva_larga.as_str(), 0, 0, 0.0, 0.0),
    ] {
        c.execute(
            "INSERT INTO experiencias(modelo,clave,tipo,lenguaje,texto,vista,ayudo,n_eff,k_eff,creada,actualizada)
             VALUES('demo',?1,'estrategia','general',?2,?3,?4,?5,?6,?7,?7)",
            rusqlite::params![clave, texto, vista, ayudo, n_eff, k_eff, t],
        )?;
    }
    drop(c);

    let proyecto = base.path().join("proyecto");
    std::fs::create_dir(&proyecto)?;
    let mut db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
    db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, false, false)?;
    let sesion = db.crear_sesion("raiz", None)?.id;
    db.encolar(
        &sesion,
        "Ordena las notas del proyecto.",
        6,
        3,
        ahora(),
        ahora() + 600,
    )?;

    let espia = Espia::default();
    let w = Trabajador::nuevo(
        Arc::new(espia.clone()),
        Politica::nueva(None, 100)?,
        Duration::from_secs(3),
    )?;
    w.procesar_uno(&mut db).await?.expect("no había tarea");

    let prompts = espia.prompts.lock().unwrap();
    let primero = prompts.first().expect("el modelo no recibió ningún prompt");
    assert!(
        primero.contains("LECCION-PROBADA"),
        "falta la lección probada:\n{primero}"
    );
    assert!(
        !primero.contains("RECETA-MALA"),
        "entró la receta que falló 2 de 2"
    );
    assert!(
        !primero.contains("NUEVA-LARGA"),
        "entró una lección larga sin evidencia"
    );
    Ok(())
}
