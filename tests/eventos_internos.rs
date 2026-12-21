//! Los volcados internos de JEPA (`jepa_bloques`) y de la memoria del mundo (`mundo`) no entran en
//! «Eventos recientes». En el brazo «mundo» del proyecto Pampa (repeticiones del 19-12) cada pedido
//! desde el turno 2 llevaba unos 2 KB de JSON crudo de estos eventos.
use anyhow::Result;
use harness_vivo::{
    contexto::{Politica, preparar},
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
};
use std::fs;

#[test]
fn los_volcados_de_jepa_y_del_mundo_no_entran_en_eventos_recientes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let proy = dir.path().join("proy");
    fs::create_dir_all(&proy)?;
    let db = Almacen::abrir(&dir.path().join("db.sqlite"))?;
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
    let previa = db.encolar(&sesion.id, "turno anterior", 4, 0, ahora(), ahora() + 600)?;
    db.registrar_evento_tarea(&sesion.id, &previa.id, "respuesta", "RESPUESTA_VISIBLE")?;
    db.registrar_evento_tarea(
        &sesion.id,
        &previa.id,
        "jepa_bloques",
        r#"{"final":true,"hasta":170,"marca":"VOLCADO_JEPA"}"#,
    )?;
    db.registrar_evento_tarea(
        &sesion.id,
        &previa.id,
        "mundo",
        r#"{"memoria":{"bloques":10,"marca":"VOLCADO_MUNDO"}}"#,
    )?;
    let t = db.encolar(&sesion.id, "turno nuevo", 90, 0, ahora(), ahora() + 600)?;
    let ctx = preparar(&db, &Politica::nueva(None, 100)?, &t)?;
    assert!(ctx.prompt.contains("RESPUESTA_VISIBLE"), "{}", ctx.prompt);
    assert!(!ctx.prompt.contains("VOLCADO_JEPA"), "{}", ctx.prompt);
    assert!(!ctx.prompt.contains("VOLCADO_MUNDO"), "{}", ctx.prompt);
    Ok(())
}
