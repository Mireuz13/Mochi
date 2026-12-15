//! Pruebas de integración del Bloque 1 (`circuit_breaker`, `escritura_validada`). Las de `nucleo_jepa`
//! están en `src/oop/jepa.rs` y `tests/adaptacion_jepa.rs`.

use anyhow::Result;
use harness_vivo::{
    guardias::{CircuitBreaker, EstadoBreaker},
    mejoras,
    memoria::{
        Buscador, Codificador, FiltroFuente, podar_vectores_no_verificados, tarea_verificada,
    },
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
};
use serde_json::json;
use std::sync::Arc;
use tempfile::tempdir;

struct CodificadorStub;

impl Codificador for CodificadorStub {
    fn identidad(&self) -> &str {
        "stub-e5-v1"
    }

    fn codificar(&self, textos: &[&str], _consulta: bool) -> Result<Vec<Vec<f32>>> {
        Ok(textos
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; 8];
                if t.contains("wal") || t.contains("crc") {
                    v[0] = 1.0;
                } else if t.contains("veneno") || t.contains("fallida") {
                    v[0] = 0.98;
                    v[1] = 0.2;
                } else {
                    v[2] = 1.0;
                }
                v
            })
            .collect())
    }
}

#[test]
fn interruptores_mvp_v2_activos() {
    for nombre in [
        "guia_corte_honesta",
        "contrato_http",
        "circuit_breaker",
        "escritura_validada",
        "nucleo_jepa",
    ] {
        assert!(
            !mejoras::EXPERIMENTALES.contains(&nombre),
            "{nombre} promovida a MVP por omisión no debe seguir en EXPERIMENTALES"
        );
    }
    assert!(
        mejoras::EXPERIMENTALES.contains(&"documento_control"),
        "documento_control pasó a opt-in en MVP v4 para no envenenar el checkpoint KV turn_at en cada paso"
    );
}

#[test]
fn circuit_breaker_transiciona_cerrado_semiabierto_abierto() {
    let cb = CircuitBreaker::default();
    assert_eq!(cb.evaluar(0, 0), EstadoBreaker::Cerrado);
    assert_eq!(cb.evaluar(2, 4), EstadoBreaker::Cerrado);

    match cb.evaluar(3, 3) {
        EstadoBreaker::SemiAbierto { motivo, racha, .. } => {
            assert_eq!(motivo, "cortes_consecutivos");
            assert_eq!(racha, 3);
        }
        otro => panic!("esperaba SemiAbierto por cortes, recibí {otro:?}"),
    }

    // 6 cortes seguidos ya no abortan: siguen en aviso (el aborto por cortes es a 12).
    assert!(matches!(
        cb.evaluar(6, 6),
        EstadoBreaker::SemiAbierto {
            motivo: "cortes_consecutivos",
            racha: 6,
            ..
        }
    ));

    match cb.evaluar(12, 6) {
        EstadoBreaker::Abierto { motivo, racha, .. } => {
            assert_eq!(motivo, "cortes_consecutivos");
            assert_eq!(racha, 12);
        }
        otro => panic!("esperaba Abierto por cortes, recibí {otro:?}"),
    }

    match cb.evaluar(0, 5) {
        EstadoBreaker::SemiAbierto { motivo, racha, .. } => {
            assert_eq!(motivo, "fallos_consecutivos");
            assert_eq!(racha, 5);
        }
        otro => panic!("esperaba SemiAbierto por fallos, recibí {otro:?}"),
    }

    match cb.evaluar(0, 10) {
        EstadoBreaker::Abierto { motivo, racha, .. } => {
            assert_eq!(motivo, "fallos_consecutivos");
            assert_eq!(racha, 10);
        }
        otro => panic!("esperaba Abierto por fallos, recibí {otro:?}"),
    }
}

#[test]
fn escritura_validada_excluye_tareas_fallidas_de_indexado_y_busqueda() {
    let dir = tempdir().unwrap();
    let proyecto = dir.path().join("proyecto");
    std::fs::create_dir(&proyecto).unwrap();
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite")).unwrap();
    db.crear_raiz("p1", &proyecto, MotorConfig::Demo, 8192, false, false)
        .unwrap();
    let sesion = db.crear_sesion("p1", None).unwrap();

    // 1. Tarea exitosa con evidencia real sobre WAL/CRC.
    let t_ok = db
        .encolar(&sesion.id, "implementar wal", 10, 0, ahora(), ahora() + 600)
        .unwrap();
    let r_ok = db.reclamar(ahora(), 60).unwrap().expect("reserva ok");
    assert_eq!(r_ok.tarea.id, t_ok.id);
    db.registrar_evento_tarea(
        &sesion.id,
        &t_ok.id,
        "herramienta",
        &json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"salida":"wal crc verificado ok"}).to_string(),
    )
    .unwrap();
    db.completar(&r_ok, "respuesta", "wal crc listo", true, 0)
        .unwrap();

    // 2. Tarea fallida (envenenamiento con texto similar sobre WAL/CRC).
    let t_fail = db
        .encolar(&sesion.id, "intento fallido", 1, 0, ahora(), ahora() + 600)
        .unwrap();
    let r_fail = db.reclamar(ahora(), 60).unwrap().expect("reserva fail");
    assert_eq!(r_fail.tarea.id, t_fail.id);
    db.registrar_evento_tarea(
        &sesion.id,
        &t_fail.id,
        "herramienta",
        &json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"salida":"veneno wal crc fallida"}).to_string(),
    )
    .unwrap();
    // Paso 1 de max_pasos=1 sin finalizar -> tarea pasa a `fallida`.
    db.completar(
        &r_fail,
        "fallo_herramienta",
        r#"{"error":"fallo"}"#,
        false,
        0,
    )
    .unwrap();

    assert!(tarea_verificada(&db, &t_ok.id).unwrap());
    assert!(!tarea_verificada(&db, &t_fail.id).unwrap());

    let buscador = Buscador::nuevo(Arc::new(CodificadorStub), 0.5).unwrap();
    let _ = buscador.indexar(&db, &sesion.id, 32).unwrap();

    let res = buscador
        .buscar(&db, &sesion.id, "wal crc", None, 10)
        .unwrap();
    assert!(
        res.hallazgos
            .iter()
            .any(|h| h.texto.contains("wal crc verificado")),
        "debe recuperar la trayectoria verificada"
    );
    assert!(
        res.hallazgos.iter().all(|h| !h.texto.contains("veneno")),
        "escritura_validada no debe devolver eventos de tareas fallidas: {:?}",
        res.hallazgos
    );

    let cands = buscador
        .buscar_conocimiento(&db, &sesion.id, "wal crc", FiltroFuente::Todos, 20)
        .unwrap();
    assert!(cands.iter().all(|c| !c.texto.contains("veneno")));

    // Poda explícita no falla y mantiene el índice limpio.
    let podados = podar_vectores_no_verificados(&db, &sesion.id).unwrap();
    assert_eq!(podados, 0);
}
