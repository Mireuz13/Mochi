//! Pruebas de regresión para el perfil congelado **MVP v4** (velocidad + retención de contexto en tareas largas):
//! 1. Las 6 mejoras promovidas a MVP v4 (`fijar_spec`, `ventana_proporcional`, `chequeo_tras_edicion`,
//!    `cierre_oportuno`, `aviso_plazo`, `contrato_ejemplos`) están fuera de `EXPERIMENTALES` (activas por omisión).
//! 2. En una tarea larga de 75 pasos con retiro de ventana, `SPEC.md` permanece fijada al frente de
//!    `pasos_nativos` y el resumen de pasos retirados conserva archivos modificados y última verificación.
//! 3. El loteo multiarchivo (`escribir_archivo`/`editar_archivo` en archivos distintos) se ejecuta en
//!    un solo turno del modelo, captura checkpoints por archivo y corre diagnóstico solo al final del lote.
//! 4. `contrato::gets_200` y `contrato::posts_sin_cuerpo` reconocen tablas Markdown (`| \`GET /...\` |`).

use anyhow::Result;
use harness_vivo::{
    checkpoints,
    contexto::{self, Politica},
    contrato, mejoras,
    motor::{FabricaMotores, Futuro, Motor, Solicitud},
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use serde_json::json;
use std::{
    collections::VecDeque,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::TempDir;

#[test]
fn mvp_v4_promueve_velocidad_y_retencion_de_contexto_por_omision() {
    for nombre in [
        "fijar_spec",
        "ventana_proporcional",
        "chequeo_tras_edicion",
        "cierre_oportuno",
        "aviso_plazo",
        "contrato_ejemplos",
    ] {
        assert!(
            mejoras::MEJORAS.iter().any(|(n, _)| *n == nombre),
            "falta {nombre} en MEJORAS"
        );
        assert!(
            !mejoras::EXPERIMENTALES.contains(&nombre),
            "{nombre} promovida a MVP v4 no debe seguir en EXPERIMENTALES"
        );
    }
    // Las estrictamente experimentales (y documento_control, retirado a opt-in en MVP v4 por KV cache) permanecen apagadas en MVP.
    for exp in [
        "documento_control",
        "orquestador_plan",
        "departamentos_profundos",
        "rag_reranker",
        "laboratorio_efimero",
    ] {
        assert!(
            mejoras::EXPERIMENTALES.contains(&exp),
            "{exp} debe seguir en EXPERIMENTALES"
        );
    }
}

#[test]
fn tarea_larga_de_75_pasos_retira_ventana_sin_perder_spec_ni_mapa_de_archivos() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let proyecto = dir.path().join("proyecto");
    fs::create_dir_all(&proyecto)?;
    fs::write(
        proyecto.join("SPEC.md"),
        "# spec_larga\nRequisito crítico temprano: el campo `code` debe ser texto Base62.\n",
    )?;
    let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    db.crear_raiz(
        "raiz",
        &proyecto,
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:28081".into(),
            modelo: "qwen4-hpd7".into(),
        },
        131_072,
        true,
        false,
    )?;
    let sesion = db.crear_sesion("raiz", None)?.id;
    let tarea = db.encolar(
        &sesion,
        "Implementa spec_larga sin perder requisitos",
        90,
        0,
        ahora(),
        ahora() + 3600,
    )?;

    // Paso 1: lectura de SPEC.md al comienzo de la tarea.
    let spec_id = db.registrar_evento_tarea(
        &sesion,
        &tarea.id,
        "herramienta",
        &json!({
            "nombre": "leer_archivo",
            "argumentos": {"ruta": "SPEC.md"},
            "salida": "1\t# spec_larga\n2\tRequisito crítico temprano: el campo `code` debe ser texto Base62.\n"
        })
        .to_string(),
    )?;

    // Paso 2: edición de código y comprobación verde temprana (caerán en la zona retirada).
    db.registrar_evento_tarea(
        &sesion,
        &tarea.id,
        "herramienta",
        &json!({
            "nombre": "escribir_archivo",
            "argumentos": {"ruta": "src/codec.rs", "contenido": "pub fn base62() {}"},
            "salida": "creado: ./src/codec.rs (1 líneas)"
        })
        .to_string(),
    )?;
    db.registrar_evento_tarea(
        &sesion,
        &tarea.id,
        "herramienta",
        &json!({
            "nombre": "bash",
            "argumentos": {"comando": "cargo test"},
            "salida": "test result: ok. 8 passed; 0 failed;"
        })
        .to_string(),
    )?;

    // 72 pasos intermedios para forzar retiro de ventana (`PASOS_NATIVOS_MAX` / `VENTANA_TOPE_PASOS`).
    for i in 0..72 {
        db.registrar_evento_tarea(
            &sesion,
            &tarea.id,
            "herramienta",
            &json!({
                "nombre": "leer_archivo",
                "argumentos": {"ruta": format!("src/mod_{i}.rs")},
                "salida": format!("pub fn f_{i}() -> i32 {{ {i} }}")
            })
            .to_string(),
        )?;
    }

    let pol = Politica::nueva(None, 50)?;
    let ctx = contexto::preparar(&db, &pol, &tarea)?;

    assert!(
        ctx.ventana_inicio > 0,
        "una tarea de 75 pasos debe retirar el bloque antiguo"
    );
    // 1. `SPEC.md` sigue fijada en `fijados_retiro` (no se perdió el contexto al retirar ventana).
    assert_eq!(
        ctx.fijados_retiro.first().copied(),
        Some(spec_id),
        "SPEC.md debe seguir fijada tras retirar ventana en tarea larga"
    );
    // 2. El resumen de pasos retirados conserva el archivo modificado y la última comprobación. Con la
    // especificación fijada va después de ella, como aviso antes del primer paso que sigue.
    let visto = std::iter::once(ctx.prompt.as_str())
        .chain(ctx.avisos_previos())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        visto.contains("src/codec.rs"),
        "el resumen de pasos retirados debe conservar archivos modificados: {visto}"
    );
    assert!(
        visto.contains("cargo test"),
        "el resumen de pasos retirados debe conservar última comprobación"
    );
    Ok(())
}

#[derive(Clone)]
struct MotorLote {
    turnos: Arc<Mutex<VecDeque<(String, Vec<harness_vivo::tipos::Decision>)>>>,
    llamadas_llm: Arc<Mutex<usize>>,
    convs: Arc<Mutex<Vec<harness_vivo::motor::ConversacionNativa>>>,
}

impl FabricaMotores for MotorLote {
    fn crear(&self, _cfg: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for MotorLote {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move { Ok(json!({"accion": "finalizar", "respuesta": "ok"}).to_string()) })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        _s: Solicitud<'a>,
        _max_salida: Option<u32>,
        conv: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        let turnos = Arc::clone(&self.turnos);
        let llamadas = Arc::clone(&self.llamadas_llm);
        let convs = Arc::clone(&self.convs);
        let conv_clon = conv.clone();
        Box::pin(async move {
            let n = {
                let mut g = llamadas.lock().unwrap();
                *g += 1;
                *g
            };
            convs.lock().unwrap().push(conv_clon);
            let (texto, en_cola) = turnos.lock().unwrap().pop_front().unwrap_or_else(|| {
                (
                    json!({"accion": "finalizar", "respuesta": "listo"}).to_string(),
                    Vec::new(),
                )
            });
            let es_lote = !en_cola.is_empty();
            Ok(harness_vivo::motor::RespuestaAcotada {
                texto,
                aviso: es_lote.then(|| {
                    format!(
                        "2 {}: escribir_archivo b.py | escribir_archivo c.py",
                        "escrituras adicionales en cola"
                    )
                }),
                en_cola,
                orden_argumentos: if es_lote {
                    vec!["ruta".into(), "contenido".into()]
                } else {
                    Vec::new()
                },
                orden_argumentos_cola: if es_lote {
                    vec![
                        vec!["ruta".into(), "contenido".into()],
                        vec!["ruta".into(), "contenido".into()],
                    ]
                } else {
                    Vec::new()
                },
                entrada: Some(1500),
                entrada_cache: Some(1200),
                salida: Some(200),
                razonamiento: Some(40),
                razonamiento_texto: (n == 1)
                    .then(|| "Creo a.py, b.py y c.py en un solo lote.".into()),
                ..Default::default()
            })
        })
    }
}

fn tempdir_en_home() -> Result<TempDir> {
    let base = PathBuf::from(std::env::var("HOME")?).join(".cache/harness-vivo/lab-tests");
    fs::create_dir_all(&base)?;
    Ok(tempfile::Builder::new().prefix("mvp4-").tempdir_in(&base)?)
}

#[tokio::test]
async fn lote_multiarchivo_escribe_tres_modulos_en_un_solo_turno_llm_con_checkpoints() -> Result<()>
{
    let dir = tempdir_en_home()?;
    let proyecto = dir.path().join("proy");
    fs::create_dir_all(&proyecto)?;
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    db.crear_raiz(
        "raiz",
        &proyecto,
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:28081".into(),
            modelo: "qwen4-hpd7".into(),
        },
        32_768,
        true,
        false,
    )?;
    let sesion = db.crear_sesion("raiz", None)?.id;

    let llamadas_llm = Arc::new(Mutex::new(0usize));
    let cola_lote = vec![
        harness_vivo::tipos::Decision::Herramienta {
            nombre: "escribir_archivo".into(),
            argumentos: json!({"ruta": "b.py", "contenido": "def b():\n    return 2\n"}),
        },
        harness_vivo::tipos::Decision::Herramienta {
            nombre: "escribir_archivo".into(),
            argumentos: json!({"ruta": "c.py", "contenido": "def c():\n    return 3\n"}),
        },
    ];
    let turnos = VecDeque::from([
        (
            json!({
                "accion": "herramienta",
                "nombre": "escribir_archivo",
                "argumentos": {"ruta": "a.py", "contenido": "def a():\n    return 1\n"}
            })
            .to_string(),
            cola_lote,
        ),
        (
            json!({
                "accion": "herramienta",
                "nombre": "bash",
                "argumentos": {"comando": "python3 -m py_compile a.py b.py c.py && python3 -c 'import a,b,c; assert a.a()+b.b()+c.c()==6'"}
            })
            .to_string(),
            Vec::new(),
        ),
        (
            json!({"accion": "finalizar", "respuesta": "tres módulos escritos y probados"}).to_string(),
            Vec::new(),
        ),
    ]);

    let convs = Arc::new(Mutex::new(Vec::new()));
    let fabrica = Arc::new(MotorLote {
        turnos: Arc::new(Mutex::new(turnos)),
        llamadas_llm: Arc::clone(&llamadas_llm),
        convs: Arc::clone(&convs),
    });

    let t = db.encolar(
        &sesion,
        "crea a.py, b.py y c.py",
        12,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let w = Trabajador::nuevo(fabrica, Politica::nueva(None, 50)?, Duration::from_secs(60))?
        .con_compuertas(harness_vivo::guardias::CadenaCierre::estandar());
    let mut ult = t;
    for _ in 0..8 {
        let Some(act) = w.procesar_uno(&mut db).await? else {
            break;
        };
        ult = act;
        if matches!(ult.estado.as_str(), "completa" | "fallida" | "agotada") {
            break;
        }
    }
    assert_eq!(ult.estado, "completa");
    assert!(proyecto.join("a.py").is_file());
    assert!(proyecto.join("b.py").is_file());
    assert!(proyecto.join("c.py").is_file());
    // 3 archivos + 1 bash + 1 cierre = 5 pasos ejecutados en solo 3 llamadas al LLM!
    assert_eq!(
        *llamadas_llm.lock().unwrap(),
        3,
        "los 3 escribir_archivo deben haberse drenado en 1 sola llamada LLM"
    );
    let cps = checkpoints::listar(&db, &ult.id, 10)?;
    assert_eq!(
        cps.len(),
        3,
        "cada archivo del lote debe registrar checkpoint"
    );
    // En la llamada LLM #2 (tras drenar el lote limpio de 3 escrituras), los 3 pasos comparten `lote_id`,
    // preservan `razonamiento` + `orden_argumentos = ["ruta","contenido"]`, y NO hay `aviso_final` efímero.
    let convs_v = convs.lock().unwrap();
    assert_eq!(convs_v.len(), 3);
    let conv2 = &convs_v[1];
    assert_eq!(
        conv2.pasos.len(),
        3,
        "los 3 archivos deben estar en pasos nativos"
    );
    let lid0 = conv2.pasos[0]
        .lote_id
        .expect("debe vincular lote_id a la decisión");
    assert!(
        conv2.pasos.iter().all(|p| p.lote_id == Some(lid0)),
        "los 3 pasos del lote deben compartir lote_id para agruparse en un solo assistant"
    );
    assert_eq!(
        conv2.pasos[0].razonamiento.as_deref(),
        Some("Creo a.py, b.py y c.py en un solo lote.")
    );
    assert!(
        conv2
            .pasos
            .iter()
            .all(|p| p.orden_argumentos == vec!["ruta", "contenido"]),
        "cada paso del lote debe conservar el orden original de claves JSON"
    );
    let aviso2 = conv2.aviso_final.as_deref().unwrap_or_default();
    assert!(
        !aviso2.contains("Aviso del harness:") && !aviso2.contains("las ejecutó en orden"),
        "un lote limpio de escrituras no debe emitir aviso efímero de guia_llamada_anterior: {aviso2:?}"
    );
    Ok(())
}

#[test]
fn contrato_parsea_tablas_markdown_de_endpoints_get_y_post_sin_cuerpo() {
    let spec = r#"
| Método y ruta | Respuesta |
|---|---|
| `POST /links` con `{"url":"..."}` | `201 {"code":c,"url":u}` |
| `GET /links` | `200 {"links":[...]}` |
| `POST /links/{code}/hit` (sin cuerpo) | suma 1 a `hits`; `200 {"code","hits"}` o `404` |
"#;
    assert_eq!(contrato::gets_200(spec), vec!["/links"]);
    assert_eq!(contrato::posts_sin_cuerpo(spec), vec!["/links/x/hit"]);
}
