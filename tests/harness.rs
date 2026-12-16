use anyhow::{Result, ensure};
use harness_vivo::{
    aprendizaje,
    contexto::{self, Politica},
    motor::{FabricaMotores, Futuro, Motor, Motores, Solicitud},
    persistencia::{Almacen, consulta_fts},
    tipos::{Criterio, Decision, MotorConfig, PresupuestoTarea, ahora},
    trabajador::Trabajador,
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::TempDir;

struct Entorno {
    base: TempDir,
    db: Almacen,
    sesion: String,
}

impl Entorno {
    fn nuevo(motor: MotorConfig, bash: bool, crear_hijos: bool) -> Result<Self> {
        let base = tempfile::tempdir()?;
        let proyecto = base.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, motor, 8192, bash, crear_hijos)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        Ok(Self { base, db, sesion })
    }

    fn tarea(&self, objetivo: &str) -> Result<String> {
        Ok(self
            .db
            .encolar(&self.sesion, objetivo, 12, 3, ahora(), ahora() + 3600)?
            .id)
    }

    fn tarea_con_pasos(&self, objetivo: &str, pasos: u32) -> Result<String> {
        Ok(self
            .db
            .encolar(&self.sesion, objetivo, pasos, 3, ahora(), ahora() + 3600)?
            .id)
    }
}

#[derive(Clone, Default)]
struct Libreto {
    respuestas: Arc<Mutex<VecDeque<(String, String)>>>,
}

impl Libreto {
    fn nuevo(items: Vec<(&str, Value)>) -> Self {
        let items = items
            .into_iter()
            .map(|(esperado, respuesta)| (esperado.into(), respuesta.to_string()))
            .collect();
        Self {
            respuestas: Arc::new(Mutex::new(items)),
        }
    }
}

impl FabricaMotores for Libreto {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for Libreto {
    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            let (esperado, salida) = self
                .respuestas
                .lock()
                .unwrap()
                .pop_front()
                .expect("falta respuesta simulada");
            ensure!(s.prompt.contains(&esperado), "falta contexto: {esperado}");
            Ok(salida)
        })
    }
}

/// Sin la revisión del final, que vuelve a llamar al modelo en cada cierre con cambios y tiene sus propias pruebas.
fn worker(f: impl FabricaMotores + 'static) -> Result<Trabajador> {
    let cadena = harness_vivo::guardias::CadenaCierre::estandar();
    Ok(worker_que_revisa(f)?.con_compuertas(cadena))
}

fn worker_que_revisa(f: impl FabricaMotores + 'static) -> Result<Trabajador> {
    Trabajador::nuevo(
        Arc::new(f),
        Politica::nueva(None, 100)?,
        Duration::from_secs(3),
    )
}

#[tokio::test]
async fn el_worker_lee_trozos_largos_y_reanuda_con_dos_fuentes_fijadas() -> Result<()> {
    use harness_vivo::memoria::Buscador;

    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let documentar = |e: &mut Entorno, nota: &str, texto: &str| -> Result<i64> {
        let t = e.tarea(nota)?;
        let r = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(&r, "respuesta", texto, true, 0)?;
        Ok(e.db.recientes_tarea(&t, "respuesta", 1)?[0].id)
    };
    let titulo = "FICHA-ÁGATA-Prímula";
    let clave_1 = "ID-FE-798";
    let clave_2 = "ID-MR-731";
    let largo = format!(
        "{} 🧭 {titulo} confirma {clave_1}.",
        "inventario ô ".repeat(930)
    );
    let evento_1 = documentar(&mut e, "Clasificador primero", &largo)?;
    let evento_2 = documentar(&mut e, "Clasificador segundo", &format!("🐚 {clave_2}"))?;
    e.db.derivar("raiz", "hija", true, false)?;
    let hija = e.db.crear_sesion("hija", Some(&e.sesion))?.id;
    let ajeno = documentar(&mut e, "Clasificador posterior", "SOLO-EN-RAMA-PADRE")?;
    e.sesion = hija;
    let hallazgos = Buscador::default().buscar(&e.db, &e.sesion, titulo, None, 3)?;
    let primero = &hallazgos.hallazgos[0];
    assert_eq!(primero.id, evento_1);
    let offset = primero.offset.unwrap();
    assert!(offset > 7_800 && largo.is_char_boundary(offset));
    let byte_invalido = largo.find('🧭').unwrap() + 1;
    let objetivo = "Combina los dos registros de la verificación anterior.";
    let tarea =
        e.db.encolar(&e.sesion, objetivo, 30, 3, ahora(), ahora() + 600)?
            .id;
    let leer =
        |argumentos| json!({"accion":"herramienta","nombre":"leer_evento","argumentos":argumentos});
    let w = worker(Libreto::nuevo(vec![
        ("Objetivo vigente", leer(json!({"id":evento_1}))),
        (
            "siguiente_offset",
            leer(json!({"id":evento_1,"offset":offset,"fijar":true})),
        ),
        (
            clave_1,
            leer(json!({"id":evento_2,"offset":0,"fijar":true})),
        ),
        (clave_2, leer(json!({"id":ajeno,"offset":0,"fijar":true}))),
        (
            "fuera del linaje",
            leer(json!({"id":evento_1,"offset":byte_invalido,"fijar":true})),
        ),
    ]))?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?.unwrap();
    }
    let pasos = e.db.recientes_tarea(&tarea, "herramienta", 3)?;
    let salida: Value = serde_json::from_str(&pasos[2].contenido)?;
    let pagina = salida["salida"].as_str().unwrap();
    let (cabecera, cuerpo) = pagina.split_once('\n').unwrap();
    let siguiente: usize = cabecera
        .rsplit_once("siguiente_offset ")
        .unwrap()
        .1
        .parse()?;
    assert_eq!(cuerpo, &largo[..siguiente]);
    assert!(siguiente <= 1024 && largo.is_char_boundary(siguiente));
    assert!(!pagina.contains(clave_1));
    let salida: Value = serde_json::from_str(&pasos[1].contenido)?;
    assert_eq!(salida["lectura"]["evento"], evento_1);
    assert_eq!(salida["lectura"]["inicio"], offset);
    assert!(salida["salida"].as_str().unwrap().contains(clave_1));
    let fallos = e.db.recientes_tarea(&tarea, "fallo_herramienta", 2)?;
    assert!(fallos[0].contenido.contains("UTF-8"));
    assert!(fallos[1].contenido.contains("fuera del linaje"));

    for i in 0..18 {
        let r = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(
            &r,
            "hito",
            &format!("ETAPA-{i} · {}", "progreso de trámite ".repeat(36)),
            false,
            0,
        )?;
    }
    drop(e.db);
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let ctx = contexto::preparar(&e.db, &Politica::nueva(None, 100)?, &e.db.tarea(&tarea)?)?;
    assert!(ctx.prompt.contains("ETAPA-17"));
    assert!(ctx.prompt.contains(clave_1) && ctx.prompt.contains(clave_2));
    assert!(!ctx.prompt.contains("SOLO-EN-RAMA-PADRE"));
    assert!(ctx.bytes <= ctx.limite_bytes);
    let v = serde_json::to_value(ctx)?;
    assert_eq!(v["lecturas_contexto"].as_array().unwrap().len(), 2);
    assert_eq!(v["lecturas_contexto"][0]["evento"], evento_2);
    assert_eq!(v["lecturas_contexto"][1]["evento"], evento_1);
    let respuesta = format!("{clave_1} y {clave_2}");
    let w = worker(Libreto::nuevo(vec![(
        clave_1,
        json!({"accion":"finalizar","respuesta":respuesta}),
    )]))?;
    let resultado = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(resultado.resultado.as_deref(), Some(respuesta.as_str()));
    let otra = e.tarea("Saluda cortésmente")?;
    let ctx = contexto::preparar(&e.db, &Politica::nueva(None, 100)?, &e.db.tarea(&otra)?)?;
    assert!(
        serde_json::to_value(ctx)?
            .get("lecturas_contexto")
            .is_none()
    );
    Ok(())
}

#[tokio::test]
async fn especialista_reanuda_la_misma_tarea_despues_de_un_cierre_sin_evidencia() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let especialista = e.db.crear_especialista_cierre("raiz")?;
    assert_eq!(e.db.crear_especialista_cierre("raiz")?.id, especialista.id);
    let t = e.db.encolar_con_criterio(
        &e.sesion,
        "Lee el resultado del informe",
        PresupuestoTarea {
            max_pasos: 8,
            reintentos: 1,
            disponible: ahora(),
            limite: ahora() + 180,
        },
        Some(&Criterio {
            herramientas: vec!["leer_archivo".into()],
            ..Default::default()
        }),
    )?;
    std::fs::write(
        e.base.path().join("proyecto/informe.txt"),
        "PRUEBA-CIERRE-94",
    )?;
    let w = worker(Libreto::nuevo(vec![
        (
            "Objetivo vigente",
            json!({"accion":"continuar","hito":"PENDIENTE-LECTURA"}),
        ),
        (
            "PENDIENTE-LECTURA",
            json!({"accion":"finalizar","respuesta":"valor inventado"}),
        ),
        (
            "Especialista de cierre verificable",
            json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"informe.txt"}}),
        ),
        (
            "Los requisitos operativos de cierre están comprobados",
            json!({"accion":"finalizar","respuesta":"PRUEBA-CIERRE-94"}),
        ),
    ]))?;
    let p = Politica::nueva(None, 100)?;
    assert!(
        contexto::preparar(&e.db, &p, &t)?
            .especialista_cierre
            .is_none()
    );
    w.procesar_uno(&mut e.db).await?.unwrap();
    w.procesar_uno(&mut e.db).await?.unwrap();
    drop(e.db);
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let c = contexto::preparar(&e.db, &p, &e.db.tarea(&t.id)?)?;
    assert_eq!(c.ruta.ruta, harness_vivo::progreso::Ruta::VerificarCierre);
    assert_eq!(
        c.especialista_cierre.as_ref().unwrap().perfil,
        especialista.id
    );
    assert!(c.prompt.contains("PENDIENTE-LECTURA"));
    tokio::time::sleep(Duration::from_millis(2100)).await;
    w.procesar_uno(&mut e.db).await?.unwrap();
    let finalizada = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(finalizada.id, t.id);
    assert_eq!(finalizada.sesion, e.sesion);
    assert_eq!(finalizada.resultado.as_deref(), Some("PRUEBA-CIERRE-94"));
    assert_eq!(e.db.recientes_tarea(&t.id, "herramienta", 10)?.len(), 1);
    Ok(())
}

#[tokio::test]
async fn hijo_de_especialista_verifica_la_revision_de_la_evidencia() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let especialista = e.db.crear_especialista_cierre("raiz")?;
    e.db.derivar(&especialista.id, "descendiente", false, false)?;
    let sesion = e.db.crear_sesion("descendiente", None)?;
    e.db.recurso("raiz", "herramienta", "medir", Some("cat dato"), "Lectura")?;
    let t = e.db.encolar_con_criterio(
        &sesion.id,
        "Comprueba el equipo",
        PresupuestoTarea {
            max_pasos: 8,
            reintentos: 1,
            disponible: ahora(),
            limite: ahora() + 180,
        },
        Some(&Criterio {
            herramientas: vec!["comando.medir".into()],
            ..Default::default()
        }),
    )?;
    let r = e.db.reclamar(ahora(), 12)?.unwrap();
    e.db.completar(
        &r,
        "herramienta",
        &json!({"nombre":"comando.medir","perfil_herramienta":"raiz",
        "revision_herramienta":1,"salida":"lectura-1"})
        .to_string(),
        false,
        0,
    )?;
    e.db.recurso(
        "raiz",
        "herramienta",
        "medir",
        Some("cat dato2"),
        "Lectura nueva",
    )?;
    let w = worker(Libreto::nuevo(vec![(
        "revisión vigente 2",
        json!({"accion":"finalizar","respuesta":"lectura-1"}),
    )]))?;
    let salida = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(salida.id, t.id);
    assert_eq!(salida.estado, "en_cola");
    assert!(salida.resultado.unwrap().contains("revisión vigente 2"));
    Ok(())
}

#[test]
fn hereda_recursos_transitivamente_y_congela_los_eventos_que_ya_existian() -> Result<()> {
    let e = Entorno::nuevo(MotorConfig::Demo, true, true)?;
    e.db.recurso("raiz", "memoria", "bitacora", Some("memoria matriz"), "")?;
    e.db.recurso(
        "raiz",
        "skill",
        "compilar",
        Some("Instrucciones de compilación"),
        "compilación de Rust",
    )?;
    e.db.recurso(
        "raiz",
        "herramienta",
        "pruebas",
        Some("cargo test"),
        "ejecuta pruebas",
    )?;
    e.db.derivar("raiz", "hijo", true, true)?;
    e.db.derivar("hijo", "nieto", false, true)?;
    assert!(!e.db.perfil("nieto")?.bash);
    assert_eq!(e.db.recursos("nieto", "skill")?[0].perfil, "raiz");
    assert_eq!(e.db.recursos("nieto", "herramienta")?[0].clave, "pruebas");
    e.db.recurso("hijo", "memoria", "bitacora", Some("revisión del hijo"), "")?;
    assert_eq!(
        e.db.recursos("nieto", "memoria")?[0].cuerpo.as_deref(),
        Some("revisión del hijo")
    );
    e.db.recurso("hijo", "memoria", "bitacora", None, "")?;
    assert!(e.db.recursos("nieto", "memoria")?.is_empty());
    assert_eq!(e.db.recursos("raiz", "memoria")?.len(), 1);
    e.tarea("eslabonprimario aparece en trabajo antiguo")?;
    let primer = e.db.historial(&e.sesion, None, 10)?[0].id;
    let hija = e.db.crear_sesion("hijo", Some(&e.sesion))?;
    e.tarea("sesionfutura se agregó después de derivar")?;
    let segundo = e.db.historial(&e.sesion, None, 10)?[0].id;
    let nieta = e.db.crear_sesion("nieto", Some(&hija.id))?;
    assert!(e.db.evento_visible(&nieta.id, primer)?.is_some());
    assert!(e.db.evento_visible(&nieta.id, segundo)?.is_none());
    let q = consulta_fts("encuentra eslabonprimario").unwrap();
    assert_eq!(e.db.historial(&nieta.id, Some(&q), 10)?[0].id, primer);
    let otro = e.base.path().join("otro");
    std::fs::create_dir(&otro)?;
    e.db.crear_raiz("otro", &otro, MotorConfig::Demo, 8192, false, false)?;
    assert!(e.db.crear_sesion("otro", Some(&e.sesion)).is_err());
    Ok(())
}

#[tokio::test]
async fn retoma_decision_persistida_sin_repetir_llamada_al_modelo() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let id = e.tarea("Guardar un hito")?;
    let reserva = e.db.reclamar(ahora(), 2)?.unwrap();
    e.db.preparar(
        &reserva,
        &Decision::Continuar {
            hito: "avance recuperable".into(),
            esperar_segundos: 0,
        },
        false,
        "",
    )?;
    drop(e.db);
    tokio::time::sleep(Duration::from_millis(2050)).await;
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let motor = Libreto::nuevo(vec![(
        "avance recuperable",
        json!({"accion":"finalizar","respuesta":"listo"}),
    )]);
    let w = worker(motor.clone())?;
    let primer = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(primer.paso, 1);
    assert_eq!(motor.respuestas.lock().unwrap().len(), 1);
    assert!(
        e.db.completar(&reserva, "hito", "no aceptar reserva antigua", false, 0)
            .is_err()
    );
    assert_eq!(w.procesar_uno(&mut e.db).await?.unwrap().estado, "completa");
    assert_eq!(e.db.tarea(&id)?.resultado.as_deref(), Some("listo"));
    Ok(())
}

#[test]
fn pausa_efecto_interrumpido_y_conserva_limites() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let t = e.tarea("Modificar un archivo")?;
    let r = e.db.reclamar(ahora(), 5)?.unwrap();
    e.db.preparar(
        &r,
        &Decision::Herramienta {
            nombre: "bash".into(),
            argumentos: json!({"comando":"touch resultado"}),
        },
        true,
        "",
    )?;
    assert!(e.db.reclamar(ahora() + 6, 15)?.is_none());
    assert_eq!(e.db.tarea(&t)?.estado, "pausada");
    assert!(e.db.control(&t, "reanudar", false).is_err());
    e.db.control(&t, "reanudar", true)?;
    assert_eq!(e.db.tarea(&t)?.estado, "en_cola");
    assert!(e.db.tarea(&t)?.pendiente.is_none());
    Ok(())
}

#[test]
fn reservas_compiten_y_trabajo_futuro_sobrevive_al_reinicio() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let ruta = e.base.path().join("db/estado.sqlite");
    let mut otra = Almacen::abrir(&ruta)?;
    let para = ahora() + 1800;
    let t =
        e.db.encolar(&e.sesion, "Ejecutar mañana", 10, 1, para, para + 30)?
            .id;
    assert!(e.db.reclamar(ahora(), 60)?.is_none());
    let a = otra.reclamar(para, 60)?.unwrap();
    assert_eq!(a.tarea.id, t);
    assert!(e.db.reclamar(para, 60)?.is_none());
    Ok(())
}

#[test]
fn contexto_acotado_permite_recuperar_un_evento_antiguo() -> Result<()> {
    let e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    e.tarea("referencia elefantenaranja Acta de autorización")?;
    for i in 0..20 {
        let entrada = format!("{i} {}", "🎛️".repeat(420));
        e.tarea(&entrada)?;
    }
    let t = e.tarea("Recuperar elefantenaranja y presentar el acta")?;
    let c = contexto::preparar(&e.db, &Politica::nueva(None, 150)?, &e.db.tarea(&t)?)?;
    assert!(c.bytes <= 8192);
    assert!(c.prompt.contains("Acta de autorización"));
    let q = consulta_fts("elefantenaranja").unwrap();
    let eventos = e.db.historial(&e.sesion, Some(&q), 10)?;
    assert!(
        eventos
            .iter()
            .any(|evento| evento.contenido.contains("Acta de autorización"))
    );
    Ok(())
}

#[tokio::test]
async fn paso_de_herramienta_lee_en_proyecto_y_bloquea_enlaces_externos() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let repo = e.base.path().join("proyecto");
    std::fs::write(repo.join("registro.txt"), "evidencia-ficticia")?;
    let fuera = e.base.path().join("fuera.txt");
    std::fs::write(&fuera, "texto externo privado")?;
    std::os::unix::fs::symlink(fuera, repo.join("enlace.txt"))?;
    let t = e.tarea("Leer registro de prueba")?;
    let f = Libreto::nuevo(vec![
        (
            "Leer registro",
            json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"enlace.txt"}}),
        ),
        (
            "ruta sale del proyecto",
            json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"registro.txt"}}),
        ),
        (
            "evidencia-ficticia",
            json!({"accion":"finalizar","respuesta":"evidencia confirmada"}),
        ),
    ]);
    let w = worker(f)?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(
        e.db.tarea(&t)?.resultado.as_deref(),
        Some("evidencia confirmada")
    );
    assert!(
        !e.db
            .historial(&e.sesion, None, 30)?
            .iter()
            .any(|x| x.contenido.contains("texto externo privado"))
    );
    Ok(())
}

#[test]
fn delegacion_idempotente_en_otra_sesion_con_permisos_reducidos() -> Result<()> {
    let e = Entorno::nuevo(MotorConfig::Demo, true, true)?;
    let p = e.tarea("Revisar un proyecto")?;
    let t = e.db.tarea(&p)?;
    let a =
        e.db.delegar(&t, "revisor", Some("Verifica los criterios"))?;
    let b =
        e.db.delegar(&t, "revisor", Some("Verifica los criterios"))?;
    assert_eq!(a, b);
    let hijo = e.db.tarea_delegada(&p, a["tarea"].as_str().unwrap())?;
    assert_eq!(hijo.limite, t.limite);
    assert!(!e.db.perfil(a["perfil"].as_str().unwrap())?.bash);
    assert_eq!(
        e.db.sesion(&hijo.sesion)?.padre.as_deref(),
        Some(e.sesion.as_str())
    );
    Ok(())
}

#[test]
fn aprendizaje_exige_criterio_y_recuperacion_verificable() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let t = e.db.encolar_con_criterio(
        &e.sesion,
        "Corrige una respuesta de ensayo",
        PresupuestoTarea {
            max_pasos: 10,
            reintentos: 3,
            disponible: ahora(),
            limite: ahora() + 1000,
        },
        Some(&Criterio {
            exacta: Some("resultado exacto".into()),
            contiene: vec![],
            aprender: true,
            ..Criterio::default()
        }),
    )?;
    let r = e.db.reclamar(ahora(), 15)?.unwrap();
    e.db.fallo(&r, "fallo_verificacion", "resultado incorrecto")?;
    let r = e.db.reclamar(ahora() + 4, 15)?.unwrap();
    e.db.completar(&r, "respuesta", "resultado exacto", true, 0)?;
    assert_eq!(
        aprendizaje::resumen(&e.db, "raiz")?["correcciones_verificadas"],
        1
    );
    let salida = e.base.path().join("correcciones.jsonl");
    assert_eq!(aprendizaje::exportar(&e.db, "raiz", &salida)?, 1);
    assert!(std::fs::read_to_string(salida)?.contains("resultado exacto"));
    assert_eq!(e.db.tarea(&t.id)?.estado, "completa");
    Ok(())
}

#[tokio::test]
async fn evaluacion_puede_promover_y_revertir_una_candidata_verificada() -> Result<()> {
    let base = MotorConfig::Local {
        url: "http://127.0.0.1:8800/v1".into(),
        modelo: "base".into(),
    };
    let candidato = MotorConfig::Local {
        url: "http://127.0.0.1:8801/v1".into(),
        modelo: "candidata".into(),
    };
    let e = Entorno::nuevo(base.clone(), false, false)?;
    let casos = e.base.path().join("casos.jsonl");
    std::fs::write(
        &casos,
        r#"{"entrada":"caso 1","exacta":"uno"}
{"entrada":"caso 2","exacta":"dos"}
"#,
    )?;
    let responder = |texto| json!({"accion":"finalizar","respuesta":texto});
    let fallo = Libreto::nuevo(vec![
        ("caso 1", responder("uno")),
        ("caso 1", responder("otro")),
        ("caso 2", responder("otro")),
        ("caso 2", responder("dos")),
    ]);
    let sin_promocion = aprendizaje::evaluar(
        &e.db,
        &fallo,
        "raiz",
        candidato.clone(),
        &casos,
        Duration::from_secs(3),
        false,
    )
    .await?;
    assert!(!sin_promocion.aprobada);
    assert_eq!(sin_promocion.regresiones, 1);
    let mejora = Libreto::nuevo(vec![
        ("caso 1", responder("uno")),
        ("caso 1", responder("uno")),
        ("caso 2", responder("otro")),
        ("caso 2", responder("dos")),
    ]);
    let evidencia = aprendizaje::evaluar(
        &e.db,
        &mejora,
        "raiz",
        candidato.clone(),
        &casos,
        Duration::from_secs(3),
        true,
    )
    .await?;
    assert!(evidencia.aprobada);
    assert_eq!(e.db.perfil("raiz")?.motor, Some(candidato));
    aprendizaje::revertir(&e.db, "raiz")?;
    assert_eq!(e.db.perfil("raiz")?.motor, Some(base));
    Ok(())
}

#[tokio::test]
async fn la_evaluacion_gguf_reanuda_por_huella_y_promueve_una_sola_vez() -> Result<()> {
    use harness_vivo::motor::ArtefactoServido;
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicBool, Ordering},
    };

    #[derive(Clone)]
    struct LocalFijado {
        rutas: [PathBuf; 2],
        pedidos: Arc<Mutex<Vec<(usize, String)>>>,
        interrumpir: Arc<AtomicBool>,
    }

    struct ModeloFijado {
        ruta: PathBuf,
        indice: usize,
        pedidos: Arc<Mutex<Vec<(usize, String)>>>,
        interrumpir: Arc<AtomicBool>,
    }

    impl FabricaMotores for LocalFijado {
        fn crear(&self, config: &MotorConfig) -> Result<Box<dyn Motor>> {
            let MotorConfig::Local { modelo, .. } = config else {
                anyhow::bail!("modelo de prueba local esperado");
            };
            let indice = usize::from(modelo == "candidata");
            Ok(Box::new(ModeloFijado {
                ruta: self.rutas[indice].clone(),
                indice,
                pedidos: self.pedidos.clone(),
                interrumpir: self.interrumpir.clone(),
            }))
        }
    }

    impl Motor for ModeloFijado {
        fn artefacto_servido(&self, _: Duration) -> Futuro<'_, Option<ArtefactoServido>> {
            Box::pin(async move {
                Ok(Some(ArtefactoServido {
                    ruta: self.ruta.clone(),
                    huella_configuracion: "prueba-v1".into(),
                }))
            })
        }

        fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
            Box::pin(async move {
                self.pedidos
                    .lock()
                    .unwrap()
                    .push((self.indice, s.prompt.to_owned()));
                if self.indice == 1 && self.interrumpir.swap(false, Ordering::Relaxed) {
                    anyhow::bail!("conexión interrumpida");
                }
                let respuesta = if s.prompt.contains("control de formato") {
                    "uno"
                } else if self.indice == 1 {
                    "dos"
                } else {
                    "indeterminado"
                };
                Ok(json!({"accion":"finalizar","respuesta":respuesta}).to_string())
            })
        }
    }

    let base = MotorConfig::Local {
        url: "http://127.0.0.1:8800/v1".into(),
        modelo: "base".into(),
    };
    let candidata = MotorConfig::Local {
        url: "http://127.0.0.1:8801/v1".into(),
        modelo: "candidata".into(),
    };
    let mut e = Entorno::nuevo(base.clone(), false, false)?;
    let a = e.base.path().join("base.gguf");
    let b = e.base.path().join("candidata.gguf");
    let variante = e.base.path().join("variante-no-servida.gguf");
    let casos = e.base.path().join("casos.jsonl");
    let casos_worker = e.base.path().join("casos-worker.jsonl");
    std::fs::write(&a, b"GGUFbase")?;
    std::fs::write(&b, b"GGUFcandidata1")?;
    std::fs::write(&variante, b"GGUFotra")?;
    std::fs::write(
        &casos,
        concat!(
            "{\"entrada\":\"control de formato\",\"exacta\":\"uno\"}\n",
            "{\"entrada\":\"caso reservado\",\"exacta\":\"dos\"}\n",
        ),
    )?;
    std::fs::write(
        &casos_worker,
        "{\"entrada\":\"control de formato en el worker\",\"exacta\":\"uno\"}\n",
    )?;
    let fabrica = LocalFijado {
        rutas: [a.clone(), b.clone()],
        pedidos: Arc::new(Mutex::new(Vec::new())),
        interrumpir: Arc::new(AtomicBool::new(true)),
    };
    let opciones = |archivo, promover| aprendizaje::Evaluacion {
        perfil: "raiz",
        candidata: candidata.clone(),
        casos: &casos,
        plazo: Duration::from_secs(3),
        promover,
        banco_worker: promover.then(|| aprendizaje::OpcionesBancoWorker {
            casos: &casos_worker,
            politica: Politica::nueva(None, 100).unwrap(),
        }),
        gguf: Some(aprendizaje::ArchivosGguf {
            base: &a,
            candidata: archivo,
            max_salida: 512,
        }),
    };
    let mut sin_worker = opciones(&b, false);
    sin_worker.promover = true;
    let error = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, sin_worker).await;
    assert!(error.err().unwrap().to_string().contains("--banco-worker"));
    let error = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, opciones(&b, true)).await;
    assert_eq!(error.err().unwrap().to_string(), "conexión interrumpida");
    assert_eq!(e.db.perfil("raiz")?.motor.as_ref(), Some(&base));

    drop(e.db);
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let aprobado = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, opciones(&b, false)).await?;
    assert!(aprobado.aprobada);
    assert_eq!(aprobado.aciertos_base, 1);
    assert_eq!(aprobado.aciertos_candidata, 2);
    let inicial = aprobado.gguf.unwrap();
    assert_eq!(inicial.mediciones_reutilizadas, 1);
    assert_eq!(fabrica.pedidos.lock().unwrap().len(), 5);
    let error = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, opciones(&variante, true)).await;
    assert!(error.err().unwrap().to_string().contains("ruta servida"));
    assert_eq!(fabrica.pedidos.lock().unwrap().len(), 5);

    std::fs::write(&b, b"GGUFcandidata2")?;
    let nuevo = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, opciones(&b, false))
        .await?
        .gguf
        .unwrap();
    assert_ne!(nuevo.evaluacion, inicial.evaluacion);
    assert_eq!(nuevo.mediciones_reutilizadas, 0);
    assert_eq!(fabrica.pedidos.lock().unwrap().len(), 9);
    for _ in 0..2 {
        let r = aprendizaje::evaluar_con_opciones(&e.db, &fabrica, opciones(&b, true)).await?;
        assert_eq!(r.gguf.unwrap().mediciones_reutilizadas, 4);
        assert_eq!(e.db.perfil("raiz")?.motor.as_ref(), Some(&candidata));
    }
    assert_eq!(fabrica.pedidos.lock().unwrap().len(), 13);
    e.db.derivar("raiz", "hija", true, false)?;
    let hija = e.db.crear_sesion("hija", Some(&e.sesion))?;
    let t = e.db.encolar(
        &hija.id,
        "control de formato con pesos aprobados",
        3,
        0,
        ahora(),
        ahora() + 60,
    )?;
    let worker = worker(fabrica.clone())?;
    let completa = worker.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(completa.id, t.id);
    assert_eq!(completa.resultado.as_deref(), Some("uno"));
    std::fs::write(&b, b"GGUFpesos-ajenos")?;
    let t = e.db.encolar(
        &hija.id,
        "control de formato tras cambiar los pesos",
        3,
        0,
        ahora(),
        ahora() + 60,
    )?;
    let rechazada = worker.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(rechazada.id, t.id);
    assert_eq!(rechazada.estado, "fallida");
    assert!(
        rechazada
            .resultado
            .unwrap()
            .contains("pesos GGUF cambiaron")
    );
    assert_eq!(fabrica.pedidos.lock().unwrap().len(), 14);
    aprendizaje::revertir(&e.db, "raiz")?;
    assert_eq!(e.db.perfil("raiz")?.motor.as_ref(), Some(&base));
    assert!(aprendizaje::revertir(&e.db, "raiz").is_err());
    Ok(())
}

#[tokio::test]
async fn el_banco_ejecuta_el_worker_y_exige_evidencia_fuera_del_prompt() -> Result<()> {
    let base = MotorConfig::Local {
        url: "http://127.0.0.1:8800/v1".into(),
        modelo: "base".into(),
    };
    let candidata = MotorConfig::Local {
        url: "http://127.0.0.1:8801/v1".into(),
        modelo: "candidata".into(),
    };
    let e = Entorno::nuevo(base.clone(), false, false)?;
    let directos = e.base.path().join("directos.jsonl");
    let worker = e.base.path().join("worker.jsonl");
    std::fs::write(
        &directos,
        "{\"entrada\":\"Da el código de control.\",\"exacta\":\"control\"}\n",
    )?;
    std::fs::write(&worker, json!({
        "entrada":"Verifica la ficha de la orden en ficha.txt.",
        "exacta":"RANGO-891",
        "requiere_hito":true,
        "requiere_herramientas":["leer_skill", "leer_archivo"],
        "evidencia":{"leer_skill":"GUÍA-VIGENTE","leer_archivo":"La ficha vigente confirma RANGO-891"},
        "archivos":{"ficha.txt":"La ficha vigente confirma RANGO-891.\n"},
        "historial":[{"entrada":"Ubicación de las fichas","respuesta":"ORIGEN-HEREDADO indica ficha.txt."}],
        "recursos":[{"tipo":"skill","clave":"ficha","descripcion":"Verificar fichas","cuerpo":"GUÍA-VIGENTE indica inspeccionar ficha.txt."}],
        "pasos":5,
        "segundos":8,
    }).to_string() + "\n")?;
    let opciones = |promover| aprendizaje::Evaluacion {
        perfil: "raiz",
        candidata: candidata.clone(),
        casos: &directos,
        plazo: Duration::from_secs(3),
        promover,
        gguf: None,
        banco_worker: Some(aprendizaje::OpcionesBancoWorker {
            casos: &worker,
            politica: Politica::nueva(None, 100).unwrap(),
        }),
    };
    let fallo = || {
        Libreto::nuevo(vec![
            (
                "código de control",
                json!({"accion":"finalizar","respuesta":"otra"}),
            ),
            (
                "código de control",
                json!({"accion":"finalizar","respuesta":"control"}),
            ),
            (
                "ORIGEN-HEREDADO",
                json!({"accion":"finalizar","respuesta":"RANGO-891"}),
            ),
            (
                "ORIGEN-HEREDADO",
                json!({"accion":"finalizar","respuesta":"RANGO-891"}),
            ),
        ])
    };
    let r = aprendizaje::evaluar_con_opciones(&e.db, &fallo(), opciones(false)).await?;
    assert_eq!(r.aciertos_candidata, 1);
    assert_eq!(r.aciertos_base, 0);
    assert!(!r.aprobada);
    assert_eq!(r.banco_worker.unwrap().aciertos_candidata, 0);
    let r = aprendizaje::evaluar_con_opciones(&e.db, &fallo(), opciones(true)).await;
    assert!(
        r.err()
            .unwrap()
            .to_string()
            .contains("0/1 controles del worker")
    );
    assert_eq!(e.db.perfil("raiz")?.motor, Some(base));
    let mejora = Libreto::nuevo(vec![
        (
            "código de control",
            json!({"accion":"finalizar","respuesta":"otra"}),
        ),
        (
            "código de control",
            json!({"accion":"finalizar","respuesta":"control"}),
        ),
        (
            "ORIGEN-HEREDADO",
            json!({"accion":"finalizar","respuesta":"RANGO-891"}),
        ),
        (
            "ORIGEN-HEREDADO",
            json!({"accion":"continuar","hito":"REANUDAR-FICHA","esperar_segundos":1}),
        ),
        (
            "REANUDAR-FICHA",
            json!({"accion":"herramienta","nombre":"leer_skill","argumentos":{"nombre":"ficha"}}),
        ),
        (
            "GUÍA-VIGENTE",
            json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"ficha.txt"}}),
        ),
        (
            "La ficha vigente confirma RANGO-891",
            json!({"accion":"finalizar","respuesta":"RANGO-891"}),
        ),
    ]);
    let r = aprendizaje::evaluar_con_opciones(&e.db, &mejora, opciones(true)).await?;
    assert!(r.aprobada);
    let banco = r.banco_worker.unwrap();
    assert_eq!(banco.aciertos_candidata, 1);
    assert_eq!(banco.aciertos_base, 0);
    let salida = &banco.detalle[0].candidata;
    assert_eq!(salida.hitos, 1);
    assert!(salida.herramientas.contains("leer_archivo"));
    assert!(salida.herramientas.contains("leer_skill"));
    assert_eq!(salida.reaperturas, 4);
    assert!(e.db.historial(&e.sesion, None, 20)?.is_empty());
    assert_eq!(e.db.perfil("raiz")?.motor, Some(candidata));
    Ok(())
}

#[test]
fn exporta_contexto_de_entrenamiento_sin_arrastrar_datos_del_perfil() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    e.db.recurso(
        "raiz",
        "memoria",
        "valores",
        Some("MEMORIA-AJENA-AL-ENTRENAMIENTO"),
        "Datos",
    )?;
    let pura = e.tarea("Resuelve el código de formato fijo que se evalúa.")?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    e.db.completar(&reserva, "respuesta", "antes", true, 0)?;
    let id = aprendizaje::corregir(&e.db, &pura, "DESPUÉS-891")?;
    let dependiente = e.tarea("Obtén la medición fresca desde la ficha.")?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    e.db.completar(
        &reserva,
        "herramienta",
        &json!({"nombre":"leer_archivo","salida":"valor cambiante"}).to_string(),
        false,
        0,
    )?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    e.db.completar(&reserva, "respuesta", "valor cambiante", true, 0)?;
    aprendizaje::corregir(&e.db, &dependiente, "VALOR-CAMBIANTE")?;

    let raw = e.base.path().join("original.jsonl");
    let renderizado = e.base.path().join("worker.jsonl");
    assert_eq!(aprendizaje::exportar(&e.db, "raiz", &raw)?, 2);
    assert_eq!(
        aprendizaje::exportar_worker(&e.db, "raiz", &renderizado, Politica::nueva(None, 100)?)?,
        1
    );
    let esperado = std::fs::read_to_string(raw)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?
        .into_iter()
        .find(|fila| fila["id"] == id)
        .unwrap();
    let fila: Value = serde_json::from_str(&std::fs::read_to_string(renderizado)?)?;
    let prompt = fila["entrada"].as_str().unwrap();
    assert!(
        prompt.contains("Objetivo vigente")
            && prompt.contains("Resuelve el código de formato fijo")
    );
    assert!(prompt.ends_with('\n'));
    assert!(!prompt.contains("DESPUÉS-891") && !prompt.contains("MEMORIA-AJENA"));
    assert_eq!(fila["particion"], esperado["particion"]);
    assert_eq!(fila["respuesta"], esperado["respuesta"]);
    Ok(())
}

#[test]
fn exporta_ambos_formatos_solo_en_entrenamiento() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let reserva = "Objetivo gemelo independiente 0 para probar la partición.";
    let entrenamiento = "Objetivo gemelo independiente 1 para probar la partición.";
    for (objetivo, respuesta) in [(reserva, "reserva"), (entrenamiento, "entrenamiento")] {
        let tarea = e.tarea(objetivo)?;
        let r = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(&r, "respuesta", "respuesta antigua", true, 0)?;
        aprendizaje::corregir(&e.db, &tarea, respuesta)?;
    }
    let ruta = e.base.path().join("variantes.jsonl");
    let n = aprendizaje::exportar_worker_con_formatos(
        &e.db,
        "raiz",
        &ruta,
        Politica::nueva(None, 100)?,
        true,
    )?;
    assert_eq!(n, 3);
    let filas = std::fs::read_to_string(ruta)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?;
    let mut registros = filas.iter().filter(|fila| fila["objetivo"] == reserva);
    let fila_reserva = registros.next().unwrap();
    assert_eq!(fila_reserva["particion"], "reserva");
    assert_eq!(fila_reserva["variante"], "worker");
    assert!(registros.next().is_none());
    let variantes = filas
        .iter()
        .filter(|fila| fila["objetivo"] == entrenamiento)
        .collect::<Vec<_>>();
    assert_eq!(variantes[0]["id"], variantes[1]["id"]);
    assert!(variantes.iter().all(|e| e["particion"] == "entrenamiento"));
    assert_eq!(variantes[0]["variante"], "worker");
    assert!(
        variantes[0]["entrada"]
            .as_str()
            .unwrap()
            .contains("Objetivo vigente")
    );
    assert_eq!(variantes[1]["variante"], "directa");
    assert!(
        variantes[1]["entrada"]
            .as_str()
            .unwrap()
            .ends_with("Respuesta JSON:\n")
    );
    Ok(())
}

#[tokio::test]
async fn autoajuste_fija_la_corrida_y_rechaza_solapamientos_antes_de_entrenar() -> Result<()> {
    use aprendizaje::automatico::{Coordinador, Plan};
    use std::os::unix::fs::PermissionsExt;

    let mut e = Entorno::nuevo(
        MotorConfig::Local {
            url: "http://127.0.0.1:8701/v1".into(),
            modelo: "base".into(),
        },
        false,
        false,
    )?;
    let dir = e.base.path();
    let salida = dir.join("campanas");
    let base_hf = dir.join("base-hf");
    let ejecutable = dir.join("fallar");
    let bancos = dir.join("banco.jsonl");
    let archivo_plan = dir.join("auto.json");
    std::fs::create_dir(&base_hf)?;
    std::fs::write(&ejecutable, "#!/bin/sh\nexit 23\n")?;
    std::fs::set_permissions(&ejecutable, std::fs::Permissions::from_mode(0o700))?;
    let config_modelo = base_hf.join("config.json");
    std::fs::write(&config_modelo, "{}")?;
    std::fs::write(
        &bancos,
        "{\"entrada\":\"Caso independiente\",\"exacta\":\"externo\"}\n",
    )?;
    std::fs::write(
        &archivo_plan,
        json!({
            "salida":salida,"python":ejecutable,"base_hf":base_hf,
            "base_gguf":ejecutable,"conversor":ejecutable,"llama_server":ejecutable,
            "casos":bancos,"banco_worker":bancos,
            "ajuste":{"min_cambios":1,"min_reserva":1,"plazo_etapa_segundos":15}
        })
        .to_string(),
    )?;
    let abrir = |db: &Almacen| {
        Coordinador::abrir(
            db,
            "raiz",
            Plan::leer(&archivo_plan)?,
            Politica::nueva(None, 100)?,
        )
    };
    let primera = abrir(&e.db)?;
    assert!(abrir(&e.db).is_err());
    assert_eq!(primera.avanzar(&e.db).await?.estado, "espera");
    let corregir = |e: &mut Entorno, objetivo| -> Result<()> {
        let id = e.tarea(objetivo)?;
        let r = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(&r, "respuesta", "respuesta anterior", true, 0)?;
        aprendizaje::corregir(&e.db, &id, "corregida")?;
        Ok(())
    };
    let train = "Objetivo gemelo independiente 1 para probar la partición.";
    corregir(&mut e, train)?;
    corregir(
        &mut e,
        "Objetivo gemelo independiente 0 para probar la partición.",
    )?;
    std::fs::write(
        &bancos,
        json!({"entrada":train,"exacta":"corregida"}).to_string(),
    )?;
    let e1 = primera.avanzar(&e.db).await.unwrap_err().to_string();
    assert!(e1.contains("solapa"));
    let campana = std::fs::read_dir(&salida)?.next().unwrap()?.path();
    assert!(!campana.join("estado.json").exists());
    let independiente = "{\"entrada\":\"Caso independiente\",\"exacta\":\"externo\"}\n";
    std::fs::write(&bancos, independiente)?;
    assert!(
        primera
            .avanzar(&e.db)
            .await
            .unwrap_err()
            .to_string()
            .contains("falló la etapa")
    );
    let actual = || -> Result<Value> {
        Ok(serde_json::from_str(&std::fs::read_to_string(
            campana.join("estado.json"),
        )?)?)
    };
    let intento = actual()?["pendiente"].as_str().unwrap().to_owned();
    let fijos = campana.join(&intento);
    let datos = std::fs::read(fijos.join("datos.jsonl"))?;
    drop(primera);
    let segunda = abrir(&e.db)?;
    corregir(
        &mut e,
        "Objetivo gemelo independiente 2 para probar la partición.",
    )?;
    std::fs::write(
        &bancos,
        "{\"entrada\":\"Control reemplazado\",\"exacta\":\"nuevo\"}\n",
    )?;
    assert!(
        segunda
            .avanzar(&e.db)
            .await
            .unwrap_err()
            .to_string()
            .contains("falló la etapa")
    );
    assert_eq!(actual()?["pendiente"], intento);
    assert_eq!(std::fs::read(fijos.join("datos.jsonl"))?, datos);
    assert_eq!(
        std::fs::read_to_string(fijos.join("directos.jsonl"))?,
        independiente
    );
    std::fs::write(config_modelo, "{\"version\":2}")?;
    let r = segunda.avanzar(&e.db).await?;
    assert_eq!(r.estado, "base_cambio");
    assert_eq!(r.corrida.as_deref(), Some(fijos.as_path()));
    assert!(actual()?["pendiente"].is_null());
    Ok(())
}

#[tokio::test]
async fn motor_loopback_hace_una_peticion_real() -> Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let servidor = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1", servidor.local_addr()?);
    let peticion = tokio::spawn(async move {
        let (mut cliente, _) = servidor.accept().await.unwrap();
        let mut b = vec![0; 8192];
        let n = cliente.read(&mut b).await.unwrap();
        assert!(String::from_utf8_lossy(&b[..n]).contains("POST /v1/chat/completions"));
        let retorno=json!({"choices":[{"message":{"content":r#"{"accion":"finalizar","respuesta":"respuesta local"}"#}}]}).to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{retorno}",
            retorno.len()
        );
        cliente.write_all(resp.as_bytes()).await.unwrap();
    });
    let m = Motores.crear(&MotorConfig::Local {
        url,
        modelo: "prueba".into(),
    })?;
    let r = m
        .responder(Solicitud {
            prompt: "prueba",
            proyecto: Path::new("/tmp"),
            razonamiento: 2,
            presupuesto: 256,
            plazo: Duration::from_secs(3),
        })
        .await?;
    peticion.await?;
    assert!(r.contains("respuesta local"));
    Ok(())
}

#[tokio::test]
async fn el_worker_mide_la_ventana_y_reanuda_con_el_hito_y_evidencia_antigua() -> Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn tokens(texto: &str) -> usize {
        texto.chars().count().div_ceil(3) + 13
    }
    for (ventana, cabe) in [(1536, true), (384, false)] {
        let servidor = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/v1", servidor.local_addr()?);
        let peticiones = tokio::spawn(async move {
            let mut conteos = 0;
            loop {
                let (mut cliente, _) = servidor.accept().await?;
                let mut entrada = Vec::new();
                let (separacion, fin) = loop {
                    let mut bufer = [0; 4096];
                    let n = cliente.read(&mut bufer).await?;
                    ensure!(n > 0, "petición de prueba incompleta");
                    entrada.extend_from_slice(&bufer[..n]);
                    if let Some(i) = entrada.windows(4).position(|v| v == b"\r\n\r\n") {
                        let cabecera = std::str::from_utf8(&entrada[..i])?;
                        let largo = cabecera
                            .lines()
                            .filter_map(|l| l.split_once(':'))
                            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                            .map_or(0, |(_, v)| v.trim().parse::<usize>().unwrap());
                        if entrada.len() >= i + 4 + largo {
                            break (i, i + 4 + largo);
                        }
                    }
                };
                let cabecera = std::str::from_utf8(&entrada[..separacion])?;
                let ruta = cabecera
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap();
                let cuerpo: Value = if fin == separacion + 4 {
                    Value::Null
                } else {
                    serde_json::from_slice(&entrada[separacion + 4..fin])?
                };
                let cierre = ruta == "/v1/chat/completions";
                let retorno = match ruta {
                    "/v1/models" => json!({"data":[
                        {"id":"otro","meta":{"n_ctx":65536}},
                        {"id":"prueba","meta":{"n_ctx":ventana}}
                    ]}),
                    "/v1/messages/count_tokens" => {
                        conteos += 1;
                        assert_eq!(cuerpo["model"], "prueba");
                        let prompt = texto_pedido(&cuerpo);
                        json!({"input_tokens":tokens(&prompt)})
                    }
                    "/v1/chat/completions" => {
                        assert!(cabe, "el worker no debe generar con una ventana insuficiente");
                        let prompt = texto_pedido(&cuerpo);
                        assert_eq!(cuerpo["messages"][0]["role"], "system");
                        assert!(prompt.contains("RETOMA-Ñ17") && prompt.contains("CLAVE-VIOLETA-R2"));
                        // En modo nativo las herramientas van como esquemas; la guía fija precede al objetivo.
                        let guia = prompt.find("Memoria con fechas").unwrap();
                        assert!(guia < prompt.find("Objetivo vigente").unwrap());
                        let salida = cuerpo["max_tokens"].as_u64().unwrap() as usize;
                        assert!(tokens(&prompt) + salida + 16 <= ventana);
                        assert!((384..2048).contains(&salida));
                        json!({
                            "choices":[{"message":{"content":r#"{"accion":"finalizar","respuesta":"ventana ajustada"}"#}}],
                            "usage":{"prompt_tokens":tokens(&prompt),"completion_tokens":7}
                        })
                    }
                    otra => anyhow::bail!("petición inesperada: {otra}"),
                }.to_string();
                let respuesta = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{retorno}",
                    retorno.len(),
                );
                cliente.write_all(respuesta.as_bytes()).await?;
                if cierre || (!cabe && conteos == 2) {
                    return Ok::<_, anyhow::Error>(conteos);
                }
            }
        });
        let mut e = Entorno::nuevo(
            MotorConfig::Polystrata {
                url,
                modelo: "prueba".into(),
            },
            false,
            false,
        )?;
        e.tarea("Renovación cooperativa inscrita. CLAVE-VIOLETA-R2.")?;
        let original = e.db.historial(&e.sesion, None, 1)?[0].id;
        let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(&reserva, "respuesta", "Constancia guardada.", true, 0)?;
        for i in 0..12 {
            e.tarea(&format!(
                "Nota {i}. {}",
                "bitácora de inventario ".repeat(48)
            ))?;
            let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
            e.db.completar(
                &reserva,
                "respuesta",
                &"correo rutinario ".repeat(64),
                true,
                0,
            )?;
        }
        let tarea = e.tarea("Recupera la renovación cooperativa inscrita.")?;
        let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
        e.db.completar(
            &reserva,
            "hito",
            "RETOMA-Ñ17: continúa consultando la evidencia.",
            false,
            0,
        )?;
        let resultado = worker(Motores)?.procesar_uno(&mut e.db).await?.unwrap();
        assert_eq!(resultado.id, tarea);
        let conteos = tokio::time::timeout(Duration::from_secs(3), peticiones).await???;
        if cabe {
            assert!(conteos >= 3);
            assert_eq!(resultado.resultado.as_deref(), Some("ventana ajustada"));
            let datos = e.db.recientes_tarea(&tarea, "decision", 1)?;
            let v: Value = serde_json::from_str(&datos[0].contenido)?;
            let ajuste = &v["ajuste_modelo"];
            assert_eq!(ajuste["ventana_tokens"], ventana);
            assert!(ajuste["bloques_retirados"].as_u64().unwrap() > 0);
            assert_eq!(ajuste["entrada_tokens"], ajuste["entrada_reportada"]);
            assert_eq!(ajuste["salida_reportada"], 7);
            assert!(
                v["ids_contexto"]
                    .as_array()
                    .unwrap()
                    .contains(&json!(original))
            );
            assert!(v["ids_contexto"].as_array().unwrap().len() < 6);
        } else {
            assert_eq!(conteos, 2);
            assert!(
                resultado
                    .resultado
                    .as_deref()
                    .unwrap()
                    .contains("secciones obligatorias")
            );
            assert!(e.db.recientes_tarea(&tarea, "decision", 1)?.is_empty());
        }
    }
    Ok(())
}

#[test]
fn espera_de_hijo_entrega_su_resultado_una_sola_vez_tras_reiniciar() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, true)?;
    let principal = e.tarea("Coordina una revisión")?;
    let reserva = e.db.reclamar(ahora(), 8)?.unwrap();
    let dato =
        e.db.delegar(&reserva.tarea, "revision", Some("Comprueba el resultado"))?;
    let hija = dato["tarea"].as_str().unwrap();
    e.db.esperar_hijo(
        &reserva,
        hija,
        "Verifiqué la entrada. Espero el dictamen.",
        Some(70),
    )?;
    assert_eq!(e.db.tarea(&principal)?.espera_hijo.as_deref(), Some(hija));
    let hijo = e.db.reclamar(ahora(), 8)?.unwrap();
    assert_eq!(hijo.tarea.id, hija);
    // Aunque la principal es más antigua, el worker no la reclama mientras espera al hijo.
    assert!(e.db.reclamar(ahora(), 8)?.is_none());
    e.db.completar(&hijo, "respuesta", "La comprobación pasó", true, 0)?;
    let primero = e.db.reclamar(ahora(), 8)?.unwrap();
    assert_eq!(primero.tarea.id, principal);
    assert!(primero.tarea.espera_hijo.is_none());
    let e1 = e.db.recientes_tarea(&principal, "resultado_hijo", 10)?;
    assert_eq!(e1.len(), 1);
    let entrega: Value = serde_json::from_str(&e1[0].contenido)?;
    assert_eq!(entrega["resultado"], "La comprobación pasó");
    drop(e.db);
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let recuperada = e.db.reclamar(ahora() + 10, 30)?.unwrap();
    assert_eq!(recuperada.tarea.id, principal);
    assert_eq!(
        e.db.recientes_tarea(&principal, "resultado_hijo", 10)?
            .len(),
        1
    );
    let c = contexto::preparar(&e.db, &Politica::nueva(None, 100)?, &recuperada.tarea)?;
    assert!(c.prompt.contains("Entrega persistida del hijo"));
    assert!(
        c.prompt
            .contains("Verifiqué la entrada. Espero el dictamen.")
    );
    assert!(c.prompt.contains("La comprobación pasó"));
    e.db.completar(&recuperada, "respuesta", "Tarea coordinada", true, 0)?;
    Ok(())
}

#[test]
fn una_leccion_cruza_sesiones_del_linaje_y_se_invalida_con_el_comando() -> Result<()> {
    use harness_vivo::aprendizaje::lecciones;

    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let politica = Politica::nueva(None, 100)?;
    e.db.recurso(
        "raiz",
        "herramienta",
        "medir",
        Some("cat dato"),
        "Medir caudal",
    )?;
    let parametro = Criterio {
        herramientas: vec!["comando.medir".into()],
        aprender: true,
        ..Default::default()
    };
    let t = e.db.encolar_con_criterio(
        &e.sesion,
        "Mide el caudal del estanque fluvial",
        PresupuestoTarea {
            max_pasos: 6,
            reintentos: 1,
            disponible: ahora(),
            limite: ahora() + 3600,
        },
        Some(&parametro),
    )?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    let faltantes = e.db.criterios_pendientes(&t.id, "sin medición")?;
    assert_eq!(faltantes.len(), 1);
    e.db.fallo(&reserva, "fallo_verificacion", &faltantes.join(" · "))?;
    let reserva = e.db.reclamar(ahora() + 2, 10)?.unwrap();
    let ejecucion = json!({"nombre":"comando.medir","perfil_herramienta":"raiz",
        "revision_herramienta":1,"salida":"DATO-ANTIGUO-123"});
    e.db.completar(&reserva, "herramienta", &ejecucion.to_string(), false, 0)?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    e.db.completar(&reserva, "respuesta", "DATO-ANTIGUO-123", true, 0)?;
    let aprendida = lecciones::listar(&e.db, "raiz", 10)?.remove(0);
    assert!(aprendida.fallo < aprendida.evidencia && aprendida.evidencia < aprendida.cierre);
    let datos_estaticos = e.base.path().join("estaticos.jsonl");
    assert!(aprendizaje::exportar_sin_contextuales(&e.db, "raiz", &datos_estaticos).is_err());
    assert!(!datos_estaticos.exists());
    let estatica = e.tarea("Define qué mide el caudal")?;
    e.db.control(&estatica, "cancelar", false)?;
    aprendizaje::corregir(&e.db, &estatica, "Volumen por unidad de tiempo")?;
    assert_eq!(
        aprendizaje::exportar_sin_contextuales(&e.db, "raiz", &datos_estaticos)?,
        1
    );
    let datos = std::fs::read_to_string(datos_estaticos)?;
    assert!(datos.contains("Volumen por unidad de tiempo"));
    assert!(!datos.contains("DATO-ANTIGUO-123"));

    e.db.derivar("raiz", "hija", false, false)?;
    e.db.derivar("hija", "nieta", false, false)?;
    e.db.derivar("raiz", "lectora", true, false)?;
    let contexto = |perfil: &str, objetivo: &str| {
        let sesion = e.db.crear_sesion(perfil, None)?;
        let t =
            e.db.encolar(&sesion.id, objetivo, 8, 1, ahora(), ahora() + 300)?;
        contexto::preparar(&e.db, &politica, &t)
    };
    let pregunta = "Repite la medición de caudal para el estanque fluvial";
    let c = contexto("nieta", pregunta)?;
    assert_eq!(c.lecciones_contexto, vec![aprendida.id]);
    assert!(
        c.prompt
            .contains("Lección verificada de una tarea anterior")
    );
    assert!(c.prompt.contains("herramienta registrada comando.medir"));
    assert!(!c.prompt.contains("DATO-ANTIGUO-123"));
    assert!(
        contexto("nieta", "Explica el caudal de un río")?
            .lecciones_contexto
            .is_empty()
    );
    assert!(contexto("nieta", "17")?.lecciones_contexto.is_empty());
    assert!(contexto("lectora", pregunta)?.lecciones_contexto.is_empty());
    e.db.recurso(
        "hija",
        "herramienta",
        "medir",
        Some("cat nuevo"),
        "Medir caudal",
    )?;
    assert!(contexto("nieta", pregunta)?.lecciones_contexto.is_empty());
    Ok(())
}

#[tokio::test]
async fn el_worker_cambia_de_fuente_tras_consultas_vacias_incluso_despues_de_reiniciar()
-> Result<()> {
    use harness_vivo::progreso::{Estado, Ruta};

    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let t = e.tarea("Encuentra la referencia de comprobación")?;
    std::fs::write(e.base.path().join("proyecto/prueba.txt"), "VALIDA-271\n")?;
    let w = worker(Libreto::nuevo(vec![
        (
            "Objetivo vigente",
            json!({"accion":"herramienta","nombre":"buscar_memoria",
                                     "argumentos":{"consulta":"montaña coral"}}),
        ),
        (
            "La última búsqueda no aportó evidencia nueva",
            json!({"accion":"herramienta","nombre":"buscar_memoria",
                                     "argumentos":{"consulta":"estación lunar"}}),
        ),
        (
            "La búsqueda está bloqueada",
            json!({"accion":"herramienta","nombre":"buscar_memoria",
                                     "argumentos":{"consulta":"tren de carga"}}),
        ),
        (
            "Inspecciona una fuente directa del proyecto",
            json!({"accion":"herramienta","nombre":"buscar",
                                      "argumentos":{"patron":"anfibio-que-no-existe"}}),
        ),
        (
            "La búsqueda está bloqueada",
            json!({"accion":"herramienta","nombre":"leer_archivo",
                                     "argumentos":{"ruta":"prueba.txt"}}),
        ),
        (
            "VALIDA-271",
            json!({"accion":"finalizar","respuesta":"VALIDA-271"}),
        ),
    ]))?;

    for _ in 0..2 {
        w.procesar_uno(&mut e.db).await?.unwrap();
    }
    drop(e.db);
    e.db = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    let p = Politica::nueva(None, 100)?;
    let c = contexto::preparar(&e.db, &p, &e.db.tarea(&t)?)?;
    assert_eq!(c.progreso.estado, Estado::BusquedaEstancada);
    assert_eq!(c.progreso.intentos_sin_avance, 2);
    assert_eq!(c.ruta.ruta, Ruta::InspeccionarProyecto);
    assert!(c.razonamiento >= 2 && c.tope_razonamiento >= 256);
    assert!(!c.prompt.contains("buscar_memoria {consulta}"));
    w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(e.db.recientes_tarea(&t, "herramienta", 10)?.len(), 2);
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 10)?;
    assert_eq!(fallos.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&fallos[0].contenido)?["motivo"],
        "busqueda_estancada"
    );
    w.procesar_uno(&mut e.db).await?.unwrap();
    let c = contexto::preparar(&e.db, &p, &e.db.tarea(&t)?)?;
    assert_eq!(c.progreso.busquedas_bloqueadas, vec!["buscar_memoria"]);
    assert_eq!(c.progreso.estado, Estado::BusquedaEstancada);
    w.procesar_uno(&mut e.db).await?.unwrap();
    let c = contexto::preparar(&e.db, &p, &e.db.tarea(&t)?)?;
    assert_eq!(c.progreso.estado, Estado::Avance);
    assert!(c.prompt.contains("buscar_memoria {consulta}"));
    w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(e.db.tarea(&t)?.resultado.as_deref(), Some("VALIDA-271"));
    Ok(())
}

#[tokio::test]
async fn la_memoria_reconoce_fuentes_repetidas_y_orienta_a_la_lectura_directa() -> Result<()> {
    use harness_vivo::progreso::{Estado, Ruta};

    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let futuro = ahora() + 180;
    e.db.encolar(
        &e.sesion,
        "Ancla LIBRO-260 del informe diario",
        1,
        0,
        futuro,
        futuro + 600,
    )?;
    let documento = e.db.historial(&e.sesion, None, 1)?[0].id;
    let tarea = e.tarea("Recupera la referencia operativa")?;
    let buscar = |consulta| json!({"accion":"herramienta","nombre":"buscar_memoria","argumentos":{"consulta":consulta}});
    let w = worker(Libreto::nuevo(vec![
        ("Objetivo vigente", buscar("LIBRO-260")),
        ("LIBRO-260", buscar("LIBRO-260 asteroide")),
        (
            "La última búsqueda no aportó evidencia nueva",
            buscar("LIBRO-260 marina"),
        ),
    ]))?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?.unwrap();
    }
    let c = contexto::preparar(&e.db, &Politica::nueva(None, 100)?, &e.db.tarea(&tarea)?)?;
    assert_eq!(c.progreso.estado, Estado::BusquedaEstancada);
    assert_eq!(c.progreso.fuentes, vec![documento]);
    assert_eq!(c.ruta.ruta, Ruta::VerificarFuente);
    assert!(
        c.prompt
            .contains(&format!("leer_evento {{id:{documento}}}"))
    );
    Ok(())
}

#[test]
fn espera_de_hijo_se_desbloquea_por_plazo_y_rechaza_tareas_ajenas() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, true)?;
    let padre = e.tarea("Espera una revisión")?;
    let r = e.db.reclamar(ahora(), 20)?.unwrap();
    let otra = e.tarea("Tarea independiente")?;
    assert!(
        e.db.esperar_hijo(&r, &otra, "Solicitud inválida", Some(1))
            .is_err()
    );
    e.db.control(&otra, "cancelar", false)?;
    let h =
        e.db.delegar(&r.tarea, "a-tiempo", Some("Pendiente de acción"))?;
    let id = h["tarea"].as_str().unwrap();
    e.db.control(id, "pausar", false)?;
    e.db.esperar_hijo(&r, id, "Espera acotada", Some(20))?;
    let hasta = e.db.tarea(&padre)?.espera_hasta.unwrap();
    assert!(e.db.reclamar(hasta - 1, 10)?.is_none());
    let reanudada = e.db.reclamar(hasta, 10)?.unwrap();
    assert_eq!(reanudada.tarea.id, padre);
    let entregas = e.db.recientes_tarea(&padre, "resultado_hijo", 1)?;
    let v: Value = serde_json::from_str(&entregas[0].contenido)?;
    assert_eq!(v["entrega"], "plazo_de_espera_agotado");
    assert_eq!(v["estado"], "pausada");
    assert_eq!(e.db.tarea(id)?.estado, "pausada");
    Ok(())
}

#[tokio::test]
async fn trabajador_espera_y_retoma_con_el_dictamen_del_hijo() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, true)?;
    let padre = e.tarea("Coordina una inspección")?;
    let delegacion = e.db.delegar(
        &e.db.tarea(&padre)?,
        "inspeccion",
        Some("Inspecciona el resultado"),
    )?;
    let hijo = delegacion["tarea"].as_str().unwrap();
    let w = worker(Libreto::nuevo(vec![
        (
            "Coordina una inspección",
            json!({"accion": "esperar_hijo", "tarea": hijo, "hito": "Inspección delegada"}),
        ),
        (
            "Inspecciona el resultado",
            json!({"accion": "finalizar", "respuesta": "DICTAMEN-VERIFICADO"}),
        ),
        (
            "DICTAMEN-VERIFICADO",
            json!({"accion": "finalizar", "respuesta": "Inspección completa"}),
        ),
    ]))?;

    let esperando = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(esperando.id, padre);
    assert_eq!(esperando.espera_hijo.as_deref(), Some(hijo));
    let dictamen = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(dictamen.id, hijo);
    assert_eq!(dictamen.estado, "completa");
    let resultado = w.procesar_uno(&mut e.db).await?.unwrap();
    assert_eq!(resultado.id, padre);
    assert_eq!(resultado.resultado.as_deref(), Some("Inspección completa"));
    Ok(())
}

#[test]
fn pausa_solicitada_durante_el_modelo_impide_la_siguiente_herramienta() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let id = e.tarea("Medición pausada antes de ejecutar")?;
    let r = e.db.reclamar(ahora(), 20)?.unwrap();
    let operador = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    operador.control(&id, "pausar", false)?;
    assert_eq!(
        e.db.tarea(&id)?.control_pendiente.as_deref(),
        Some("pausar")
    );
    let accion = Decision::Herramienta {
        nombre: "bash".into(),
        argumentos: json!({"comando":"printf prueba"}),
    };
    assert!(!e.db.preparar(&r, &accion, true, "decisión demorada")?);
    let tarea = e.db.tarea(&id)?;
    assert_eq!(tarea.estado, "pausada");
    assert!(tarea.pendiente.is_none() && tarea.control_pendiente.is_none());
    assert!(e.db.recientes_tarea(&id, "decision", 1)?.is_empty());
    assert!(e.db.reclamar(ahora(), 20)?.is_none());
    operador.control(&id, "reanudar", false)?;
    assert_eq!(e.db.reclamar(ahora(), 20)?.unwrap().tarea.id, id);
    Ok(())
}

#[test]
fn cancelacion_activa_preserva_la_evidencia_en_el_limite_del_paso() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let id = e.tarea("Cancelar después del paso en vuelo")?;
    let r = e.db.reclamar(ahora(), 20)?.unwrap();
    let accion = Decision::Herramienta {
        nombre: "bash".into(),
        argumentos: json!({"comando":"printf prueba"}),
    };
    assert!(e.db.preparar(&r, &accion, true, "decisión aceptada")?);
    let operador = Almacen::abrir(&e.base.path().join("db/estado.sqlite"))?;
    operador.control(&id, "pausar", false)?;
    operador.control(&id, "cancelar", false)?;
    assert!(operador.control(&id, "pausar", false).is_err());
    assert_eq!(e.db.tarea(&id)?.estado, "activa");
    e.db.completar(&r, "herramienta", "diagnóstico guardado", false, 0)?;
    let tarea = e.db.tarea(&id)?;
    assert_eq!(tarea.estado, "cancelada");
    assert_eq!(tarea.paso, 1);
    assert!(tarea.control_pendiente.is_none());
    assert_eq!(
        e.db.recientes_tarea(&id, "herramienta", 1)?[0].contenido,
        "diagnóstico guardado"
    );
    assert!(e.db.reclamar(ahora(), 20)?.is_none());
    Ok(())
}

#[test]
fn pausa_solicitada_y_caida_del_worker_mantienen_revision_de_efectos() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let id = e.tarea("Interrumpida durante un efecto")?;
    let r = e.db.reclamar(ahora(), 10)?.unwrap();
    let accion = Decision::Herramienta {
        nombre: "bash".into(),
        argumentos: json!({"comando":"printf prueba"}),
    };
    assert!(e.db.preparar(&r, &accion, true, "dispuesta")?);
    e.db.control(&id, "pausar", false)?;
    assert!(e.db.reclamar(ahora() + 12, 20)?.is_none());
    let tarea = e.db.tarea(&id)?;
    assert_eq!(tarea.estado, "pausada");
    assert!(tarea.control_pendiente.is_none());
    assert!(e.db.control(&id, "reanudar", false).is_err());
    e.db.control(&id, "reanudar", true)?;
    assert_eq!(e.db.tarea(&id)?.estado, "en_cola");
    Ok(())
}

#[tokio::test]
async fn buscar_devuelve_rutas_relativas_al_proyecto() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let t = e.tarea("Encuentra la clave de cierre")?;
    std::fs::create_dir(e.base.path().join("proyecto/logs"))?;
    std::fs::write(
        e.base.path().join("proyecto/logs/c.txt"),
        "ruido\nCLAVE = OBSIDIANA-774\n",
    )?;
    let w = worker(Libreto::nuevo(vec![(
        "Objetivo vigente",
        json!({"accion":"herramienta","nombre":"buscar","argumentos":{"patron":"CLAVE"}}),
    )]))?;
    w.procesar_uno(&mut e.db).await?.unwrap();
    let pasos = e.db.recientes_tarea(&t, "herramienta", 1)?;
    let salida = serde_json::from_str::<Value>(&pasos[0].contenido)?["salida"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert_eq!(salida, "logs/c.txt:2:CLAVE = OBSIDIANA-774");
    Ok(())
}

/// Motor nativo con ventana de 2.048 tokens que cuenta 3 bytes por token, incluidas las
/// salidas de herramienta del tramo, y guarda lo que recibió en cada llamada.
#[derive(Clone)]
struct VentanaChica {
    respuestas: Arc<Mutex<VecDeque<Value>>>,
    recibidos: Arc<Mutex<Vec<Vec<String>>>>,
}

impl FabricaMotores for VentanaChica {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for VentanaChica {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            let r = self.respuestas.lock().unwrap().pop_front();
            Ok(r.expect("falta respuesta simulada").to_string())
        })
    }

    fn ventana(&self, _plazo: Duration) -> Futuro<'_, Option<harness_vivo::motor::Ventana>> {
        Box::pin(async {
            Ok(Some(harness_vivo::motor::Ventana {
                tokens: 2048,
                margen: 16,
                razonamiento_nativo: true,
            }))
        })
    }

    fn contar_herramientas<'a>(
        &'a self,
        e: harness_vivo::motor::Entrada<'a>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
        _plazo: Duration,
    ) -> Futuro<'a, Option<u32>> {
        Box::pin(async move {
            let pasos: usize = nativa
                .pasos
                .iter()
                .map(|p| p.resultado.len() + p.argumentos.to_string().len())
                .sum();
            let aviso = nativa.aviso_final.as_deref().map_or(0, str::len);
            Ok(Some(((e.prompt.len() + pasos + aviso) / 3) as u32))
        })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.recibidos
            .lock()
            .unwrap()
            .push(nativa.pasos.iter().map(|p| p.resultado.clone()).collect());
        Box::pin(async move { self.responder(s).await.map(Into::into) })
    }
}

#[tokio::test]
async fn una_ventana_de_2048_tokens_basta_aunque_el_tramo_lea_archivos_grandes() -> Result<()> {
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        false,
        false,
    )?;
    let t = e.tarea("Lee a.txt, b.txt y c.txt y responde la clave de c.txt")?;
    for (nombre, clave) in [
        ("a.txt", "ALFA-1"),
        ("b.txt", "BETA-2"),
        ("c.txt", "GAMMA-3"),
    ] {
        let mut texto = (0..60)
            .map(|i| format!("{nombre} línea {i:02} {}", "relleno ".repeat(11)))
            .collect::<Vec<_>>()
            .join("\n");
        texto.push_str(&format!("\nCLAVE = {clave}\n"));
        std::fs::write(e.base.path().join("proyecto").join(nombre), texto)?;
    }
    let leer =
        |r: &str| json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":r}});
    let motor = VentanaChica {
        respuestas: Arc::new(Mutex::new(VecDeque::from([
            leer("a.txt"),
            leer("b.txt"),
            leer("c.txt"),
            json!({"accion":"finalizar","respuesta":"GAMMA-3"}),
        ]))),
        recibidos: Arc::default(),
    };
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?.unwrap();
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let decisiones = e.db.recientes_tarea(&t, "decision", 8)?;
    assert_eq!(decisiones.len(), 4);
    for d in &decisiones {
        let v: Value = serde_json::from_str(&d.contenido)?;
        let ajuste = &v["ajuste_modelo"];
        let entrada = ajuste["entrada_tokens"].as_u64().unwrap();
        let salida = ajuste["max_salida_tokens"].as_u64().unwrap();
        assert!(entrada + salida <= 2048 - 16, "{ajuste}");
    }
    let ultima: Value = serde_json::from_str(&decisiones[0].contenido)?;
    assert!(
        ultima["ajuste_modelo"]["pasos_compactados"]
            .as_u64()
            .unwrap()
            >= 2
    );
    let recibidos = motor.recibidos.lock().unwrap();
    let final_ = recibidos.last().unwrap();
    assert_eq!(final_.len(), 3);
    assert!(
        final_[0].starts_with("[Salida retirada para caber en la ventana:"),
        "{}",
        final_[0]
    );
    assert!(final_[0].contains("leer_evento"));
    // La salida más reciente conserva su final, donde está la clave.
    assert!(
        final_[2].contains("CLAVE = GAMMA-3"),
        "largo {} · fin: {}",
        final_[2].len(),
        &final_[2][final_[2].len().saturating_sub(300)..]
    );
    Ok(())
}

/// Pasos nativos y aviso final que recibió el motor en una llamada.
type Visto = (Vec<String>, Option<String>);

/// Motor nativo que entrega respuestas ya extraídas (con lecturas en cola) y guarda lo que vio.
#[derive(Clone, Default)]
struct Guion {
    respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
    vistos: Arc<Mutex<Vec<Visto>>>,
}

impl FabricaMotores for Guion {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for Guion {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        _s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.vistos.lock().unwrap().push((
            nativa
                .pasos
                .iter()
                .map(|p| p.nombre.clone() + " " + &p.argumentos.to_string())
                .collect(),
            nativa.aviso_final.clone(),
        ));
        let r = self.respuestas.lock().unwrap().pop_front();
        Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
    }
}

#[tokio::test]
async fn las_lecturas_pedidas_juntas_se_ejecutan_sin_volver_a_llamar_al_modelo() -> Result<()> {
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        false,
        false,
    )?;
    let t = e.tarea("Compara a.txt, b.txt y c.txt")?;
    for n in ["a.txt", "b.txt", "c.txt"] {
        std::fs::write(
            e.base.path().join("proyecto").join(n),
            format!("contenido de {n}\n"),
        )?;
    }
    let leer = |r: &str| Decision::Herramienta {
        nombre: "leer_archivo".into(),
        argumentos: json!({"ruta": r}),
    };
    let respuesta = |d: &Decision, cola: Vec<Decision>, aviso: Option<&str>| {
        harness_vivo::motor::RespuestaAcotada {
            texto: serde_json::to_string(d).unwrap(),
            entrada: None,
            entrada_cache: None,
            salida: None,
            razonamiento: None,
            razonamiento_texto: None,
            aviso: aviso.map(Into::into),
            en_cola: cola,
            ..Default::default()
        }
    };
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        respuesta(
            &leer("a.txt"),
            vec![leer("b.txt"), leer("c.txt")],
            Some(r#"2 lecturas adicionales en cola: leer_archivo {"ruta":"b.txt"} | leer_archivo {"ruta":"c.txt"}"#),
        ),
        respuesta(
            &Decision::Finalizar {
                respuesta: "iguales salvo el nombre".into(),
            },
            vec![],
            None,
        ),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?.unwrap();
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let vistos = motor.vistos.lock().unwrap();
    assert_eq!(vistos.len(), 2, "el modelo solo debe llamarse dos veces");
    let (pasos, aviso) = &vistos[1];
    assert_eq!(pasos.len(), 3);
    assert!(
        pasos[1].contains("b.txt") && pasos[2].contains("c.txt"),
        "{pasos:?}"
    );
    // Un lote limpio de lecturas NO debe emitir `aviso_final` efímero (como el lote limpio de
    // escrituras en tests/mvp_v4_largo.rs): `guia_llamada_anterior` omite lotes limpios.
    assert!(
        !aviso
            .as_deref()
            .unwrap_or_default()
            .contains("las ejecutó en orden"),
        "un lote limpio de lecturas no debe emitir aviso efímero: {aviso:?}"
    );
    // Las lecturas en cola no generan decisiones nuevas: solo las dos llamadas al modelo.
    assert_eq!(e.db.recientes_tarea(&t, "decision", 8)?.len(), 2);
    assert_eq!(e.db.recientes_tarea(&t, "herramienta", 8)?.len(), 3);
    Ok(())
}

#[tokio::test]
async fn una_respuesta_cortada_vuelve_al_modelo_con_la_guia_para_escribir_por_partes() -> Result<()>
{
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        true,
        false,
    )?;
    let t = e.tarea("Escribe src/lib.rs según SPEC.md")?;
    let respuesta = |d: Decision| harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&d).unwrap(),
        ..Default::default()
    };
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        respuesta(Decision::Herramienta {
            nombre: harness_vivo::motor::RESPUESTA_CORTADA.into(),
            argumentos: json!({"herramienta": "escribir_archivo", "tokens": 8192}),
        }),
        respuesta(Decision::Finalizar {
            respuesta: "lo escribo por partes".into(),
        }),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        if w.procesar_uno(&mut e.db).await?.is_none() {
            break;
        }
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert!(e.db.recientes_tarea(&t, "error_motor", 4)?.is_empty());
    let vistos = motor.vistos.lock().unwrap();
    assert_eq!(vistos.len(), 2);
    let (pasos, _) = &vistos[1];
    assert!(
        pasos.len() == 1 && pasos[0].starts_with("escribir_archivo"),
        "{pasos:?}"
    );
    let fallo = &e.db.recientes_tarea(&t, "fallo_herramienta", 1)?[0];
    assert!(
        fallo.contenido.contains("8192 tokens")
            && fallo.contenido.contains("partes con anexar:true")
    );
    assert!(!e.base.path().join("proyecto/src/lib.rs").exists());
    Ok(())
}

#[tokio::test]
async fn tras_dos_cortes_la_guia_da_el_tamano_de_parte_y_anexar_completa_el_archivo() -> Result<()>
{
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea("Escribe src/lib.rs según SPEC.md")?;
    let respuesta = |d: Decision| harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&d).unwrap(),
        ..Default::default()
    };
    let corte = || {
        respuesta(Decision::Herramienta {
            nombre: harness_vivo::motor::RESPUESTA_CORTADA.into(),
            argumentos: json!({"herramienta": "escribir_archivo", "tokens": 8448,
                "ruta": "src/lib.rs", "lineas": 300}),
        })
    };
    let escribir = |contenido: &str, anexar: bool| {
        respuesta(Decision::Herramienta {
            nombre: "escribir_archivo".into(),
            argumentos: json!({"ruta": "src/lib.rs", "contenido": contenido, "anexar": anexar}),
        })
    };
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        corte(),
        corte(),
        escribir("pub fn a() {}\n", false),
        escribir("pub fn b() {}\n", true),
        respuesta(Decision::Herramienta {
            nombre: "bash".into(),
            argumentos: json!({"comando": "rustc --crate-type lib src/lib.rs -o /tmp/lib_test.rlib"}),
        }),
        respuesta(Decision::Finalizar {
            respuesta: "listo".into(),
        }),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..6 {
        if w.procesar_uno(&mut e.db).await?.is_none() {
            break;
        }
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 2)?;
    let guia = |i: usize| {
        serde_json::from_str::<Value>(&fallos[i].contenido).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    // El más reciente primero: el segundo corte avisa que va seguido.
    assert!(guia(0).contains("~300 líneas de src/lib.rs"), "{}", guia(0));
    assert!(guia(0).contains("como máximo ~150 líneas"), "{}", guia(0));
    assert!(guia(0).contains("corte n.º 2 seguido"), "{}", guia(0));
    assert!(!guia(1).contains("seguido"), "{}", guia(1));
    assert_eq!(
        std::fs::read_to_string(e.base.path().join("proyecto/src/lib.rs"))?,
        "pub fn a() {}\npub fn b() {}\n"
    );
    let anexo = &e.db.recientes_tarea(&t, "herramienta", 2)?[1];
    assert!(
        anexo.contenido.contains("Agregué 1 líneas"),
        "{}",
        anexo.contenido
    );
    // Tras cada corte, la guía del resultado es la única orientación: nada de "inspecciona una fuente".
    let vistos = motor.vistos.lock().unwrap();
    for (_, aviso) in &vistos[1..3] {
        let aviso = aviso.as_deref().unwrap_or_default();
        assert!(!aviso.contains("Recuperación del turno"), "{aviso}");
    }
    Ok(())
}

/// Motor simulado que guarda el primer mensaje (prompt) y los pasos de cada llamada.
#[derive(Clone, Default)]
struct GuionPrompt {
    respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
    vistos: Arc<Mutex<Vec<(String, usize)>>>,
}

impl FabricaMotores for GuionPrompt {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for GuionPrompt {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.vistos
            .lock()
            .unwrap()
            .push((s.prompt.to_owned(), nativa.pasos.len()));
        let r = self.respuestas.lock().unwrap().pop_front();
        Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
    }
}

#[tokio::test]
async fn con_muchos_pasos_el_primer_mensaje_no_cambia_entre_retiros_de_bloque() -> Result<()> {
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        true,
        false,
    )?;
    let t = e.tarea_con_pasos("Escribe los archivos de SPEC.md", 80)?;
    let motor = GuionPrompt::default();
    let total = 45;
    motor
        .respuestas
        .lock()
        .unwrap()
        .extend((0..total).map(|i| harness_vivo::motor::RespuestaAcotada {
            texto: serde_json::to_string(&Decision::Herramienta {
                nombre: "escribir_archivo".into(),
                argumentos: json!({"ruta": format!("f{i}.txt"), "contenido": format!("contenido-unico-{i}\n")}),
            })
            .unwrap(),
            entrada: None,
            entrada_cache: None,
            salida: None,
            razonamiento: None,
            razonamiento_texto: None,
            aviso: None,
            en_cola: vec![],
            ..Default::default()
        }));
    let w = worker(motor.clone())?;
    for _ in 0..total {
        w.procesar_uno(&mut e.db).await?;
    }
    let vistos = motor.vistos.lock().unwrap();
    assert_eq!(vistos.len(), total, "{:?}", e.db.tarea(&t)?.resultado);
    // Paso k (desde 0) ve k pasos previos: con 33 a 45 el bloque retirado es el mismo (16).
    for k in 34..total {
        assert_eq!(vistos[k].1, k - 16, "pasos completos en la llamada {k}");
        assert_eq!(
            vistos[k].0, vistos[33].0,
            "el primer mensaje cambió en la llamada {k}"
        );
    }
    // Los pasos retirados van resumidos, no completos.
    assert!(
        vistos[40]
            .0
            .contains("Pasos anteriores retirados del contexto")
    );
    assert!(
        !vistos[40].0.contains("contenido-unico-3"),
        "{}",
        vistos[40].0
    );
    Ok(())
}

#[tokio::test]
async fn avisa_codigo_sin_compilar_y_presupuesto_solo_con_su_senal() -> Result<()> {
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        true,
        false,
    )?;
    e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let respuesta = |nombre: &str, argumentos: Value| harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&Decision::Herramienta {
            nombre: nombre.into(),
            argumentos,
        })
        .unwrap(),
        entrada: None,
        entrada_cache: None,
        salida: None,
        razonamiento: None,
        razonamiento_texto: None,
        aviso: None,
        en_cola: vec![],
        ..Default::default()
    };
    let escribir = |i: usize| {
        respuesta(
            "escribir_archivo",
            json!({"ruta": format!("src/m{i}.rs"), "contenido": format!("pub fn f{i}() {{}}\n")}),
        )
    };
    let motor = Guion::default();
    {
        let mut r = motor.respuestas.lock().unwrap();
        r.extend((0..8).map(escribir));
        r.push_back(respuesta(
            "bash",
            json!({"comando": "cargo check --version"}),
        ));
        r.extend((8..17).map(escribir));
    }
    let w = worker(motor.clone())?;
    for _ in 0..18 {
        w.procesar_uno(&mut e.db).await?;
    }
    let vistos = motor.vistos.lock().unwrap();
    let aviso = |k: usize| vistos[k].1.clone().unwrap_or_default();
    // Tras 7 archivos no hay aviso; al 8.º sí, y con sus rutas.
    for k in 0..8 {
        assert!(!aviso(k).contains("sin compilar"), "paso {k}: {}", aviso(k));
    }
    assert!(
        aviso(8).contains("Llevas 8 archivos de código"),
        "{}",
        aviso(8)
    );
    assert!(aviso(8).contains("src/m0.rs"), "{}", aviso(8));
    // Después de compilar, la cuenta vuelve a empezar.
    assert!(!aviso(9).contains("sin compilar"), "{}", aviso(9));
    assert!(
        aviso(17).contains("Llevas 8 archivos de código"),
        "{}",
        aviso(17)
    );
    // Con un tope breve, como el de un agente hijo, los pasos sí son un límite: se avisa, y solo cuando quedan pocos.
    assert!(
        aviso(17).contains("Presupuesto: quedan 3 de 20 pasos"),
        "{}",
        aviso(17)
    );
    assert!((0..12).all(|k| !aviso(k).contains("Presupuesto")));
    Ok(())
}

/// El tope de pasos es cada cuánto se mira si avanza (2026-12-14): si cambia archivos, se abre otro tramo y se le pide repasar.
#[tokio::test]
async fn al_llegar_al_tope_se_abre_otro_tramo_si_la_tarea_avanza() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("escribe las notas", 26)?;
    let motor = Guion::default();
    {
        let mut r = motor.respuestas.lock().unwrap();
        r.extend((0..27).map(|i| {
            herramienta(
                "escribir_archivo",
                json!({"ruta": format!("n{i}.md"), "contenido": "x"}),
            )
        }));
        r.push_back(finalizar());
    }
    let w = worker(motor.clone())?;
    for _ in 0..28 {
        w.procesar_uno(&mut e.db).await?;
    }
    let tarea = e.db.tarea(&t)?;
    assert_eq!(
        (tarea.estado.as_str(), tarea.paso, tarea.max_pasos),
        ("completa", 28, 56)
    );
    let vistos = motor.vistos.lock().unwrap();
    let dice = |texto: &str| -> Vec<usize> {
        (0..vistos.len())
            .filter(|&k| vistos[k].1.as_ref().is_some_and(|a| a.contains(texto)))
            .collect()
    };
    assert_eq!(
        dice("Llevas 25 pasos y sigues avanzando"),
        [25],
        "una vez, en el turno en que se abre"
    );
    assert!(
        dice("Presupuesto").is_empty(),
        "mientras avanza, los pasos no son un límite: ni se le nombran"
    );
    assert!(dice("último paso").is_empty() && dice("Presupuesto").is_empty());
    Ok(())
}

/// Si el tiempo se acaba antes que los pasos, el paso que viene es el último: la tarea cierra con un resumen y no en seco.
#[tokio::test]
async fn cuando_el_tiempo_se_acaba_el_paso_que_viene_es_el_ultimo() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("escribe las notas", 40)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "nota.md", "contenido": "x"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    w.procesar_uno(&mut e.db).await?;
    // La tarea empezó hace una hora y le quedan dos minutos.
    let sql = rusqlite::Connection::open(e.base.path().join("db/estado.sqlite"))?;
    sql.execute("UPDATE eventos SET fecha=fecha-3480", [])?;
    sql.execute("UPDATE tareas SET limite=?1", [ahora() + 120])?;
    w.procesar_uno(&mut e.db).await?;
    let tarea = e.db.tarea(&t)?;
    assert_eq!(
        (tarea.estado.as_str(), tarea.paso, tarea.max_pasos),
        ("fallida", 2, 2)
    );
    assert!(
        tarea
            .resultado
            .as_deref()
            .is_some_and(|r| r.starts_with("[agotada: se acabó el tiempo")),
        "{:?}",
        tarea.resultado
    );
    let vistos = motor.vistos.lock().unwrap();
    assert!(
        vistos[1]
            .1
            .as_ref()
            .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "{:?}",
        vistos[1].1
    );
    Ok(())
}

/// Sin avance el tope sigue siendo el final, con su último paso para responder.
#[tokio::test]
async fn si_la_tarea_no_avanza_el_tope_la_termina() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("busca la función", 26)?;
    let motor = Guion::default();
    {
        let mut r = motor.respuestas.lock().unwrap();
        // Dos llamadas que se turnan: ni se repiten seguidas ni muestran nada nuevo.
        r.extend(
            (0..25)
                .map(|i| herramienta("listar", json!({"ruta": if i % 2 == 0 { "." } else { "" }}))),
        );
        r.push_back(finalizar());
    }
    let w = worker(motor.clone())?;
    for _ in 0..26 {
        w.procesar_uno(&mut e.db).await?;
    }
    let tarea = e.db.tarea(&t)?;
    assert_eq!((tarea.paso, tarea.max_pasos), (26, 26));
    let vistos = motor.vistos.lock().unwrap();
    assert!(
        vistos[25]
            .1
            .as_ref()
            .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "{:?}",
        vistos[25].1
    );
    Ok(())
}

/// Al cerrar, alguien que no vio la conversación compara el pedido con los archivos. Lo que anota vuelve para corregirse, y se
/// revisa otra vez mientras haya cambios.
#[tokio::test]
async fn un_cierre_con_cambios_se_revisa_con_ojos_frescos_hasta_que_no_hay_fallas() -> Result<()> {
    let mut e = entorno_simulado()?;
    e.tarea_con_pasos("¿qué notas hay?", 40)?;
    let motor = GuionPrompt::default();
    motor.respuestas.lock().unwrap().push_back(finalizar());
    let w = worker_que_revisa(motor.clone())?;
    w.procesar_uno(&mut e.db).await?;
    let t = e.tarea_con_pasos("escribe la nota del martes", 40)?;
    let escribe = |texto: &str| {
        herramienta(
            "escribir_archivo",
            json!({"ruta": "nota.md", "contenido": texto}),
        )
    };
    motor.respuestas.lock().unwrap().extend([
        escribe("es lunes"),
        finalizar(),
        "1. nota.md:1 dice lunes y debía decir martes."
            .to_owned()
            .into(),
        escribe("es martes"),
        finalizar(),
        "SIN FALLAS".to_owned().into(),
    ]);
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let vistos = motor.vistos.lock().unwrap();
    assert_eq!(vistos.len(), 7);
    // El revisor parte de cero: el pedido y el archivo como quedó, sin la conversación.
    for (k, texto) in [(3, "1\tes lunes"), (6, "1\tes martes")] {
        let (pedido, pasos) = &vistos[k];
        assert!(
            *pasos == 0 && pedido.contains("escribe la nota del martes") && pedido.contains(texto),
            "{pedido}"
        );
        assert!(
            pedido.contains("Ya se entregó, no lo revises:\n- ¿qué notas hay?\n"),
            "{pedido}"
        );
    }
    // La segunda vuelta comprueba lo anotado en la primera; no abre otra lista.
    assert!(
        vistos[3].0.contains("Busca qué no cumple el pedido")
            && !vistos[3].0.contains("Las fallas que se anotaron")
    );
    assert!(
        vistos[6].0.contains("debía decir martes") && vistos[6].0.contains("No busques nada más"),
        "{}",
        vistos[6].0
    );
    let motivo =
        e.db.eventos_tarea_desde(&t, 0)?
            .into_iter()
            .find(|x| x.tipo == "cierre_sin_comprobar");
    assert!(
        motivo.is_some_and(|x| x.contenido.contains("debía decir martes")
            && x.contenido.contains("reproduce cada punto"))
    );
    Ok(())
}

/// Si el revisor no responde, la tarea cierra igual: la revisión ayuda, no bloquea.
#[tokio::test]
async fn si_el_revisor_no_responde_la_tarea_cierra() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("escribe la nota", 40)?;
    let motor = GuionPrompt::default();
    let nota = herramienta(
        "escribir_archivo",
        json!({"ruta": "nota.md", "contenido": "hola"}),
    );
    motor.respuestas.lock().unwrap().extend([nota, finalizar()]);
    let w = worker_que_revisa(motor.clone())?;
    for _ in 0..2 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(
        (
            e.db.tarea(&t)?.estado.as_str(),
            motor.vistos.lock().unwrap().len()
        ),
        ("completa", 3)
    );
    let revision =
        e.db.eventos_tarea_desde(&t, 0)?
            .into_iter()
            .find(|x| x.tipo == "revision");
    assert!(
        revision.is_some_and(|x| x.contenido.contains("falta respuesta simulada")),
        "queda registrado por qué no se revisó"
    );
    Ok(())
}

#[tokio::test]
async fn un_pedido_de_solo_mirar_cierra_sin_revision() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("¿qué hay aquí?", 40)?;
    let motor = Guion::default();
    motor
        .respuestas
        .lock()
        .unwrap()
        .extend([herramienta("listar", json!({"ruta": "."})), finalizar()]);
    let w = worker_que_revisa(motor.clone())?;
    for _ in 0..2 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    Ok(())
}

/// Tras tres negativas seguidas de la misma comprobación ya aprobada toca cerrar; si la compuerta rechaza ese cierre, la cuenta
/// vuelve a cero y el modelo recupera sus herramientas.
#[tokio::test]
async fn tres_negativas_piden_cierre_y_un_rechazo_reinicia_la_cuenta() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    #[derive(Clone, Default)]
    struct GuionCierre {
        respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
        turnos: Arc<Mutex<Vec<(bool, Option<String>)>>>,
    }
    impl FabricaMotores for GuionCierre {
        fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
            Ok(Box::new(self.clone()))
        }
    }
    impl Motor for GuionCierre {
        fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
            Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
        }
        fn responder_con_herramientas<'a>(
            &'a self,
            _s: Solicitud<'a>,
            _salida: Option<u32>,
            nativa: &'a harness_vivo::motor::ConversacionNativa,
        ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
            self.turnos
                .lock()
                .unwrap()
                .push((nativa.cerrar, nativa.aviso_final.clone()));
            let r = self.respuestas.lock().unwrap().pop_front();
            Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
        }
    }

    let t = e.tarea_con_pasos("escribe test_a.py y pruébalo", 30)?;
    let motor = GuionCierre::default();
    let probar = || herramienta("bash", json!({"comando": "python3 -m unittest test_a.py"}));
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "test_a.py", "contenido": "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1, 1)\n"}),
        ),
        probar(), // verde
        probar(), // negativa 1
        probar(), // negativa 2
        probar(), // negativa 3 -> el siguiente turno pide cierre
        finalizar(), // turno de cierre; el revisor lo rechaza
        "1. test_a.py:3 agrega otro caso.".to_owned().into(),
        probar(), // negativa 1 tras rechazo (cuenta reiniciada)
        probar(), // negativa 2 tras rechazo
        probar(), // negativa 3 tras rechazo -> vuelve a pedir cierre
        finalizar(),
        "SIN FALLAS".to_owned().into(),
    ]);
    let w = worker_que_revisa(motor.clone())?;
    for _ in 0..10 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let turnos = motor.turnos.lock().unwrap();
    // Índices del trabajador (saltando las 2 llamadas del revisor en 6 y 11):
    // 0: escribir, 1: probar verde, 2..4: 3 negativas, 5: cierre (cerrar=true),
    // 6: revisor (rechaza), 7..9: 3 negativas tras rechazo (cerrar=false), 10: cierre (cerrar=true), 11: revisor (SIN FALLAS).
    assert!(
        !turnos[4].0,
        "antes de la tercera negativa no pide cierre: {:?}",
        turnos[4]
    );
    assert!(
        turnos[5].0
            && turnos[5]
                .1
                .as_deref()
                .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "tras 3 negativas debe pedir cierre: {:?}",
        turnos[5]
    );
    for idx in [7, 8, 9] {
        assert!(
            !turnos[idx].0,
            "tras rechazo de cierre la cuenta se reinicia (turno {idx}): {:?}",
            turnos[idx]
        );
    }
    assert!(
        turnos[10].0
            && turnos[10]
                .1
                .as_deref()
                .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "tras 3 nuevas negativas vuelve a pedir cierre: {:?}",
        turnos[10]
    );
    Ok(())
}

/// Diez fallos seguidos ya no matan la tarea en seco: el paso siguiente es el último y el modelo cierra con resumen.
#[tokio::test]
async fn diez_fallos_seguidos_terminan_con_resumen() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("lee los archivos faltantes", 30)?;
    let motor = Guion::default();
    {
        let mut r = motor.respuestas.lock().unwrap();
        for i in 0..10 {
            r.push_back(herramienta(
                "leer_archivo",
                json!({"ruta": format!("no_existe_{i}.txt")}),
            ));
        }
        r.push_back(simulada(Decision::Finalizar {
            respuesta: "Resumen final: ninguno de los archivos existía.".into(),
        }));
    }
    let w = worker(motor.clone())?;
    for _ in 0..10 {
        w.procesar_uno(&mut e.db).await?;
    }
    let intermedia = e.db.tarea(&t)?;
    assert_eq!(
        (
            intermedia.estado.as_str(),
            intermedia.paso,
            intermedia.max_pasos
        ),
        ("en_cola", 10, 11)
    );
    let tramos = e.db.recientes_tarea(&t, "tramo", 5)?;
    assert!(
        tramos
            .iter()
            .any(|ev| ev.contenido.contains("\"motivo\":\"fallos\"")),
        "{tramos:?}"
    );

    w.procesar_uno(&mut e.db).await?;
    let tarea = e.db.tarea(&t)?;
    assert_eq!(
        (tarea.estado.as_str(), tarea.paso, tarea.max_pasos),
        ("fallida", 11, 11)
    );
    let res = tarea.resultado.as_deref().unwrap_or_default();
    assert!(
        res.starts_with("[agotada: demasiadas llamadas seguidas sin resultado")
            && res.contains("Resumen final: ninguno de los archivos existía."),
        "{res}"
    );
    let vistos = motor.vistos.lock().unwrap();
    assert!(
        vistos[10]
            .1
            .as_deref()
            .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "{:?}",
        vistos[10].1
    );
    Ok(())
}

/// Editar código y probar en la misma llamada con pruebas aún en rojo es avanzar depurando: 12 seguidas no disparan el corte.
#[tokio::test]
async fn doce_ediciones_con_prueba_en_rojo_no_cortan_la_tarea() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(proyecto.join("a.py"), "VAL = 0\n")?;
    std::fs::write(
        proyecto.join("test_a.py"),
        "import unittest, a\nclass T(unittest.TestCase):\n    def test_val(self):\n        self.assertEqual(a.VAL, 99)\n",
    )?;
    let t = e.tarea_con_pasos("haz pasar test_a.py ajustando a.py", 30)?;
    let motor = Guion::default();
    {
        let mut r = motor.respuestas.lock().unwrap();
        for i in 1..=12 {
            r.push_back(herramienta(
                "bash",
                json!({"comando": format!("sed -i 's/VAL = .*/VAL = {i}/' a.py && python3 -B -m unittest test_a.py")}),
            ));
        }
        r.push_back(herramienta(
            "bash",
            json!({"comando": "sed -i 's/VAL = .*/VAL = 99/' a.py && python3 -B -m unittest test_a.py"}),
        ));
        r.push_back(herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest test_a.py"}),
        ));
        r.push_back(finalizar());
    }
    let w = worker(motor.clone())?;
    for _ in 0..12 {
        w.procesar_uno(&mut e.db).await?;
    }
    let tras_doce = e.db.tarea(&t)?;
    assert_eq!(
        (
            tras_doce.estado.as_str(),
            tras_doce.paso,
            tras_doce.max_pasos
        ),
        ("en_cola", 12, 30)
    );
    assert!(
        e.db.recientes_tarea(&t, "tramo", 5)?.is_empty(),
        "no debió bajar el tope por fallos mientras depuraba"
    );

    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    Ok(())
}

/// Cuando varios archivos cambiados exceden el presupuesto del revisor, nombra todos los que no caben y sigue intentando con los más chicos.
#[tokio::test]
async fn revisor_nombra_todos_los_archivos_que_no_caben() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("crea los bloques de datos y el índice", 40)?;
    let bloque: String = (0..500)
        .map(|i| format!("linea {i:03} {:x<55}\n", ""))
        .collect();
    assert!(
        bloque.len() < 40_000 && bloque.len() > 30_000,
        "len={}",
        bloque.len()
    );
    let motor = GuionPrompt::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "a.txt", "contenido": bloque}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "b.txt", "contenido": bloque}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "c.txt", "contenido": bloque}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "d.txt", "contenido": bloque}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "e.txt", "contenido": bloque}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "f.txt", "contenido": "indice corto\n"}),
        ),
        finalizar(),
        "SIN FALLAS".to_owned().into(),
    ]);
    let w = worker_que_revisa(motor.clone())?;
    for _ in 0..7 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let vistos = motor.vistos.lock().unwrap();
    let prompt_revisor = &vistos.last().unwrap().0;
    assert!(
        prompt_revisor.contains("Estos también cambiaron, pero no caben aquí:")
            && prompt_revisor.contains("No los viste: no digas que faltan."),
        "{prompt_revisor}"
    );
    let linea_aviso = prompt_revisor
        .lines()
        .find(|l| l.contains("Estos también cambiaron, pero no caben aquí:"))
        .unwrap_or_default();
    assert!(
        linea_aviso.contains("d.txt") && linea_aviso.contains("e.txt"),
        "debe nombrar todos los que no caben: {linea_aviso}"
    );
    assert!(
        prompt_revisor.contains("=== f.txt ==="),
        "un archivo chico después de los grandes sigue cabiendo"
    );
    Ok(())
}

/// Los límites del sandbox son blandos (`ulimit -S`): protegen por defecto, pero permiten subirlos adentro (p. ej. AddressSanitizer).
#[tokio::test]
async fn limites_del_sandbox_son_blandos() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    let t = e.tarea("comprueba ulimit dentro del sandbox")?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().push_back(herramienta(
        "bash",
        json!({"comando": "echo \"S=$(ulimit -S -d) H=$(ulimit -H -d)\"; ulimit -S -d unlimited && echo \"SUBIO=$(ulimit -S -d)\""}),
    ));
    let w = worker(motor)?;
    w.procesar_uno(&mut e.db).await?;
    let paso = &e.db.recientes_tarea(&t, "herramienta", 1)?[0];
    let salida = serde_json::from_str::<Value>(&paso.contenido)?["salida"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        salida.contains("S=8388608 "),
        "el tope blando debe quedar activo: {salida}"
    );
    assert!(
        !salida.contains("H=8388608"),
        "el tope duro no debe quedar rebajado a 8 GB: {salida}"
    );
    assert!(
        salida.contains("SUBIO="),
        "debe poder subirse el tope blando adentro: {salida}"
    );
    Ok(())
}

/// Una comprobación que sale con código 0 pero corrió 0 pruebas (`Ran 0 tests`) es un bug silencioso:
/// se rechaza en vez de darse por verde y queda registrada en SQLite y en `diagnostico.jsonl`.
#[tokio::test]
async fn bug_silencioso_pruebas_en_cero_bloquea_verde_y_queda_en_diagnostico() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(
        proyecto.join("test_a.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_real(self): self.assertEqual(1, 1)\n",
    )?;
    let t = e.tarea_con_pasos("ejecuta las pruebas de test_a.py", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("bash", json!({"comando": "python3 -B -m unittest discover -s . -p 'test_nada_*.py' 2>&1 | tail -5"})),
        herramienta("bash", json!({"comando": "python3 -B -m unittest test_a.py"})),
        finalizar(),
    ]);
    let w = worker(motor)?;
    w.procesar_uno(&mut e.db).await?;
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 2)?;
    assert_eq!(fallos.len(), 1, "Ran 0 tests debe bloquear el falso verde");
    assert!(
        fallos[0].contenido.contains("pruebas_en_cero"),
        "{}",
        fallos[0].contenido
    );

    let inf = harness_vivo::diagnostico::recopilar_diagnostico(&e.db, 10)?;
    assert_eq!(inf.anomalias_por_clase.get("pruebas_en_cero"), Some(&1));
    assert!(harness_vivo::diagnostico::ruta_bitacora(&e.db).is_file());

    w.procesar_uno(&mut e.db).await?;
    w.procesar_uno(&mut e.db).await?;
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    Ok(())
}

/// Alternar la misma prueba ya aprobada cambiando solo flags cosméticos (`-q` ↔ `-v`) sin editar código
/// cuenta como redundante y tras 3 negativas pide el turno de cierre en vez de quemar pasos hasta el tope.
#[tokio::test]
async fn alternar_flags_en_comprobacion_verde_dispara_cierre_oportuno() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(
        proyecto.join("test_a.py"),
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(2, 2)\n",
    )?;
    let t = e.tarea_con_pasos("corre test_a.py y reporta", 30)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest test_a.py"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest -v test_a.py"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest -q test_a.py"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest -v test_a.py 2>&1 | tail -5"}),
        ), // rechazo 1 (>=3 verdes equiv)
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest -q test_a.py"}),
        ), // rechazo 2
        herramienta(
            "bash",
            json!({"comando": "python3 -B -m unittest -v test_a.py"}),
        ), // rechazo 3 -> pide cierre
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..7 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let vistos = motor.vistos.lock().unwrap();
    assert!(
        vistos[6]
            .1
            .as_deref()
            .is_some_and(|a| a.starts_with("Este turno es para cerrar")),
        "tras 3 rechazos de alternancia cosmética debe pedir cierre: {:?}",
        vistos[6].1
    );
    Ok(())
}

/// `Almacen::mantener()` trunca WAL y devuelve estadísticas coherentes sin corromper la base.
#[test]
fn mantenimiento_sqlite_y_diagnostico_devuelven_metricas_validas() -> Result<()> {
    let e = entorno_simulado()?;
    let _t = e.tarea("prueba mantenimiento")?;
    assert_eq!(e.db.tareas_ocupadas()?, 1);
    assert!(!e.db.listar_sesiones()?.is_empty());
    let est = e.db.mantener()?;
    assert!(est.page_count > 0 && est.tareas_total == 1);
    let inf = harness_vivo::diagnostico::recopilar_diagnostico(&e.db, 5)?;
    assert_eq!(inf.sqlite.tareas_total, 1);
    assert!(
        harness_vivo::diagnostico::formatear_diagnostico_texto(&inf)
            .contains("Diagnóstico harness-vivo")
    );
    Ok(())
}

/// Ergonomía de herramientas (N35): el harness absorbe tropiezos frecuentes del modelo en vez de rechazarlos:
/// `leer_archivo` sobre carpeta -> lista; `editar_archivo` con `contenido` sin `texto_viejo` -> escribe entero;
/// `editar_archivo` con alias `old`/`new` o diferencia de indentación única -> aplica limpio;
/// enteros pasados como texto (`"desde": "1"`) -> coerciona a número.
#[tokio::test]
async fn ergonomia_herramientas_absorbe_errores_comunes_del_modelo() -> Result<()> {
    let mut e = entorno_simulado()?;
    let proy = e.base.path().join("proyecto");
    std::fs::create_dir_all(proy.join("sub"))?;
    std::fs::write(
        proy.join("sub/a.rs"),
        "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}\n",
    )?;
    let t = e.tarea_con_pasos("inspecciona y edita sub/a.rs y crea sub/b.rs", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        // 1) leer_archivo sobre una carpeta -> lista su contenido sin fallar.
        herramienta("leer_archivo", json!({"ruta": "sub"})),
        // 2) leer_archivo con desde/lineas como texto -> coerciona sin fallar.
        herramienta("leer_archivo", json!({"archivo": "sub/a.rs", "desde": "1", "lineas": "10"})),
        // 3) editar_archivo con alias `old`/`new` + indentación corrida (0 espacios en vez de 4) -> aplica reindentado.
        herramienta("editar_archivo", json!({"ruta": "sub/a.rs", "old": "let x = 1;\nprintln!(\"{x}\");", "new": "let x = 42;\nprintln!(\"{x}\");"})),
        // 4) editar_archivo con `contenido` completo sin `texto_viejo` sobre archivo nuevo -> escribe limpio.
        herramienta("editar_archivo", json!({"ruta": "sub/b.rs", "contenido": "pub fn ok() -> i32 { 7 }\n"})),
        finalizar(),
    ]);
    let w = worker(motor)?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert!(
        e.db.recientes_tarea(&t, "fallo_herramienta", 10)?
            .is_empty(),
        "ninguna de las 4 llamadas ergonómicas debía fallar: {:?}",
        e.db.recientes_tarea(&t, "fallo_herramienta", 10)?
    );
    let a = std::fs::read_to_string(proy.join("sub/a.rs"))?;
    assert!(
        a.contains("    let x = 42;\n    println!(\"{x}\");"),
        "debió preservar indentación de 4 espacios: {a}"
    );
    assert_eq!(
        std::fs::read_to_string(proy.join("sub/b.rs"))?,
        "pub fn ok() -> i32 { 7 }\n"
    );
    Ok(())
}

#[tokio::test]
async fn meta_caja_conductas_inyecta_cambio_de_razonamiento_en_vivo() -> Result<()> {
    let mut e = entorno_simulado()?;
    // Dos tareas históricas con `fallo_herramienta` -> patrón temporal estable en `caja_conductas.json`.
    for i in 1..=2 {
        let tid = e.tarea_con_pasos(&format!("hist {i}"), 10)?;
        e.db.registrar_evento_tarea(
            &e.sesion,
            &tid,
            "fallo_herramienta",
            &json!({"nombre": "leer_archivo", "error": "archivo no existe"}).to_string(),
        )?;
        e.db.control(&tid, "cancelar", false)?;
    }
    let inf = harness_vivo::oop::conductas::analizar_almacen_y_actualizar_caja(&e.db, 10)?;
    assert!(inf.evidencias_totales >= 2);
    assert!(harness_vivo::oop::conductas::ruta_caja_conductas(&e.db).is_file());

    // En una nueva tarea, dos fallos seguidos de `leer_archivo` disparan la inyección de conducta en `aviso_final`.
    let tid3 = e.tarea_con_pasos("inspecciona archivo faltante", 10)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "no_existe_1.rs"})),
        herramienta("leer_archivo", json!({"ruta": "no_existe_2.rs"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    let vistos = motor.vistos.lock().unwrap();
    let aviso_inyectado = vistos.iter().any(|(_, aviso)| {
        aviso
            .as_deref()
            .is_some_and(|a| a.contains("[conducta:conducta_herramientas_limpias]"))
    });
    assert!(
        aviso_inyectado,
        "debió inyectar directiva conductual en aviso_final tras patrón temporal + error repetido (tarea {tid3}): {vistos:?}"
    );
    Ok(())
}

fn entorno_simulado() -> Result<Entorno> {
    Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        true,
        false,
    )
}

/// Entorno con motor simulado y proyecto dentro de HOME, donde bash puede correr aislado.
/// `None` si esta máquina no tiene bubblewrap.
fn entorno_simulado_con_bash() -> Result<Option<Entorno>> {
    if !harness_vivo::aislamiento::estado().0 {
        return Ok(None);
    }
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let raiz = home.join(".cache/harness-vivo/pruebas");
    std::fs::create_dir_all(&raiz)?;
    let base = tempfile::tempdir_in(&raiz)?;
    let proyecto = base.path().join("proyecto");
    std::fs::create_dir(&proyecto)?;
    let proyecto = proyecto.canonicalize()?;
    let db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
    let motor = MotorConfig::Polystrata {
        url: "http://127.0.0.1:9/v1".into(),
        modelo: "simulado".into(),
    };
    db.crear_raiz("raiz", &proyecto, motor, 8192, true, false)?;
    let sesion = db.crear_sesion("raiz", None)?.id;
    Ok(Some(Entorno { base, db, sesion }))
}

fn simulada(d: Decision) -> harness_vivo::motor::RespuestaAcotada {
    harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&d).unwrap(),
        ..Default::default()
    }
}

fn herramienta(nombre: &str, argumentos: Value) -> harness_vivo::motor::RespuestaAcotada {
    simulada(Decision::Herramienta {
        nombre: nombre.into(),
        argumentos,
    })
}

fn finalizar() -> harness_vivo::motor::RespuestaAcotada {
    simulada(Decision::Finalizar {
        respuesta: "listo".into(),
    })
}

#[tokio::test]
async fn no_cierra_codigo_sin_comprobar_y_lo_acepta_tras_probarlo() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "print('OK_TESTS')\n"}),
        ),
        finalizar(),
        herramienta("bash", json!({"comando": "python3 calc.py"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?;
    assert_eq!(rechazos.len(), 1);
    assert!(
        rechazos[0].contenido.contains("calc.py"),
        "{}",
        rechazos[0].contenido
    );
    let vistos = motor.vistos.lock().unwrap();
    let aviso = |k: usize| vistos[k].1.clone().unwrap_or_default();
    assert!(
        aviso(2).contains("Intentaste finalizar, pero no cerré la tarea"),
        "{}",
        aviso(2)
    );
    // Después de comprobar, el aviso ya no aparece.
    assert!(!aviso(3).contains("Intentaste finalizar"), "{}", aviso(3));
    Ok(())
}

#[tokio::test]
async fn con_spec_leida_el_primer_cierre_recibe_sus_requisitos_una_sola_vez() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    std::fs::write(
        e.base.path().join("proyecto/SPEC.md"),
        "# Calculadora\n\nTexto libre.\n\n## Requisitos\n\n- R1. Suma enteros.\n- R2. **Divide** sin \
         caerse con cero.\n\n## Notas\n\n- esto no es un requisito\n",
    )?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "SPEC.md"})),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "print('OK_TESTS')\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        finalizar(),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?;
    assert_eq!(rechazos.len(), 1, "solo un rechazo por requisitos");
    let motivo = &rechazos[0].contenido;
    assert!(
        motivo.contains("1. R1. Suma enteros.")
            && motivo.contains("2. R2. Divide sin caerse con cero."),
        "{motivo}"
    );
    assert!(!motivo.contains("no es un requisito"), "{motivo}");
    let vistos = motor.vistos.lock().unwrap();
    let aviso = vistos[4].1.clone().unwrap_or_default();
    assert!(aviso.contains("pide cumplir y comprobar"), "{aviso}");
    Ok(())
}

#[tokio::test]
async fn editar_con_sed_despues_de_correr_el_programa_vuelve_a_pedir_los_requisitos() -> Result<()>
{
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    std::fs::write(
        e.base.path().join("proyecto/SPEC.md"),
        "# Calc\n\n## Verificación antes de terminar\n\n1. Corre `python3 calc.py`.\n2. Revisa la salida.\n",
    )?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "SPEC.md"})),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "x = 0.5\nprint(x)\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 calc.py"})),
        herramienta(
            "bash",
            json!({"comando": "sed -i 's/0.5/0.9/' calc.py && python3 -m py_compile calc.py"}),
        ),
        finalizar(),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..6 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?;
    assert_eq!(rechazos.len(), 1);
    assert!(
        rechazos[0]
            .contenido
            .contains("1. Corre `python3 calc.py`."),
        "{}",
        rechazos[0].contenido
    );
    Ok(())
}

#[tokio::test]
async fn si_ya_corrio_sus_comprobaciones_la_spec_no_frena_el_cierre() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    std::fs::write(
        e.base.path().join("proyecto/SPEC.md"),
        "# Calc\n\n## Requisitos\n\n- R1. Suma.\n- R2. Resta.\n",
    )?;
    std::fs::write(
        e.base.path().join("proyecto/comprobar.sh"),
        "echo R1 ok; echo R2 ok\n",
    )?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "SPEC.md"})),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "print('OK')\n"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "python3 -m py_compile calc.py && bash comprobar.sh"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert!(
        e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?
            .is_empty()
    );
    Ok(())
}

#[tokio::test]
async fn en_el_ultimo_paso_se_avisa_y_el_cierre_con_resumen_se_acepta() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 3)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "src/lib.rs", "contenido": "pub fn a() {}\n"}),
        ),
        herramienta("leer_archivo", json!({"ruta": "src/lib.rs"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    // El cierre del último paso se acepta (paso de gracia: la compuerta no lo rechaza), pero desde B15
    // (2026-12-05) queda como `fallida` marcada `[agotada]`: es el resumen exigido al agotarse los pasos,
    // no una tarea terminada.
    let tarea = e.db.tarea(&t)?;
    assert_eq!(tarea.estado, "fallida");
    assert!(
        tarea
            .resultado
            .as_deref()
            .is_some_and(|r| r.starts_with("[agotada"))
    );
    assert!(!e.db.recientes_tarea(&t, "agotada", 1)?.is_empty());
    assert!(
        e.db.recientes_tarea(&t, "cierre_sin_comprobar", 2)?
            .is_empty()
    );
    let vistos = motor.vistos.lock().unwrap();
    let aviso = |k: usize| vistos[k].1.clone().unwrap_or_default();
    assert!(
        aviso(2).starts_with("Este turno es para cerrar"),
        "{}",
        aviso(2)
    );
    assert!(
        !aviso(1).contains("Este turno es para cerrar"),
        "{}",
        aviso(1)
    );
    Ok(())
}

#[tokio::test]
async fn el_cierre_sin_comprobar_se_acepta_despues_de_dos_rechazos() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "src/lib.rs", "contenido": "pub fn a() {}\n"}),
        ),
        finalizar(),
        finalizar(),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert_eq!(
        e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?.len(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn repetir_una_edicion_que_falla_igual_recibe_la_nota_y_queda_registrada() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("Corrige a.txt", 20)?;
    std::fs::write(e.base.path().join("proyecto/a.txt"), "let x = 1;\n")?;
    let editar = || {
        herramienta(
            "editar_archivo",
            json!({"ruta": "a.txt", "texto_viejo": "let x = 2;", "texto_nuevo": "let x = 3;"}),
        )
    };
    let motor = Guion::default();
    motor
        .respuestas
        .lock()
        .unwrap()
        .extend([editar(), editar(), finalizar()]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 2)?;
    assert_eq!(fallos.len(), 2);
    let ultimo: Value = serde_json::from_str(&fallos[0].contenido)?;
    assert!(
        ultimo["error"]
            .as_str()
            .unwrap()
            .contains("Esta misma llamada ya dio"),
        "{ultimo}"
    );
    assert_eq!(ultimo["intervenciones"], json!(["repeticion"]));
    let primero: Value = serde_json::from_str(&fallos[1].contenido)?;
    assert!(primero.get("intervenciones").is_none(), "{primero}");
    Ok(())
}

#[tokio::test]
async fn un_ciclo_que_no_cambia_nada_recibe_la_nota_de_repeticion() -> Result<()> {
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("Corrige a.txt", 20)?;
    std::fs::write(e.base.path().join("proyecto/a.txt"), "let x = 1;\n")?;
    let leer = || herramienta("leer_archivo", json!({"ruta": "a.txt"}));
    let listar = || herramienta("listar", json!({"ruta": "."}));
    let motor = Guion::default();
    motor
        .respuestas
        .lock()
        .unwrap()
        .extend([leer(), listar(), leer(), listar(), leer()]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    // Bug medido en `reparador_motor_agente`: la alternancia exacta A, B, A, B con un intento
    // 3.º de `A` ahora se rechaza sin ejecutar (motivo `ciclo_alternante`) en lugar de dejar
    // que la llamada se ejecute con la nota de repetición.
    let pasos = e.db.recientes_tarea(&t, "herramienta", 5)?;
    assert_eq!(
        pasos.len(),
        4,
        "la 5.ª llamada debe quedar rechazada sin ejecutar"
    );
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 1)?;
    assert_eq!(fallos.len(), 1);
    let ultimo: Value = serde_json::from_str(&fallos[0].contenido)?;
    assert_eq!(ultimo["motivo"], json!("ciclo_alternante"), "{ultimo}");
    assert!(
        ultimo["error"]
            .as_str()
            .unwrap()
            .contains("A -> B -> A -> B"),
        "{ultimo}"
    );
    Ok(())
}

#[tokio::test]
async fn un_archivo_inexistente_sugiere_los_nombres_parecidos() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let t = e.tarea("Busca el código del proveedor en notas.md")?;
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(proyecto.join("notas_2026.md"), "proveedor: CEDRO-509\n")?;
    std::fs::write(proyecto.join("README.txt"), "ruido\n")?;
    let w = worker(Libreto::nuevo(vec![(
        "Objetivo vigente",
        json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"notas.md"}}),
    )]))?;
    w.procesar_uno(&mut e.db).await?.unwrap();
    let fallo = &e.db.recientes_tarea(&t, "fallo_herramienta", 1)?[0];
    let error = serde_json::from_str::<Value>(&fallo.contenido)?["error"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        error.ends_with("Nombres parecidos en .: notas_2026.md"),
        "{error}"
    );
    Ok(())
}

/// Texto que el modelo recibe en un pedido: sistema (formato Anthropic) más cada mensaje.
fn texto_pedido(cuerpo: &Value) -> String {
    let mut partes = vec![cuerpo["system"].as_str().unwrap_or_default().to_owned()];
    for m in cuerpo["messages"].as_array().into_iter().flatten() {
        partes.push(m["content"].as_str().unwrap_or_default().to_owned());
    }
    partes.retain(|p| !p.is_empty());
    partes.join("\n\n")
}

#[tokio::test]
async fn una_lectura_larga_se_recorta_en_fin_de_linea_y_dice_desde_donde_seguir() -> Result<()> {
    let mut e = Entorno::nuevo(MotorConfig::Demo, false, false)?;
    let t = e.tarea("Lee registro.log")?;
    let texto = (1..=500)
        .map(|i| {
            format!(
                "registro {i:03} estado=ok latencia={}ms relleno relleno",
                i % 40
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(e.base.path().join("proyecto/registro.log"), texto)?;
    let w = worker(Libreto::nuevo(vec![(
        "Objetivo vigente",
        json!({"accion":"herramienta","nombre":"leer_archivo","argumentos":{"ruta":"registro.log"}}),
    )]))?;
    w.procesar_uno(&mut e.db).await?.unwrap();
    let paso = &e.db.recientes_tarea(&t, "herramienta", 1)?[0];
    let salida = serde_json::from_str::<Value>(&paso.contenido)?["salida"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(salida.len() <= 8192, "{}", salida.len());
    let (cuerpo, aviso) = salida.rsplit_once('\n').unwrap();
    let ultima: u64 = cuerpo
        .lines()
        .last()
        .unwrap()
        .trim_start()
        .split('\t')
        .next()
        .unwrap()
        .parse()?;
    assert!(
        cuerpo.ends_with("relleno relleno"),
        "termina a mitad de línea"
    );
    assert!(
        aviso.contains(&format!("sigue con leer_archivo desde={}", ultima + 1)),
        "{aviso}"
    );
    Ok(())
}

#[tokio::test]
async fn bash_puede_compilar_rust_con_los_toolchains_del_usuario() -> Result<()> {
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    if !home.join(".cargo/bin/cargo").is_file() || !harness_vivo::aislamiento::estado().0 {
        return Ok(()); // sin rustup o sin bubblewrap en esta máquina
    }
    // El aislamiento exige que el proyecto esté dentro de HOME.
    let raiz = home.join(".cache/harness-vivo/pruebas");
    std::fs::create_dir_all(&raiz)?;
    let base = tempfile::tempdir_in(&raiz)?;
    let proyecto = base.path().join("proyecto");
    std::fs::create_dir(&proyecto)?;
    let proyecto = proyecto.canonicalize()?;
    let mut e = {
        let db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        Entorno { base, db, sesion }
    };
    let t = e.tarea("Compila el crate")?;
    std::fs::write(
        proyecto.join("Cargo.toml"),
        "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )?;
    std::fs::create_dir(proyecto.join("src"))?;
    std::fs::write(
        proyecto.join("src/lib.rs"),
        "#[test]\nfn suma() { assert_eq!(2 + 2, 4); }\n",
    )?;
    let w = worker(Libreto::nuevo(vec![(
        "Objetivo vigente",
        json!({"accion":"herramienta","nombre":"bash","argumentos":{"comando":"cargo test -q --offline 2>&1 | grep 'test result' | head -1"}}),
    )]))?;
    w.procesar_uno(&mut e.db).await?.unwrap();
    let paso = &e.db.recientes_tarea(&t, "herramienta", 1)?[0];
    let salida = serde_json::from_str::<Value>(&paso.contenido)?["salida"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(salida.contains("1 passed"), "{salida}");
    Ok(())
}

#[derive(Clone, Default)]
struct GuionResultados {
    respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
    resultados: Arc<Mutex<Vec<Vec<String>>>>,
}

impl FabricaMotores for GuionResultados {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for GuionResultados {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        _s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.resultados
            .lock()
            .unwrap()
            .push(nativa.pasos.iter().map(|p| p.resultado.clone()).collect());
        let r = self.respuestas.lock().unwrap().pop_front();
        Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
    }
}

#[tokio::test]
async fn el_contexto_de_errores_y_repeticion_llegan_al_modelo_en_fallos_largos_de_bash()
-> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    std::fs::write(
        e.base.path().join("proyecto/calc.py"),
        "def dividir(x):\n    return 1 / x\ndividir(0)\n",
    )?;
    let t = e.tarea_con_pasos("Corrige calc.py", 10)?;
    let cmd = "python3 -c 'import sys; [print(f\"diag linea {i} relleno largo xxxxxxxxxx\", file=sys.stderr) for i in range(60)]; import calc'";
    let motor = GuionResultados::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("bash", json!({"comando": cmd})),
        herramienta("bash", json!({"comando": cmd})),
        herramienta("bash", json!({"comando": "python3 -c 'print(1)'"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let resultados = motor.resultados.lock().unwrap();
    let tras_primero = &resultados[1][0];
    assert!(tras_primero.starts_with("ERROR:"), "{tras_primero}");
    assert!(
        tras_primero.len() > 1600
            && tras_primero.contains("[harness] Código alrededor de los errores")
            && tras_primero.contains("→    2│     return 1 / x"),
        "{tras_primero}"
    );
    let tras_segundo = &resultados[2][1];
    assert!(
        tras_segundo.contains("[harness] Esta misma llamada ya dio")
            && tras_segundo.contains("[harness] Código alrededor de los errores"),
        "{tras_segundo}"
    );
    Ok(())
}

#[tokio::test]
async fn un_pipe_con_error_o_ls_tests_no_engana_al_cierre_comprobado() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    std::fs::write(
        e.base.path().join("proyecto/calc.py"),
        "def suma(a, b):\n    return 1 / 0\nprint(suma(1, 2))\n",
    )?;
    let t = e.tarea_con_pasos("Arregla calc.py", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("escribir_archivo", json!({"ruta": "calc.py", "contenido": "def suma(a, b):\n    return 1 / 0\nprint(suma(1, 2))\n"})),
        herramienta("bash", json!({"comando": "ls tests 2>/dev/null || echo sin_tests"})),
        herramienta("bash", json!({"comando": "cat ./calc.py"})),
        herramienta("bash", json!({"comando": "python3 calc.py 2>&1 | tail -20"})),
        finalizar(),
        herramienta("escribir_archivo", json!({"ruta": "calc.py", "contenido": "def suma(a, b):\n    return a + b\nprint(suma(1, 2))\n"})),
        herramienta("bash", json!({"comando": "python3 calc.py"})),
        herramienta("bash", json!({"comando": "sed -i 's/a + b/a - b/' calc.py"})),
        finalizar(),
        herramienta("bash", json!({"comando": "python3 calc.py"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..11 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 6)?;
    assert_eq!(rechazos.len(), 2, "{rechazos:?}");
    Ok(())
}

#[tokio::test]
async fn ls_punto_barra_no_salta_requisitos_y_spec_larga_se_lee_del_disco() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    let spec = format!(
        "# Spec Larga\n\n{}\n## Verificación obligatoria antes de terminar\n1. Ejecutar prueba integrada.\n2. Verificar salida JSON.\n",
        "Detalle extenso de diseño para superar el límite de una página de lectura.\n".repeat(130)
    );
    assert!(spec.len() > 8500);
    std::fs::write(e.base.path().join("proyecto/SPEC.md"), spec)?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "SPEC.md"})),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "app.py", "contenido": "print('OK')\n"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "python3 -m py_compile app.py && ls ./"}),
        ),
        finalizar(),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?;
    assert_eq!(rechazos.len(), 1);
    let r: Value = serde_json::from_str(&rechazos[0].contenido)?;
    assert_eq!(r["requisitos"], true);
    let motivo = r["motivo"].as_str().unwrap_or_default();
    assert!(
        motivo.contains("1. Ejecutar prueba integrada.")
            && motivo.contains("2. Verificar salida JSON."),
        "{motivo}"
    );
    Ok(())
}

#[tokio::test]
async fn nota_llaves_y_constantes_tambien_saltan_cuando_bash_falla() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(());
    };
    std::fs::write(
        e.base.path().join("proyecto/a.rs"),
        "fn f() {\n    let x = 0.1;\n}\n",
    )?;
    let t = e.tarea_con_pasos("Corrige a.rs", 20)?;
    let motor = GuionResultados::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("bash", json!({"comando": "echo \"}\" >> a.rs && false"})),
        herramienta(
            "bash",
            json!({"comando": "sed -i 's/0.1/0.2/' a.rs && false"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "sed -i 's/0.2/0.5/' a.rs && false"}),
        ),
        herramienta(
            "bash",
            json!({"comando": "sed -i 's/0.5/0.8/' a.rs && false"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let fallos = e.db.recientes_tarea(&t, "fallo_herramienta", 6)?;
    assert_eq!(fallos.len(), 4);
    let primero: Value = serde_json::from_str(&fallos[3].contenido)?;
    assert_eq!(primero["intervenciones"], json!(["llaves"]));
    let cuarto: Value = serde_json::from_str(&fallos[0].contenido)?;
    assert_eq!(cuarto["intervenciones"], json!(["constantes"]));
    let resultados = motor.resultados.lock().unwrap();
    assert!(
        resultados[1][0].contains("Agregar o quitar una llave al final"),
        "{}",
        resultados[1][0]
    );
    assert!(
        resultados[4][3].contains("solo varía números en la misma edición"),
        "{}",
        resultados[4][3]
    );
    Ok(())
}

#[tokio::test]
async fn checkpoints_captura_antes_de_editar_y_rollback_restaura_y_borra_nuevos() -> Result<()> {
    use harness_vivo::checkpoints;

    let mut e = entorno_simulado()?;
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(proyecto.join("a.txt"), "v1\n")?;

    // Con una tarea activa, rollback debe rechazar antes de tocar disco.
    let activa = e.tarea_con_pasos("Tarea activa", 6)?;
    let res = e.db.reclamar(ahora(), 30)?.unwrap();
    assert!(checkpoints::rollback(&e.db, &activa, None).is_err());
    e.db.completar(&res, "respuesta", "cerrada", true, 0)?;

    let t = e.tarea_con_pasos("Edita a.txt y crea b.txt", 10)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "editar_archivo",
            json!({"ruta": "a.txt", "texto_viejo": "v1", "texto_nuevo": "v2"}),
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "b.txt", "contenido": "nuevo\n"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor)?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert_eq!(std::fs::read_to_string(proyecto.join("a.txt"))?, "v2\n");
    assert_eq!(std::fs::read_to_string(proyecto.join("b.txt"))?, "nuevo\n");

    let cps = checkpoints::listar(&e.db, &t, 10)?;
    assert_eq!(cps.len(), 2);
    assert_eq!(cps[0].ruta, "b.txt");
    assert!(!cps[0].existia);
    assert_eq!(cps[1].ruta, "a.txt");
    assert!(cps[1].existia);

    let info = checkpoints::rollback(&e.db, &t, Some(cps[1].id))?;
    assert_eq!(info["revertidos"], 2);
    assert_eq!(std::fs::read_to_string(proyecto.join("a.txt"))?, "v1\n");
    assert!(!proyecto.join("b.txt").exists());
    assert!(checkpoints::listar(&e.db, &t, 10)?.is_empty());
    assert_eq!(e.db.recientes_tarea(&t, "rollback", 2)?.len(), 1);
    Ok(())
}

/// Un pedido largo (un registro pegado) llega entero, con lo demás del contexto intacto; el turno que sigue no lo arrastra.
#[tokio::test]
async fn un_pedido_largo_llega_entero_y_no_se_arrastra_al_turno_siguiente() -> Result<()> {
    let mut e = entorno_simulado()?;
    let motor = GuionPrompt::default();
    let w = worker(motor.clone())?;
    let largo: String = std::iter::once("Resume esto:".to_owned())
        .chain((0..6000).map(|i| format!("\ndato {i}")))
        .collect();
    for pedido in ["hola", largo.as_str(), "gracias"] {
        let t = e.tarea_con_pasos(pedido, 10)?;
        motor.respuestas.lock().unwrap().push_back(finalizar());
        w.procesar_uno(&mut e.db).await?;
        let t = e.db.tarea(&t)?;
        assert_eq!(t.estado, "completa", "{:?}", t.resultado);
    }
    let vistos = motor.vistos.lock().unwrap();
    assert!(vistos[1].0.contains(&largo));
    assert!(
        vistos[2].0.contains("gracias") && vistos[2].0.contains("dato 1\n"),
        "{}",
        vistos[2].0
    );
    assert!(vistos[2].0.len() < 10_000, "{} bytes", vistos[2].0.len());
    Ok(())
}

/// Deshacer devuelve lo que editó un turno, uno por uno hacia atrás, y no pisa lo que la persona cambió después.
#[tokio::test]
async fn deshacer_devuelve_un_turno_y_respeta_lo_que_cambio_despues() -> Result<()> {
    use harness_vivo::checkpoints::deshacer;
    let mut e = entorno_simulado()?;
    let proyecto = e.base.path().join("proyecto");
    std::fs::write(proyecto.join("a.txt"), "v1\n")?;
    let motor = GuionPrompt::default();
    let w = worker(motor.clone())?;
    let edita = |ruta: &str, viejo: &str, nuevo: &str| {
        herramienta(
            "editar_archivo",
            json!({"ruta": ruta, "texto_viejo": viejo, "texto_nuevo": nuevo}),
        )
    };
    let mut turnos = Vec::new();
    for pasos in [
        vec![
            edita("a.txt", "v1", "v2"),
            edita("a.txt", "v2", "v3"),
            herramienta(
                "escribir_archivo",
                json!({"ruta": "b.txt", "contenido": "nuevo\n"}),
            ),
        ],
        vec![edita("a.txt", "v3", "v4"), edita("b.txt", "nuevo", "otro")],
    ] {
        turnos.push(e.tarea_con_pasos("edita los archivos", 10)?);
        let n = pasos.len() + 1;
        motor
            .respuestas
            .lock()
            .unwrap()
            .extend(pasos.into_iter().chain([finalizar()]));
        assert!(
            turnos.len() > 1 || deshacer(&e.db, &turnos[0], &proyecto).is_err(),
            "con el turno en curso no se deshace"
        );
        for _ in 0..n {
            w.procesar_uno(&mut e.db).await?;
        }
    }
    let lee = |ruta: &str| std::fs::read_to_string(proyecto.join(ruta)).ok();
    assert_eq!(
        (lee("a.txt").as_deref(), lee("b.txt").as_deref()),
        (Some("v4\n"), Some("otro\n"))
    );
    // La persona cambió b.txt después del segundo turno.
    let despues = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    std::fs::File::options()
        .append(true)
        .open(proyecto.join("b.txt"))?
        .set_modified(despues)?;
    let r = deshacer(&e.db, &turnos[1], &proyecto)?;
    assert_eq!(r, json!({"devueltos": ["a.txt"], "intactos": ["b.txt"]}));
    assert_eq!(
        (lee("a.txt").as_deref(), lee("b.txt").as_deref()),
        (Some("v3\n"), Some("otro\n"))
    );
    assert_eq!(
        deshacer(&e.db, &turnos[1], &proyecto)?,
        json!({"devueltos": [], "intactos": []}),
        "una sola vez"
    );
    // El primero: a.txt lo tocó por última vez el propio deshacer, así que se puede seguir hacia atrás.
    let r = deshacer(&e.db, &turnos[0], &proyecto)?;
    assert_eq!(r, json!({"devueltos": ["a.txt"], "intactos": ["b.txt"]}));
    assert_eq!(
        (lee("a.txt").as_deref(), lee("b.txt").as_deref()),
        (Some("v1\n"), Some("otro\n"))
    );
    // El modelo se entera en el turno que sigue.
    e.tarea_con_pasos("¿cómo quedó?", 10)?;
    motor.respuestas.lock().unwrap().push_back(finalizar());
    w.procesar_uno(&mut e.db).await?;
    let vistos = motor.vistos.lock().unwrap();
    let ultimo = &vistos.last().unwrap().0;
    assert!(
        ultimo.contains("deshizo las ediciones de ese turno") && ultimo.contains("a.txt"),
        "{ultimo}"
    );
    Ok(())
}

type LlamadaHermes = (Option<String>, String, Vec<String>);

#[derive(Clone, Default)]
struct GuionHermes {
    respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
    llamadas: Arc<Mutex<Vec<LlamadaHermes>>>,
}

impl FabricaMotores for GuionHermes {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for GuionHermes {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.llamadas.lock().unwrap().push((
            nativa.sistema.clone(),
            s.prompt.to_owned(),
            nativa
                .herramientas
                .iter()
                .map(|h| h.nombre.clone())
                .collect(),
        ));
        let r = self.respuestas.lock().unwrap().pop_front();
        Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
    }
}

#[tokio::test]
async fn cuaderno_acotado_congela_tramo_rechaza_desborde_y_bloquea_hijos_hoja() -> Result<()> {
    use harness_vivo::{cuaderno, tipos::OpcionesPerfil};

    let base = tempfile::tempdir()?;
    let proyecto = base.path().join("proyecto");
    std::fs::create_dir(&proyecto)?;
    let mut db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
    db.crear_raiz_con_opciones(
        "raiz",
        &proyecto,
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        16_384,
        true,
        true,
        OpcionesPerfil {
            memoria_autonoma: true,
            ..Default::default()
        },
    )?;
    cuaderno::aplicar(
        &db,
        "raiz",
        "proyecto",
        "agregar",
        "Convención: usar Rust 2021",
        None,
    )?;
    let sesion = db.crear_sesion("raiz", None)?.id;
    let t1 = db
        .encolar(
            &sesion,
            "Trabaja con el cuaderno",
            10,
            2,
            ahora(),
            ahora() + 600,
        )?
        .id;

    let motor = GuionHermes::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "gestionar_memoria",
            json!({"accion": "agregar", "ambito": "proyecto", "texto": "Preferir iteradores sobre índices"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..2 {
        w.procesar_uno(&mut db).await?;
    }
    assert_eq!(db.tarea(&t1)?.estado, "completa");

    {
        let calls = motor.llamadas.lock().unwrap();
        assert!(calls[0].2.contains(&"gestionar_memoria".to_owned()));
        assert!(calls[0].2.contains(&"guardar_skill".to_owned()));
        assert!(
            calls[0]
                .1
                .contains("Cuaderno persistente (congelado en este tramo)")
        );
        assert!(calls[0].1.contains("Convención: usar Rust 2021"));
        // En el paso 1 del mismo tramo el cuaderno queda congelado aunque gestionar_memoria ya escribió en SQLite.
        assert_eq!(calls[1].1, calls[0].1);
        assert!(!calls[1].1.contains("Preferir iteradores sobre índices"));
    }

    // En la siguiente tarea el nuevo apunte sí entra.
    let t2 = db
        .encolar(&sesion, "Segunda tarea", 6, 1, ahora(), ahora() + 600)?
        .id;
    let ctx2 = contexto::preparar(&db, &Politica::nueva(None, 100)?, &db.tarea(&t2)?)?;
    assert!(ctx2.prompt.contains("Preferir iteradores sobre índices"));

    // Desborde rechazado con estado actual; al quitar una entrada vuelve a caber.
    let err = cuaderno::aplicar(&db, "raiz", "proyecto", "agregar", &"x".repeat(2200), None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("supera el límite") && err.contains("Convención: usar Rust 2021"),
        "{err}"
    );
    cuaderno::aplicar(
        &db,
        "raiz",
        "proyecto",
        "quitar",
        "Preferir iteradores",
        None,
    )?;
    cuaderno::aplicar(
        &db,
        "raiz",
        "proyecto",
        "agregar",
        "Compactado en breve",
        None,
    )?;

    // Hijo hoja: sin herramientas de memoria/skills autónomas ni ejecución de gestionar_memoria.
    let t_padre = db.tarea(&t1)?;
    let deleg = db.delegar(&t_padre, "hoja", Some("Solo lee"))?;
    let t_hijo_id = deleg["tarea"].as_str().unwrap().to_owned();
    let motor_hijo = GuionHermes::default();
    motor_hijo.respuestas.lock().unwrap().extend([
        herramienta(
            "gestionar_memoria",
            json!({"accion": "agregar", "ambito": "proyecto", "texto": "No debe entrar"}),
        ),
        finalizar(),
    ]);
    let w_hijo = worker(motor_hijo.clone())?;
    // Cancela t2 para que reclamar() tome t_hijo.
    db.control(&t2, "cancelar", false)?;
    for _ in 0..2 {
        w_hijo.procesar_uno(&mut db).await?;
    }
    assert_eq!(db.tarea(&t_hijo_id)?.estado, "completa");
    let calls_h = motor_hijo.llamadas.lock().unwrap();
    assert!(!calls_h[0].2.contains(&"gestionar_memoria".to_owned()));
    assert!(!calls_h[0].2.contains(&"guardar_skill".to_owned()));
    let fallos = db.recientes_tarea(&t_hijo_id, "fallo_herramienta", 4)?;
    assert_eq!(fallos.len(), 1);
    assert!(fallos[0].contenido.contains("no habilita memoria autónoma"));
    Ok(())
}

#[tokio::test]
async fn guardar_skill_crea_skill_usable_y_perfiles_heredan_rol_y_motor_propio() -> Result<()> {
    use harness_vivo::tipos::OpcionesPerfil;

    let base = tempfile::tempdir()?;
    let proyecto = base.path().join("proyecto");
    std::fs::create_dir(&proyecto)?;
    let mut db = Almacen::abrir(&base.path().join("db/estado.sqlite"))?;
    db.crear_raiz_con_opciones(
        "raiz",
        &proyecto,
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "padre".into(),
        },
        16_384,
        true,
        true,
        OpcionesPerfil {
            memoria_autonoma: true,
            ..Default::default()
        },
    )?;
    let sesion = db.crear_sesion("raiz", None)?.id;
    let t = db
        .encolar(
            &sesion,
            "Documenta y lee skill",
            12,
            2,
            ahora(),
            ahora() + 600,
        )?
        .id;

    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "guardar_skill",
            json!({
                "nombre": "revisar-wal",
                "descripcion": "Pasos WAL: verificar CRC y fsync",
                "contenido": "1. Ejecuta cargo test.\n2. Revisa checksum."
            }),
        ),
        herramienta("leer_skill", json!({"nombre": "revisar-wal"})),
        finalizar(),
    ]);
    let w = worker(motor)?;
    for _ in 0..3 {
        w.procesar_uno(&mut db).await?;
    }
    assert_eq!(db.tarea(&t)?.estado, "completa");
    let lectura = &db.recientes_tarea(&t, "herramienta", 1)?[0];
    assert!(
        lectura.contenido.contains("revisar-wal") && lectura.contenido.contains("Revisa checksum"),
        "{}",
        lectura.contenido
    );

    // Subperfil especialista con rol y motor propio distinto del padre.
    db.derivar_con_opciones(
        "raiz",
        "raiz.verificador",
        false,
        false,
        OpcionesPerfil {
            motor: Some(MotorConfig::Polystrata {
                url: "http://127.0.0.1:19/v1".into(),
                modelo: "especialista-verificador".into(),
            }),
            memoria_autonoma: false,
            instrucciones_rol: Some("Eres el verificador estricto de contratos.".into()),
        },
    )?;
    let ses_esp = db.crear_sesion("raiz.verificador", Some(&sesion))?.id;
    let t_esp = db
        .encolar(
            &ses_esp,
            "Verifica el contrato",
            8,
            1,
            ahora(),
            ahora() + 600,
        )?
        .id;
    let ctx_esp = contexto::preparar(&db, &Politica::nueva(None, 100)?, &db.tarea(&t_esp)?)?;
    assert!(matches!(
        ctx_esp.motor,
        MotorConfig::Polystrata { ref modelo, .. } if modelo == "especialista-verificador"
    ));
    assert!(
        ctx_esp
            .sistema
            .contains("Rol del perfil:\nEres el verificador estricto de contratos.")
    );
    let ctx_padre = contexto::preparar(&db, &Politica::nueva(None, 100)?, &db.tarea(&t)?)?;
    assert!(!ctx_padre.sistema.contains("Rol del perfil:"));

    // Límite de concurrencia de subagentes simultáneos (MAX_HIJOS_ACTIVOS = 3).
    let t_base = db.tarea(&t)?;
    db.delegar(&t_base, "h1", Some("Subtarea 1"))?;
    db.delegar(&t_base, "h2", Some("Subtarea 2"))?;
    db.delegar(&t_base, "h3", Some("Subtarea 3"))?;
    let err = db.delegar(&t_base, "h4", Some("Subtarea 4")).unwrap_err();
    assert!(err.to_string().contains("simultáneos"), "{err}");

    // Al cerrar un hijo pendiente (cancela t_esp primero o reclama en orden hasta cerrar h1),
    // vuelve a abrirse cupo para el 4.º hijo.
    db.control(&t_esp, "cancelar", false)?;
    let r_h1 = db.reclamar(ahora(), 30)?.unwrap();
    db.completar(&r_h1, "respuesta", "Subtarea lista", true, 0)?;
    let deleg4 = db.delegar(&t_base, "h4", Some("Subtarea 4"))?;
    assert!(deleg4["tarea"].as_str().is_some());
    Ok(())
}

/// Motor de guion que guarda todo lo que recibe (prompt + conversación nativa) para comprobar qué vuelve a entrar.
#[derive(Clone, Default)]
struct GuionTodo {
    respuestas: Arc<Mutex<VecDeque<harness_vivo::motor::RespuestaAcotada>>>,
    recibido: Arc<Mutex<Vec<String>>>,
}

impl FabricaMotores for GuionTodo {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for GuionTodo {
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async { anyhow::bail!("usa responder_con_herramientas") })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _salida: Option<u32>,
        nativa: &'a harness_vivo::motor::ConversacionNativa,
    ) -> Futuro<'a, harness_vivo::motor::RespuestaAcotada> {
        self.recibido
            .lock()
            .unwrap()
            .push(format!("{}\n{:?}", s.prompt, nativa));
        let r = self.respuestas.lock().unwrap().pop_front();
        Box::pin(async move { r.ok_or_else(|| anyhow::anyhow!("falta respuesta simulada")) })
    }
}

#[tokio::test]
async fn editar_un_rs_trae_el_resultado_de_cargo_check() -> Result<()> {
    // chequeo_tras_edicion (encendido por ACTIVAR=todas en las pruebas): cargo real dentro del aislamiento.
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let p = e.base.path().join("proyecto");
    std::fs::write(
        p.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )?;
    std::fs::create_dir(p.join("src"))?;
    std::fs::write(p.join("src/main.rs"), "fn main() {}\n")?;
    let t = e.tarea_con_pasos("Implementa la función", 12)?;
    let motor = GuionTodo::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("escribir_archivo", json!({"ruta": "src/main.rs",
            "contenido": "fn doble(x: u64) -> u64 { \"no es número\" }\nfn main() { println!(\"{}\", doble(2)); }\n"})),
        herramienta("escribir_archivo", json!({"ruta": "src/main.rs",
            "contenido": "fn doble(x: u64) -> u64 { x * 2 }\nfn main() { println!(\"{}\", doble(2)); }\n"})),
        herramienta("escribir_archivo", json!({"ruta": "notas.txt", "contenido": "sin cargo check\n"})),
    ]);
    let w = worker(motor)?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    let mut salidas: Vec<(i64, String)> =
        e.db.recientes_tarea(&t, "herramienta", 10)?
            .into_iter()
            .map(|ev| {
                (
                    ev.id,
                    serde_json::from_str::<Value>(&ev.contenido).unwrap()["salida"]
                        .as_str()
                        .unwrap_or("")
                        .to_owned(),
                )
            })
            .collect();
    salidas.sort();
    assert_eq!(salidas.len(), 3, "{salidas:?}");
    assert!(
        salidas[0]
            .1
            .contains("cargo check tras esta edición: 1 error")
            && salidas[0].1.contains("E0308"),
        "{}",
        salidas[0].1
    );
    assert!(
        salidas[1]
            .1
            .contains("cargo check tras esta edición: compila sin errores"),
        "{}",
        salidas[1].1
    );
    assert!(
        !salidas[2].1.contains("cargo check"),
        "un .txt no dispara el chequeo: {}",
        salidas[2].1
    );
    Ok(())
}

#[tokio::test]
async fn escribir_un_archivo_de_mas_de_32kb_no_tumba_el_paso_siguiente() -> Result<()> {
    // 2026-12-05: el evento se cortaba a 32 KB como texto crudo (JSON roto) y el paso siguiente fallaba al leerlo.
    let mut e = entorno_simulado()?;
    let t = e.tarea_con_pasos("Escribe un módulo grande y léelo", 12)?;
    let grande = "línea de texto con ñ y datos\n".repeat(1_500); // ~45 KB: pasa los 32 KB del evento, cabe en los 64 KB de la decisión
    let motor = GuionTodo::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "grande.txt", "contenido": grande}),
        ),
        herramienta("leer_archivo", json!({"ruta": "grande.txt"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert_eq!(
        std::fs::read_to_string(e.base.path().join("proyecto/grande.txt"))?.len(),
        grande.len()
    );
    let mut eventos = e.db.recientes_tarea(&t, "herramienta", 50)?;
    eventos.extend(e.db.recientes_tarea(&t, "fallo_herramienta", 50)?);
    eventos.extend(e.db.recientes_tarea(&t, "decision", 50)?);
    assert!(
        eventos
            .iter()
            .any(|ev| ev.contenido.contains("recortado por el harness")),
        "el evento grande no se acotó"
    );
    for ev in eventos {
        if ev.contenido.starts_with('{') {
            serde_json::from_str::<Value>(&ev.contenido).map_err(|err| {
                anyhow::anyhow!("evento {} ({}) con JSON inválido: {err}", ev.id, ev.tipo)
            })?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn el_razonamiento_se_guarda_y_exporta_pero_no_vuelve_al_motor() -> Result<()> {
    // 2026-12-05: sin esto las trayectorias no traían razonamiento y el LoRA aprendió a no pensar (v2/v3).
    let mut e = entorno_simulado()?;
    std::fs::write(e.base.path().join("proyecto/a.txt"), "hola mundo\n")?;
    let t = e.tarea_con_pasos("Lee y escribe nota", 12)?;
    let con = |mut r: harness_vivo::motor::RespuestaAcotada, razon: &str| {
        r.razonamiento_texto = Some(razon.into());
        r
    };
    let motor = GuionTodo::default();
    motor.respuestas.lock().unwrap().extend([
        con(
            herramienta("leer_archivo", json!({"ruta": "a.txt"})),
            "PENSE-LEER: primero leo a.txt",
        ),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "nota.txt", "contenido": "ok\n"}),
        ),
        con(finalizar(), "PENSE-CIERRE: ya está escrito"),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");

    // MVP v4 (2026-12-08): nunca muta el primer mensaje `prompt` (prefijo KV congelado), pero
    // sí se conserva en `PasoHerramienta.razonamiento` para `messages[assistant].reasoning_content`
    // (preserva el estado `live` del KV cache de Qwen4/PolyStrata y su interleaved thinking).
    let recibidos = motor.recibido.lock().unwrap();
    for (i, r) in recibidos.iter().enumerate() {
        let prompt_usuario = r.split("ConversacionNativa").next().unwrap_or(r);
        assert!(
            !prompt_usuario.contains("PENSE-"),
            "el razonamiento mutó el prompt de usuario en la llamada {i}"
        );
    }
    assert!(
        recibidos[1].contains("PENSE-LEER: primero leo a.txt"),
        "el paso anterior debe conservar su reasoning_content en ConversacionNativa para KV cache"
    );
    drop(recibidos);

    let salida = e.base.path().join("tray.jsonl");
    aprendizaje::exportar_trayectorias(&e.db, "raiz", &salida, true)?;
    let row: Value = serde_json::from_str(std::fs::read_to_string(&salida)?.trim())?;
    let msgs = row["messages"].as_array().unwrap();
    let asist: Vec<&Value> = msgs.iter().filter(|m| m["role"] == "assistant").collect();
    assert_eq!(asist.len(), 3, "{msgs:?}");
    assert_eq!(
        asist[0]["reasoning_content"],
        "PENSE-LEER: primero leo a.txt"
    );
    assert!(
        asist[1].get("reasoning_content").is_none(),
        "{:?}",
        asist[1]
    );
    assert_eq!(asist[2]["content"], "listo");
    assert_eq!(
        asist[2]["reasoning_content"],
        "PENSE-CIERRE: ya está escrito"
    );
    Ok(())
}

#[tokio::test]
async fn exportar_trayectorias_genera_jsonl_multiturno_limpio() -> Result<()> {
    let mut e = entorno_simulado()?;
    std::fs::write(e.base.path().join("proyecto/a.txt"), "hola mundo\n")?;
    let t = e.tarea_con_pasos("Lee y escribe nota", 12)?;
    let corte = harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&Decision::Herramienta {
            nombre: harness_vivo::motor::RESPUESTA_CORTADA.into(),
            argumentos: json!({"herramienta": "escribir_archivo", "tokens": 8448, "lineas": 100}),
        })?,
        ..Default::default()
    };
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "a.txt"})),
        corte,
        herramienta(
            "escribir_archivo",
            json!({"ruta": "nota.txt", "contenido": "ok\n"}),
        ),
        finalizar(),
    ]);
    let w = worker(motor)?;
    for _ in 0..4 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");

    let salida = e.base.path().join("trayectorias.jsonl");
    let n = aprendizaje::exportar_trayectorias(&e.db, "raiz", &salida, true)?;
    assert_eq!(n, 1);
    let txt = std::fs::read_to_string(&salida)?;
    assert!(!txt.contains("__respuesta_cortada") && !txt.contains("respuesta_cortada"));
    let row: Value = serde_json::from_str(txt.trim())?;
    assert_eq!(row["perfil"], "raiz");
    assert_eq!(row["estado"], "completa");
    assert_eq!(row["pasos"], 2);
    assert_eq!(row["tools"].as_array().unwrap().len(), 12);
    let msgs = row["messages"].as_array().unwrap();
    // system + user + (assistant + tool)*2 + assistant final = 7
    assert_eq!(msgs.len(), 7, "{msgs:?}");
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["role"], "user");
    assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "leer_archivo");
    assert!(msgs[3]["content"].as_str().unwrap().contains("hola mundo"));
    assert_eq!(msgs[6]["role"], "assistant");
    assert_eq!(msgs[6]["content"], "listo");

    // Exportación HPD con `incluir_control = true` conserva `controles` coherentes por paso.
    let salida_hpd = e.base.path().join("trayectorias_hpd.jsonl");
    let n_hpd =
        aprendizaje::exportar_trayectorias_con_control(&e.db, "raiz", &salida_hpd, true, true)?;
    assert_eq!(n_hpd, 1);
    let row_hpd: Value = serde_json::from_str(std::fs::read_to_string(&salida_hpd)?.trim())?;
    assert!(row_hpd["controles"].is_array());
    Ok(())
}

#[tokio::test]
async fn el_cierre_que_cita_un_comando_no_ejecutado_se_rechaza_una_vez() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    std::fs::write(
        e.base.path().join("proyecto/SPEC.md"),
        "# Calc\n\n## Requisitos\n\n- R1. Imprime OK.\n- R2. Compila.\n",
    )?;
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    let cita = |r: &str| {
        simulada(Decision::Finalizar {
            respuesta: r.into(),
        })
    };
    motor.respuestas.lock().unwrap().extend([
        herramienta("leer_archivo", json!({"ruta": "SPEC.md"})),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "print('OK')\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        finalizar(), // requisitos
        cita("R1: `python3 calc.py` imprime OK. R2: `python3 -m py_compile calc.py`."),
        herramienta("bash", json!({"comando": "python3 calc.py"})),
        cita("R1: `python3 calc.py` imprime OK. R2: `python3 -m py_compile calc.py`."),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..7 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 8)?;
    assert_eq!(rechazos.len(), 2, "requisitos y evidencia");
    let evidencia = rechazos
        .iter()
        .find(|r| r.contenido.contains("\"evidencia\":true"))
        .expect("rechazo por evidencia");
    assert!(
        evidencia.contenido.contains("python3 calc.py")
            && evidencia.contenido.contains("no lo corriste"),
        "{}",
        evidencia.contenido
    );
    // py_compile corrió después del cambio: no se objeta.
    assert!(
        !evidencia.contenido.contains("py_compile calc.py`: "),
        "{}",
        evidencia.contenido
    );
    Ok(())
}

#[tokio::test]
async fn con_codigo_que_no_compila_el_cierre_se_rechaza_pasado_el_tope_y_fuera_del_prefijo()
-> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def f(:\n    pass\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        finalizar(),
        finalizar(),
        finalizar(),
        finalizar(),
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def f():\n    pass\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..6 {
        w.procesar_uno(&mut e.db).await?;
    }
    // Cuatro cierres seguidos con el código roto: ninguno se acepta (el tope de 2 ya no aplica).
    assert_ne!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 8)?;
    assert_eq!(rechazos.len(), 4);
    assert!(
        rechazos[0].contenido.contains("no compila"),
        "{}",
        rechazos[0].contenido
    );
    {
        let vistos = motor.vistos.lock().unwrap();
        for k in 3..6 {
            assert!(
                vistos[k]
                    .1
                    .clone()
                    .unwrap_or_default()
                    .contains("no cerré la tarea")
            );
        }
    }
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    Ok(())
}

#[tokio::test]
async fn el_rechazo_de_cierre_no_cambia_el_primer_mensaje() -> Result<()> {
    let mut e = Entorno::nuevo(
        MotorConfig::Polystrata {
            url: "http://127.0.0.1:9/v1".into(),
            modelo: "simulado".into(),
        },
        true,
        false,
    )?;
    e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = GuionPrompt::default();
    let r = |d: Decision| harness_vivo::motor::RespuestaAcotada {
        texto: serde_json::to_string(&d).unwrap(),
        ..Default::default()
    };
    let escribir = |ruta: &str| Decision::Herramienta {
        nombre: "escribir_archivo".into(),
        argumentos: json!({"ruta": ruta, "contenido": format!("// {ruta}\n")}),
    };
    motor.respuestas.lock().unwrap().extend([
        r(escribir("src/lib.rs")),
        r(escribir("b.txt")),
        r(Decision::Finalizar {
            respuesta: "listo".into(),
        }),
        r(escribir("c.txt")),
        r(escribir("d.txt")),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    let vistos = motor.vistos.lock().unwrap();
    assert_eq!(vistos.len(), 5);
    // El cierre (llamada 2) fue rechazado: las llamadas siguientes ven el mismo primer mensaje.
    for k in 3..5 {
        assert_eq!(
            vistos[k].0, vistos[2].0,
            "el primer mensaje cambió en la llamada {k}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn tras_seis_cambios_sin_compilar_el_harness_compila_y_muestra_el_error() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend((0..6).map(|i| {
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": format!("X = {i}\ndef f(:\n    pass\n")}),
        )
    }));
    let w = worker(motor.clone())?;
    for _ in 0..6 {
        w.procesar_uno(&mut e.db).await?;
    }
    let pasos = e.db.recientes_tarea(&t, "herramienta", 8)?;
    assert_eq!(pasos.len(), 6);
    let ultimo = &pasos[0].contenido;
    assert!(ultimo.contains("Compilé el proyecto por ti"), "{ultimo}");
    assert!(ultimo.contains("NO compila"), "{ultimo}");
    assert!(ultimo.contains("compilacion_auto"), "{ultimo}");
    // Los pasos anteriores no compilan nada.
    assert!(
        pasos[1..]
            .iter()
            .all(|p| !p.contenido.contains("Compilé el proyecto"))
    );
    Ok(())
}

#[tokio::test]
async fn el_rechazo_de_una_llamada_repetida_escala_y_trae_la_compilacion() -> Result<()> {
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea_con_pasos("Implementa SPEC.md", 20)?;
    let motor = Guion::default();
    let mirar = || herramienta("bash", json!({"comando": "grep -n def calc.py"}));
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def f(:\n    pass\n"}),
        ),
        mirar(),
        mirar(),
        mirar(),
        mirar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    let rechazos = e.db.recientes_tarea(&t, "fallo_herramienta", 4)?;
    assert_eq!(rechazos.len(), 2);
    assert!(
        rechazos[1].contenido.contains("Rechazo n.º 1"),
        "{}",
        rechazos[1].contenido
    );
    assert!(
        rechazos[0].contenido.contains("Rechazo n.º 2"),
        "{}",
        rechazos[0].contenido
    );
    assert!(
        rechazos[0].contenido.contains("NO compila"),
        "{}",
        rechazos[0].contenido
    );
    Ok(())
}

#[tokio::test]
async fn la_experiencia_destila_el_error_resuelto_y_lo_sugiere_despues() -> Result<()> {
    use harness_vivo::experiencia::{Experiencias, destilar, nota_reactiva};
    let Some(mut e) = entorno_simulado_con_bash()? else {
        return Ok(()); // sin bubblewrap en esta máquina
    };
    let t = e.tarea_con_pasos("Implementa SPEC.md en Python", 20)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "escribir_archivo",
            json!({"ruta": "calc.py", "contenido": "def f(:\n    return 1\n"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        herramienta(
            "editar_archivo",
            json!({"ruta": "calc.py", "texto_viejo": "def f(:", "texto_nuevo": "def f():"}),
        ),
        herramienta("bash", json!({"comando": "python3 -m py_compile calc.py"})),
        finalizar(),
    ]);
    let w = worker(motor.clone())?;
    for _ in 0..5 {
        w.procesar_uno(&mut e.db).await?;
    }
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let d = destilar(&e.db, &t, "python")?;
    assert!(d.completa);
    assert!(d.resueltos.contains("py:SyntaxError"), "{d:?}");
    let (tipo, _, texto) = &d.nuevas["py:SyntaxError"];
    assert_eq!(tipo, "error_resuelto");
    assert!(texto.contains("`def f(:` por `def f():`"), "{texto}");
    assert!(d.nuevas.contains_key("flujo:python"), "{d:?}");

    let dir = tempfile::tempdir()?;
    let exps = Experiencias::abrir_en(&dir.path().join("exp.sqlite"))?;
    assert!(exps.guardar(&t, "m", &d)?);
    let salida = "  File \"otro.py\", line 3\nSyntaxError: invalid syntax";
    let (nota, claves) = nota_reactiva(&exps, "m", "", salida, &[])?.expect("nota");
    assert_eq!(claves, ["py:SyntaxError"]);
    assert!(nota.contains("def f():"), "{nota}");
    // Una sola vez por tarea.
    assert!(nota_reactiva(&exps, "m", "", salida, std::slice::from_ref(&nota))?.is_none());
    // Un error del compilador y su arreglo son del usuario (docs/mvp.md): también le sirven a otro modelo.
    assert!(nota_reactiva(&exps, "otro-modelo", "", salida, &[])?.is_some());
    Ok(())
}

/// Motor falso que contesta una sola petición en SSE con los trozos dados (y verifica que pidió stream).
async fn motor_sse(trozos: Vec<Value>) -> Result<(String, tokio::task::JoinHandle<()>)> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let servidor = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1", servidor.local_addr()?);
    let h = tokio::spawn(async move {
        let (mut cliente, _) = servidor.accept().await.unwrap();
        let mut leido = Vec::new();
        let mut b = vec![0; 65536];
        while !String::from_utf8_lossy(&leido).contains("\"stream\":true") {
            let n = cliente.read(&mut b).await.unwrap();
            assert!(n > 0, "la petición no pidió stream");
            leido.extend_from_slice(&b[..n]);
        }
        let _ = cliente
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .await;
        for t in trozos {
            if cliente
                .write_all(format!("data: {t}\n\n").as_bytes())
                .await
                .is_err()
            {
                return; // el cliente cortó: es lo esperado si detectó un bucle
            }
        }
        let _ = cliente.write_all(b"data: [DONE]\n\n").await;
    });
    Ok((url, h))
}

#[tokio::test]
async fn el_streaming_arma_la_respuesta_y_corta_un_razonamiento_en_bucle() -> Result<()> {
    let solicitud = || Solicitud {
        prompt: "prueba",
        proyecto: Path::new("/tmp"),
        razonamiento: 2,
        presupuesto: 256,
        plazo: Duration::from_secs(5),
    };
    // Normal: el texto llega en trozos y se arma igual que sin streaming.
    let delta =
        |d: Value, fin: Value| json!({"choices":[{"index":0,"delta":d,"finish_reason":fin}]});
    let (url, h) = motor_sse(vec![
        delta(json!({"reasoning_content":"pienso un poco"}), Value::Null),
        delta(json!({"content":r#"{"accion":"finalizar","#}), Value::Null),
        delta(json!({"content":r#""respuesta":"armada"}"#}), json!("stop")),
        json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7}}),
    ])
    .await?;
    let m = Motores.crear(&MotorConfig::Polystrata {
        url,
        modelo: "prueba".into(),
    })?;
    let r = m.responder(solicitud()).await?;
    h.await?;
    assert!(r.contains("armada"), "{r}");

    // Bucle: el mismo párrafo una y otra vez en el razonamiento; el harness corta y lo marca.
    let unidad = "Wait, the borrow of `local_coop` is still mutable inside the loop, so let me reconsider \
                  how to split the slice into chunks before spawning. ";
    let mut trozos = vec![delta(
        json!({"reasoning_content":"Leo el error. "}),
        Value::Null,
    )];
    trozos.extend((0..400).map(|_| delta(json!({"reasoning_content": unidad}), Value::Null)));
    let (url, h) = motor_sse(trozos).await?;
    let m = Motores.crear(&MotorConfig::Polystrata {
        url,
        modelo: "prueba".into(),
    })?;
    let r = m.responder(solicitud()).await?;
    h.await?;
    let d: Value = serde_json::from_str(&r)?;
    assert_eq!(d["nombre"], "__respuesta_cortada", "{r}");
    assert!(
        d["argumentos"]["bucle"]
            .as_str()
            .unwrap()
            .contains("local_coop"),
        "{r}"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Pruebas de integración Fase A: Triaje Sistema 1, PlanificadorEnsayo (.slh),
// DespachadorDepartamentos, eventos AG-UI SSE y paridad MVP.
// ---------------------------------------------------------------------------

#[test]
fn fase_a_triaje_clasifica_directa_y_plan_iterativo() {
    use harness_vivo::oop::{NivelRazon, SelectorReglas};
    use harness_vivo::orquestador::{
        ClasificadorTriaje, PLAZO_TRIAJE_MS, RutaEjecucion, TriajePeticion,
    };

    let triaje = TriajePeticion::adaptativo();

    let simple = triaje.clasificar("responde listo", Some("proy"));
    assert_eq!(simple.ruta, RutaEjecucion::Directa);
    assert_eq!(simple.nivel, "R1");
    assert!(simple.tiempo_ms <= PLAZO_TRIAJE_MS as u128);

    let r0 = TriajePeticion::nuevo(
        Arc::new(SelectorReglas::nuevo(NivelRazon::R0Mecanico, 0.95)),
        50,
    )
    .clasificar("formatea texto", None);
    assert_eq!(r0.ruta, RutaEjecucion::Directa);
    assert_eq!(r0.nivel, "R0");

    let compleja = triaje.clasificar(
        "Diseña la arquitectura de migraciones SQLite WAL y seguridad de concurrencia",
        Some("proy"),
    );
    assert_eq!(compleja.ruta, RutaEjecucion::PlanIterativo);
    assert_eq!(compleja.nivel, "R3");
    assert!(compleja.tiempo_ms <= PLAZO_TRIAJE_MS as u128);

    let r2 = TriajePeticion::nuevo(
        Arc::new(SelectorReglas::nuevo(NivelRazon::R2Analitico, 0.85)),
        50,
    )
    .clasificar("investiga un fallo intermitente", None);
    assert_eq!(r2.ruta, RutaEjecucion::PlanIterativo);
    assert_eq!(r2.nivel, "R2");

    let explicita = triaje.clasificar("/plan revisar contratos HTTP", Some("proy"));
    assert_eq!(explicita.ruta, RutaEjecucion::PlanIterativo);
    assert!(explicita.explicito_plan);
    assert_eq!(explicita.consulta_limpia, "revisar contratos HTTP");
}

#[test]
fn fase_a_planificador_ensayo_converge_congela_spec_plan_y_preserva_kv() -> Result<()> {
    use harness_vivo::interactivo::ListaTareas;
    use harness_vivo::oop::{CapacidadesMotor, FaseLatente};
    use harness_vivo::orquestador::{
        ARCHIVO_SPEC_PLAN, FuenteConsultaPlan, MAX_RONDAS_PLAN, ObservadorNulo, PlanificadorEnsayo,
        RegistroEspecialistas, RolModeloPrincipal, preserva_cache_kv_latente,
    };

    struct FuenteSinRespuestas;
    impl FuenteConsultaPlan for FuenteSinRespuestas {
        fn consultar(&self, _pregunta: &str, _proyecto: &Path) -> Result<Option<String>> {
            Ok(None)
        }
    }

    let dir = tempfile::tempdir()?;
    let reg = Arc::new(RegistroEspecialistas::desde_json(
        r#"[
          {
            "id": "arquitectura",
            "dominio": "arquitectura",
            "motor_o_lora": {"tipo": "heredado"},
            "presupuesto_pasos": 4,
            "solo_lectura": true
          }
        ]"#,
    )?);
    let tareas = Arc::new(ListaTareas::nueva());
    let mut caps = CapacidadesMotor::polystrata();
    caps.soporta_latente = true;

    // Incluso si las preguntas nunca cierran, el bucle se detiene estrictamente en MAX_RONDAS_PLAN (=3).
    let planificador = PlanificadorEnsayo::nuevo(
        Arc::clone(&reg),
        Arc::new(FuenteSinRespuestas),
        caps.clone(),
    )
    .con_tareas(Arc::clone(&tareas));
    let plan = planificador.planificar(
        "s-tope",
        "Diseña arquitectura de caché local",
        dir.path(),
        &ObservadorNulo,
    )?;

    assert_eq!(plan.rondas_ejecutadas, MAX_RONDAS_PLAN);
    assert_eq!(plan.iteraciones.len(), MAX_RONDAS_PLAN as usize);
    assert!(!plan.preguntas_pendientes.is_empty());
    let ruta_spec = dir.path().join(ARCHIVO_SPEC_PLAN);
    assert!(ruta_spec.is_file(), "debe congelar SPEC_PLAN.md en disco");
    let contenido_spec = std::fs::read_to_string(&ruta_spec)?;
    assert!(contenido_spec.contains("# SPEC_PLAN"));
    assert!(contenido_spec.contains("## Requisitos"));
    assert!(contenido_spec.contains("arquitectura"));
    assert!(!tareas.obtener("s-tope").is_empty());

    // Todas las directivas .slh usadas están en FaseLatente::Generacion con huella_prefijo() == None.
    assert!(preserva_cache_kv_latente(&plan.perfiles_latentes_usados));
    for perfil in &plan.perfiles_latentes_usados {
        assert!(!perfil.esta_vacio());
        assert_eq!(perfil.huella_prefijo(), None);
        assert!(
            perfil
                .directivas
                .iter()
                .all(|d| d.fase == FaseLatente::Generacion)
        );
    }

    // Degradación automática a no-op cuando el motor no soporta latente.
    let ctrl = planificador.controlador_latente();
    assert!(
        ctrl.perfil_para(
            RolModeloPrincipal::Investigador,
            &CapacidadesMotor::llama_cpp()
        )
        .esta_vacio()
    );
    Ok(())
}

#[tokio::test]
async fn fase_a_despachador_especialistas_profundos_tope_3_reintento_escalado_y_cierre()
-> Result<()> {
    use harness_vivo::guardias::{
        CadenaCierre, CompuertaCierre, ContextoCierre, FuturoLocal, RechazoCierre,
    };
    use harness_vivo::oop::CapacidadesMotor;
    use harness_vivo::orquestador::{
        AuditorBasico, AuditorEspecialista, DespachadorDepartamentos, FuenteCatalogoLocal,
        MAX_ESPECIALISTAS_PARALELOS, ObservadorNulo, PlanificadorEnsayo, RegistroEspecialistas,
        SubtareaPlan,
    };
    use harness_vivo::tipos::Tarea;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct AuditorFallaSiempreEn(&'static str);
    impl AuditorEspecialista for AuditorFallaSiempreEn {
        fn auditar(
            &self,
            subtarea: &SubtareaPlan,
            tarea_hijo: &Tarea,
        ) -> std::result::Result<(), String> {
            if subtarea.departamento == self.0 {
                return Err("evidencia insuficiente en auditoría".to_owned());
            }
            AuditorBasico.auditar(subtarea, tarea_hijo)
        }
    }

    struct CompuertaRechazaSiFalta(&'static str);
    impl CompuertaCierre for CompuertaRechazaSiFalta {
        fn nombre(&self) -> &'static str {
            "compuerta_marca"
        }
        fn evaluar<'a>(
            &'a self,
            ctx: &'a ContextoCierre<'a>,
        ) -> FuturoLocal<'a, Option<RechazoCierre>> {
            let marca = self.0;
            Box::pin(async move {
                if ctx.respuesta.contains(marca) {
                    Ok(None)
                } else {
                    Ok(Some(RechazoCierre::nuevo(format!("falta marca {marca}"))))
                }
            })
        }
    }

    struct AuditorRechazaUnaVez(AtomicUsize);
    impl AuditorEspecialista for AuditorRechazaUnaVez {
        fn auditar(
            &self,
            subtarea: &SubtareaPlan,
            tarea_hijo: &Tarea,
        ) -> std::result::Result<(), String> {
            if subtarea.departamento == "seguridad" && self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err("falta sección de mitigaciones".to_owned());
            }
            AuditorBasico.auditar(subtarea, tarea_hijo)
        }
    }

    // Caso 1: 4 especialistas -> 2 oleadas (tope <= 3 paralelos), 1 reintento exitoso, CadenaCierre aprueba.
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, true)?;
    let principal_id = e.tarea_con_pasos(
        "Diseña arquitectura, seguridad, datos y rendimiento del motor",
        30,
    )?;
    let principal = e.db.tarea(&principal_id)?;
    let proy = e.base.path().join("proyecto");
    let reg = Arc::new(RegistroEspecialistas::desde_json(
        r#"[
          {"id":"arquitectura","dominio":"arquitectura","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
          {"id":"seguridad","dominio":"seguridad","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
          {"id":"datos","dominio":"datos","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
          {"id":"rendimiento","dominio":"rendimiento","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true}
        ]"#,
    )?);
    let plan = PlanificadorEnsayo::nuevo(
        Arc::clone(&reg),
        Arc::new(FuenteCatalogoLocal::default()),
        CapacidadesMotor::basico("demo"),
    )
    .planificar(&e.sesion, &principal.objetivo, &proy, &ObservadorNulo)?;
    assert_eq!(plan.subtareas_profundas.len(), 4);

    let desp = DespachadorDepartamentos::nuevo(
        Arc::clone(&reg),
        Arc::new(Motores),
        Politica::nueva(None, 50)?,
        Duration::from_secs(10),
    )
    .con_auditor(Arc::new(AuditorRechazaUnaVez(AtomicUsize::new(0))))
    .con_compuertas(CadenaCierre::vacia().agregar(Arc::new(CompuertaRechazaSiFalta("APROBADO"))));
    let res = desp
        .ejecutar_plan(&mut e.db, &principal, &plan, &ObservadorNulo)
        .await?;
    assert!(res.aprobado, "motivo: {}", res.motivo);
    assert_eq!(res.max_paralelos_observados, MAX_ESPECIALISTAS_PARALELOS);
    assert_eq!(
        e.db.recientes_tarea(&principal.id, "rechazo_especialista", 10)?
            .len(),
        1
    );

    // Caso 2: Si el especialista falla también tras el reintento acotado, escala al usuario.
    let principal_esc_id = e.tarea_con_pasos("Revisa seguridad del esquema", 20)?;
    let principal_esc = e.db.tarea(&principal_esc_id)?;
    let plan_esc = PlanificadorEnsayo::nuevo(
        Arc::clone(&reg),
        Arc::new(FuenteCatalogoLocal::default()),
        CapacidadesMotor::basico("demo"),
    )
    .planificar(&e.sesion, &principal_esc.objetivo, &proy, &ObservadorNulo)?;
    let desp_esc = DespachadorDepartamentos::nuevo(
        reg,
        Arc::new(Motores),
        Politica::nueva(None, 50)?,
        Duration::from_secs(10),
    )
    .con_auditor(Arc::new(AuditorFallaSiempreEn("seguridad")))
    .con_compuertas(CadenaCierre::vacia());
    let res_esc = desp_esc
        .ejecutar_plan(&mut e.db, &principal_esc, &plan_esc, &ObservadorNulo)
        .await?;
    assert!(!res_esc.aprobado);
    assert!(res_esc.escalado_usuario);
    assert_eq!(res_esc.entregables[0].intentos, 2);
    assert_eq!(
        e.db.recientes_tarea(&principal_esc.id, "rechazo_especialista", 10)?
            .len(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn fase_a_servidor_ag_ui_sse_emite_eventos_orquestacion_bajo_seguridad() -> Result<()> {
    use axum::http::{StatusCode, header};
    use harness_vivo::mcp::RegistroMcp;
    use harness_vivo::orquestador::{ARCHIVO_SPEC_PLAN, RegistroEspecialistas};
    use harness_vivo::servidor::{EstadoServidor, router};

    let dir = tempfile::tempdir()?;
    let db_path = dir.path().join("estado.sqlite");
    let proyecto = dir.path().join("proy");
    std::fs::create_dir_all(&proyecto)?;

    let sesion_id = {
        let db = Almacen::abrir(&db_path)?;
        let perfil = db.crear_raiz("demo", &proyecto, MotorConfig::Demo, 24_000, true, true)?;
        db.crear_sesion(&perfil.id, None)?.id
    };

    let especialistas = Arc::new(RegistroEspecialistas::desde_json(
        r#"[
          {"id":"arquitectura","dominio":"arquitectura","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
          {"id":"seguridad","dominio":"seguridad","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true}
        ]"#,
    )?);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let estado = EstadoServidor::nuevo(db_path, proyecto.clone(), Arc::new(RegistroMcp::vacio()))
        .con_puerto(addr.port())
        .con_especialistas(especialistas);
    let token = estado.token().to_owned();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, router(estado)).await;
    });

    let cliente = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Seguridad HTTP intacta: sin token -> 401; Host externo -> 403; Origin externo -> 403.
    let r_unauth = cliente
        .get(format!("{base}/api/sesiones/{sesion_id}/eventos"))
        .send()
        .await?;
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    let r_bad_host = cliente
        .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
        .header(header::HOST, format!("evil.test:{}", addr.port()))
        .bearer_auth(&token)
        .json(&json!({"mensaje": "/plan arquitectura"}))
        .send()
        .await?;
    assert_eq!(r_bad_host.status(), StatusCode::FORBIDDEN);

    let r_bad_origin = cliente
        .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
        .header(header::ORIGIN, "https://atacante.example")
        .bearer_auth(&token)
        .json(&json!({"mensaje": "/plan arquitectura"}))
        .send()
        .await?;
    assert_eq!(r_bad_origin.status(), StatusCode::FORBIDDEN);

    // Petición compleja con /plan + 2 especialistas profundos.
    let resp = cliente
        .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
        .bearer_auth(&token)
        .json(&json!({"mensaje": "/plan Diseña arquitectura y seguridad de tokens"}))
        .send()
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cuerpo: Value = resp.json().await?;
    assert_eq!(cuerpo["turno"]["estado"], "completa");

    let orq_activa = harness_vivo::mejoras::activa("orquestador_plan");
    let dept_activa = harness_vivo::mejoras::activa("departamentos_profundos");
    assert_eq!(proyecto.join(ARCHIVO_SPEC_PLAN).is_file(), orq_activa);

    // Leer el stream SSE autenticado y verificar los eventos AG-UI según el estado de los flags.
    let mut resp_sse = cliente
        .get(format!("{base}/api/sesiones/{sesion_id}/eventos"))
        .bearer_auth(&token)
        .send()
        .await?;
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let mut recibido = String::new();
    let limite = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < limite {
        match tokio::time::timeout(Duration::from_millis(300), resp_sse.chunk()).await {
            Ok(Ok(Some(chunk))) => {
                recibido.push_str(&String::from_utf8_lossy(&chunk));
                if recibido.contains("RUN_FINISHED") {
                    break;
                }
            }
            _ => break,
        }
    }
    assert!(
        recibido.contains("RUN_FINISHED"),
        "faltó RUN_FINISHED en SSE: {recibido}"
    );
    if orq_activa {
        for etiqueta in ["TRIAGE_CLASSIFIED", "PLAN_ITERATION", "PLAN_FROZEN"] {
            assert!(
                recibido.contains(etiqueta),
                "faltó evento {etiqueta} en SSE: {recibido}"
            );
        }
        if dept_activa {
            for etiqueta in ["DEPARTMENT_DISPATCHED", "ASSEMBLY_VERIFIED"] {
                assert!(
                    recibido.contains(etiqueta),
                    "faltó evento {etiqueta} en SSE: {recibido}"
                );
            }
        }
    } else {
        for etiqueta in [
            "TRIAGE_CLASSIFIED",
            "PLAN_ITERATION",
            "PLAN_FROZEN",
            "DEPARTMENT_DISPATCHED",
            "ASSEMBLY_VERIFIED",
        ] {
            assert!(
                !recibido.contains(etiqueta),
                "con flags apagados no debe emitirse {etiqueta}: {recibido}"
            );
        }
    }

    srv.abort();
    Ok(())
}

#[tokio::test]
async fn fase_a_paridad_mvp_interruptores_experimentales_apagados_por_omision() -> Result<()> {
    use harness_vivo::mejoras;
    use harness_vivo::orquestador::ARCHIVO_SPEC_PLAN;

    // Ambos interruptores nuevos viven en EXPERIMENTALES (apagados por omisión en perfil MVP).
    assert!(
        mejoras::MEJORAS
            .iter()
            .any(|(n, _)| *n == "orquestador_plan")
    );
    assert!(
        mejoras::MEJORAS
            .iter()
            .any(|(n, _)| *n == "departamentos_profundos")
    );
    assert!(mejoras::EXPERIMENTALES.contains(&"orquestador_plan"));
    assert!(mejoras::EXPERIMENTALES.contains(&"departamentos_profundos"));
    let _ = mejoras::validar()?;

    // Un trabajador estándar sin triaje explícito no altera el flujo base ni escribe SPEC_PLAN.md.
    let mut e = Entorno::nuevo(MotorConfig::Demo, true, false)?;
    let t = e.tarea_con_pasos("Diseña arquitectura compleja", 10)?;
    let w = Trabajador::nuevo(
        Arc::new(Motores),
        Politica::nueva(None, 50)?,
        Duration::from_secs(10),
    )?;
    w.procesar_uno(&mut e.db).await?;
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    assert!(
        !e.base
            .path()
            .join("proyecto")
            .join(ARCHIVO_SPEC_PLAN)
            .exists(),
        "el flujo base no debe crear SPEC_PLAN.md sin orquestación activa"
    );
    assert!(e.db.recientes_tarea(&t, "plan_congelado", 4)?.is_empty());
    Ok(())
}

// ---------------------------------------------------------------------------
// Pruebas de integración Fase B: Agentic RAG, buscar_conocimiento bajo demanda,
// atribución verificada de PDFs → memoria.recuperar/experiencia y SSE SOURCE_VERIFIED.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn fase_b_atribucion_pdfs_rechaza_cita_invalida_y_retroalimenta_nucleo() -> Result<()> {
    use harness_vivo::cierre::{clave_fuente_anonima, evaluar_atribucion_fuentes};
    use harness_vivo::experiencia::Experiencias;
    use harness_vivo::memoria::{
        CandidatoPasaje, PasajeVisto, RerankerLexico, TipoFuente, registrar_pasaje_conocimiento,
    };
    use harness_vivo::nucleo::{AlmacenNucleo, Cabeza, FilaCandidato, cerrar_tarea_en};

    let mut e = entorno_simulado()?;
    let ingesta = e.tarea_con_pasos("Ingesta de 4 PDFs", 4)?;
    let pdfs = [
        (
            "pdf_wal.pdf",
            "p2",
            "SQLite WAL habilita lectores concurrentes con transacciones atómicas.",
        ),
        (
            "pdf_tokens.pdf",
            "p5",
            "El token aleatorio de 256 bits se guarda con permisos 0600 y comparación constante.",
        ),
        (
            "pdf_cache.pdf",
            "p8",
            "Mantener inmutable el prefijo del sistema preserva la caché KV en inferencia.",
        ),
        (
            "pdf_redes.pdf",
            "p11",
            "El servidor escucha exclusivamente en loopback local 127.0.0.1.",
        ),
    ];
    for (doc, pag, txt) in &pdfs {
        registrar_pasaje_conocimiento(
            &e.db,
            &e.sesion,
            &ingesta,
            &CandidatoPasaje::nuevo(*doc, *pag, TipoFuente::Pdf, *txt, 0.8),
        )?;
    }
    e.db.control(&ingesta, "cancelar", false)?;

    if !harness_vivo::mejoras::activa("rag_reranker") {
        // En perfil MVP (flag apagado): verificar que la lógica pura funciona y que la compuerta no interfiere.
        let vistos: Vec<PasajeVisto> = pdfs
            .iter()
            .enumerate()
            .map(|(i, (doc, pag, txt))| PasajeVisto {
                id_cita: format!("{doc}#{pag}"),
                doc_id: (*doc).to_owned(),
                pagina: (*pag).to_owned(),
                tipo_fuente: TipoFuente::Pdf,
                texto: (*txt).to_owned(),
                puntaje_recall: 0.8,
                puntaje_reranker: 0.9 - i as f32 * 0.1,
                posicion_recall: i,
                posicion_rerank: i,
                vista: 1,
            })
            .collect();
        let mal = evaluar_atribucion_fuentes(
            &vistos,
            "SQLite WAL concurrencia [pdf_wal.pdf#p2], token 0600 [pdf_tokens.pdf#p5] y [pdf_cache.pdf#p99].",
        );
        assert!(!mal.aprobado());
        assert_eq!(mal.citas_invalidas.len(), 1);
        assert_eq!(mal.citas_invalidas[0].id_cita, "pdf_cache.pdf#p99");
        return Ok(());
    }

    // 1. El agente ejecuta buscar_conocimiento (recupera los 4 PDFs -> vista = 1),
    // 2. Intenta cerrar citando 2 válidos + 1 página inexistente (pdf_cache.pdf#p99) -> CompuertaEvidencia rechaza,
    // 3. Corrige el cierre citando solo los 2 PDFs verificados -> cierra exitosamente.
    let t = e.tarea_con_pasos("Resume WAL y seguridad de tokens citando los PDFs", 12)?;
    let motor = Guion::default();
    motor.respuestas.lock().unwrap().extend([
        herramienta(
            "buscar_conocimiento",
            json!({"consulta": "SQLite WAL token 0600 caché loopback", "tipo_fuente": "pdf", "top_k": 4}),
        ),
        simulada(Decision::Finalizar {
            respuesta: "SQLite WAL permite lectores concurrentes (pdf_wal.pdf#p2). \
                        El token de 256 bits usa permisos 0600 (pdf_tokens.pdf#p5). \
                        Además la caché KV se detalla en pdf_cache.pdf#p99."
                .into(),
        }),
        simulada(Decision::Finalizar {
            respuesta: "SQLite WAL permite lectores concurrentes con transacciones atómicas (pdf_wal.pdf#p2). \
                        El token aleatorio de 256 bits se guarda en permisos 0600 (pdf_tokens.pdf#p5)."
                .into(),
        }),
    ]);

    let w = worker(motor.clone())?.con_reranker(Arc::new(RerankerLexico));
    for _ in 0..3 {
        w.procesar_uno(&mut e.db).await?;
    }

    // Debe haber rechazado exactamente 1 cierre por la página inexistente pdf_cache.pdf#p99 y luego cerrado ok.
    assert_eq!(e.db.tarea(&t)?.estado, "completa");
    let rechazos = e.db.recientes_tarea(&t, "cierre_sin_comprobar", 4)?;
    assert_eq!(
        rechazos.len(),
        1,
        "CompuertaEvidencia debe rechazar cita inválida"
    );
    assert!(
        rechazos[0].contenido.contains("pdf_cache.pdf#p99"),
        "{}",
        rechazos[0].contenido
    );

    // Exportar telemetría de núcleo y comprobar etiquetas en `memoria.recuperar`.
    let dir_nucleo = tempfile::tempdir()?;
    let almacen_nucleo = AlmacenNucleo::nuevo(dir_nucleo.path().to_path_buf());
    let _ = cerrar_tarea_en(&e.db, &t, &almacen_nucleo)?;

    let ruta_datos = almacen_nucleo.ruta_datos(Cabeza::MemoriaRecuperar, "simulado");
    let contenido_datos = std::fs::read_to_string(&ruta_datos)?;
    assert!(
        !contenido_datos.contains("pdf_wal.pdf")
            && !contenido_datos.contains("lectores concurrentes"),
        "la telemetría de memoria.recuperar debe ir anonimizada sin títulos ni texto crudo"
    );
    let filas: Vec<FilaCandidato> = contenido_datos
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    let k_wal = format!("fuente:{}", clave_fuente_anonima("pdf_wal.pdf", "p2"));
    let k_tok = format!("fuente:{}", clave_fuente_anonima("pdf_tokens.pdf", "p5"));
    let k_cache = format!("fuente:{}", clave_fuente_anonima("pdf_cache.pdf", "p8"));
    let k_red = format!("fuente:{}", clave_fuente_anonima("pdf_redes.pdf", "p11"));

    let etiqueta_de = |id: &str| -> f64 {
        filas
            .iter()
            .find(|f| f.id == id)
            .unwrap_or_else(|| panic!("faltó {id} en memoria.recuperar: {filas:?}"))
            .etiqueta
    };
    assert_eq!(etiqueta_de(&k_wal), 1.0, "pdf_wal verificado -> ayudo=1");
    assert_eq!(etiqueta_de(&k_tok), 1.0, "pdf_tokens verificado -> ayudo=1");
    assert_eq!(etiqueta_de(&k_cache), 0.0, "pdf_cache no citado -> ayudo=0");
    assert_eq!(etiqueta_de(&k_red), 0.0, "pdf_redes no citado -> ayudo=0");

    // Verificar también el crédito anonimizado en Experiencias (`vista` / `ayudo`).
    let dir_exp = tempfile::tempdir()?;
    let exps = Experiencias::abrir_en(&dir_exp.path().join("exp.sqlite"))?;
    let atr_ev = e.db.recientes_tarea(&t, "atribucion_fuentes", 4)?;
    assert_eq!(atr_ev.len(), 1);
    let atr_val: Value = serde_json::from_str(&atr_ev[0].contenido)?;
    let atribs: Vec<harness_vivo::cierre::AtribucionFuente> =
        serde_json::from_value(atr_val["atribuciones"].clone())?;
    assert_eq!(exps.acreditar_fuentes(&t, &atribs)?, 4);
    assert_eq!(
        exps.credito_fuente(&clave_fuente_anonima("pdf_wal.pdf", "p2"))?,
        Some((1, 1))
    );
    assert_eq!(
        exps.credito_fuente(&clave_fuente_anonima("pdf_tokens.pdf", "p5"))?,
        Some((1, 1))
    );
    assert_eq!(
        exps.credito_fuente(&clave_fuente_anonima("pdf_cache.pdf", "p8"))?,
        Some((1, 0))
    );
    assert_eq!(
        exps.credito_fuente(&clave_fuente_anonima("pdf_redes.pdf", "p11"))?,
        Some((1, 0))
    );
    Ok(())
}

#[test]
fn fase_b_catalogo_buscar_conocimiento_bajo_demanda_preserva_kv() -> Result<()> {
    use harness_vivo::interactivo::{CatalogoHerramientas, GestorProcesos, ListaTareas};
    use harness_vivo::memoria::{
        Buscador, CandidatoPasaje, RegistroFuentesSesion, RerankerLexico, TipoFuente,
        registrar_pasaje_conocimiento,
    };

    let dir = tempfile::tempdir()?;
    let db_path = dir.path().join("estado.sqlite");
    let proyecto = dir.path().join("proy");
    std::fs::create_dir_all(&proyecto)?;
    let db = Almacen::abrir(&db_path)?;
    let perfil = db.crear_raiz("demo", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
    let sesion = db.crear_sesion(&perfil.id, None)?;
    let t = db.encolar(&sesion.id, "ingesta", 2, 0, ahora(), ahora() + 600)?;
    registrar_pasaje_conocimiento(
        &db,
        &sesion.id,
        &t.id,
        &CandidatoPasaje::nuevo(
            "guia_rag.pdf",
            "p3",
            TipoFuente::Pdf,
            "Reranking en dos etapas reduce ruido antes de llenar la ventana de contexto.",
            0.5,
        ),
    )?;

    let catalogo = Arc::new(CatalogoHerramientas::nuevo());
    let tareas = Arc::new(ListaTareas::nueva());
    let procesos = Arc::new(GestorProcesos::nuevo(&proyecto));
    let reg_fuentes = Arc::new(RegistroFuentesSesion::nuevo());
    CatalogoHerramientas::registrar_interactivas(&catalogo, tareas, procesos, &sesion.id);
    CatalogoHerramientas::registrar_conocimiento(
        &catalogo,
        db_path,
        Buscador::default(),
        Arc::new(RerankerLexico),
        Arc::clone(&reg_fuentes),
        &sesion.id,
    );

    // Antes de `cargar_herramientas`, `buscar_conocimiento` está INACTIVA (no infla el prefijo KV).
    let activas_ini: Vec<String> = catalogo.activas().into_iter().map(|h| h.nombre).collect();
    assert_eq!(activas_ini, vec!["cargar_herramientas"]);
    assert!(
        catalogo
            .listar_todas()
            .iter()
            .any(|h| h.nombre == "buscar_conocimiento" && !h.activa && h.solo_lectura)
    );

    // Cargar bajo demanda vía `cargar_herramientas`.
    let out_carga = catalogo.ejecutar(
        "cargar_herramientas",
        &json!({"consulta": "buscar_conocimiento"}),
    )?;
    assert!(out_carga.contains("buscar_conocimiento"));
    assert!(
        catalogo
            .activas()
            .iter()
            .any(|h| h.nombre == "buscar_conocimiento")
    );

    // Ejecutar `buscar_conocimiento` y verificar cita estable + registro `vista = 1`.
    let out = catalogo.ejecutar(
        "buscar_conocimiento",
        &json!({
            "consulta": "reranking dos etapas ventana contexto",
            "tipo_fuente": "pdf",
            "top_k": 5,
            "sesion": sesion.id,
            "tarea": t.id
        }),
    )?;
    let parsed: Value = serde_json::from_str(&out)?;
    assert_eq!(parsed["total"], 1);
    assert_eq!(parsed["resultados"][0]["id_cita"], "guia_rag.pdf#p3");
    let vistos = reg_fuentes.vistos(&sesion.id);
    assert_eq!(vistos.len(), 1);
    assert_eq!(vistos[0].id_cita, "guia_rag.pdf#p3");
    assert_eq!(vistos[0].vista, 1);
    Ok(())
}

#[tokio::test]
async fn fase_b_servidor_ag_ui_source_verified_y_paridad_mvp() -> Result<()> {
    use axum::http::{StatusCode, header};
    use harness_vivo::mcp::RegistroMcp;
    use harness_vivo::mejoras;
    use harness_vivo::memoria::{
        CandidatoPasaje, RerankerLexico, TipoFuente, registrar_pasaje_conocimiento,
    };
    use harness_vivo::servidor::{EstadoServidor, router};

    // El interruptor nuevo vive en EXPERIMENTALES (apagado por omisión en perfil MVP).
    assert!(mejoras::MEJORAS.iter().any(|(n, _)| *n == "rag_reranker"));
    assert!(mejoras::EXPERIMENTALES.contains(&"rag_reranker"));

    let dir = tempfile::tempdir()?;
    let db_path = dir.path().join("estado.sqlite");
    let proyecto = dir.path().join("proy");
    std::fs::create_dir_all(&proyecto)?;

    let (sesion_id, ingesta_id) = {
        let db = Almacen::abrir(&db_path)?;
        let perfil = db.crear_raiz(
            "demo",
            &proyecto,
            MotorConfig::Polystrata {
                url: "http://127.0.0.1:9/v1".into(),
                modelo: "simulado".into(),
            },
            24_000,
            true,
            false,
        )?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let t = db.encolar(&sesion.id, "ingesta", 2, 0, ahora(), ahora() + 600)?;
        registrar_pasaje_conocimiento(
            &db,
            &sesion.id,
            &t.id,
            &CandidatoPasaje::nuevo(
                "manual_wal.pdf",
                "p4",
                TipoFuente::Pdf,
                "SQLite WAL mantiene lecturas sin bloqueos durante checkpoints.",
                0.7,
            ),
        )?;
        registrar_pasaje_conocimiento(
            &db,
            &sesion.id,
            &t.id,
            &CandidatoPasaje::nuevo(
                "ruido.pdf",
                "p1",
                TipoFuente::Pdf,
                "Minuta de reunión de presupuesto sin relación técnica.",
                0.6,
            ),
        )?;
        db.control(&t.id, "cancelar", false)?;
        (sesion.id, t.id)
    };

    let motor = Guion::default();
    motor
        .respuestas
        .lock()
        .unwrap()
        .extend([simulada(Decision::Finalizar {
            respuesta: "SQLite WAL mantiene lecturas sin bloqueos según manual_wal.pdf#p4.".into(),
        })]);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let estado = EstadoServidor::nuevo(db_path, proyecto, Arc::new(RegistroMcp::vacio()))
        .con_puerto(addr.port())
        .con_motores(Arc::new(motor))
        .con_reranker(Arc::new(RerankerLexico));
    let token = estado.token().to_owned();
    let rag_activo = mejoras::activa("rag_reranker");

    // Verificar registro condicional en el catálogo (paridad MVP con flag apagado).
    assert_eq!(
        estado
            .catalogo
            .listar_todas()
            .iter()
            .any(|h| h.nombre == "buscar_conocimiento"),
        rag_activo
    );

    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, router(estado)).await;
    });

    let cliente = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Seguridad HTTP intacta: sin token -> 401; Origin malicioso -> 403.
    let r_unauth = cliente
        .get(format!("{base}/api/sesiones/{sesion_id}/eventos"))
        .send()
        .await?;
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);
    let r_bad_origin = cliente
        .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
        .header(header::ORIGIN, "https://externo.malicioso")
        .bearer_auth(&token)
        .json(&json!({"mensaje": "responde listo"}))
        .send()
        .await?;
    assert_eq!(r_bad_origin.status(), StatusCode::FORBIDDEN);

    if rag_activo {
        // Cargar bajo demanda y ejecutar `buscar_conocimiento` vía Camino A (marca ambos PDFs vistos).
        let r_cargar = cliente
            .post(format!("{base}/api/herramientas/cargar"))
            .bearer_auth(&token)
            .json(&json!({"consulta": "buscar_conocimiento"}))
            .send()
            .await?;
        assert_eq!(r_cargar.status(), StatusCode::OK);

        let r_busq = cliente
            .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
            .bearer_auth(&token)
            .json(&json!({
                "herramienta": "buscar_conocimiento",
                "argumentos": {
                    "consulta": "SQLite WAL checkpoints",
                    "tipo_fuente": "pdf",
                    "top_k": 5,
                    "sesion": sesion_id,
                    "tarea": ingesta_id
                }
            }))
            .send()
            .await?;
        assert_eq!(r_busq.status(), StatusCode::OK);
    }

    // Turno Camino B que cierra citando solo manual_wal.pdf#p4.
    let r_turno = cliente
        .post(format!("{base}/api/sesiones/{sesion_id}/mensajes"))
        .bearer_auth(&token)
        .json(&json!({"mensaje": "responde listo"}))
        .send()
        .await?;
    assert_eq!(r_turno.status(), StatusCode::OK);
    let body: Value = r_turno.json().await?;
    assert_eq!(body["turno"]["estado"], "completa");

    // Leer stream SSE autenticado y validar emisión de `SOURCE_VERIFIED` según el flag.
    let mut resp_sse = cliente
        .get(format!("{base}/api/sesiones/{sesion_id}/eventos"))
        .bearer_auth(&token)
        .send()
        .await?;
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let mut recibido = String::new();
    let esperados_fin = if rag_activo { 2 } else { 1 };
    let limite = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < limite {
        match tokio::time::timeout(Duration::from_millis(300), resp_sse.chunk()).await {
            Ok(Ok(Some(chunk))) => {
                recibido.push_str(&String::from_utf8_lossy(&chunk));
                if recibido.matches("RUN_FINISHED").count() >= esperados_fin {
                    break;
                }
            }
            _ => break,
        }
    }
    assert!(recibido.contains("RUN_FINISHED"), "SSE: {recibido}");
    if rag_activo {
        assert!(
            recibido.contains("SOURCE_VERIFIED"),
            "debe emitir SOURCE_VERIFIED: {recibido}"
        );
        assert!(
            recibido.contains("\"doc_id\":\"manual_wal.pdf\"")
                && recibido.contains("\"verificado\":true")
                && recibido.contains("\"ayudo\":true"),
            "manual_wal.pdf debe figurar verificado y ayudo=true: {recibido}"
        );
        assert!(
            recibido.contains("\"doc_id\":\"ruido.pdf\"") && recibido.contains("\"ayudo\":false"),
            "ruido.pdf no citado debe figurar con ayudo=false: {recibido}"
        );
    } else {
        assert!(
            !recibido.contains("SOURCE_VERIFIED"),
            "con rag_reranker apagado no debe emitir SOURCE_VERIFIED: {recibido}"
        );
    }

    srv.abort();
    Ok(())
}
