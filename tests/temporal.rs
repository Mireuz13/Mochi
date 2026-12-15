use anyhow::Result;
use harness_vivo::{
    contexto::{self, Politica},
    motor::{FabricaMotores, Futuro, Motor, Solicitud},
    persistencia::Almacen,
    temporal::{self, Conocimiento, NuevoHecho},
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use std::{sync::Arc, time::Duration};
use tempfile::TempDir;

struct Rama {
    dir: TempDir,
    db: Almacen,
    sesion: String,
}

impl Rama {
    fn nueva() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, false, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        Ok(Self { dir, db, sesion })
    }

    fn evidencia(&self, sesion: &str, texto: &str) -> Result<i64> {
        // Los hechos entran por el canal de usuario. Sus tareas se difieren para probar el worker aparte.
        self.db
            .encolar(sesion, texto, 2, 0, ahora() + 1800, ahora() + 3600)?;
        Ok(self.db.historial(sesion, None, 1)?[0].id)
    }

    fn dato(
        &self,
        sesion: &str,
        clave: &str,
        desde: i64,
        valor: Option<&str>,
    ) -> Result<temporal::Hecho> {
        let asunto = "Código de acceso del depósito";
        let fuente = self.evidencia(
            sesion,
            &format!("{asunto} {clave}: {}", valor.unwrap_or("retirado")),
        )?;
        temporal::publicar(
            &self.db,
            sesion,
            &NuevoHecho {
                clave,
                asunto,
                valor,
                desde,
                evidencia: fuente,
            },
        )
    }
}

#[test]
fn hechos_se_resuelven_por_vigencia_y_punto_de_conocimiento() -> Result<()> {
    let r = Rama::nueva()?;
    let primero = r.dato(&r.sesion, "deposito", 100, Some("ANCLA-101"))?;
    let reciente = r.dato(&r.sesion, "deposito", 300, Some("ANCLA-303"))?;
    let anterior_tardio = r.dato(&r.sesion, "deposito", 200, Some("ANCLA-202"))?;
    let correccion = r.dato(&r.sesion, "deposito", 200, Some("ANCLA-222"))?;
    let retiro = r.dato(&r.sesion, "deposito", 400, None)?;
    let consultar = |fecha, corte| {
        temporal::consultar(
            &r.db,
            &r.sesion,
            "DEPOSITO",
            fecha,
            Conocimiento {
                conocido_en: None,
                hasta_evento: corte,
            },
        )
    };
    assert_eq!(consultar(99, None)?.estado, "sin_evidencia");
    assert_eq!(consultar(99, None)?.hasta_exclusivo, Some(100));
    assert_eq!(
        consultar(100, None)?.hecho.unwrap().publicacion,
        primero.publicacion
    );
    assert_eq!(
        consultar(200, Some(reciente.publicacion))?
            .hecho
            .unwrap()
            .publicacion,
        primero.publicacion
    );
    assert_eq!(
        consultar(200, Some(anterior_tardio.publicacion))?
            .hecho
            .unwrap()
            .publicacion,
        anterior_tardio.publicacion
    );
    assert_eq!(
        consultar(250, None)?.hecho.unwrap().publicacion,
        correccion.publicacion
    );
    assert_eq!(consultar(250, None)?.hasta_exclusivo, Some(300));
    assert_eq!(
        consultar(399, None)?.hecho.unwrap().publicacion,
        reciente.publicacion
    );
    assert_eq!(consultar(400, None)?.estado, "retirado");
    assert_eq!(
        consultar(i64::MAX, None)?.hecho.unwrap().publicacion,
        retiro.publicacion
    );
    let corte = Conocimiento {
        conocido_en: Some(primero.registrado - 1),
        hasta_evento: None,
    };
    assert_eq!(
        temporal::consultar(&r.db, &r.sesion, "deposito", 500, corte)?.estado,
        "sin_evidencia"
    );
    let cron = temporal::cronologia(&r.db, &r.sesion, "DEPOSITO", Conocimiento::default(), 10)?;
    assert_eq!(
        cron.iter().map(|h| h.publicacion).collect::<Vec<_>>(),
        vec![
            retiro.publicacion,
            reciente.publicacion,
            correccion.publicacion,
            primero.publicacion
        ]
    );
    assert_eq!(
        temporal::parsear_fecha("2026-06-10T09:00:00-04:00")?,
        temporal::parsear_fecha("2026-06-10T13:00:00Z")?
    );
    Ok(())
}

#[test]
fn herencia_congela_publicaciones_y_exige_evidencia_visible() -> Result<()> {
    let mut r = Rama::nueva()?;
    let padre = r.dato(&r.sesion, "deposito", 10, Some("PRIMERA"))?;
    r.db.derivar("raiz", "hijo", true, false)?;
    let hijo = r.db.crear_sesion("hijo", Some(&r.sesion))?;
    let otra = r.db.crear_sesion("hijo", None)?;
    let cambio = r.dato(&r.sesion, "deposito", 20, Some("POSTERIOR"))?;
    assert!(
        temporal::publicar(
            &r.db,
            &hijo.id,
            &NuevoHecho {
                clave: "otro",
                asunto: "dato afuera",
                valor: Some("fuera"),
                desde: 100,
                evidencia: cambio.evidencia
            }
        )
        .is_err()
    );
    assert!(
        temporal::publicar(
            &r.db,
            &otra.id,
            &NuevoHecho {
                clave: "otro",
                asunto: "dato fuera",
                valor: Some("fuera"),
                desde: 100,
                evidencia: padre.evidencia
            }
        )
        .is_err()
    );
    let sobreescritura = r.dato(&hijo.id, "deposito", 10, Some("RAMA-HIJA"))?;
    drop(r.db);
    r.db = Almacen::abrir(&r.dir.path().join("estado.sqlite"))?;
    let ver = |s: &str| temporal::consultar(&r.db, s, "deposito", 100, Conocimiento::default());
    assert_eq!(
        ver(&hijo.id)?.hecho.unwrap().publicacion,
        sobreescritura.publicacion
    );
    assert_eq!(
        ver(&r.sesion)?.hecho.unwrap().publicacion,
        cambio.publicacion
    );
    assert_eq!(ver(&otra.id)?.estado, "sin_evidencia");
    let marcas = temporal::fuentes(
        &r.db,
        &hijo.id,
        &[padre.evidencia, cambio.evidencia, sobreescritura.evidencia],
    )?;
    assert!(marcas.contains_key(&padre.evidencia));
    assert!(marcas.contains_key(&sobreescritura.evidencia));
    assert!(!marcas.contains_key(&cambio.evidencia));
    Ok(())
}

#[test]
fn el_prompt_da_precedencia_a_la_vigencia_y_marca_la_fuente_historica() -> Result<()> {
    let r = Rama::nueva()?;
    let previo = r.dato(&r.sesion, "deposito", 10, Some("MZ-ANTIGUO"))?;
    let actual = r.dato(&r.sesion, "deposito", 20, Some("MZ-VIGENTE"))?;
    let _futuro = r.dato(&r.sesion, "deposito", ahora() + 100, Some("MZ-FUTURO"))?;
    let t = r.db.encolar(
        &r.sesion,
        "¿Cuál es el código de acceso del depósito?",
        5,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let c = contexto::preparar(&r.db, &Politica::nueva(None, 100)?, &t)?;
    assert_eq!(c.hechos_contexto, vec![actual.publicacion]);
    assert!(c.prompt.contains("consultar_hecho {clave,vigente_en?"));
    assert!(c.prompt.contains(&format!(
        "registro #{} · evidencia #{}",
        actual.publicacion, actual.evidencia
    )));
    assert!(c.prompt.contains(&format!(
        "#{} [usuario] [fuente histórica de deposito]",
        previo.evidencia
    )));
    assert!(c.prompt.find("MZ-VIGENTE").unwrap() < c.prompt.find("MZ-ANTIGUO").unwrap());
    assert!(c.bytes <= 8192);
    Ok(())
}

struct MotorTemporal;

impl FabricaMotores for MotorTemporal {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(Self))
    }
}
impl Motor for MotorTemporal {
    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            if s.prompt.contains("consultar_hecho {clave")
                && s.prompt.contains("1970-01-01T00:01:50Z")
                && !s.prompt.contains("\\\"nombre\\\":\\\"consultar_hecho\\\"")
                && !s.prompt.contains("\"nombre\":\"consultar_hecho\"")
            {
                return Ok(r#"{"accion":"herramienta","nombre":"consultar_hecho","argumentos":{"clave":"deposito","vigente_en":"1970-01-01T00:01:50Z"}}"#.into());
            }
            anyhow::ensure!(
                s.prompt.contains("ANCLA-ANTERIOR"),
                "falta el valor histórico"
            );
            Ok(r#"{"accion":"finalizar","respuesta":"ANCLA-ANTERIOR"}"#.into())
        })
    }
}

#[tokio::test]
async fn worker_utiliza_la_herramienta_para_un_punto_historico() -> Result<()> {
    let mut r = Rama::nueva()?;
    r.dato(&r.sesion, "deposito", 100, Some("ANCLA-ANTERIOR"))?;
    r.dato(&r.sesion, "deposito", 200, Some("ANCLA-ACTUAL"))?;
    let t = r.db.encolar(
        &r.sesion,
        "Código de acceso del depósito a 1970-01-01T00:01:50Z",
        4,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let w = Trabajador::nuevo(
        Arc::new(MotorTemporal),
        Politica::nueva(None, 100)?,
        Duration::from_secs(3),
    )?;
    let paso1 = w.procesar_uno(&mut r.db).await?.unwrap();
    assert_eq!(paso1.paso, 1);
    let eventos = r.db.recientes_tarea(&t.id, "herramienta", 1)?;
    let e: serde_json::Value = serde_json::from_str(&eventos[0].contenido)?;
    assert_eq!(e["nombre"], "consultar_hecho");
    let salida: serde_json::Value = serde_json::from_str(e["salida"].as_str().unwrap())?;
    assert_eq!(salida["hecho"]["valor"], "ANCLA-ANTERIOR");
    let paso2 = w.procesar_uno(&mut r.db).await?.unwrap();
    assert_eq!(paso2.resultado.as_deref(), Some("ANCLA-ANTERIOR"));
    Ok(())
}

#[test]
fn banco_temporal_mide_cambios_tardios_y_retiros_en_48_series() -> Result<()> {
    let r = Rama::nueva()?;
    let mut casos = Vec::new();
    for i in 0..48 {
        let clave = format!("deposito-{i}");
        let conocido = r.dato(&r.sesion, &clave, 100, Some("base"))?;
        let nuevo = r.dato(&r.sesion, &clave, 300, Some("presente"))?;
        let interpolado = r.dato(&r.sesion, &clave, 200, Some("intermedio"))?;
        let retiro = r.dato(&r.sesion, &clave, 400, None)?;
        casos.push((
            clave,
            [
                conocido.publicacion,
                nuevo.publicacion,
                interpolado.publicacion,
                retiro.publicacion,
            ],
        ));
    }
    let mut total = 0;
    for (clave, [base, nuevo, intermedio, retiro]) in casos {
        for (vigente, corte, esperado) in [
            (99, i64::MAX, None),
            (250, nuevo, Some(base)),
            (250, i64::MAX, Some(intermedio)),
            (350, i64::MAX, Some(nuevo)),
            (400, i64::MAX, Some(retiro)),
        ] {
            let c = temporal::consultar(
                &r.db,
                &r.sesion,
                &clave,
                vigente,
                Conocimiento {
                    hasta_evento: Some(corte),
                    conocido_en: None,
                },
            )?;
            assert_eq!(c.hecho.map(|h| h.publicacion), esperado);
            total += 1;
        }
    }
    assert_eq!(total, 240);
    Ok(())
}
