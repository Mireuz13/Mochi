//! Turnos del servidor interactivo (auditoría 2026-12-12): reserva, plazo, confirmaciones sin nadie
//! escuchando, cancelación y recuperación del resultado. Cada prueba reproduce una falla real.
use anyhow::Result;
use harness_vivo::{
    contexto::Politica,
    mcp::RegistroMcp,
    motor::{ConversacionNativa, FabricaMotores, Futuro, Motor, RespuestaAcotada, Solicitud},
    oop::CapacidadesMotor,
    persistencia::Almacen,
    servidor::{EstadoServidor, router},
    tipos::{MotorConfig, ahora},
    trabajador::Trabajador,
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

type Guion = Arc<dyn Fn(usize) -> (Duration, Value) + Send + Sync>;

#[derive(Clone)]
struct MotorGuion {
    guion: Guion,
    llamadas: Arc<AtomicUsize>,
}

impl MotorGuion {
    fn nuevo(f: impl Fn(usize) -> (Duration, Value) + Send + Sync + 'static) -> Self {
        Self {
            guion: Arc::new(f),
            llamadas: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Motor for MotorGuion {
    fn capacidades(&self) -> CapacidadesMotor {
        CapacidadesMotor {
            herramientas_nativas: true,
            ventana_tokens: Some(32_768),
            ..Default::default()
        }
    }
    fn responder<'a>(&'a self, _s: Solicitud<'a>) -> Futuro<'a, String> {
        Box::pin(async move {
            let (espera, v) = (self.guion)(self.llamadas.fetch_add(1, Ordering::SeqCst));
            tokio::time::sleep(espera).await;
            Ok(v.to_string())
        })
    }
    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        _salida: Option<u32>,
        _nativa: &'a ConversacionNativa,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move { Ok(RespuestaAcotada::from(self.responder(s).await?)) })
    }
}

impl FabricaMotores for MotorGuion {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

struct Banco {
    _dir: tempfile::TempDir,
    proy: PathBuf,
    db: PathBuf,
    base: String,
    token: String,
    http: reqwest::Client,
}

impl Banco {
    async fn nuevo(motor: MotorGuion) -> Result<Self> {
        Self::en(tempfile::tempdir()?, motor).await
    }

    /// Con el proyecto dentro de home, que es lo que exige el aislamiento para ejecutar `bash`.
    async fn con_bash(motor: MotorGuion) -> Result<Self> {
        Self::en(tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR"))?, motor).await
    }

    async fn en(dir: tempfile::TempDir, motor: MotorGuion) -> Result<Self> {
        let proy = dir.path().join("proyecto");
        std::fs::create_dir_all(&proy)?;
        let db = dir.path().join("estado.sqlite");
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let puerto = oyente.local_addr()?.port();
        let estado =
            EstadoServidor::nuevo(db.clone(), proy.clone(), Arc::new(RegistroMcp::vacio()))
                .con_puerto(puerto)
                .con_motores(Arc::new(motor));
        let token = estado.token().to_owned();
        tokio::spawn(async move {
            let _ = axum::serve(oyente, router(estado)).await;
        });
        Ok(Self {
            _dir: dir,
            proy,
            db,
            base: format!("http://127.0.0.1:{puerto}/api"),
            token,
            http: reqwest::Client::new(),
        })
    }

    async fn post(&self, ruta: &str, cuerpo: Value) -> Result<Value> {
        Ok(self
            .http
            .post(format!("{}{ruta}", self.base))
            .bearer_auth(&self.token)
            .json(&cuerpo)
            .send()
            .await?
            .json()
            .await?)
    }

    async fn get(&self, ruta: &str) -> Result<Value> {
        Ok(self
            .http
            .get(format!("{}{ruta}", self.base))
            .bearer_auth(&self.token)
            .send()
            .await?
            .json()
            .await?)
    }

    fn mensaje(&self, modo: &str, plazo: u64) -> Value {
        json!({"mensaje": "haz la tarea", "cwd": self.proy, "motor_url": "http://127.0.0.1:1/v1",
               "modelo": "guion", "modo": modo, "pasos": 40, "plazo_segundos": plazo})
    }
}

fn escribe_y_cierra(n: usize) -> (Duration, Value) {
    let v = if n == 0 {
        json!({"accion": "herramienta", "nombre": "escribir_archivo", "argumentos": {"ruta": "salida.txt", "contenido": "hola\n"}})
    } else {
        json!({"accion": "finalizar", "respuesta": "listo"})
    };
    (Duration::ZERO, v)
}

/// Sin cliente SSE la aprobación no puede llegar: debe negarse en segundos, no en 300 s.
#[tokio::test(flavor = "multi_thread")]
async fn sin_nadie_escuchando_la_confirmacion_se_niega_rapido_y_no_ejecuta() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(escribe_y_cierra)).await?;
    let t0 = Instant::now();
    let r = tokio::time::timeout(
        Duration::from_secs(25),
        b.post("/sesiones/ui-sola/mensajes", b.mensaje("preguntar", 120)),
    )
    .await??;
    assert!(t0.elapsed() < Duration::from_secs(20), "{:?}", t0.elapsed());
    assert_eq!(r["turno"]["errores_herramienta"], 1, "{r}");
    assert!(
        !b.proy.join("salida.txt").exists(),
        "no se debe ejecutar sin permiso"
    );
    let db = Almacen::abrir(&b.db)?;
    let id = r["turno"]["tarea_id"].as_str().unwrap();
    let fallo = &db.recientes_tarea(id, "fallo_herramienta", 1)?[0].contenido;
    assert!(fallo.contains("no hay nadie conectado"), "{fallo}");
    Ok(())
}

/// Con alguien escuchando se espera lo que haga falta, y aprobar ejecuta la herramienta.
#[tokio::test(flavor = "multi_thread")]
async fn con_alguien_escuchando_espera_mas_que_la_gracia_y_ejecuta_al_aprobar() -> Result<()> {
    let b = Arc::new(Banco::nuevo(MotorGuion::nuevo(escribe_y_cierra)).await?);
    let mut sse = b
        .http
        .get(format!(
            "{}/sesiones/ui-acomp/eventos?desde_ahora=1",
            b.base
        ))
        .bearer_auth(&b.token)
        .send()
        .await?;
    let b2 = Arc::clone(&b);
    let turno = tokio::spawn(async move {
        b2.post("/sesiones/ui-acomp/mensajes", b2.mensaje("preguntar", 120))
            .await
    });
    let mut visto = String::new();
    while !visto.contains("CONFIRMATION_REQUIRED") {
        let c = tokio::time::timeout(Duration::from_secs(10), sse.chunk()).await??;
        visto.push_str(&String::from_utf8_lossy(&c.expect("el SSE se cerró")));
    }
    tokio::time::sleep(Duration::from_secs(7)).await; // más que la gracia sin oyentes
    let p = b.get("/confirmaciones?sesion=ui-acomp").await?;
    let id = p["pendientes"][0]["id"]
        .as_str()
        .expect("sigue pendiente")
        .to_owned();
    b.post(&format!("/confirmaciones/{id}"), json!({"aprobar": true}))
        .await?;
    let r = turno.await??;
    let db = Almacen::abrir(&b.db)?;
    let fallos = db.recientes_tarea(
        r["turno"]["tarea_id"].as_str().unwrap(),
        "fallo_herramienta",
        1,
    )?;
    assert!(fallos.is_empty(), "{fallos:?}");
    assert!(b.proy.join("salida.txt").exists());
    Ok(())
}

/// En una carpeta privada, que es lo normal, la última revisión es de la persona: la respuesta dice qué archivos mirar.
#[tokio::test(flavor = "multi_thread")]
async fn en_privado_la_respuesta_dice_que_archivos_revisar() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(escribe_y_cierra)).await?;
    let r = b
        .post("/sesiones/ui-privado/mensajes", b.mensaje("auto", 120))
        .await?;
    let nota = r["turno"]["nota"].as_str().unwrap_or_default();
    assert!(
        nota.contains("Te toca revisar** (modo privado)") && nota.contains("`salida.txt`"),
        "{r}"
    );
    // Es del harness: en la respuesta del modelo no aparece.
    assert_eq!(r["turno"]["resultado"], "listo");

    // Elegir «normal» en una conversación que ya tenía un pedido privado no la saca del equipo.
    let b = Banco::nuevo(MotorGuion::nuevo(|n| escribe_y_cierra(n % 2))).await?;
    let mut privado = b.mensaje("auto", 120);
    privado["privado"] = json!(true);
    b.post("/sesiones/ui-mixta/mensajes", privado).await?;
    let mut normal = b.mensaje("auto", 120);
    normal["privado"] = json!(false);
    let r = b.post("/sesiones/ui-mixta/mensajes", normal).await?;
    assert!(
        r["turno"]["nota"]
            .as_str()
            .unwrap_or_default()
            .contains("Te toca revisar** (conversación privada)"),
        "{r}"
    );
    Ok(())
}

/// Un paso más largo que la vigencia con que se reclamó no pierde la tarea (3 de 3 el 2026-12-11).
#[tokio::test]
async fn un_paso_mas_largo_que_su_reserva_inicial_no_pierde_la_tarea() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let proy = dir.path().join("proyecto");
    std::fs::create_dir(&proy)?;
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    db.crear_raiz("raiz", &proy, MotorConfig::Demo, 8192, true, false)?;
    let s = db.crear_sesion("raiz", None)?;
    let t = db.encolar(&s.id, "tarea", 10, 1, ahora(), ahora() + 600)?;
    let motor = MotorGuion::nuevo(|_| {
        (
            Duration::from_millis(2500),
            json!({"accion": "finalizar", "respuesta": "listo"}),
        )
    });
    let w = Trabajador::nuevo(
        Arc::new(motor),
        Politica::nueva(None, 100)?,
        Duration::from_secs(30),
    )?;
    let r = db.reclamar_tarea(&t.id, ahora(), 1)?.expect("reclamar");
    let fin = w.procesar_reserva(&mut db, &r).await?;
    assert_eq!(fin.estado, "completa", "{fin:?}");
    Ok(())
}

/// Al acabarse el plazo la tarea queda `fallida` y lo dice; antes decía «cancelada», sin resultado.
#[tokio::test(flavor = "multi_thread")]
async fn acabarse_el_plazo_no_se_informa_como_cancelacion_del_usuario() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(|n| {
        (
            Duration::from_millis(700),
            json!({"accion": "continuar", "hito": format!("avance {n}"), "esperar_segundos": 0}),
        )
    }))
    .await?;
    let r = b
        .post("/sesiones/ui-plazo/mensajes", b.mensaje("auto", 8))
        .await?;
    assert_eq!(r["turno"]["estado"], "fallida", "{r}");
    let texto = r["turno"]["resultado"].as_str().unwrap_or_default();
    assert!(texto.contains("plazo"), "{r}");
    Ok(())
}

/// Cancelar corta la generación en curso en vez de esperar a que termine el paso.
#[tokio::test(flavor = "multi_thread")]
async fn cancelar_corta_una_generacion_larga() -> Result<()> {
    let b = Arc::new(
        Banco::nuevo(MotorGuion::nuevo(|_| {
            (
                Duration::from_secs(40),
                json!({"accion": "finalizar", "respuesta": "tarde"}),
            )
        }))
        .await?,
    );
    let b2 = Arc::clone(&b);
    let turno = tokio::spawn(async move {
        b2.post("/sesiones/ui-canc/mensajes", b2.mensaje("auto", 120))
            .await
    });
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let t0 = Instant::now();
    let c = b.post("/sesiones/ui-canc/cancelar", json!({})).await?;
    assert_eq!(c["ok"], true, "{c}");
    let r = tokio::time::timeout(Duration::from_secs(10), turno).await???;
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert_eq!(r["turno"]["estado"], "cancelada", "{r}");
    Ok(())
}

/// También mientras alguien revisa el trabajo, que es otra llamada al modelo y puede tardar minutos.
#[tokio::test(flavor = "multi_thread")]
async fn cancelar_corta_la_revision_del_final() -> Result<()> {
    let b = Arc::new(
        Banco::nuevo(MotorGuion::nuevo(|n| {
            if n < 2 {
                escribe_y_cierra(n)
            } else {
                (Duration::from_secs(40), json!("SIN FALLAS"))
            }
        }))
        .await?,
    );
    let b2 = Arc::clone(&b);
    let turno = tokio::spawn(async move {
        b2.post("/sesiones/ui-revisa/mensajes", b2.mensaje("auto", 120))
            .await
    });
    tokio::time::sleep(Duration::from_millis(2500)).await;
    let t0 = Instant::now();
    let c = b.post("/sesiones/ui-revisa/cancelar", json!({})).await?;
    assert_eq!(c["ok"], true, "{c}");
    let r = tokio::time::timeout(Duration::from_secs(10), turno).await???;
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert_eq!(r["turno"]["estado"], "cancelada", "{r}");
    assert!(b.proy.join("salida.txt").exists());
    Ok(())
}

/// Si el proceso murió a mitad de un paso, cancelar resuelve la fila de inmediato y la sesión queda
/// libre; y el barrido cierra solo las que nadie canceló.
#[tokio::test(flavor = "multi_thread")]
async fn las_reservas_de_un_proceso_muerto_se_cierran_sin_mandar_otro_mensaje() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(|_| {
        (
            Duration::ZERO,
            json!({"accion": "finalizar", "respuesta": "ok"}),
        )
    }))
    .await?;
    let mut db = Almacen::abrir(&b.db)?;
    for s in ["ui-muerta", "ui-muerta2"] {
        db.asegurar_sesion_interactiva(s, &b.proy, &MotorConfig::Demo)?;
        let t = db.encolar(s, "tarea", 10, 1, ahora(), ahora() + 600)?;
        db.reclamar_tarea(&t.id, ahora(), 1)?;
    }
    tokio::time::sleep(Duration::from_millis(2100)).await;
    let c = b.post("/sesiones/ui-muerta/cancelar", json!({})).await?;
    assert_eq!(c["estado"], "cancelada", "{c}");
    db.barrer_vencidas(ahora())?;
    let v = b.get("/sesiones/ui-muerta2/tarea").await?;
    assert_eq!(v["turno"]["estado"], "fallida", "{v}");
    assert!(
        v["turno"]["resultado"]
            .as_str()
            .unwrap()
            .contains("interrumpió"),
        "{v}"
    );
    Ok(())
}

/// Si el servicio se reinicia en medio de un turno, la conversación queda libre al arrancar: no hay que esperar a que venza la reserva.
#[tokio::test(flavor = "multi_thread")]
async fn al_arrancar_se_cierran_los_turnos_que_dejo_el_proceso_anterior() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (ruta, proy) = (
        dir.path().join("estado.sqlite"),
        dir.path().join("proyecto"),
    );
    std::fs::create_dir(&proy)?;
    let mut db = Almacen::abrir(&ruta)?;
    db.asegurar_sesion_interactiva("ui-corte", &proy, &MotorConfig::Demo)?;
    let t = db.encolar("ui-corte", "tarea", 10, 1, ahora(), ahora() + 3600)?;
    db.reclamar_tarea(&t.id, ahora(), 900)?.expect("reclamar");
    // Y otra que estaba en cola, esperando a que volviera el motor.
    db.asegurar_sesion_interactiva("ui-espera", &proy, &MotorConfig::Demo)?;
    let espera = db.encolar("ui-espera", "tarea", 10, 1, ahora() + 60, ahora() + 3600)?;
    let estado = EstadoServidor::nuevo(ruta, proy, Arc::new(RegistroMcp::vacio()));
    let servidor = tokio::spawn(harness_vivo::servidor::servir(
        "127.0.0.1:0",
        Some(dir.path().join("token")),
        estado,
    ));
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if db.tarea(&t.id)?.estado == "fallida" {
            break;
        }
    }
    servidor.abort();
    for id in [t.id, espera.id] {
        let t = db.tarea(&id)?;
        assert_eq!(t.estado, "fallida", "{t:?}");
        assert!(t.resultado.unwrap_or_default().contains("interrumpió"));
    }
    Ok(())
}

/// El resultado sigue disponible después de que el cliente perdió la respuesta del POST.
#[tokio::test(flavor = "multi_thread")]
async fn el_resultado_se_recupera_aunque_el_cliente_se_desconecte() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(|_| {
        (
            Duration::from_secs(2),
            json!({"accion": "finalizar", "respuesta": "resultado valioso"}),
        )
    }))
    .await?;
    let corto = b
        .http
        .post(format!("{}/sesiones/ui-cae/mensajes", b.base))
        .bearer_auth(&b.token)
        .timeout(Duration::from_millis(800))
        .json(&b.mensaje("auto", 60))
        .send()
        .await;
    assert!(corto.is_err(), "el cliente debía rendirse");
    let v = b.get("/sesiones/ui-cae/tarea").await?;
    assert_eq!(v["turno"]["terminada"], false, "{v}");
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let v = b.get("/sesiones/ui-cae/tarea").await?;
        if v["turno"]["terminada"] == true {
            assert_eq!(v["turno"]["resultado"], "resultado valioso", "{v}");
            return Ok(());
        }
    }
    panic!("la tarea no terminó");
}

/// Cancelar mata el comando en curso; antes había que esperar a que terminara (hasta 120 s).
#[tokio::test(flavor = "multi_thread")]
async fn cancelar_corta_un_comando_largo_y_mata_sus_procesos() -> Result<()> {
    if !harness_vivo::aislamiento::estado().0 {
        eprintln!("sin bubblewrap: se omite");
        return Ok(());
    }
    let b = Arc::new(
        Banco::con_bash(MotorGuion::nuevo(|_| {
            (
                Duration::ZERO,
                json!({"accion": "herramienta", "nombre": "bash",
                       "argumentos": {"comando": "touch empezo; sleep 12; touch termino"}}),
            )
        }))
        .await?,
    );
    let b2 = Arc::clone(&b);
    let turno = tokio::spawn(async move {
        b2.post("/sesiones/ui-bash/mensajes", b2.mensaje("auto", 120))
            .await
    });
    for _ in 0..50 {
        if b.proy.join("empezo").exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    if !b.proy.join("empezo").exists() {
        let db = Almacen::abrir(&b.db)?;
        let id = db
            .ultima_tarea_de_sesion("ui-bash")?
            .map(|t| t.id)
            .unwrap_or_default();
        panic!(
            "el comando no arrancó: {:?}",
            db.recientes_tarea(&id, "fallo_herramienta", 2)?
        );
    }
    let t0 = Instant::now();
    b.post("/sesiones/ui-bash/cancelar", json!({})).await?;
    let r = tokio::time::timeout(Duration::from_secs(8), turno).await???;
    assert!(t0.elapsed() < Duration::from_secs(4), "{:?}", t0.elapsed());
    assert_eq!(r["turno"]["estado"], "cancelada", "{r}");
    tokio::time::sleep(Duration::from_secs(12)).await;
    assert!(
        !b.proy.join("termino").exists(),
        "el proceso siguió vivo tras cancelar"
    );
    Ok(())
}

/// Si el modelo gasta el último paso en otra herramienta, el usuario recibe igual qué quedó hecho.
#[tokio::test(flavor = "multi_thread")]
async fn sin_cierre_del_modelo_el_resultado_dice_que_quedo_hecho() -> Result<()> {
    let b = Banco::nuevo(MotorGuion::nuevo(|n| {
        (
            Duration::ZERO,
            json!({"accion": "herramienta", "nombre": "escribir_archivo",
                   "argumentos": {"ruta": format!("m{n}.py"), "contenido": format!("x = {n}\n")}}),
        )
    }))
    .await?;
    let mut m = b.mensaje("auto", 120);
    m["pasos"] = json!(3);
    let r = b.post("/sesiones/ui-resc/mensajes", m).await?;
    assert_eq!(r["turno"]["estado"], "fallida", "{r}");
    let texto = r["turno"]["resultado"].as_str().unwrap_or_default();
    assert!(
        texto.starts_with("Se acabaron los pasos (3 de 3)."),
        "{texto}"
    );
    assert!(
        texto.contains("`m0.py`") && texto.contains("`m2.py`"),
        "{texto}"
    );
    assert!(texto.contains("sin comprobar"), "{texto}");
    Ok(())
}

/// Motor HTTP real de prueba: las primeras `caidas` peticiones a `/chat/completions` contestan 503 (cargando).
async fn motor_que_carga(caidas: usize) -> Result<String> {
    use axum::{Json, Router, http::StatusCode, routing::post};
    let n = Arc::new(AtomicUsize::new(0));
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let n = Arc::clone(&n);
            async move {
                if n.fetch_add(1, Ordering::SeqCst) < caidas {
                    return (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"error": "cargando"})),
                    );
                }
                let accion = json!({"accion": "finalizar", "respuesta": "motor listo"}).to_string();
                (
                    StatusCode::OK,
                    Json(
                        json!({"choices": [{"message": {"role": "assistant", "content": accion},
                                             "finish_reason": "stop"}]}),
                    ),
                )
            }
        }),
    );
    let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}/v1", oyente.local_addr()?);
    tokio::spawn(async move {
        let _ = axum::serve(oyente, app).await;
    });
    Ok(url)
}

async fn turno_con_motor(url: &str, tope_s: i64) -> Result<(harness_vivo::tipos::Tarea, usize)> {
    let dir = tempfile::tempdir()?;
    let proy = dir.path().join("proyecto");
    std::fs::create_dir(&proy)?;
    let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
    let motor = harness_vivo::motor::leer_motor(
        &json!({"tipo": "local", "url": url, "modelo": "prueba"}).to_string(),
    )?;
    db.crear_raiz("raiz", &proy, motor, 8192, true, false)?;
    let s = db.crear_sesion("raiz", None)?;
    let t = db.encolar(&s.id, "tarea", 5, 1, ahora(), ahora() + 120)?;
    let w = Trabajador::nuevo(
        Arc::new(harness_vivo::motor::Motores),
        Politica::nueva(None, 100)?,
        Duration::from_secs(20),
    )?
    .con_espera_motor(Arc::new(harness_vivo::motor::EsperaCarga {
        cada_s: 1,
        tope_s,
    }));
    let t0 = Instant::now();
    loop {
        w.procesar_uno(&mut db).await?;
        let x = db.tarea(&t.id)?;
        if matches!(x.estado.as_str(), "completa" | "fallida") {
            let avisos = db.recientes_tarea(&t.id, "motor_no_disponible", 50)?.len();
            return Ok((x, avisos));
        }
        assert!(t0.elapsed() < Duration::from_secs(40), "no terminó: {x:?}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Un motor que tarda en cargar no mata la tarea: 4 respuestas 503 superan de sobra el único reintento.
#[tokio::test(flavor = "multi_thread")]
async fn se_espera_a_que_el_motor_termine_de_cargar_sin_gastar_reintentos() -> Result<()> {
    let (t, avisos) = turno_con_motor(&motor_que_carga(4).await?, 30).await?;
    assert_eq!(t.estado, "completa", "{t:?}");
    assert_eq!(t.resultado.as_deref(), Some("motor listo"));
    assert_eq!(avisos, 1, "una espera se anota una sola vez");
    Ok(())
}

/// Un motor que no vuelve sí termina en fallo, y con su motivo: la espera tiene tope.
#[tokio::test(flavor = "multi_thread")]
async fn un_motor_muerto_termina_en_fallo_al_llegar_al_tope() -> Result<()> {
    let (t, avisos) = turno_con_motor("http://127.0.0.1:1/v1", 3).await?;
    assert_eq!(t.estado, "fallida", "{t:?}");
    let dice = t.resultado.as_deref().unwrap_or_default();
    assert!(
        dice.starts_with("El motor no respondió.") && dice.contains("error sending request"),
        "{t:?}"
    );
    assert_eq!(
        avisos, 1,
        "el tope se espera una sola vez, no una por reintento"
    );
    Ok(())
}
