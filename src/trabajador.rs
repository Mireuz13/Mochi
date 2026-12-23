use crate::{
    aislamiento::{self, TmpTarea},
    herramientas,
};
use crate::{
    aprendizaje::SelloGguf,
    cierre::{AtribucionFuente, CitaInvalida, ObservadorFuentes, clave_fuente_anonima},
    contexto::{self, Politica},
    guardias::{CadenaCierre, CadenaGuardias, ContextoCierre, ContextoGuardia},
    interactivo::{CatalogoHerramientas, ListaTareas},
    memoria::{
        DEFAULT_TOP_K_CONOCIMIENTO, FiltroFuente, MAX_TOP_K_CONOCIMIENTO, PasajeVisto,
        RegistroFuentesSesion, Reranker, RerankerOnnx, TipoFuente, lectura,
    },
    motor::{FabricaMotores, Solicitud, capacidades_de_config, parsear},
    orquestador::{
        ClasificadorTriaje, ControladorLatenteRol, DespachadorDepartamentos, FuenteCatalogoLocal,
        ObservadorNulo, ObservadorOrquestacion, PlanificadorEnsayo, RegistroEspecialistas,
        ResultadoOrquestacion, RolModeloPrincipal, TriajePeticion,
    },
    persistencia::Almacen,
    persistencia::Reserva,
    proceso::{Cortado, proceso, proceso_vigilado},
    progreso::Progreso,
    temporal::{self, Conocimiento},
    tipos::*,
};
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::{Arc, LazyLock},
    time::Duration,
};
use tokio::{process::Command, time::timeout};

/// Cuánto se espera como mucho a que una persona responda una confirmación.
const ESPERA_CONFIRMACION: Duration = Duration::from_secs(300);
/// Sin ningún cliente SSE en la sesión durante este tiempo, la confirmación se da por imposible.
const GRACIA_SIN_OYENTES: Duration = Duration::from_secs(5);

pub struct Trabajador {
    fabrica: Arc<dyn FabricaMotores>,
    politica: Politica,
    plazo: Duration,
    sello_de_evaluacion: Option<SelloGguf>,
    guardias: CadenaGuardias,
    compuertas: CadenaCierre,
    triaje: Option<Arc<TriajePeticion>>,
    especialistas: Option<Arc<RegistroEspecialistas>>,
    observador_orquestacion: Option<Arc<dyn ObservadorOrquestacion>>,
    tareas_sesion: Option<Arc<ListaTareas>>,
    catalogo_orquestacion: Option<Arc<CatalogoHerramientas>>,
    reranker: Option<Arc<dyn Reranker>>,
    registro_fuentes: Option<Arc<RegistroFuentesSesion>>,
    observador_fuentes: Option<Arc<dyn ObservadorFuentes>>,
    espera_motor: Arc<dyn crate::motor::PoliticaEsperaMotor>,
    /// Guardia anti-recursión: cuando `true`, este `Trabajador` corre dentro de un
    /// [`crate::oop::LaboratorioEfimero`] y no puede abrir laboratorios anidados.
    en_laboratorio: bool,
    /// Catálogo interactivo/MCP opcional (solo en modo servidor interactivo; `None` en CLI/benchmarks).
    catalogo_interactivo: Option<Arc<CatalogoHerramientas>>,
    /// Habilita `ensayar_en_laboratorio` solo para el turno actual (sin encender el flag global).
    permitir_laboratorio: bool,
    /// Seguridad interactiva opcional (clasificador de efectos + confirmaciones + bus SSE AG-UI).
    clasificador_efectos: Option<Arc<dyn crate::interactivo::ClasificadorEfecto>>,
    confirmaciones: Option<Arc<crate::interactivo::RegistroConfirmaciones>>,
    bus_ag_ui: Option<crate::servidor::BusEventos>,
    modo_permisos: Option<String>,
}

impl Trabajador {
    pub fn nuevo(
        fabrica: Arc<dyn FabricaMotores>,
        politica: Politica,
        plazo: Duration,
    ) -> Result<Self> {
        ensure!(
            (1..=3600).contains(&plazo.as_secs()),
            "el plazo por turno debe ser de 1 a 3600 s"
        );
        let revision = Arc::new(crate::revision::CompuertaRevision::nueva(fabrica.clone()));
        Ok(Self {
            fabrica,
            politica,
            plazo,
            sello_de_evaluacion: None,
            guardias: CadenaGuardias::estandar(),
            compuertas: CadenaCierre::estandar().agregar(revision),
            triaje: None,
            especialistas: None,
            observador_orquestacion: None,
            tareas_sesion: None,
            catalogo_orquestacion: None,
            reranker: None,
            registro_fuentes: None,
            observador_fuentes: None,
            espera_motor: Arc::new(crate::motor::EsperaCarga::default()),
            en_laboratorio: false,
            catalogo_interactivo: None,
            permitir_laboratorio: false,
            clasificador_efectos: None,
            confirmaciones: None,
            bus_ag_ui: None,
            modo_permisos: None,
        })
    }

    pub fn en_laboratorio(mut self, activo: bool) -> Self {
        self.en_laboratorio = activo;
        self
    }

    pub fn con_catalogo_interactivo(mut self, catalogo: Arc<CatalogoHerramientas>) -> Self {
        self.politica = self
            .politica
            .con_catalogo_interactivo(Arc::clone(&catalogo));
        self.catalogo_interactivo = Some(catalogo);
        self
    }

    pub fn con_laboratorio(mut self, activo: bool) -> Self {
        self.politica = self.politica.con_laboratorio(activo);
        self.permitir_laboratorio = activo;
        self
    }

    pub fn con_esfuerzo(mut self, esfuerzo: Option<&str>) -> Self {
        self.politica = self.politica.con_esfuerzo(esfuerzo);
        self
    }

    pub fn con_seguridad_interactiva(
        mut self,
        clasificador: Arc<dyn crate::interactivo::ClasificadorEfecto>,
        confirmaciones: Arc<crate::interactivo::RegistroConfirmaciones>,
        bus: crate::servidor::BusEventos,
        modo: Option<String>,
    ) -> Self {
        self.clasificador_efectos = Some(clasificador);
        self.confirmaciones = Some(confirmaciones);
        self.bus_ag_ui = Some(bus);
        self.modo_permisos = modo
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty());
        self
    }

    /// Motivo para no ejecutar la herramienta (veto, rechazo o nadie que apruebe) y cuánto se esperó
    /// a una persona: esa espera no se le descuenta al paso y la reserva se renueva para cubrirla.
    async fn verificar_seguridad_interactiva(
        &self,
        db: &Almacen,
        r: &Reserva,
        nombre: &str,
        argumentos: &Value,
        restante: Duration,
    ) -> (Option<anyhow::Error>, Duration) {
        let inicio = tokio::time::Instant::now();
        let mut espero = false;
        let error = self
            .pedir_autorizacion(db, r, nombre, argumentos, restante, &mut espero)
            .await;
        let espera = if espero {
            inicio.elapsed()
        } else {
            Duration::ZERO
        };
        (error, espera)
    }

    async fn pedir_autorizacion(
        &self,
        db: &Almacen,
        r: &Reserva,
        nombre: &str,
        argumentos: &Value,
        restante: Duration,
        espero: &mut bool,
    ) -> Option<anyhow::Error> {
        use crate::interactivo::{EstadoConfirmacion, NivelEfecto};
        use crate::servidor::EventoAgUi;
        let sesion = r.tarea.sesion.as_str();

        let clasificador = self.clasificador_efectos.as_ref()?;
        let mut args_clasif = if argumentos.is_object() {
            argumentos.clone()
        } else {
            json!({})
        };
        if let Some(obj) = args_clasif.as_object_mut() {
            obj.remove("__solo_lectura");
            if let Some(cat) = &self.catalogo_interactivo
                && let Some(solo) = cat.es_solo_lectura(nombre)
            {
                obj.insert("__solo_lectura".to_owned(), json!(solo));
            }
        }
        let nivel = clasificador.clasificar(nombre, &args_clasif);
        let modo = self.modo_permisos.as_deref().unwrap_or("");
        let mut confirmacion = match nivel {
            NivelEfecto::Vetado { motivo } => {
                return Some(anyhow::anyhow!("acción vetada por seguridad: {motivo}"));
            }
            NivelEfecto::RequiereConfirmacion { motivo, riesgo } => Some((motivo, riesgo)),
            NivelEfecto::Seguro => None,
        };
        if modo == "auto" {
            // En modo `auto` no pregunta confirmaciones (decisión del owner); solo los vetos duros bloquean.
            return None;
        }
        if confirmacion.is_none() {
            let es_proceso_mutante = nombre == "procesos"
                && !matches!(
                    args_clasif.get("accion").and_then(Value::as_str),
                    Some("listar" | "salida")
                );
            if modo == "preguntar"
                && (matches!(nombre, "escribir_archivo" | "editar_archivo" | "bash")
                    || es_proceso_mutante)
            {
                confirmacion = Some((
                    format!("modo preguntar: confirmar ejecución de '{nombre}'"),
                    "medio".to_owned(),
                ));
            } else if modo == "ediciones" && (nombre == "bash" || es_proceso_mutante) {
                confirmacion = Some((
                    format!("modo ediciones: confirmar ejecución de '{nombre}'"),
                    "medio".to_owned(),
                ));
            }
        }
        let Some((motivo, riesgo)) = confirmacion else {
            return None;
        };
        let (Some(reg), Some(bus)) = (&self.confirmaciones, &self.bus_ag_ui) else {
            return Some(anyhow::anyhow!(
                "acción '{nombre}' requiere confirmación ({motivo}), pero el registro interactivo no está conectado"
            ));
        };
        let ticket = reg.solicitar(
            sesion,
            nombre,
            argumentos.clone(),
            motivo.clone(),
            riesgo.clone(),
        );
        bus.publicar(
            sesion,
            EventoAgUi::ConfirmationRequired {
                confirmation_id: ticket.id.clone(),
                tool_name: nombre.to_owned(),
                arguments: argumentos.clone(),
                reason: motivo.clone(),
                risk: riesgo,
            },
        );
        // La persona tiene su propio plazo (acotado por el de la tarea), no lo que sobró del paso.
        let plazo_conf = ESPERA_CONFIRMACION.min(Duration::from_secs(
            r.tarea.limite.saturating_sub(ahora()).max(1) as u64,
        ));
        *espero = true;
        if let Err(e) = db.renovar(r, (plazo_conf + restante).as_secs() as i64 + 20) {
            return Some(e);
        }
        let limite = tokio::time::Instant::now() + plazo_conf;
        let mut sin_oyentes = None;
        let mut nadie = false;
        let resuelta = loop {
            let resto = limite.saturating_duration_since(tokio::time::Instant::now());
            if resto.is_zero() {
                break None;
            }
            let tramo = resto.min(Duration::from_millis(500));
            if let Some(res) = reg.esperar_resolucion(&ticket.id, tramo).await {
                break Some(res);
            }
            // Sin nadie escuchando la sesión la aprobación no puede llegar: antes cada intento de
            // una tarea desatendida quemaba ~300 s antes de fallar (2026-12-11, navegador).
            if bus.oyentes(sesion) > 0 {
                sin_oyentes = None;
            } else if sin_oyentes
                .get_or_insert_with(tokio::time::Instant::now)
                .elapsed()
                >= GRACIA_SIN_OYENTES
            {
                nadie = true;
                break None;
            }
        };
        match resuelta {
            Some(res) if res.estado == EstadoConfirmacion::Aprobada => None,
            Some(res) => Some(anyhow::anyhow!(
                "acción '{nombre}' rechazada por el usuario ({}): {}",
                res.id,
                res.comentario
                    .unwrap_or_else(|| "permiso denegado".to_owned())
            )),
            None => {
                let _ = reg.resolver(
                    &ticket.id,
                    false,
                    Some(if nadie {
                        "nadie conectado para aprobar".to_owned()
                    } else {
                        "plazo de confirmación agotado".to_owned()
                    }),
                );
                bus.publicar(
                    sesion,
                    EventoAgUi::ConfirmationResolved {
                        confirmation_id: ticket.id.clone(),
                        approved: false,
                    },
                );
                let porque = if nadie {
                    "no hay nadie conectado a esta sesión para aprobarla".to_owned()
                } else {
                    format!("nadie contestó en {} s", plazo_conf.as_secs())
                };
                Some(anyhow::anyhow!(
                    "acción '{nombre}' denegada: requiere confirmación ({motivo}) y {porque}. No la repitas: sigue con \
                     herramientas que no pidan confirmación, o termina explicando qué faltó aprobar"
                ))
            }
        }
    }

    pub fn con_guardias(mut self, guardias: CadenaGuardias) -> Self {
        self.guardias = guardias;
        self
    }

    pub fn con_compuertas(mut self, compuertas: CadenaCierre) -> Self {
        self.compuertas = compuertas;
        self
    }

    pub fn con_triaje(mut self, triaje: Arc<TriajePeticion>) -> Self {
        self.triaje = Some(triaje);
        self
    }

    pub fn con_especialistas(mut self, especialistas: Arc<RegistroEspecialistas>) -> Self {
        self.especialistas = Some(especialistas);
        self
    }

    pub fn con_observador_orquestacion(
        mut self,
        observador: Arc<dyn ObservadorOrquestacion>,
    ) -> Self {
        self.observador_orquestacion = Some(observador);
        self
    }

    pub fn con_tareas_sesion(mut self, tareas: Arc<ListaTareas>) -> Self {
        self.tareas_sesion = Some(tareas);
        self
    }

    pub fn con_catalogo_orquestacion(mut self, catalogo: Arc<CatalogoHerramientas>) -> Self {
        self.catalogo_orquestacion = Some(catalogo);
        self
    }

    pub fn con_reranker(mut self, reranker: Arc<dyn Reranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    pub fn con_registro_fuentes(mut self, registro: Arc<RegistroFuentesSesion>) -> Self {
        self.registro_fuentes = Some(registro);
        self
    }

    pub fn con_espera_motor(
        mut self,
        politica: Arc<dyn crate::motor::PoliticaEsperaMotor>,
    ) -> Self {
        self.espera_motor = politica;
        self
    }

    pub fn con_observador_fuentes(mut self, observador: Arc<dyn ObservadorFuentes>) -> Self {
        self.observador_fuentes = Some(observador);
        self
    }

    pub(crate) fn con_sello_de_evaluacion(mut self, sello: Option<SelloGguf>) -> Self {
        self.sello_de_evaluacion = sello;
        self
    }

    pub async fn procesar_uno(&self, db: &mut Almacen) -> Result<Option<Tarea>> {
        let reserva = db.reclamar(ahora(), self.plazo.as_secs() as i64 + 20)?;
        let Some(r) = reserva else {
            return Ok(None);
        };
        self.procesar_reserva(db, &r).await.map(Some)
    }

    /// Ejecuta un paso de una tarea ya reservada con la misma vigencia que `procesar_uno`.
    pub async fn procesar_reserva(&self, db: &mut Almacen, r: &Reserva) -> Result<Tarea> {
        let (tarea, _) = self.procesar_reserva_con_orquestacion(db, r).await?;
        Ok(tarea)
    }

    /// Ejecuta un paso de una tarea ya reservada sin re-entrar al orquestador (usado por subagentes).
    pub(crate) async fn procesar_reserva_directa(
        &self,
        db: &mut Almacen,
        r: &Reserva,
    ) -> Result<Tarea> {
        self.ejecutar(db, r).await?;
        self.finalizar_post_paso(db, &r.tarea.id).await
    }

    /// Igual que `procesar_reserva`, devolviendo además el resumen de orquestación Fase A cuando
    /// los interruptores experimentales `orquestador_plan`/`departamentos_profundos` intervinieron.
    pub async fn procesar_reserva_con_orquestacion(
        &self,
        db: &mut Almacen,
        r: &Reserva,
    ) -> Result<(Tarea, Option<ResultadoOrquestacion>)> {
        // Fijar el modelo de la tarea ANTES de orquestar o evaluar interruptores de perfil.
        if let Ok(s) = db.sesion(&r.tarea.sesion)
            && let Ok(l) = db.linaje(&s.perfil)
        {
            let motor = l.iter().find_map(|p| p.motor.clone());
            crate::mejoras::fijar_modelo(&crate::experiencia::modelo_de(motor.as_ref()));
        }
        let mut orquestacion = None;
        let mut cerrada_por_orquestador = false;
        let mut controlador_rol: Option<ControladorLatenteRol> = None;

        if let Some((res_orq, ctrl, cerrada)) = self.orquestar_si_aplica(db, r).await? {
            orquestacion = Some(res_orq);
            controlador_rol = ctrl;
            cerrada_por_orquestador = cerrada;
        }

        if !cerrada_por_orquestador {
            if let Some(ctrl) = controlador_rol {
                ctrl.cambiar_rol(RolModeloPrincipal::Redactor);
                let politica = self
                    .politica
                    .clone()
                    .con_controlador_latente(Arc::new(ctrl));
                self.ejecutar_con_politica(db, r, &politica).await?;
            } else {
                self.ejecutar(db, r).await?;
            }
        }
        let t = self.finalizar_post_paso(db, &r.tarea.id).await?;
        Ok((t, orquestacion))
    }

    pub(crate) async fn finalizar_post_paso(
        &self,
        db: &mut Almacen,
        tarea_id: &str,
    ) -> Result<Tarea> {
        let t = db.tarea(tarea_id)?;
        if matches!(t.estado.as_str(), "completa" | "fallida" | "cancelada") {
            if let Some(tmp) = TmpTarea::de(&t.id) {
                tmp.borrar();
            }
            if debe_indexar_al_cierre(self.politica.memoria().activo()) {
                let _ = self.politica.memoria().indexar(db, &t.sesion, 32);
            }
            match crate::experiencia::destilar_cierre(db, &t.id, false) {
                Ok(Some(cierre)) => self.revisar_habilidad(&cierre, &t.id).await,
                Ok(None) => {}
                Err(e) => eprintln!(
                    "harness-vivo: no pude guardar la experiencia de la tarea: {}",
                    cortar(&e.to_string(), 300)
                ),
            }
            // guardia_final: no dejar el proyecto roto por las últimas ediciones (en sandbox bwrap, sin bloquear Tokio).
            match crate::checkpoints::guardia_final_async(db, &t.id).await {
                Ok(Some(r)) if r["guardia_final"] != "pasa" => {
                    eprintln!("harness-vivo: guardia final {}", r)
                }
                Ok(_) => {}
                Err(e) => eprintln!(
                    "harness-vivo: guardia final sin resultado: {}",
                    cortar(&e.to_string(), 300)
                ),
            }
            // Sin cierre del modelo, quien pidió la tarea recibe igual qué quedó hecho (después de la guardia final,
            // que puede haber restaurado una versión anterior).
            if let Err(e) = crate::rescate::aplicar(db, &t.id) {
                eprintln!(
                    "harness-vivo: no pude armar el resumen de cierre: {}",
                    cortar(&e.to_string(), 300)
                );
            }
            // adaptacion_film: JEPA aprende en qué se equivocó con este modelo.
            if let Err(e) = crate::oop::efecto_jepa::medir(db, &t.id) {
                eprintln!("No pude medir los avisos de JEPA: {e:#}");
            }
            if let Err(e) = crate::oop::jepa::aprender_de_tarea(db, &t.id) {
                eprintln!(
                    "harness-vivo: no pude adaptar JEPA al modelo: {}",
                    cortar(&e.to_string(), 300)
                );
            }
            // La caja de conductas aprende de las últimas tareas; sin esto solo se arma a mano con `conductas`.
            if crate::mejoras::activa("conductas_vivas")
                && let Err(e) = crate::oop::conductas::analizar_almacen_y_actualizar_caja(
                    db,
                    crate::oop::conductas::VENTANA_TAREAS_DEFECTO,
                )
            {
                eprintln!(
                    "harness-vivo: no pude rehacer la caja de conductas: {}",
                    cortar(&e.to_string(), 300)
                );
            }
            // Memoria del mundo: medir el efecto de sus avisos (antes de sobrescribir la foto) y guardar la foto.
            if crate::mejoras::activa("mundo_jepa")
                && let Err(e) = db
                    .sesion(&t.sesion)
                    .and_then(|s| db.perfil(&s.perfil))
                    .and_then(|p| {
                        crate::oop::efecto_mundo::medir(db, &t.id, &p.proyecto)?;
                        crate::oop::mundo::guardar_al_cerrar(db, &t, &p.proyecto)
                    })
            {
                eprintln!(
                    "harness-vivo: no pude guardar la memoria del mundo: {}",
                    cortar(&e.to_string(), 300)
                );
            }
            // Capa media del núcleo: anota las decisiones y reentrena cada 30 fallos o 5 tareas.
            match crate::nucleo::cerrar_tarea(db, &t.id) {
                Ok(Some(informe))
                    if informe
                        .cabezas
                        .iter()
                        .any(|c| c.entrenado.is_some() || c.revertida.is_some()) =>
                {
                    eprintln!(
                        "harness-vivo: núcleo actualizado {}",
                        serde_json::to_string(&informe).unwrap_or_default()
                    )
                }
                Ok(_) => {}
                Err(e) => eprintln!(
                    "harness-vivo: no pude anotar el núcleo: {}",
                    cortar(&e.to_string(), 300)
                ),
            }
        }
        // Se relee: el cierre de rescate pudo completar el resultado.
        db.tarea(tarea_id)
    }

    async fn orquestar_si_aplica(
        &self,
        db: &mut Almacen,
        r: &Reserva,
    ) -> Result<Option<(ResultadoOrquestacion, Option<ControladorLatenteRol>, bool)>> {
        if !crate::mejoras::activa("orquestador_plan") {
            return Ok(None);
        }
        if r.tarea.paso != 0 || r.tarea.pendiente.is_some() {
            return Ok(None);
        }
        let (explicito_plan, _) = TriajePeticion::extraer_comando_plan(&r.tarea.objetivo);
        if self.triaje.is_none() && !explicito_plan {
            return Ok(None);
        }
        let sesion = db.sesion(&r.tarea.sesion)?;
        // Nunca re-orquestar dentro de un subagente derivado.
        if sesion.padre.is_some() {
            return Ok(None);
        }

        let perfil = db.perfil(&sesion.perfil)?;
        let triaje = self
            .triaje
            .clone()
            .unwrap_or_else(|| Arc::new(TriajePeticion::adaptativo()));
        let res_triaje = triaje.clasificar(&r.tarea.objetivo, perfil.proyecto.to_str());
        let obs_nulo = ObservadorNulo;
        let observador: &dyn ObservadorOrquestacion =
            self.observador_orquestacion.as_deref().unwrap_or(&obs_nulo);
        observador.al_triaje(&res_triaje);

        if !res_triaje.es_plan() {
            return Ok(Some((
                ResultadoOrquestacion {
                    triaje: res_triaje,
                    plan: None,
                    ensamblaje: None,
                },
                None,
                false,
            )));
        }

        let motor_cfg = db
            .linaje(&perfil.id)?
            .iter()
            .find_map(|p| p.motor.clone())
            .unwrap_or(MotorConfig::Demo);
        let caps = capacidades_de_config(&motor_cfg);
        let reg = self
            .especialistas
            .clone()
            .unwrap_or_else(|| Arc::new(RegistroEspecialistas::vacio()));
        let fuente = Arc::new(FuenteCatalogoLocal::nueva(
            self.catalogo_orquestacion.clone(),
        ));
        // M4: no escribir SPEC_PLAN.md en disco si el perfil es de solo lectura (`!perfil.bash`), ni cuando nadie pidió
        // `/plan`: quedaba en el proyecto del usuario, incluso en pedidos de solo mirar, y el modelo no lo abrió en
        // ninguna de 58 corridas (2026-12-13).
        let mut planificador = PlanificadorEnsayo::nuevo(Arc::clone(&reg), fuente, caps)
            .con_persistir_spec_plan(perfil.bash && explicito_plan);
        if let Some(t) = &self.tareas_sesion {
            planificador = planificador.con_tareas(Arc::clone(t));
        }
        let objetivo_plan = if res_triaje.consulta_limpia.is_empty() {
            r.tarea.objetivo.as_str()
        } else {
            res_triaje.consulta_limpia.as_str()
        };
        let plan = planificador.planificar(
            &r.tarea.sesion,
            objetivo_plan,
            &perfil.proyecto,
            observador,
        )?;
        let ctrl_rol = planificador.controlador_latente();
        let dept_ids: Vec<&str> = plan
            .subtareas_profundas
            .iter()
            .map(|s| s.departamento.as_str())
            .collect();
        db.registrar_evento_tarea(
            &r.tarea.sesion,
            &r.tarea.id,
            "plan_congelado",
            &json!({
                "rondas": plan.rondas_ejecutadas,
                "spec_plan_bytes": plan.spec_plan_markdown.len(),
                "departamentos": dept_ids,
            })
            .to_string(),
        )?;

        if crate::mejoras::activa("departamentos_profundos") && !plan.subtareas_profundas.is_empty()
        {
            let despachador = DespachadorDepartamentos::nuevo(
                reg,
                Arc::clone(&self.fabrica),
                self.politica.clone(),
                self.plazo,
            )
            .con_compuertas(self.compuertas.clone());
            let ensamblaje = despachador
                .ejecutar_plan(db, &r.tarea, &plan, observador)
                .await?;
            if crate::mejoras::activa("rag_reranker") {
                let _ = crate::cierre::registrar_atribucion_cierre(
                    db,
                    &r.tarea,
                    &ensamblaje.respuesta_final,
                    ensamblaje.aprobado,
                    self.observador_fuentes.as_deref(),
                )?;
            }
            let cerrada = if ensamblaje.aprobado {
                db.cerrar_respuesta(r, &ensamblaje.respuesta_final)?;
                true
            } else if ensamblaje.escalado_usuario {
                let aviso = format!(
                    "[Escalado al usuario] {}\n\n{}",
                    ensamblaje.motivo, ensamblaje.respuesta_final
                );
                db.cerrar_respuesta(r, &aviso)?;
                true
            } else {
                false
            };
            return Ok(Some((
                ResultadoOrquestacion {
                    triaje: res_triaje,
                    plan: Some(plan),
                    ensamblaje: Some(ensamblaje),
                },
                Some(ctrl_rol),
                cerrada,
            )));
        }

        Ok(Some((
            ResultadoOrquestacion {
                triaje: res_triaje,
                plan: Some(plan),
                ensamblaje: None,
            },
            Some(ctrl_rol),
            false,
        )))
    }

    /// El modelo reescribe su habilidad con lo que dejó la tarea (un fallo solo se anota).
    async fn revisar_habilidad(&self, cierre: &crate::experiencia::Cierre, tarea: &str) {
        let Some(config) = &cierre.motor else {
            return;
        };
        let resultado = match self.fabrica.crear(config) {
            Ok(motor) => crate::experiencia::revisar_habilidad(cierre, tarea, &*motor).await,
            Err(e) => Err(e),
        };
        if let Err(e) = resultado {
            eprintln!(
                "harness-vivo: no pude revisar la habilidad: {}",
                cortar(&e.to_string(), 300)
            );
        }
    }

    /// El motor no atendió el paso: si solo está cargando se espera; si no, es un fallo con su reintento.
    fn fallo_de_motor(&self, db: &Almacen, r: &Reserva, e: &anyhow::Error) -> Result<()> {
        let causa = format!("{e:#}");
        if plazo_agotado_en_motor(&causa, ahora(), r.tarea.limite) {
            return db.fallo_explicado(
                r,
                "error_motor",
                &causa,
                &format!(
                    "Se acabó el plazo de la tarea mientras el modelo respondía, en el paso {} de {}. El motor no \
                     falló: el pedido se cortó al llegar al plazo.",
                    r.tarea.paso + 1,
                    r.tarea.max_pasos
                ),
            );
        }
        let dice = match self.espera_motor.esperar(e) {
            Some((cada, tope)) if db.esperar_motor(r, &causa, cada, tope)? => return Ok(()),
            Some(_) => {
                "El motor no respondió. Revisa que PolyStrata esté encendido y con un modelo cargado, y vuelve a enviar el mensaje."
            }
            None => "El motor falló y no pude seguir. Vuelve a enviar el mensaje.",
        };
        db.fallo_explicado(r, "error_motor", &causa, &format!("{dice} ({causa})"))
    }

    async fn ejecutar(&self, db: &Almacen, r: &Reserva) -> Result<()> {
        self.ejecutar_con_politica(db, r, &self.politica).await
    }

    async fn ejecutar_con_politica(
        &self,
        db: &Almacen,
        r: &Reserva,
        politica: &Politica,
    ) -> Result<()> {
        // MVP v3: los interruptores consultan el perfil del modelo de esta tarea.
        if let Ok(s) = db.sesion(&r.tarea.sesion)
            && let Ok(l) = db.linaje(&s.perfil)
        {
            let motor = l.iter().find_map(|p| p.motor.clone());
            crate::mejoras::fijar_modelo(&crate::experiencia::modelo_de(motor.as_ref()));
        }
        let tope = crate::contexto::tope_que_corresponde(db, &r.tarea)?;
        let movida = (tope != r.tarea.max_pasos)
            .then(|| db.mover_tope(r, tope, "avance"))
            .transpose()?;
        let r = movida.as_ref().unwrap_or(r);
        let t = &r.tarea;
        let tiempo = self.plazo.min(Duration::from_secs(
            t.limite.saturating_sub(ahora()).max(1) as u64
        ));
        let inicio = tokio::time::Instant::now();
        // La reserva cubre siempre el paso completo, aunque la orquestación previa la haya gastado o
        // quien la reclamó haya pedido menos vigencia que el plazo del paso.
        db.renovar(r, tiempo.as_secs() as i64 + 20)?;
        let progreso = Progreso::cargar(db, &t.id)?;
        // Lecturas que el modelo pidió juntas: se ejecutan en orden sin volver a llamarlo.
        // K9: en el último paso (`paso_gracia`), nunca gastar el turno final en una lectura en cola:
        // dejar que el modelo sea llamado para producir el cierre/resumen final.
        let en_espera = if crate::contexto::es_ultimo_paso(t) {
            None
        } else {
            siguiente_en_cola(db, &t.id)?
        };
        let mut cola: Vec<Decision> = Vec::new();
        let mut orden_actual: Vec<String> = Vec::new();
        let mut orden_cola: Vec<Vec<String>> = Vec::new();
        let (d, auditoria) = match (&t.pendiente, en_espera) {
            (Some(d), espera) => {
                let d: Decision = serde_json::from_str(d)?;
                // Recuperación tras un corte: si la pendiente era la cabeza de la cola, sigue el resto.
                if let Some((cabeza, resto, ord_cab, ord_resto)) = espera
                    && serde_json::to_value(&cabeza)? == serde_json::to_value(&d)?
                {
                    cola = resto;
                    orden_actual = ord_cab;
                    orden_cola = ord_resto;
                }
                (d, "".into())
            }
            (None, Some((d, resto, ord_cab, ord_resto))) => {
                cola = resto;
                orden_actual = ord_cab;
                orden_cola = ord_resto;
                (d, "".into())
            }
            (None, None) => {
                let mut contexto = contexto::preparar_con_progreso(db, politica, t, &progreso)?;
                contexto.tiempos.contexto_ms = contexto::ms(inicio.elapsed());
                db.anotar_modelo_tarea(&t.id, &contexto.motor.etiqueta_modelo())?;
                let motor = self.fabrica.crear(&contexto.motor)?;
                let tiempo = tiempo.saturating_sub(inicio.elapsed());
                if tiempo.is_zero() {
                    return db.fallo(
                        r,
                        "error_motor",
                        "la preparación de contexto agotó el tiempo del paso",
                    );
                }
                let medicion = tokio::time::Instant::now();
                let preparado = timeout(tiempo, async {
                    if let Some(sello) = contexto
                        .sello_gguf
                        .as_ref()
                        .or(self.sello_de_evaluacion.as_ref())
                    {
                        sello
                            .verificar(motor.as_ref(), tiempo)
                            .await
                            .context("verificación del GGUF")?;
                    }
                    contexto
                        .ajustar_al_motor(motor.as_ref(), tiempo.saturating_sub(medicion.elapsed()))
                        .await
                })
                .await;
                match preparado {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => return self.fallo_de_motor(db, r, &e),
                    Err(_) => {
                        return db.fallo(
                            r,
                            "error_motor",
                            "la comprobación agotó el tiempo del paso",
                        );
                    }
                }
                contexto.tiempos.ajuste_ms = contexto::ms(medicion.elapsed());
                let tiempo = tiempo.saturating_sub(medicion.elapsed());
                if tiempo.is_zero() {
                    return db.fallo(r, "error_motor", "la medición agotó el tiempo del paso");
                }
                // El tope de salida tiene que caber en el plazo del paso a la velocidad medida:
                // si no, el motor se corta por tiempo sin respuesta y el paso se pierde entero.
                // Con el tope ajustado, una respuesta larga termina en `length` y el modelo
                // recibe la guía para escribir por partes.
                if !crate::mejoras::determinista()
                    && let (Some(ajuste), Some(vel)) =
                        (&mut contexto.ajuste_modelo, db.velocidad_salida(&t.id)?)
                {
                    let cabe = tope_por_plazo(vel, tiempo);
                    if cabe < ajuste.max_salida_tokens {
                        ajuste.max_salida_tokens = cabe;
                    }
                }
                // Tras una respuesta cortada, lo que se pide es una acción corta: con el tope entero cada corte seguido
                // gastaba unos 3 minutos (2026-12-16: cuatro cortes y un timeout se comieron 16 minutos de un turno).
                if let Some(ajuste) = &mut contexto.ajuste_modelo
                    && db.cortes_seguidos(&t.id)? > 0
                {
                    let razonar = u32::try_from(contexto.tope_razonamiento.max(0)).unwrap_or(0);
                    ajuste.max_salida_tokens =
                        ajuste.max_salida_tokens.min(TOPE_TRAS_CORTE + razonar);
                }
                let solicitud = Solicitud {
                    prompt: &contexto.prompt,
                    proyecto: &contexto.proyecto,
                    razonamiento: contexto.razonamiento,
                    presupuesto: contexto.presupuesto_razonamiento(),
                    plazo: tiempo,
                };
                let llamada = tokio::time::Instant::now();
                let generar = timeout(tiempo, async {
                    let max_salida = contexto.ajuste_modelo.as_ref().map(|a| a.max_salida_tokens);
                    let r = motor
                        .responder_con_herramientas(
                            solicitud,
                            max_salida,
                            &contexto.conversacion_nativa,
                        )
                        .await?;
                    contexto.aviso_llamada = r.aviso;
                    cola = r.en_cola;
                    orden_actual = r.orden_argumentos;
                    orden_cola = r.orden_argumentos_cola;
                    if let Some(ajuste) = &mut contexto.ajuste_modelo {
                        ajuste.entrada_reportada = r.entrada;
                        ajuste.entrada_cache = r.entrada_cache;
                        ajuste.salida_reportada = r.salida;
                        ajuste.razonamiento_reportado = r.razonamiento;
                    }
                    contexto.razonamiento_paso = r.razonamiento_texto;
                    contexto.texto_asistente = r.texto_asistente;
                    let texto = r.texto;
                    if let Some(sello) = contexto
                        .sello_gguf
                        .as_ref()
                        .or(self.sello_de_evaluacion.as_ref())
                    {
                        sello
                            .verificar(motor.as_ref(), tiempo)
                            .await
                            .context("verificación del GGUF")?;
                    }
                    Ok::<_, anyhow::Error>(texto)
                });
                // Cancelar corta la generación en curso (se suelta la conexión con el motor) en vez de
                // esperar a que termine el paso.
                let respuesta = tokio::select! {
                    biased;
                    x = generar => Some(x),
                    () = esperar_cancelacion(db, &t.id) => None,
                };
                let Some(respuesta) = respuesta else {
                    return db.ceder_a_control(r);
                };
                contexto.tiempos.motor_ms = contexto::ms(llamada.elapsed());
                let d = match respuesta {
                    Ok(Ok(texto)) => match parsear(&texto) {
                        Ok(d) => d,
                        Err(e) => return db.fallo(r, "error_motor", &e.to_string()),
                    },
                    Ok(Err(e)) => return self.fallo_de_motor(db, r, &e),
                    Err(_) => {
                        let msg = if crate::mejoras::determinista() {
                            "La respuesta anterior no terminó dentro del plazo del paso y se perdió. \
                             Si estabas escribiendo un archivo largo, escríbelo por partes con anexar:true."
                                .to_owned()
                        } else {
                            format!(
                                "La respuesta anterior no terminó dentro del plazo de {} s del paso y se perdió. \
                                 Si estabas escribiendo un archivo largo, escríbelo por partes con anexar:true.",
                                tiempo.as_secs()
                            )
                        };
                        return db.fallo(r, "error_motor", &msg);
                    }
                };
                contexto.huella_prompt = {
                    use sha2::{Digest, Sha256};
                    hex::encode(&Sha256::digest(contexto.prompt.as_bytes())[..8])
                };
                (d, serde_json::to_string(&contexto)?)
            }
        };
        // `rescatar_corte`: un escribir_archivo cortado por el tope de salida guarda las líneas completas que alcanzó a
        // escribir y el modelo sigue desde ahí, en vez de mandar todo otra vez.
        let mut nota_corte: Option<String> = None;
        let d = match d {
            Decision::Herramienta { nombre, argumentos }
                if nombre == crate::motor::RESPUESTA_CORTADA
                    && crate::mejoras::activa("rescatar_corte") =>
            {
                match rescate_de_corte(&argumentos) {
                    Some((nuevos, nota)) => {
                        nota_corte = Some(nota);
                        Decision::Herramienta {
                            nombre: "escribir_archivo".into(),
                            argumentos: nuevos,
                        }
                    }
                    None => Decision::Herramienta { nombre, argumentos },
                }
            }
            otra => otra,
        };
        let sesion = db.sesion(&t.sesion)?;
        let perfil = db.perfil(&sesion.perfil)?;
        let extensiones = if perfil.bash {
            db.recursos(&perfil.id, "herramienta")?
        } else {
            Vec::new()
        };
        let extension = if let Decision::Herramienta { nombre, .. } = &d {
            nombre
                .strip_prefix("comando.")
                .and_then(|id| extensiones.iter().find(|r| r.clave == id))
        } else {
            None
        };
        let efecto = extension.is_some()
            || matches!(&d, Decision::Herramienta { nombre, .. }
                if (matches!(nombre.as_str(), "bash" | "editar_archivo" | "escribir_archivo") && perfil.bash)
                    || self.catalogo_interactivo
                        .as_ref()
                        .is_some_and(|c| c.es_solo_lectura(nombre) == Some(false)));
        if !db.preparar(r, &d, efecto, &auditoria)? {
            return Ok(());
        }
        match d {
            Decision::Finalizar { mut respuesta } => {
                if let Err(e) = texto_valido(&respuesta, MAX_SALIDA, "respuesta") {
                    return db.fallo(r, "error_motor", &e.to_string());
                }
                // En el último paso no hay a dónde volver: el cierre con resumen se acepta.
                let ultimo = crate::contexto::es_ultimo_paso(t);
                // ...pero el harness verifica: si el proyecto no compila, la tarea queda fallida (no `completa`) con
                // la verificación adjunta; si compila, el resumen lleva el estado verificado (LedgerPulse abexp-r2
                // cerró diciendo "compila" con 74 errores).
                if ultimo && crate::mejoras::activa("paso_gracia") {
                    let rutas = crate::contexto::sin_compilar(db, &t.id)?.rutas;
                    match compilar_por_el_modelo(db, &perfil, t, &rutas).await {
                        Some(nota) if nota.contains("NO compila") => {
                            let registro = json!({
                                "respuesta": cortar(&respuesta, 2000),
                                "verificacion": cortar(sin_notas_inicio(&nota), 1500),
                                "motivo": "cierre de gracia: el proyecto no compila",
                            });
                            // Paso no final en el último paso: la tarea termina `fallida` por pasos agotados.
                            return db.completar(
                                r,
                                "cierre_gracia_sin_compilar",
                                &registro.to_string(),
                                false,
                                0,
                            );
                        }
                        Some(_) => {
                            respuesta = format!(
                                "[Estado verificado por el harness al cierre: el proyecto compila]\n\n{respuesta}"
                            );
                        }
                        None => {}
                    }
                }
                if !ultimo {
                    let ctx_cierre = ContextoCierre {
                        db,
                        perfil: &perfil,
                        tarea: t,
                        respuesta: &respuesta,
                    };
                    // La revisión vuelve a llamar al modelo: más plazo para la reserva, y se puede cancelar a mitad. El otro paso que
                    // se suma es de las compuertas que van antes, que prueban el programa.
                    db.renovar(
                        r,
                        crate::revisores::PLAZO_TOTAL_S + self.plazo.as_secs() as i64,
                    )?;
                    let evaluadas = tokio::select! {
                        biased;
                        x = self.compuertas.evaluar(&ctx_cierre) => x?,
                        () = esperar_cancelacion(db, &t.id) => return db.ceder_a_control(r),
                    };
                    if let Some(mut rechazo) = evaluadas {
                        texto_para_modelo(&mut rechazo.motivo, &perfil.proyecto);
                        if crate::mejoras::activa("rag_reranker")
                            && let Some(obs) = &self.observador_fuentes
                            && let Some(val) = rechazo.extra.get("citas_invalidas")
                            && let Ok(invalidas) =
                                serde_json::from_value::<Vec<CitaInvalida>>(val.clone())
                        {
                            for inv in invalidas {
                                obs.al_verificar_fuente(&AtribucionFuente {
                                    id_cita: inv.id_cita,
                                    clave_anonima: clave_fuente_anonima(&inv.doc_id, &inv.pagina),
                                    doc_id: inv.doc_id,
                                    pagina: inv.pagina,
                                    tipo_fuente: TipoFuente::Pdf,
                                    puntaje_recall: 0.0,
                                    puntaje_reranker: 0.0,
                                    posicion_recall: 0,
                                    posicion_rerank: 0,
                                    vista: false,
                                    verificado: false,
                                    ayudo: false,
                                    motivo: inv.motivo,
                                });
                            }
                        }
                        let registro = rechazo.a_registro(&respuesta);
                        return db.completar(
                            r,
                            "cierre_sin_comprobar",
                            &registro.to_string(),
                            false,
                            0,
                        );
                    }
                }
                if crate::mejoras::activa("rag_reranker") {
                    let _ = crate::cierre::registrar_atribucion_cierre(
                        db,
                        t,
                        &respuesta,
                        true,
                        self.observador_fuentes.as_deref(),
                    )?;
                }
                db.cerrar_respuesta(r, &respuesta)
            }
            Decision::Continuar {
                hito,
                esperar_segundos,
            } => {
                if let Err(e) = texto_valido(&hito, 4096, "hito") {
                    return db.fallo(r, "error_motor", &e.to_string());
                }
                if esperar_segundos > 7 * 86400
                    || i64::from(esperar_segundos) >= t.limite.saturating_sub(ahora())
                {
                    return db.fallo(r, "error_motor", "la espera excede el plazo de la tarea");
                }
                db.completar(r, "hito", &hito, false, esperar_segundos)
            }
            Decision::EsperarHijo {
                tarea,
                hito,
                max_espera_segundos,
            } => {
                if let Err(e) = db.esperar_hijo(r, &tarea, &hito, max_espera_segundos) {
                    return db.fallo(r, "error_motor", &e.to_string());
                }
                Ok(())
            }
            Decision::Herramienta { nombre, argumentos }
                if nombre == crate::motor::RESPUESTA_CORTADA =>
            {
                let herramienta_real = argumentos["herramienta"].as_str().filter(|s| !s.is_empty());
                let parcial = if crate::mejoras::activa("guia_corte_honesta") {
                    herramienta_real.unwrap_or("respuesta_cortada")
                } else {
                    herramienta_real.unwrap_or("escribir_archivo")
                };
                let intervencion = if argumentos["bucle"].is_string() {
                    "bucle_razonamiento"
                } else {
                    "corte"
                };
                let cortes_total = db.cortes_seguidos(&t.id)? + 1;
                let registro = json!({"nombre":parcial,"argumentos":{},"motivo":"respuesta_cortada",
                    "error":guia_corte(&argumentos, cortes_total),
                    "intervenciones":[intervencion]});
                completar_fallo(db, r, registro, cortes_total, true)
            }
            Decision::Herramienta { nombre, argumentos } => {
                // Reparar alias (`command` → `comando`, `path` → `ruta`…) ANTES de huella y pre-guardias
                // para que una llamada con alias no esquive `cierre_oportuno`, `freno_lectura` ni `repeticion`.
                let mut nota_alias: Option<String> = None;
                let mut nota_pruebas: Option<&str> = None;
                let argumentos = if extension.is_none()
                    && let Some((reparados, nota)) =
                        crate::footguns::reparar_alias(&nombre, &argumentos)
                {
                    nota_alias = Some(nota);
                    reparados
                } else {
                    argumentos
                };
                let huella = hex::encode(Sha256::digest(serde_json::to_vec(&json!([
                    nombre, argumentos
                ]))?));
                // El resto de la cola y el orden original de claves viajan en el registro.
                // La cola y su orden se pasan por parámetro (no se capturan) para poder
                // vaciarlos antes de llamar a `con_cola` cuando falla una escritura.
                let con_cola =
                    |mut registro: Value, cola: &[Decision], orden_cola: &[Vec<String>]| {
                        if !orden_actual.is_empty() {
                            registro["orden_argumentos"] = json!(orden_actual);
                        }
                        if !cola.is_empty() {
                            registro["en_cola"] = json!(cola);
                            if orden_cola.iter().any(|v| !v.is_empty()) {
                                registro["orden_argumentos_cola"] = json!(orden_cola);
                            }
                        }
                        registro
                    };
                if progreso.bloquea(&nombre) {
                    if matches!(nombre.as_str(), "escribir_archivo" | "editar_archivo") {
                        cola.clear();
                        orden_cola.clear();
                    }
                    let registro = con_cola(
                        json!({"nombre":nombre,"argumentos":argumentos,"huella":huella,"motivo":"busqueda_estancada",
                        "error":"Dos consultas sucesivas no aportaron evidencia nueva. Elige una fuente directa, inspecciona un archivo o cambia de enfoque."}),
                        &cola,
                        &orden_cola,
                    );
                    return completar_bloqueo_previo(db, r, t, registro);
                }
                if es_repeticion_consecutiva(&db.ultimos_pasos(&t.id, 16)?, &huella) {
                    let mut error = "La misma llamada consecutiva ya se ejecutó dos veces. Revisa su salida o cambia de estrategia.".to_owned();
                    let mut intervenciones = Vec::<&str>::new();
                    if crate::mejoras::activa("repeticion_escalada") {
                        // Con greedy, el mismo rechazo con el mismo texto produce la misma llamada otra vez
                        // (SocioNet v5.2, 2026-11-30: 13 rechazos seguidos del mismo `grep`). Cada rechazo
                        // trae su número y contexto nuevo. Si la llamada repetida ya había fallado al
                        // ejecutarse, citar su error real en vez de enmascararlo con `compilar_auto`.
                        let pasos_rec = db.ultimos_pasos(&t.id, 32)?;
                        let n = 1 + rechazos_repeticion_seguidos(&pasos_rec, &huella);
                        if let Some(fallo_prev) = resumen_fallo_previo_huella(&pasos_rec, &huella) {
                            error = format!(
                                "Rechazo n.º {n}: esta llamada es idéntica a la anterior que ya falló con \
                                 «{fallo_prev}». No la ejecuté: corrige ese fallo o cambia los argumentos \
                                 antes de reintentar."
                            );
                            if let Some(nota_xml) =
                                nota_etiquetas_xml_herramienta(&nombre, &argumentos)
                            {
                                error.push_str(&nota_xml);
                                intervenciones.push("xml_truncado");
                            }
                        } else {
                            error = format!(
                                "Rechazo n.º {n}: no ejecuté esta llamada porque es idéntica a las dos anteriores \
                                 y su resultado ya está arriba. El harness la va a rechazar mientras no hagas otra cosa."
                            );
                            let rutas = crate::contexto::sin_compilar(db, &t.id)?.rutas;
                            let restante_auto = tiempo.saturating_sub(inicio.elapsed());
                            if let Some(nota) = compilar_por_el_modelo_con_plazo(
                                db,
                                &perfil,
                                t,
                                &rutas,
                                Some(restante_auto),
                            )
                            .await
                            {
                                error.push_str(&nota);
                                intervenciones.push("compilacion_auto");
                            } else {
                                // En un pedido de solo mirar, mandarlo a seguir leyendo lo dejaba repitiendo con la
                                // respuesta ya pensada (2 de 2 tareas reales así terminaron fallidas).
                                error.push_str(if crate::contexto::cambios_de_codigo_desde(db, &t.id, 0)? {
                                    " Siguiente paso: lee la zona del archivo que te interesa con leer_archivo \
                                     (con desde) o corre las pruebas."
                                } else {
                                    " Siguiente paso: si ya tienes lo que te pidieron, escribe la respuesta final \
                                     ahora, sin llamar herramientas; si falta un dato puntual, búscalo con otra llamada."
                                });
                            }
                        }
                        intervenciones.push("repeticion_escalada");
                    }
                    texto_para_modelo(&mut error, &perfil.proyecto);
                    if matches!(nombre.as_str(), "escribir_archivo" | "editar_archivo") {
                        cola.clear();
                        orden_cola.clear();
                    }
                    let mut registro = con_cola(
                        json!({
                            "nombre": nombre,
                            "argumentos": argumentos,
                            "huella": huella,
                            "motivo": "repeticion_consecutiva",
                            "error": error,
                        }),
                        &cola,
                        &orden_cola,
                    );
                    if !intervenciones.is_empty() {
                        registro["intervenciones"] = json!(intervenciones);
                    }
                    return completar_bloqueo_previo(db, r, t, registro);
                }
                // Ciclo alternante de período 2 (A, B, A, B): medido en `reparador_motor_agente`
                // (82 llamadas): un `bash` de consulta y una edición idéntica alternándose 20+ veces
                // sin que el freno de repetición consecutiva (período 1) lo detectara.
                let mut huellas = Vec::<String>::new();
                for e in db.ultimos_pasos(&t.id, 12)? {
                    if e.tipo == "herramienta" {
                        if let Some(h) = serde_json::from_str::<Value>(&e.contenido)
                            .ok()
                            .and_then(|v| v["huella"].as_str().map(str::to_owned))
                        {
                            huellas.push(h);
                        }
                        if huellas.len() == 4 {
                            break;
                        }
                    } else if !crate::contexto::es_bloqueo_previo_sin_ejecutar(
                        &serde_json::from_str::<Value>(&e.contenido).unwrap_or_default(),
                    ) {
                        // Un fallo real (o un hito) rompe la cadena de alternancia.
                        break;
                    }
                }
                if es_ciclo_alternante(&huellas, &huella) {
                    let mut error = "Estás alternando entre las mismas dos llamadas (A -> B -> A -> B) \
                        sin avanzar: la última ya se ejecutó dos veces en ese patrón. Cambia de enfoque \
                        o inspecciona el error real en lugar de repetir la llamada."
                        .to_owned();
                    texto_para_modelo(&mut error, &perfil.proyecto);
                    if matches!(nombre.as_str(), "escribir_archivo" | "editar_archivo") {
                        cola.clear();
                        orden_cola.clear();
                    }
                    let registro = con_cola(
                        json!({
                            "nombre": nombre,
                            "argumentos": argumentos,
                            "huella": huella,
                            "motivo": "ciclo_alternante",
                            "error": error,
                        }),
                        &cola,
                        &orden_cola,
                    );
                    return completar_bloqueo_previo(db, r, t, registro);
                }
                let restante = tiempo.saturating_sub(inicio.elapsed());
                if restante.is_zero() {
                    return db.fallo(r, "error_motor", "el modelo agotó el tiempo del paso");
                }
                // cierre_oportuno (2026-12-04), parte 1: repetir una comprobación que ya pasó, sin cambiar código
                // desde entonces, no aporta nada (Qwen4 llegó a usar 50 de 90 pasos en comprobaciones).
                // v4.11b: recorre TODAS las comprobaciones desde el último cambio de código (no solo la última),
                // así alternar `cargo test` y `cargo test && ls ...` sin editar código no burla el freno.
                if extension.is_none()
                    && crate::mejoras::activa("cierre_oportuno")
                    && nombre == "bash"
                    && let Some(cmd) = argumentos["comando"].as_str()
                    && crate::contexto::es_comprobacion_pub(cmd)
                {
                    let recientes = db.ultimos_pasos(&t.id, 64)?;
                    let pasos: Vec<PasoComprobacion> = recientes
                        .iter()
                        .filter_map(|e| {
                            let v: Value = serde_json::from_str(&e.contenido).ok()?;
                            if crate::contexto::es_bloqueo_previo_sin_ejecutar(&v) {
                                return None;
                            }
                            let nom = v["nombre"].as_str().unwrap_or_default();
                            let edicion = e.tipo == "herramienta"
                                && (matches!(nom, "escribir_archivo" | "editar_archivo")
                                    || (nom == "ensayar_en_laboratorio"
                                        && v["argumentos"]["promover"].as_bool() == Some(true))
                                    || crate::contexto::cambia_codigo(nom, &v["argumentos"]));
                            let cmd = v["argumentos"]["comando"].as_str();
                            let comprobacion = nom == "bash"
                                && cmd.is_some_and(crate::contexto::es_comprobacion_pub);
                            // Con `| tail` o `| grep` el comando termina bien aunque fallen pruebas: sin una señal de que
                            // pasó, no se rechaza repetirla como si «ya hubiera pasado».
                            let verde = e.tipo == "herramienta"
                                && crate::contexto::comprobacion_paso(
                                    cmd.unwrap_or_default(),
                                    v["salida"].as_str().unwrap_or_default(),
                                );
                            Some(PasoComprobacion {
                                verde,
                                edicion,
                                comprobacion,
                                comando: cmd.unwrap_or_default().to_owned(),
                            })
                        })
                        .collect();
                    if comprobacion_exacta_ya_paso_sin_edicion(&pasos, cmd) {
                        let registro = con_cola(
                            json!({
                                "nombre": nombre,
                                "argumentos": argumentos,
                                "huella": huella,
                                "motivo": "comprobacion_redundante",
                                "error": rechazo_comprobacion(
                                    &recientes,
                                    cmd,
                                    "es la misma comprobación que ya pasó y no cambiaste código desde entonces, así que \
                                     daría lo mismo",
                                ),
                                "intervenciones": ["cierre_oportuno"],
                            }),
                            &cola,
                            &orden_cola,
                        );
                        return completar_bloqueo_previo(db, r, t, registro);
                    }
                    // cierre_oportuno (2026-12-09), parte 1b: comprobaciones equivalentes que solo cambian dígitos
                    // (p. ej. `base2.sqlite` → `base75.sqlite`) burlan la comparación exacta; con >= 3 verdes
                    // consecutivas del mismo esqueleto sin cambios de código, se rechaza igual.
                    if contar_comprobaciones_verdes_equivalentes(&pasos, cmd) >= 3 {
                        let registro = con_cola(
                            json!({
                                "nombre": nombre,
                                "argumentos": argumentos,
                                "huella": huella,
                                "motivo": "comprobacion_redundante",
                                "error": rechazo_comprobacion(
                                    &recientes,
                                    cmd,
                                    "ya corriste esta comprobación varias veces cambiando solo números (rutas \
                                     temporales) sin editar código, así que daría lo mismo",
                                ),
                                "intervenciones": ["cierre_oportuno"],
                            }),
                            &cola,
                            &orden_cola,
                        );
                        return completar_bloqueo_previo(db, r, t, registro);
                    }
                }
                let mut fuentes = None;
                let mut pagina_fijada = None;
                let (bloqueo_seguridad, espera_persona) = self
                    .verificar_seguridad_interactiva(db, r, &nombre, &argumentos, restante)
                    .await;
                // El tiempo que tardó la persona no se le cobra al paso.
                let tiempo = tiempo + espera_persona;
                let resultado = if let Some(err_seg) = bloqueo_seguridad {
                    Err(err_seg)
                } else if nombre == "buscar_memoria" {
                    campo(&argumentos, "consulta", 1000).and_then(|consulta| {
                        if self.politica.memoria().activo() {
                            let _ = self.politica.memoria().indexar(db, &t.sesion, 32);
                        }
                        let r = self.politica.memoria().buscar(
                            db,
                            &t.sesion,
                            consulta,
                            Some(&t.id),
                            12,
                        )?;
                        let ids = r.hallazgos.iter().map(|h| h.id).collect::<Vec<_>>();
                        let marcas = temporal::fuentes(db, &t.sesion, &ids)?;
                        fuentes = Some(ids);
                        Ok(r.hallazgos
                            .into_iter()
                            .map(|h| {
                                format!(
                                    "{} [{}]{} {}",
                                    h.referencia(),
                                    h.tipo,
                                    temporal::marca_fuente(&marcas, h.id),
                                    cortar(&h.texto, 600)
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("\n"))
                    })
                } else if nombre == "buscar_conocimiento" && crate::mejoras::activa("rag_reranker")
                {
                    campo(&argumentos, "consulta", 1000).and_then(|consulta| {
                        let tipo_raw = argumentos
                            .get("tipo_fuente")
                            .and_then(Value::as_str)
                            .unwrap_or("todos");
                        let filtro = FiltroFuente::desde_str(tipo_raw).with_context(|| {
                            format!(
                                "tipo_fuente inválido: {tipo_raw} (usa pdf|nota|mcp_web|mcp_youtube|todos)"
                            )
                        })?;
                        let top_k = argumentos
                            .get("top_k")
                            .and_then(Value::as_u64)
                            .map_or(DEFAULT_TOP_K_CONOCIMIENTO, |k| {
                                (k as usize).clamp(1, MAX_TOP_K_CONOCIMIENTO)
                            });
                        if self.politica.memoria().activo() {
                            let _ = self.politica.memoria().indexar(db, &t.sesion, 32);
                        }
                        let respaldo_onnx;
                        let reranker_ref: &dyn Reranker = match &self.reranker {
                            Some(rr) => rr.as_ref(),
                            None => {
                                respaldo_onnx = RerankerOnnx::desde_env();
                                &respaldo_onnx
                            }
                        };
                        let res = self.politica.memoria().buscar_y_reranquear(
                            db,
                            &t.sesion,
                            consulta,
                            filtro,
                            top_k,
                            reranker_ref,
                        )?;
                        let vistos: Vec<PasajeVisto> =
                            res.iter().map(PasajeVisto::from).collect();
                        if let Some(reg) = &self.registro_fuentes {
                            reg.registrar_vistos(&t.sesion, &vistos);
                        }
                        for v in &vistos {
                            db.registrar_evento_tarea(
                                &t.sesion,
                                &t.id,
                                "fuente_vista",
                                &serde_json::to_string(v)?,
                            )?;
                        }
                        let aduana_ext = crate::oop::AduanaExterna::determinista();
                        let items: Vec<Value> = res
                            .iter()
                            .map(|r| {
                                let recorte = cortar(&r.candidato.texto, 1200);
                                let es_externo = matches!(
                                    r.candidato.tipo_fuente,
                                    crate::memoria::TipoFuente::McpWeb
                                        | crate::memoria::TipoFuente::McpYoutube
                                );
                                if es_externo {
                                    let inf = aduana_ext.inspeccionar(
                                        crate::oop::OrigenEvidencia::ExternoNoConfiable,
                                        &r.candidato.doc_id,
                                        recorte,
                                    );
                                    json!({
                                        "id_cita": r.candidato.id_cita,
                                        "doc_id": r.candidato.doc_id,
                                        "pagina": r.candidato.pagina,
                                        "tipo_fuente": r.candidato.tipo_fuente,
                                        "origen": inf.origen,
                                        "aduana_veredicto": inf.veredicto,
                                        "aduana_senales": inf.senales,
                                        "puntaje_reranker": r.puntaje_reranker,
                                        "puntaje_recall": r.candidato.puntaje_recall,
                                        "texto": inf.texto_higienizado,
                                    })
                                } else {
                                    json!({
                                        "id_cita": r.candidato.id_cita,
                                        "doc_id": r.candidato.doc_id,
                                        "pagina": r.candidato.pagina,
                                        "tipo_fuente": r.candidato.tipo_fuente,
                                        "puntaje_reranker": r.puntaje_reranker,
                                        "puntaje_recall": r.candidato.puntaje_recall,
                                        "texto": recorte,
                                    })
                                }
                            })
                            .collect();
                        Ok(serde_json::to_string(&json!({
                            "reranker": reranker_ref.nombre(),
                            "tipo_fuente": tipo_raw,
                            "total": items.len(),
                            "resultados": items
                        }))?)
                    })
                } else if nombre == "ensayar_en_laboratorio" {
                    if self.en_laboratorio {
                        Err(anyhow::anyhow!(
                            "no se permite abrir un laboratorio efímero anidado dentro de otro laboratorio"
                        ))
                    } else if !(crate::mejoras::activa("laboratorio_efimero")
                        || self.permitir_laboratorio)
                    {
                        Err(anyhow::anyhow!(
                            "el interruptor experimental `laboratorio_efimero` no está activo"
                        ))
                    } else if !perfil.bash {
                        Err(anyhow::anyhow!(
                            "el perfil no permite bash ni laboratorio efímero"
                        ))
                    } else {
                        match crate::oop::SolicitudLaboratorio::desde_json(&argumentos) {
                            Ok(mut sol) => {
                                let tope_seg = (restante.as_secs() / 2).clamp(10, 180);
                                sol.plazo_segundos = sol.plazo_segundos.min(tope_seg);
                                let motor_cfg = db
                                    .linaje(&perfil.id)?
                                    .into_iter()
                                    .find_map(|p| p.motor)
                                    .unwrap_or(MotorConfig::Demo);
                                let ejec = Arc::new(crate::oop::EjecutorTrabajadorEfimero::nuevo(
                                    Arc::clone(&self.fabrica),
                                    motor_cfg,
                                    perfil.contexto.unwrap_or(32_768),
                                ));
                                let lab = crate::oop::LaboratorioEfimero::nuevo(ejec);
                                Box::pin(lab.ejecutar(&perfil.proyecto, &sol, Some((db, t))))
                                    .await
                                    .map(|inf| inf.a_texto_para_modelo())
                            }
                            Err(e) => Err(e),
                        }
                    }
                } else if nombre == "leer_evento" {
                    (|| -> Result<_> {
                        let id = argumentos
                            .get("id")
                            .and_then(Value::as_i64)
                            .context("id de evento debe ser entero")?;
                        let evento = db
                            .evento_visible(&t.sesion, id)?
                            .context("evento fuera del linaje visible o inexistente")?;
                        let pagina = lectura::leer(id, &evento.contenido, &argumentos)?;
                        pagina_fijada = pagina.fijada;
                        Ok(pagina.salida)
                    })()
                } else if extension.is_none()
                    && self
                        .catalogo_interactivo
                        .as_ref()
                        .is_some_and(|c| c.es_solo_lectura(&nombre).is_some())
                {
                    let cat = Arc::clone(self.catalogo_interactivo.as_ref().unwrap());
                    let nombre_cat = nombre.clone();
                    let solo_lectura_cat = cat.es_solo_lectura(&nombre_cat).unwrap_or(false);
                    if !solo_lectura_cat && !perfil.bash && nombre_cat != "tareas" {
                        Err(anyhow::anyhow!(
                            "el perfil no tiene habilitadas herramientas con efectos secundarios ('{nombre_cat}')"
                        ))
                    } else if nombre_cat == "cargar_herramientas" {
                        let consulta = argumentos
                            .get("consulta")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        let limite = argumentos
                            .get("limite")
                            .and_then(Value::as_u64)
                            .unwrap_or(5)
                            .clamp(1, 20) as usize;
                        let activadas = cat.cargar_para_sesion(&t.sesion, consulta, limite);
                        if activadas.is_empty() {
                            Ok(format!(
                                "No hay ninguna herramienta para '{consulta}'. Solo se pueden activar: {}. Si ninguna sirve, \
                                 no la busques más y sigue sin ella.",
                                cat.activables()
                            ))
                        } else {
                            let lista = activadas
                                .iter()
                                .map(|h| format!("- {}: {}", h.nombre, h.descripcion))
                                .collect::<Vec<_>>()
                                .join("\n");
                            Ok(format!(
                                "Activadas {} herramientas en esta sesión para '{consulta}':\n{lista}",
                                activadas.len()
                            ))
                        }
                    } else {
                        let mut args_cat = argumentos.clone();
                        if matches!(nombre_cat.as_str(), "tareas" | "buscar_conocimiento")
                            && let Some(obj) = args_cat.as_object_mut()
                            && obj
                                .get("sesion")
                                .and_then(Value::as_str)
                                .is_none_or(|s| s.trim().is_empty())
                        {
                            obj.insert("sesion".to_owned(), json!(t.sesion));
                        }
                        let plazo_cat = plazo_herramienta(&nombre_cat, restante);
                        match timeout(
                            plazo_cat,
                            tokio::task::spawn_blocking(move || {
                                cat.ejecutar_con_aduana_y_estado(&nombre_cat, &args_cat)
                            }),
                        )
                        .await
                        {
                            Ok(Ok(Ok((salida, es_error, _)))) => {
                                if es_error {
                                    Err(anyhow::anyhow!("{salida}"))
                                } else {
                                    Ok(salida)
                                }
                            }
                            Ok(Ok(Err(e))) => Err(e),
                            Ok(Err(e)) => Err(anyhow::anyhow!(
                                "fallo interno ejecutando herramienta del catálogo: {e}"
                            )),
                            Err(_) => Err(anyhow::anyhow!(
                                "la herramienta '{}' agotó el plazo ({}s)",
                                nombre,
                                plazo_cat.as_secs()
                            )),
                        }
                    }
                } else {
                    let correr = ejecutar_herramienta(
                        db,
                        &perfil,
                        t,
                        &nombre,
                        &argumentos,
                        plazo_herramienta(&nombre, restante),
                        extension,
                        !cola.is_empty(),
                    );
                    // Cancelar corta también el comando en curso (al soltarlo se mata su grupo de procesos); antes
                    // había que esperar hasta 120 s. Las ediciones no se cortan: son breves y a medias dañan.
                    let res = if nombre == "bash" || extension.is_some() {
                        tokio::select! {
                            biased;
                            x = correr => x,
                            () = esperar_cancelacion(db, &t.id) => return db.ceder_a_control(r),
                        }
                    } else {
                        correr.await
                    };
                    // Evita falsos verdes cuando el modelo usa un pipe simple (`| tail`, `| head`, `| grep`)
                    // que enmascara exit!=0 o cuando el comando sale con 0 pero esconde un bug silencioso
                    // (0 pruebas ejecutadas, todas omitidas, sanitizer/crash/excepción sin capturar).
                    match res {
                        Ok(s) if extension.is_none() && nombre == "bash" => {
                            let cmd = argumentos["comando"].as_str().unwrap_or_default();
                            if crate::tuberia::tiene_pipe(cmd)
                                && crate::contexto::es_comprobacion_pub(cmd)
                                && crate::contexto::salida_fallo_comprobacion_pub(&s)
                            {
                                let anom = crate::diagnostico::AnomaliaSilenciosa {
                                    clase: "pipe_enmascaro_fallo",
                                    gravedad: "alta",
                                    evidencia: cortar(&s, 180).to_owned(),
                                    bloquea_verde: true,
                                };
                                let _ = crate::diagnostico::registrar_anomalia(
                                    db, &t.sesion, &t.id, t.paso, cmd, &anom,
                                );
                                Err(anyhow::anyhow!(
                                    "comprobación falló (exit enmascarado por pipe).\n{}",
                                    acotar_cabeza_cola(&s, 3900, 1200, "")
                                ))
                            } else {
                                let anomalias =
                                    crate::diagnostico::auditar_verde_silencioso(cmd, &s);
                                for a in &anomalias {
                                    let _ = crate::diagnostico::registrar_anomalia(
                                        db, &t.sesion, &t.id, t.paso, cmd, a,
                                    );
                                    if a.clase == crate::diagnostico::PRUEBAS_SIN_VER {
                                        nota_pruebas =
                                            Some(crate::diagnostico::NOTA_PRUEBAS_SIN_VER);
                                    }
                                }
                                if let Some(bloqueo) = anomalias.iter().find(|a| a.bloquea_verde) {
                                    Err(anyhow::anyhow!(
                                        "bug silencioso en comprobación ({}): {}.\n{}",
                                        bloqueo.clase,
                                        bloqueo.evidencia,
                                        acotar_cabeza_cola(&s, 3900, 1200, "")
                                    ))
                                } else {
                                    Ok(s)
                                }
                            }
                        }
                        otro => otro,
                    }
                };
                match resultado {
                    Ok(s) => {
                        // Los comandos registrados devuelven JSON que se interpreta: no se le agrega texto.
                        let mut acotada = if extension.is_some() {
                            cortar(&s, MAX_SALIDA_HERRAMIENTA).to_owned()
                        } else {
                            acotar_salida(&nombre, &s)
                        };
                        // Determinista: `normalizar_salida` (tiempos -> Xs, orden `test ...`) solo aplica a `bash`;
                        // en `leer_archivo`/`buscar`/`listar`/comandos JSON solo se normaliza la ruta del proyecto
                        // para no mutilar literales como `30s`/`500ms` en `SPEC.md` o en código fuente.
                        texto_para_modelo_herramienta(
                            &nombre,
                            extension.is_some(),
                            &mut acotada,
                            &perfil.proyecto,
                        );
                        let len_antes_notas = acotada.len();
                        let mut contrato_paso: Option<ContratoResultado> = None;
                        // Una llamada idéntica con el mismo resultado que hace poco: lo que hubo entre
                        // medio no cambió nada. Se lo decimos (sin bloquear: repetir `cargo test` tras
                        // editar es normal, pero ahí la salida cambia).
                        // Cadena OOP de guardias sobre salidas (repetición, llaves/constantes,
                        // contexto de error y experiencia reactiva); cada intervención queda anotada.
                        let mut intervenciones = Vec::<&str>::new();
                        if extension.is_none() {
                            let ctx_g = ContextoGuardia {
                                db,
                                perfil: &perfil,
                                tarea: t,
                                nombre: &nombre,
                                argumentos: &argumentos,
                                huella: &huella,
                                es_fallo: false,
                            };
                            self.guardias
                                .aplicar(&ctx_g, &mut acotada, &mut intervenciones)?;
                            if let Some(nota) = nota_alias.take() {
                                acotada.push_str(&format!("{MARCA_NOTA}{nota}"));
                                intervenciones.push("alias_argumentos");
                            }
                            if let Some(nota) = nota_corte.take() {
                                acotada.push_str(&format!("{MARCA_NOTA}{nota}"));
                                intervenciones.push("corte_rescatado");
                            }
                            if let Some(nota) = nota_pruebas {
                                acotada.push_str(&format!("{MARCA_NOTA}{nota}"));
                                intervenciones.push("pruebas_sin_ver");
                            }
                            // K9c: comprobar `test result: ok` sobre la salida completa `s` ANTES de acotarla a 8 KiB,
                            // porque salidas largas de `cargo test` truncaban el resumen final.
                            // Exige al menos 1 prueba pasada (`pasan > 0`) y rechaza `--no-run`.
                            let cargo_test_verde = nombre == "bash"
                                && argumentos["comando"].as_str().is_some_and(|c| {
                                    c.contains("cargo test") && !c.contains("--no-run")
                                })
                                && s.contains("test result: ok")
                                && !s.contains("test result: FAILED")
                                && !crate::contexto::salida_fallo_comprobacion_pub(&s)
                                && crate::contexto::leer_comprobacion(&s).pasan > 0;
                            // guardia_final: instantánea del proyecto cuando `cargo test` pasa completo (2026-12-05: con
                            // cualquier comprobación verde, p. ej. `cargo check`, la instantánea a veces no compilaba con
                            // `cargo build --release && cargo test` y la guardia no podía restaurar nada útil).
                            if crate::mejoras::activa("guardia_final")
                                && cargo_test_verde
                                && let Err(e) =
                                    crate::checkpoints::guardar_instantanea(&perfil.proyecto, &t.id)
                            {
                                eprintln!(
                                    "harness-vivo: instantánea sin guardar: {}",
                                    cortar(&e.to_string(), 200)
                                );
                            }
                            // cierre_oportuno, parte 2: con `cargo test` en verde y el contrato sin fallas, decirle
                            // al modelo que puede finalizar (nunca cierra solo: sigue probando y retocando hasta
                            // agotar los pasos, y una edición tardía rompe el build).
                            // v4.11b: si el último `cierre_sugerido` reportó `incumple` y desde entonces
                            // hubo cambios de código, re-evaluar al instante al volver a verde en lugar de esperar 8 pasos.
                            // Si fue `omitido` (sin contrato), respeta el cooldown de 8 pasos.
                            let puede_sugerir_cierre =
                                match db.recientes_tarea(&t.id, "cierre_sugerido", 1)?.first() {
                                    None => true,
                                    Some(e) => {
                                        let v = serde_json::from_str::<Value>(&e.contenido).ok();
                                        let paso_ok = v
                                            .as_ref()
                                            .and_then(|v| v["paso"].as_u64())
                                            .is_none_or(|p| u64::from(t.paso) >= p + 8);
                                        let contrato_fallo_y_edito = v.as_ref().is_some_and(|v| {
                                            match v.get("contrato_estado").and_then(Value::as_str) {
                                                Some(est) => est == "incumple",
                                                None => v["contrato_ok"] == false,
                                            }
                                        })
                                            && crate::contexto::cambios_de_codigo_desde(
                                                db, &t.id, e.id,
                                            )?;
                                        paso_ok || contrato_fallo_y_edito
                                    }
                                };
                            if crate::mejoras::activa("cierre_oportuno")
                                && cargo_test_verde
                                && puede_sugerir_cierre
                            {
                                let res_contrato = match contrato_paso.as_ref() {
                                    Some(prev) => prev.clone(),
                                    None => {
                                        let r_c = contrato_evaluar_con_plazo(
                                            db,
                                            &perfil,
                                            t,
                                            Some(tiempo.saturating_sub(inicio.elapsed())),
                                        )
                                        .await?;
                                        contrato_paso = Some(r_c.clone());
                                        r_c
                                    }
                                };
                                let contrato_estado = match &res_contrato {
                                    ContratoResultado::Cumple => "cumple",
                                    ContratoResultado::Omitido => "omitido",
                                    ContratoResultado::Fallas(_, _) => "incumple",
                                };
                                let _ = db.registrar_evento_tarea(
                                    &t.sesion,
                                    &t.id,
                                    "cierre_sugerido",
                                    &json!({
                                        "paso": t.paso,
                                        "contrato_ok": matches!(res_contrato, ContratoResultado::Cumple),
                                        "contrato_estado": contrato_estado,
                                    })
                                    .to_string(),
                                );
                                match res_contrato {
                                    ContratoResultado::Cumple => acotada.push_str(&format!(
                                        "{MARCA_NOTA}Compila, las pruebas pasan y probé el programa contra la \
                                         especificación sin encontrar fallas. Repasa la lista de requisitos de SPEC.md: \
                                         si están todos, FINALIZA ahora con un resumen (no hace falta volver a probar \
                                         lo mismo); si falta uno concreto, impleméntalo y vuelve a probar."
                                    )),
                                    ContratoResultado::Omitido => acotada.push_str(&format!(
                                        "{MARCA_NOTA}Compila y las pruebas pasan. Repasa la lista de requisitos de \
                                         SPEC.md: si están todos verificados, FINALIZA ahora con un resumen."
                                    )),
                                    ContratoResultado::Fallas(texto, _) => acotada.push_str(&format!(
                                        "{MARCA_NOTA}Las pruebas pasan, pero el programa no cumple la especificación \
                                         en esto:\n{texto}"
                                    )),
                                }
                                intervenciones.push("cierre_oportuno");
                            }
                            // contrato_intermedio (2026-12-04): tras una comprobación que pasa, al cruzar el 50% y
                            // el 75% del presupuesto de pasos, se prueba el contrato del programa (levantarlo y
                            // pedirle lo que la especificación promete) y el modelo ve las fallas a tiempo; antes
                            // solo se probaba al cerrar, y un modelo que agota los pasos nunca lo veía.
                            if crate::mejoras::activa("contrato_intermedio")
                                && nombre == "bash"
                                && argumentos["comando"]
                                    .as_str()
                                    .is_some_and(crate::contexto::es_comprobacion_pub)
                                && !crate::contexto::salida_fallo_comprobacion_pub(&acotada)
                            {
                                let previos: Vec<u64> = db
                                    .recientes_tarea(&t.id, "contrato_intermedio", 8)?
                                    .iter()
                                    .filter_map(|e| {
                                        serde_json::from_str::<Value>(&e.contenido).ok()?["hito"]
                                            .as_u64()
                                    })
                                    .collect();
                                if let Some(hito) = hito_contrato(t.paso, t.max_pasos, &previos) {
                                    let res_c = match contrato_paso {
                                        Some(prev) => prev,
                                        None => {
                                            contrato_evaluar_con_plazo(
                                                db,
                                                &perfil,
                                                t,
                                                Some(tiempo.saturating_sub(inicio.elapsed())),
                                            )
                                            .await?
                                        }
                                    };
                                    let mut aviso = match res_c {
                                        ContratoResultado::Fallas(mut texto, sc) => {
                                            texto_para_modelo(&mut texto, &perfil.proyecto);
                                            Some((texto, sc))
                                        }
                                        _ => None,
                                    };
                                    let _ = db.registrar_evento_tarea(
                                        &t.sesion,
                                        &t.id,
                                        "contrato_intermedio",
                                        &json!({"hito": hito, "paso": t.paso, "fallas": aviso.as_ref().map(|a| &a.0)}).to_string(),
                                    );
                                    if let Some((texto, _)) = aviso.take() {
                                        acotada.push_str(&format!(
                                            "{MARCA_NOTA}Compila, pero probé el programa contra la especificación \
                                             ({hito}% de los pasos usados) y esto falla; arréglalo antes de seguir \
                                             agregando funciones:\n{texto}"
                                        ));
                                        intervenciones.push("contrato_intermedio");
                                    }
                                }
                            }
                        }
                        let mut estrategia_registro = None;
                        if extension.is_none()
                            && cola.is_empty()
                            && crate::mejoras::activa("compilar_auto")
                        {
                            let previo = crate::contexto::sin_compilar(db, &t.id)?;
                            let cambia = crate::contexto::cambia_codigo(&nombre, &argumentos);
                            let cambios = previo.cambios + usize::from(cambia);
                            let ciclo = intervenciones.contains(&"repeticion")
                                && previo.repeticiones >= 2
                                && cambios >= 1;
                            // Con la comprobación de esta edición ya hecha, otra sobra: en 18 de 43 salían los dos
                            // avisos juntos, y en 3 se contradecían (2026-12-13).
                            let comprobada = acotada.contains("cargo check tras esta edición");
                            let regla_compilar =
                                (cambia && !comprobada && cambios >= CAMBIOS_SIN_COMPILAR) || ciclo;
                            let accion_estrategia =
                                if cambia || ciclo || intervenciones.contains(&"repeticion") {
                                    let modelo_est = modelo_del_linaje(db, &perfil);
                                    let nucleo_oop = self.politica.nucleo_para(&modelo_est);
                                    let eleccion = crate::nucleo::elegir_estrategia_con(
                                        db,
                                        t,
                                        &*nucleo_oop,
                                        cambios,
                                        regla_compilar,
                                    )?;
                                    let acc = eleccion.estrategia;
                                    if crate::nucleo::carpeta_datos().is_some()
                                        || nucleo_oop.solo_registrar()
                                    {
                                        estrategia_registro =
                                            Some(serde_json::to_value(&eleccion)?);
                                    }
                                    acc
                                } else if regla_compilar {
                                    crate::nucleo::Estrategia::Compilar
                                } else {
                                    crate::nucleo::Estrategia::Seguir
                                };
                            match accion_estrategia {
                                crate::nucleo::Estrategia::Compilar => {
                                    let mut rutas = previo.rutas;
                                    if cambia && let Some(ruta) = argumentos["ruta"].as_str() {
                                        rutas.push(ruta.to_owned());
                                    }
                                    if let Some(nota) = compilar_por_el_modelo_con_plazo(
                                        db,
                                        &perfil,
                                        t,
                                        &rutas,
                                        Some(tiempo.saturating_sub(inicio.elapsed())),
                                    )
                                    .await
                                    {
                                        acotada.push_str(&format!(
                                            "{MARCA_NOTA}Llevas {cambios} cambios de código sin compilar{}.",
                                            if ciclo { " y repites llamadas" } else { "" }
                                        ));
                                        acotada.push_str(&nota);
                                        intervenciones.push("compilacion_auto");
                                    }
                                }
                                crate::nucleo::Estrategia::Releer => {
                                    acotada.push_str(&format!(
                                        "{MARCA_NOTA}Antes de volver a editar, lee la zona exacta del archivo con leer_archivo (usando desde)."
                                    ));
                                    intervenciones.push("estrategia_releer");
                                }
                                crate::nucleo::Estrategia::ReescribirFuncion => {
                                    acotada.push_str(&format!(
                                        "{MARCA_NOTA}Si una edición sigue fallando igual, reescribe la función completa en un solo bloque coherente."
                                    ));
                                    intervenciones.push("estrategia_reescribir");
                                }
                                crate::nucleo::Estrategia::Seguir => {}
                            }
                        }
                        // Determinista: normaliza únicamente las notas añadidas al final (p. ej. «Compilé el proyecto
                        // por ti» o fallos de contrato) para no volver a tocar `leer_archivo`/`buscar`/JSON.
                        if crate::mejoras::determinista() && acotada.len() > len_antes_notas {
                            let cola_norm = crate::mejoras::normalizar_salida(
                                &acotada[len_antes_notas..],
                                &perfil.proyecto,
                            );
                            acotada.truncate(len_antes_notas);
                            acotada.push_str(&cola_norm);
                        }
                        let salida = acotada.as_str();
                        let mut registro = con_cola(
                            json!({
                                "nombre": nombre,
                                "argumentos": argumentos,
                                "huella": huella,
                                "salida": salida,
                            }),
                            &cola,
                            &orden_cola,
                        );
                        if !intervenciones.is_empty() {
                            registro["intervenciones"] = json!(intervenciones);
                        }
                        if let Some(est) = estrategia_registro {
                            registro["estrategia"] = est;
                        }
                        if let Some(ids) = fuentes {
                            registro["fuentes"] = json!(ids);
                        }
                        if let Some(lectura) = pagina_fijada {
                            registro["lectura"] = json!(lectura);
                        }
                        if let Some(h) = extension {
                            registro["perfil_herramienta"] = json!(h.perfil);
                            registro["revision_herramienta"] = json!(h.revision);
                        }
                        let registro = registro.to_string();
                        let capturas = match extension {
                            Some(_) if registro.len() > MAX_SALIDA => temporal::Capturas {
                                errores: vec!["la evidencia serializada supera el límite".into()],
                                ..Default::default()
                            },
                            Some(h) => temporal::capturar(db, &perfil.id, h, salida)?,
                            None => temporal::Capturas::default(),
                        };
                        db.completar_con_capturas(r, "herramienta", &registro, false, 0, capturas)
                    }
                    Err(e) => {
                        let raw_err = e.to_string();
                        let mut error = if nombre == "bash" && raw_err.len() > 4096 {
                            acotar_cabeza_cola(&raw_err, 4096, 1200, "")
                        } else {
                            cortar(&raw_err, 4096).to_owned()
                        };
                        // Normalizar ANTES de las guardias para que `GuardiaRepeticionSalida` compare contra el
                        // mismo formato ya persistido en SQLite bajo `HARNESS_VIVO_DETERMINISTA=1`.
                        texto_para_modelo(&mut error, &perfil.proyecto);
                        let mut intervenciones = Vec::<&str>::new();
                        if extension.is_none() {
                            if let Some(nota_xml) =
                                nota_etiquetas_xml_herramienta(&nombre, &argumentos)
                            {
                                error.push_str(&nota_xml);
                                intervenciones.push("xml_truncado");
                            }
                            let ctx_g = ContextoGuardia {
                                db,
                                perfil: &perfil,
                                tarea: t,
                                nombre: &nombre,
                                argumentos: &argumentos,
                                huella: &huella,
                                es_fallo: true,
                            };
                            self.guardias
                                .aplicar(&ctx_g, &mut error, &mut intervenciones)?;
                            if let Some(nota) = nota_alias.take() {
                                error.push_str(&format!("{MARCA_NOTA}{nota}"));
                                intervenciones.push("alias_argumentos");
                            }
                            // Aviso tail-only (cero mutación de prefijo KV): tras >=3 fallos seguidos
                            // de `bash` sin que haya saltado otra guardia específica, sugiere aislar
                            // la depuración en un sub-contexto efímero.
                            if !self.en_laboratorio
                                && perfil.bash
                                && nombre == "bash"
                                && intervenciones.is_empty()
                                && (crate::mejoras::activa("laboratorio_efimero")
                                    || self.permitir_laboratorio)
                                && db.fallos_seguidos(&t.id)? >= 2
                                && (t.paso <= 4 || t.paso % 6 == 0)
                            {
                                error.push_str(&format!(
                                    "{MARCA_NOTA}Llevas varios fallos seguidos de depuración; puedes llamar a `ensayar_en_laboratorio` para explorar y corregir en un sub-contexto y copia aislados sin llenar este contexto."
                                ));
                                intervenciones.push("sugerir_laboratorio");
                            }
                        }
                        // Y de nuevo tras las guardias, por si alguna nota agregó rutas o tiempos.
                        texto_para_modelo(&mut error, &perfil.proyecto);
                        // Si falló una escritura/edición, la cola del turno queda obsoleta: nunca
                        // debe ejecutarse un `bash` ni ediciones posteriores sobre un archivo cuyo
                        // cambio falló.
                        if nombre == "escribir_archivo" || nombre == "editar_archivo" {
                            cola.clear();
                            orden_cola.clear();
                        }
                        let mut registro = con_cola(
                            json!({
                                "nombre": nombre,
                                "argumentos": argumentos,
                                "huella": huella,
                                "error": error,
                            }),
                            &cola,
                            &orden_cola,
                        );
                        if !intervenciones.is_empty() {
                            registro["intervenciones"] = json!(intervenciones);
                        }
                        if extension.is_some() {
                            return db.completar(
                                r,
                                "fallo_herramienta",
                                &registro.to_string(),
                                false,
                                0,
                            );
                        }
                        // El aviso de «van cinco» ya lo puso su guardia en el error.
                        completar_fallo(db, r, registro, 0, false)
                    }
                }
            }
        }
    }
}

/// Nota con la solución de tareas anteriores para los errores de esta salida (ver `experiencia`).
pub(crate) fn nota_experiencia(
    db: &Almacen,
    perfil: &Perfil,
    tarea: &str,
    salida: &str,
) -> Result<Option<String>> {
    if !crate::mejoras::activa("experiencia") {
        return Ok(None);
    }
    let Some(exps) = crate::experiencia::Experiencias::abrir()? else {
        return Ok(None);
    };
    let linaje = db.linaje(&perfil.id)?;
    let modelo = crate::experiencia::modelo_de(linaje.iter().find_map(|p| p.motor.as_ref()));
    // M6: decodificar `"salida"` y `"error"` del JSON del evento para que la deduplicación no falle
    // por comparar `\n` crudo contra `\\n` escapado en JSON.
    let previas: Vec<String> = db
        .ultimos_pasos(tarea, 400)?
        .into_iter()
        .map(|e| {
            serde_json::from_str::<Value>(&e.contenido)
                .ok()
                .and_then(|v| {
                    let s = v["salida"].as_str().unwrap_or_default();
                    let err = v["error"].as_str().unwrap_or_default();
                    if !s.is_empty() || !err.is_empty() {
                        Some(format!("{s}\n{err}"))
                    } else {
                        None
                    }
                })
                .unwrap_or(e.contenido)
        })
        .collect();
    let proyecto = crate::experiencia::clave_proyecto(&perfil.proyecto);
    let Some((nota, claves)) =
        crate::experiencia::nota_reactiva(&exps, &modelo, &proyecto, salida, &previas)?
    else {
        return Ok(None);
    };
    // La nota mostrada cuenta como uso: así un arreglo que no sirve pierde crédito y deja de mostrarse.
    let mut ids = Vec::new();
    for c in &claves {
        if let Some(e) = exps.por_clave(&modelo, c)? {
            ids.push(e.id);
        }
    }
    exps.registrar_uso(tarea, &ids)?;
    Ok(Some(nota))
}

/// K9b: contabiliza también bloqueos previos a la ejecución (`repeticion_consecutiva`,
/// `comprobacion_redundante`, `freno_lectura`, `busqueda_estancada`) en `CircuitBreaker`.
fn completar_bloqueo_previo(db: &Almacen, r: &Reserva, t: &Tarea, registro: Value) -> Result<()> {
    completar_fallo(db, r, registro, db.cortes_seguidos(&t.id)?, true)
}

/// Guarda un paso que falló. Si ya van demasiados seguidos (`CircuitBreaker`), el que viene es el último y el modelo lo usa para
/// contar cómo quedó todo. Antes la tarea moría aquí sin resumen: 14 de 2.798, y en 5 el trabajo estaba hecho y con sus pruebas
/// pasando (2026-12-14).
fn completar_fallo(
    db: &Almacen,
    r: &Reserva,
    mut registro: Value,
    cortes: usize,
    avisar: bool,
) -> Result<()> {
    use crate::guardias::EstadoBreaker::{Abierto, Cerrado, SemiAbierto};
    let mut reserva = r.clone();
    if crate::mejoras::activa("circuit_breaker") && !crate::contexto::fallo_que_avanza(&registro) {
        let fallos = db.fallos_seguidos(&r.tarea.id)? + 1;
        let anotar = match crate::guardias::CircuitBreaker::default().evaluar(cortes, fallos) {
            Abierto { nota, .. } => {
                let tope = r.tarea.max_pasos.min(r.tarea.paso + 2);
                if tope < r.tarea.max_pasos {
                    reserva = db.mover_tope(r, tope, "fallos")?;
                }
                Some((nota, "circuit_breaker_abierto"))
            }
            SemiAbierto { nota, .. } if avisar => Some((nota, "circuit_breaker")),
            SemiAbierto { .. } | Cerrado => None,
        };
        if let Some((nota, intervencion)) = anotar {
            registro["error"] = json!(format!(
                "{}{nota}",
                registro["error"].as_str().unwrap_or_default()
            ));
            match registro["intervenciones"].as_array_mut() {
                Some(previas) => previas.push(json!(intervencion)),
                None => registro["intervenciones"] = json!([intervencion]),
            }
        }
    }
    db.completar(
        &reserva,
        "fallo_herramienta",
        &registro.to_string(),
        false,
        0,
    )
}

/// El texto de una nota del harness sin su marca inicial.
fn sin_notas_inicio(nota: &str) -> &str {
    nota.trim_start()
        .trim_start_matches("[harness]")
        .trim_start()
}

/// Cambios de código sin compilar tras los cuales el harness compila por su cuenta.
const CAMBIOS_SIN_COMPILAR: usize = 6;

/// Dos llamadas ejecutadas consecutivas con la misma huella (ignorando rechazos previos que
/// nunca ejecutaron nada). Bug medido en `hv-v48-largas`: `ultimos_pasos_herramienta` solo miraba
/// `tipo == "herramienta"`, así que un `unittest` fallido 10 veces seguidas sin editar nada no
/// disparaba el freno.
pub(crate) fn es_repeticion_consecutiva(pasos_desc: &[crate::tipos::Evento], huella: &str) -> bool {
    let mut ejecutados = 0;
    for e in pasos_desc {
        let Ok(v) = serde_json::from_str::<Value>(&e.contenido) else {
            continue;
        };
        if crate::contexto::es_bloqueo_previo_sin_ejecutar(&v) {
            continue;
        }
        match e.tipo.as_str() {
            "hito" => break,
            "herramienta" | "fallo_herramienta" => {}
            _ => continue,
        }
        if v["huella"].as_str() != Some(huella) {
            return false;
        }
        ejecutados += 1;
        if ejecutados == 2 {
            return true;
        }
    }
    false
}

/// Rechazos por repetición consecutiva de esta misma llamada justo antes de este paso.
fn rechazos_repeticion_seguidos(recientes: &[crate::tipos::Evento], huella: &str) -> usize {
    recientes
        .iter()
        .take_while(|e| {
            e.tipo == "fallo_herramienta"
                && serde_json::from_str::<Value>(&e.contenido)
                    .is_ok_and(|v| v["motivo"] == "repeticion_consecutiva" && v["huella"] == huella)
        })
        .count()
}

/// El harness compila el proyecto en el sandbox (como haría el modelo) y arma la nota con el resultado:
/// los primeros errores con el código alrededor, o que compila. `None` si no sabe compilarlo o no hubo
/// resultado a tiempo.
async fn compilar_por_el_modelo(
    db: &Almacen,
    perfil: &Perfil,
    t: &Tarea,
    rutas: &[String],
) -> Option<String> {
    compilar_por_el_modelo_con_plazo(db, perfil, t, rutas, None).await
}

async fn compilar_por_el_modelo_con_plazo(
    db: &Almacen,
    perfil: &Perfil,
    t: &Tarea,
    rutas: &[String],
    plazo_paso: Option<Duration>,
) -> Option<String> {
    let comando = crate::contexto::comando_compilar(&perfil.proyecto, rutas)?;
    let plazo = if crate::mejoras::determinista() {
        plazo_paso
            .map(|p| p.min(Duration::from_secs(180)))
            .unwrap_or(Duration::from_secs(180))
    } else {
        let restante = t.limite.saturating_sub(ahora()).max(0) as u64;
        if restante < 90 {
            return None;
        }
        let base = Duration::from_secs(restante.saturating_sub(60).min(180));
        match plazo_paso {
            Some(p) => base.min(p),
            None => base,
        }
    };
    if plazo < Duration::from_secs(1) {
        return None;
    }
    use crate::oop::errores_rustc::Chequeo;
    if Chequeo::corresponde(&perfil.proyecto) {
        let texto = Chequeo::correr(&perfil.proyecto, plazo).await?.texto();
        return Some(nota_compilacion(&perfil.proyecto, Chequeo::COMANDO, &texto));
    }
    let salida = match ejecutar_herramienta(
        db,
        perfil,
        t,
        "bash",
        &json!({ "comando": comando }),
        plazo,
        None,
        false,
    )
    .await
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "harness-vivo: compilación automática sin resultado: {}",
                cortar(&e.to_string(), 300)
            );
            return None;
        }
    };
    let corto = comando.split(" 2>&1").next().unwrap_or(&comando);
    Some(nota_compilacion(&perfil.proyecto, corto, &salida))
}

/// Causa de un fallo de compilación: errores de código fuente vs. errores de entorno
/// (red, dependencias, enlace). La jaula no tiene red, así que un fallo de entorno no se
/// arregla editando código fuente.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CausaCompilacion {
    Codigo,
    Entorno,
}

/// Patrones de errores de entorno/dependencias/red/enlace (cargo, rustc, ld).
const PATRONES_ENTORNO: &[&str] = &[
    "failed to get ",
    "failed to load source for dependency",
    "failed to download",
    "failed to fetch",
    "no matching package named",
    "Could not resolve host",
    "Temporary failure in name resolution",
    "network is unreachable",
    "cannot find -l",
    "unable to find library",
    "error: linking with",
    "libonnxruntime",
    "ORT_LIB_LOCATION",
];

/// Clasifica la salida de una compilación: `Entorno` si contiene algún patrón de
/// error de entorno/dependencias/red/enlace; `Codigo` en caso contrario.
pub(crate) fn clasificar_error_compilacion(salida: &str) -> CausaCompilacion {
    if PATRONES_ENTORNO.iter().any(|p| salida.contains(p)) {
        CausaCompilacion::Entorno
    } else {
        CausaCompilacion::Codigo
    }
}

fn nota_compilacion(proyecto: &Path, comando: &str, salida: &str) -> String {
    let limpia = salida.trim();
    // `errores_rustc` ya acota los suyos, con sus detalles.
    let max = if crate::mejoras::activa("errores_con_causa") {
        3_000
    } else {
        1_800
    };
    if crate::contexto::salida_no_compila(limpia) {
        match clasificar_error_compilacion(limpia) {
            CausaCompilacion::Entorno => format!(
                "{MARCA_NOTA}Compilé el proyecto por ti (`{comando}`) y NO compila por un problema de \
                 ENTORNO / DEPENDENCIAS / RED / ENLAZADOR (la jaula no tiene red). Primeros errores:\n{}\n\
                 No edites código fuente: revisa `Cargo.toml` (solo sirven las dependencias ya descargadas, \
                 `ls ~/.cargo/registry/cache/*/`; prueba `--no-default-features`) o las librerías de enlace \
                 (p. ej. `ORT_LIB_LOCATION` para onnxruntime).",
                cortar(limpia, max)
            ),
            CausaCompilacion::Codigo => {
                let mut nota = format!(
                    "{MARCA_NOTA}Compilé el proyecto por ti (`{comando}`) y NO compila. Primeros errores:\n{}\n\
                     Corrige el primero en su línea con editar_archivo (o reescribe esa función entera) y compila.",
                    cortar(limpia, max)
                );
                if let Some(contexto) = contexto_de_errores(proyecto, limpia) {
                    nota.push_str(&contexto);
                }
                nota
            }
        }
    } else {
        format!(
            "{MARCA_NOTA}Compilé el proyecto por ti (`{comando}`): compila sin errores. Ahora corre \
             las pruebas o el programa para comprobar que hace lo que pide la especificación."
        )
    }
}

/// Pruebas de contrato antes del cierre (ver `contrato`): corre el programa en el sandbox con lo que la
/// especificación dice literalmente. `None` si no hay especificación con flags, si no se pudo probar o
/// si todo cumple; hasta 2 rechazos por tarea.
/// Hasta 2 rechazos de contrato con cambios de código entre medio; uno sin cambios no consume ese cupo (repite el
/// motivo sin volver a correr el programa), con un techo total de 4.
#[derive(Clone)]
enum ContratoResultado {
    Cumple,
    Omitido,
    Fallas(String, bool),
}

pub(crate) async fn contrato_incumplido(
    db: &Almacen,
    perfil: &Perfil,
    t: &Tarea,
) -> Result<Option<(String, bool)>> {
    Ok(
        match contrato_evaluar_con_plazo(db, perfil, t, None).await? {
            ContratoResultado::Fallas(texto, sin_cambios) => Some((texto, sin_cambios)),
            ContratoResultado::Cumple | ContratoResultado::Omitido => None,
        },
    )
}

async fn contrato_evaluar_con_plazo(
    db: &Almacen,
    perfil: &Perfil,
    t: &Tarea,
    plazo_paso: Option<Duration>,
) -> Result<ContratoResultado> {
    if !crate::mejoras::activa("contrato") {
        return Ok(ContratoResultado::Omitido);
    }
    let rechazos: Vec<(i64, Value)> = db
        .recientes_tarea(&t.id, "cierre_sin_comprobar", 32)?
        .into_iter()
        .filter_map(|e| {
            let v: Value = serde_json::from_str(&e.contenido).ok()?;
            (v["contrato"] == true).then_some((e.id, v))
        })
        .collect();
    let efectivos = rechazos
        .iter()
        .filter(|(_, v)| v["sin_cambios"] != true)
        .count();
    if efectivos >= 2 || rechazos.len() >= 4 {
        return Ok(ContratoResultado::Omitido);
    }
    if let Some((id, v)) = rechazos.first()
        && !crate::contexto::cambios_de_codigo_desde(db, &t.id, *id)?
    {
        let motivo = v["motivo_contrato"]
            .as_str()
            .or(v["motivo"].as_str())
            .unwrap_or_default();
        return Ok(ContratoResultado::Fallas(
            format!(
                "No modificaste ningún archivo desde el rechazo de contrato anterior, así que el programa sigue \
                 fallando igual. Edita el código antes de volver a finalizar:\n{motivo}"
            ),
            true,
        ));
    }
    // Ya cumplió y el código no cambió desde entonces: volver a probarlo daría lo mismo.
    if let Some(e) = db.recientes_tarea(&t.id, "cierre_sugerido", 1)?.first()
        && serde_json::from_str::<Value>(&e.contenido)
            .is_ok_and(|v| v["contrato_estado"] == "cumple")
        && !crate::contexto::cambios_de_codigo_desde(db, &t.id, e.id)?
    {
        return Ok(ContratoResultado::Cumple);
    }
    let Some((_, spec)) = crate::contexto::especificacion_del_proyecto(&perfil.proyecto) else {
        return Ok(ContratoResultado::Omitido);
    };
    let cmds = crate::contexto::comandos_con_exito(db, &t.id)?;
    let refs: Vec<&str> = cmds.iter().map(String::as_str).collect();
    let Some(prog) = crate::contrato::detectar_programa(&perfil.proyecto, &spec, &refs) else {
        return Ok(ContratoResultado::Omitido);
    };
    let fl = crate::contrato::flags(&spec);
    if fl.is_empty() {
        return Ok(ContratoResultado::Omitido);
    }
    let base = crate::contrato::invocacion_base_programa(&refs, &prog);
    let sondeos = crate::contrato::sondeos(&spec, &fl, base.as_deref());
    if sondeos.is_empty() {
        return Ok(ContratoResultado::Omitido);
    }
    let plazo = if crate::mejoras::determinista() {
        plazo_paso
            .map(|p| p.min(Duration::from_secs(420)))
            .unwrap_or(Duration::from_secs(420))
    } else {
        let restante = t.limite.saturating_sub(ahora()).max(0) as u64;
        if restante < 120 {
            return Ok(ContratoResultado::Omitido);
        }
        let base = Duration::from_secs(restante.saturating_sub(60).min(420));
        match plazo_paso {
            Some(p) => base.min(p),
            None => base,
        }
    };
    if plazo < Duration::from_secs(2) {
        return Ok(ContratoResultado::Omitido);
    }
    let guion = crate::contrato::guion_programa(&prog, &sondeos);
    let salida = match ejecutar_herramienta(
        db,
        perfil,
        t,
        "bash",
        &json!({"comando": guion}),
        plazo,
        None,
        false,
    )
    .await
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "harness-vivo: pruebas de contrato sin resultado: {}",
                cortar(&e.to_string(), 300)
            );
            return Ok(ContratoResultado::Omitido);
        }
    };
    let fallas = crate::contrato::informe_programa(&salida, &prog, &sondeos, &spec);
    Ok(if !crate::contrato::concluyente(&salida) {
        ContratoResultado::Omitido
    } else if fallas.is_empty() {
        ContratoResultado::Cumple
    } else {
        ContratoResultado::Fallas(crate::contrato::aviso(&fallas), false)
    })
}

async fn ejecutar_herramienta(
    db: &Almacen,
    perfil: &Perfil,
    principal: &Tarea,
    tool: &str,
    args: &Value,
    plazo: Duration,
    extension: Option<&Recurso>,
    en_lote: bool,
) -> Result<String> {
    ensure!(args.is_object(), "los argumentos deben ser un objeto");
    let cwd = perfil.proyecto.to_str().context("proyecto no UTF-8")?;
    ensure!(
        perfil.proyecto.canonicalize()? == perfil.proyecto,
        "cambió la ubicación del proyecto"
    );
    match tool {
        "leer_archivo" | "listar" | "buscar" => {
            let base = if tool == "leer_archivo" {
                campo(args, "ruta", 4096)?
            } else {
                // Vacía es la raíz del proyecto, igual que omitirla (antes contestaba «ruta protegida»).
                args.get("ruta")
                    .filter(|v| !v.is_null())
                    .map(|v| v.as_str().context("ruta debe ser texto"))
                    .transpose()?
                    .filter(|r| !r.trim().is_empty())
                    .unwrap_or(".")
            };
            let ruta =
                herramientas::ruta(base, cwd).map_err(|_| anyhow::anyhow!("ruta protegida"))?;
            let ruta = ruta.canonicalize().map_err(|e| {
                anyhow::anyhow!("{e}{}", sugerir_parecidos(&perfil.proyecto, &ruta))
            })?;
            ensure!(
                ruta.starts_with(&perfil.proyecto),
                "la ruta sale del proyecto del perfil"
            );
            if tool == "listar" {
                let patron = match args.get("patron") {
                    None | Some(Value::Null) => "*",
                    Some(v) => v.as_str().context("patron debe ser texto")?,
                };
                ensure!(
                    !patron.starts_with('/') && patron.split('/').all(|parte| parte != ".."),
                    "el patrón parte desde `ruta` y no puede salir de ella: quita la `/` inicial y los `..`"
                );
            }
            let mut nombre = tool.to_owned();
            let mut args = args.clone();
            args["ruta"] = json!(ruta.to_str().context("ruta no UTF-8")?);
            let mut nota_carpeta = None;
            if tool == "leer_archivo" {
                let meta = std::fs::metadata(Path::new(&ruta))?;
                if meta.is_dir() {
                    // Ergonomía: si pide `leer_archivo` sobre una carpeta del proyecto, listar en vez de fallar.
                    nombre = "listar".to_owned();
                    nota_carpeta = Some(base.to_owned());
                } else {
                    ensure!(meta.is_file(), "se requiere un archivo regular");
                }
            }
            let cwd = cwd.to_owned();
            let prefijo = format!("{cwd}/");
            let salida = timeout(
                plazo,
                tokio::task::spawn_blocking(move || {
                    herramientas::ejecutar(&nombre, &args, &cwd)
                        .context("herramienta inexistente")?
                        .map_err(|e| match e {
                            herramientas::Fallo::Herramienta(m) => anyhow::anyhow!("{m}"),
                            herramientas::Fallo::Python { tipo, mensaje } => {
                                anyhow::anyhow!("{tipo}: {mensaje}")
                            }
                        })
                }),
            )
            .await
            .context("plazo de herramienta de lectura agotado")???;
            // ripgrep recibe la ruta absoluta; el modelo solo necesita la ruta dentro del proyecto.
            Ok(if let Some(dir_nom) = nota_carpeta {
                format!(
                    "[harness] '{dir_nom}' es una carpeta (usa `listar` para directorios); muestro su contenido:\n{salida}"
                )
            } else if tool == "buscar" {
                salida
                    .lines()
                    .map(|l| l.strip_prefix(&prefijo).unwrap_or(l))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                salida
            })
        }
        "editar_archivo" | "escribir_archivo" => {
            ensure!(perfil.bash, "el perfil no permite modificar archivos");
            let base = campo(args, "ruta", 4096)?;
            // Ergonomía: si llama `editar_archivo` solo con `contenido` (sin `texto_viejo`),
            // ejecutar como escritura completa pasando por todas las mismas protecciones y checkpoints.
            let editar_como_escribir = tool == "editar_archivo"
                && args.get("texto_viejo").is_none_or(Value::is_null)
                && args.get("contenido").and_then(Value::as_str).is_some();
            let tool_efectiva = if editar_como_escribir {
                "escribir_archivo"
            } else {
                tool
            };
            let objetivo =
                herramientas::ruta(base, cwd).map_err(|_| anyhow::anyhow!("ruta protegida"))?;
            let destino = if tool_efectiva == "editar_archivo" {
                let canon = objetivo.canonicalize()?;
                ensure!(
                    canon.starts_with(&perfil.proyecto),
                    "la ruta sale del proyecto del perfil"
                );
                ensure!(canon.is_file(), "se requiere un archivo regular");
                canon
            } else {
                let mut ancestro = objetivo.as_path();
                while !ancestro.exists() {
                    ancestro = ancestro
                        .parent()
                        .context("ruta sin directorio padre válido")?;
                }
                let canon_ancestro = ancestro.canonicalize()?;
                ensure!(
                    canon_ancestro.starts_with(&perfil.proyecto),
                    "la ruta sale del proyecto del perfil"
                );
                let resto = objetivo
                    .strip_prefix(ancestro)
                    .context("ruta relativa inválida")?;
                // `join("")` dejaría una barra final y el archivo existente no se vería como archivo.
                if resto.as_os_str().is_empty() {
                    canon_ancestro
                } else {
                    canon_ancestro.join(resto)
                }
            };
            // S2: `.git` se monta solo lectura en `bwrap`; prohibir también escrituras/ediciones desde el host.
            ensure!(
                !destino
                    .strip_prefix(&perfil.proyecto)
                    .unwrap_or(&destino)
                    .components()
                    .any(|c| c.as_os_str() == ".git"),
                "no se permite modificar archivos dentro de .git"
            );
            let nombre = tool_efectiva.to_owned();
            let mut args = args.clone();
            // `anexar:true` agrega al final de un archivo existente: así un archivo largo se escribe
            // en varias llamadas sin depender de un `texto_viejo` único para `editar_archivo`.
            // K9d: aceptar también `"anexar": "true"` (o `"1"`/`"yes"`/`"si"`) para no truncar el archivo.
            let anexar = match args.get("anexar") {
                Some(Value::Bool(b)) => *b,
                Some(Value::String(s)) => matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "true" | "1" | "yes" | "si" | "sí"
                ),
                Some(Value::Number(n)) => n.as_i64() == Some(1),
                _ => false,
            };
            let anexo = if tool == "escribir_archivo" && anexar {
                ensure!(
                    destino.is_file(),
                    "anexar:true necesita un archivo existente; crea la primera parte sin anexar"
                );
                let previo = std::fs::read_to_string(&destino)?;
                let nuevo = campo(&args, "contenido", usize::MAX)?;
                let lineas = (previo.lines().count(), nuevo.lines().count());
                let (unido, agregue_salto) = unir_anexo(&previo, nuevo);
                args["contenido"] = json!(unido);
                Some((lineas.0, lineas.1, agregue_salto))
            } else {
                None
            };
            args["ruta"] = json!(destino.to_str().context("ruta no UTF-8")?);
            let cp_id = crate::checkpoints::capturar_antes_de_editar(
                db,
                principal,
                &perfil.proyecto,
                tool,
                &destino,
            )?;
            let cwd = cwd.to_owned();
            let ejec = timeout(
                plazo,
                tokio::task::spawn_blocking(move || {
                    herramientas::ejecutar(&nombre, &args, &cwd)
                        .context("herramienta inexistente")?
                        .map_err(|e| match e {
                            herramientas::Fallo::Herramienta(m) => anyhow::anyhow!("{m}"),
                            herramientas::Fallo::Python { tipo, mensaje } => {
                                anyhow::anyhow!("{tipo}: {mensaje}")
                            }
                        })
                }),
            )
            .await
            .context("plazo de herramienta de escritura agotado")?;
            let salida = match ejec {
                Ok(Ok(s)) => Ok(s),
                Ok(Err(e)) => {
                    if let Some(id) = cp_id {
                        let _ = crate::checkpoints::eliminar_checkpoint(db, id);
                    }
                    Err(e)
                }
                Err(e) => {
                    if let Some(id) = cp_id {
                        let _ = crate::checkpoints::eliminar_checkpoint(db, id);
                    }
                    Err(e.into())
                }
            };
            let salida = match anexo {
                Some((previas, nuevas, agregue_salto)) => salida.map(|_| {
                    format!(
                        "Agregué {nuevas} líneas al final de {base}; ahora tiene {} líneas.{}",
                        previas + nuevas,
                        if agregue_salto {
                            " (El archivo no terminaba en salto de línea: puse uno antes de lo nuevo \
                             para no pegarlo a la última línea.)"
                        } else {
                            ""
                        }
                    )
                }),
                None => salida,
            }?;
            // chequeo_tras_edicion (2026-12-06): tras editar un .rs de un proyecto Cargo (o .py con py_compile),
            // pega los errores de sintaxis/compilación directo a la salida (ahorra 1 turno completo).
            // Si estamos drenando un lote multiarchivo (`en_lote`), esperar al último archivo del lote
            // para no compilar a medio camino.
            if !en_lote && crate::mejoras::activa("chequeo_tras_edicion") {
                let nota = CadenaDiagnosticos::estandar()
                    .diagnosticar(&perfil.proyecto, base, plazo.min(Duration::from_secs(60)))
                    .await;
                return Ok(format!("{salida}{nota}"));
            }
            Ok(salida)
        }
        "leer_skill" => {
            let id = campo(args, "nombre", 72)?;
            let skill = db
                .recursos(&perfil.id, "skill")?
                .into_iter()
                .find(|r| r.clave == id)
                .context("skill ausente en el linaje")?;
            let contenido = skill.cuerpo.unwrap_or_default();
            paginar(&contenido, args)
        }
        "gestionar_memoria" => {
            ensure!(
                perfil.memoria_autonoma,
                "el perfil no habilita memoria autónoma"
            );
            let accion = campo(args, "accion", 32)?;
            let ambito = args
                .get("ambito")
                .filter(|v| !v.is_null())
                .map(|v| v.as_str().context("ambito debe ser texto"))
                .transpose()?
                .unwrap_or("proyecto");
            let texto = args
                .get("texto")
                .filter(|v| !v.is_null())
                .map(|v| {
                    let s = v.as_str().context("texto debe ser texto")?;
                    ensure!(s.len() <= 4096, "texto excede 4096 bytes");
                    Ok::<_, anyhow::Error>(s)
                })
                .transpose()?
                .unwrap_or("");
            let anterior = args
                .get("anterior")
                .filter(|v| !v.is_null())
                .map(|v| {
                    let s = v.as_str().context("anterior debe ser texto")?;
                    ensure!(s.len() <= 4096, "anterior excede 4096 bytes");
                    Ok::<_, anyhow::Error>(s)
                })
                .transpose()?;
            Ok(
                crate::cuaderno::aplicar(db, &perfil.id, ambito, accion, texto, anterior)?
                    .to_string(),
            )
        }
        "guardar_skill" => {
            ensure!(
                perfil.memoria_autonoma,
                "el perfil no habilita creación autónoma de skills"
            );
            let nombre = campo(args, "nombre", 64)?;
            crate::contexto::validar_nombre_skill(nombre)?;
            let descripcion = campo(args, "descripcion", 1024)?;
            ensure!(
                !descripcion.contains(['\n', '\r']),
                "la descripción de skill debe ir en una línea"
            );
            let contenido = campo(args, "contenido", 16_384)?;
            let doc = format!(
                "---\nname: {nombre}\ndescription: {}\n---\n\n{}\n",
                serde_json::to_string(descripcion)?,
                contenido.trim_end()
            );
            let rev = db.recurso(&perfil.id, "skill", nombre, Some(&doc), descripcion)?;
            Ok(json!({"ok": true, "skill": nombre, "revision": rev}).to_string())
        }
        "consultar_hecho" | "cronologia_hecho" => {
            let clave = campo(args, "clave", 72)?;
            let fecha = |k: &str| {
                args.get(k)
                    .filter(|v| !v.is_null())
                    .map(|v| {
                        temporal::parsear_fecha(
                            v.as_str().context("fecha debe ser texto RFC 3339")?,
                        )
                    })
                    .transpose()
            };
            let hasta_evento = args
                .get("hasta_evento")
                .filter(|v| !v.is_null())
                .map(|v| v.as_i64().context("hasta_evento debe ser un ID entero"))
                .transpose()?;
            let conocimiento = Conocimiento {
                conocido_en: fecha("conocido_en")?,
                hasta_evento,
            };
            if tool == "consultar_hecho" {
                let vigente_en = fecha("vigente_en")?.unwrap_or_else(ahora);
                Ok(serde_json::to_string(&temporal::consultar(
                    db,
                    &principal.sesion,
                    clave,
                    vigente_en,
                    conocimiento,
                )?)?)
            } else {
                let hitos = temporal::cronologia(db, &principal.sesion, clave, conocimiento, 6)?;
                let filas=hitos.into_iter().map(|h|json!({"desde":temporal::fecha_utc(h.desde),"valor":h.valor.as_deref().map(|v|cortar(v,560)),
                    "registro":h.publicacion,"evidencia":h.evidencia})).collect::<Vec<_>>();
                Ok(serde_json::to_string(&filas)?)
            }
        }
        "crear_harness_hijo" => {
            let alias = campo(args, "alias", 48)?;
            let objetivo = args
                .get("objetivo")
                .filter(|v| !v.is_null())
                .map(|v| v.as_str().context("objetivo debe ser texto"))
                .transpose()?;
            Ok(db.delegar(principal, alias, objetivo)?.to_string())
        }
        "estado_hijo" => {
            let id = campo(args, "tarea", 64)?;
            let t = db.tarea_delegada(&principal.id, id)?;
            Ok(json!({"estado":t.estado,"paso":t.paso,"resultado":t.resultado.as_deref().map(|s|cortar(s,5800))}).to_string())
        }
        nombre if nombre == "bash" || extension.is_some() => {
            ensure!(perfil.bash, "el perfil no permite bash");
            let comando = if let Some(recurso) = extension {
                ensure!(
                    args.as_object().is_some_and(|o| o.is_empty()),
                    "el comando registrado se llama con argumentos vacíos"
                );
                recurso.cuerpo.clone().context("comando retirado")?
            } else {
                campo(args, "comando", 32_768)?.to_owned()
            };
            let cwd = cwd.to_owned();
            let inicio = tokio::time::Instant::now();
            // «mundo»: si nada del proyecto cambió desde la última vez que corrió la misma prueba, se reutiliza su
            // salida (`memo_pruebas`). Los resultados viven en el /tmp de la tarea.
            let tmp = TmpTarea::de(&principal.id);
            let memo = match (&tmp, extension) {
                (Some(tmp), None)
                    if crate::mejoras::activa("mundo_jepa")
                        && crate::memo_pruebas::hay_prueba(&comando) =>
                {
                    let dir_host = tmp.ruta().join("memo");
                    let dir_comando = if aislamiento::sin_aislamiento() {
                        dir_host.to_string_lossy().into_owned()
                    } else {
                        "/tmp/memo".to_owned()
                    };
                    let (proyecto, comando_m, dir_m) =
                        (perfil.proyecto.clone(), comando.clone(), dir_host.clone());
                    tokio::task::spawn_blocking(move || {
                        std::fs::DirBuilder::new()
                            .recursive(true)
                            .create(&dir_m)
                            .ok()?;
                        let huella = crate::memo_pruebas::huella_proyecto(&proyecto)?;
                        crate::memo_pruebas::planear(&comando_m, &huella, &dir_m, &dir_comando)
                    })
                    .await
                    .ok()
                    .flatten()
                    .map(|plan| (plan, dir_host))
                }
                _ => None,
            };
            let preparar = async |texto: &str| -> Result<(Vec<String>, Vec<(String, String)>)> {
                let (texto, cwd) = (texto.to_owned(), cwd.clone());
                let (argv, entorno) = timeout(
                    plazo,
                    tokio::task::spawn_blocking(move || aislamiento::comando(&texto, &cwd, None)),
                )
                .await
                .context("plazo preparando el aislamiento")??
                .map_err(|(_, e)| anyhow::anyhow!("{e}"))?;
                let mut argv = con_toolchains(argv);
                if let Some(tmp) = &tmp {
                    argv = tmp.montar(argv);
                }
                Ok((argv, entorno))
            };
            let (mut argv, mut entorno) =
                preparar(memo.as_ref().map_or(&comando, |(plan, _)| &plan.comando)).await?;
            // Dentro de la jaula, la memoria solo se ve si el /tmp de la tarea quedó montado.
            let memo = memo.filter(|(_, dir)| {
                aislamiento::sin_aislamiento()
                    || argv.windows(3).any(|w| {
                        w[0] == "--bind"
                            && Path::new(&w[1]) == dir.parent().unwrap_or(dir)
                            && w[2] == "/tmp"
                    })
            });
            if memo.is_none() && argv.iter().any(|a| a.contains("/tmp/memo/")) {
                (argv, entorno) = preparar(&comando).await?;
            }
            let mut cmd = Command::new(&argv[0]);
            cmd.args(&argv[1..]).env_clear().envs(entorno);
            let restante = plazo.saturating_sub(inicio.elapsed());
            let out = proceso_vigilado(cmd, restante, quieto_de(&comando), MAX_SALIDA)
                .await
                .map_err(|e| match e.downcast::<Cortado>() {
                    Ok(c) => anyhow::anyhow!(con_salidas(&c.motivo, &c.stdout, &c.stderr)),
                    Err(e) => e,
                })?;
            let nota_memo = match &memo {
                Some((plan, dir)) => {
                    let (plan_t, dir_t, proyecto) =
                        (plan.clone(), dir.clone(), perfil.proyecto.clone());
                    let _ = tokio::task::spawn_blocking(move || {
                        let huella = crate::memo_pruebas::huella_proyecto(&proyecto);
                        crate::memo_pruebas::tras_correr(&plan_t, huella.as_deref(), &dir_t);
                    })
                    .await;
                    // Con la marca de nota del harness, para que `sin_notas` la quite al comparar resultados.
                    crate::memo_pruebas::nota(plan).map(|n| format!("{MARCA_NOTA}{n}"))
                }
                None => None,
            }
            .unwrap_or_default();
            if !out.estado.success() {
                bail!(
                    "{}{nota_memo}",
                    con_salidas(&out.estado, &out.stdout, &out.stderr)
                );
            }
            Ok(if out.stderr.is_empty() {
                format!("{}{nota_memo}", out.stdout)
            } else {
                format!("{}\nstderr:\n{}{nota_memo}", out.stdout, out.stderr)
            })
        }
        _ => bail!("herramienta no registrada: {tool}"),
    }
}

/// Un `bash` que pasa 20 s sin escribir ni usar CPU espera algo que no llega, salvo que él mismo pida una pausa más
/// larga (`sleep 30`).
fn quieto_de(comando: &str) -> Duration {
    static PAUSA: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\bsleep\s+(\d{1,4})\b").expect("patrón fijo"));
    let pausa = PAUSA
        .captures_iter(comando)
        .filter_map(|c| c[1].parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    Duration::from_secs(20.max(pausa + 5))
}

/// Cómo terminó un comando y lo que escribió: cabeza y cola de cada salida, hasta 3.900 bytes en total.
fn con_salidas(fin: &dyn std::fmt::Display, stdout: &str, stderr: &str) -> String {
    let max = if stdout.is_empty() || stderr.is_empty() {
        3900
    } else {
        1950
    };
    let corta = |s: &str| {
        if s.is_empty() {
            String::new()
        } else {
            acotar_cabeza_cola(s, max, max / 3, "")
        }
    };
    format!(
        "{fin}.\nstdout:\n{}\nstderr:\n{}",
        corta(stdout),
        corta(stderr)
    )
}

const MAX_SALIDA_HERRAMIENTA: usize = 8192;

/// Contrato polimórfico de un diagnóstico que corre tras editar un archivo y anexa su resultado a la salida de la
/// edición (`chequeo_tras_edicion`). `aplica` decide por proyecto y ruta; `diagnosticar` devuelve la nota o `None` si
/// no se pudo correr (la edición sigue igual que sin el interruptor).
pub trait DiagnosticoTrasEdicion: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn aplica(&self, proyecto: &Path, ruta: &str) -> bool;
    fn diagnosticar<'a>(
        &'a self,
        proyecto: &'a Path,
        ruta: &'a str,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>>;
}

/// `cargo check` en el aislamiento tras editar un `.rs` de un proyecto Cargo (~0,1 s incremental medido).
pub struct DiagnosticoCargo;

impl DiagnosticoTrasEdicion for DiagnosticoCargo {
    fn nombre(&self) -> &'static str {
        "cargo_check"
    }
    fn aplica(&self, proyecto: &Path, ruta: &str) -> bool {
        ruta.ends_with(".rs") && proyecto.join("Cargo.toml").is_file()
    }
    fn diagnosticar<'a>(
        &'a self,
        proyecto: &'a Path,
        _ruta: &'a str,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
        Box::pin(chequeo_cargo(
            proyecto.to_str().unwrap_or_default().to_owned(),
            plazo,
        ))
    }
}

/// `python3 -m py_compile` en el aislamiento tras editar un `.py` (~30 ms; silencio total si compila).
pub struct DiagnosticoPython;

impl DiagnosticoTrasEdicion for DiagnosticoPython {
    fn nombre(&self) -> &'static str {
        "py_compile"
    }
    fn aplica(&self, _proyecto: &Path, ruta: &str) -> bool {
        ruta.ends_with(".py")
    }
    fn diagnosticar<'a>(
        &'a self,
        proyecto: &'a Path,
        ruta: &'a str,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
        Box::pin(chequeo_python(
            proyecto.to_str().unwrap_or_default().to_owned(),
            ruta.to_owned(),
            plazo.min(Duration::from_secs(10)),
        ))
    }
}

/// Cadena ordenada de diagnósticos: aplica el primero que corresponda al archivo editado.
pub struct CadenaDiagnosticos {
    diagnosticos: Vec<Box<dyn DiagnosticoTrasEdicion>>,
}

impl CadenaDiagnosticos {
    pub fn estandar() -> Self {
        Self {
            // El primero que aplica es el que corre: `CargoConCausa` solo aplica con su interruptor encendido.
            diagnosticos: vec![
                Box::new(crate::oop::errores_rustc::CargoConCausa),
                Box::new(DiagnosticoCargo),
                Box::new(DiagnosticoPython),
            ],
        }
    }

    pub fn nombres(&self) -> Vec<&'static str> {
        self.diagnosticos.iter().map(|d| d.nombre()).collect()
    }

    /// Nota para anexar a la salida de la edición (vacía si ningún diagnóstico aplica o no se pudo correr).
    pub async fn diagnosticar(&self, proyecto: &Path, ruta: &str, plazo: Duration) -> String {
        for d in &self.diagnosticos {
            if d.aplica(proyecto, ruta) {
                return d
                    .diagnosticar(proyecto, ruta, plazo)
                    .await
                    .unwrap_or_default();
            }
        }
        String::new()
    }
}

async fn chequeo_python(cwd: String, ruta: String, plazo: Duration) -> Option<String> {
    let segura = ruta.replace('\'', "'\\''");
    let comando = format!("PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile '{segura}' 2>&1");
    let (argv, entorno) =
        tokio::task::spawn_blocking(move || aislamiento::comando(&comando, &cwd, None))
            .await
            .ok()?
            .ok()?;
    let argv = con_toolchains(argv);
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]).env_clear().envs(entorno);
    let out = proceso(cmd, b"", plazo, 8 * 1024).await.ok()?;
    if out.estado.success() {
        return None;
    }
    let msg = format!("{}{}", out.stdout, out.stderr);
    let limpio = msg.trim();
    if limpio.is_empty() {
        None
    } else {
        Some(format!(
            "\n[py_compile: error de sintaxis en {ruta}]\n{}",
            cortar(limpio, 800)
        ))
    }
}

/// Corre `cargo check` (pruebas incluidas) en el aislamiento del proyecto y devuelve la nota para el modelo, o `None` si
/// no se pudo correr.
async fn chequeo_cargo(cwd: String, plazo: Duration) -> Option<String> {
    let comando = "cargo check --all-targets --message-format=short 2>&1".to_owned();
    let (argv, entorno) =
        tokio::task::spawn_blocking(move || aislamiento::comando(&comando, &cwd, None))
            .await
            .ok()?
            .ok()?;
    let argv = con_toolchains(argv);
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]).env_clear().envs(entorno);
    let out = proceso(cmd, b"", plazo, 64 * 1024).await.ok()?;
    resumen_cargo_check(
        &format!("{}{}", out.stdout, out.stderr),
        out.estado.success(),
    )
}

/// Resume la salida de `cargo check --message-format=short` para el modelo: solo errores (no advertencias), como
/// mucho 6, y una nota para no "arreglar" errores de un cambio en varios archivos que todavía no termina.
/// `None` (sin nota) si el proyecto está a medio armar: falta un archivo de destino que el modelo todavía no escribió
/// (en las A/B, el 12 % de las notas eran `can't find bin` y en MdLite el 100 %: ruido que lo hacía cerrar antes).
pub(crate) fn resumen_cargo_check(salida: &str, ok: bool) -> Option<String> {
    const INCOMPLETO: [&str; 3] = [
        "can't find bin",
        "can't find library",
        "no targets specified",
    ];
    if !ok && INCOMPLETO.iter().any(|m| salida.contains(m)) {
        return None;
    }
    let errores: Vec<&str> = salida
        .lines()
        .filter(|l| l.contains(": error") && !l.starts_with("error: could not compile"))
        .collect();
    if ok && errores.is_empty() {
        return Some("\n[harness] cargo check tras esta edición: compila sin errores.".to_owned());
    }
    if errores.is_empty() {
        let primera = salida
            .lines()
            .find(|l| l.starts_with("error"))
            .unwrap_or("cargo check falló");
        return Some(format!(
            "\n[harness] cargo check tras esta edición falló: {}",
            cortar(primera, 300)
        ));
    }
    let mostrados: Vec<String> = errores
        .iter()
        .take(6)
        .map(|l| cortar(l, 300).to_owned())
        .collect();
    let resto = errores.len().saturating_sub(mostrados.len());
    Some(format!(
        "\n[harness] cargo check tras esta edición: {} error{} (si estás a mitad de un cambio en varios archivos, \
         termínalo antes de corregir):\n{}{}",
        errores.len(),
        if errores.len() == 1 { "" } else { "es" },
        mostrados.join("\n"),
        if resto > 0 {
            format!("\n… y {resto} más")
        } else {
            String::new()
        }
    ))
}

/// Al revés que [`resumen_cargo_check`] y [`nota_compilacion`]: cuántos errores del código contó el harness en la salida
/// de un paso, porque compiló él. `None` si ahí no compiló nada, o si lo que falló no es del código.
pub(crate) fn errores_que_conto_el_harness(salida: &str) -> Option<u32> {
    const TRAS_EDITAR: &str = "[harness] cargo check tras esta edición: ";
    let compilo_por_el_modelo = || {
        let i = salida.rfind("Compilé el proyecto por ti")?;
        let nota = &salida[i..];
        if nota.contains("compila sin errores") {
            return Some(0);
        }
        if nota.contains("un problema de ENTORNO") {
            return None;
        }
        u32::try_from(crate::contexto::leer_comprobacion(nota).errores)
            .ok()
            .filter(|n| *n > 0)
    };
    match salida.rsplit_once(TRAS_EDITAR) {
        Some((_, nota)) if nota.starts_with("compila sin errores") => Some(0),
        Some((_, nota)) => nota.split_whitespace().next()?.parse().ok(),
        None => compilo_por_el_modelo(),
    }
}

/// PATH del aislamiento con `~/.cargo/bin` agregado al frente, **sin borrar** lo que ya traía: antes se reemplazaba por
/// `cargo/bin:/usr/bin:/bin` y el venv de `HARNESS_VIVO_PYTHON_VENV` desaparecía (2026-12-06: en todas las tareas con
/// numpy/torch la primera prueba fallaba con `No module named 'numpy'` y el modelo escribía sin poder probar).
fn path_con_cargo(actual: &str, cargo_bin: &str) -> String {
    if actual.split(':').any(|p| p == cargo_bin) {
        actual.to_owned()
    } else if actual.is_empty() {
        format!("{cargo_bin}:/usr/bin:/bin")
    } else {
        format!("{cargo_bin}:{actual}")
    }
}

/// Bajo `HARNESS_VIVO_DETERMINISTA=1`, el texto que el modelo ve de una herramienta (salida o error, ya con las notas
/// de guardias) sin la ruta absoluta del proyecto ni tiempos: lo que cambia entre corridas iguales.
fn modelo_del_linaje(db: &Almacen, perfil: &Perfil) -> String {
    let motor = db
        .linaje(&perfil.id)
        .ok()
        .and_then(|l| l.into_iter().find_map(|p| p.motor))
        .or_else(|| perfil.motor.clone());
    crate::experiencia::modelo_de(motor.as_ref())
}

pub(crate) fn texto_para_modelo(texto: &mut String, proyecto: &Path) {
    texto_para_modelo_si(texto, proyecto, crate::mejoras::determinista());
}

pub(crate) fn texto_para_modelo_si(texto: &mut String, proyecto: &Path, determinista: bool) {
    if determinista {
        *texto = crate::mejoras::normalizar_salida(texto, proyecto);
    }
}

pub(crate) fn texto_para_modelo_herramienta(
    nombre: &str,
    es_extension: bool,
    texto: &mut String,
    proyecto: &Path,
) {
    texto_para_modelo_herramienta_si(
        nombre,
        es_extension,
        texto,
        proyecto,
        crate::mejoras::determinista(),
    );
}

pub(crate) fn texto_para_modelo_herramienta_si(
    nombre: &str,
    es_extension: bool,
    texto: &mut String,
    proyecto: &Path,
    determinista: bool,
) {
    if !determinista {
        return;
    }
    if !es_extension && nombre == "bash" {
        *texto = crate::mejoras::normalizar_salida(texto, proyecto);
    } else {
        *texto = crate::mejoras::normalizar_rutas_proyecto(texto, proyecto);
    }
}

/// Lo que la persona tiene instalado en su carpeta, montado solo para leer: cargo y rustup, las dependencias de Rust ya descargadas
/// (adentro no hay red: sin ellas no compilaba ningún proyecto que usara alguna, 2026-12-14) y pnpm.
pub fn con_toolchains(mut argv: Vec<String>) -> Vec<String> {
    let (Ok(home), Some(chdir)) = (
        std::env::var("HOME"),
        argv.iter().position(|a| a == "--chdir"),
    ) else {
        return argv;
    };
    let (cargo, rustup, pnpm) = (
        format!("{home}/.cargo"),
        format!("{home}/.rustup"),
        format!("{home}/.local/share/pnpm"),
    );
    let (mut montajes, mut variables) = (Vec::<String>::new(), Vec::<[&str; 2]>::new());
    let path = argv
        .windows(2)
        .position(|w| w[0] == "--setenv" && w[1] == "PATH")
        .map(|i| i + 2);
    if Path::new(&cargo).join("bin/cargo").is_file() && Path::new(&rustup).is_dir() {
        // De `~/.cargo` solo esto: las claves para publicar quedan afuera. Lo demás que cargo escriba ahí va a una carpeta de paso.
        montajes.extend(["bin", "registry", "git"].map(|d| format!("{cargo}/{d}")));
        montajes.push(rustup.clone());
        variables.extend([
            ["RUSTUP_HOME", &rustup],
            ["CARGO_HOME", &cargo],
            ["RUSTUP_TOOLCHAIN", "stable"],
            ["CARGO_NET_OFFLINE", "true"],
        ]);
        if let Some(i) = path {
            argv[i] = path_con_cargo(&argv[i], &format!("{cargo}/bin"));
        }
    }
    if Path::new(&pnpm).join("bin/pnpm").is_file() {
        montajes.push(pnpm.clone());
        if let Some(i) = path {
            argv[i] += &format!(":{pnpm}/bin");
        }
    }
    argv.splice(
        chdir..chdir,
        montajes
            .into_iter()
            .flat_map(|r| ["--ro-bind-try".to_owned(), r.clone(), r]),
    );
    // Los `--setenv` DEBEN ir después de `--clearenv` (antes de `--`), porque `bwrap` procesa
    // opciones secuencialmente y `--clearenv` borra cualquier `--setenv` anterior.
    let pos_env = argv
        .iter()
        .position(|a| a == "--")
        .or_else(|| argv.iter().position(|a| a == "--clearenv").map(|i| i + 1))
        .unwrap_or(argv.len());
    argv.splice(
        pos_env..pos_env,
        variables
            .iter()
            .flat_map(|[k, v]| ["--setenv", k, v])
            .map(str::to_owned),
    );
    argv
}

/// Recorta una salida larga en un fin de línea y le dice al modelo cómo seguir leyendo.
fn acotar_cabeza_cola(s: &str, max_bytes: usize, cabeza_bytes: usize, pie: &str) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let reserva = 120 + pie.len();
    let presupuesto = max_bytes.saturating_sub(reserva);
    let max_cab = cabeza_bytes.min(presupuesto / 2);
    let max_cola = presupuesto.saturating_sub(max_cab);
    let cab_raw = cortar(s, max_cab);
    let cab = cab_raw.rfind('\n').map_or(cab_raw, |i| &cab_raw[..i]);
    let mut inicio_cola = s.len().saturating_sub(max_cola);
    while inicio_cola < s.len() && !s.is_char_boundary(inicio_cola) {
        inicio_cola += 1;
    }
    let cola_raw = &s[inicio_cola..];
    let cola = cola_raw.find('\n').map_or(cola_raw, |i| &cola_raw[i + 1..]);
    let omitidos = s.len().saturating_sub(cab.len() + cola.len());
    format!(
        "{cab}\n[… omitidos {omitidos} bytes centrales de {} bytes{pie} …]\n{cola}",
        s.len()
    )
}

fn acotar_salida(nombre: &str, s: &str) -> String {
    if s.len() <= MAX_SALIDA_HERRAMIENTA {
        return s.to_owned();
    }
    // En `bash`, los fallos de `cargo test` / `unittest` / `pytest` aparecen al final:
    // conservar cabeza + cola evita truncar el resumen `FAILED` y el último traceback.
    if nombre == "bash" {
        return acotar_cabeza_cola(
            s,
            MAX_SALIDA_HERRAMIENTA,
            2048,
            "; acota con grep/tail si falta detalle",
        );
    }
    let reserva = 200;
    let corte = cortar(s, MAX_SALIDA_HERRAMIENTA - reserva);
    let corte = corte.rfind('\n').map_or(corte, |i| &corte[..i]);
    // leer_archivo numera cada línea: la siguiente lectura empieza después de la última completa.
    let siguiente = corte
        .lines()
        .last()
        .and_then(|l| l.trim_start().split('\t').next()?.parse::<u64>().ok())
        .map(|n| n + 1);
    let como_seguir = match (nombre, siguiente) {
        ("leer_archivo", Some(desde)) => {
            format!("sigue con leer_archivo desde={desde} o pide un rango con lineas")
        }
        ("buscar", _) => "afina el patrón, usa glob o una subcarpeta".into(),
        _ => "pide un tramo más acotado".into(),
    };
    format!(
        "{corte}\n[… salida recortada: se muestran {} de {} bytes; {como_seguir}.]",
        corte.len(),
        s.len()
    )
}

/// Etiqueta del protocolo de llamada donde el motor cortó `valor`: es la última, quedó sin cerrar y el texto termina
/// antes de cerrar la comilla que la contiene. Un programa completo que solo menciona `<tool_call>` no calza.
fn etiqueta_cortada(valor: &str) -> Option<&str> {
    static ETIQUETA: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"<(?:(?:parameter|function)=[A-Za-z_][\w.-]*|tool_call)>")
            .expect("etiqueta")
    });
    let ultima = ETIQUETA.find_iter(valor).last()?;
    let cola = &valor[ultima.end()..];
    let comilla = valor[..ultima.start()]
        .chars()
        .rev()
        .take(200)
        .find(|c| matches!(c, '"' | '\'' | '`'));
    let abierta = comilla.is_none_or(|c| !cola.contains(c));
    (abierta && !cola.contains("</") && cola.chars().count() <= 400).then(|| ultima.as_str())
}

/// Avisa que el motor cortó un argumento en la etiqueta de cierre (`</parameter>`, `</function>`, `</tool_call>`) que el
/// modelo quiso escribir como texto. Solo con esa evidencia: antes bastaba con que el archivo mencionara las etiquetas
/// y hubiera cualquier `SyntaxError`, y mandaba a arreglar algo que no estaba mal (2026-12-12).
pub(crate) fn nota_etiquetas_xml_herramienta(nombre: &str, argumentos: &Value) -> Option<String> {
    if !matches!(nombre, "escribir_archivo" | "editar_archivo" | "bash") {
        return None;
    }
    ["contenido", "comando", "texto_viejo", "texto_nuevo"]
        .iter()
        .filter_map(|campo| argumentos.get(*campo).and_then(Value::as_str))
        .find_map(etiqueta_cortada)
        .map(|etiqueta| {
            format!(
                "{MARCA_NOTA}Tu argumento llegó cortado: termina justo después de `{etiqueta}`, porque el motor tomó la \
                 etiqueta de cierre que venía en tu texto como el fin del argumento. Escribe partidas las etiquetas de \
                 cierre (ej. \"</\" + \"parameter>\")."
            )
        })
}

/// Extrae la línea de error más informativa del último `fallo_herramienta` ejecutado (no bloqueo previo)
/// con la misma `huella`, para mostrar la causa real en `repeticion_escalada`.
pub(crate) fn resumen_fallo_previo_huella(
    pasos_desc: &[crate::tipos::Evento],
    huella: &str,
) -> Option<String> {
    for e in pasos_desc {
        if e.tipo != "fallo_herramienta" {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(&e.contenido) else {
            continue;
        };
        if v["huella"].as_str() != Some(huella) {
            continue;
        }
        if crate::contexto::es_bloqueo_previo_sin_ejecutar(&v) {
            continue;
        }
        let err_txt = v["error"].as_str()?.trim();
        if err_txt.is_empty() {
            return None;
        }
        // Quitar notas del harness al final y elegir la línea más concreta (última línea de excepción
        // en tracebacks Python/Rust, o la primera línea útil si es un error corto de herramienta).
        let cuerpo = err_txt.split(MARCA_NOTA).next().unwrap_or(err_txt);
        let lineas: Vec<&str> = cuerpo
            .lines()
            .map(str::trim)
            .filter(|l| {
                !l.is_empty()
                    && !l.starts_with("exit status:")
                    && *l != "stdout:"
                    && *l != "stderr:"
                    && !l.starts_with("Traceback (most recent call last)")
                    && !l.chars().all(|c| c == '^' || c == '~' || c == '-')
            })
            .collect();
        let elegida = lineas
            .iter()
            .rev()
            .find(|l| {
                l.contains("Error:")
                    || l.contains("Exception:")
                    || l.starts_with("error[")
                    || l.starts_with("error:")
                    || l.contains("FAILED")
            })
            .copied()
            .or_else(|| lineas.first().copied())
            .unwrap_or(cuerpo);
        return Some(cortar(elegida, 220).to_owned());
    }
    None
}

/// Cuando una ruta no existe, ofrece los nombres más parecidos de su carpeta (o su contenido),
/// para que el modelo no gaste un paso en listar.
fn sugerir_parecidos(proyecto: &Path, ruta: &Path) -> String {
    let (Some(carpeta), Some(buscado)) = (ruta.parent(), ruta.file_name().and_then(|n| n.to_str()))
    else {
        return String::new();
    };
    let Ok(carpeta) = carpeta.canonicalize() else {
        return String::new();
    };
    if !carpeta.starts_with(proyecto) {
        return String::new();
    }
    let Ok(entradas) = std::fs::read_dir(&carpeta) else {
        return String::new();
    };
    let mut nombres = entradas
        .filter_map(|e| {
            let e = e.ok()?;
            let nombre = e.file_name().into_string().ok()?;
            (!nombre.starts_with('.')).then(|| {
                let barra = if e.file_type().is_ok_and(|t| t.is_dir()) {
                    "/"
                } else {
                    ""
                };
                (nombre, barra)
            })
        })
        .collect::<Vec<_>>();
    if nombres.is_empty() {
        return ". La carpeta está vacía.".into();
    }
    let raiz = buscado.split('.').next().unwrap_or(buscado).to_lowercase();
    let puntaje = |n: &str| {
        let parecido = crate::reparar::ratio(&buscado.to_lowercase(), &n.to_lowercase());
        if !raiz.is_empty() && n.to_lowercase().contains(&raiz) {
            parecido.max(0.9)
        } else {
            parecido
        }
    };
    nombres.sort_by(|a, b| puntaje(&b.0).total_cmp(&puntaje(&a.0)).then(a.0.cmp(&b.0)));
    let relativa = carpeta
        .strip_prefix(proyecto)
        .ok()
        .and_then(|r| r.to_str())
        .filter(|r| !r.is_empty())
        .unwrap_or(".");
    let parecidos = nombres
        .iter()
        .filter(|(n, _)| puntaje(n) >= 0.6)
        .take(5)
        .map(|(n, b)| format!("{n}{b}"))
        .collect::<Vec<_>>();
    if parecidos.is_empty() {
        let todos = nombres
            .iter()
            .take(20)
            .map(|(n, b)| format!("{n}{b}"))
            .collect::<Vec<_>>();
        format!(". Contenido de {relativa}: {}", todos.join(", "))
    } else {
        format!(
            ". Nombres parecidos en {relativa}: {}",
            parecidos.join(", ")
        )
    }
}

/// Cabeza y resto de la cola que dejó el último paso (junto al orden original de claves JSON),
/// si la tarea no avanzó por otra vía desde entonces.
fn siguiente_en_cola(
    db: &Almacen,
    tarea: &str,
) -> Result<Option<(Decision, Vec<Decision>, Vec<String>, Vec<Vec<String>>)>> {
    let Some(ultimo) = db.ultimo_para_cola(tarea)? else {
        return Ok(None);
    };
    if !matches!(ultimo.tipo.as_str(), "herramienta" | "fallo_herramienta") {
        return Ok(None);
    }
    let v: Value = serde_json::from_str(&ultimo.contenido)?;
    let Some(cola) = v.get("en_cola").cloned() else {
        return Ok(None);
    };
    let mut cola: Vec<Decision> = serde_json::from_value(cola)?;
    if cola.is_empty() {
        return Ok(None);
    }
    let cabeza = cola.remove(0);
    let mut orden_cola: Vec<Vec<String>> = v
        .get("orden_argumentos_cola")
        .cloned()
        .and_then(|x| serde_json::from_value(x).ok())
        .unwrap_or_default();
    let orden_cabeza = if !orden_cola.is_empty() {
        orden_cola.remove(0)
    } else {
        Vec::new()
    };
    Ok(Some((cabeza, cola, orden_cabeza, orden_cola)))
}

fn campo<'a>(args: &'a Value, clave: &str, max: usize) -> Result<&'a str> {
    let s = args
        .get(clave)
        .and_then(Value::as_str)
        .with_context(|| format!("falta el texto {clave}"))?;
    texto_valido(s, max, clave)?;
    Ok(s)
}

fn paginar(s: &str, args: &Value) -> Result<String> {
    let desde = args
        .get("desde")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    ensure!(
        (1..=u64::from(u32::MAX)).contains(&desde),
        "línea fuera de rango"
    );
    let texto = s
        .split_inclusive('\n')
        .skip(desde as usize - 1)
        .take(90)
        .collect::<String>();
    ensure!(!texto.is_empty(), "no hay texto en ese tramo");
    Ok(cortar(&texto, 7800).into())
}

/// Lo que el modelo necesita saber tras una respuesta cortada: dónde quedó y de qué tamaño hacer cada parte.
/// Líneas mínimas para que valga la pena guardar lo escrito antes de un corte.
const RESCATE_MIN_LINEAS: usize = 20;

/// La llamada `escribir_archivo` que guarda las líneas completas de una respuesta cortada, y la nota para el modelo.
/// Las APIs de modelos piden, ante un corte por tope de salida, subir el tope o continuar la respuesta (Anthropic,
/// «Handling stop reasons»); aquí el tope lo pone el plazo del paso, así que se continúa desde lo ya escrito.
/// En Pampa (19-12) «mundo» perdió dos archivos enteros cortados a ~8.000 tokens: unos 215 s de escritura.
fn rescate_de_corte(argumentos: &Value) -> Option<(Value, String)> {
    let ruta = argumentos["ruta"].as_str().filter(|r| !r.is_empty())?;
    let parcial = argumentos["contenido_parcial"].as_str()?;
    let completo = &parcial[..=parcial.rfind('\n')?];
    let lineas = completo.lines().count();
    if lineas < RESCATE_MIN_LINEAS {
        return None;
    }
    let anexar = argumentos["anexar"].as_bool().unwrap_or(false);
    let ultima = completo
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| cortar(l.trim(), 100))
        .unwrap_or_default();
    let tokens = argumentos["tokens"].as_u64().unwrap_or(0);
    let parte = (lineas / 2).clamp(40, 200);
    let nota = format!(
        "Tu respuesta se cortó al llegar al tope de {tokens} tokens de salida. No se perdió: guardé en {ruta} las \
         {lineas} líneas completas que alcanzaste a escribir{}; la última es «{ultima}». Sigue desde la línea \
         siguiente con escribir_archivo y anexar:true, en partes de como máximo ~{parte} líneas, y no vuelvas a \
         mandar lo que ya está.",
        if anexar { " al final del archivo" } else { "" }
    );
    Some((
        json!({"ruta": ruta, "contenido": completo, "anexar": anexar}),
        nota,
    ))
}

fn guia_corte(argumentos: &Value, seguidos: usize) -> String {
    guia_corte_con(
        argumentos,
        seguidos,
        crate::mejoras::activa("guia_corte_honesta"),
    )
}

fn guia_corte_con(argumentos: &Value, seguidos: usize, honesta: bool) -> String {
    let tokens = argumentos["tokens"].as_u64().unwrap_or(0);
    if let Some(fragmento) = argumentos["bucle"].as_str() {
        // Un bucle no se arregla escribiendo por partes: hay que cortar el razonamiento y actuar.
        let mut guia = format!(
            "Tu respuesta entró en un bucle: repetía «{fragmento}» y el harness la cortó a los ~{tokens} \
             tokens, así que no se ejecutó nada. No vuelvas a razonar todo desde el principio: elige ya UNA \
             acción concreta (compilar y leer el primer error, leer las líneas exactas que fallan, o editar \
             esa línea) y mándala con un razonamiento breve."
        );
        if seguidos > 1 {
            guia.push_str(&format!(
                " Es el corte n.º {seguidos} seguido: cambia de enfoque (reescribe la función entera con \
                 escribir_archivo o lee el archivo antes de decidir)."
            ));
        }
        return guia;
    }
    let lineas = argumentos["lineas"].as_u64().unwrap_or(0);
    let ruta = argumentos["ruta"].as_str().unwrap_or("el archivo");
    let parte = (lineas / 2).clamp(40, 200);
    let mut guia = format!("Tu respuesta se cortó al llegar al tope de {tokens} tokens de salida");
    let razonamiento = argumentos["razonamiento"].as_u64().unwrap_or(0);
    let sin_herramienta = argumentos["herramienta"].as_str().is_none_or(str::is_empty);
    if honesta && sin_herramienta && argumentos["ruta"].is_null() && lineas == 0 {
        // Sin nombre de herramienta ni ruta: no inventar escribir_archivo (SocioNet cavtodo-a S45:
        // bucles degenerados descartados por InklingParser en length).
        guia.push_str(" sin producir una llamada, así que no se ejecutó nada.");
        if razonamiento >= 2000 {
            guia.push_str(&format!(
                " Casi todo el tope se fue en razonamiento (~{razonamiento} caracteres): decide en pocas líneas."
            ));
        }
        guia.push_str(
            " Probablemente repetiste texto: haz una acción corta y distinta (compilar, leer un tramo \
             concreto o editar una función pequeña).",
        );
        if seguidos > 1 {
            guia.push_str(&format!(
                " Es el corte n.º {seguidos} seguido: cambia de enfoque en lugar de repetir lo mismo."
            ));
        }
        return guia;
    }
    if argumentos["ruta"].is_null() && lineas == 0 && crate::mejoras::activa("corte_sin_ruta") {
        // No alcanzó a salir ni la ruta: el tope se fue antes de la llamada (casi siempre en razonar).
        guia.push_str(" antes de que empezara la llamada, así que no se ejecutó nada.");
        if razonamiento >= 2000 {
            guia.push_str(&format!(
                " Casi todo el tope se fue en razonamiento (~{razonamiento} caracteres): decide en pocas \
                 líneas y manda la llamada."
            ));
        }
        guia.push_str(
            " Si es un archivo largo, manda primero unas 100 líneas con escribir_archivo y el resto en \
             partes con anexar:true.",
        );
        if seguidos > 1 {
            guia.push_str(&format!(
                " Es el corte n.º {seguidos} seguido: repetir lo mismo se corta otra vez."
            ));
        }
        return guia;
    }
    if lineas > 0 {
        guia.push_str(&format!(", a las ~{lineas} líneas de {ruta}"));
    }
    guia.push_str(&format!(
        ", antes de terminar la llamada, así que no se ejecutó nada. Escribe {ruta} por partes de \
         como máximo ~{parte} líneas: la primera con escribir_archivo y cada parte siguiente con \
         escribir_archivo y anexar:true, que la agrega al final. Si el archivo va a ser largo, \
         divídelo en módulos."
    ));
    if seguidos > 1 {
        guia.push_str(&format!(
            " Es el corte n.º {seguidos} seguido: volver a enviar el archivo entero se corta otra vez."
        ));
    }
    guia
}

/// Comienzo común de toda nota que el harness agrega al resultado de una herramienta.
pub(crate) const MARCA_NOTA: &str = "\n[harness] ";

/// El resultado de una herramienta sin las notas que le agregó el harness.
pub(crate) fn sin_notas(resultado: &str) -> &str {
    resultado.split(MARCA_NOTA).next().unwrap_or(resultado)
}

/// Comienzo de la nota de repetición dentro de una salida guardada.
pub(crate) const MARCA_REPETICION: &str = "\n[harness] Esta misma llamada ya dio";

/// Salida sin lo que cambia entre corridas idénticas: duraciones (`in 0.23s`, `12ms`) e IDs de hilo
/// (`thread 'x' (1470213)`). Sin esto, `cargo test` nunca se ve repetido aunque nada haya cambiado.
pub(crate) fn forma_salida(salida: &str) -> String {
    let c: Vec<char> = salida.chars().collect();
    let mut out = String::with_capacity(salida.len());
    let mut i = 0;
    while i < c.len() {
        if !c[i].is_ascii_digit() || (i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_')) {
            out.push(c[i]);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < c.len()
            && (c[j].is_ascii_digit()
                || (c[j] == '.' && c.get(j + 1).is_some_and(char::is_ascii_digit)))
        {
            j += 1;
        }
        let unidad = ["ms", "µs", "us", "ns", "s"]
            .into_iter()
            .find(|u| {
                let fin = j + u.chars().count();
                c.get(j..fin)
                    .is_some_and(|t| t.iter().copied().eq(u.chars()))
                    && !c.get(fin).is_some_and(|x| x.is_alphanumeric())
            })
            .map(|u| u.chars().count());
        let hilo = i >= 3
            && c[i - 1] == '('
            && c[i - 2] == ' '
            && c[i - 3] == '\''
            && c.get(j) == Some(&')')
            && j - i >= 3
            && !c[i..j].contains(&'.');
        if let Some(n) = unidad {
            out.push_str("#s");
            i = j + n;
        } else if hilo {
            out.push('#');
            i = j;
        } else {
            out.extend(&c[i..j]);
            i = j;
        }
    }
    out
}

/// Pasos hacia atrás en los que se busca la misma llamada con el mismo resultado.
pub(crate) const VENTANA_REPETICION: usize = 12;

/// Nota para el resultado de una llamada que repite otra reciente con la misma salida (`previas`:
/// IDs de esas llamadas, de la más reciente a la más antigua). Los consejos de edición sobran si solo leía.
pub(crate) fn nota_repeticion(previas: &[i64], lectura: bool) -> Option<String> {
    let ultima = previas.first()?;
    let mut nota = format!(
        "{MARCA_REPETICION} exactamente este resultado en el evento #{ultima}: \
         lo que hiciste entre medio no cambió lo que mide."
    );
    if previas.len() >= 2 {
        nota.push_str(&format!(
            " Es la vez n.º {} con el mismo resultado: cambia de estrategia.",
            previas.len() + 1
        ));
        if !lectura {
            nota.push_str(
                " Si alternas entre dos versiones del mismo cambio, ninguna arregla el fallo: lee el test que falla \
                 y el código que prueba antes de volver a editar. Si una edición con sed no aplica, el patrón no \
                 coincide; usa editar_archivo con el texto exacto copiado de una lectura.",
            );
        }
    }
    Some(nota)
}

/// Nota para quien agrega o quita una llave al final de un archivo para que compile: eso solo mueve
/// el error (SocioNet, 2026-11-28: `echo "}" >>` y `sed -i '$ d'` alternados cuatro veces).
const NOTA_LLAVES: &str = "\n[harness] Agregar o quitar una llave al final del archivo casi nunca \
    arregla un error de delimitadores: solo mueve el error de lugar. Lee la zona que indica el \
    compilador (leer_archivo con desde) y corrige el bloque exacto con editar_archivo.";

pub(crate) fn nota_llaves(nombre: &str, argumentos: &Value) -> Option<&'static str> {
    if !crate::mejoras::activa("llaves") {
        return None;
    }
    let comando: String = argumentos["comando"]
        .as_str()?
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    (nombre == "bash"
        && [
            "echo\"}\">>",
            "echo'}'>>",
            "echo}>>",
            "sed-i'$d'",
            "sed-i\"$d\"",
        ]
        .iter()
        .any(|p| comando.contains(p)))
    .then_some(NOTA_LLAVES)
}

/// Ubicaciones (ruta, línea) de errores en la salida de un compilador o un traceback: rustc
/// (`--> ruta:línea:col` bajo un `error`), gcc/clang (`ruta:línea:col: error:`) y Python
/// (`File "ruta", line N`, del marco más profundo). Como máximo 3, sin repetir.
pub(crate) fn ubicaciones_de_error(salida: &str) -> Vec<(String, usize)> {
    let separar = |loc: &str| -> Option<(String, usize)> {
        let mut partes = loc.trim().splitn(3, ':');
        let ruta = partes.next()?.trim();
        let linea = partes.next()?.trim().parse().ok()?;
        (!ruta.is_empty()).then(|| (ruta.to_owned(), linea))
    };
    let (mut compilador, mut python) = (Vec::new(), Vec::new());
    let mut en_error = false;
    for l in sin_notas(salida).lines() {
        let t = l.trim_start();
        if t.starts_with("error") {
            en_error = true;
        } else if t.starts_with("warning") {
            en_error = false;
        }
        if let Some(loc) = t.strip_prefix("--> ") {
            if en_error && let Some(u) = separar(loc) {
                compilador.push(u);
            }
        } else if let Some(resto) = t.strip_prefix("File \"") {
            if let Some((ruta, linea)) = resto.split_once("\", line ")
                && let Ok(n) = linea
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .unwrap_or("")
                    .parse()
            {
                python.push((ruta.to_owned(), n));
            }
        } else if let Some((loc, _)) = t.split_once(": error") {
            compilador.extend(separar(loc));
        }
        // El resumen de un traceback de `tests/correr.py` (Pampa): «se cayó en ruta:línea en función: …».
        for (i, _) in t.match_indices("se cayó en ") {
            if let Some((loc, _)) = t[i + "se cayó en ".len()..].split_once(" en ") {
                python.extend(separar(loc));
            }
        }
    }
    // Del traceback interesan los marcos más profundos (los últimos).
    let profundos = python.len().saturating_sub(3);
    let mut salida = Vec::new();
    for u in compilador
        .into_iter()
        .chain(python.into_iter().skip(profundos))
    {
        if !salida.contains(&u) && salida.len() < 3 {
            salida.push(u);
        }
    }
    salida
}

/// Nota con el código alrededor de cada error, leído del disco del proyecto: el modelo no gasta
/// pasos en `tail`/`grep`/`sed -n` para ver la zona ni corrige llaves a ciegas (como hace Aider con
/// el contexto del linter). Solo archivos dentro del proyecto.
pub(crate) fn contexto_de_errores(proyecto: &std::path::Path, salida: &str) -> Option<String> {
    if !crate::mejoras::activa("contexto_error") {
        return None;
    }
    let raiz = proyecto.canonicalize().ok()?;
    let cwd = raiz.to_str()?;
    let mut nota = String::new();
    for (ruta, linea) in ubicaciones_de_error(salida) {
        // S1: validar la ruta cruda y la ruta canonicalizada contra `herramientas::ruta` y bloquear `.git/`
        // para impedir exfiltración de `.env`/`.key`/`secrets`/`.git/credentials` desde el host.
        if herramientas::ruta(&ruta, cwd).is_err() {
            continue;
        }
        let Ok(archivo) = raiz.join(&ruta).canonicalize() else {
            continue;
        };
        if !archivo.starts_with(&raiz) {
            continue;
        }
        let Some(arch_str) = archivo.to_str() else {
            continue;
        };
        if herramientas::ruta(arch_str, cwd).is_err() {
            continue;
        }
        let rel_path = archivo.strip_prefix(&raiz).unwrap_or(&archivo);
        if rel_path.components().any(|c| c.as_os_str() == ".git") {
            continue;
        }
        let Ok(texto) = std::fs::read_to_string(&archivo) else {
            continue;
        };
        let lineas: Vec<&str> = texto.lines().collect();
        if linea == 0 || linea > lineas.len() {
            continue;
        }
        let relativa = rel_path.display().to_string();
        nota.push_str(&format!("--- {relativa}:{linea}\n"));
        for n in linea.saturating_sub(3).max(1)..=(linea + 3).min(lineas.len()) {
            let marca = if n == linea { "→" } else { " " };
            nota.push_str(&format!("{marca}{n:>5}│ {}\n", cortar(lineas[n - 1], 160)));
        }
    }
    (!nota.is_empty()).then(|| {
        format!(
            "{MARCA_NOTA}Código alrededor de los errores (leído ahora del disco; corrige en ese punto \
             con editar_archivo):\n{}",
            cortar(nota.trim_end(), 2500)
        )
    })
}

/// Comienzo de la nota de constantes dentro de una salida guardada.
pub(crate) const MARCA_CONSTANTES: &str = "\n[harness] Es el cambio n.º";

/// Una edición que repite otra reciente cambiando solo números: afinar constantes a ciegas
/// (SocioNet, 2026-11-28: ocho `sed` sobre la misma línea, 0.5 → 0.8 → … → 0.995).
pub(crate) fn nota_constantes(
    recientes: &[crate::tipos::Evento],
    nombre: &str,
    argumentos: &Value,
) -> Option<String> {
    if !crate::mejoras::activa("constantes") {
        return None;
    }
    let edita = nombre == "editar_archivo"
        || (nombre == "bash"
            && argumentos["comando"]
                .as_str()
                .is_some_and(|c| c.contains("sed -i") || c.contains("perl -pi")));
    if !edita {
        return None;
    }
    // Cada número (con sus decimales) vale un solo `#`: 0.9 y 0.995 tienen la misma forma.
    let sin_numeros = |v: &Value| {
        let mut forma = String::new();
        for c in v.to_string().chars() {
            let en_numero = forma.ends_with('#');
            if c.is_ascii_digit() || (c == '.' && en_numero) {
                if !en_numero {
                    forma.push('#');
                }
            } else {
                forma.push(c);
            }
        }
        forma
    };
    let forma = sin_numeros(argumentos);
    let mut vistas = Vec::new();
    for e in recientes
        .iter()
        .filter(|e| matches!(e.tipo.as_str(), "herramienta" | "fallo_herramienta"))
    {
        let v: Value = serde_json::from_str(&e.contenido).unwrap_or_default();
        let a = &v["argumentos"];
        if v["nombre"] == nombre && sin_numeros(a) == forma && a != argumentos {
            let a = a.to_string();
            if !vistas.contains(&a) {
                vistas.push(a);
            }
        }
    }
    (vistas.len() >= 2).then(|| {
        format!(
            "{MARCA_CONSTANTES} {} seguido que solo varía números en la misma edición. Probar valores \
             a ciegas no converge: lee el código que usa ese valor y la fórmula que produce el \
             resultado, y decide el cambio con ese cálculo (o corrige la fórmula si el error está ahí).",
            vistas.len() + 1
        )
    })
}

/// Une `nuevo` al final de `previo` sin pegar dos líneas cuando `previo` no termina en salto de línea
/// (el modelo suele mandar las partes sin él: 2 de los 3 anexos reales vistos el 2026-12-12 quedaban
/// como `}/// comentario`). Devuelve también si hubo que agregar el salto, para avisarle al modelo.
fn unir_anexo(previo: &str, nuevo: &str) -> (String, bool) {
    let falta = !previo.is_empty()
        && !nuevo.is_empty()
        && !previo.ends_with('\n')
        && !nuevo.starts_with(['\n', '\r']);
    (
        format!("{previo}{}{nuevo}", if falta { "\n" } else { "" }),
        falta,
    )
}

/// Termina cuando alguien pide cancelar la tarea `id`; si no, no termina nunca.
async fn esperar_cancelacion(db: &Almacen, id: &str) {
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        if db.cancelacion_pedida(id).unwrap_or(false) {
            return;
        }
    }
}

/// Tokens de salida que caben en `plazo` a `velocidad` tok/s, con margen para el prefill y la variación.
/// Tokens de salida (sin contar el razonamiento) para el paso que sigue a una respuesta cortada: alcanzan para una
/// llamada corta o unas 100 líneas de `escribir_archivo`, que es lo que pide la guía del corte.
const TOPE_TRAS_CORTE: u32 = 4096;

fn tope_por_plazo(velocidad: f64, plazo: Duration) -> u32 {
    let segundos = plazo.as_secs_f64() - 20.0;
    (velocidad * segundos * 0.85).clamp(512.0, f64::from(u32::MAX)) as u32
}

/// `contrato_intermedio`: el hito (porcentaje de pasos usados) en que toca probar el contrato, o `None`: una vez al
/// cruzar el 50 % y otra al cruzar el 75 %. `previos` = hitos ya probados.
fn hito_contrato(paso: u32, max_pasos: u32, previos: &[u64]) -> Option<u64> {
    let hito = if paso * 4 >= max_pasos * 3 {
        75
    } else if paso * 2 >= max_pasos {
        50
    } else {
        return None;
    };
    (!previos.contains(&hito)).then_some(hito)
}

/// Colapsa espacios (como `norm`) y reemplaza cada secuencia contigua de dígitos ASCII por `#`,
/// para detectar comprobaciones que solo cambian números (p. ej. rutas temporales `base2.sqlite` → `base75.sqlite`).
pub(crate) fn normalizar_comprobacion_sin_digitos(x: &str) -> String {
    let mut out = String::with_capacity(x.len());
    let mut en_digitos = false;
    for c in x.split_whitespace().collect::<Vec<_>>().join(" ").chars() {
        if c.is_ascii_digit() {
            if !en_digitos {
                out.push('#');
                en_digitos = true;
            }
        } else {
            en_digitos = false;
            out.push(c);
        }
    }
    out
}

/// Un paso reciente visto por `cierre_oportuno` (del más reciente al más antiguo).
#[derive(Debug, Clone)]
pub(crate) struct PasoComprobacion {
    pub verde: bool,
    pub edicion: bool,
    pub comprobacion: bool,
    pub comando: String,
}

/// Qué dio una comprobación, en pocas palabras, o `None` si no se reconoce. Suma todas las suites: la última línea de
/// `cargo test` suele ser la de los doc-tests y citarla («0 passed») diría que no corrió nada (90 de 694 en verde).
fn resultado_de_comprobacion(comando: &str, salida: &str) -> Option<String> {
    let texto = crate::experiencia::texto_de_comprobacion(salida);
    let c = crate::contexto::leer_comprobacion_con_comando(comando, &texto);
    if c.pasan + c.fallan > 0 {
        return Some(format!("{} pruebas pasan, {} fallan", c.pasan, c.fallan));
    }
    let compila = texto
        .lines()
        .any(|l| l.trim_start().starts_with("Finished "));
    (compila && !c.corrio_pruebas && c.errores == 0).then(|| "compila sin errores".to_owned())
}

/// Texto con que se rechaza una comprobación que no aportaría nada: cuántas veces seguidas va y qué dio la última que sí
/// corrió. Con el mismo texto el modelo repite la misma llamada (2026-12-12: 5 rechazos idénticos seguidos).
/// El pedido al motor se cortó porque llegó el plazo de la tarea: el plazo del pedido es el tiempo que le quedaba.
/// En la corrida de Pampa del 19-12, el turno 2 de «mundo» terminó así y su resultado decía «El motor falló y no
/// pude seguir. Vuelve a enviar el mensaje», texto que quedó en el resumen de cierre que ve el turno siguiente.
fn plazo_agotado_en_motor(causa: &str, ahora: i64, limite: i64) -> bool {
    let por_tiempo = ["timed out", "timeout", "deadline has elapsed"]
        .iter()
        .any(|t| causa.to_lowercase().contains(t));
    por_tiempo && ahora + 2 >= limite
}

fn rechazo_comprobacion(recientes: &[crate::tipos::Evento], cmd: &str, porque: &str) -> String {
    let eventos: Vec<(bool, Value)> = recientes
        .iter()
        .filter_map(|e| {
            Some((
                e.tipo == "herramienta",
                serde_json::from_str(&e.contenido).ok()?,
            ))
        })
        .collect();
    let n = 1 + eventos
        .iter()
        .take_while(|(_, v)| v["motivo"] == "comprobacion_redundante")
        .count();
    // Se cita lo que dio esta misma comprobación: con otra más reciente en medio (una prueba suelta tras
    // la suite), el rechazo de la suite decía «1 pruebas pasan» (tareas largas del 18-12).
    let comprobaciones: Vec<(&str, &str)> = eventos
        .iter()
        .filter(|(ok, v)| *ok && v["nombre"] == "bash")
        .filter_map(|(_, v)| Some((v["argumentos"]["comando"].as_str()?, v["salida"].as_str()?)))
        .filter(|(comando, _)| crate::contexto::es_comprobacion_pub(comando))
        .collect();
    let esqueleto = esqueleto_comprobacion(cmd);
    let dio = comprobaciones
        .iter()
        .find(|(comando, _)| esqueleto_comprobacion(comando) == esqueleto)
        .or_else(|| comprobaciones.first())
        .and_then(|(comando, salida)| resultado_de_comprobacion(comando, salida))
        .map(|r| format!(" (resultado: {r})"))
        .unwrap_or_default();
    if n == 1 || !crate::mejoras::activa("repeticion_escalada") {
        format!(
            "No la corrí: {porque}{dio}. Si falta algo de la especificación, impleméntalo; si ya está todo, finaliza \
             con un resumen."
        )
    } else {
        format!(
            "Rechazo n.º {n}: no la corrí y no la voy a correr mientras no cambies código: {porque}{dio}. Tu siguiente \
             respuesta debe ser el resumen final sin llamar herramientas, o una edición de lo que falte."
        )
    }
}

/// Devuelve `true` si el comando `cmd` (normalizado en espacios) ya pasó en verde desde el último
/// cambio de código sin ningún fallo de comprobación posterior, aunque otra comprobación distinta
/// (p. ej. `cargo test && ls ...`) se haya intercalado en medio.
pub(crate) fn comprobacion_exacta_ya_paso_sin_edicion(
    pasos: &[PasoComprobacion],
    cmd: &str,
) -> bool {
    let norm = |x: &str| x.split_whitespace().collect::<Vec<_>>().join(" ");
    let objetivo = norm(cmd);
    for p in pasos {
        if p.edicion {
            break;
        }
        if !p.comprobacion {
            continue;
        }
        if !p.verde {
            break;
        }
        if norm(&p.comando) == objetivo {
            return true;
        }
    }
    false
}

/// Cuenta comprobaciones `bash` verdes consecutivas equivalentes a `cmd` (mismo esqueleto sin
/// dígitos ni flags de verbosidad/formato como `-q`/`-v`/`--nocapture` ni pipes de recorte
/// `| head`/`| tail`), recorriendo desde el evento más reciente hacia atrás hasta el primer cambio
/// de código o comprobación fallida.
pub(crate) fn contar_comprobaciones_verdes_equivalentes(
    pasos: &[PasoComprobacion],
    cmd: &str,
) -> usize {
    let objetivo = esqueleto_comprobacion(cmd);
    let mut cuenta = 0;
    for p in pasos {
        if p.edicion {
            break;
        }
        if !p.comprobacion {
            continue;
        }
        if !p.verde {
            break;
        }
        if esqueleto_comprobacion(&p.comando) != objetivo {
            break;
        }
        cuenta += 1;
    }
    cuenta
}

/// Esqueleto canónico de un comando de comprobación: quita dígitos (rutas temporales), redirección
/// `2>&1`, pipes cosméticos (`| head`/`| tail`) y flags solo de formato (`-q`, `-v`, `-vv`,
/// `--quiet`, `--verbose`, `--nocapture`, `-s`) para cortar alternancias `pytest -q` ↔ `pytest -v`.
pub(crate) fn esqueleto_comprobacion(cmd: &str) -> String {
    let base = cmd
        .split_once(" | head")
        .or_else(|| cmd.split_once(" | tail"))
        .or_else(|| cmd.split_once("| head"))
        .or_else(|| cmd.split_once("| tail"))
        .map_or(cmd, |(izq, _)| izq);
    let limpio = base
        .split_whitespace()
        .filter(|tok| {
            !matches!(
                *tok,
                "-q" | "-v"
                    | "-vv"
                    | "-vvv"
                    | "--quiet"
                    | "--verbose"
                    | "--nocapture"
                    | "-s"
                    | "2>&1"
                    | "--"
            )
        })
        // Un argumento que es solo un número elige qué se prueba (`correr.py 05` y `correr.py 08` son etapas distintas):
        // se conserva. En la corrida del 16-12 se rechazó recorrer las etapas una por una como si fueran la misma
        // comprobación con otra ruta temporal.
        .map(|tok| {
            if tok.bytes().all(|b| b.is_ascii_digit()) {
                tok.to_owned()
            } else {
                normalizar_comprobacion_sin_digitos(tok)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    limpio
}

#[cfg(test)]
mod pruebas_chequeo_cargo {
    use super::resumen_cargo_check as r;

    #[test]
    fn nota_compilacion_error_de_red_o_linker_indica_entorno_sin_editar_archivo() {
        let dir = std::env::temp_dir();
        let red = "error: failed to get `serde` from `https://crates.io/...`\n  \
                   failed to download from `https://crates.io/...`\n  \
                   Could not resolve host: crates.io\n  \
                   error: could not compile `demo` (bin `demo`) due to previous error\n";
        let nota = super::nota_compilacion(&dir, "cargo check", red);
        assert!(
            nota.contains("entorno") || nota.contains("dependencias") || nota.contains("red"),
            "debe indicar problema de entorno: {nota}"
        );
        assert!(
            !nota.contains("editar_archivo"),
            "no debe sugerir editar_archivo: {nota}"
        );

        let linker = "error: linking with `cc` failed: exit status: 1\n  \
                      = note: /usr/bin/ld: cannot find -lonnxruntime\n  \
                      = note: unable to find library -lonnxruntime\n";
        let nota = super::nota_compilacion(&dir, "cargo check", linker);
        assert!(
            nota.contains("entorno") || nota.contains("enlace") || nota.contains("linker"),
            "{nota}"
        );
        assert!(!nota.contains("editar_archivo"), "{nota}");
    }

    #[test]
    fn nota_compilacion_error_cargo_sin_red_ni_could_not_compile_indica_entorno() {
        let dir = std::env::temp_dir();
        // Error puro de red/dependencias de Cargo en la jaula (sin red): NUNCA emite
        // `error: could not compile`.
        let red = "error: failed to get `serde` as a dependency of package `demo v0.1.0`\n  \
                   failed to download from `https://crates.io/...`\n  \
                   Could not resolve host: crates.io\n";
        let nota = super::nota_compilacion(&dir, "cargo check", red);
        assert!(
            nota.contains("entorno") || nota.contains("dependencias") || nota.contains("red"),
            "debe indicar problema de entorno: {nota}"
        );
        assert!(
            !nota.contains("compila sin errores"),
            "no debe decir que compila: {nota}"
        );
        assert!(
            !nota.contains("editar_archivo"),
            "no debe sugerir editar_archivo: {nota}"
        );
    }

    #[test]
    fn nota_compilacion_salida_limpia_sigue_diciendo_compila_sin_errores() {
        let dir = std::env::temp_dir();
        let limpia = "warning: env ORT_LIB_LOCATION unused\nFinished dev\n";
        let nota = super::nota_compilacion(&dir, "cargo check", limpia);
        assert!(nota.contains("compila sin errores"), "{nota}");
    }

    #[test]
    fn nota_compilacion_error_de_codigo_conserva_editar_archivo() {
        let dir = std::env::temp_dir();
        let codigo =
            "src/a.rs:9:13: error[E0308]: mismatched types: expected `u64`, found `&str`\n";
        let nota = super::nota_compilacion(&dir, "cargo check", codigo);
        assert!(nota.contains("editar_archivo"), "{nota}");
        assert!(!nota.contains("entorno"), "{nota}");
    }

    #[test]
    fn resume_errores_ignora_advertencias_y_acota() {
        let salida = "    Checking demo v0.1.0\nsrc/a.rs:3:5: warning: unused variable: `x`\n\
                      src/a.rs:9:13: error[E0308]: mismatched types: expected `u64`, found `&str`\n\
                      error: could not compile `demo` (lib) due to 1 previous error\n";
        let n = r(salida, false).unwrap();
        assert!(
            n.contains("1 error ") && n.contains("E0308") && !n.contains("unused variable"),
            "{n}"
        );
        assert!(n.contains("termínalo antes de corregir"));
        let muchos: String = (0..10)
            .map(|i| format!("src/b.rs:{i}:1: error[E0425]: cannot find value `v{i}`\n"))
            .collect();
        let n = r(&muchos, false).unwrap();
        assert!(
            n.contains("10 errores") && n.contains("… y 4 más") && !n.contains("`v7`"),
            "{n}"
        );
        assert!(
            r("    Checking demo\n    Finished `dev` profile\n", true)
                .unwrap()
                .contains("compila sin errores")
        );
        assert!(
            r("error: failed to parse manifest at Cargo.toml\n", false)
                .unwrap()
                .contains("falló: error: failed to parse manifest")
        );
        // proyecto a medio armar (falta el archivo del binario): sin nota, es ruido
        assert_eq!(
            r(
                "error: can't find bin `mdlite` at path `./src/main.rs`\n",
                false
            ),
            None
        );
    }
}

#[cfg(test)]
mod pruebas_hito_contrato {
    use super::hito_contrato as h;

    #[test]
    fn prueba_una_vez_por_hito() {
        assert_eq!(h(10, 90, &[]), None);
        assert_eq!(h(45, 90, &[]), Some(50));
        assert_eq!(h(50, 90, &[50]), None);
        assert_eq!(h(68, 90, &[50]), Some(75));
        assert_eq!(h(80, 90, &[75, 50]), None);
    }
}

#[cfg(test)]
mod pruebas_comprobacion_equivalente {
    use super::{
        PasoComprobacion, contar_comprobaciones_verdes_equivalentes as c,
        normalizar_comprobacion_sin_digitos as n,
    };

    #[test]
    fn normalizar_colapsa_espacios_y_reemplaza_digitos() {
        assert_eq!(n("run tmp/base2.sqlite"), n("run tmp/base75.sqlite"));
        assert_eq!(n("  cargo   test  --lib  "), "cargo test --lib");
        assert_ne!(n("cargo test"), n("cargo check"));
        assert_ne!(n("run tmp/base2.sqlite"), n("run tmp/base2.sqlite.bak"));
    }

    #[test]
    fn cuenta_equivalentes_desde_lo_mas_reciente_hasta_primer_cambio() {
        let cmd = "run tmp/base76.sqlite";
        let verde = |comando: &str| PasoComprobacion {
            verde: true,
            edicion: false,
            comprobacion: true,
            comando: comando.to_owned(),
        };
        let edicion = PasoComprobacion {
            verde: true,
            edicion: true,
            comprobacion: false,
            comando: String::new(),
        };
        let fallo = PasoComprobacion {
            verde: false,
            edicion: false,
            comprobacion: true,
            comando: "run tmp/base1.sqlite".to_owned(),
        };
        // 3 verdes numeradas consecutivas sin ediciones -> dispara (>= 3)
        let p = vec![
            verde("run tmp/base3.sqlite"),
            verde("run tmp/base2.sqlite"),
            verde("run tmp/base1.sqlite"),
        ];
        assert_eq!(c(&p, cmd), 3);
        // con solo 2 -> no dispara
        let p2 = vec![verde("run tmp/base2.sqlite"), verde("run tmp/base1.sqlite")];
        assert_eq!(c(&p2, cmd), 2);
        // edición de código entre medio -> reinicia el conteo
        let p3 = vec![
            verde("run tmp/base3.sqlite"),
            edicion,
            verde("run tmp/base1.sqlite"),
        ];
        assert_eq!(c(&p3, cmd), 1);
        // fallo entre medio -> reinicia
        let p4 = vec![
            verde("run tmp/base3.sqlite"),
            fallo,
            verde("run tmp/base1.sqlite"),
        ];
        assert_eq!(c(&p4, cmd), 1);
        // un número suelto elige qué se prueba: recorrer etapas no es repetir la misma comprobación
        let etapas = vec![
            verde("python3 tests/correr.py 07 2>&1 | tail -5"),
            verde("python3 tests/correr.py 06 2>&1 | tail -5"),
            verde("python3 tests/correr.py 05 2>&1 | tail -5"),
        ];
        assert_eq!(c(&etapas, "python3 tests/correr.py 08 2>&1 | tail -5"), 0);
        assert_eq!(c(&etapas, "python3 tests/correr.py 07 2>&1 | tail -5"), 1);
        // comprobación distinta (otro esqueleto) corta la racha
        let p5 = vec![
            verde("run tmp/base3.sqlite"),
            verde("cargo test"),
            verde("run tmp/base1.sqlite"),
        ];
        assert_eq!(c(&p5, cmd), 1);
        // lecturas intermedias (sin editar código) no rompen la racha de comprobaciones numeradas
        let lectura = PasoComprobacion {
            verde: true,
            edicion: false,
            comprobacion: false,
            comando: String::new(),
        };
        let p6 = vec![
            verde("run tmp/base4.sqlite"),
            lectura.clone(),
            verde("run tmp/base3.sqlite"),
            lectura,
            verde("run tmp/base2.sqlite"),
        ];
        assert_eq!(c(&p6, cmd), 3);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn anexar_no_pega_la_parte_nueva_a_la_ultima_linea() {
        assert_eq!(
            unir_anexo("a = 1", "b = 2\n"),
            ("a = 1\nb = 2\n".into(), true)
        );
        assert_eq!(
            unir_anexo("a = 1\n", "b = 2"),
            ("a = 1\nb = 2".into(), false)
        );
        assert_eq!(
            unir_anexo("a = 1", "\nb = 2"),
            ("a = 1\nb = 2".into(), false)
        );
        assert_eq!(unir_anexo("", "b"), ("b".into(), false));
    }

    #[test]
    fn una_pausa_pedida_por_el_comando_no_es_quedarse_quieto() {
        assert_eq!(quieto_de("cargo test | tail -5"), Duration::from_secs(20));
        assert_eq!(
            quieto_de("for i in 1 2; do sleep 5; done"),
            Duration::from_secs(20)
        );
        assert_eq!(
            quieto_de("sleep 3; sleep 60; tail /tmp/r"),
            Duration::from_secs(65)
        );
    }

    #[test]
    fn el_tope_de_salida_cabe_en_el_plazo() {
        // A 30 tok/s, 8.448 tokens tardan 282 s: no caben en 300 s con prefill.
        let tope = tope_por_plazo(30.0, Duration::from_secs(300));
        assert!(tope < 8448 && f64::from(tope) / 30.0 < 280.0, "{tope}");
        // A 65 tok/s el tope normal cabe y no se toca.
        assert!(tope_por_plazo(65.0, Duration::from_secs(300)) > 8448);
        assert_eq!(tope_por_plazo(1.0, Duration::from_secs(30)), 512);
    }

    #[test]
    fn la_nota_de_repeticion_escala_con_las_veces() {
        assert_eq!(nota_repeticion(&[], false), None);
        let una = nota_repeticion(&[41], false).unwrap();
        assert!(
            una.contains("#41") && !una.contains("cambia de estrategia"),
            "{una}"
        );
        let tres = nota_repeticion(&[45, 41], false).unwrap();
        assert!(
            tres.contains("#45") && tres.contains("vez n.º 3") && tres.contains("editar_archivo"),
            "{tres}"
        );
        assert!(
            !nota_repeticion(&[45, 41], true)
                .unwrap()
                .contains("editar_archivo")
        );
    }

    #[test]
    fn la_forma_de_la_salida_ignora_duraciones_e_hilos_pero_no_conteos() {
        let a = "Finished `test` profile in 0.23s\nthread 'x' (1470213) panicked at src/outbox.rs:146:9:\n\
                 test result: FAILED. 5 passed; 1 failed; finished in 0.06s";
        let b = "Finished `test` profile in 0.16s\nthread 'x' (1470299) panicked at src/outbox.rs:146:9:\n\
                 test result: FAILED. 5 passed; 1 failed; finished in 1.2s";
        assert_eq!(forma_salida(a), forma_salida(b));
        let c = b.replace("5 passed; 1 failed", "6 passed; 0 failed");
        assert_ne!(forma_salida(a), forma_salida(&c));
        assert_ne!(
            forma_salida("src/a.rs:146:9"),
            forma_salida("src/a.rs:150:9")
        );
        assert_ne!(forma_salida("HTTP (404)"), forma_salida("HTTP (500)"));
        assert_eq!(forma_salida("v0.1.0 x2 12ms"), "v0.1.0 x2 #s");
    }

    #[test]
    fn encuentra_errores_de_rustc_gcc_y_python_y_muestra_su_codigo() {
        let rustc = "warning: unused\n  --> src/a.rs:1:1\nerror[E0425]: cannot find value\n  --> src/a.rs:4:5\n   |\n";
        assert_eq!(
            super::ubicaciones_de_error(rustc),
            vec![("src/a.rs".to_owned(), 4)]
        );
        let gcc = "main.c:12:5: error: expected ';'\nmain.c:3:1: warning: x\n";
        assert_eq!(
            super::ubicaciones_de_error(gcc),
            vec![("main.c".to_owned(), 12)]
        );
        let py = "Traceback (most recent call last):\n  File \"/usr/lib/x.py\", line 9, in f\n  File \"calc.py\", line 2, in <module>\nZeroDivisionError\n";
        assert!(super::ubicaciones_de_error(py).contains(&("calc.py".to_owned(), 2)));
        let pampa = "FALLA 02_expresiones/02_resto.pampa: salida [], se esperaba ['1']; errores inesperados: \
                     ['se cayó en pampa/interprete.py:632 en expr: IndexError: tuple index out of range']";
        assert_eq!(
            super::ubicaciones_de_error(pampa),
            vec![("pampa/interprete.py".to_owned(), 632)]
        );
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        let codigo: String = (1..=10).map(|n| format!("linea {n}\n")).collect();
        std::fs::write(dir.path().join("src/a.rs"), codigo).unwrap();
        let nota = super::contexto_de_errores(dir.path(), rustc).unwrap();
        assert!(
            nota.contains("--- src/a.rs:4") && nota.contains("→    4│ linea 4"),
            "{nota}"
        );
        assert!(
            nota.contains("1│ linea 1") && nota.contains("7│ linea 7") && !nota.contains("linea 8"),
            "{nota}"
        );
        // Fuera del proyecto o inexistente: nada.
        assert!(
            super::contexto_de_errores(dir.path(), "error: x\n --> ../../etc/passwd:1:1\n")
                .is_none()
        );
        assert!(super::contexto_de_errores(dir.path(), "todo bien\n").is_none());
    }

    #[test]
    fn la_nota_de_llaves_salta_con_echo_o_sed_al_final_y_no_con_otros_comandos() {
        let b = |c: &str| json!({ "comando": c });
        assert!(nota_llaves("bash", &b("echo \"}\" >> src/society.rs && cargo test")).is_some());
        assert!(nota_llaves("bash", &b("sed -i '$ d' src/a.rs && cargo build")).is_some());
        assert!(nota_llaves("bash", &b("cargo build 2>&1 | head")).is_none());
        assert!(nota_llaves("bash", &b("sed -i '73d' src/a.rs")).is_none());
    }

    #[test]
    fn la_nota_de_constantes_salta_a_la_tercera_variante_numerica() {
        let paso = |id: i64, cmd: &str| crate::tipos::Evento {
            id,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: "herramienta".into(),
            contenido: json!({"nombre":"bash","argumentos":{"comando":cmd}}).to_string(),
            fecha: 0,
        };
        let sed =
            |a: &str, b: &str| format!("sed -i 's/x = {a};/x = {b};/' src/a.rs && cargo build");
        let actual = json!({"comando": sed("0.9", "0.95")});
        let una = [paso(3, &sed("0.8", "0.9"))];
        assert!(nota_constantes(&una, "bash", &actual).is_none());
        let dos = [
            paso(5, &sed("0.8", "0.9")),
            paso(3, &sed("0.5", "0.8")),
            paso(1, "grep -n x src/a.rs"),
        ];
        let nota = nota_constantes(&dos, "bash", &actual).unwrap();
        assert!(nota.contains("n.º 3") && nota.contains("fórmula"), "{nota}");
        // Leer rangos distintos no es editar: no cuenta.
        let lecturas = [paso(3, "sed -n '1,20p' a"), paso(1, "sed -n '20,40p' a")];
        assert!(
            nota_constantes(&lecturas, "bash", &json!({"comando":"sed -n '40,60p' a"})).is_none()
        );
    }

    #[test]
    fn el_corte_sin_ruta_culpa_al_razonamiento_cuando_lo_hubo() {
        let g = guia_corte_con(
            &json!({"tokens": 8448, "lineas": 0, "razonamiento": 21000}),
            3,
            false,
        );
        assert!(
            g.contains("antes de que empezara la llamada") && g.contains("~21000 caracteres"),
            "{g}"
        );
        assert!(
            g.contains("corte n.º 3") && !g.contains("~40 líneas"),
            "{g}"
        );
        let sin = guia_corte_con(
            &json!({"tokens": 8448, "lineas": 0, "razonamiento": 50}),
            1,
            false,
        );
        assert!(
            !sin.contains("razonamiento") && sin.contains("anexar:true"),
            "{sin}"
        );
    }

    #[test]
    fn el_corte_de_un_archivo_largo_guarda_sus_lineas_completas() {
        let parcial: String = (0..30)
            .map(|i| format!("linea_{i} = {i}\n"))
            .collect::<String>()
            + "linea_30 = ";
        let args = json!({"herramienta": "escribir_archivo", "tokens": 7964, "ruta": "pampa/__init__.py",
            "contenido_parcial": parcial, "anexar": false});
        let (nuevos, nota) = super::rescate_de_corte(&args).expect("rescata");
        let contenido = nuevos["contenido"].as_str().unwrap();
        assert_eq!(
            contenido.lines().count(),
            30,
            "la línea a medias queda fuera"
        );
        assert!(contenido.ends_with("linea_29 = 29\n"));
        assert_eq!(nuevos["ruta"], "pampa/__init__.py");
        assert_eq!(nuevos["anexar"], false);
        assert!(
            nota.contains("30 líneas")
                && nota.contains("«linea_29 = 29»")
                && nota.contains("anexar:true")
        );
        // Poco escrito, sin ruta o sin contenido: corte de siempre.
        let poco = json!({"ruta": "a.py", "contenido_parcial": "x = 1\ny = 2\n"});
        assert!(super::rescate_de_corte(&poco).is_none());
        assert!(super::rescate_de_corte(&json!({"contenido_parcial": parcial})).is_none());
        assert!(super::rescate_de_corte(&json!({"ruta": "a.py"})).is_none());
    }

    #[test]
    fn guia_corte_honesta_no_inventa_escribir_archivo_con_evidencia_real() {
        // Evidencia real: SocioNet cavtodo-a S45 (corte a 8789 tokens con 3574 chars de razonamiento,
        // sin herramienta ni ruta porque InklingParser descartó el bucle degenerado en length).
        let args = json!({"herramienta": "", "tokens": 8789, "lineas": 0, "razonamiento": 3574});

        let honesta = guia_corte_con(&args, 1, true);
        assert!(
            honesta.contains("sin producir una llamada")
                && honesta.contains("Probablemente repetiste texto")
                && honesta.contains("acción corta y distinta"),
            "{honesta}"
        );
        assert!(
            !honesta.contains("escribir_archivo") && !honesta.contains("anexar:true"),
            "no debe inventar escribir_archivo ni tramos de 100 líneas: {honesta}"
        );

        // Con `guia_corte_honesta` apagado (perfil MVP), la salida sigue idéntica a la anterior.
        let mvp = guia_corte_con(&args, 1, false);
        assert!(
            mvp.contains("antes de que empezara la llamada")
                && mvp.contains("escribir_archivo")
                && mvp.contains("anexar:true"),
            "{mvp}"
        );

        // Si la llamada sí tenía herramienta explícita (`escribir_archivo`), la guía sigue dando anexar:true.
        let explicita = guia_corte_con(
            &json!({"herramienta": "escribir_archivo", "tokens": 8192, "lineas": 0}),
            1,
            true,
        );
        assert!(explicita.contains("anexar:true"), "{explicita}");
    }

    #[test]
    fn la_guia_del_corte_dice_donde_quedo_y_cuanto_escribir() {
        let g = guia_corte(
            &json!({"tokens": 8448, "ruta": "src/a.rs", "lineas": 600}),
            1,
        );
        assert!(
            g.contains("~600 líneas de src/a.rs") && g.contains("~200 líneas"),
            "{g}"
        );
        assert!(!g.contains("seguido"));
    }
}

#[cfg(test)]
mod pruebas_path_toolchains {
    use super::*;

    #[test]
    fn cargo_se_agrega_sin_borrar_el_venv() {
        let p = path_con_cargo("/v/bin:/usr/bin:/bin", "/h/.cargo/bin");
        assert_eq!(p, "/h/.cargo/bin:/v/bin:/usr/bin:/bin");
        assert_eq!(path_con_cargo(&p, "/h/.cargo/bin"), p, "no se duplica");
        assert_eq!(path_con_cargo("", "/c"), "/c:/usr/bin:/bin");
    }

    #[test]
    fn con_toolchains_conserva_el_path_del_aislamiento() {
        let home = std::env::var("HOME").unwrap();
        if !std::path::Path::new(&home)
            .join(".cargo/bin/cargo")
            .is_file()
        {
            return; // sin cargo no hay nada que reescribir
        }
        let argv: Vec<String> = [
            "bwrap",
            "--chdir",
            "/p",
            "--clearenv",
            "--setenv",
            "PATH",
            "/venv/bin:/usr/bin:/bin",
            "--",
            "/bin/bash",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let out = con_toolchains(argv);
        let i = out
            .windows(2)
            .position(|w| w[0] == "--setenv" && w[1] == "PATH")
            .unwrap();
        assert!(
            out[i + 2].split(':').any(|x| x == "/venv/bin"),
            "{}",
            out[i + 2]
        );
        assert!(
            out[i + 2].starts_with(&format!("{home}/.cargo/bin:")),
            "{}",
            out[i + 2]
        );
        let clearenv = out.iter().position(|a| a == "--clearenv").unwrap();
        let fin = out.iter().position(|a| a == "--").unwrap();
        for var in ["RUSTUP_HOME", "CARGO_HOME", "RUSTUP_TOOLCHAIN"] {
            let pos = out
                .windows(2)
                .position(|w| w[0] == "--setenv" && w[1] == var)
                .unwrap_or_else(|| panic!("falta --setenv {var}"));
            assert!(
                pos > clearenv && pos < fin,
                "--setenv {var} ({pos}) debe ir entre --clearenv ({clearenv}) y -- ({fin})"
            );
        }
    }
}

#[cfg(test)]
mod pruebas_texto_para_modelo {
    use super::texto_para_modelo_si;

    #[test]
    fn la_nota_del_harness_y_los_errores_quedan_sin_ruta_absoluta() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("kvlite_qwen4_35b-aa-1");
        std::fs::create_dir_all(&p).unwrap();
        let ruta = p.display().to_string();
        let mut nota = format!(
            "creado: ./src/http.rs\n[harness] Compilé el proyecto por ti y NO compila:\nerror: can't find bin `kvlite` at path `{ruta}/src/main.rs`\n"
        );
        texto_para_modelo_si(&mut nota, &p, true);
        assert!(
            !nota.contains(&ruta) && nota.contains("at path `./src/main.rs`"),
            "{nota}"
        );
        let mut error = format!(
            "exit status: 101.\n   Compiling kvlite v0.1.0 ({ruta})\n    Finished in 1.25s"
        );
        texto_para_modelo_si(&mut error, &p, true);
        assert!(
            !error.contains(&ruta)
                && error.contains("Compiling kvlite v0.1.0 (.)")
                && error.contains("Xs"),
            "{error}"
        );
        let mut sin = format!("x {ruta}");
        texto_para_modelo_si(&mut sin, &p, false);
        assert!(
            sin.contains(&ruta),
            "fuera del modo determinista no se toca"
        );
    }
}

/// Detecta un ciclo alternante de período 2: `huellas_recientes` (más reciente primero,
/// `[h0, h1, h2, h3]`) muestra la alternancia exacta `A, B, A, B` y la llamada actual
/// intenta `A` una 3.ª vez en ese patrón. Función pura, sin efectos.
pub(crate) fn es_ciclo_alternante(huellas_recientes: &[String], huella_actual: &str) -> bool {
    huellas_recientes.len() >= 4
        && huellas_recientes[0] != huellas_recientes[1]
        && huellas_recientes[0] == huellas_recientes[2]
        && huellas_recientes[1] == huellas_recientes[3]
        && huella_actual == huellas_recientes[1]
}

/// Acota el plazo de una herramienta individual: `bash` a 120 s (una prueba colgada no debe
/// consumir el plazo completo del worker, medido en v44-r1: 300 s perdidos en 1 llamada);
/// el resto de herramientas conservan el plazo restante. Función pura, sin efectos.
pub(crate) fn plazo_herramienta(nombre: &str, restante: Duration) -> Duration {
    if nombre == "bash" {
        restante.min(Duration::from_secs(120))
    } else {
        restante
    }
}

#[cfg(test)]
mod pruebas_plazo_herramienta {
    use super::plazo_herramienta;
    use std::time::Duration;

    #[test]
    fn bash_se_acota_a_120_s() {
        assert_eq!(
            plazo_herramienta("bash", Duration::from_secs(300)),
            Duration::from_secs(120)
        );
        assert_eq!(
            plazo_herramienta("bash", Duration::from_secs(45)),
            Duration::from_secs(45)
        );
        assert_eq!(
            plazo_herramienta("leer_archivo", Duration::from_secs(300)),
            Duration::from_secs(300)
        );
    }
}

#[cfg(test)]
mod pruebas_ciclo_alternante {
    use super::es_ciclo_alternante;

    #[test]
    fn detecta_ciclo_de_periodo_2() {
        // Bug medido en `reparador_motor_agente`: `bash` de consulta y edición idéntica
        // alternándose 20+ veces (A, B, A, B, ...) sin que el freno de período 1 lo viera.
        let h = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Más reciente primero: [B, A, B, A] y el modelo intenta `A` una 3.ª vez.
        assert!(es_ciclo_alternante(&h(&["B", "A", "B", "A"]), "A"));
        // Intentar `B` o `C` no es el cierre del ciclo.
        assert!(!es_ciclo_alternante(&h(&["B", "A", "B", "A"]), "B"));
        assert!(!es_ciclo_alternante(&h(&["B", "A", "B", "A"]), "C"));
        // Repetición consecutiva (período 1) no es ciclo alternante.
        assert!(!es_ciclo_alternante(&h(&["A", "A", "A", "A"]), "A"));
        // Con solo 3 pasos recientes no hay evidencia de alternancia.
        assert!(!es_ciclo_alternante(&h(&["B", "A", "B"]), "A"));
        assert!(!es_ciclo_alternante(&[], "A"));
    }
}

/// Decide si al cerrar una tarea conviene indexar la memoria (cargar E5 ONNX en CPU ~5 s).
/// Solo si la memoria está activa Y alguna mejora que la consume está encendida; en el MVP
/// (`rag_reranker`/`experiencia` apagados) `buscar_memoria`/`buscar_conocimiento` indexan
/// perezosamente cuando se llaman, así que indexar en cada cierre es tiempo perdido.
pub(crate) fn debe_indexar_al_cierre(memoria_activa: bool) -> bool {
    memoria_activa
        && (crate::mejoras::activa("rag_reranker") || crate::mejoras::activa("experiencia"))
}

#[cfg(test)]
mod pruebas_debe_indexar_al_cierre {
    use super::*;

    #[test]
    fn debe_indexar_al_cierre_falso_con_memoria_apagada() {
        assert!(!debe_indexar_al_cierre(false));
    }
}

#[cfg(test)]
mod pruebas_seguridad_ronda2 {
    use super::*;

    #[test]
    fn s1_contexto_de_errores_no_exfiltra_archivos_protegidos_ni_git() {
        let dir = tempfile::tempdir().unwrap();
        let raiz = dir.path().canonicalize().unwrap();
        std::fs::write(raiz.join(".env"), "SECRETO_SUPER=NO_FILTRAR\n").unwrap();
        std::fs::write(raiz.join("priv.key"), "BEGIN PRIVATE KEY\n").unwrap();
        std::fs::create_dir_all(raiz.join(".git")).unwrap();
        std::fs::write(raiz.join(".git/credentials"), "https://u:pass@host\n").unwrap();
        std::fs::create_dir_all(raiz.join("src")).unwrap();
        std::fs::write(raiz.join("src/main.rs"), "fn main() {\n    let x = 1;\n}\n").unwrap();

        let salida_ataque =
            ".env:1:1: error: fake\npriv.key:1:1: error: fake\n.git/credentials:1:1: error: fake\n";
        assert!(
            contexto_de_errores(&raiz, salida_ataque).is_none(),
            "S1: contexto_de_errores nunca debe leer .env, *.key ni .git/*"
        );

        let salida_normal = "src/main.rs:2:5: error: tipo inválido\n";
        let ctx = contexto_de_errores(&raiz, salida_normal).expect("debe mostrar src/main.rs");
        assert!(ctx.contains("let x = 1;"), "{ctx}");
        assert!(!ctx.contains("SECRETO_SUPER"));
    }
}

#[cfg(test)]
mod pruebas_repeticion_consecutiva {
    use crate::tipos::Evento;
    use serde_json::json;

    fn ev(tipo: &str, contenido: serde_json::Value) -> Evento {
        Evento {
            id: 1,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: contenido.to_string(),
            fecha: 0,
        }
    }

    #[test]
    fn dos_fallos_misma_huella_son_repeticion() {
        let pasos = vec![
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
        ];
        assert!(super::es_repeticion_consecutiva(&pasos, "h1"));
    }

    #[test]
    fn rechazos_previos_no_ejecutados_no_rompen_la_repeticion() {
        let pasos = vec![
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "repeticion_consecutiva"}),
            ),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "repeticion_consecutiva"}),
            ),
        ];
        assert!(super::es_repeticion_consecutiva(&pasos, "h1"));
    }

    #[test]
    fn edicion_en_medio_rompe_la_repeticion() {
        let pasos = vec![
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
            ev("herramienta", json!({"huella": "h2", "motivo": "ok"})),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
        ];
        assert!(!super::es_repeticion_consecutiva(&pasos, "h1"));
    }

    #[test]
    fn hito_corta_la_repeticion() {
        let pasos = vec![
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
            ev("hito", json!({"hito": "avance"})),
            ev(
                "fallo_herramienta",
                json!({"huella": "h1", "motivo": "fallo"}),
            ),
        ];
        assert!(!super::es_repeticion_consecutiva(&pasos, "h1"));
    }

    #[test]
    fn detecta_truncado_xml_en_argumentos() {
        let args = json!({
            "anexar": true,
            "contenido": "texto = \"<tool_call><function=otro><parameter=x>a"
        });
        let nota = super::nota_etiquetas_xml_herramienta("escribir_archivo", &args).unwrap();
        assert!(
            nota.contains("cortado") && nota.contains("`<parameter=x>`"),
            "{nota}"
        );
        assert!(
            super::nota_etiquetas_xml_herramienta(
                "escribir_archivo",
                &json!({"contenido": "print('hola')"})
            )
            .is_none()
        );
        let con_heredoc = json!({"comando": "python3 - <<'E'\ncaso = '<function=bash>\\n<parameter=comando>echo \"hola\""});
        assert!(super::nota_etiquetas_xml_herramienta("bash", &con_heredoc).is_some());
    }

    #[test]
    fn un_archivo_completo_que_menciona_las_etiquetas_no_es_un_corte() {
        // Los tres pueden fallar por otra causa (un `SyntaxError` propio): mandar a partir etiquetas sería un mal consejo.
        for contenido in [
            "INICIO = \"<tool_call>\"\n\ndef f(x:\n    return x.startswith(INICIO)\n",
            "patron = re.compile(r'<parameter=([^>]+)>')\nfoo(",
            "caso = \"<function=a><parameter=b>1</parameter></function>\"\nprint(caso",
        ] {
            assert_eq!(
                super::nota_etiquetas_xml_herramienta(
                    "escribir_archivo",
                    &json!({"contenido": contenido})
                ),
                None,
                "{contenido}"
            );
        }
    }

    #[test]
    fn un_pedido_cortado_por_el_plazo_de_la_tarea_no_es_una_falla_del_motor() {
        let causa = "error sending request for url (http://127.0.0.1:8090/v1/chat/completions): operation timed out";
        // Corrida del 19-12: el error llegó en el mismo segundo del límite.
        assert!(super::plazo_agotado_en_motor(
            causa,
            1_797_708_673,
            1_797_708_673
        ));
        assert!(super::plazo_agotado_en_motor(
            causa,
            1_797_708_672,
            1_797_708_673
        ));
        // Con tiempo de sobra, o sin ser un plazo, sigue siendo una falla del motor.
        assert!(!super::plazo_agotado_en_motor(
            causa,
            1_797_708_000,
            1_797_708_673
        ));
        assert!(!super::plazo_agotado_en_motor(
            "error sending request: connection refused",
            1_797_708_673,
            1_797_708_673
        ));
    }

    #[test]
    fn el_rechazo_de_una_comprobacion_repetida_se_numera_y_cita_lo_que_ya_dio() {
        let verde = ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": "cargo test"},
                   "salida": "running 2 tests\ntest result: ok. 2 passed; 0 failed\n\n   Doc-tests kv\n\nrunning 0 tests\n\n\
                              test result: ok. 0 passed; 0 failed\n[harness] una nota"}),
        );
        let rechazo = || {
            ev(
                "fallo_herramienta",
                json!({"nombre": "bash", "argumentos": {"comando": "cargo test"}, "motivo": "comprobacion_redundante",
                       "error": "No la corrí"}),
            )
        };
        let primero =
            super::rechazo_comprobacion(std::slice::from_ref(&verde), "cargo test", "es la misma");
        assert!(
            primero.starts_with("No la corrí: es la misma (resultado: 2 pruebas pasan, 0 fallan)."),
            "{primero}"
        );
        let tercero = super::rechazo_comprobacion(
            &[rechazo(), rechazo(), verde],
            "cargo test",
            "es la misma",
        );
        assert!(
            tercero.starts_with("Rechazo n.º 3: no la corrí")
                && tercero.contains("2 pruebas pasan"),
            "{tercero}"
        );
        // Con una prueba suelta más reciente, el rechazo de la suite cita lo que dio la suite.
        let suite = ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": "python3 -m unittest discover -s tests -t ."},
                   "salida": "...\n----------------------------------------------------------------------\nRan 3 tests in 0.000s\n\nOK\n"}),
        );
        let suelta = ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": "python3 -m unittest tests.test_informe.Informe.test_sin_ventas"},
                   "salida": ".\n----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nOK\n"}),
        );
        let de_la_suite = super::rechazo_comprobacion(
            &[suelta, suite],
            "python3 -m unittest discover -s tests -t .",
            "es la misma",
        );
        assert!(
            de_la_suite.contains("(resultado: 3 pruebas pasan"),
            "{de_la_suite}"
        );
        let resultado = super::resultado_de_comprobacion;
        assert_eq!(
            resultado("cargo build", "    Finished `dev` profile in 0.2s").as_deref(),
            Some("compila sin errores")
        );
        // Sin nada seguro que citar se calla: «0 passed» o una línea suelta confundirían más que ayudar.
        assert_eq!(
            resultado(
                "cargo test 2>&1 | tail -3",
                "test result: ok. 0 passed; 0 failed"
            ),
            None
        );
        assert_eq!(resultado("cargo test && echo done", "done"), None);
    }

    #[test]
    fn resumen_fallo_previo_extrae_excepcion_real_e_ignora_bloqueos() {
        let pasos = vec![
            ev(
                "fallo_herramienta",
                json!({
                    "huella": "h1",
                    "motivo": "repeticion_consecutiva",
                    "error": "Rechazo n.º 1..."
                }),
            ),
            ev(
                "fallo_herramienta",
                json!({
                    "huella": "h1",
                    "error": "exit status: 1.\nstdout:\n\nstderr:\nTraceback (most recent call last):\n  File \"<stdin>\", line 6, in <module>\nNameError: name 'src' is not defined\n"
                }),
            ),
        ];
        assert_eq!(
            super::resumen_fallo_previo_huella(&pasos, "h1").as_deref(),
            Some("NameError: name 'src' is not defined")
        );
    }

    #[test]
    fn acotar_salida_bash_conserva_cola_con_failed() {
        let mut s = String::from("inicio_test_suite\n");
        for i in 0..400 {
            s.push_str(&format!(
                "linea_ruido_{i:04} 0123456789abcdef0123456789abcdef\n"
            ));
        }
        s.push_str("AssertionError: fallo_final_importante\nFAILED (failures=1)\n");
        let out = super::acotar_salida("bash", &s);
        assert!(out.len() <= super::MAX_SALIDA_HERRAMIENTA + 64);
        assert!(out.contains("inicio_test_suite"), "debe conservar cabeza");
        assert!(
            out.contains("FAILED (failures=1)"),
            "debe conservar cola: {out}"
        );
        assert!(out.contains("omitidos"), "debe indicar omisión central");
    }

    #[test]
    fn comprobacion_exacta_detecta_alternancia_con_variante_sin_edicion() {
        let pasos = vec![
            super::PasoComprobacion {
                verde: true,
                edicion: false,
                comprobacion: true,
                comando:
                    "cargo build --release 2>&1 && cargo test 2>&1 && ls target/release/acortador"
                        .into(),
            },
            super::PasoComprobacion {
                verde: true,
                edicion: false,
                comprobacion: true,
                comando: "cargo build --release 2>&1 && cargo test 2>&1".into(),
            },
        ];
        assert!(super::comprobacion_exacta_ya_paso_sin_edicion(
            &pasos,
            "cargo build --release 2>&1 && cargo test 2>&1"
        ));
        // Si hubo edición en medio, debe permitirse volver a correrla.
        let con_edicion = vec![
            super::PasoComprobacion {
                verde: true,
                edicion: true,
                comprobacion: false,
                comando: String::new(),
            },
            pasos[1].clone(),
        ];
        assert!(!super::comprobacion_exacta_ya_paso_sin_edicion(
            &con_edicion,
            "cargo build --release 2>&1 && cargo test 2>&1"
        ));
    }
}
