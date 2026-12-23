//! Capa orientada a objetos (OOP) del harness, diseñada por Inkling v4 y fusionada
//! con `harness-lite-rs` y Laya V1 (`Sistema 1`, plazo <= 50 ms).
//!
//! Separa mediante traits polimórficos (`Send + Sync`):
//! - `modelo::Modelo`: capacidades y presupuesto de contexto intercambiables por modelo.
//! - `memoria::Memoria` / `MemoriaHeredada`: jerarquía `Global -> Proyecto -> Sesión -> Turno`
//!   con revisiones numeradas, aislamiento estricto de proyecto y sombreado por especificidad.
//! - `selector::SelectorSistema1`: decisión conjunta de razonamiento (R0-R3) y selección de
//!   recuerdo (máx. 2 candidatos) en <= 50 ms, con adaptador `SelectorAdaptativo` y puente
//!   `SelectorLayaOnnx` cuando compila con `--features laya-piloto`.
//! - `dialecto::Dialecto`: cómo escribe cada familia de modelos su razonamiento y sus llamadas; las lleva a una sola forma.
//! - `harness::HarnessOop`: valida en Rust toda propuesta del selector y degrada con seguridad.

pub mod adaptador_regimen;
pub mod adaptador_regimen_v2;
pub mod aduana;
pub mod conductas;
pub mod control_memoria;
pub mod credito;
pub mod dialecto;
pub mod efecto_jepa;
pub mod efecto_mundo;
pub mod errores_rustc;
pub mod harness;
pub mod herramientas;
pub mod jepa;
pub mod jepa_trazas;
pub mod laboratorio;
pub mod latente;
pub mod memoria;
pub mod modelo;
pub mod mundo;
pub mod nucleo;
pub mod razonamiento;
pub mod razonamiento_historial;
pub mod selector;

pub use aduana::{
    AduanaExterna, ClasificadorHigieneExterna, ClasificadorHigieneLaya,
    ClasificadorHigieneSimulado, EvaluacionSemantica, InformeAduana, MARCA_ADUANA_CUARENTENA,
    MARCA_ADUANA_EXTERNA, MARCA_DATOS_EXTERNOS_FIN, MARCA_DATOS_EXTERNOS_INICIO, MotorLayaHigiene,
    MotorLayaSimulado, NivelRiesgoExterno, OrigenEvidencia, PLAZO_ADUANA_DEFECTO_MS,
    PLAZO_ADUANA_MAX_MS, RastreadorTaintTurno, VeredictoAduana, contiene_marca_externa,
    es_evento_corroboracion_sandbox, esta_en_cuarentena,
};
pub use conductas::{
    CadenaInyectoresRazonamiento, CajaConductas, CanalInyeccion, Conducta, DiseccionadorEstandar,
    DiseccionadorRazonamiento, EtiquetaRL, EvaluadorPoliticaEstandar, EvaluadorPoliticaRL,
    EvidenciaExperiencia, FabricaConductas, HallazgoRazonamiento, InformeConductasRL,
    IntervencionRazonamiento, InyectorAdaptativoMotor, InyectorContrafactualRL,
    InyectorRazonamiento, InyectorUniversalPrompt, MIN_TAREAS_PATRON_ESTABLE, ModoRazonamiento,
    OrigenExperiencia, ParDpoConductual, PasoTrazaRazonamiento, PatronTemporal,
    PlantillaAlineacionJuez, PlantillaConducta, PlantillaHerramientasLimpias,
    PlantillaRazonamientoProductivo, PlantillaVerificacionHonesta, PoliticaObjetivoRL,
    PropiedadHabilidad, PuntajePoliticaRL, RecetaCajaConductas, RecetaConducta,
    ResumenTrayectoriaRL, VENTANA_TAREAS_DEFECTO, analizar_almacen_y_actualizar_caja,
    calcular_ventajas_grpo, construir_pares_dpo, evaluar_intervencion_en_vivo,
    formatear_informe_texto, ruta_caja_conductas,
};
pub use harness::{
    Guardia, GuardiaRepeticion, GuardiaVetos, HarnessOop, Herramienta, RegistroHerramientas,
    ResultadoTurnoOop, TurnoOop,
};
pub use herramientas::{
    CajaHerramientas, ConstructorHerramienta, ContextoHerramienta, EspecificacionHerramienta,
    FabricaCajas, FiltroAlias, FiltroCoercionTipos, FiltroHerramienta, FiltroHigieneExterna,
    FiltroSalidaAcotada, FiltroSoloLectura, FiltroValidacionSchema, HerramientaFabricaCajas,
    HerramientaFuncion, ParametroHerramienta, PiezaComoHerramienta, PiezaHerramienta,
    PlantillaArchivoProyecto, PlantillaComandoAcotado, PlantillaHerramienta, PlantillaMacro,
    PlantillaTexto, RecetaCaja, RecetaHerramienta, ResumenPiezaCaja, TipoParametro,
    filtros_estandar,
};
pub use laboratorio::{
    ArchivoCambiado, CambiosLaboratorio, EjecutorSubcontexto, EjecutorTrabajadorEfimero,
    EntornoLabEfimero, EstadoArchivoCambio, HerramientaLaboratorioEfimero, InformeLaboratorio,
    LaboratorioEfimero, ModoPromocion, ResultadoSubcontexto, SolicitudLaboratorio,
};
pub use latente::{
    ControladorLatente, ControladorLatenteAdaptativo, ControladorLatenteFijo,
    ControladorLatenteNulo, DirectivaLatente, FaseLatente, PerfilLatente,
};
pub use memoria::{Ambito, Memoria, MemoriaHeredada, Recuerdo};
pub use modelo::{CapacidadesModelo, CapacidadesMotor, Modelo, ModeloLocalStrata, ModeloSimulado};
pub use nucleo::{
    AlcanceNucleo, AlmacenNucleo, Cabeza, CandidatoPuntaje, CierreTareaNucleo, Decision,
    Estrategia, FilaCandidato, FilaDiscreta, InformeCiclo, ModeloDiscreto, ModeloPuntuador, Nucleo,
    NucleoAprendido, NucleoReglas, NucleoSoloRegistrar, PoliticaDiscreta, PoliticaModeloDiscreto,
    Puntaje, PuntuadorCandidato, PuntuadorModelo, RasgosPaso, RegistroCabeza, ResultadoPuntuacion,
};
pub use razonamiento::{
    NivelRazon, clasificar_pedido_razonamiento, decidir_razonamiento_adaptativo,
};
pub use selector::{
    EstadoTurno, ResultadoSelector, SelectorAdaptativo, SelectorLayaSimulado, SelectorReglas,
    SelectorSistema1,
};
