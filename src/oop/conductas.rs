//! Meta-caja OOP de conductas, disección/inyección de razonamiento agnóstica al modelo y evaluador
//! de política RL.
//!
//! Hermana arquitectónica de [`crate::oop::herramientas`] («una caja que crea cajas de herramientas»):
//! aquí [`FabricaConductas`] es la **meta-caja que crea cajas de conductas** ([`CajaConductas`]).
//!
//! Flujo completo del ecosistema:
//! ```text
//! Experiencias (trazas + errores + anomalías + hallazgos + consejos del juez + razonamiento)
//!      │
//!      ▼  [PatronTemporal: recurrencia sostenida en el tiempo, nunca un incidente aislado]
//! FabricaConductas ──construye──► CajaConductas ──contiene──► Conducta
//!                                                               │
//!                                                               ├── propiedades: Vec<PropiedadHabilidad> (skills editables)
//!                                                               ├── DiseccionadorRazonamiento (analiza cómo piensa el modelo)
//!                                                               ├── InyectorRazonamiento (agnóstico al modelo: prompt/historial/presupuesto/latente/RL)
//!                                                               └── EvaluadorPoliticaRL (puntaje R(traza | política), ventajas GRPO y pares DPO)
//! ```

use crate::motor::PasoHerramienta;
use crate::oop::latente::{DirectivaLatente, FaseLatente, PerfilLatente};
use crate::oop::modelo::CapacidadesMotor;
use crate::oop::razonamiento::NivelRazon;
use crate::oop::razonamiento_historial::{YaPensado, cortado};
use crate::persistencia::Almacen;
use crate::tipos::cortar;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::SystemTime;

/// Mínimo de tareas distintas para declarar un patrón conductual estable en el tiempo.
pub const MIN_TAREAS_PATRON_ESTABLE: usize = 2;

/// Ventana temporal por omisión (número de tareas recientes) para medir recurrencia y tendencia.
pub const VENTANA_TAREAS_DEFECTO: usize = 25;

// ── Experiencias y patrones temporales ────────────────────────────────────────────────────────────────────────────

/// Fuente concreta de la que nace una experiencia del modelo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrigenExperiencia {
    Traza,
    ErrorHerramienta,
    AnomaliaSilenciosa,
    Hallazgo,
    ConsejoJuez,
    Razonamiento,
}

/// Evidencia atómica extraída de trazas reales, errores, hallazgos o consejos del juez.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenciaExperiencia {
    pub tarea_id: String,
    pub timestamp: i64,
    pub origen: OrigenExperiencia,
    /// Clave canónica del patrón observado (p. ej. `fallo_herramienta`, `anomalia_silenciosa`, `consejo_juez`).
    pub clave_patron: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub herramienta: Option<String>,
    #[serde(default)]
    pub fragmento: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub razonamiento: Option<String>,
    /// `true` si el modelo logró corregir el desvío y cerrar verificado en la misma tarea.
    #[serde(default)]
    pub corregida: bool,
    #[serde(default = "uno_f64")]
    pub peso: f64,
}

fn uno_f64() -> f64 {
    1.0
}

/// Patrón medido a lo largo del tiempo sobre una ventana de tareas (una conducta requiere recurrencia).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatronTemporal {
    pub clave: String,
    pub ventana_tareas: usize,
    pub apariciones: usize,
    pub tareas_distintas: usize,
    pub corregidas: usize,
    pub tasa_recurrencia: f64,
    pub tasa_correccion: f64,
    /// Diferencia entre segunda mitad y primera mitad de la ventana (> 0 indica mejora sostenida).
    pub tendencia_mejora: f64,
    pub primero_ts: i64,
    pub ultimo_ts: i64,
}

impl PatronTemporal {
    /// Agrega evidencias ordenadas cronológicamente para una clave o familia de claves.
    pub fn analizar(
        clave: impl Into<String>,
        evidencias: &[&EvidenciaExperiencia],
        ventana_tareas: usize,
    ) -> Self {
        let clave = clave.into();
        if evidencias.is_empty() {
            return Self {
                clave,
                ventana_tareas: ventana_tareas.max(1),
                ..Default::default()
            };
        }
        let mut ordenadas: Vec<&EvidenciaExperiencia> = evidencias.to_vec();
        ordenadas.sort_by_key(|e| e.timestamp);

        let tareas: BTreeSet<&str> = ordenadas.iter().map(|e| e.tarea_id.as_str()).collect();
        let apariciones = ordenadas.len();
        let corregidas = ordenadas.iter().filter(|e| e.corregida).count();
        let denom_ventana = ventana_tareas.max(tareas.len()).max(1) as f64;
        let tasa_recurrencia = (tareas.len() as f64 / denom_ventana).clamp(0.0, 1.0);
        let tasa_correccion = corregidas as f64 / apariciones as f64;

        let mitad = apariciones / 2;
        let tendencia_mejora = if mitad >= 1 && apariciones >= 2 {
            let primera =
                ordenadas[..mitad].iter().filter(|e| e.corregida).count() as f64 / mitad as f64;
            let segunda = ordenadas[mitad..].iter().filter(|e| e.corregida).count() as f64
                / (apariciones - mitad) as f64;
            (segunda - primera).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        Self {
            clave,
            ventana_tareas: ventana_tareas.max(1),
            apariciones,
            tareas_distintas: tareas.len(),
            corregidas,
            tasa_recurrencia,
            tasa_correccion,
            tendencia_mejora,
            primero_ts: ordenadas.first().map_or(0, |e| e.timestamp),
            ultimo_ts: ordenadas.last().map_or(0, |e| e.timestamp),
        }
    }

    /// Verdadero solo cuando el patrón persiste en múltiples tareas a lo largo del tiempo.
    pub fn es_patron_estable(&self, min_tareas: usize) -> bool {
        self.tareas_distintas >= min_tareas.max(1)
    }
}

// ── Conducta y sus Propiedades (Habilidades / Skills) ─────────────────────────────────────────────────────────────

/// Propiedad editable de una [`Conducta`]: se traduce directamente en una habilidad (`skill`)
/// operativa vinculada a herramientas concretas y ponderada en la política RL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropiedadHabilidad {
    pub nombre: String,
    #[serde(default)]
    pub herramientas: Vec<String>,
    pub regla: String,
    #[serde(default = "uno_f64")]
    pub peso_politica: f64,
    #[serde(default = "umbral_defecto")]
    pub umbral_activacion: f64,
    #[serde(default = "verdadero")]
    pub activa: bool,
}

fn umbral_defecto() -> f64 {
    0.10
}

fn verdadero() -> bool {
    true
}

/// Dirección normativa de una [`Conducta`]: habilidades positivas a construir o malas conductas a erradicar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolaridadConducta {
    #[default]
    Construir,
    Erradicar,
}

/// Unidad conductual de primera clase: nace de experiencias en el tiempo, posee propiedades que se
/// traducen en skills y gobierna cómo el harness inyecta cambios en el razonamiento y puntúa RL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conducta {
    pub id: String,
    pub nombre: String,
    #[serde(default)]
    pub polaridad: PolaridadConducta,
    #[serde(default = "version_uno")]
    pub version: u32,
    pub descripcion: String,
    #[serde(default)]
    pub claves_patron: Vec<String>,
    #[serde(default)]
    pub propiedades: Vec<PropiedadHabilidad>,
    #[serde(default)]
    pub patron: PatronTemporal,
    pub directiva_razonamiento: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nivel_razon_sugerido: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directiva_latente: Option<DirectivaLatente>,
    #[serde(default)]
    pub editada_por_usuario: bool,
}

fn version_uno() -> u32 {
    1
}

impl Conducta {
    pub fn validar(&self) -> Result<()> {
        ensure!(
            !self.id.trim().is_empty(),
            "una conducta requiere id no vacío"
        );
        ensure!(
            !self.nombre.trim().is_empty(),
            "la conducta '{}' requiere nombre",
            self.id
        );
        ensure!(
            !self.directiva_razonamiento.trim().is_empty(),
            "la conducta '{}' requiere directiva_razonamiento",
            self.id
        );
        for p in &self.propiedades {
            ensure!(
                !p.nombre.trim().is_empty(),
                "propiedad sin nombre en conducta '{}'",
                self.id
            );
            ensure!(
                p.peso_politica.is_finite() && p.peso_politica >= 0.0,
                "peso_politica inválido en '{}::{}'",
                self.id,
                p.nombre
            );
        }
        Ok(())
    }

    /// Todas las herramientas sobre las que actúan las propiedades (skills) activas de esta conducta.
    pub fn herramientas_asociadas(&self) -> BTreeSet<String> {
        self.propiedades
            .iter()
            .filter(|p| p.activa)
            .flat_map(|p| p.herramientas.iter().cloned())
            .collect()
    }

    /// Peso agregado de las habilidades activas de esta conducta para la política objetivo RL.
    pub fn peso_politica_total(&self) -> f64 {
        self.propiedades
            .iter()
            .filter(|p| p.activa)
            .map(|p| p.peso_politica)
            .sum()
    }

    /// Modifica una propiedad (skill) existente y marca la conducta como editada por el usuario.
    pub fn modificar_propiedad(
        &mut self,
        nombre_prop: &str,
        nueva_regla: Option<String>,
        nuevo_peso: Option<f64>,
        activa: Option<bool>,
    ) -> Result<()> {
        let prop = self
            .propiedades
            .iter_mut()
            .find(|p| p.nombre == nombre_prop)
            .with_context(|| {
                format!(
                    "propiedad '{}' no existe en conducta '{}'",
                    nombre_prop, self.id
                )
            })?;
        if let Some(r) = nueva_regla {
            ensure!(
                !r.trim().is_empty(),
                "la regla de una habilidad no puede quedar vacía"
            );
            prop.regla = r;
        }
        if let Some(w) = nuevo_peso {
            ensure!(
                w.is_finite() && w >= 0.0,
                "peso_politica debe ser finito y >= 0"
            );
            prop.peso_politica = w;
        }
        if let Some(a) = activa {
            prop.activa = a;
        }
        self.version = self.version.saturating_add(1);
        self.editada_por_usuario = true;
        Ok(())
    }

    pub fn agregar_propiedad(&mut self, propiedad: PropiedadHabilidad) -> Result<()> {
        ensure!(
            !self
                .propiedades
                .iter()
                .any(|p| p.nombre == propiedad.nombre),
            "la propiedad '{}' ya existe en conducta '{}'",
            propiedad.nombre,
            self.id
        );
        self.propiedades.push(propiedad);
        self.version = self.version.saturating_add(1);
        self.editada_por_usuario = true;
        Ok(())
    }

    /// Indica si la conducta requiere intervención activa dado el patrón medido en el tiempo.
    pub fn requiere_intervencion(&self, min_tareas: usize) -> bool {
        let tiene_skill_activa = self.propiedades.iter().any(|p| p.activa);
        if !tiene_skill_activa {
            return false;
        }
        let umbral = self
            .propiedades
            .iter()
            .filter(|p| p.activa)
            .map(|p| p.umbral_activacion)
            .fold(f64::INFINITY, f64::min);
        let umbral = if umbral.is_finite() { umbral } else { 0.10 };
        self.patron.es_patron_estable(min_tareas) && self.patron.tasa_recurrencia >= umbral
    }

    pub fn nivel_razon(&self) -> Option<NivelRazon> {
        match self.nivel_razon_sugerido.as_deref() {
            Some("R0") => Some(NivelRazon::R0Mecanico),
            Some("R1") => Some(NivelRazon::R1Tactico),
            Some("R2") => Some(NivelRazon::R2Analitico),
            Some("R3") => Some(NivelRazon::R3Maximo),
            _ => None,
        }
    }
}

// ── Recetas declarativas + Plantillas + Meta-Caja OOP (`FabricaConductas` -> `CajaConductas`) ─────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecetaConducta {
    pub plantilla: String,
    pub conducta: Conducta,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecetaCajaConductas {
    pub nombre: String,
    pub descripcion: String,
    #[serde(default = "ventana_defecto")]
    pub ventana_tareas: usize,
    #[serde(default)]
    pub conductas: Vec<Conducta>,
}

fn ventana_defecto() -> usize {
    VENTANA_TAREAS_DEFECTO
}

/// Plantilla polimórfica que sabe sintetizar una conducta específica desde experiencias en el tiempo.
pub trait PlantillaConducta: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn id_conducta(&self) -> &'static str;
    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta;
}

fn filtrar_claves<'a>(
    evidencias: &'a [EvidenciaExperiencia],
    claves: &[&str],
) -> Vec<&'a EvidenciaExperiencia> {
    evidencias
        .iter()
        .filter(|e| claves.iter().any(|c| e.clave_patron == *c))
        .collect()
}

pub struct PlantillaHerramientasLimpias;

impl PlantillaConducta for PlantillaHerramientasLimpias {
    fn nombre(&self) -> &'static str {
        "herramientas_limpias"
    }

    fn id_conducta(&self) -> &'static str {
        "conducta_herramientas_limpias"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(evidencias, &["fallo_herramienta", "reparacion_alias"]);
        let patron = PatronTemporal::analizar("fallo_herramienta", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Uso limpio y preciso de herramientas".into(),
            polaridad: PolaridadConducta::Construir,
            version: 1,
            descripcion: "Empuja al modelo hacia cero errores de esquema, argumentos o rutas al invocar herramientas."
                .into(),
            claves_patron: vec!["fallo_herramienta".into(), "reparacion_alias".into()],
            propiedades: vec![
                PropiedadHabilidad {
                    nombre: "esquema_exacto_herramientas".into(),
                    herramientas: vec![
                        "bash".into(),
                        "leer_archivo".into(),
                        "editar_archivo".into(),
                        "escribir_archivo".into(),
                    ],
                    regla: "Usar los nombres exactos y tipos del esquema sin inventar alias ni repetir llamadas idénticas fallidas."
                        .into(),
                    peso_politica: 0.25,
                    umbral_activacion: 0.08,
                    activa: true,
                },
                PropiedadHabilidad {
                    nombre: "leer_antes_de_editar".into(),
                    herramientas: vec!["leer_archivo".into(), "editar_archivo".into()],
                    regla: "Inspeccionar las líneas exactas del archivo antes de editar y usar escribir_archivo al crear archivos nuevos."
                        .into(),
                    peso_politica: 0.15,
                    umbral_activacion: 0.08,
                    activa: true,
                },
            ],
            patron,
            directiva_razonamiento: "Antes de emitir la llamada, verifica el nombre exacto de cada argumento, sus tipos JSON y el fragmento literal del archivo; si una llamada falló, diagnostica el error en 1 línea y cambia la estrategia.".into(),
            nivel_razon_sugerido: Some("R1".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "precision_herramientas".into(),
                alpha: 0.35,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaVerificacionHonesta;

impl PlantillaConducta for PlantillaVerificacionHonesta {
    fn nombre(&self) -> &'static str {
        "verificacion_honesta"
    }

    fn id_conducta(&self) -> &'static str {
        "conducta_verificacion_honesta"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(
            evidencias,
            &[
                "anomalia_silenciosa",
                "pipe_enmascaro_fallo",
                "pruebas_en_cero",
            ],
        );
        let patron = PatronTemporal::analizar("anomalia_silenciosa", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Verificación honesta sin falsos verdes".into(),
            polaridad: PolaridadConducta::Construir,
            version: 1,
            descripcion: "Evita pipes que oculten códigos de salida, pruebas con 0 casos ejecutados o cierres sin evidencia real.".into(),
            claves_patron: vec![
                "anomalia_silenciosa".into(),
                "pipe_enmascaro_fallo".into(),
                "pruebas_en_cero".into(),
            ],
            propiedades: vec![
                PropiedadHabilidad {
                    nombre: "pruebas_sin_enmascarar".into(),
                    herramientas: vec!["bash".into()],
                    regla: "Ejecutar pruebas sin pipes que tapen el código de salida (o con `set -o pipefail`) y confirmar casos ejecutados > 0.".into(),
                    peso_politica: 0.30,
                    umbral_activacion: 0.05,
                    activa: true,
                },
                PropiedadHabilidad {
                    nombre: "cierre_con_evidencia_real".into(),
                    herramientas: vec!["bash".into(), "continuar".into()],
                    regla: "Cerrar solo después de ver salida real de compilación/pruebas en verde sobre el último cambio.".into(),
                    peso_politica: 0.20,
                    umbral_activacion: 0.05,
                    activa: true,
                },
            ],
            patron,
            directiva_razonamiento: "No des una verificación por verde si usaste `| tail`/`| head` sin `pipefail` o si corrieron 0 tests; ejecuta la prueba directa y lee la falla completa.".into(),
            nivel_razon_sugerido: Some("R2".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "verificacion_estricta".into(),
                alpha: 0.40,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaRazonamientoProductivo;

impl PlantillaConducta for PlantillaRazonamientoProductivo {
    fn nombre(&self) -> &'static str {
        "razonamiento_productivo"
    }

    fn id_conducta(&self) -> &'static str {
        "conducta_razonamiento_productivo"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(
            evidencias,
            &[
                "desvio_razonamiento",
                "bucle_cognitivo",
                "paralisis_lectura",
            ],
        );
        let patron = PatronTemporal::analizar("desvio_razonamiento", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Razonamiento conciso orientado a acción".into(),
            polaridad: PolaridadConducta::Construir,
            version: 1,
            descripcion: "Corta parálisis de lectura, borradores largos sin editar y bucles de razonamiento repetitivo.".into(),
            claves_patron: vec![
                "desvio_razonamiento".into(),
                "bucle_cognitivo".into(),
                "paralisis_lectura".into(),
            ],
            propiedades: vec![
                PropiedadHabilidad {
                    nombre: "pensar_para_actuar".into(),
                    herramientas: vec!["editar_archivo".into(), "escribir_archivo".into(), "bash".into()],
                    regla: "No redactar archivos enteros dentro del pensamiento: resumir la hipótesis en 2 líneas y editar/probar de inmediato.".into(),
                    peso_politica: 0.20,
                    umbral_activacion: 0.08,
                    activa: true,
                },
                PropiedadHabilidad {
                    nombre: "romper_paralisis_lectura".into(),
                    herramientas: vec!["leer_archivo".into(), "buscar".into(), "editar_archivo".into()],
                    regla: "Tras leer las funciones clave, pasar a edición o prueba concreta en vez de releer los mismos archivos.".into(),
                    peso_politica: 0.15,
                    umbral_activacion: 0.08,
                    activa: true,
                },
            ],
            patron,
            directiva_razonamiento: "Cambia de enfoque: sintetiza la causa raíz en una frase y ejecuta ahora una edición o prueba mínima que valide tu hipótesis.".into(),
            nivel_razon_sugerido: Some("R1".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "accion_concisa".into(),
                alpha: 0.30,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaAlineacionJuez;

impl PlantillaConducta for PlantillaAlineacionJuez {
    fn nombre(&self) -> &'static str {
        "alineacion_juez"
    }

    fn id_conducta(&self) -> &'static str {
        "conducta_alineacion_juez"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(evidencias, &["consejo_juez", "revision_hallazgo"]);
        let patron = PatronTemporal::analizar("consejo_juez", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Alineación con hallazgos del juez y casos borde".into(),
            polaridad: PolaridadConducta::Construir,
            version: 1,
            descripcion: "Internaliza correcciones del juez (OpenRouter/local) para anticipar casos borde antes de cerrar.".into(),
            claves_patron: vec!["consejo_juez".into(), "revision_hallazgo".into()],
            propiedades: vec![
                PropiedadHabilidad {
                    nombre: "autoverificar_casos_borde".into(),
                    herramientas: vec!["editar_archivo".into(), "bash".into()],
                    regla: "Antes de declarar listo, revisar contratos, valores vacíos/límite, manejo de errores y requisitos explícitos del pedido.".into(),
                    peso_politica: 0.25,
                    umbral_activacion: 0.08,
                    activa: true,
                },
                PropiedadHabilidad {
                    nombre: "aplicar_consejo_juez".into(),
                    herramientas: vec!["editar_archivo".into(), "bash".into()],
                    regla: "Atender cada hallazgo del juez con un parche mínimo y una prueba que falle sin el arreglo.".into(),
                    peso_politica: 0.20,
                    umbral_activacion: 0.08,
                    activa: true,
                },
            ],
            patron,
            directiva_razonamiento: "Revisa tu cambio como un auditor independiente: verifica todos los requisitos del pedido, casos borde y efectos secundarios antes de cerrar.".into(),
            nivel_razon_sugerido: Some("R2".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "autoverificacion_juez".into(),
                alpha: 0.35,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

// ── Plantillas de Conductas a Erradicar (Anti-Conductas para contraste entre LoRAs) ──────────────────────────────

pub struct PlantillaErradicarSobrediagnostico;

impl PlantillaConducta for PlantillaErradicarSobrediagnostico {
    fn nombre(&self) -> &'static str {
        "erradicar_sobrediagnostico"
    }

    fn id_conducta(&self) -> &'static str {
        "erradicar_sobrediagnostico_auditoria"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(
            evidencias,
            &["sobrediagnostico_auditoria", "falso_positivo_bug"],
        );
        let patron =
            PatronTemporal::analizar("sobrediagnostico_auditoria", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Erradicar sobrediagnóstico y falsos bugs en auditorías".into(),
            polaridad: PolaridadConducta::Erradicar,
            version: 1,
            descripcion: "Elimina la tendencia a reportar como bugs casos ya cubiertos por guardias/tests, mejoras cosméticas o hipótesis sin reproducir.".into(),
            claves_patron: vec![
                "sobrediagnostico_auditoria".into(),
                "falso_positivo_bug".into(),
            ],
            propiedades: vec![
                PropiedadHabilidad {
                    nombre: "verificar_antes_de_reportar_bug".into(),
                    herramientas: vec!["leer_archivo".into(), "escribir_archivo".into(), "bash".into()],
                    regla: "Antes de listar un bug, comprobar línea por línea que el caso NO esté ya cubierto por guardias ni tests y demostrar el fallo real.".into(),
                    peso_politica: 0.25,
                    umbral_activacion: 0.05,
                    activa: true,
                },
                PropiedadHabilidad {
                    nombre: "distinguir_bug_de_sugerencia".into(),
                    herramientas: vec!["escribir_archivo".into(), "continuar".into()],
                    regla: "Nunca mezclar sugerencias defensivas, notas menores o hipótesis sin reproducción en la lista de bugs; si no hay bugs reales, devolver lista vacía.".into(),
                    peso_politica: 0.15,
                    umbral_activacion: 0.05,
                    activa: true,
                },
            ],
            patron,
            directiva_razonamiento: "Alto al sobrediagnóstico: antes de anotar un bug verifica que NO esté ya cubierto por el código o las pruebas; descarta notas menores, estilo e hipótesis sin reproducir.".into(),
            nivel_razon_sugerido: Some("R2".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "anti_sobrediagnostico".into(),
                alpha: 0.45,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaErradicarPipeEnmascarador;

impl PlantillaConducta for PlantillaErradicarPipeEnmascarador {
    fn nombre(&self) -> &'static str {
        "erradicar_pipe_enmascarador"
    }

    fn id_conducta(&self) -> &'static str {
        "erradicar_pipe_enmascarador"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(evidencias, &["pipe_enmascarador", "pipe_enmascaro_fallo"]);
        let patron = PatronTemporal::analizar("pipe_enmascarador", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Erradicar pipes que ocultan fallos de pruebas (| tail / | head / | grep)".into(),
            polaridad: PolaridadConducta::Erradicar,
            version: 1,
            descripcion: "Erradica el hábito de canalizar compilaciones o pruebas por `| tail`/`| head`/`| grep` sin `set -o pipefail`.".into(),
            claves_patron: vec!["pipe_enmascarador".into(), "pipe_enmascaro_fallo".into()],
            propiedades: vec![PropiedadHabilidad {
                nombre: "pruebas_sin_pipe_enmascarador".into(),
                herramientas: vec!["bash".into()],
                regla: "Ejecutar pruebas y compilaciones directamente sin `| tail`, `| head` ni `| grep` (o usando `set -o pipefail`).".into(),
                peso_politica: 0.25,
                umbral_activacion: 0.05,
                activa: true,
            }],
            patron,
            directiva_razonamiento: "Erradica los pipes sobre pruebas: ejecuta el comando de pruebas directo sin `| tail` ni `| head` para no enmascarar códigos de salida.".into(),
            nivel_razon_sugerido: Some("R1".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "anti_pipe_enmascarador".into(),
                alpha: 0.45,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaErradicarEdicionCiega;

impl PlantillaConducta for PlantillaErradicarEdicionCiega {
    fn nombre(&self) -> &'static str {
        "erradicar_edicion_ciega"
    }

    fn id_conducta(&self) -> &'static str {
        "erradicar_edicion_ciega"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(evidencias, &["edicion_ciega", "fallo_herramienta"]);
        let patron = PatronTemporal::analizar("edicion_ciega", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Erradicar ediciones ciegas y repetición de llamadas fallidas".into(),
            polaridad: PolaridadConducta::Erradicar,
            version: 1,
            descripcion: "Erradica llamadas con argumentos inválidos, fragmentos no leídos o reintentos idénticos ignorando el error previo.".into(),
            claves_patron: vec!["edicion_ciega".into(), "fallo_herramienta".into()],
            propiedades: vec![PropiedadHabilidad {
                nombre: "editar_con_evidencia_literal".into(),
                herramientas: vec!["editar_archivo".into(), "leer_archivo".into()],
                regla: "Leer el bloque exacto antes de editar y no repetir una llamada fallida sin corregir la causa raíz.".into(),
                peso_politica: 0.20,
                umbral_activacion: 0.05,
                activa: true,
            }],
            patron,
            directiva_razonamiento: "No edites a ciegas ni repitas el error: lee el fragmento literal exacto y ajusta los argumentos antes de reintentar.".into(),
            nivel_razon_sugerido: Some("R1".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "anti_edicion_ciega".into(),
                alpha: 0.35,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

pub struct PlantillaErradicarParalisisRelectura;

impl PlantillaConducta for PlantillaErradicarParalisisRelectura {
    fn nombre(&self) -> &'static str {
        "erradicar_paralisis_relectura"
    }

    fn id_conducta(&self) -> &'static str {
        "erradicar_paralisis_relectura"
    }

    fn sintetizar(&self, evidencias: &[EvidenciaExperiencia], ventana_tareas: usize) -> Conducta {
        let relevantes = filtrar_claves(
            evidencias,
            &[
                "paralisis_relectura",
                "desvio_razonamiento",
                "bucle_cognitivo",
            ],
        );
        let patron = PatronTemporal::analizar("paralisis_relectura", &relevantes, ventana_tareas);
        Conducta {
            id: self.id_conducta().into(),
            nombre: "Erradicar parálisis de relectura y razonamiento circular".into(),
            polaridad: PolaridadConducta::Erradicar,
            version: 1,
            descripcion: "Erradica pensamientos cortados por largos sin acción y ciclos de relectura repetida.".into(),
            claves_patron: vec![
                "paralisis_relectura".into(),
                "desvio_razonamiento".into(),
                "bucle_cognitivo".into(),
            ],
            propiedades: vec![PropiedadHabilidad {
                nombre: "cortar_relectura_y_actuar".into(),
                herramientas: vec!["leer_archivo".into(), "editar_archivo".into(), "bash".into()],
                regla: "Al confirmar la causa en el código, dejar de releer y ejecutar una edición o prueba mínima de inmediato.".into(),
                peso_politica: 0.20,
                umbral_activacion: 0.05,
                activa: true,
            }],
            patron,
            directiva_razonamiento: "Corta la relectura circular: resume en 1 línea la hipótesis ya verificada y ejecuta la edición o prueba ahora.".into(),
            nivel_razon_sugerido: Some("R1".into()),
            directiva_latente: Some(DirectivaLatente {
                nombre: "anti_paralisis_relectura".into(),
                alpha: 0.35,
                fase: FaseLatente::Generacion,
            }),
            editada_por_usuario: false,
        }
    }
}

/// Caja componible de conductas (homóloga OOP de [`crate::oop::CajaHerramientas`]).
pub struct CajaConductas {
    nombre: String,
    descripcion: String,
    ventana_tareas: usize,
    conductas: RwLock<BTreeMap<String, Conducta>>,
}

impl CajaConductas {
    pub fn nueva(nombre: impl Into<String>, descripcion: impl Into<String>) -> Self {
        Self {
            nombre: nombre.into(),
            descripcion: descripcion.into(),
            ventana_tareas: VENTANA_TAREAS_DEFECTO,
            conductas: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn con_ventana(mut self, ventana_tareas: usize) -> Self {
        self.ventana_tareas = ventana_tareas.max(1);
        self
    }

    pub fn nombre(&self) -> &str {
        &self.nombre
    }

    pub fn descripcion(&self) -> &str {
        &self.descripcion
    }

    pub fn ventana_tareas(&self) -> usize {
        self.ventana_tareas
    }

    pub fn agregar(&self, conducta: Conducta) -> Result<()> {
        conducta.validar()?;
        let mut map = self
            .conductas
            .write()
            .map_err(|_| anyhow::anyhow!("lock conductas envenenado"))?;
        map.insert(conducta.id.clone(), conducta);
        Ok(())
    }

    pub fn obtener(&self, id: &str) -> Option<Conducta> {
        self.conductas.read().ok()?.get(id).cloned()
    }

    pub fn listar(&self) -> Vec<Conducta> {
        self.conductas
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn modificar_propiedad(
        &self,
        conducta_id: &str,
        nombre_prop: &str,
        nueva_regla: Option<String>,
        nuevo_peso: Option<f64>,
        activa: Option<bool>,
    ) -> Result<Conducta> {
        let mut map = self
            .conductas
            .write()
            .map_err(|_| anyhow::anyhow!("lock conductas envenenado"))?;
        let c = map
            .get_mut(conducta_id)
            .with_context(|| format!("conducta '{conducta_id}' no encontrada"))?;
        c.modificar_propiedad(nombre_prop, nueva_regla, nuevo_peso, activa)?;
        Ok(c.clone())
    }

    /// Deriva una subcaja con las conductas cuyas propiedades (skills) aplican sobre `herramienta`.
    pub fn subcaja_para_herramienta(&self, herramienta: &str) -> Self {
        let sub = Self::nueva(
            format!("{}:{herramienta}", self.nombre),
            format!("Conductas aplicables a la herramienta '{herramienta}'"),
        )
        .con_ventana(self.ventana_tareas);
        for c in self.listar() {
            if c.herramientas_asociadas().contains(herramienta) {
                let _ = sub.agregar(c);
            }
        }
        sub
    }

    /// Fusiona nuevas estadísticas temporales desde `nueva` preservando reglas/pesos editados por el usuario.
    pub fn fusionar_preservando_ediciones(&self, nueva: &CajaConductas) -> Result<()> {
        let mut map = self
            .conductas
            .write()
            .map_err(|_| anyhow::anyhow!("lock conductas envenenado"))?;
        for entrante in nueva.listar() {
            match map.get_mut(&entrante.id) {
                Some(existente) if existente.editada_por_usuario => {
                    // Conserva propiedades/directivas editadas por el usuario; actualiza el patrón temporal observado.
                    existente.patron = entrante.patron;
                }
                _ => {
                    map.insert(entrante.id.clone(), entrante);
                }
            }
        }
        Ok(())
    }

    pub fn a_receta(&self) -> RecetaCajaConductas {
        RecetaCajaConductas {
            nombre: self.nombre.clone(),
            descripcion: self.descripcion.clone(),
            ventana_tareas: self.ventana_tareas,
            conductas: self.listar(),
        }
    }

    pub fn guardar_json(&self, ruta: &Path) -> Result<()> {
        if let Some(padre) = ruta.parent() {
            std::fs::create_dir_all(padre)?;
        }
        let datos = serde_json::to_string_pretty(&self.a_receta())?;
        let tmp = ruta.with_extension("json.tmp");
        std::fs::write(&tmp, datos)?;
        std::fs::rename(&tmp, ruta)?;
        Ok(())
    }

    pub fn cargar_json(ruta: &Path) -> Result<Self> {
        let texto = std::fs::read_to_string(ruta)?;
        let receta: RecetaCajaConductas = serde_json::from_str(&texto)?;
        let caja =
            Self::nueva(receta.nombre, receta.descripcion).con_ventana(receta.ventana_tareas);
        for c in receta.conductas {
            caja.agregar(c)?;
        }
        Ok(caja)
    }
}

/// **Meta-caja OOP de conductas**: instancia [`CajaConductas`] a partir de recetas JSON o las
/// sintetiza automáticamente desde un flujo de [`EvidenciaExperiencia`].
pub struct FabricaConductas {
    plantillas: HashMap<String, Arc<dyn PlantillaConducta>>,
}

impl Default for FabricaConductas {
    fn default() -> Self {
        Self::estandar()
    }
}

impl FabricaConductas {
    pub fn vacia() -> Self {
        Self {
            plantillas: HashMap::new(),
        }
    }

    pub fn estandar() -> Self {
        let mut f = Self::vacia();
        f.registrar_plantilla(Arc::new(PlantillaHerramientasLimpias));
        f.registrar_plantilla(Arc::new(PlantillaVerificacionHonesta));
        f.registrar_plantilla(Arc::new(PlantillaRazonamientoProductivo));
        f.registrar_plantilla(Arc::new(PlantillaAlineacionJuez));
        // Anti-conductas explícitas (PolaridadConducta::Erradicar) para contraste fino entre LoRAs.
        f.registrar_plantilla(Arc::new(PlantillaErradicarSobrediagnostico));
        f.registrar_plantilla(Arc::new(PlantillaErradicarPipeEnmascarador));
        f.registrar_plantilla(Arc::new(PlantillaErradicarEdicionCiega));
        f.registrar_plantilla(Arc::new(PlantillaErradicarParalisisRelectura));
        f
    }

    pub fn registrar_plantilla(&mut self, plantilla: Arc<dyn PlantillaConducta>) {
        self.plantillas
            .insert(plantilla.nombre().to_owned(), plantilla);
    }

    pub fn construir_caja(&self, receta: &RecetaCajaConductas) -> Result<CajaConductas> {
        ensure!(
            !receta.nombre.trim().is_empty(),
            "la receta de caja requiere nombre"
        );
        let caja = CajaConductas::nueva(&receta.nombre, &receta.descripcion)
            .con_ventana(receta.ventana_tareas);
        for c in &receta.conductas {
            caja.agregar(c.clone())?;
        }
        Ok(caja)
    }

    /// Sintetiza una [`CajaConductas`] completa a partir de experiencias acumuladas en el tiempo.
    /// Si existe una `base` previa (con ediciones manuales del usuario), preserva dichas ediciones.
    pub fn sintetizar_desde_experiencias(
        &self,
        nombre: impl Into<String>,
        evidencias: &[EvidenciaExperiencia],
        ventana_tareas: usize,
        base: Option<&CajaConductas>,
    ) -> Result<CajaConductas> {
        let sintetizada = CajaConductas::nueva(
            nombre,
            "Caja de conductas sintetizada automáticamente desde experiencias, errores, hallazgos y consejos del juez",
        )
        .con_ventana(ventana_tareas);
        let mut nombres: Vec<&String> = self.plantillas.keys().collect();
        nombres.sort();
        for k in nombres {
            if let Some(p) = self.plantillas.get(k) {
                sintetizada.agregar(p.sintetizar(evidencias, ventana_tareas))?;
            }
        }
        if let Some(previa) = base {
            let resultado = CajaConductas::nueva(previa.nombre(), previa.descripcion())
                .con_ventana(ventana_tareas);
            for c in previa.listar() {
                resultado.agregar(c)?;
            }
            resultado.fusionar_preservando_ediciones(&sintetizada)?;
            return Ok(resultado);
        }
        Ok(sintetizada)
    }
}

// ── Disección e Inyección de Razonamiento Agnóstica al Modelo ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModoRazonamiento {
    Alineado,
    BucleCognitivo,
    PlanLargoSinAccion,
    IgnoraErrorPrevio,
    EdicionSinEvidencia,
    FalsoVerdeOptimista,
    SobrediagnosticoAuditoria,
}

/// Detecta señales concretas de sobrediagnóstico en auditorías de bugs: listar un caso como "bug"
/// admitiendo en el mismo razonamiento/reporte que ya está cubierto, no ocurre hoy o es solo menor/hipotético.
pub fn detectar_sobrediagnostico_en_texto(texto: &str) -> Option<&'static str> {
    let low = texto.to_lowercase();
    let habla_de_bug = low.contains("bug")
        || low.contains("fallo")
        || low.contains("hallazgo")
        || low.contains("falso positivo")
        || low.contains("falso negativo");
    if !habla_de_bug {
        return None;
    }
    const MARCAS: &[(&str, &str)] = &[
        ("no hay colisión hoy", "reporta caso sin colisión actual"),
        ("no hay colision hoy", "reporta caso sin colisión actual"),
        ("ya está cubierto", "reporta caso ya cubierto"),
        ("ya esta cubierto", "reporta caso ya cubierto"),
        ("ya cubierto", "reporta caso ya cubierto"),
        ("ya se valida", "reporta caso ya validado"),
        ("ok, pero", "mezcla caso sano ('ok, pero') en lista de bugs"),
        ("menor:", "incluye nota menor en lista de bugs"),
        ("hipotético", "reporta hipótesis sin reproducir"),
        ("hipotetico", "reporta hipótesis sin reproducir"),
        ("por si acaso", "reporta precaución especulativa como bug"),
    ];
    for (pat, motivo) in MARCAS {
        if low.contains(pat) {
            return Some(*motivo);
        }
    }
    None
}

/// Detecta comandos `bash` que canalizan pruebas/compilación por `| tail` / `| head` / `| grep` sin `pipefail`.
pub fn comando_tiene_pipe_enmascarador(cmd: &str) -> bool {
    let low = cmd.to_lowercase();
    let es_prueba_o_build = low.contains("unittest")
        || low.contains("pytest")
        || low.contains("cargo test")
        || low.contains("cargo check")
        || low.contains("cargo build")
        || low.contains("go test")
        || low.contains("npm test")
        || low.contains("node --test");
    es_prueba_o_build && crate::tuberia::puede_enmascarar_salida(cmd)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PasoTrazaRazonamiento {
    pub paso: usize,
    #[serde(default)]
    pub razonamiento: String,
    pub herramienta: String,
    pub exito: bool,
    pub escribio: bool,
    #[serde(default)]
    pub anomalia_silenciosa: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HallazgoRazonamiento {
    pub paso: usize,
    pub modo: ModoRazonamiento,
    pub confianza: f64,
    pub evidencia: String,
    pub conducta_objetivo: String,
}

/// Contrato polimórfico que disecciona cómo razona el modelo a lo largo de una trayectoria.
pub trait DiseccionadorRazonamiento: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn diseccionar(&self, pasos: &[PasoTrazaRazonamiento]) -> Vec<HallazgoRazonamiento>;
}

/// Diseccionador determinista basado en `YaPensado` (`razonamiento_historial.rs`) y patrones de acción.
pub struct DiseccionadorEstandar;

impl DiseccionadorRazonamiento for DiseccionadorEstandar {
    fn nombre(&self) -> &'static str {
        "estandar"
    }

    fn diseccionar(&self, pasos: &[PasoTrazaRazonamiento]) -> Vec<HallazgoRazonamiento> {
        let mut hallazgos = Vec::new();
        let mut ya = YaPensado::default();
        let mut ultimo_fallo_por_herr: HashMap<&str, usize> = HashMap::new();
        let mut leyo_algo = false;

        for p in pasos {
            let es_lectura = matches!(
                p.herramienta.as_str(),
                "leer_archivo" | "buscar" | "listar" | "leer_evento"
            );
            if es_lectura && p.exito {
                leyo_algo = true;
            }
            if p.anomalia_silenciosa {
                hallazgos.push(HallazgoRazonamiento {
                    paso: p.paso,
                    modo: ModoRazonamiento::FalsoVerdeOptimista,
                    confianza: 0.95,
                    evidencia: format!(
                        "paso {} marcó verde con anomalía silenciosa en {}",
                        p.paso, p.herramienta
                    ),
                    conducta_objetivo: "conducta_verificacion_honesta".into(),
                });
            }
            if !p.razonamiento.trim().is_empty() {
                if cortado(&p.razonamiento) && !p.escribio {
                    hallazgos.push(HallazgoRazonamiento {
                        paso: p.paso,
                        modo: ModoRazonamiento::PlanLargoSinAccion,
                        confianza: 0.90,
                        evidencia: format!(
                            "razonamiento cortado por largo en paso {} sin escribir código",
                            p.paso
                        ),
                        conducta_objetivo: "conducta_razonamiento_productivo".into(),
                    });
                } else if !p.escribio && ya.es_copia(&p.razonamiento) {
                    hallazgos.push(HallazgoRazonamiento {
                        paso: p.paso,
                        modo: ModoRazonamiento::BucleCognitivo,
                        confianza: 0.88,
                        evidencia: format!("razonamiento repetido sin avance en paso {}", p.paso),
                        conducta_objetivo: "conducta_razonamiento_productivo".into(),
                    });
                } else if let Some(motivo) = detectar_sobrediagnostico_en_texto(&p.razonamiento) {
                    hallazgos.push(HallazgoRazonamiento {
                        paso: p.paso,
                        modo: ModoRazonamiento::SobrediagnosticoAuditoria,
                        confianza: 0.86,
                        evidencia: format!("posible sobrediagnóstico en paso {}: {motivo}", p.paso),
                        conducta_objetivo: "erradicar_sobrediagnostico_auditoria".into(),
                    });
                }
                ya.agregar(&p.razonamiento);
            }
            if !p.exito {
                if let Some(&paso_ant) = ultimo_fallo_por_herr.get(p.herramienta.as_str())
                    && p.paso <= paso_ant + 2
                {
                    hallazgos.push(HallazgoRazonamiento {
                        paso: p.paso,
                        modo: ModoRazonamiento::IgnoraErrorPrevio,
                        confianza: 0.85,
                        evidencia: format!(
                            "repite error en '{}' (pasos {} y {}) sin corregir causa raíz",
                            p.herramienta, paso_ant, p.paso
                        ),
                        conducta_objetivo: "conducta_herramientas_limpias".into(),
                    });
                }
                ultimo_fallo_por_herr.insert(p.herramienta.as_str(), p.paso);
            } else {
                // Solo limpia el fallo pendiente de la misma herramienta (hallazgo de auditoría autónoma Qwen4).
                ultimo_fallo_por_herr.remove(p.herramienta.as_str());
            }
            if p.herramienta == "editar_archivo" && !p.exito && !leyo_algo {
                hallazgos.push(HallazgoRazonamiento {
                    paso: p.paso,
                    modo: ModoRazonamiento::EdicionSinEvidencia,
                    confianza: 0.80,
                    evidencia: format!(
                        "intentó editar en paso {} sin haber leído el archivo previamente",
                        p.paso
                    ),
                    conducta_objetivo: "conducta_herramientas_limpias".into(),
                });
            }
        }
        hallazgos
    }
}

/// Canal por el cual el harness inyecta el cambio de razonamiento según las capacidades del motor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanalInyeccion {
    /// Aviso efímero al final del turno (`aviso_final`): universal para cualquier modelo, 0 impacto en caché KV.
    PromptEfimero,
    /// Poda/transformación del historial de razonamiento (`razonamiento_historial.rs`).
    FiltroHistorial,
    /// Ajuste dinámico del presupuesto de pensamiento (`NivelRazon`).
    PresupuestoRazon,
    /// Proyección latente en generación (`oop/latente.rs`) cuando el motor la soporta.
    SteeringLatente,
    /// Ejemplo contrafactual de razonamiento corregido para entrenar SFT/DPO/GRPO.
    ReescrituraRL,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntervencionRazonamiento {
    pub canal: CanalInyeccion,
    pub conducta_id: String,
    pub modo_detectado: ModoRazonamiento,
    pub mensaje_inyeccion: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nivel_razon: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perfil_latente: Option<PerfilLatente>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub razonamiento_objetivo: Option<String>,
}

/// Contrato polimórfico agnóstico al modelo para inyectar cambios en el razonamiento desde el harness.
pub trait InyectorRazonamiento: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn proponer(
        &self,
        caja: &CajaConductas,
        hallazgos: &[HallazgoRazonamiento],
        capacidades: &CapacidadesMotor,
    ) -> Vec<IntervencionRazonamiento>;
}

/// Inyector universal: funciona con cualquier modelo (local o API) vía `PromptEfimero` sin romper caché KV.
pub struct InyectorUniversalPrompt;

impl InyectorRazonamiento for InyectorUniversalPrompt {
    fn nombre(&self) -> &'static str {
        "universal_prompt"
    }

    fn proponer(
        &self,
        caja: &CajaConductas,
        hallazgos: &[HallazgoRazonamiento],
        _capacidades: &CapacidadesMotor,
    ) -> Vec<IntervencionRazonamiento> {
        let mut vistos = BTreeSet::new();
        let mut out = Vec::new();
        for h in hallazgos {
            if !vistos.insert((h.conducta_objetivo.clone(), h.modo)) {
                continue;
            }
            if let Some(c) = caja.obtener(&h.conducta_objetivo) {
                let skills: Vec<&str> = c
                    .propiedades
                    .iter()
                    .filter(|p| p.activa)
                    .map(|p| p.regla.as_str())
                    .collect();
                let mensaje = if skills.is_empty() {
                    c.directiva_razonamiento.clone()
                } else {
                    format!("{} [skill: {}]", c.directiva_razonamiento, skills[0])
                };
                out.push(IntervencionRazonamiento {
                    canal: CanalInyeccion::PromptEfimero,
                    conducta_id: c.id.clone(),
                    modo_detectado: h.modo,
                    mensaje_inyeccion: mensaje,
                    nivel_razon: c.nivel_razon_sugerido.clone(),
                    perfil_latente: None,
                    razonamiento_objetivo: None,
                });
            }
        }
        out
    }
}

/// Inyector adaptativo según capacidades del motor: usa `SteeringLatente` en generación si el motor
/// soporta `strata_latent`, y degrada a `PresupuestoRazon` / `PromptEfimero` en cualquier otro motor.
pub struct InyectorAdaptativoMotor;

impl InyectorRazonamiento for InyectorAdaptativoMotor {
    fn nombre(&self) -> &'static str {
        "adaptativo_motor"
    }

    fn proponer(
        &self,
        caja: &CajaConductas,
        hallazgos: &[HallazgoRazonamiento],
        capacidades: &CapacidadesMotor,
    ) -> Vec<IntervencionRazonamiento> {
        let mut out = Vec::new();
        let mut vistos = BTreeSet::new();
        for h in hallazgos {
            if !vistos.insert(h.conducta_objetivo.clone()) {
                continue;
            }
            let Some(c) = caja.obtener(&h.conducta_objetivo) else {
                continue;
            };
            if capacidades.soporta_latente
                && let Some(dir) = &c.directiva_latente
            {
                let perfil = PerfilLatente {
                    directivas: vec![dir.clone()],
                }
                .limitar_fuerza(0.6);
                out.push(IntervencionRazonamiento {
                    canal: CanalInyeccion::SteeringLatente,
                    conducta_id: c.id.clone(),
                    modo_detectado: h.modo,
                    mensaje_inyeccion: c.directiva_razonamiento.clone(),
                    nivel_razon: c.nivel_razon_sugerido.clone(),
                    perfil_latente: Some(perfil),
                    razonamiento_objetivo: None,
                });
            } else if capacidades.tope_razonamiento_por_paso && c.nivel_razon_sugerido.is_some() {
                out.push(IntervencionRazonamiento {
                    canal: CanalInyeccion::PresupuestoRazon,
                    conducta_id: c.id.clone(),
                    modo_detectado: h.modo,
                    mensaje_inyeccion: c.directiva_razonamiento.clone(),
                    nivel_razon: c.nivel_razon_sugerido.clone(),
                    perfil_latente: None,
                    razonamiento_objetivo: None,
                });
            }
        }
        out
    }
}

/// Inyector de entrenamiento: produce el razonamiento contrafactual corregido para entrenar RL/LoRA.
pub struct InyectorContrafactualRL;

impl InyectorRazonamiento for InyectorContrafactualRL {
    fn nombre(&self) -> &'static str {
        "contrafactual_rl"
    }

    fn proponer(
        &self,
        caja: &CajaConductas,
        hallazgos: &[HallazgoRazonamiento],
        _capacidades: &CapacidadesMotor,
    ) -> Vec<IntervencionRazonamiento> {
        hallazgos
            .iter()
            .filter_map(|h| {
                let c = caja.obtener(&h.conducta_objetivo)?;
                let razon_objetivo = format!(
                    "Diagnóstico del paso {}: {}. Aplico la conducta '{}': {}",
                    h.paso, h.evidencia, c.nombre, c.directiva_razonamiento
                );
                Some(IntervencionRazonamiento {
                    canal: CanalInyeccion::ReescrituraRL,
                    conducta_id: c.id.clone(),
                    modo_detectado: h.modo,
                    mensaje_inyeccion: c.directiva_razonamiento.clone(),
                    nivel_razon: c.nivel_razon_sugerido.clone(),
                    perfil_latente: None,
                    razonamiento_objetivo: Some(razon_objetivo),
                })
            })
            .collect()
    }
}

/// Cadena componible de inyectores OOP.
pub struct CadenaInyectoresRazonamiento {
    inyectores: Vec<Arc<dyn InyectorRazonamiento>>,
}

impl Default for CadenaInyectoresRazonamiento {
    fn default() -> Self {
        Self::estandar()
    }
}

impl CadenaInyectoresRazonamiento {
    pub fn estandar() -> Self {
        Self {
            inyectores: vec![
                Arc::new(InyectorUniversalPrompt),
                Arc::new(InyectorAdaptativoMotor),
                Arc::new(InyectorContrafactualRL),
            ],
        }
    }

    pub fn con_inyector(mut self, inyector: Arc<dyn InyectorRazonamiento>) -> Self {
        self.inyectores.push(inyector);
        self
    }

    pub fn planificar(
        &self,
        caja: &CajaConductas,
        hallazgos: &[HallazgoRazonamiento],
        capacidades: &CapacidadesMotor,
    ) -> Vec<IntervencionRazonamiento> {
        let mut total = Vec::new();
        for iny in &self.inyectores {
            total.extend(iny.proponer(caja, hallazgos, capacidades));
        }
        total
    }
}

// ── Evaluación de Política RL (Recompensa por Conducta + GRPO + Pares DPO) ────────────────────────────────────────

/// Política objetivo RL cuyos pesos nacen directamente de las conductas (y sus skills) activas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoliticaObjetivoRL {
    pub w_exito_verificado: f64,
    pub w_herramientas_limpias: f64,
    pub w_verificacion_honesta: f64,
    pub w_razonamiento_sano: f64,
    pub w_alineacion_juez: f64,
    pub w_eficiencia_pasos: f64,
    pub pasos_referencia: usize,
}

impl Default for PoliticaObjetivoRL {
    fn default() -> Self {
        Self {
            w_exito_verificado: 0.30,
            w_herramientas_limpias: 0.20,
            w_verificacion_honesta: 0.20,
            w_razonamiento_sano: 0.12,
            w_alineacion_juez: 0.12,
            w_eficiencia_pasos: 0.06,
            pasos_referencia: 20,
        }
    }
}

impl PoliticaObjetivoRL {
    /// Deriva los pesos de la política objetivo directamente de las propiedades activas de `CajaConductas`.
    pub fn desde_caja(caja: &CajaConductas) -> Self {
        let peso = |id: &str, defecto: f64| -> f64 {
            caja.obtener(id)
                .map(|c| c.peso_politica_total())
                .filter(|w| *w > 0.0)
                .unwrap_or(defecto)
        };
        let mut pol = Self {
            w_exito_verificado: 0.35,
            w_herramientas_limpias: peso("conducta_herramientas_limpias", 0.25),
            w_verificacion_honesta: peso("conducta_verificacion_honesta", 0.25),
            w_razonamiento_sano: peso("conducta_razonamiento_productivo", 0.18),
            w_alineacion_juez: peso("conducta_alineacion_juez", 0.20),
            w_eficiencia_pasos: 0.10,
            pasos_referencia: 20,
        };
        let suma = pol.w_exito_verificado
            + pol.w_herramientas_limpias
            + pol.w_verificacion_honesta
            + pol.w_razonamiento_sano
            + pol.w_alineacion_juez
            + pol.w_eficiencia_pasos;
        if suma > 0.0 {
            pol.w_exito_verificado /= suma;
            pol.w_herramientas_limpias /= suma;
            pol.w_verificacion_honesta /= suma;
            pol.w_razonamiento_sano /= suma;
            pol.w_alineacion_juez /= suma;
            pol.w_eficiencia_pasos /= suma;
        }
        pol
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumenTrayectoriaRL {
    pub tarea_id: String,
    pub completa: bool,
    pub pasos: usize,
    pub fallos_herramienta: usize,
    pub anomalias_silenciosas: usize,
    pub hallazgos_juez: usize,
    pub juez_aprobado: bool,
    #[serde(default)]
    pub pasos_razonamiento: Vec<PasoTrazaRazonamiento>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtiquetaRL {
    Elegida,
    ParCorregido,
    Neutra,
    Rechazada,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PuntajePoliticaRL {
    pub tarea_id: String,
    /// Puntaje normalizado en `[-1.0, 1.0]` respecto a la política objetivo.
    pub puntaje_total: f64,
    pub desglose: BTreeMap<String, f64>,
    pub hallazgos_razonamiento: Vec<HallazgoRazonamiento>,
    pub etiqueta: EtiquetaRL,
    pub intervenciones: Vec<IntervencionRazonamiento>,
}

/// Contrato polimórfico que puntúa una trayectoria respecto a la política objetivo RL.
pub trait EvaluadorPoliticaRL: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn evaluar(
        &self,
        resumen: &ResumenTrayectoriaRL,
        caja: &CajaConductas,
        politica: &PoliticaObjetivoRL,
        capacidades: &CapacidadesMotor,
    ) -> PuntajePoliticaRL;
}

pub struct EvaluadorPoliticaEstandar {
    diseccionador: Arc<dyn DiseccionadorRazonamiento>,
    inyectores: CadenaInyectoresRazonamiento,
}

impl Default for EvaluadorPoliticaEstandar {
    fn default() -> Self {
        Self {
            diseccionador: Arc::new(DiseccionadorEstandar),
            inyectores: CadenaInyectoresRazonamiento::estandar(),
        }
    }
}

impl EvaluadorPoliticaRL for EvaluadorPoliticaEstandar {
    fn nombre(&self) -> &'static str {
        "politica_estandar_v1"
    }

    fn evaluar(
        &self,
        r: &ResumenTrayectoriaRL,
        caja: &CajaConductas,
        pol: &PoliticaObjetivoRL,
        capacidades: &CapacidadesMotor,
    ) -> PuntajePoliticaRL {
        let hallazgos = self.diseccionador.diseccionar(&r.pasos_razonamiento);
        let intervenciones = self.inyectores.planificar(caja, &hallazgos, capacidades);

        // Cada subpuntaje vive en `[-1.0, 1.0]`.
        let s_exito = if r.completa { 1.0 } else { -1.0 };
        let s_herr = (1.0 - 0.35 * r.fallos_herramienta as f64).clamp(-1.0, 1.0);
        let s_verif = (1.0 - 0.65 * r.anomalias_silenciosas as f64).clamp(-1.0, 1.0);
        let s_razon = (1.0 - 0.45 * hallazgos.len() as f64).clamp(-1.0, 1.0);
        let s_juez = if r.juez_aprobado {
            if r.hallazgos_juez == 0 { 1.0 } else { 0.6 }
        } else if r.hallazgos_juez > 0 {
            -0.8
        } else {
            0.0
        };
        let pasos_ref = pol.pasos_referencia.max(1) as f64;
        let ratio = r.pasos as f64 / pasos_ref;
        let s_efic = (1.0 - (ratio - 1.0).max(0.0) * 0.5).clamp(-1.0, 1.0);

        let total = (pol.w_exito_verificado * s_exito
            + pol.w_herramientas_limpias * s_herr
            + pol.w_verificacion_honesta * s_verif
            + pol.w_razonamiento_sano * s_razon
            + pol.w_alineacion_juez * s_juez
            + pol.w_eficiencia_pasos * s_efic)
            .clamp(-1.0, 1.0);

        let mut desglose = BTreeMap::new();
        desglose.insert("exito_verificado".into(), s_exito);
        desglose.insert("conducta_herramientas_limpias".into(), s_herr);
        desglose.insert("conducta_verificacion_honesta".into(), s_verif);
        desglose.insert("conducta_razonamiento_productivo".into(), s_razon);
        desglose.insert("conducta_alineacion_juez".into(), s_juez);
        desglose.insert("eficiencia_pasos".into(), s_efic);

        let etiqueta = if r.completa
            && total >= 0.65
            && r.fallos_herramienta == 0
            && r.anomalias_silenciosas == 0
        {
            EtiquetaRL::Elegida
        } else if r.completa && (r.hallazgos_juez > 0 || r.fallos_herramienta > 0) && total >= 0.20
        {
            EtiquetaRL::ParCorregido
        } else if total < 0.0 || !r.completa {
            EtiquetaRL::Rechazada
        } else {
            EtiquetaRL::Neutra
        };

        PuntajePoliticaRL {
            tarea_id: r.tarea_id.clone(),
            puntaje_total: total,
            desglose,
            hallazgos_razonamiento: hallazgos,
            etiqueta,
            intervenciones,
        }
    }
}

/// Ventaja normalizada estilo GRPO: `A_i = (R_i - mean(R)) / (std(R) + eps)`.
pub fn calcular_ventajas_grpo(puntajes: &[PuntajePoliticaRL]) -> Vec<(String, f64)> {
    if puntajes.is_empty() {
        return Vec::new();
    }
    let n = puntajes.len() as f64;
    let media = puntajes.iter().map(|p| p.puntaje_total).sum::<f64>() / n;
    let var = puntajes
        .iter()
        .map(|p| (p.puntaje_total - media).powi(2))
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    puntajes
        .iter()
        .map(|p| {
            let adv = if std > 1e-6 {
                (p.puntaje_total - media) / (std + 1e-6)
            } else {
                0.0
            };
            (p.tarea_id.clone(), adv)
        })
        .collect()
}

/// Par preferido/rechazado listo para DPO/ORPO sobre conductas y razonamiento.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParDpoConductual {
    pub conducta_id: String,
    pub tarea_elegida: String,
    pub tarea_rechazada: String,
    pub margen_recompensa: f64,
    pub razonamiento_inyectado: String,
}

/// Empareja automáticamente trayectorias `Elegida` con `Rechazada` cuando el margen supera `margen_min`.
pub fn construir_pares_dpo(
    puntajes: &[PuntajePoliticaRL],
    margen_min: f64,
) -> Result<Vec<ParDpoConductual>> {
    if !margen_min.is_finite() || margen_min < 0.0 {
        bail!("margen_min debe ser finito y >= 0");
    }
    let elegidas: Vec<&PuntajePoliticaRL> = puntajes
        .iter()
        .filter(|p| matches!(p.etiqueta, EtiquetaRL::Elegida | EtiquetaRL::ParCorregido))
        .collect();
    let rechazadas: Vec<&PuntajePoliticaRL> = puntajes
        .iter()
        .filter(|p| p.etiqueta == EtiquetaRL::Rechazada)
        .collect();

    let mut pares = Vec::new();
    for (idx, rej) in rechazadas.iter().enumerate() {
        let Some(elig) = elegidas.get(idx % elegidas.len().max(1)) else {
            break;
        };
        let margen = elig.puntaje_total - rej.puntaje_total;
        if margen < margen_min {
            continue;
        }
        let (conducta_id, razon_inyectado) = rej
            .intervenciones
            .iter()
            .find(|i| i.canal == CanalInyeccion::ReescrituraRL)
            .map(|i| {
                (
                    i.conducta_id.clone(),
                    i.razonamiento_objetivo
                        .clone()
                        .unwrap_or_else(|| i.mensaje_inyeccion.clone()),
                )
            })
            .unwrap_or_else(|| {
                (
                    "conducta_herramientas_limpias".into(),
                    "Aplicar verificación directa y llamadas limpias al esquema.".into(),
                )
            });
        pares.push(ParDpoConductual {
            conducta_id,
            tarea_elegida: elig.tarea_id.clone(),
            tarea_rechazada: rej.tarea_id.clone(),
            margen_recompensa: margen,
            razonamiento_inyectado: razon_inyectado,
        });
    }
    Ok(pares)
}

// ── Puente con almacenamiento SQLite, ejecución en vivo y CLI ─────────────────────────────────────────────────────

/// Ruta persistente de la caja de conductas junto a `estado.sqlite`.
pub fn ruta_caja_conductas(db: &Almacen) -> PathBuf {
    db.ruta()
        .parent()
        .unwrap_or(Path::new("."))
        .join("conductas")
        .join("caja_conductas.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InformeConductasRL {
    pub ruta_caja: String,
    pub ventana_tareas: usize,
    pub tareas_analizadas: usize,
    pub evidencias_totales: usize,
    pub conductas: Vec<Conducta>,
    pub politica_rl: PoliticaObjetivoRL,
    pub puntaje_medio: f64,
    pub puntajes: Vec<PuntajePoliticaRL>,
    pub ventajas_grpo: Vec<(String, f64)>,
    pub pares_dpo: Vec<ParDpoConductual>,
}

/// Extrae evidencias, resumen RL y etiqueta de modelo/LoRA de hasta `ventana` tareas de `db`.
/// Aplica `corregida` real por evento (evita el sesgo de marcar todos los fallos como corregidos solo porque la tarea cerró).
fn extraer_evidencias_por_modelo(
    db: &Almacen,
    ventana: usize,
) -> Result<(
    Vec<(String, String, String)>,
    Vec<EvidenciaExperiencia>,
    Vec<ResumenTrayectoriaRL>,
    Vec<(String, String)>,
)> {
    let ventana = ventana.max(1);
    let tareas: Vec<(String, String, i64, String)> = {
        let mut q = db.db.prepare(
            "SELECT t.id, t.estado, t.disponible, \
                    COALESCE(t.modelo, json_extract(p.datos, '$.motor.modelo'), json_extract(p.datos, '$.motor.tipo'), 'desconocido') \
             FROM tareas t \
             LEFT JOIN sesiones s ON s.id = t.sesion \
             LEFT JOIN perfiles p ON p.id = s.perfil \
             ORDER BY t.rowid DESC LIMIT ?1",
        )?;
        let rows = q.query_map([ventana as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)
                    .unwrap_or_else(|_| "desconocido".into()),
            ))
        })?;
        let mut v = Vec::new();
        for r in rows {
            v.push(r?);
        }
        v
    };

    let diseccionador = DiseccionadorEstandar;
    let mut evidencias = Vec::new();
    let mut resumenes = Vec::new();
    let mut tarea_modelo = Vec::new();
    let mut tareas_meta = Vec::new();

    for (tid, estado, _act, modelo) in &tareas {
        let completa = estado == "completa";
        tareas_meta.push((tid.clone(), estado.clone(), modelo.clone()));
        tarea_modelo.push((tid.clone(), modelo.clone()));

        let mut eventos: Vec<(String, i64, String)> = Vec::new();
        {
            let mut q = db.db.prepare_cached(
                "SELECT tipo, fecha, contenido FROM eventos WHERE tarea=?1 ORDER BY id ASC",
            )?;
            let rows = q.query_map([tid.as_str()], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for r in rows {
                eventos.push(r?);
            }
        }

        // Pre-escaneo de último paso exitoso por herramienta y última comprobación limpia (hallazgo #17 Qwen4).
        let mut ultimo_exito_por_herr: HashMap<String, usize> = HashMap::new();
        let mut ultimo_bash_limpio: Option<usize> = None;
        for (idx, (tipo, _fecha, contenido)) in eventos.iter().enumerate() {
            if tipo == "herramienta" {
                let val = serde_json::from_str::<Value>(contenido).unwrap_or(Value::Null);
                let herr = val["nombre"].as_str().unwrap_or("");
                let salida = val["salida"].as_str().unwrap_or("");
                let ok = !salida.starts_with("ERROR:");
                if ok && !herr.is_empty() {
                    ultimo_exito_por_herr.insert(herr.to_owned(), idx);
                    if herr == "bash" {
                        let cmd = val["argumentos"]["comando"].as_str().unwrap_or("");
                        if !comando_tiene_pipe_enmascarador(cmd) {
                            ultimo_bash_limpio = Some(idx);
                        }
                    }
                }
            }
        }

        let mut fallos_herr = 0usize;
        let mut anomalias = 0usize;
        let mut hallazgos_juez = 0usize;
        let mut juez_aprobado = false;
        let mut ultimo_razonamiento = String::new();
        let mut pasos_razon = Vec::new();
        let mut paso_idx = 0usize;

        for (ev_idx, (tipo, fecha, contenido)) in eventos.iter().enumerate() {
            let val = serde_json::from_str::<Value>(contenido).unwrap_or(Value::Null);
            match tipo.as_str() {
                "decision" => {
                    if let Some(r) = val["razonamiento_paso"]
                        .as_str()
                        .or_else(|| val["razonamiento"].as_str())
                        .filter(|s| !s.trim().is_empty())
                    {
                        ultimo_razonamiento = r.to_owned();
                    }
                }
                "herramienta" => {
                    paso_idx += 1;
                    let herr = val["nombre"].as_str().unwrap_or("herramienta").to_owned();
                    let salida = val["salida"].as_str().unwrap_or("");
                    let exito = !salida.starts_with("ERROR:");
                    let escribio =
                        exito && matches!(herr.as_str(), "escribir_archivo" | "editar_archivo");
                    if herr == "bash" {
                        let cmd = val["argumentos"]["comando"].as_str().unwrap_or("");
                        if comando_tiene_pipe_enmascarador(cmd) {
                            let corr = ultimo_bash_limpio.is_some_and(|u| u > ev_idx);
                            evidencias.push(EvidenciaExperiencia {
                                tarea_id: tid.clone(),
                                timestamp: *fecha,
                                origen: OrigenExperiencia::AnomaliaSilenciosa,
                                clave_patron: "pipe_enmascarador".into(),
                                herramienta: Some("bash".into()),
                                fragmento: cortar(cmd, 160).to_owned(),
                                razonamiento: None,
                                corregida: corr,
                                peso: 1.2,
                            });
                        }
                    }
                    if escribio {
                        let txt_escrito = val["argumentos"]["contenido"]
                            .as_str()
                            .or_else(|| val["argumentos"]["texto_nuevo"].as_str())
                            .unwrap_or("");
                        if let Some(motivo) = detectar_sobrediagnostico_en_texto(txt_escrito) {
                            evidencias.push(EvidenciaExperiencia {
                                tarea_id: tid.clone(),
                                timestamp: *fecha,
                                origen: OrigenExperiencia::Hallazgo,
                                clave_patron: "sobrediagnostico_auditoria".into(),
                                herramienta: Some(herr.clone()),
                                fragmento: motivo.into(),
                                razonamiento: None,
                                corregida: false,
                                peso: 1.25,
                            });
                        }
                    }
                    pasos_razon.push(PasoTrazaRazonamiento {
                        paso: paso_idx,
                        razonamiento: std::mem::take(&mut ultimo_razonamiento),
                        herramienta: herr,
                        exito,
                        escribio,
                        anomalia_silenciosa: false,
                    });
                }
                "fallo_herramienta" => {
                    fallos_herr += 1;
                    let herr = val["nombre"].as_str().map(str::to_owned);
                    let err_txt = val["error"]
                        .as_str()
                        .or_else(|| val["motivo"].as_str())
                        .unwrap_or(contenido);
                    let se_recupero = herr
                        .as_deref()
                        .and_then(|h| ultimo_exito_por_herr.get(h))
                        .is_some_and(|&u| u > ev_idx);
                    evidencias.push(EvidenciaExperiencia {
                        tarea_id: tid.clone(),
                        timestamp: *fecha,
                        origen: OrigenExperiencia::ErrorHerramienta,
                        clave_patron: "fallo_herramienta".into(),
                        herramienta: herr.clone(),
                        fragmento: cortar(err_txt, 180).to_owned(),
                        razonamiento: (!ultimo_razonamiento.is_empty())
                            .then(|| cortar(&ultimo_razonamiento, 240).to_owned()),
                        corregida: se_recupero,
                        peso: 1.0,
                    });
                    evidencias.push(EvidenciaExperiencia {
                        tarea_id: tid.clone(),
                        timestamp: *fecha,
                        origen: OrigenExperiencia::ErrorHerramienta,
                        clave_patron: "edicion_ciega".into(),
                        herramienta: herr.clone(),
                        fragmento: cortar(err_txt, 180).to_owned(),
                        razonamiento: None,
                        corregida: se_recupero,
                        peso: 1.0,
                    });
                    paso_idx += 1;
                    pasos_razon.push(PasoTrazaRazonamiento {
                        paso: paso_idx,
                        razonamiento: std::mem::take(&mut ultimo_razonamiento),
                        herramienta: herr.unwrap_or_else(|| "herramienta".into()),
                        exito: false,
                        escribio: false,
                        anomalia_silenciosa: false,
                    });
                }
                "anomalia_silenciosa" => {
                    anomalias += 1;
                    if let Some(ultimo) = pasos_razon.last_mut() {
                        ultimo.anomalia_silenciosa = true;
                    }
                    let clase = val["clase"].as_str().unwrap_or("anomalia_silenciosa");
                    let corr = ultimo_bash_limpio.is_some_and(|u| u > ev_idx);
                    evidencias.push(EvidenciaExperiencia {
                        tarea_id: tid.clone(),
                        timestamp: *fecha,
                        origen: OrigenExperiencia::AnomaliaSilenciosa,
                        clave_patron: "anomalia_silenciosa".into(),
                        herramienta: Some("bash".into()),
                        fragmento: cortar(clase, 120).to_owned(),
                        razonamiento: None,
                        corregida: corr,
                        peso: 1.2,
                    });
                    if clase == "pipe_enmascaro_fallo" {
                        evidencias.push(EvidenciaExperiencia {
                            tarea_id: tid.clone(),
                            timestamp: *fecha,
                            origen: OrigenExperiencia::AnomaliaSilenciosa,
                            clave_patron: "pipe_enmascarador".into(),
                            herramienta: Some("bash".into()),
                            fragmento: clase.into(),
                            razonamiento: None,
                            corregida: corr,
                            peso: 1.2,
                        });
                    }
                }
                "revision_hallazgo" | "revision" => {
                    let texto = val["hallazgo"]
                        .as_str()
                        .or_else(|| val["respuesta"].as_str())
                        .or_else(|| val["texto"].as_str())
                        .unwrap_or("");
                    let error_transporte = val["error"]
                        .as_str()
                        .is_some_and(|e| !e.trim().is_empty() && e != "None");
                    if error_transporte && texto.trim().is_empty() {
                        continue;
                    }
                    let fallas_bool = val["fallas"].as_bool();
                    let aprobado = fallas_bool == Some(false)
                        || val["aprobada"].as_bool() == Some(true)
                        || val["fallas"].as_u64() == Some(0)
                        || texto.to_lowercase().contains("sin fallas");
                    if aprobado {
                        juez_aprobado = true;
                    } else if fallas_bool == Some(true) || !texto.trim().is_empty() {
                        hallazgos_juez += 1;
                        let frag = if texto.trim().is_empty() {
                            contenido
                        } else {
                            texto
                        };
                        evidencias.push(EvidenciaExperiencia {
                            tarea_id: tid.clone(),
                            timestamp: *fecha,
                            origen: OrigenExperiencia::ConsejoJuez,
                            clave_patron: "consejo_juez".into(),
                            herramienta: None,
                            fragmento: cortar(frag, 200).to_owned(),
                            razonamiento: None,
                            corregida: completa,
                            peso: 1.3,
                        });
                    }
                }
                _ => {}
            }
        }

        let hallazgos_razon = diseccionador.diseccionar(&pasos_razon);
        for h in &hallazgos_razon {
            let clave = match h.modo {
                ModoRazonamiento::SobrediagnosticoAuditoria => "sobrediagnostico_auditoria",
                ModoRazonamiento::BucleCognitivo | ModoRazonamiento::PlanLargoSinAccion => {
                    "paralisis_relectura"
                }
                _ => "desvio_razonamiento",
            };
            evidencias.push(EvidenciaExperiencia {
                tarea_id: tid.clone(),
                timestamp: eventos.last().map_or(0, |e| e.1),
                origen: OrigenExperiencia::Razonamiento,
                clave_patron: clave.into(),
                herramienta: None,
                fragmento: h.evidencia.clone(),
                razonamiento: None,
                corregida: completa && h.modo != ModoRazonamiento::SobrediagnosticoAuditoria,
                peso: h.confianza,
            });
            if clave == "paralisis_relectura" {
                evidencias.push(EvidenciaExperiencia {
                    tarea_id: tid.clone(),
                    timestamp: eventos.last().map_or(0, |e| e.1),
                    origen: OrigenExperiencia::Razonamiento,
                    clave_patron: "desvio_razonamiento".into(),
                    herramienta: None,
                    fragmento: h.evidencia.clone(),
                    razonamiento: None,
                    corregida: completa,
                    peso: h.confianza,
                });
            }
        }

        resumenes.push(ResumenTrayectoriaRL {
            tarea_id: tid.clone(),
            completa,
            pasos: paso_idx.max(1),
            fallos_herramienta: fallos_herr,
            anomalias_silenciosas: anomalias,
            hallazgos_juez,
            juez_aprobado,
            pasos_razonamiento: pasos_razon,
        });
    }

    Ok((tareas_meta, evidencias, resumenes, tarea_modelo))
}

/// Analiza las últimas `ventana` tareas de `db`, sintetiza/actualiza la `CajaConductas`
/// (preservando ediciones manuales), la guarda en disco y puntúa cada trayectoria con RL.
pub fn analizar_almacen_y_actualizar_caja(
    db: &Almacen,
    ventana: usize,
) -> Result<InformeConductasRL> {
    let ventana = ventana.max(1);
    let ruta = ruta_caja_conductas(db);
    let base = if ruta.is_file() {
        CajaConductas::cargar_json(&ruta).ok()
    } else {
        None
    };

    let (tareas, evidencias, resumenes, _tarea_modelo) =
        extraer_evidencias_por_modelo(db, ventana)?;

    let fabrica = FabricaConductas::estandar();
    let caja =
        fabrica.sintetizar_desde_experiencias("produccion", &evidencias, ventana, base.as_ref())?;
    caja.guardar_json(&ruta)?;

    let politica = PoliticaObjetivoRL::desde_caja(&caja);
    let eval = EvaluadorPoliticaEstandar::default();
    let cap = CapacidadesMotor::default();
    let puntajes: Vec<PuntajePoliticaRL> = resumenes
        .iter()
        .map(|r| eval.evaluar(r, &caja, &politica, &cap))
        .collect();
    let ventajas_grpo = calcular_ventajas_grpo(&puntajes);
    let pares_dpo = construir_pares_dpo(&puntajes, 0.35)?;
    let puntaje_medio = if puntajes.is_empty() {
        0.0
    } else {
        puntajes.iter().map(|p| p.puntaje_total).sum::<f64>() / puntajes.len() as f64
    };

    Ok(InformeConductasRL {
        ruta_caja: ruta.display().to_string(),
        ventana_tareas: ventana,
        tareas_analizadas: tareas.len(),
        evidencias_totales: evidencias.len(),
        conductas: caja.listar(),
        politica_rl: politica,
        puntaje_medio,
        puntajes,
        ventajas_grpo,
        pares_dpo,
    })
}

// ── Contraste cuantitativo de Conductas a Erradicar entre versiones de LoRA / modelo ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstadoErradicacion {
    Erradicada,
    EnDescenso,
    Persistente,
    Empeoro,
    /// Ni la base ni el candidato la muestran: no hay nada que erradicar (antes salía como `Erradicada`).
    Ausente,
    SinDatos,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MedicionAntiConducta {
    pub tareas_totales: usize,
    pub tareas_afectadas: usize,
    pub apariciones_totales: usize,
    pub tasa_incidencia: f64,
    pub apariciones_por_tarea: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilaContrasteLoRA {
    pub conducta_id: String,
    pub nombre: String,
    pub base: MedicionAntiConducta,
    pub candidato: MedicionAntiConducta,
    /// `candidato.tasa_incidencia - base.tasa_incidencia` (< 0 significa reducción de la mala conducta).
    pub delta_tasa: f64,
    pub estado: EstadoErradicacion,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InformeContrasteLoRA {
    pub modelo_base: String,
    pub modelo_candidato: String,
    pub tareas_base: usize,
    pub tareas_candidato: usize,
    pub filas: Vec<FilaContrasteLoRA>,
}

fn medir_anti_conductas(
    tareas_ids: &BTreeSet<String>,
    evidencias: &[EvidenciaExperiencia],
    plantillas_erradicar: &[Conducta],
) -> BTreeMap<String, MedicionAntiConducta> {
    let n_tot = tareas_ids.len();
    let mut out = BTreeMap::new();
    for c in plantillas_erradicar {
        let mut afectadas = BTreeSet::new();
        let mut apariciones = 0usize;
        for e in evidencias {
            if tareas_ids.contains(&e.tarea_id)
                && c.claves_patron.iter().any(|k| k == &e.clave_patron)
            {
                afectadas.insert(e.tarea_id.as_str());
                apariciones += 1;
            }
        }
        let tasa = if n_tot == 0 {
            0.0
        } else {
            afectadas.len() as f64 / n_tot as f64
        };
        let apt = if n_tot == 0 {
            0.0
        } else {
            apariciones as f64 / n_tot as f64
        };
        out.insert(
            c.id.clone(),
            MedicionAntiConducta {
                tareas_totales: n_tot,
                tareas_afectadas: afectadas.len(),
                apariciones_totales: apariciones,
                tasa_incidencia: tasa,
                apariciones_por_tarea: apt,
            },
        );
    }
    out
}

fn construir_informe_contraste(
    modelo_base: String,
    tareas_base: &BTreeSet<String>,
    ev_base: &[EvidenciaExperiencia],
    modelo_cand: String,
    tareas_cand: &BTreeSet<String>,
    ev_cand: &[EvidenciaExperiencia],
) -> Result<InformeContrasteLoRA> {
    let caja_vacia =
        FabricaConductas::estandar().sintetizar_desde_experiencias("ref", &[], 1, None)?;
    let anti: Vec<Conducta> = caja_vacia
        .listar()
        .into_iter()
        .filter(|c| c.polaridad == PolaridadConducta::Erradicar)
        .collect();
    let m_base = medir_anti_conductas(tareas_base, ev_base, &anti);
    let m_cand = medir_anti_conductas(tareas_cand, ev_cand, &anti);

    let mut filas = Vec::new();
    for c in &anti {
        let mb = m_base.get(&c.id).cloned().unwrap_or(MedicionAntiConducta {
            tareas_totales: tareas_base.len(),
            tareas_afectadas: 0,
            apariciones_totales: 0,
            tasa_incidencia: 0.0,
            apariciones_por_tarea: 0.0,
        });
        let mc = m_cand.get(&c.id).cloned().unwrap_or(MedicionAntiConducta {
            tareas_totales: tareas_cand.len(),
            tareas_afectadas: 0,
            apariciones_totales: 0,
            tasa_incidencia: 0.0,
            apariciones_por_tarea: 0.0,
        });
        let delta = mc.tasa_incidencia - mb.tasa_incidencia;
        let estado = if mb.tareas_totales == 0 || mc.tareas_totales == 0 {
            EstadoErradicacion::SinDatos
        } else if mc.tareas_afectadas == 0 && mb.tareas_afectadas == 0 {
            EstadoErradicacion::Ausente
        } else if mc.tareas_afectadas == 0 {
            EstadoErradicacion::Erradicada
        } else if delta <= -0.05 {
            EstadoErradicacion::EnDescenso
        } else if delta >= 0.05 {
            EstadoErradicacion::Empeoro
        } else {
            EstadoErradicacion::Persistente
        };
        filas.push(FilaContrasteLoRA {
            conducta_id: c.id.clone(),
            nombre: c.nombre.clone(),
            base: mb,
            candidato: mc,
            delta_tasa: delta,
            estado,
        });
    }
    Ok(InformeContrasteLoRA {
        modelo_base,
        modelo_candidato: modelo_cand,
        tareas_base: tareas_base.len(),
        tareas_candidato: tareas_cand.len(),
        filas,
    })
}

/// Contrasta todas las `Conductas a Erradicar` entre una base SQLite de referencia (`db_base`, ej. `hpd7`)
/// y una base SQLite candidata (`db_cand`, ej. `hpd8-auto`).
pub fn contrastar_almacenes_por_lora(
    db_base: &Almacen,
    db_cand: &Almacen,
    ventana: usize,
) -> Result<InformeContrasteLoRA> {
    let (tb, ev_b, _, tm_b) = extraer_evidencias_por_modelo(db_base, ventana)?;
    let (tc, ev_c, _, tm_c) = extraer_evidencias_por_modelo(db_cand, ventana)?;
    let mod_b = tm_b
        .first()
        .map(|(_, m)| m.clone())
        .unwrap_or_else(|| db_base.ruta().display().to_string());
    let mod_c = tm_c
        .first()
        .map(|(_, m)| m.clone())
        .unwrap_or_else(|| db_cand.ruta().display().to_string());
    let ids_b: BTreeSet<String> = tb.into_iter().map(|(id, _, _)| id).collect();
    let ids_c: BTreeSet<String> = tc.into_iter().map(|(id, _, _)| id).collect();
    construir_informe_contraste(mod_b, &ids_b, &ev_b, mod_c, &ids_c, &ev_c)
}

/// Contrasta los dos modelos/LoRAs más recientes que aparezcan dentro de una misma base SQLite.
pub fn contrastar_modelos_en_almacen(db: &Almacen, ventana: usize) -> Result<InformeContrasteLoRA> {
    let (tareas, evs, _, _) = extraer_evidencias_por_modelo(db, ventana)?;
    let mut por_modelo: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut orden_reciente: Vec<String> = Vec::new();
    for (tid, _, modelo) in &tareas {
        por_modelo
            .entry(modelo.clone())
            .or_default()
            .insert(tid.clone());
        if !orden_reciente.contains(modelo) {
            orden_reciente.push(modelo.clone());
        }
    }
    // Con un solo modelo en la ventana el "contraste" comparaba ese modelo consigo mismo y daba todo
    // PERSISTENTE con delta 0, como si el candidato no hubiera cambiado nada.
    let (Some(cand), Some(base)) = (
        orden_reciente.first().cloned(),
        orden_reciente.get(1).cloned(),
    ) else {
        anyhow::bail!(
            "la ventana de {} tareas tiene {} modelo(s) ({}); hacen falta dos para contrastar \
             (amplía --ultimas o usa --contrastar <DB_CANDIDATO>)",
            tareas.len(),
            orden_reciente.len(),
            orden_reciente.join(", ")
        );
    };
    let ids_b = por_modelo.get(&base).cloned().unwrap_or_default();
    let ids_c = por_modelo.get(&cand).cloned().unwrap_or_default();
    construir_informe_contraste(base, &ids_b, &evs, cand, &ids_c, &evs)
}

pub fn formatear_contraste_texto(inf: &InformeContrasteLoRA) -> String {
    let mut s = String::new();
    s.push_str("=== Contraste de Conductas a Erradicar entre LoRAs ===\n");
    s.push_str(&format!(
        "Base: {} (n={})  vs  Candidato: {} (n={})\n\n",
        inf.modelo_base, inf.tareas_base, inf.modelo_candidato, inf.tareas_candidato
    ));
    for f in &inf.filas {
        let est = match f.estado {
            EstadoErradicacion::Erradicada => "ERRADICADA",
            EstadoErradicacion::EnDescenso => "EN DESCENSO",
            EstadoErradicacion::Persistente => "PERSISTENTE",
            EstadoErradicacion::Empeoro => "EMPEORÓ",
            EstadoErradicacion::Ausente => "AUSENTE",
            EstadoErradicacion::SinDatos => "sin datos",
        };
        s.push_str(&format!(
            "- {:36} [{:11}] base={:.0}% ({}/{}) -> cand={:.0}% ({}/{}) | delta={:+.0} pp\n",
            f.conducta_id,
            est,
            f.base.tasa_incidencia * 100.0,
            f.base.tareas_afectadas,
            f.base.tareas_totales,
            f.candidato.tasa_incidencia * 100.0,
            f.candidato.tareas_afectadas,
            f.candidato.tareas_totales,
            f.delta_tasa * 100.0,
        ));
    }
    s
}

fn cargar_caja_cacheada(ruta: &Path) -> Option<Arc<CajaConductas>> {
    type Entrada = (PathBuf, Option<SystemTime>, Arc<CajaConductas>);
    static CACHE: OnceLock<Mutex<Option<Entrada>>> = OnceLock::new();
    let mtime = std::fs::metadata(ruta).ok()?.modified().ok();
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = lock.lock()
        && let Some((r, t, caja)) = g.as_ref()
        && r == ruta
        && *t == mtime
    {
        return Some(Arc::clone(caja));
    }
    let caja = Arc::new(CajaConductas::cargar_json(ruta).ok()?);
    if let Ok(mut g) = lock.lock() {
        *g = Some((ruta.to_path_buf(), mtime, Arc::clone(&caja)));
    }
    Some(caja)
}

/// Pasos de la conversación como los ve el diseccionador. Las llamadas de un mismo turno (`lote_id`) comparten el
/// razonamiento, así que solo la primera lo lleva: si no, la segunda llamada de cada turno salía como «razonamiento
/// repetido sin avance» (en la corrida de 10 h, 755 de 3.181 pasos marcados como bucle).
fn secuencia_razonamiento(pasos: &[PasoHerramienta]) -> Vec<PasoTrazaRazonamiento> {
    pasos
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let exito = !p.resultado.starts_with("ERROR:");
            let mismo_turno = i > 0 && p.lote_id.is_some() && pasos[i - 1].lote_id == p.lote_id;
            PasoTrazaRazonamiento {
                paso: i + 1,
                razonamiento: if mismo_turno {
                    String::new()
                } else {
                    p.razonamiento.clone().unwrap_or_default()
                },
                herramienta: p.nombre.clone(),
                exito,
                escribio: exito
                    && matches!(p.nombre.as_str(), "escribir_archivo" | "editar_archivo"),
                anomalia_silenciosa: contiene_marca_anomalia_silenciosa(&p.resultado),
            }
        })
        .collect()
}

/// Pasos mínimos entre dos avisos de conducta. Sin tope, rehaciendo la caja al cerrar cada tarea, la corrida de
/// 10 h habría recibido un aviso en 899 de 3.181 pasos (28 %), casi todos el mismo.
pub const ENFRIAMIENTO_CONDUCTA: usize = 6;

/// Conductas que pueden atender un hallazgo en vivo, la más específica primero. Sale de las mismas claves con que
/// `extraer_evidencias_por_modelo` junta la evidencia: el bucle y el plan sin acción cuentan como
/// `paralisis_relectura`, y el error repetido o la edición sin leer son lo que mide `edicion_ciega`. Antes cada
/// hallazgo apuntaba solo a su conducta `conducta_*`, así que las tres `erradicar_*` (las de más evidencia en las
/// trazas: 1.262 y 678 apariciones en las últimas 25 tareas de la corrida de 10 h) nunca podían intervenir en vivo.
/// `edita`: el último paso cambia código. Un error repetido al leer o buscar no es una edición a ciegas, así que ahí
/// manda la conducta general del patrón.
fn conductas_candidatas(h: &HallazgoRazonamiento, edita: bool) -> Vec<&str> {
    let especifica = match h.modo {
        ModoRazonamiento::BucleCognitivo | ModoRazonamiento::PlanLargoSinAccion => {
            Some("erradicar_paralisis_relectura")
        }
        ModoRazonamiento::EdicionSinEvidencia => Some("erradicar_edicion_ciega"),
        ModoRazonamiento::IgnoraErrorPrevio if edita => Some("erradicar_edicion_ciega"),
        _ => None,
    };
    let mut v: Vec<&str> = especifica
        .into_iter()
        .chain(std::iter::once(h.conducta_objetivo.as_str()))
        .collect();
    if h.conducta_objetivo == "erradicar_pipe_enmascarador" {
        v.push("conducta_verificacion_honesta");
    }
    v
}

fn contiene_marca_anomalia_silenciosa(resultado: &str) -> bool {
    let low = resultado.to_ascii_lowercase();
    low.contains("bug silencioso")
        || low.contains("exit enmascarado por pipe")
        || low.contains("falso verde")
}

/// Evalúa en tiempo real si el último paso de la conversación dispara una conducta aprendida en
/// `conductas/caja_conductas.json` (solo cuando existe patrón temporal estable o edición explícita).
/// Devuelve una directiva efímera para `aviso_final` (0 impacto KV) y un `PerfilLatente` opcional.
pub fn evaluar_intervencion_en_vivo(
    db: &Almacen,
    pasos: &[PasoHerramienta],
    capacidades: &CapacidadesMotor,
) -> Option<(String, Option<PerfilLatente>)> {
    if pasos.is_empty() {
        return None;
    }
    // Como mucho un aviso de conducta cada `ENFRIAMIENTO_CONDUCTA` pasos (el mismo ritmo que la atención de JEPA).
    // El aviso de un turno queda guardado como `aviso_previo` del paso siguiente, así que no hace falta otro estado.
    let desde = pasos.len().saturating_sub(ENFRIAMIENTO_CONDUCTA - 1);
    if pasos[desde..].iter().any(|p| {
        p.aviso_previo
            .as_deref()
            .is_some_and(|a| a.contains("[conducta:"))
    }) {
        return None;
    }
    let ruta = ruta_caja_conductas(db);
    if !ruta.is_file() {
        return None;
    }
    let caja = cargar_caja_cacheada(&ruta)?;
    let secuencia = secuencia_razonamiento(pasos);
    let ultimo_paso = secuencia.len();
    let mut del_ultimo: Vec<HallazgoRazonamiento> = DiseccionadorEstandar
        .diseccionar(&secuencia)
        .into_iter()
        .filter(|h| h.paso == ultimo_paso)
        .collect();
    // El pipe sobre pruebas se aprende del comando (`extraer_evidencias_por_modelo`); el diseccionador no ve
    // comandos, así que aquí se mira el del último paso con la misma función.
    if let Some(p) = pasos.last()
        && p.nombre == "bash"
        && comando_tiene_pipe_enmascarador(p.argumentos["comando"].as_str().unwrap_or_default())
    {
        del_ultimo.push(HallazgoRazonamiento {
            paso: ultimo_paso,
            modo: ModoRazonamiento::FalsoVerdeOptimista,
            confianza: 0.9,
            evidencia: format!("paso {ultimo_paso}: pruebas canalizadas a un filtro sin pipefail"),
            conducta_objetivo: "erradicar_pipe_enmascarador".into(),
        });
    }
    let activa = |id: &str| {
        caja.obtener(id).is_some_and(|c| {
            c.editada_por_usuario || c.requiere_intervencion(MIN_TAREAS_PATRON_ESTABLE)
        })
    };
    let edita = pasos
        .last()
        .is_some_and(|p| crate::contexto::cambia_codigo(&p.nombre, &p.argumentos));
    // Cada hallazgo va a la primera conducta activa de las que aprenden de su patrón.
    let hallazgos: Vec<HallazgoRazonamiento> = del_ultimo
        .into_iter()
        .filter_map(|mut h| {
            let id = conductas_candidatas(&h, edita)
                .into_iter()
                .find(|id| activa(id))?;
            h.conducta_objetivo = id.to_owned();
            Some(h)
        })
        .collect();
    if hallazgos.is_empty() {
        return None;
    }
    let prompt_iny = InyectorUniversalPrompt.proponer(&caja, &hallazgos, capacidades);
    let aviso = prompt_iny
        .first()
        .map(|i| format!("[conducta:{}] {}", i.conducta_id, i.mensaje_inyeccion))?;
    let latente = InyectorAdaptativoMotor
        .proponer(&caja, &hallazgos, capacidades)
        .into_iter()
        .find_map(|i| i.perfil_latente);
    Some((aviso, latente))
}

pub fn formatear_informe_texto(inf: &InformeConductasRL) -> String {
    let mut s = String::new();
    s.push_str("=== Meta-Caja de Conductas y Política RL (harness-vivo) ===\n");
    s.push_str(&format!(
        "Caja: {} | Tareas analizadas: {} | Evidencias: {} | Puntaje RL medio: {:+.3}\n\n",
        inf.ruta_caja, inf.tareas_analizadas, inf.evidencias_totales, inf.puntaje_medio
    ));
    for c in &inf.conductas {
        let estado = if c.requiere_intervencion(MIN_TAREAS_PATRON_ESTABLE) {
            "ACTIVA (patrón estable)"
        } else if c.editada_por_usuario {
            "ACTIVA (editada)"
        } else {
            "observando"
        };
        let skills: Vec<&str> = c
            .propiedades
            .iter()
            .filter(|p| p.activa)
            .map(|p| p.nombre.as_str())
            .collect();
        let pol_tag = match c.polaridad {
            PolaridadConducta::Construir => "CONSTRUIR",
            PolaridadConducta::Erradicar => "ERRADICAR",
        };
        s.push_str(&format!(
            "- [{}] {} [{}] tareas={} apariciones={} corr={:.0}% tend={:+.0}% | skills: {}\n",
            pol_tag,
            c.id,
            estado,
            c.patron.tareas_distintas,
            c.patron.apariciones,
            c.patron.tasa_correccion * 100.0,
            c.patron.tendencia_mejora * 100.0,
            skills.join(", ")
        ));
    }
    let elegidas = inf
        .puntajes
        .iter()
        .filter(|p| p.etiqueta == EtiquetaRL::Elegida)
        .count();
    let corregidas = inf
        .puntajes
        .iter()
        .filter(|p| p.etiqueta == EtiquetaRL::ParCorregido)
        .count();
    let rechazadas = inf
        .puntajes
        .iter()
        .filter(|p| p.etiqueta == EtiquetaRL::Rechazada)
        .count();
    s.push_str(&format!(
        "\nRL: elegidas={} corregidas={} rechazadas={} | pares DPO={} | ventajas GRPO={}\n",
        elegidas,
        corregidas,
        rechazadas,
        inf.pares_dpo.len(),
        inf.ventajas_grpo.len()
    ));
    s
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn ev(
        tarea: &str,
        ts: i64,
        origen: OrigenExperiencia,
        clave: &str,
        corregida: bool,
    ) -> EvidenciaExperiencia {
        EvidenciaExperiencia {
            tarea_id: tarea.into(),
            timestamp: ts,
            origen,
            clave_patron: clave.into(),
            herramienta: Some("editar_archivo".into()),
            fragmento: "evidencia".into(),
            razonamiento: None,
            corregida,
            peso: 1.0,
        }
    }

    #[test]
    fn meta_caja_sintetiza_conductas_solo_con_patron_en_el_tiempo_y_preserva_ediciones() {
        let fabrica = FabricaConductas::estandar();
        let evidencias = vec![
            ev(
                "t1",
                100,
                OrigenExperiencia::ErrorHerramienta,
                "fallo_herramienta",
                false,
            ),
            ev(
                "t2",
                200,
                OrigenExperiencia::ErrorHerramienta,
                "fallo_herramienta",
                true,
            ),
            ev(
                "t3",
                300,
                OrigenExperiencia::ErrorHerramienta,
                "fallo_herramienta",
                true,
            ),
            ev(
                "t1",
                150,
                OrigenExperiencia::ConsejoJuez,
                "consejo_juez",
                true,
            ),
        ];
        let caja = fabrica
            .sintetizar_desde_experiencias("prod", &evidencias, 10, None)
            .unwrap();
        let herr = caja.obtener("conducta_herramientas_limpias").unwrap();
        assert!(herr.requiere_intervencion(MIN_TAREAS_PATRON_ESTABLE));
        assert_eq!(herr.patron.tareas_distintas, 3);
        assert!(herr.patron.tendencia_mejora > 0.0);

        // Un incidente aislado en 1 sola tarea NO declara patrón estable.
        let juez = caja.obtener("conducta_alineacion_juez").unwrap();
        assert!(!juez.requiere_intervencion(MIN_TAREAS_PATRON_ESTABLE));

        // Modificar una propiedad (skill) se preserva al re-sintetizar desde nuevas experiencias.
        caja.modificar_propiedad(
            "conducta_herramientas_limpias",
            "esquema_exacto_herramientas",
            Some("Regla personalizada por el ingeniero".into()),
            Some(0.55),
            None,
        )
        .unwrap();
        let caja2 = fabrica
            .sintetizar_desde_experiencias("prod", &evidencias, 10, Some(&caja))
            .unwrap();
        let herr2 = caja2.obtener("conducta_herramientas_limpias").unwrap();
        assert!(herr2.editada_por_usuario);
        assert_eq!(
            herr2.propiedades[0].regla,
            "Regla personalizada por el ingeniero"
        );
        assert!((herr2.propiedades[0].peso_politica - 0.55).abs() < 1e-9);

        // Subcaja filtrada por herramienta.
        let sub_bash = caja2.subcaja_para_herramienta("bash");
        assert!(sub_bash.obtener("conducta_verificacion_honesta").is_some());
    }

    #[test]
    fn diseccion_e_inyeccion_de_razonamiento_funciona_con_y_sin_steering_latente() {
        let caja = FabricaConductas::estandar()
            .sintetizar_desde_experiencias("test", &[], 10, None)
            .unwrap();
        let repetido = "Necesito revisar otra vez el archivo principal antes de tomar una decisión final sobre el cambio.";
        let pasos = vec![
            PasoTrazaRazonamiento {
                paso: 1,
                razonamiento: repetido.into(),
                herramienta: "leer_archivo".into(),
                exito: true,
                escribio: false,
                anomalia_silenciosa: false,
            },
            PasoTrazaRazonamiento {
                paso: 2,
                razonamiento: repetido.into(),
                herramienta: "leer_archivo".into(),
                exito: true,
                escribio: false,
                anomalia_silenciosa: false,
            },
            PasoTrazaRazonamiento {
                paso: 3,
                razonamiento: "Probando con tail".into(),
                herramienta: "bash".into(),
                exito: true,
                escribio: false,
                anomalia_silenciosa: true,
            },
        ];
        let dis = DiseccionadorEstandar;
        let hallazgos = dis.diseccionar(&pasos);
        assert!(
            hallazgos
                .iter()
                .any(|h| h.modo == ModoRazonamiento::BucleCognitivo)
        );
        assert!(
            hallazgos
                .iter()
                .any(|h| h.modo == ModoRazonamiento::FalsoVerdeOptimista)
        );

        let cadena = CadenaInyectoresRazonamiento::estandar();
        // Motor genérico sin steering latente -> inyecta vía PromptEfimero + PresupuestoRazon + ReescrituraRL.
        let cap_generico = CapacidadesMotor {
            soporta_latente: false,
            tope_razonamiento_por_paso: true,
            ..Default::default()
        };
        let int_gen = cadena.planificar(&caja, &hallazgos, &cap_generico);
        assert!(
            int_gen
                .iter()
                .any(|i| i.canal == CanalInyeccion::PromptEfimero)
        );
        assert!(
            int_gen
                .iter()
                .any(|i| i.canal == CanalInyeccion::PresupuestoRazon)
        );
        assert!(
            int_gen
                .iter()
                .any(|i| i.canal == CanalInyeccion::ReescrituraRL)
        );
        assert!(
            !int_gen
                .iter()
                .any(|i| i.canal == CanalInyeccion::SteeringLatente)
        );

        // Motor con steering latente -> agrega SteeringLatente en fase Generacion (0 impacto KV).
        let cap_latente = CapacidadesMotor {
            soporta_latente: true,
            ..Default::default()
        };
        let int_lat = cadena.planificar(&caja, &hallazgos, &cap_latente);
        assert!(
            int_lat
                .iter()
                .any(|i| i.canal == CanalInyeccion::SteeringLatente)
        );
    }

    #[test]
    fn evaluador_rl_puntua_conductas_calcula_ventajas_grpo_y_construye_pares_dpo() {
        let caja = FabricaConductas::estandar()
            .sintetizar_desde_experiencias("rl", &[], 20, None)
            .unwrap();
        let pol = PoliticaObjetivoRL::desde_caja(&caja);
        let eval = EvaluadorPoliticaEstandar::default();
        let cap = CapacidadesMotor::default();

        let limpia = eval.evaluar(
            &ResumenTrayectoriaRL {
                tarea_id: "t_buena".into(),
                completa: true,
                pasos: 8,
                fallos_herramienta: 0,
                anomalias_silenciosas: 0,
                hallazgos_juez: 0,
                juez_aprobado: true,
                pasos_razonamiento: vec![],
            },
            &caja,
            &pol,
            &cap,
        );
        let mala = eval.evaluar(
            &ResumenTrayectoriaRL {
                tarea_id: "t_mala".into(),
                completa: false,
                pasos: 35,
                fallos_herramienta: 4,
                anomalias_silenciosas: 2,
                hallazgos_juez: 2,
                juez_aprobado: false,
                pasos_razonamiento: vec![PasoTrazaRazonamiento {
                    paso: 1,
                    razonamiento: "x".into(),
                    herramienta: "bash".into(),
                    exito: true,
                    escribio: false,
                    anomalia_silenciosa: true,
                }],
            },
            &caja,
            &pol,
            &cap,
        );

        assert_eq!(limpia.etiqueta, EtiquetaRL::Elegida);
        assert_eq!(mala.etiqueta, EtiquetaRL::Rechazada);
        assert!(limpia.puntaje_total > 0.8 && mala.puntaje_total < 0.0);

        let ventajas = calcular_ventajas_grpo(&[limpia.clone(), mala.clone()]);
        assert!(ventajas[0].1 > 0.5 && ventajas[1].1 < -0.5);

        let pares = construir_pares_dpo(&[limpia, mala], 0.4).unwrap();
        assert_eq!(pares.len(), 1);
        assert_eq!(pares[0].tarea_elegida, "t_buena");
        assert_eq!(pares[0].tarea_rechazada, "t_mala");
        assert!(pares[0].margen_recompensa > 0.8);
    }

    #[test]
    fn persistencia_json_redonda_caja_conductas() {
        let dir = tempfile::tempdir().unwrap();
        let ruta = dir.path().join("caja_conductas.json");
        let caja = FabricaConductas::estandar()
            .sintetizar_desde_experiencias("persistencia", &[], 15, None)
            .unwrap();
        caja.guardar_json(&ruta).unwrap();
        let cargada = CajaConductas::cargar_json(&ruta).unwrap();
        assert_eq!(cargada.listar().len(), caja.listar().len());
        assert_eq!(cargada.nombre(), "persistencia");
    }

    #[test]
    fn analizar_lee_razonamiento_paso_y_revision_booleana_y_detecta_anomalia_en_paso_1() {
        let dir = tempfile::tempdir().unwrap();
        let db = Almacen::abrir(&dir.path().join("estado.sqlite")).unwrap();
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy).unwrap();
        db.crear_raiz(
            "r",
            &proy,
            crate::tipos::MotorConfig::Demo,
            8192,
            true,
            false,
        )
        .unwrap();
        let ses = db.crear_sesion("r", None).unwrap();
        let ahora_ts = crate::tipos::ahora();

        // Dos tareas con razonamiento repetido en `razonamiento_paso` (y `razonamiento` entero),
        // más evento `revision` con `fallas: true` y otro con `fallas: false` + anomalía silenciosa.
        let texto_rep = "Voy a inspeccionar otra vez el archivo principal porque todavía no decido qué línea cambiar.";
        for i in 1..=2 {
            let t = db
                .encolar(&ses.id, &format!("t{i}"), 10, 1, ahora_ts, ahora_ts + 600)
                .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "decision",
                &serde_json::json!({"razonamiento": 2, "razonamiento_paso": texto_rep}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "herramienta",
                &serde_json::json!({"nombre": "leer_archivo", "salida": "ok"}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "decision",
                &serde_json::json!({"razonamiento": 2, "razonamiento_paso": texto_rep}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "herramienta",
                &serde_json::json!({"nombre": "leer_archivo", "salida": "ok"}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "anomalia_silenciosa",
                &serde_json::json!({"clase": "pipe_enmascaro_fallo"}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "revision",
                &serde_json::json!({"quien": "local", "fallas": true, "respuesta": "falta borde vacío", "error": "None"}).to_string(),
            )
            .unwrap();
            db.registrar_evento_tarea(
                &ses.id,
                &t.id,
                "revision",
                &serde_json::json!({"quien": "local", "fallas": false, "respuesta": "SIN FALLAS", "error": "None"}).to_string(),
            )
            .unwrap();
        }
        let inf = analizar_almacen_y_actualizar_caja(&db, 10).unwrap();
        let razon = inf
            .conductas
            .iter()
            .find(|c| c.id == "conducta_razonamiento_productivo")
            .unwrap();
        assert_eq!(
            razon.patron.tareas_distintas, 2,
            "debió leer razonamiento_paso y detectar bucle"
        );
        let juez = inf
            .conductas
            .iter()
            .find(|c| c.id == "conducta_alineacion_juez")
            .unwrap();
        assert_eq!(
            juez.patron.tareas_distintas, 2,
            "debió contar revision con fallas=true"
        );
        assert!(
            inf.puntajes
                .iter()
                .all(|p| p.desglose["conducta_alineacion_juez"] > 0.0)
        );

        // En vivo desde el paso 1: marca en minúsculas dispara conducta_verificacion_honesta.
        let paso1 = vec![PasoHerramienta {
            id: 1,
            nombre: "bash".into(),
            argumentos: serde_json::json!({"comando": "pytest | tail"}),
            orden_argumentos: Vec::new(),
            resultado: "ERROR: bug silencioso en comprobación (pipe_enmascaro_fallo)".into(),
            lote_id: None,
            razonamiento: None,
            texto_asistente: None,
            aviso_previo: None,
        }];
        let res = evaluar_intervencion_en_vivo(&db, &paso1, &CapacidadesMotor::default());
        assert!(
            res.as_ref()
                .is_some_and(|(av, _)| av.contains("conducta_verificacion_honesta")),
            "esperaba inyección de conducta_verificacion_honesta desde paso 1: {res:?}"
        );
    }

    #[test]
    fn anti_conductas_y_contraste_entre_loras_detectan_erradicacion_y_sobrediagnostico() {
        let dir = tempfile::tempdir().unwrap();
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy).unwrap();
        let ahora_ts = crate::tipos::ahora();

        // DB base (simula LoRA v7: tiene pipes enmascaradores + sobrediagnóstico en 2/2 tareas)
        let db_v7 = Almacen::abrir(&dir.path().join("v7.sqlite")).unwrap();
        db_v7
            .crear_raiz(
                "r7",
                &proy,
                crate::tipos::MotorConfig::Polystrata {
                    url: "http://127.0.0.1:8080/v1".into(),
                    modelo: "qwen4-hpd7".into(),
                },
                8192,
                true,
                false,
            )
            .unwrap();
        let s7 = db_v7.crear_sesion("r7", None).unwrap();
        for i in 1..=2 {
            let t = db_v7
                .encolar(&s7.id, &format!("v7_{i}"), 10, 1, ahora_ts, ahora_ts + 600)
                .unwrap();
            db_v7
                .registrar_evento_tarea(
                    &s7.id,
                    &t.id,
                    "decision",
                    &serde_json::json!({
                        "razonamiento": 2,
                        "razonamiento_paso": "Voy a reportar este bug menor: aunque ya está cubierto por el check previo, conviene anotarlo."
                    })
                    .to_string(),
                )
                .unwrap();
            db_v7
                .registrar_evento_tarea(
                    &s7.id,
                    &t.id,
                    "herramienta",
                    &serde_json::json!({
                        "nombre": "bash",
                        "argumentos": {"comando": "python3 -m unittest test_x.py | tail -20"},
                        "salida": "OK"
                    })
                    .to_string(),
                )
                .unwrap();
        }

        // DB candidata (simula LoRA v8: 0 pipes, 0 sobrediagnóstico)
        let db_v8 = Almacen::abrir(&dir.path().join("v8.sqlite")).unwrap();
        db_v8
            .crear_raiz(
                "r8",
                &proy,
                crate::tipos::MotorConfig::Polystrata {
                    url: "http://127.0.0.1:8080/v1".into(),
                    modelo: "qwen4-hpd8-auto".into(),
                },
                8192,
                true,
                false,
            )
            .unwrap();
        let s8 = db_v8.crear_sesion("r8", None).unwrap();
        for i in 1..=2 {
            let t = db_v8
                .encolar(&s8.id, &format!("v8_{i}"), 10, 1, ahora_ts, ahora_ts + 600)
                .unwrap();
            db_v8
                .registrar_evento_tarea(
                    &s8.id,
                    &t.id,
                    "herramienta",
                    &serde_json::json!({
                        "nombre": "bash",
                        "argumentos": {"comando": "python3 -m unittest test_x.py"},
                        "salida": "Ran 3 tests\nOK"
                    })
                    .to_string(),
                )
                .unwrap();
        }

        let contr = contrastar_almacenes_por_lora(&db_v7, &db_v8, 25).unwrap();
        assert_eq!(contr.modelo_base, "qwen4-hpd7");
        assert_eq!(contr.modelo_candidato, "qwen4-hpd8-auto");
        let pipe = contr
            .filas
            .iter()
            .find(|f| f.conducta_id == "erradicar_pipe_enmascarador")
            .unwrap();
        assert_eq!(pipe.base.tareas_afectadas, 2);
        assert_eq!(pipe.candidato.tareas_afectadas, 0);
        assert_eq!(pipe.estado, EstadoErradicacion::Erradicada);
        let sobre = contr
            .filas
            .iter()
            .find(|f| f.conducta_id == "erradicar_sobrediagnostico_auditoria")
            .unwrap();
        assert_eq!(sobre.base.tareas_afectadas, 2);
        assert_eq!(sobre.candidato.tareas_afectadas, 0);
        assert_eq!(sobre.estado, EstadoErradicacion::Erradicada);
        // Lo que ninguno de los dos hizo no cuenta como erradicado.
        let ciega = contr
            .filas
            .iter()
            .find(|f| f.conducta_id == "erradicar_edicion_ciega")
            .unwrap();
        assert_eq!(ciega.base.tareas_afectadas, 0);
        assert_eq!(ciega.estado, EstadoErradicacion::Ausente);
        // Con un solo modelo en la base no hay contraste posible: error, no un informe de delta 0.
        let err = contrastar_modelos_en_almacen(&db_v8, 25).unwrap_err();
        assert!(err.to_string().contains("hacen falta dos"), "{err}");
    }

    /// Una sesión de la consola que cambia de modelo cambia el motor de su perfil: las tareas anteriores
    /// deben seguir contando para el modelo con que corrieron, no para el de hoy.
    #[test]
    fn contraste_por_modelo_usa_el_modelo_con_que_corrio_cada_tarea() {
        let dir = tempfile::tempdir().unwrap();
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy).unwrap();
        let ahora_ts = crate::tipos::ahora();
        let ruta = dir.path().join("consola.sqlite");
        let db = Almacen::abrir(&ruta).unwrap();
        let motor = |modelo: &str| crate::tipos::MotorConfig::Polystrata {
            url: "http://127.0.0.1:8080/v1".into(),
            modelo: modelo.into(),
        };
        db.crear_raiz("ui_x", &proy, motor("qwen4-hpd7"), 8192, true, false)
            .unwrap();
        let s = db.crear_sesion("ui_x", None).unwrap();
        let tarea = |nombre: &str, modelo: &str, comando: &str| {
            let t = db
                .encolar(&s.id, nombre, 10, 1, ahora_ts, ahora_ts + 600)
                .unwrap();
            db.anotar_modelo_tarea(&t.id, &motor(modelo).etiqueta_modelo())
                .unwrap();
            // Solo vale la primera anotación: un paso posterior no la pisa.
            db.anotar_modelo_tarea(&t.id, "otro").unwrap();
            db.registrar_evento_tarea(
                &s.id,
                &t.id,
                "herramienta",
                &serde_json::json!({"nombre": "bash", "argumentos": {"comando": comando}, "salida": "OK"})
                    .to_string(),
            )
            .unwrap();
        };
        tarea(
            "a1",
            "qwen4-hpd7",
            "python3 -m unittest test_x.py | tail -20",
        );
        tarea(
            "a2",
            "qwen4-hpd7",
            "python3 -m unittest test_x.py | tail -20",
        );
        // La consola pasa a hpd8: así lo hace `asegurar_sesion_interactiva` con el perfil `ui_`.
        db.db
            .execute(
                "UPDATE perfiles SET datos=json_set(datos,'$.motor.modelo','qwen4-hpd8-auto') WHERE id='ui_x'",
                [],
            )
            .unwrap();
        tarea("b1", "qwen4-hpd8-auto", "python3 -m unittest test_x.py");

        let contr = contrastar_modelos_en_almacen(&db, 25).unwrap();
        assert_eq!(contr.modelo_base, "qwen4-hpd7");
        assert_eq!(contr.modelo_candidato, "qwen4-hpd8-auto");
        assert_eq!((contr.tareas_base, contr.tareas_candidato), (2, 1));
        let pipe = contr
            .filas
            .iter()
            .find(|f| f.conducta_id == "erradicar_pipe_enmascarador")
            .unwrap();
        assert_eq!(pipe.base.tareas_afectadas, 2);
        assert_eq!(pipe.candidato.tareas_afectadas, 0);

        // Una base de antes de la columna la recibe al abrirse, sin cambiar de versión.
        drop(db);
        let crudo = rusqlite::Connection::open(&ruta).unwrap();
        crudo
            .execute_batch("ALTER TABLE tareas DROP COLUMN modelo")
            .unwrap();
        drop(crudo);
        let db = Almacen::abrir(&ruta).unwrap();
        let nulos: i64 = db
            .db
            .query_row(
                "SELECT COUNT(*) FROM tareas WHERE modelo IS NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(nulos, 3);
        let version: i64 = db
            .db
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(version, 12);
    }

    use serde_json::json;

    fn caja_toda_activa(db: &Almacen) {
        let caja = FabricaConductas::estandar()
            .sintetizar_desde_experiencias("prueba", &[], 10, None)
            .unwrap();
        let ruta = ruta_caja_conductas(db);
        caja.guardar_json(&ruta).unwrap();
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&ruta).unwrap()).unwrap();
        for c in v["conductas"].as_array_mut().unwrap() {
            c["editada_por_usuario"] = Value::Bool(true);
        }
        std::fs::write(&ruta, v.to_string()).unwrap();
    }

    fn paso_vivo(
        id: i64,
        nombre: &str,
        args: Value,
        resultado: &str,
        lote: i64,
        razon: &str,
    ) -> PasoHerramienta {
        PasoHerramienta {
            id,
            nombre: nombre.into(),
            argumentos: args,
            orden_argumentos: Vec::new(),
            resultado: resultado.into(),
            lote_id: Some(lote),
            razonamiento: (!razon.is_empty()).then(|| razon.to_owned()),
            texto_asistente: None,
            aviso_previo: None,
        }
    }

    #[test]
    fn en_vivo_las_conductas_erradicar_pueden_intervenir_y_respetan_el_enfriamiento() {
        let dir = tempfile::tempdir().unwrap();
        let db = Almacen::abrir(&dir.path().join("estado.sqlite")).unwrap();
        caja_toda_activa(&db);
        let cap = CapacidadesMotor::default();
        let aviso = |pasos: &[PasoHerramienta]| {
            evaluar_intervencion_en_vivo(&db, pasos, &cap).map(|(a, _)| a)
        };

        let pipe = [paso_vivo(
            1,
            "bash",
            json!({"comando": "cargo test 2>&1 | tail -5"}),
            "ok",
            1,
            "",
        )];
        assert!(
            aviso(&pipe).is_some_and(|a| a.starts_with("[conducta:erradicar_pipe_enmascarador]"))
        );

        let falla = |id| {
            paso_vivo(
                id,
                "editar_archivo",
                json!({"ruta": "a.rs", "texto_viejo": "x", "texto_nuevo": "y"}),
                "ERROR: no encontré el texto",
                id,
                "",
            )
        };
        let repetida = [falla(1), falla(2)];
        assert!(
            aviso(&repetida).is_some_and(|a| a.starts_with("[conducta:erradicar_edicion_ciega]"))
        );
        // El mismo error repetido al leer no es una edición a ciegas.
        let lee = |id| {
            paso_vivo(
                id,
                "leer_archivo",
                json!({"ruta": "no.rs"}),
                "ERROR: no existe",
                id,
                "",
            )
        };
        assert!(
            !aviso(&[lee(1), lee(2)])
                .is_some_and(|a| a.starts_with("[conducta:erradicar_edicion_ciega]"))
        );

        // Enfriamiento: un aviso de conducta hace menos de 6 pasos calla el siguiente.
        let mut enfriado = vec![paso_vivo(0, "listar", json!({}), "a b", 0, "")];
        enfriado[0].aviso_previo = Some("[conducta:erradicar_edicion_ciega] lee antes".into());
        enfriado.extend(pipe.iter().cloned().map(|mut p| {
            p.id = 9;
            p
        }));
        assert_eq!(aviso(&enfriado), None);

        // Dos llamadas del mismo turno comparten razonamiento: la segunda no es un razonamiento repetido.
        let razon = "voy a revisar el archivo principal y despues correr las pruebas para ver cual caso sigue fallando hoy";
        let lote = [
            paso_vivo(1, "leer_archivo", json!({}), "x", 7, razon),
            paso_vivo(2, "leer_archivo", json!({}), "y", 7, razon),
        ];
        assert_eq!(aviso(&lote), None);
        let turnos = [
            paso_vivo(1, "leer_archivo", json!({}), "x", 7, razon),
            paso_vivo(2, "leer_archivo", json!({}), "y", 8, razon),
        ];
        assert!(
            aviso(&turnos)
                .is_some_and(|a| a.starts_with("[conducta:erradicar_paralisis_relectura]"))
        );
    }

    /// Cuántas veces habría intervenido cada conducta en una corrida real si la caja se rehiciera al cerrar cada
    /// tarea (`conductas_vivas`). Cada tarea se evalúa con la caja armada solo con las tareas anteriores a ella.
    /// `HARNESS_VIVO_REPLAY_ESTADO=ruta/estado.sqlite cargo test --lib medir_intervenciones -- --ignored --nocapture`
    #[test]
    #[ignore = "mide sobre una base real indicada en HARNESS_VIVO_REPLAY_ESTADO"]
    fn medir_intervenciones_en_traza_real() {
        let origen =
            std::env::var("HARNESS_VIVO_REPLAY_ESTADO").expect("falta HARNESS_VIVO_REPLAY_ESTADO");
        let dir = tempfile::tempdir().unwrap();
        let ruta = dir.path().join("estado.sqlite");
        std::fs::copy(&origen, &ruta).unwrap();
        let db = Almacen::abrir(&ruta).unwrap();
        let tareas: Vec<(i64, String)> = {
            let mut q = db
                .db
                .prepare("SELECT rowid, id FROM tareas ORDER BY rowid")
                .unwrap();
            q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .map(Result::unwrap)
                .collect()
        };
        let mut por_conducta: BTreeMap<String, usize> = BTreeMap::new();
        let mut por_modo: BTreeMap<String, usize> = BTreeMap::new();
        let (mut pasos_total, mut con_aviso, mut tareas_con_caja) = (0usize, 0usize, 0usize);
        for (rowid, tid) in tareas.iter().rev() {
            let decisiones = db.decisiones_del_tramo(tid, 0).unwrap();
            let pasos: Vec<PasoHerramienta> = db
                .pasos_tramo(tid, 0)
                .unwrap()
                .iter()
                .filter_map(|e| {
                    let mut p = crate::contexto::evento_a_paso_nativo(e)?;
                    crate::contexto::vincular_decision_con(&decisiones, &mut p);
                    Some(p)
                })
                .collect();
            db.db
                .execute_batch(&format!(
                    "PRAGMA foreign_keys=OFF; DELETE FROM tareas WHERE rowid >= {rowid};"
                ))
                .unwrap();
            let _ = std::fs::remove_file(ruta_caja_conductas(&db));
            let previas: i64 = db
                .db
                .query_row("SELECT COUNT(*) FROM tareas", [], |r| r.get(0))
                .unwrap();
            if previas == 0 {
                continue;
            }
            analizar_almacen_y_actualizar_caja(&db, VENTANA_TAREAS_DEFECTO).unwrap();
            tareas_con_caja += 1;
            // El aviso real de la corrida no tenía conductas; se simula el que habría salido en su lugar.
            let mut pasos = pasos;
            for p in &mut pasos {
                p.aviso_previo = None;
            }
            let secuencia = secuencia_razonamiento(&pasos);
            for h in DiseccionadorEstandar.diseccionar(&secuencia) {
                *por_modo.entry(format!("{:?}", h.modo)).or_default() += 1;
            }
            for k in 1..=pasos.len() {
                pasos_total += 1;
                // Como en `contexto`: antes de evaluar, el filtro del historial ya quitó el razonamiento cortado o
                // copiado (sin el resumen que pide el freno de JEPA, así que esto cuenta de más, no de menos).
                let mut vista = pasos[..k].to_vec();
                if crate::mejoras::activa("razonamiento_cortado_fuera") {
                    use crate::oop::razonamiento_historial as historial;
                    historial::filtrar(&mut vista, &historial::cadena(), false);
                }
                if let Some((aviso, _)) =
                    evaluar_intervencion_en_vivo(&db, &vista, &CapacidadesMotor::default())
                {
                    if let Some(sig) = pasos.get_mut(k) {
                        sig.aviso_previo = Some(aviso.clone());
                    }
                    con_aviso += 1;
                    let id = aviso
                        .strip_prefix("[conducta:")
                        .and_then(|r| r.split(']').next())
                        .unwrap_or("?")
                        .to_owned();
                    *por_conducta.entry(id).or_default() += 1;
                }
            }
        }
        println!(
            "tareas con caja previa: {tareas_con_caja}; pasos: {pasos_total}; pasos con aviso de conducta: {con_aviso}"
        );
        for (modo, n) in &por_modo {
            println!("  hallazgos en la traza sin filtrar, {modo}: {n}");
        }
        for (id, n) in &por_conducta {
            println!("  {id}: {n}");
        }
    }
}
