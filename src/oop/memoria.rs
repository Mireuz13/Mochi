//! Memoria heredada polimórfica (`Global -> Proyecto -> Sesión -> Turno`) con revisiones
//! numeradas, aislamiento estricto por proyecto, sombreado por especificidad de ámbito y
//! no-resurrección de revisiones obsoletas (incluyendo re-verificación viva anti-TOCTOU).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

/// Ámbito jerárquico de un recuerdo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ambito {
    Global = 0,
    Proyecto = 1,
    Sesion = 2,
    Turno = 3,
}

impl Ambito {
    /// Jerarquía de herencia: `Global` (0) es el más amplio, `Turno` (3) el más específico.
    pub fn orden(&self) -> u8 {
        *self as u8
    }

    pub fn etiqueta(&self) -> &'static str {
        match self {
            Ambito::Global => "global",
            Ambito::Proyecto => "proyecto",
            Ambito::Sesion => "sesion",
            Ambito::Turno => "turno",
        }
    }
}

/// Clave compuesta de almacenamiento que evita colisiones entre ámbitos y proyectos.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ClaveEspacio {
    clave: String,
    ambito: Ambito,
    proyecto: Option<String>,
}

/// Recuerdo con revisión numerada y estado de aprobación explícito.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recuerdo {
    pub clave: String,
    pub revision: u32,
    pub aprobada: bool,
    pub ambito: Ambito,
    pub contenido: String,
    /// Identificador canónico de proyecto (`None` únicamente para `Ambito::Global`).
    pub proyecto: Option<String>,
}

impl Recuerdo {
    pub fn nuevo(
        clave: impl Into<String>,
        revision: u32,
        aprobada: bool,
        ambito: Ambito,
        contenido: impl Into<String>,
        proyecto: Option<String>,
    ) -> Self {
        Self {
            clave: clave.into(),
            revision,
            aprobada,
            ambito,
            contenido: contenido.into(),
            proyecto,
        }
    }

    /// Comprueba si este recuerdo pertenece al ámbito y proyecto activos (independiente de `aprobada`).
    pub fn pertenece_a(&self, ambito: Ambito, proyecto: Option<&str>) -> bool {
        if self.ambito.orden() > ambito.orden() {
            return false;
        }
        match self.ambito {
            Ambito::Global => self.proyecto.is_none(),
            Ambito::Proyecto | Ambito::Sesion | Ambito::Turno => {
                match (self.proyecto.as_deref(), proyecto) {
                    (Some(p_rec), Some(p_act)) => p_rec == p_act,
                    _ => false,
                }
            }
        }
    }

    /// Comprueba si este recuerdo está aprobado y autorizado para el ámbito y proyecto activos.
    pub fn autorizado_para(&self, ambito: Ambito, proyecto: Option<&str>) -> bool {
        self.aprobada && self.pertenece_a(ambito, proyecto)
    }
}

/// Trait polimórfico de memoria heredada.
pub trait Memoria: Send + Sync {
    /// Guarda o actualiza un recuerdo dentro de su espacio `(clave, ambito, proyecto)`.
    fn guardar(&self, recuerdo: Recuerdo);

    /// Busca una revisión específica dentro de `(clave, ambito, proyecto)`.
    fn buscar_en_espacio(
        &self,
        clave: &str,
        revision: u32,
        ambito: Ambito,
        proyecto: Option<&str>,
    ) -> Option<Recuerdo>;

    /// Devuelve hasta `max` candidatos autorizados y vigentes para `(ambito, proyecto, consulta)`
    /// sin volcar el historial completo al prompt ni resucitar revisiones obsoletas.
    fn candidatos_autorizados(
        &self,
        ambito: Ambito,
        proyecto: Option<&str>,
        consulta: &str,
        max: usize,
    ) -> Vec<Recuerdo>;

    /// Comprueba en vivo (anti-TOCTOU) que `(clave, revision)` sigue siendo la revisión vigente
    /// y aprobada para `(ambito, proyecto)` en el momento exacto de la inyección.
    fn sigue_vigente(
        &self,
        clave: &str,
        revision: u32,
        ambito: Ambito,
        proyecto: Option<&str>,
    ) -> bool;

    /// O11: verificación anti-TOCTOU exacta incluyendo ámbito y contenido del recuerdo candidato.
    fn vigente_exacto(&self, rec: &Recuerdo, ambito: Ambito, proyecto: Option<&str>) -> bool {
        self.sigue_vigente(&rec.clave, rec.revision, ambito, proyecto)
    }
}

/// Normaliza palabras significativas (>= 3 caracteres) para puntuación léxica rápida.
/// Minúsculas y sin tildes, como el `unicode61` de la memoria en SQLite: un modelo que escribe "edicion" o "rapido" tiene
/// que encontrar el recuerdo "edición rápida".
pub(crate) fn plegar(texto: &str) -> String {
    texto
        .to_lowercase()
        .chars()
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ä' | 'ã' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ñ' => 'n',
            'ç' => 'c',
            otro => otro,
        })
        .collect()
}

pub(crate) fn tokens_significativos(texto: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "para", "como", "pero", "este", "esta", "esto", "unos", "unas", "sobre", "desde", "hasta",
        "entre", "cuando", "donde", "porque", "quien", "todo", "toda", "todos", "todas", "solo",
        "puede", "pueden", "debe", "deben", "tiene", "tienen", "hacer", "con", "sin", "por", "que",
        "los", "las", "del", "una", "uno", "mas", "the", "and", "for", "with", "that", "this",
        "from", "into",
    ];
    plegar(texto)
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|w| w.chars().count() >= 3 && !STOPWORDS.contains(w))
        .map(String::from)
        .collect()
}

pub(crate) fn puntuacion_relevancia(consulta: &str, recuerdo: &Recuerdo) -> f32 {
    let q_trim = plegar(consulta.trim());
    if q_trim.is_empty() {
        return 0.0;
    }
    let clave_l = plegar(&recuerdo.clave);
    let cont_l = plegar(&recuerdo.contenido);
    if clave_l.contains(&q_trim) || cont_l.contains(&q_trim) {
        return 1.0;
    }
    let q_toks = tokens_significativos(&q_trim);
    if q_toks.is_empty() {
        return 0.0;
    }
    let mut r_toks = tokens_significativos(&recuerdo.clave);
    r_toks.extend(tokens_significativos(&recuerdo.contenido));
    if r_toks.is_empty() {
        return 0.0;
    }
    let comunes = q_toks.intersection(&r_toks).count();
    if comunes == 0 {
        return 0.0;
    }
    let cobertura_q = comunes as f32 / q_toks.len() as f32;
    let cobertura_r = comunes as f32 / r_toks.len() as f32;
    (0.75 * cobertura_q + 0.25 * cobertura_r).min(0.99)
}

/// Memoria heredada en memoria de proceso (`Global -> Proyecto -> Sesión -> Turno`).
///
/// Garantías:
/// 1. Indexada por `(clave, ambito, proyecto)`: ámbitos y proyectos distintos nunca se sobrescriben.
/// 2. Aislamiento estricto: un turno en proyecto A nunca ve recuerdos de proyecto B.
/// 3. Sin resurrección de obsoletos: dentro de cada `(clave, ambito, proyecto)` solo importa la
///    última revisión por número; si esa revisión fue retirada (`aprobada=false`), revisiones
///    anteriores jamás vuelven a ser elegibles.
/// 4. Sombreado jerárquico: si una misma `clave` existe en `Global` y `Proyecto`/`Sesión`/`Turno`,
///    el ámbito más específico sombrea al padre (incluso si el ámbito hijo retiró su última revisión).
pub struct MemoriaHeredada {
    historial: Mutex<HashMap<ClaveEspacio, Vec<Recuerdo>>>,
}

impl MemoriaHeredada {
    pub fn nueva() -> Self {
        Self {
            historial: Mutex::new(HashMap::new()),
        }
    }

    /// Carga de forma solo-lectura las notas de `consola-local/memoria` (`general.md` como
    /// `Global` y la memoria del proyecto actual como `Proyecto`) dentro del árbol heredado.
    pub fn desde_consola(estado_dir: &Path, cwd: &str) -> Self {
        let mem = Self::nueva();
        let proyecto_canon = crate::herramientas::realpath(cwd);
        for (alcance, ambito, proy) in [
            ("general", Ambito::Global, None),
            ("proyecto", Ambito::Proyecto, Some(proyecto_canon)),
        ] {
            let ruta = crate::instrucciones::archivo_memoria(estado_dir, cwd, alcance);
            if !ruta.is_file() {
                continue;
            }
            let Ok(texto) = std::fs::read_to_string(&ruta) else {
                continue;
            };
            for (idx, linea) in crate::herramientas::splitlines(&texto)
                .into_iter()
                .enumerate()
            {
                let limpia = linea.trim();
                if limpia.is_empty() {
                    continue;
                }
                let contenido = limpia.strip_prefix("- ").unwrap_or(limpia).trim();
                if contenido.is_empty() {
                    continue;
                }
                mem.insertar(Recuerdo::nuevo(
                    format!("{alcance}-{}", idx + 1),
                    1,
                    true,
                    ambito,
                    contenido,
                    proy.clone(),
                ));
            }
        }
        mem
    }

    pub fn insertar(&self, recuerdo: Recuerdo) {
        let espacio = ClaveEspacio {
            clave: recuerdo.clave.clone(),
            ambito: recuerdo.ambito,
            proyecto: recuerdo.proyecto.clone(),
        };
        let mut h = self.historial.lock().unwrap();
        let lista = h.entry(espacio).or_default();
        if let Some(pos) = lista.iter().position(|r| r.revision == recuerdo.revision) {
            lista[pos] = recuerdo;
        } else {
            lista.push(recuerdo);
            lista.sort_by_key(|r| r.revision);
        }
    }

    /// Retira una revisión específica en su espacio `(clave, ambito, proyecto)`.
    pub fn retirar_en_espacio(
        &self,
        clave: &str,
        revision: u32,
        ambito: Ambito,
        proyecto: Option<&str>,
    ) -> bool {
        let espacio = ClaveEspacio {
            clave: clave.to_string(),
            ambito,
            proyecto: proyecto.map(String::from),
        };
        let mut h = self.historial.lock().unwrap();
        let Some(lista) = h.get_mut(&espacio) else {
            return false;
        };
        let mut cambio = false;
        for r in lista.iter_mut().filter(|r| r.revision == revision) {
            r.aprobada = false;
            cambio = true;
        }
        cambio
    }

    /// Retira una revisión por `(clave, revision)` en todos los espacios donde aparezca.
    pub fn retirar(&self, clave: &str, revision: u32) -> bool {
        let mut h = self.historial.lock().unwrap();
        let mut cambio = false;
        for (esp, lista) in h.iter_mut() {
            if esp.clave != clave {
                continue;
            }
            for r in lista.iter_mut().filter(|r| r.revision == revision) {
                r.aprobada = false;
                cambio = true;
            }
        }
        cambio
    }

    /// Total de revisiones almacenadas (para diagnóstico, nunca se vuelca al prompt).
    pub fn total_revisiones(&self) -> usize {
        let h = self.historial.lock().unwrap();
        h.values().map(Vec::len).sum()
    }

    /// Resuelve para cada `clave` el estado vigente aplicando:
    /// 1) Aislamiento estricto por `(ambito, proyecto)`.
    /// 2) Solo la última revisión por número dentro de cada espacio (retirar r2 NO resucita r1).
    /// 3) Sombreado de ámbito más específico sobre el padre (si Proyecto define/retira `clave`,
    ///    sombrea la versión Global de `clave`).
    fn vigentes_sombreados(&self, ambito: Ambito, proyecto: Option<&str>) -> Vec<Recuerdo> {
        let h = self.historial.lock().unwrap();
        // Por cada clave, guardamos la entrada de ámbito más específico (y su última revisión).
        let mut por_clave: HashMap<&str, (u8, &Recuerdo)> = HashMap::new();
        for lista in h.values() {
            let Some(ultima) = lista.iter().max_by_key(|r| r.revision) else {
                continue;
            };
            if !ultima.pertenece_a(ambito, proyecto) {
                continue;
            }
            let ord = ultima.ambito.orden();
            match por_clave.get(ultima.clave.as_str()) {
                Some(&(ord_prev, prev))
                    if ord_prev > ord || (ord_prev == ord && prev.revision >= ultima.revision) => {}
                _ => {
                    por_clave.insert(ultima.clave.as_str(), (ord, ultima));
                }
            }
        }
        por_clave
            .into_values()
            .filter(|(_, r)| r.aprobada)
            .map(|(_, r)| r.clone())
            .collect()
    }
}

impl Default for MemoriaHeredada {
    fn default() -> Self {
        Self::nueva()
    }
}

impl Memoria for MemoriaHeredada {
    fn guardar(&self, recuerdo: Recuerdo) {
        self.insertar(recuerdo);
    }

    fn buscar_en_espacio(
        &self,
        clave: &str,
        revision: u32,
        ambito: Ambito,
        proyecto: Option<&str>,
    ) -> Option<Recuerdo> {
        let espacio = ClaveEspacio {
            clave: clave.to_string(),
            ambito,
            proyecto: proyecto.map(String::from),
        };
        let h = self.historial.lock().unwrap();
        h.get(&espacio)
            .and_then(|lista| lista.iter().find(|r| r.revision == revision).cloned())
    }

    fn candidatos_autorizados(
        &self,
        ambito: Ambito,
        proyecto: Option<&str>,
        consulta: &str,
        max: usize,
    ) -> Vec<Recuerdo> {
        if max == 0 {
            return Vec::new();
        }
        let vigentes = self.vigentes_sombreados(ambito, proyecto);
        let mut puntuados: Vec<(f32, Recuerdo)> = vigentes
            .into_iter()
            .filter_map(|r| {
                let sc = puntuacion_relevancia(consulta, &r);
                (sc > 0.0).then_some((sc, r))
            })
            .collect();
        puntuados.sort_by(|(sa, a), (sb, b)| {
            sb.total_cmp(sa)
                .then_with(|| b.ambito.orden().cmp(&a.ambito.orden()))
                .then_with(|| b.revision.cmp(&a.revision))
                .then_with(|| a.clave.cmp(&b.clave))
        });
        puntuados.truncate(max);
        puntuados.into_iter().map(|(_, r)| r).collect()
    }

    fn sigue_vigente(
        &self,
        clave: &str,
        revision: u32,
        ambito: Ambito,
        proyecto: Option<&str>,
    ) -> bool {
        self.vigentes_sombreados(ambito, proyecto)
            .into_iter()
            .any(|r| r.clave == clave && r.revision == revision && r.aprobada)
    }

    fn vigente_exacto(&self, rec: &Recuerdo, ambito: Ambito, proyecto: Option<&str>) -> bool {
        // O11: cierra brecha anti-TOCTOU comprobando también ámbito y contenido exactos del recuerdo ganador.
        self.vigentes_sombreados(ambito, proyecto)
            .into_iter()
            .any(|r| {
                r.clave == rec.clave
                    && r.revision == rec.revision
                    && r.ambito == rec.ambito
                    && r.proyecto == rec.proyecto
                    && r.contenido == rec.contenido
                    && r.aprobada
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aislamiento_estricto_y_misma_clave_revision_en_distintos_ambitos_no_se_sobrescriben() {
        let m = MemoriaHeredada::nueva();
        m.insertar(Recuerdo::nuevo(
            "puerto",
            1,
            true,
            Ambito::Global,
            "puerto global 8000",
            None,
        ));
        m.insertar(Recuerdo::nuevo(
            "puerto",
            1,
            true,
            Ambito::Proyecto,
            "puerto proyecto clinica 8080",
            Some("clinica".into()),
        ));
        m.insertar(Recuerdo::nuevo(
            "puerto",
            1,
            true,
            Ambito::Proyecto,
            "puerto proyecto secreto 9999",
            Some("otro".into()),
        ));

        // Ninguno sobrescribió al otro: existen los 3 espacios separados.
        assert_eq!(m.total_revisiones(), 3);
        assert!(
            m.buscar_en_espacio("puerto", 1, Ambito::Global, None)
                .is_some()
        );
        assert!(
            m.buscar_en_espacio("puerto", 1, Ambito::Proyecto, Some("clinica"))
                .is_some()
        );
        assert!(
            m.buscar_en_espacio("puerto", 1, Ambito::Proyecto, Some("otro"))
                .is_some()
        );

        // Consulta en proyecto "clinica": solo devuelve su versión, 0 candidatos de "otro".
        let cand_clinica = m.candidatos_autorizados(Ambito::Turno, Some("clinica"), "puerto", 2);
        assert_eq!(cand_clinica.len(), 1);
        assert_eq!(cand_clinica[0].proyecto.as_deref(), Some("clinica"));
        assert!(cand_clinica[0].contenido.contains("8080"));
        assert!(
            cand_clinica
                .iter()
                .all(|r| r.proyecto.as_deref() != Some("otro"))
        );

        // Consulta sin proyecto (Global): solo ve Global.
        let cand_global = m.candidatos_autorizados(Ambito::Global, None, "puerto", 2);
        assert_eq!(cand_global.len(), 1);
        assert_eq!(cand_global[0].ambito, Ambito::Global);
    }

    #[test]
    fn retirar_ultima_revision_no_resucita_revision_obsoleta() {
        let m = MemoriaHeredada::nueva();
        m.insertar(Recuerdo::nuevo(
            "politica",
            1,
            true,
            Ambito::Proyecto,
            "politica vieja rev 1",
            Some("clinica".into()),
        ));
        m.insertar(Recuerdo::nuevo(
            "politica",
            2,
            true,
            Ambito::Proyecto,
            "politica nueva rev 2",
            Some("clinica".into()),
        ));

        // Antes de retirar: solo r2 es vigente.
        assert!(m.sigue_vigente("politica", 2, Ambito::Turno, Some("clinica")));
        assert!(!m.sigue_vigente("politica", 1, Ambito::Turno, Some("clinica")));

        // Retirar r2 NO debe resucitar r1.
        assert!(m.retirar_en_espacio("politica", 2, Ambito::Proyecto, Some("clinica")));
        let cands = m.candidatos_autorizados(Ambito::Turno, Some("clinica"), "politica", 2);
        assert!(cands.is_empty(), "no debe resucitar r1 tras retirar r2");
        assert!(!m.sigue_vigente("politica", 1, Ambito::Turno, Some("clinica")));
        assert!(!m.sigue_vigente("politica", 2, Ambito::Turno, Some("clinica")));
    }

    #[test]
    fn sombreado_hijo_sobre_padre_misma_clave() {
        let m = MemoriaHeredada::nueva();
        m.insertar(Recuerdo::nuevo(
            "estilo",
            2,
            true,
            Ambito::Global,
            "estilo global antiguo",
            None,
        ));
        m.insertar(Recuerdo::nuevo(
            "estilo",
            1,
            true,
            Ambito::Proyecto,
            "estilo proyecto vigente",
            Some("app".into()),
        ));

        let cand = m.candidatos_autorizados(Ambito::Turno, Some("app"), "estilo", 2);
        assert_eq!(cand.len(), 1);
        assert_eq!(cand[0].ambito, Ambito::Proyecto);
        assert_eq!(cand[0].contenido, "estilo proyecto vigente");
    }

    #[test]
    fn la_relevancia_no_depende_de_las_tildes() {
        let r = Recuerdo::nuevo(
            "estilo",
            1,
            true,
            Ambito::Global,
            "Prefiere la edición rápida de archivos pequeños",
            None,
        );
        assert_eq!(puntuacion_relevancia("edicion rapida", &r), 1.0);
        assert!(puntuacion_relevancia("rapido edicion archivos", &r) > 0.4);
    }

    #[test]
    fn cien_notas_devuelven_como_maximo_dos_candidatos() {
        let m = MemoriaHeredada::nueva();
        for i in 0..100 {
            m.insertar(Recuerdo::nuevo(
                format!("nota-{i}"),
                1,
                true,
                if i % 2 == 0 {
                    Ambito::Global
                } else {
                    Ambito::Proyecto
                },
                format!("regla de migracion base datos numero {i}"),
                if i % 2 == 0 {
                    None
                } else {
                    Some("repo".into())
                },
            ));
        }
        assert_eq!(m.total_revisiones(), 100);
        let cand = m.candidatos_autorizados(Ambito::Turno, Some("repo"), "migracion base datos", 2);
        assert_eq!(cand.len(), 2);
    }

    #[test]
    fn puente_desde_consola_carga_general_y_proyecto() {
        let tmp = tempfile::tempdir().unwrap();
        let proy = tmp.path().join("mi-proyecto");
        std::fs::create_dir_all(&proy).unwrap();
        let cwd = proy.to_string_lossy().to_string();

        let _ = crate::instrucciones::recordar(
            tmp.path(),
            &serde_json::json!({"nota": "Usar siempre UTF-8 en respaldos globales", "alcance": "general"}),
            &cwd,
        )
        .unwrap();
        let _ = crate::instrucciones::recordar(
            tmp.path(),
            &serde_json::json!({"nota": "El servidor local corre pruebas en puerto 29095", "alcance": "proyecto"}),
            &cwd,
        )
        .unwrap();

        let mem = MemoriaHeredada::desde_consola(tmp.path(), &cwd);
        assert_eq!(mem.total_revisiones(), 2);
        let canon = crate::herramientas::realpath(&cwd);
        let cands =
            mem.candidatos_autorizados(Ambito::Turno, Some(&canon), "puerto pruebas servidor", 2);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].ambito, Ambito::Proyecto);
        assert!(cands[0].contenido.contains("29095"));
    }
}
