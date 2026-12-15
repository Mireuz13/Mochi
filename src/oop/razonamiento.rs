//! Niveles de razonamiento (R0–R3) y clasificador adaptativo rápido (< 1 ms en CPU).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NivelRazon {
    R0Mecanico,
    R1Tactico,
    R2Analitico,
    R3Maximo,
}

impl NivelRazon {
    pub fn codigo(self) -> &'static str {
        match self {
            Self::R0Mecanico => "R0",
            Self::R1Tactico => "R1",
            Self::R2Analitico => "R2",
            Self::R3Maximo => "R3",
        }
    }
}

fn normalizar_texto(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| match c {
            'á' | 'à' | 'ä' | 'â' => 'a',
            'é' | 'è' | 'ë' | 'ê' => 'e',
            'í' | 'ì' | 'ï' | 'î' => 'i',
            'ó' | 'ò' | 'ö' | 'ô' => 'o',
            'ú' | 'ù' | 'ü' | 'û' => 'u',
            'ñ' => 'n',
            _ => c,
        })
        .collect()
}

/// Clasifica el pedido inicial (`n = 1`) en < 1 ms sin llamar a ningún modelo.
pub fn clasificar_pedido_razonamiento(pedido: &str) -> NivelRazon {
    let p = normalizar_texto(pedido);
    let t = p.trim();

    if t.starts_with("[mision ") && (t.contains("· plan]") || t.contains("· revision]")) {
        return NivelRazon::R3Maximo;
    }

    const PATRONES_R3: &[&str] = &[
        "base de datos",
        "bases de datos",
        "modelo de datos",
        "entidad-relacion",
        "entidad relacion",
        "esquema sql",
        "esquema de base",
        "esquema relacional",
        "esquema postgres",
        "esquema sqlite",
        "disena ",
        "disenar ",
        "diseno de ",
        "arquitectura",
        "migracion",
        "migraciones",
        "normaliz",
        "transaccion",
        "concurrencia",
        "deadlock",
        "consistencia",
        "replicacion",
        "sharding",
        "particion",
        "indices compuestos",
        "indice compuesto",
        "clave foranea",
        "claves foraneas",
        "foreign key",
        "planifica ",
        "planificar ",
        "plan de ",
        "auditoria de seguridad",
        "control de acceso",
        "autenticacion",
        "autorizacion",
        "microservicio",
        "redisen",
        "refactoriza",
        "compilador",
        "algoritmo",
        "infraestructura",
    ];
    const PATRONES_PALABRA_R3: &[&str] = &["ddl", "schema", "rbac"];
    let tiene_palabra_r3 = PATRONES_PALABRA_R3.iter().any(|kw| {
        t.split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|w| w == *kw)
    });
    if tiene_palabra_r3 || PATRONES_R3.iter().any(|k| t.contains(k)) {
        return NivelRazon::R3Maximo;
    }

    let lineas_no_vacias: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let vinetas = lineas_no_vacias
        .iter()
        .filter(|l| {
            l.starts_with("- ")
                || l.starts_with("* ")
                || l.starts_with("1.")
                || l.starts_with("2.")
                || l.starts_with("3.")
                || l.starts_with("1)")
                || l.starts_with("2)")
        })
        .count();
    if t.chars().count() >= 500 || (lineas_no_vacias.len() >= 5 && vinetas >= 2) {
        return NivelRazon::R3Maximo;
    }

    if t.starts_with("[mision ") && t.contains("· correccion ") {
        return NivelRazon::R2Analitico;
    }

    const PATRONES_R2: &[&str] = &[
        "mas de un error",
        "varios errores",
        "dos bugs",
        "depura",
        "debug",
        "investiga por que",
        "causa raiz",
        "concili",
        "deduplic",
        "version mas alta",
        "ultima observacion",
        "correlacion",
        "diagnostica",
        "optimiza",
        "trade-off",
        "tradeoff",
    ];
    if PATRONES_R2.iter().any(|k| t.contains(k)) {
        return NivelRazon::R2Analitico;
    }

    NivelRazon::R1Tactico
}

/// Decide el nivel (R0–R3) y `reasoning_budget_tokens` (`0` = sin tope) sin alterar el prefijo KV.
#[allow(clippy::too_many_arguments)]
pub fn decidir_razonamiento_adaptativo(
    pedido: &str,
    n: i64,
    ultimo: &str,
    escalamiento: u8,
    esfuerzo_usuario: Option<&str>,
    p1_base: i64,
    p2_base: i64,
) -> (NivelRazon, i64) {
    if let Some(esf) = esfuerzo_usuario.map(|s| s.trim().to_lowercase()) {
        if matches!(esf.as_str(), "high" | "xhigh" | "max" | "maximum") {
            return (NivelRazon::R3Maximo, 0);
        }
        if matches!(esf.as_str(), "none" | "off" | "minimal") {
            return (NivelRazon::R0Mecanico, 0);
        }
    }

    let p1 = if p1_base > 0 { p1_base } else { 48 };
    let p2 = if p2_base > 0 {
        p2_base
    } else {
        (p1 / 2).max(16)
    };
    let base = clasificar_pedido_razonamiento(pedido);

    if base == NivelRazon::R3Maximo {
        let tope_r3 = if n <= 2 {
            1536
        } else if ultimo == "error" || escalamiento > 0 {
            1024
        } else {
            512
        };
        return (NivelRazon::R3Maximo, tope_r3);
    }

    let tope_limpio = if n <= 1 {
        match base {
            NivelRazon::R2Analitico => p1.max(72),
            _ => p1,
        }
    } else {
        match base {
            NivelRazon::R2Analitico if n == 2 => p1.max(128),
            NivelRazon::R2Analitico => p1.max(72),
            _ => p2,
        }
    };

    if escalamiento >= 3 {
        return (NivelRazon::R2Analitico, 256.max(tope_limpio));
    }
    if escalamiento == 2 {
        return (NivelRazon::R2Analitico, 128.max(tope_limpio));
    }
    if escalamiento == 1 {
        let tope = (p1 + p2).clamp(64, 96).max(tope_limpio);
        return (NivelRazon::R2Analitico, tope);
    }
    if ultimo == "error" && base == NivelRazon::R2Analitico {
        return (
            NivelRazon::R2Analitico,
            (p1 + p2).clamp(64, 96).max(tope_limpio),
        );
    }

    if n <= 1 {
        match base {
            NivelRazon::R2Analitico => (NivelRazon::R2Analitico, tope_limpio),
            _ => (NivelRazon::R1Tactico, tope_limpio),
        }
    } else {
        match base {
            NivelRazon::R2Analitico => (NivelRazon::R2Analitico, tope_limpio),
            _ => (NivelRazon::R0Mecanico, tope_limpio),
        }
    }
}

/// Quién decide el nivel y el tope de razonamiento del paso (2026-12-06). El selector (Laya) propone; la política
/// puede respetarlo o fijarlo. Sirve para medir si Laya aporta frente a una política constante (auditoría v5: Laya
/// eligió R2 en el 97 % de los pasos). El piso de la Capa 0 (`progreso.minimo_razonamiento`) y el piso de tope por
/// nivel siguen valiendo con cualquier política salvo esfuerzo máximo, que ya es el máximo.
pub trait PoliticaRazonamiento: Send + Sync {
    fn nombre(&self) -> &'static str;
    /// Nivel (0–3) a partir del propuesto por el selector (antes de aplicar el piso de la Capa 0).
    fn nivel(&self, propuesto: u8) -> u8;
    /// Tope final a partir del propuesto (ya con el piso por nivel aplicado).
    fn tope(&self, propuesto: i64, piso: i64) -> i64;
    /// Si el nivel y el tope salen de las señales del paso (`false` = constante, para medir).
    fn adapta(&self) -> bool {
        false
    }
    /// Si el piso de la Capa 0 se aplica sobre `nivel`.
    fn respeta_piso(&self) -> bool {
        true
    }
}

/// Lo que propone el selector (comportamiento por omisión del MVP).
pub struct SegunSelector;

impl PoliticaRazonamiento for SegunSelector {
    fn nombre(&self) -> &'static str {
        "segun_selector"
    }
    fn nivel(&self, propuesto: u8) -> u8 {
        propuesto
    }
    fn tope(&self, propuesto: i64, _piso: i64) -> i64 {
        propuesto
    }
    fn adapta(&self) -> bool {
        true
    }
}

/// `HARNESS_VIVO_ESFUERZO=max` (2026-12-04): R3 con tope 2048 en todos los pasos.
pub struct EsfuerzoMaximo;

impl PoliticaRazonamiento for EsfuerzoMaximo {
    fn nombre(&self) -> &'static str {
        "esfuerzo_maximo"
    }
    fn nivel(&self, _propuesto: u8) -> u8 {
        3
    }
    fn tope(&self, _propuesto: i64, _piso: i64) -> i64 {
        2048
    }
    fn respeta_piso(&self) -> bool {
        false
    }
}

/// Nivel y tope fijos (`HARNESS_VIVO_ESFUERZO=fijo:2:512`); el piso de la Capa 0 puede subir el nivel y el tope.
pub struct Constante {
    pub nivel: u8,
    pub tope: i64,
}

impl PoliticaRazonamiento for Constante {
    fn nombre(&self) -> &'static str {
        "constante"
    }
    fn nivel(&self, _propuesto: u8) -> u8 {
        self.nivel
    }
    fn tope(&self, _propuesto: i64, piso: i64) -> i64 {
        self.tope.max(piso)
    }
}

/// Política según `HARNESS_VIVO_ESFUERZO` o el selector de esfuerzo de la UI:
/// `none`/`low`/`medium`/`high`/`max`, `fijo:N:T` o vacío (el selector).
pub fn politica_razonamiento(valor: Option<&str>) -> Box<dyn PoliticaRazonamiento> {
    let v = valor.map(|s| s.trim().to_lowercase()).unwrap_or_default();
    if matches!(v.as_str(), "max" | "maximo" | "máximo" | "xhigh" | "high") {
        return Box::new(EsfuerzoMaximo);
    }
    if matches!(v.as_str(), "none" | "off" | "minimal") {
        return Box::new(Constante { nivel: 0, tope: 0 });
    }
    if v == "low" {
        return Box::new(Constante {
            nivel: 1,
            tope: 512,
        });
    }
    if v == "medium" {
        return Box::new(Constante {
            nivel: 2,
            tope: 1536,
        });
    }
    if let Some(resto) = v.strip_prefix("fijo:") {
        let mut it = resto.split(':');
        if let (Some(Ok(n)), Some(Ok(t)), None) = (
            it.next().map(str::parse::<u8>),
            it.next().map(str::parse::<i64>),
            it.next(),
        ) {
            if n <= 3 && (0..=8192).contains(&t) {
                return Box::new(Constante { nivel: n, tope: t });
            }
        }
    }
    Box::new(SegunSelector)
}

#[cfg(test)]
mod pruebas_politica {
    use super::*;

    #[test]
    fn el_valor_elige_la_politica() {
        assert_eq!(politica_razonamiento(None).nombre(), "segun_selector");
        assert_eq!(
            politica_razonamiento(Some(" MAX ")).nombre(),
            "esfuerzo_maximo"
        );
        assert_eq!(
            politica_razonamiento(Some("fijo:2:512")).nombre(),
            "constante"
        );
        for malo in [
            "fijo:",
            "fijo:9:512",
            "fijo:2",
            "fijo:2:x",
            "fijo:2:512:1",
            "otro",
        ] {
            assert_eq!(
                politica_razonamiento(Some(malo)).nombre(),
                "segun_selector",
                "{malo}"
            );
        }
    }

    #[test]
    fn constante_ignora_al_selector_pero_respeta_pisos() {
        let p = politica_razonamiento(Some("fijo:2:512"));
        assert_eq!((p.nivel(0), p.nivel(3)), (2, 2));
        assert_eq!(p.tope(64, 256), 512);
        assert_eq!(
            p.tope(64, 1024),
            1024,
            "el piso por nivel (p. ej. R3 de la Capa 0) manda"
        );
        assert!(p.respeta_piso() && !p.adapta());
    }

    #[test]
    fn esfuerzo_maximo_igual_que_antes_y_selector_sin_cambios() {
        let m = politica_razonamiento(Some("max"));
        assert_eq!((m.nivel(0), m.tope(10, 0)), (3, 2048));
        assert!(!m.respeta_piso() && !m.adapta());
        let s = politica_razonamiento(None);
        assert_eq!((s.nivel(1), s.tope(300, 128)), (1, 300));
        assert!(s.respeta_piso() && s.adapta());
    }

    #[test]
    fn error_o_escalamiento_no_reducen_el_presupuesto_de_r2() {
        let pedido = "Depura la causa raíz de los dos bugs en el conciliador";
        let (_, limpio_n2) = decidir_razonamiento_adaptativo(pedido, 2, "ok", 0, None, 48, 24);
        let (_, error_n2) = decidir_razonamiento_adaptativo(pedido, 2, "error", 0, None, 48, 24);
        let (_, esc1_n2) = decidir_razonamiento_adaptativo(pedido, 2, "ok", 1, None, 48, 24);
        assert!(
            error_n2 >= limpio_n2,
            "error ({error_n2}) < limpio ({limpio_n2})"
        );
        assert!(
            esc1_n2 >= limpio_n2,
            "esc1 ({esc1_n2}) < limpio ({limpio_n2})"
        );
        // También cuando p1_base > 96.
        let (_, limpio_grande) = decidir_razonamiento_adaptativo(pedido, 3, "ok", 0, None, 128, 64);
        let (_, esc1_grande) =
            decidir_razonamiento_adaptativo(pedido, 3, "error", 1, None, 128, 64);
        assert!(
            esc1_grande >= limpio_grande,
            "esc1 ({esc1_grande}) < limpio ({limpio_grande})"
        );
    }
}
