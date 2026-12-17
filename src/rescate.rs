//! Cierre de rescate (2026-12-12): cuando una tarea termina `fallida` sin que el modelo la cierre, el harness
//! arma el resumen con los hechos que ya tiene registrados (qué archivos se tocaron, qué dio la última
//! comprobación, qué falló al final y cómo seguir).
//!
//! Origen: en 1.096 tareas medidas, 49 terminaron diciendo solo «límite de pasos o plazo agotado»: 28 gastaron el
//! paso de gracia en otra herramienta y en 20 el modelo sí resumió, pero el proyecto no compilaba y ese resumen se
//! descartaba sin mostrarlo. No llama al modelo ni cambia lo que este ve.
use crate::{
    contexto::{
        edita_codigo_por_bash, es_bloqueo_previo_sin_ejecutar, es_comprobacion_pub,
        leer_comprobacion_con_comando, salida_fallo_comprobacion_pub, tokens_codigo_en_comando,
    },
    persistencia::Almacen,
    tipos::{Evento, Tarea, cortar},
};
use anyhow::Result;
use serde_json::Value;

/// Marca con que empieza el resumen del modelo en el paso de gracia: ese ya informa, no se toca.
const MARCA_RESUMEN_MODELO: &str = "[agotada";
const ENCABEZADO: &str = "Lo que quedó, según el registro del harness:";
const MAX_ARCHIVOS: usize = 12;

/// Un paso de herramienta ya leído del registro.
struct Paso {
    nombre: String,
    comando: String,
    ruta: String,
    texto: String,
    fallo: bool,
}

impl Paso {
    fn leer(e: &Evento) -> Option<Self> {
        let fallo = match e.tipo.as_str() {
            "herramienta" => false,
            "fallo_herramienta" => true,
            _ => return None,
        };
        let v: Value = serde_json::from_str(&e.contenido).ok()?;
        if es_bloqueo_previo_sin_ejecutar(&v) {
            return None;
        }
        let campo = |k: &str| v["argumentos"][k].as_str().unwrap_or_default().to_owned();
        Some(Self {
            nombre: v["nombre"].as_str().unwrap_or_default().to_owned(),
            comando: campo("comando"),
            ruta: campo("ruta"),
            texto: v[if fallo { "error" } else { "salida" }]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            fallo,
        })
    }

    fn archivos(&self) -> Vec<&str> {
        match self.nombre.as_str() {
            _ if self.fallo => Vec::new(),
            "escribir_archivo" | "editar_archivo" if !self.ruta.is_empty() => vec![&self.ruta],
            "bash" if edita_codigo_por_bash(&self.comando) => {
                tokens_codigo_en_comando(&self.comando)
            }
            _ => Vec::new(),
        }
    }

    fn es_comprobacion(&self) -> bool {
        self.nombre == "bash" && es_comprobacion_pub(&self.comando)
    }
}

/// Lo que se sabe de la tarea al terminar.
pub struct Registro<'a> {
    tarea: &'a Tarea,
    eventos: &'a [Evento],
    pasos: Vec<Paso>,
}

impl<'a> Registro<'a> {
    pub fn nuevo(tarea: &'a Tarea, eventos: &'a [Evento]) -> Self {
        Self {
            tarea,
            eventos,
            pasos: eventos.iter().filter_map(Paso::leer).collect(),
        }
    }
}

/// Un hecho comprobable para el resumen. Devuelve `None` si el registro no lo respalda: nunca se supone nada.
pub trait HechoDeCierre: Send + Sync {
    fn linea(&self, r: &Registro<'_>) -> Option<String>;
}

struct ArchivosTocados;
impl HechoDeCierre for ArchivosTocados {
    fn linea(&self, r: &Registro<'_>) -> Option<String> {
        let mut rutas: Vec<&str> = Vec::new();
        for ruta in r.pasos.iter().flat_map(Paso::archivos) {
            if !rutas.contains(&ruta) {
                rutas.push(ruta);
            }
        }
        if rutas.is_empty() {
            return Some("No quedó registrado ningún cambio de archivos.".into());
        }
        let resto = rutas.len().saturating_sub(MAX_ARCHIVOS);
        let lista = rutas
            .iter()
            .take(MAX_ARCHIVOS)
            .map(|r| format!("`{}`", cortar(r, 120)));
        let mut s = format!(
            "Archivos modificados: {}",
            lista.collect::<Vec<_>>().join(", ")
        );
        if resto > 0 {
            s.push_str(&format!(" y {resto} más"));
        }
        Some(s + ".")
    }
}

struct UltimaComprobacion;
impl HechoDeCierre for UltimaComprobacion {
    fn linea(&self, r: &Registro<'_>) -> Option<String> {
        let Some(i) = r.pasos.iter().rposition(Paso::es_comprobacion) else {
            return r.pasos.iter().any(|p| !p.archivos().is_empty()).then(|| {
                "No se corrió ninguna compilación ni prueba: los cambios están sin comprobar."
                    .into()
            });
        };
        let p = &r.pasos[i];
        let c = leer_comprobacion_con_comando(&p.comando, &p.texto);
        let mal =
            p.fallo || c.fallan > 0 || c.errores > 0 || salida_fallo_comprobacion_pub(&p.texto);
        let mut s = format!(
            "Última comprobación (`{}`): {}",
            cortar(p.comando.trim(), 160),
            if mal {
                "falló"
            } else if crate::contexto::comprobacion_paso(&p.comando, &p.texto) {
                "pasó"
            } else {
                // Con `| tail` el código de salida es el de tail: sin una señal de éxito en la salida no se sabe.
                "no se ve si pasó (la tubería esconde el código de salida)"
            }
        );
        if c.pasan + c.fallan > 0 {
            s.push_str(&format!(
                " ({} pruebas pasan, {} fallan)",
                c.pasan, c.fallan
            ));
        }
        if r.pasos[i + 1..].iter().any(|p| !p.archivos().is_empty()) {
            s.push_str("; después hubo más cambios que nadie comprobó");
        }
        Some(s + ".")
    }
}

struct InstantaneaRestaurada;
impl HechoDeCierre for InstantaneaRestaurada {
    fn linea(&self, r: &Registro<'_>) -> Option<String> {
        let e = r.eventos.iter().rfind(|e| e.tipo == "guardia_final")?;
        let v: Value = serde_json::from_str(&e.contenido).ok()?;
        match v["guardia_final"].as_str()? {
            "restaurada_instantanea" => Some(
                "Las últimas ediciones rompían el proyecto: el harness dejó la última versión que pasaba las pruebas."
                    .into(),
            ),
            "revertido" => Some(
                "Las últimas ediciones rompían el proyecto: el harness las revirtió y ahora compila.".into(),
            ),
            "falla_igual" => Some("Al terminar, la compilación o las pruebas del proyecto fallan.".into()),
            _ => None,
        }
    }
}

struct UltimoFallo;
impl HechoDeCierre for UltimoFallo {
    fn linea(&self, r: &Registro<'_>) -> Option<String> {
        let p = r.pasos.last().filter(|p| p.fallo)?;
        let error = p.texto.lines().map(str::trim).find(|l| !l.is_empty())?;
        Some(format!(
            "El último paso (`{}`) falló: {}",
            p.nombre,
            cortar(error, 240)
        ))
    }
}

/// El resumen que el modelo escribió en el paso de gracia y no se aceptó porque el proyecto no compila: se muestra
/// con esa advertencia, nunca como verificado.
struct ResumenNoVerificado;
impl HechoDeCierre for ResumenNoVerificado {
    fn linea(&self, r: &Registro<'_>) -> Option<String> {
        let e = r
            .eventos
            .iter()
            .rfind(|e| e.tipo == "cierre_gracia_sin_compilar")?;
        let v: Value = serde_json::from_str(&e.contenido).ok()?;
        let resumen = v["respuesta"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        // La verificación trae además instrucciones para el modelo; al usuario le sirven solo los errores.
        let errores: Vec<&str> = v["verificacion"]
            .as_str()
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("error") || l.contains("Error:"))
            .filter(|l| {
                !l.contains("could not compile")
                    && !l.contains("Primeros errores")
                    && !l.starts_with("[harness]")
            })
            .take(3)
            .map(|l| cortar(l, 240))
            .collect();
        Some(format!(
            "El proyecto no compila{}.\n- El modelo dejó este resumen, que por eso no está verificado:\n\n{}\n",
            if errores.is_empty() {
                String::new()
            } else {
                format!(": {}", errores.join("; "))
            },
            cortar(resumen, 2000)
        ))
    }
}

struct ComoSeguir;
impl HechoDeCierre for ComoSeguir {
    fn linea(&self, _: &Registro<'_>) -> Option<String> {
        Some(
            "Para retomar, pide que continúe en esta misma sesión: lo hecho sigue en el proyecto."
                .into(),
        )
    }
}

/// Cadena ordenada de hechos; agregar uno nuevo no obliga a tocar los demás.
pub struct ResumenDeRescate {
    hechos: Vec<Box<dyn HechoDeCierre>>,
}

impl Default for ResumenDeRescate {
    fn default() -> Self {
        Self {
            hechos: vec![
                Box::new(ArchivosTocados),
                Box::new(UltimaComprobacion),
                Box::new(InstantaneaRestaurada),
                Box::new(UltimoFallo),
                Box::new(ComoSeguir),
                Box::new(ResumenNoVerificado),
            ],
        }
    }
}

impl ResumenDeRescate {
    /// El resultado completo, o `None` si no corresponde: la tarea no falló, el modelo ya dejó su resumen, ya se
    /// rescató, o no alcanzó a ejecutar nada (ahí el motivo solo ya lo dice todo).
    pub fn armar(&self, t: &Tarea, eventos: &[Evento]) -> Option<String> {
        let motivo = t.resultado.as_deref().unwrap_or_default().trim();
        if t.estado != "fallida"
            || motivo.starts_with(MARCA_RESUMEN_MODELO)
            || motivo.contains(ENCABEZADO)
        {
            return None;
        }
        let r = Registro::nuevo(t, eventos);
        if r.pasos.is_empty() {
            return None;
        }
        let hechos: Vec<String> = self
            .hechos
            .iter()
            .filter_map(|h| h.linea(&r))
            .map(|l| format!("- {l}"))
            .collect();
        Some(format!(
            "{}\n\n{ENCABEZADO}\n{}",
            motivo_claro(r.tarea, motivo),
            hechos.join("\n")
        ))
    }
}

/// El motivo genérico de la base no distingue pasos de tiempo; aquí sí.
fn motivo_claro(t: &Tarea, motivo: &str) -> String {
    match motivo {
        "" | "límite de pasos o plazo agotado" | "plazo agotado" if t.paso >= t.max_pasos => {
            format!("Se acabaron los pasos ({} de {}).", t.paso, t.max_pasos)
        }
        "" | "límite de pasos o plazo agotado" | "plazo agotado" => {
            format!(
                "Se acabó el tiempo en el paso {} de {}.",
                t.paso, t.max_pasos
            )
        }
        otro => otro.to_owned(),
    }
}

/// Completa el resultado de una tarea que terminó sin cierre. `true` si lo escribió.
pub fn aplicar(db: &Almacen, id: &str) -> Result<bool> {
    let t = db.tarea(id)?;
    if t.estado != "fallida" {
        return Ok(false);
    }
    match ResumenDeRescate::default().armar(&t, &db.eventos_tarea(id)?) {
        Some(texto) => db.completar_resultado_fallida(&t, &texto),
        None => Ok(false),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    fn tarea(resultado: &str, paso: u32) -> Tarea {
        Tarea {
            id: "t".into(),
            sesion: "s".into(),
            objetivo: "o".into(),
            estado: "fallida".into(),
            paso,
            max_pasos: 90,
            reintentos: 0,
            max_reintentos: 1,
            disponible: 0,
            limite: 0,
            pendiente: None,
            resultado: Some(resultado.into()),
            espera_hijo: None,
            espera_hasta: None,
            control_pendiente: None,
        }
    }

    fn ev(tipo: &str, v: Value) -> Evento {
        Evento {
            id: 1,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: v.to_string(),
            fecha: 0,
        }
    }

    fn armar(t: &Tarea, e: &[Evento]) -> Option<String> {
        ResumenDeRescate::default().armar(t, e)
    }

    #[test]
    fn cuenta_solo_lo_que_paso_y_avisa_cambios_sin_comprobar() {
        let e = [
            ev(
                "herramienta",
                json!({"nombre":"escribir_archivo","argumentos":{"ruta":"src/a.rs"},"salida":"ok"}),
            ),
            ev(
                "herramienta",
                json!({"nombre":"bash","argumentos":{"comando":"cargo test"},
                "salida":"test result: ok. 7 passed; 0 failed; 0 ignored"}),
            ),
            ev(
                "herramienta",
                json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/b.rs"},"salida":"ok"}),
            ),
            ev(
                "fallo_herramienta",
                json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/c.rs"},
                "error":"texto_viejo no aparece"}),
            ),
        ];
        let s = armar(&tarea("límite de pasos o plazo agotado", 90), &e).unwrap();
        assert!(s.starts_with("Se acabaron los pasos (90 de 90)."), "{s}");
        assert!(s.contains("`src/a.rs`, `src/b.rs`."), "{s}");
        assert!(
            !s.contains("src/c.rs"),
            "una edición fallida no modificó nada: {s}"
        );
        assert!(
            s.contains("pasó (7 pruebas pasan, 0 fallan); después hubo más cambios"),
            "{s}"
        );
        assert!(s.contains("falló: texto_viejo no aparece"), "{s}");
    }

    #[test]
    fn una_prueba_que_falla_nunca_se_informa_como_aprobada() {
        let e = [ev(
            "herramienta",
            json!({"nombre":"bash","argumentos":{"comando":"cargo test 2>&1 | tail -3"},
                "salida":"test result: FAILED. 5 passed; 2 failed; 0 ignored"}),
        )];
        let s = armar(&tarea("plazo agotado", 12), &e).unwrap();
        assert!(
            s.starts_with("Se acabó el tiempo en el paso 12 de 90."),
            "{s}"
        );
        assert!(s.contains("falló (5 pruebas pasan, 2 fallan)"), "{s}");
    }

    #[test]
    fn una_comprobacion_con_tuberia_sin_senal_no_se_da_por_pasada() {
        // La corrida del 16-12 cerró un turno con «Última comprobación (`… | tail -15`): pasó» y 79 casos fallando.
        let e = [ev(
            "herramienta",
            json!({"nombre":"bash","argumentos":{"comando":"python3 tests/correr.py 2>&1 | tail -15"},
                "salida":"FALLA 14_programas/01_arbol_binario.pampa: salida [], se esperaba ['4']\n124 de 203 casos pasan"}),
        )];
        let s = armar(&tarea("plazo agotado", 3), &e).unwrap();
        assert!(s.contains("): falló"), "{s}");
        let e = [ev(
            "herramienta",
            json!({"nombre":"bash","argumentos":{"comando":"python3 tests/correr.py 2>&1 | tail -2"},
                "salida":"listo"}),
        )];
        let s = armar(&tarea("plazo agotado", 3), &e).unwrap();
        assert!(s.contains("no se ve si pasó"), "{s}");
    }

    #[test]
    fn el_resumen_de_un_proyecto_que_no_compila_se_muestra_con_advertencia() {
        let e = [
            ev(
                "herramienta",
                json!({"nombre":"escribir_archivo","argumentos":{"ruta":"src/a.rs"},"salida":"ok"}),
            ),
            ev(
                "cierre_gracia_sin_compilar",
                json!({"respuesta":"Todo listo y compila.",
                "verificacion":"Compilé y NO compila. Primeros errores:\nsrc/a.rs:1:5: error[E0425]: falta x\nCorrige el primero en su línea."}),
            ),
        ];
        let s = armar(&tarea("límite de pasos o plazo agotado", 90), &e).unwrap();
        let (aviso, resumen) = (
            s.find("no está verificado").unwrap(),
            s.find("Todo listo y compila.").unwrap(),
        );
        assert!(
            aviso < resumen && s.contains("error[E0425]") && !s.contains("Corrige"),
            "{s}"
        );
    }

    #[test]
    fn no_toca_lo_que_ya_informa() {
        let e = [ev(
            "herramienta",
            json!({"nombre":"listar","argumentos":{},"salida":"x"}),
        )];
        assert!(
            armar(
                &tarea(
                    "[agotada: límite de 90 pasos; resumen del modelo]\n\nListo",
                    90
                ),
                &e
            )
            .is_none()
        );
        assert!(
            armar(&tarea("el motor no respondió", 0), &[]).is_none(),
            "sin pasos basta el motivo"
        );
        let mut completa = tarea("hecho", 3);
        completa.estado = "completa".into();
        assert!(armar(&completa, &e).is_none());
        // Aplicarlo dos veces no duplica el resumen.
        let s = armar(&tarea("plazo agotado", 1), &e).unwrap();
        assert!(armar(&tarea(&s, 1), &e).is_none());
    }
}
