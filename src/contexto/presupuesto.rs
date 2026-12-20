use super::Contexto;
use crate::{
    memoria::lectura::Lectura,
    motor::{ConversacionNativa, Entrada, Motor},
    tipos::cortar,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::time::Duration;
use tokio::time::{Instant, timeout};

/// Tope de tokens de salida por paso, sin contar el razonamiento.
pub const SALIDA_MAXIMA: u32 = 12288;

#[derive(Debug, Serialize)]
pub struct AjusteModelo {
    pub ventana_tokens: u32,
    pub entrada_inicial: u32,
    pub entrada_tokens: u32,
    pub max_salida_tokens: u32,
    pub margen_tokens: u32,
    pub bloques_retirados: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entrada_reportada: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entrada_cache: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub salida_reportada: Option<u32>,
    /// Tokens de razonamiento informados por el motor en este paso.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub razonamiento_reportado: Option<u32>,
    /// Salidas de herramienta del tramo que se resumieron o recortaron para caber en la ventana.
    #[serde(skip_serializing_if = "is_zero")]
    pub pasos_compactados: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

const RETIRADA: &str = "[Salida retirada para caber en la ventana:";

/// Resume la salida más antigua del tramo o, si solo queda la última, la recorta conservando
/// el inicio y el final. Devuelve false cuando ya no queda nada que compactar.
fn compactar_paso(nativa: &mut ConversacionNativa) -> bool {
    let n = nativa.pasos.len();
    if let Some(p) = nativa.pasos[..n.saturating_sub(1)]
        .iter_mut()
        .find(|p| !p.resultado.starts_with(RETIRADA))
    {
        p.resultado = format!(
            "{RETIRADA} {} bytes. Si la necesitas, léela con leer_evento {{\"id\":{}}}.]",
            p.resultado.len(),
            p.id
        );
        return true;
    }
    let Some(p) = nativa.pasos.last_mut() else {
        return false;
    };
    let largo = p.resultado.len();
    if largo <= 600 {
        return false;
    }
    let cabeza = cortar(&p.resultado, largo / 3).to_owned();
    let mut desde = largo - largo / 6;
    while !p.resultado.is_char_boundary(desde) {
        desde += 1;
    }
    let cola = p.resultado[desde..].to_owned();
    p.resultado = format!(
        "{cabeza}\n[… recortado para caber en la ventana; la salida completa tiene {largo} bytes: leer_evento {{\"id\":{}}} …]\n{cola}",
        p.id
    );
    true
}

#[derive(Debug)]
pub(super) enum Referencia {
    Evento(i64),
    Hecho(i64),
    Leccion(i64),
    Observacion(i64),
    Lectura(Lectura),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Prioridad {
    Reciente,
    IndiceRecuerdo,
    Instrucciones,
    Archivo,
    Vigencia,
    Fallo,
    Leccion,
    Lectura,
    Observacion,
}

#[derive(Debug)]
pub(super) struct Bloque {
    inicio: usize,
    fin: usize,
    prioridad: Option<Prioridad>,
    referencia: Option<Referencia>,
    etiqueta: String,
    /// Sigue al bloque anterior de la misma sección sin repetir su título: si aquel se retira,
    /// [`recortar`] pone el título delante de este.
    continua: bool,
}

pub(super) struct Borrador {
    pub(super) texto: String,
    pub(super) bloques: Vec<Bloque>,
}

impl Borrador {
    pub(super) fn nuevo(texto: String) -> Self {
        Self {
            texto,
            bloques: Vec::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.texto.len()
    }

    pub(super) fn agregar(&mut self, limite: usize, etiqueta: &str, contenido: &str) -> bool {
        self.insertar(limite, etiqueta, contenido, None)
    }

    pub(super) fn agregar_opcional(
        &mut self,
        prioridad: Prioridad,
        limite: usize,
        etiqueta: &str,
        contenido: &str,
    ) -> bool {
        self.insertar(limite, etiqueta, contenido, Some(prioridad))
    }

    pub(super) fn agregar_completo(
        &mut self,
        prioridad: Prioridad,
        limite: usize,
        etiqueta: &str,
        contenido: &str,
    ) -> bool {
        self.len() + etiqueta.len() + contenido.len() + 4 <= limite
            && self.agregar_opcional(prioridad, limite, etiqueta, contenido)
    }

    fn insertar(
        &mut self,
        limite: usize,
        etiqueta: &str,
        contenido: &str,
        prioridad: Option<Prioridad>,
    ) -> bool {
        if contenido.is_empty() {
            return false;
        }
        let inicio = self.len();
        // Una sección con varios elementos (p. ej. «Eventos recientes») lleva su título una sola vez.
        let continua = self
            .bloques
            .last()
            .is_some_and(|b| b.fin == inicio && b.etiqueta == etiqueta);
        let header = if continua {
            String::new()
        } else {
            format!("\n{etiqueta}:\n")
        };
        let espacio = limite.saturating_sub(inicio + header.len() + 1);
        if espacio < 64 {
            return false;
        }
        self.texto.push_str(&header);
        self.texto.push_str(cortar(contenido, espacio));
        self.texto.push('\n');
        self.bloques.push(Bloque {
            inicio,
            fin: self.len(),
            prioridad,
            referencia: None,
            etiqueta: etiqueta.to_owned(),
            continua,
        });
        true
    }

    pub(super) fn referir(&mut self, referencia: Referencia) {
        self.bloques.last_mut().unwrap().referencia = Some(referencia);
    }
}

impl Contexto {
    pub fn presupuesto_razonamiento(&self) -> u32 {
        self.tope_razonamiento.clamp(0, 4096) as u32
    }

    pub async fn ajustar_al_motor(&mut self, motor: &dyn Motor, plazo: Duration) -> Result<()> {
        timeout(plazo, self.ajustar(motor, plazo))
            .await
            .context("la medición agotó el tiempo del turno")?
    }

    async fn ajustar(&mut self, motor: &dyn Motor, plazo: Duration) -> Result<()> {
        if self.ajuste_modelo.is_some() {
            return Ok(());
        }
        let inicio = Instant::now();
        let Some(ventana) = motor.ventana(plazo).await? else {
            return Ok(());
        };
        let razonamiento = if ventana.razonamiento_nativo && self.razonamiento > 0 {
            self.presupuesto_razonamiento().min(ventana.tokens / 4)
        } else {
            0
        };
        let min_respuesta = (ventana.tokens / 4).clamp(128, 512);
        let min_salida = min_respuesta + razonamiento.min(128);
        let disponible = ventana.tokens.saturating_sub(ventana.margen);
        ensure!(
            disponible >= min_salida,
            "ventana insuficiente para reservar respuesta"
        );
        let hasta = disponible - min_salida;
        let mut nativa = self.conversacion_nativa.clone();
        let medir = async |prompt: &str, nativa: &ConversacionNativa| {
            motor
                .contar_herramientas(
                    Entrada {
                        prompt,
                        razonamiento: self.razonamiento,
                        presupuesto: razonamiento,
                    },
                    nativa,
                    plazo.saturating_sub(inicio.elapsed()),
                )
                .await
        };
        let Some(entrada_inicial) = medir(&self.prompt, &nativa).await? else {
            return Ok(());
        };
        // Las salidas de herramienta del tramo no son bloques del prompt: si ni retirando todo
        // lo opcional cabe la conversación, se resumen de la más antigua a la más reciente.
        let mut pasos_compactados = 0;
        if entrada_inicial > hasta && !nativa.pasos.is_empty() {
            let todos = self
                .bloques
                .iter()
                .map(|b| b.prioridad.is_some())
                .collect::<Vec<_>>();
            let minimo = recortar(&self.prompt, &self.bloques, &todos);
            while medir(&minimo, &nativa)
                .await?
                .context("el contador dejó de estar disponible")?
                > hasta
                && compactar_paso(&mut nativa)
            {
                pasos_compactados += 1;
            }
        }
        let mut tokens = if pasos_compactados > 0 {
            medir(&self.prompt, &nativa)
                .await?
                .context("el contador dejó de estar disponible")?
        } else {
            entrada_inicial
        };
        let mut retirados = Vec::new();
        let mut texto = None;
        if tokens > hasta {
            let mut candidatos = self
                .bloques
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let p = b.prioridad?;
                    // En orden cronológico, retirar primero los eventos recientes más antiguos.
                    let desempate = if p == Prioridad::Reciente {
                        i
                    } else {
                        usize::MAX - i
                    };
                    Some((p, desempate, i))
                })
                .collect::<Vec<_>>();
            candidatos.sort_unstable();
            let mascara = |limite: usize| {
                let mut omitir = vec![false; self.bloques.len()];
                for &(_, _, i) in &candidatos[..limite] {
                    omitir[i] = true;
                }
                omitir
            };
            let contar = async |quitar: usize| -> Result<_> {
                let omitir = mascara(quitar);
                let texto = recortar(&self.prompt, &self.bloques, &omitir);
                let n = medir(&texto, &nativa)
                    .await?
                    .context("el contador dejó de estar disponible")?;
                Ok((texto, n, omitir))
            };
            let (mut a, mut b) = (0, candidatos.len());
            let mut eleccion = contar(b).await?;
            ensure!(
                eleccion.1 <= hasta,
                "objetivo, hito y secciones obligatorias requieren {} tokens; hay {} disponibles después de reservar respuesta en la ventana de {}",
                eleccion.1,
                hasta,
                ventana.tokens
            );
            while b - a > 1 {
                let mitad = a + (b - a) / 2;
                let probada = contar(mitad).await?;
                if probada.1 <= hasta {
                    b = mitad;
                    eleccion = probada;
                } else {
                    a = mitad;
                }
            }
            let (elegido, conteo, omitir) = eleccion;
            texto = Some(elegido);
            tokens = conteo;
            retirados = omitir;
        }
        // Escribir un módulo entero en una llamada pide más de 2048 tokens; si igual se corta, el modelo
        // recibe la guía para escribir por partes (ver `motor::respuesta_cortada`).
        let salida = (disponible - tokens).min(SALIDA_MAXIMA + razonamiento);
        if let Some(texto) = texto {
            self.prompt = texto;
            self.bytes = self.prompt.len();
            for (b, omitir) in self.bloques.iter().zip(&retirados) {
                if !omitir {
                    continue;
                }
                let (lista, id) = match &b.referencia {
                    Some(Referencia::Evento(id)) => (&mut self.ids_contexto, id),
                    Some(Referencia::Hecho(id)) => (&mut self.hechos_contexto, id),
                    Some(Referencia::Leccion(id)) => (&mut self.lecciones_contexto, id),
                    Some(Referencia::Observacion(id)) => (&mut self.observaciones_contexto, id),
                    Some(Referencia::Lectura(lectura)) => {
                        self.lecturas_contexto.retain(|otra| otra != lectura);
                        continue;
                    }
                    None => continue,
                };
                lista.retain(|otra| otra != id);
            }
        }
        if ventana.razonamiento_nativo && self.razonamiento > 0 {
            self.tope_razonamiento =
                i64::from(razonamiento.min(salida.saturating_sub(min_respuesta)));
            if let Some(obj) = self
                .nucleo
                .as_mut()
                .and_then(serde_json::Value::as_object_mut)
                && obj.contains_key("tope")
            {
                obj.insert("tope".to_owned(), serde_json::json!(self.tope_razonamiento));
            }
        }
        self.ajuste_modelo = Some(AjusteModelo {
            ventana_tokens: ventana.tokens,
            entrada_inicial,
            entrada_tokens: tokens,
            max_salida_tokens: salida,
            margen_tokens: ventana.margen,
            bloques_retirados: retirados.into_iter().filter(|&b| b).count(),
            entrada_reportada: None,
            entrada_cache: None,
            salida_reportada: None,
            razonamiento_reportado: None,
            pasos_compactados,
        });
        self.conversacion_nativa = nativa;
        Ok(())
    }
}

fn recortar(original: &str, bloques: &[Bloque], omitir: &[bool]) -> String {
    let inicio = bloques.first().map_or(original.len(), |b| b.inicio);
    let mut texto = original[..inicio].to_owned();
    let mut anterior: Option<&str> = None;
    for (bloque, retirar) in bloques.iter().zip(omitir) {
        if *retirar {
            continue;
        }
        if bloque.continua && anterior != Some(bloque.etiqueta.as_str()) {
            texto.push_str(&format!("\n{}:\n", bloque.etiqueta));
        }
        texto.push_str(&original[bloque.inicio..bloque.fin]);
        anterior = Some(&bloque.etiqueta);
    }
    texto
}

#[cfg(test)]
mod pruebas_secciones {
    use super::*;

    #[test]
    fn una_seccion_lleva_su_titulo_una_vez_aunque_se_retire_el_primero() {
        let mut b = Borrador::nuevo("Objetivo vigente:\nx\n".into());
        for t in ["#1 a", "#2 b", "#3 c"] {
            assert!(b.agregar_opcional(Prioridad::Reciente, 10_000, "Eventos recientes", t));
        }
        assert!(b.agregar(10_000, "Lecciones", "l"));
        assert_eq!(b.texto.matches("Eventos recientes:").count(), 1);
        assert!(b.texto.contains("#1 a\n#2 b\n#3 c\n"));
        let todo = recortar(&b.texto, &b.bloques, &[false; 4]);
        assert_eq!(todo, b.texto);
        // Sin el primero, el segundo toma el título.
        let sin_primero = recortar(&b.texto, &b.bloques, &[true, false, false, false]);
        assert_eq!(
            sin_primero,
            "Objetivo vigente:\nx\n\nEventos recientes:\n#2 b\n#3 c\n\nLecciones:\nl\n"
        );
        let sin_medio = recortar(&b.texto, &b.bloques, &[false, true, false, false]);
        assert_eq!(sin_medio.matches("Eventos recientes:").count(), 1);
        assert!(sin_medio.contains("#1 a\n#3 c\n"));
        let sin_eventos = recortar(&b.texto, &b.bloques, &[true, true, true, false]);
        assert!(!sin_eventos.contains("Eventos"));
    }
}
