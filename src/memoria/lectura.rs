use crate::tipos::cortar;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const PAGINA_NORMAL: usize = 1_024;
const MAX_PAGINA: usize = 4_800;
const MAX_FIJADO: usize = 480;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Lectura {
    pub evento: i64,
    pub inicio: usize,
    pub fin: usize,
}

impl Lectura {
    pub fn texto<'a>(&self, original: &'a str) -> Option<&'a str> {
        let largo = self.fin.checked_sub(self.inicio)?;
        if largo == 0 || largo > MAX_FIJADO {
            return None;
        }
        original.get(self.inicio..self.fin)
    }
}

pub(crate) struct Pagina {
    pub salida: String,
    pub fijada: Option<Lectura>,
}

pub(crate) fn leer(evento: i64, original: &str, args: &Value) -> Result<Pagina> {
    ensure!(args.is_object(), "los argumentos deben ser un objeto");
    let entero = |n| {
        args.get(n)
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .with_context(|| format!("{n} debe ser un entero no negativo"))
            })
            .transpose()
    };
    let desde = entero("desde")?;
    let offset = entero("offset")?;
    ensure!(desde.is_none() || offset.is_none(), "usa desde u offset");
    let fijar = args
        .get("fijar")
        .filter(|v| !v.is_null())
        .map(|v| v.as_bool().context("fijar debe ser booleano"))
        .transpose()?
        .unwrap_or(false);
    let (normal, maximo) = if fijar {
        (MAX_FIJADO, MAX_FIJADO)
    } else {
        (PAGINA_NORMAL, MAX_PAGINA)
    };
    let max = entero("bytes")?.unwrap_or(normal);
    ensure!(
        (4..=maximo).contains(&max),
        "bytes debe estar entre 4 y {maximo}"
    );

    let (inicio, restante) = if let Some(offset) = offset {
        ensure!(
            original.is_char_boundary(offset),
            "offset fuera del texto o de un límite UTF-8"
        );
        (offset, &original[offset..])
    } else {
        // `desde: 0` es la primera línea, igual que en leer_archivo.
        let linea = desde.unwrap_or(1).max(1);
        let mut lineas = original.split_inclusive('\n');
        let inicio = lineas.by_ref().take(linea - 1).map(str::len).sum::<usize>();
        let largo = lineas.take(90).map(str::len).sum::<usize>();
        (inicio, &original[inicio..inicio + largo])
    };
    let texto = cortar(restante, max);
    ensure!(!texto.is_empty(), "no hay texto en ese tramo");
    let fin = inicio + texto.len();
    let mut salida = format!("Evento #{evento} · bytes {inicio}..{fin}");
    if fin < original.len() {
        salida.push_str(&format!(" · siguiente_offset {fin}"));
    }
    salida.push('\n');
    salida.push_str(texto);
    Ok(Pagina {
        salida,
        fijada: fijar.then_some(Lectura {
            evento,
            inicio,
            fin,
        }),
    })
}
