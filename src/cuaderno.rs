use crate::{
    persistencia::Almacen,
    tipos::{Recurso, RefCuaderno},
};
use anyhow::{Result, bail, ensure};
use serde_json::json;

pub const LIMITE_USUARIO: usize = 1_400;
pub const LIMITE_PROYECTO: usize = 2_200;

pub fn limite_ambito(ambito: &str) -> Result<usize> {
    match ambito {
        "usuario" => Ok(LIMITE_USUARIO),
        "proyecto" => Ok(LIMITE_PROYECTO),
        _ => bail!("ámbito inválido '{ambito}'; usa 'usuario' o 'proyecto'"),
    }
}

fn normalizar_linea(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn entradas_de(cuerpo: Option<&str>) -> Vec<String> {
    cuerpo
        .unwrap_or_default()
        .lines()
        .map(normalizar_linea)
        .filter(|l| !l.is_empty())
        .collect()
}

fn formato_numerado(entradas: &[String]) -> String {
    if entradas.is_empty() {
        return "(vacío)".into();
    }
    entradas
        .iter()
        .enumerate()
        .map(|(i, e)| format!("{}. {e}", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

fn coincidencia_unica(entradas: &[String], consulta: &str, limite: usize) -> Result<usize> {
    let q = normalizar_linea(consulta);
    ensure!(!q.is_empty(), "indica un texto no vacío para buscar");
    let exactas: Vec<usize> = entradas
        .iter()
        .enumerate()
        .filter(|(_, e)| **e == q)
        .map(|(i, _)| i)
        .collect();
    if exactas.len() == 1 {
        return Ok(exactas[0]);
    }
    let q_min = q.to_lowercase();
    let parciales: Vec<usize> = entradas
        .iter()
        .enumerate()
        .filter(|(_, e)| e.to_lowercase().contains(&q_min))
        .map(|(i, _)| i)
        .collect();
    if parciales.len() == 1 {
        return Ok(parciales[0]);
    }
    let cuerpo = entradas.join("\n");
    let motivo = if parciales.is_empty() {
        "no se encontró ninguna entrada que coincida"
    } else {
        "el texto coincide con varias entradas; sé más específico"
    };
    bail!(
        "{motivo} ('{q}'). Entradas actuales ({}/{limite} B):\n{}",
        cuerpo.len(),
        formato_numerado(entradas)
    );
}

fn recurso_actual(db: &Almacen, perfil: &str, ambito: &str) -> Result<Option<Recurso>> {
    let _ = limite_ambito(ambito)?;
    Ok(db
        .recursos(perfil, "cuaderno")?
        .into_iter()
        .find(|r| r.clave == ambito))
}

pub fn leer(db: &Almacen, perfil: &str, ambito: &str) -> Result<serde_json::Value> {
    let limite = limite_ambito(ambito)?;
    let rec = recurso_actual(db, perfil, ambito)?;
    let entradas = entradas_de(rec.as_ref().and_then(|r| r.cuerpo.as_deref()));
    let bytes = entradas.join("\n").len();
    Ok(json!({
        "ambito": ambito,
        "perfil": rec.as_ref().map_or(perfil, |r| r.perfil.as_str()),
        "revision": rec.as_ref().map_or(0, |r| r.revision),
        "bytes": bytes,
        "limite_bytes": limite,
        "entradas": entradas.iter().enumerate().map(|(i, e)| format!("{}. {e}", i + 1)).collect::<Vec<_>>(),
    }))
}

pub fn aplicar(
    db: &Almacen,
    perfil: &str,
    ambito: &str,
    accion: &str,
    texto: &str,
    anterior: Option<&str>,
) -> Result<serde_json::Value> {
    let limite = limite_ambito(ambito)?;
    if accion == "ver" {
        return leer(db, perfil, ambito);
    }
    // M11: serializar lectura-modificación-escritura del cuaderno en transacción IMMEDIATE.
    let tx =
        rusqlite::Transaction::new_unchecked(&db.db, rusqlite::TransactionBehavior::Immediate)?;
    let rec = recurso_actual(db, perfil, ambito)?;
    let previas = entradas_de(rec.as_ref().and_then(|r| r.cuerpo.as_deref()));
    let mut nuevas = previas.clone();
    match accion {
        "agregar" => {
            let entrada = normalizar_linea(texto);
            ensure!(
                !entrada.is_empty(),
                "la acción 'agregar' requiere un texto no vacío"
            );
            if !nuevas.iter().any(|e| e == &entrada) {
                nuevas.push(entrada);
            }
        }
        "reemplazar" => {
            let nuevo = normalizar_linea(texto);
            ensure!(
                !nuevo.is_empty(),
                "la acción 'reemplazar' requiere texto nuevo no vacío"
            );
            let idx = coincidencia_unica(&nuevas, anterior.unwrap_or(""), limite)?;
            // M11: evitar crear duplicados idénticos que dejarían ambas entradas inborrables/ineditables.
            if nuevas
                .iter()
                .enumerate()
                .any(|(i, e)| i != idx && e == &nuevo)
            {
                nuevas.remove(idx);
            } else {
                nuevas[idx] = nuevo;
            }
        }
        "quitar" => {
            let idx = coincidencia_unica(&nuevas, texto, limite)?;
            nuevas.remove(idx);
        }
        _ => bail!("acción inválida '{accion}'; usa 'ver', 'agregar', 'reemplazar' o 'quitar'"),
    }
    let unido = nuevas.join("\n");
    if unido.len() > limite {
        let actual = previas.join("\n");
        bail!(
            "cuaderno '{ambito}' supera el límite ({} > {limite} B). Compacta o quita entradas existentes antes de guardar.\nContenido actual ({}/{limite} B):\n{}",
            unido.len(),
            actual.len(),
            formato_numerado(&previas)
        );
    }
    let rev = db.recurso(
        perfil,
        "cuaderno",
        ambito,
        (!unido.is_empty()).then_some(unido.as_str()),
        "cuaderno acotado",
    )?;
    tx.commit()?;
    Ok(json!({
        "ok": true,
        "ambito": ambito,
        "revision": rev,
        "bytes": unido.len(),
        "limite_bytes": limite,
        "entradas": nuevas.iter().enumerate().map(|(i, e)| format!("{}. {e}", i + 1)).collect::<Vec<_>>(),
    }))
}

pub(crate) fn renderizar_congelado(
    db: &Almacen,
    perfil: &str,
    instantanea: Option<&[RefCuaderno]>,
) -> Result<(String, Vec<RefCuaderno>)> {
    let mut recursos = Vec::new();
    if let Some(refs) = instantanea {
        for (p, ambito, rev) in refs {
            if let Some(r) = db.recurso_revision(p, "cuaderno", ambito, *rev)?
                && r.cuerpo.is_some()
            {
                recursos.push(r);
            }
        }
    } else {
        let vigentes = db.recursos(perfil, "cuaderno")?;
        for ambito in ["usuario", "proyecto"] {
            if let Some(r) = vigentes.iter().find(|r| r.clave == ambito) {
                recursos.push(r.clone());
            }
        }
    }

    let mut refs_salida = Vec::new();
    let mut secciones = Vec::new();
    for r in recursos {
        let entradas = entradas_de(r.cuerpo.as_deref());
        if entradas.is_empty() {
            continue;
        }
        let cuerpo = entradas.join("\n");
        let limite = limite_ambito(&r.clave).unwrap_or(LIMITE_PROYECTO);
        let lineas = entradas
            .iter()
            .map(|e| format!("- {e}"))
            .collect::<Vec<_>>()
            .join("\n");
        secciones.push(format!(
            "[{} ({}/{} B)]\n{}",
            r.clave,
            cuerpo.len(),
            limite,
            lineas
        ));
        refs_salida.push((r.perfil, r.clave, r.revision));
    }
    Ok((secciones.join("\n\n"), refs_salida))
}
