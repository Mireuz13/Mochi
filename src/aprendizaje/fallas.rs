//! Lo que enseñan las revisiones (`revision.rs`): cada falla confirmada deja una regla general con su clase, y las clases que el
//! modelo repite en tareas distintas se le recuerdan al empezar otra. No guarda nada aparte: todo sale de los eventos `revision`.

use crate::{
    persistencia::Almacen,
    tipos::{Perfil, Tarea, cortar},
};
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// De una lista cerrada, para saber cuándo una falla es «la misma» que la de otra tarea.
const CLASES: &[(&str, &str)] = &[
    (
        "acepta_invalida",
        "aceptar una entrada que había que rechazar",
    ),
    ("rechaza_valida", "rechazar o ignorar una entrada válida"),
    ("se_cae", "caerse o quedarse esperando con una entrada rara"),
    ("datos", "perder, cambiar o mezclar datos"),
    ("resultado", "calcular un resultado equivocado"),
    (
        "codigo",
        "responder un código de estado o de salida que no corresponde",
    ),
    (
        "formato",
        "dar la salida en una forma distinta de la pedida",
    ),
    ("falta", "dejar fuera algo que se pidió"),
    ("a_la_vez", "fallar cuando dos cosas pasan al mismo tiempo"),
    ("recursos", "gastar más memoria o tiempo del razonable"),
];
/// Una clase se recuerda cuando apareció en al menos estas tareas: una vez puede ser casualidad.
const TAREAS_MIN: usize = 2;
const CLASES_MAX: usize = 5;
const REGLAS_POR_CLASE: usize = 2;
const EVENTO: &str = "recordatorio";

/// Lo que se le pide de más a quien comprueba las correcciones, cuando todo quedó bien.
pub(crate) fn encargo() -> String {
    let clases: Vec<String> = CLASES
        .iter()
        .map(|(c, que)| format!("{c} ({que})"))
        .collect();
    format!(
        "\n\nCuando todo quedó bien, agrega debajo de SIN FALLAS una línea `clase: regla` por cada falla de la lista que sí era \
         cierta. La clase es una de estas: {}. La regla dice en general, en menos de 25 palabras, qué hay que cuidar para que no \
         pase en otro proyecto: sin nombres de archivos ni de personas, ni datos de este.",
        clases.join(", ")
    )
}

/// Las reglas que trae una respuesta sin fallas.
pub(crate) fn reglas(respuesta: &str) -> Vec<Value> {
    let adorno = |c: char| c.is_whitespace() || matches!(c, '`' | '*' | '-' | '•');
    respuesta
        .lines()
        .filter_map(|l| {
            let (clase, regla) = l.split_once(':')?;
            let (clase, regla) = (clase.trim_matches(adorno), regla.trim_matches(adorno));
            let conocida = CLASES.iter().any(|(c, _)| *c == clase);
            (conocida && !regla.is_empty())
                .then(|| json!({"clase": clase, "regla": cortar(regla, 240)}))
        })
        .take(5)
        .collect()
}

/// Lo que se le recuerda al modelo en esta tarea. Se decide en el primer paso y queda fijo: va al comienzo del pedido, y cambiarlo
/// obligaría a leerlo todo otra vez.
pub(crate) fn recordatorio(
    db: &Almacen,
    tarea: &Tarea,
    linaje: &[Perfil],
    empieza: bool,
) -> Result<Option<String>> {
    if !crate::mejoras::activa("recordar_fallas") {
        return Ok(None);
    }
    if let Some(e) = db.recientes_tarea(&tarea.id, EVENTO, 1)?.first() {
        let v: Value = serde_json::from_str(&e.contenido)?;
        return Ok(v["texto"].as_str().map(str::to_owned));
    }
    if !empieza {
        return Ok(None);
    }
    let modelo = crate::experiencia::modelo_de(linaje.iter().find_map(|p| p.motor.as_ref()));
    let privada = crate::revisores::por_que_es_privado(db, tarea, &linaje[0].proyecto)?.is_some();
    let repetidas = las_que_repite(db, tarea, &modelo, privada)?;
    if repetidas.is_empty() {
        return Ok(None);
    }
    let (clases, lineas): (Vec<_>, Vec<_>) = repetidas.into_iter().unzip();
    let texto = lineas.join("\n");
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        EVENTO,
        &json!({"texto": texto, "clases": clases}).to_string(),
    )?;
    Ok(Some(texto))
}

/// Las clases que `modelo` repitió en otras tareas, de la más a la menos repetida, con lo que se le dice de cada una. Lo aprendido en conversaciones privadas
/// se muestra solo en otras privadas.
fn las_que_repite(
    db: &Almacen,
    tarea: &Tarea,
    modelo: &str,
    privada: bool,
) -> Result<Vec<(&'static str, String)>> {
    let mut vistas = BTreeMap::<usize, (BTreeSet<String>, Vec<String>)>::new();
    for e in db.eventos_con_reglas(&tarea.id, modelo, 300)? {
        let v: Value = serde_json::from_str(&e.contenido)?;
        if v["privada"] != false && !privada {
            continue;
        }
        for r in v["reglas"].as_array().into_iter().flatten() {
            let Some(clase) = CLASES.iter().position(|(c, _)| r["clase"] == *c) else {
                continue;
            };
            let (tareas, textos) = vistas.entry(clase).or_default();
            tareas.insert(e.tarea.clone());
            let regla = r["regla"]
                .as_str()
                .unwrap_or_default()
                .trim_end_matches('.')
                .to_owned();
            if textos.len() < REGLAS_POR_CLASE && !textos.contains(&regla) {
                textos.push(regla);
            }
        }
    }
    let mut vistas: Vec<_> = vistas
        .into_iter()
        .filter(|(_, (t, _))| t.len() >= TAREAS_MIN)
        .collect();
    vistas.sort_by_key(|(_, (t, _))| std::cmp::Reverse(t.len()));
    vistas.truncate(CLASES_MAX);
    Ok(vistas
        .into_iter()
        .map(|(i, (tareas, textos))| {
            (
                CLASES[i].0,
                format!(
                    "- {} (en {} tareas): {}.",
                    CLASES[i].1,
                    tareas.len(),
                    textos.join("; ")
                ),
            )
        })
        .collect())
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tipos::{MotorConfig, ahora};

    #[test]
    fn lee_solo_las_reglas_con_una_clase_conocida() {
        let r = reglas(
            "SIN FALLAS\n\n- `se_cae`: una petición cortada no debe botar el servidor.\nnota: todo bien\n**datos**: no pierdas el fin de línea\ncodigo:\n",
        );
        assert_eq!(
            r,
            [
                json!({"clase": "se_cae", "regla": "una petición cortada no debe botar el servidor."}),
                json!({"clase": "datos", "regla": "no pierdas el fin de línea"})
            ]
        );
    }

    #[test]
    fn recuerda_lo_que_el_mismo_modelo_repitio_en_tareas_distintas() {
        let base = tempfile::tempdir().unwrap();
        let proyecto = base.path().join("p");
        std::fs::create_dir(&proyecto).unwrap();
        let db = Almacen::abrir(&base.path().join("estado.sqlite")).unwrap();
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)
            .unwrap();
        let s = db.crear_sesion("raiz", None).unwrap();
        let tarea = || {
            db.encolar(&s.id, "x", 90, 1, ahora(), ahora() + 600)
                .unwrap()
        };
        let revision = |modelo: &str, privada: bool, clase: &str, regla: &str| {
            let v = json!({"modelo": modelo, "privada": privada, "reglas": [{"clase": clase, "regla": regla}]});
            db.registrar_evento_tarea(&s.id, &tarea().id, "revision", &v.to_string())
                .unwrap();
        };
        let nueva = tarea();
        let ve = |privada: bool| {
            las_que_repite(&db, &nueva, "a", privada)
                .unwrap()
                .into_iter()
                .map(|(_, texto)| texto)
                .collect::<Vec<_>>()
        };
        revision("a", false, "se_cae", "aguanta un pedido cortado.");
        revision("otro", false, "se_cae", "de otro modelo");
        revision("a", false, "datos", "una sola vez");
        assert!(ve(true).is_empty(), "una vez no es repetir");
        revision("a", false, "se_cae", "aguanta bytes que no son texto.");
        assert_eq!(
            ve(false),
            [
                "- caerse o quedarse esperando con una entrada rara (en 2 tareas): aguanta bytes que no son texto; aguanta un pedido cortado."
            ]
        );
        // Lo de una conversación privada no aparece en una normal.
        revision("a", true, "datos", "de una conversación privada");
        assert_eq!((ve(true).len(), ve(false).len()), (2, 1));
    }
}
