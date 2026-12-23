//! ¿Los avisos de JEPA evitan lo que JEPA vio venir? (`atencion_con_control`)
//!
//! Acertar el pronóstico no dice si el aviso sirve: si el atasco llega igual, el aviso solo gastó tokens. Cada aviso se
//! sortea entre darlo y guardarlo con la misma regla que las lecciones ([`GrupoDeControl`]). Al cerrar la tarea se mira
//! qué régimen hubo en los pasos siguientes, y cada modelo lleva su cuenta por tipo de aviso: salió bien si el régimen
//! previsto no llegó.
//!
//! El aviso guardado queda como `control_jepa`. Cuenta para el enfriamiento, pero no como intervención: su futuro es el
//! natural, así que el adaptador sí aprende de esas ventanas.

use super::control_memoria::{AsignadorMemoria, Comparacion, GrupoDeControl};
use super::jepa::{self, RegimenTrayectoria};
use crate::{persistencia::Almacen, tipos::Evento, tipos::Tarea};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const EVENTO_CONTROL: &str = "control_jepa";
const EVENTO: &str = "efecto_jepa";
/// Pasos posteriores al aviso que hacen falta para juzgarlo.
const FUTURO_MINIMO: usize = 3;

/// Lo aprendido de los avisos para un modelo.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EfectoAvisos {
    pub modelo: String,
    /// Los pesos de la red: con otra, los avisos salen en otros momentos.
    pub red: String,
    /// Por etiqueta del aviso (`atascado_compilacion`, `paralisis_lectura`).
    pub avisos: BTreeMap<String, Comparacion>,
}

impl EfectoAvisos {
    pub fn de(db: &Almacen, modelo: &str, red: &str) -> Result<Self> {
        Ok(db
            .ultimo_evento_de_modelo(EVENTO, modelo, red)?
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_else(|| Self {
                modelo: modelo.to_owned(),
                red: red.to_owned(),
                ..Self::default()
            }))
    }
}

impl EfectoAvisos {
    /// Lo último de cada modelo.
    pub fn todos(db: &Almacen) -> Result<Vec<Self>> {
        let mut q = db.db.prepare(
            "SELECT contenido FROM eventos WHERE id IN (SELECT MAX(id) FROM eventos WHERE tipo=?1
             GROUP BY json_extract(contenido,'$.modelo'), json_extract(contenido,'$.red')) ORDER BY id DESC",
        )?;
        let filas = q
            .query_map([EVENTO], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(filas
            .iter()
            .filter_map(|t| serde_json::from_str(t).ok())
            .collect())
    }
}

fn regimen_de(etiqueta: &str) -> Option<RegimenTrayectoria> {
    serde_json::from_value(Value::String(etiqueta.to_owned())).ok()
}

/// Decide si el aviso llega al modelo en este paso y deja constancia de lo decidido.
pub fn entregar(db: &Almacen, tarea: &Tarea, etiqueta: &str) -> Result<bool> {
    if crate::mejoras::activa("atencion_con_control") {
        entregar_con(db, tarea, etiqueta, &GrupoDeControl)
    } else {
        jepa::registrar_atencion_entregada(db, tarea, etiqueta)?;
        Ok(true)
    }
}

fn entregar_con(
    db: &Almacen,
    tarea: &Tarea,
    etiqueta: &str,
    asignador: &dyn AsignadorMemoria,
) -> Result<bool> {
    let red = jepa::NucleoJepa::vigente().clave_adaptador();
    let efecto = EfectoAvisos::de(db, &jepa::modelo_de(db, tarea)?, &red)?;
    let c = efecto.avisos.get(etiqueta).copied().unwrap_or_default();
    let clase = regimen_de(etiqueta).map_or(0, |r| r.indice() as i64);
    if !asignador.mostrar(&format!("{}|{}", tarea.id, tarea.paso), clase, &c) {
        db.registrar_evento_tarea(
            &tarea.sesion,
            &tarea.id,
            EVENTO_CONTROL,
            &json!({"paso": tarea.paso, "atencion": etiqueta}).to_string(),
        )?;
        return Ok(false);
    }
    jepa::registrar_atencion_entregada(db, tarea, etiqueta)?;
    Ok(true)
}

/// Cada aviso de la tarea que se puede juzgar: (etiqueta, si llegó al modelo, si el régimen previsto NO vino).
fn resultados(eventos: &[Evento], max_pasos: u32) -> Vec<(String, bool, bool)> {
    let banderas: Vec<_> = jepa::secuencia_desde_eventos(eventos, max_pasos)
        .into_iter()
        .map(|(_, b)| b)
        .collect();
    let (mut salida, mut pasos) = (Vec::new(), 0usize);
    for ev in eventos {
        let entregado = match ev.tipo.as_str() {
            "aviso_jepa" => true,
            EVENTO_CONTROL => false,
            _ => {
                pasos += usize::from(jepa::es_paso(ev));
                continue;
            }
        };
        let v: Value = serde_json::from_str(&ev.contenido).unwrap_or_default();
        let Some((etiqueta, previsto)) = v["atencion"]
            .as_str()
            .and_then(|e| Some((e, regimen_de(e)?)))
        else {
            continue;
        };
        if pasos == 0 || banderas.len() < pasos + FUTURO_MINIMO {
            continue;
        }
        let vino = jepa::etiquetar_regimen_futuro(&banderas, pasos - 1) == previsto;
        salida.push((etiqueta.to_owned(), entregado, !vino));
    }
    salida
}

/// Al cerrar una tarea, suma a la cuenta de su modelo cómo salieron sus avisos. Una vez por tarea.
pub fn medir(db: &Almacen, tarea_id: &str) -> Result<()> {
    if !crate::mejoras::activa("atencion_con_control") {
        return Ok(());
    }
    sumar(db, tarea_id)
}

fn sumar(db: &Almacen, tarea_id: &str) -> Result<()> {
    if !db.recientes_tarea(tarea_id, EVENTO, 1)?.is_empty() {
        return Ok(());
    }
    let tarea = db.tarea(tarea_id)?;
    let nuevos = resultados(&db.eventos_tarea(tarea_id)?, tarea.max_pasos);
    if nuevos.is_empty() {
        return Ok(());
    }
    let red = jepa::NucleoJepa::vigente().clave_adaptador();
    let mut efecto = EfectoAvisos::de(db, &jepa::modelo_de(db, &tarea)?, &red)?;
    for (etiqueta, entregado, bien) in nuevos {
        efecto
            .avisos
            .entry(etiqueta)
            .or_default()
            .observar(entregado, bien);
    }
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        EVENTO,
        &serde_json::to_string(&efecto)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    struct Fijo(bool);

    impl AsignadorMemoria for Fijo {
        fn mostrar(&self, _: &str, _: i64, _: &Comparacion) -> bool {
            self.0
        }
    }

    fn ev(tipo: &str, v: Value) -> Evento {
        Evento {
            id: 0,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: v.to_string(),
            fecha: 0,
        }
    }

    fn comando(cmd: &str, salida: &str) -> Evento {
        ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": cmd}, "salida": salida}),
        )
    }

    fn mala() -> Evento {
        comando("cargo build 2>&1 | tail", "error[E0308]: mismatched types")
    }

    fn buena() -> Evento {
        comando("cargo build", "Finished dev")
    }

    #[test]
    fn juzga_el_aviso_por_lo_que_vino_despues() {
        let aviso = |tipo| ev(tipo, json!({"paso": 1, "atencion": "atascado_compilacion"}));
        // Entregado y el atasco no siguió; guardado y siguió; sin futuro suficiente no se juzga.
        let bien = [mala(), aviso("aviso_jepa"), buena(), buena(), buena()];
        assert_eq!(
            resultados(&bien, 60),
            [("atascado_compilacion".to_owned(), true, true)]
        );
        let mal = [mala(), aviso(EVENTO_CONTROL), mala(), mala(), mala()];
        assert_eq!(
            resultados(&mal, 60),
            [("atascado_compilacion".to_owned(), false, false)]
        );
        assert!(resultados(&[mala(), aviso("aviso_jepa"), buena()], 60).is_empty());
    }

    #[test]
    fn un_aviso_guardado_no_es_intervencion() {
        let control = ev(
            EVENTO_CONTROL,
            json!({"paso": 1, "atencion": "atascado_compilacion"}),
        );
        assert!(jepa::pasos_intervenidos(&[mala(), control, mala()]).is_empty());
    }

    #[test]
    fn mide_una_vez_por_tarea_y_la_cuenta_pasa_a_la_siguiente() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy)?;
        let db = Almacen::abrir(&dir.path().join("e.sqlite"))?;
        db.crear_raiz(
            "r",
            &proy,
            crate::tipos::MotorConfig::Demo,
            8192,
            true,
            false,
        )?;
        let s = db.crear_sesion("r", None)?;
        let ahora = crate::tipos::ahora();
        let red = jepa::NucleoJepa::vigente().clave_adaptador();
        for i in 0..2 {
            let mut t = db.encolar(&s.id, "x", 40, 1, ahora, ahora + 600)?;
            t.paso = 1;
            let anotar = |e: Evento| db.registrar_evento_tarea(&s.id, &t.id, &e.tipo, &e.contenido);
            anotar(mala())?;
            let dado = i == 0;
            assert_eq!(
                entregar_con(&db, &t, "atascado_compilacion", &Fijo(dado))?,
                dado
            );
            for _ in 0..3 {
                anotar(buena())?;
            }
            sumar(&db, &t.id)?;
            sumar(&db, &t.id)?;
            let e = EfectoAvisos::de(&db, &jepa::modelo_de(&db, &t)?, &red)?;
            let c = e.avisos["atascado_compilacion"];
            assert!((c.con.n + c.sin.n) > f64::from(i) + 0.9, "{c:?}");
            assert!((c.con.n + c.sin.n) < f64::from(i) + 1.1, "{c:?}");
            assert_eq!(EfectoAvisos::todos(&db)?, std::slice::from_ref(&e));
            assert!(if dado { c.con.k > 0.0 } else { c.sin.k > 0.0 });
        }
        Ok(())
    }
}
