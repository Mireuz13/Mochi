//! ¿Los avisos de la memoria del mundo (`mundo_jepa`) ayudan al modelo a arreglar pruebas? (`mundo_con_control`)
//!
//! Mismo principio que `memoria_con_control` (`control_memoria.rs`) y `atencion_con_control` (`efecto_jepa.rs`):
//! cada aviso de `mundo_jepa` (por clase: `rotos` si avisa regresiones, `foco` si guía al grupo que falla) se sortea
//! entre mostrarlo y guardarlo con [`GrupoDeControl`]. Al cerrar la tarea se repasan los eventos con la misma memoria
//! del mundo y cada aviso se juzga contra la siguiente corrida de pruebas tras una edición:
//!
//! * `rotos`: salió bien si disminuyó la cantidad de casos rotos que antes pasaban.
//! * `foco`: salió bien si subieron los casos que pasan o bajaron los que fallan.
//!
//! Si el aviso no ayuda a un modelo concreto, el sorteo deja de mostrarlo casi siempre sin gastar tokens de contexto.

use super::control_memoria::{AsignadorMemoria, Comparacion, GrupoDeControl};
use super::mundo::{MemoriaMundo, Priors};
use crate::{persistencia::Almacen, tipos::Evento, tipos::Tarea};
use anyhow::Result;
use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub const EVENTO_AVISO: &str = "aviso_mundo";
pub const EVENTO_CONTROL: &str = "control_mundo";
pub const EVENTO_EFECTO: &str = "efecto_mundo";

/// Foto mínima del estado de pruebas cuando se decide si mostrar el aviso de `mundo_jepa`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstadoAvisoMundo {
    pub pasan: usize,
    pub fallan: usize,
    pub rotos: usize,
}

/// Lo aprendido sobre los avisos de `mundo_jepa` para un modelo.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EfectoMundo {
    pub modelo: String,
    /// Por clase del aviso (`rotos`, `foco`).
    pub avisos: BTreeMap<String, Comparacion>,
}

impl EfectoMundo {
    pub fn de(db: &Almacen, modelo: &str) -> Result<Self> {
        let texto: Option<String> = db
            .db
            .query_row(
                "SELECT contenido FROM eventos WHERE tipo=?1 AND json_extract(contenido,'$.modelo')=?2
                 ORDER BY id DESC LIMIT 1",
                rusqlite::params![EVENTO_EFECTO, modelo],
                |r| r.get(0),
            )
            .optional()?;
        Ok(texto
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_else(|| Self {
                modelo: modelo.to_owned(),
                ..Self::default()
            }))
    }

    /// Lo último de cada modelo.
    pub fn todos(db: &Almacen) -> Result<Vec<Self>> {
        let mut q = db.db.prepare(
            "SELECT contenido FROM eventos WHERE id IN (SELECT MAX(id) FROM eventos WHERE tipo=?1
             GROUP BY json_extract(contenido,'$.modelo')) ORDER BY id DESC",
        )?;
        let filas = q
            .query_map([EVENTO_EFECTO], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(filas
            .iter()
            .filter_map(|t| serde_json::from_str(t).ok())
            .collect())
    }
}

fn id_clase(etiqueta: &str) -> i64 {
    match etiqueta {
        "rotos" => 1,
        "foco" => 2,
        _ => 0,
    }
}

/// Decide si el aviso de `mundo_jepa` entra al paso actual y registra el sorteo cuando `mundo_con_control` está activo.
pub fn entregar(
    db: &Almacen,
    tarea: &Tarea,
    etiqueta: &str,
    estado: EstadoAvisoMundo,
) -> Result<bool> {
    if !crate::mejoras::activa("mundo_con_control") {
        return Ok(true);
    }
    entregar_con(db, tarea, etiqueta, estado, &GrupoDeControl)
}

fn entregar_con(
    db: &Almacen,
    tarea: &Tarea,
    etiqueta: &str,
    estado: EstadoAvisoMundo,
    asignador: &dyn AsignadorMemoria,
) -> Result<bool> {
    let modelo = super::jepa::modelo_de(db, tarea)?;
    let efecto = EfectoMundo::de(db, &modelo)?;
    let c = efecto.avisos.get(etiqueta).copied().unwrap_or_default();
    let mostrar = asignador.mostrar(
        &format!("mundo|{}|{}", tarea.id, tarea.paso),
        id_clase(etiqueta),
        &c,
    );
    let tipo = if mostrar {
        EVENTO_AVISO
    } else {
        EVENTO_CONTROL
    };
    let payload = json!({
        "paso": tarea.paso,
        "clase": etiqueta,
        "pasan": estado.pasan,
        "fallan": estado.fallan,
        "rotos": estado.rotos,
    });
    db.registrar_evento_tarea(&tarea.sesion, &tarea.id, tipo, &payload.to_string())?;
    Ok(mostrar)
}

fn estado_actual(m: &MemoriaMundo) -> EstadoAvisoMundo {
    EstadoAvisoMundo {
        pasan: m.pasan.map_or(0, |(p, _)| p as usize),
        fallan: m.casos.values().filter(|k| k.falla).count(),
        rotos: m.rotos().len(),
    }
}

/// Repasa los eventos de la tarea y juzga cada aviso sorteado contra la siguiente corrida de pruebas tras una edición:
/// devuelve `(clase, mostrado, bien)`. Los avisos sin corrida posterior tras edición no se juzgan.
fn resultados(
    eventos: &[Evento],
    inicial: MemoriaMundo,
    priors: &Priors,
) -> Vec<(String, bool, bool)> {
    let mut m = inicial;
    let mut pendientes: Vec<(String, bool, EstadoAvisoMundo)> = Vec::new();
    let mut salida = Vec::new();
    let mut hubo_edicion = false;
    for ev in eventos {
        match ev.tipo.as_str() {
            EVENTO_AVISO | EVENTO_CONTROL => {
                let v: Value = serde_json::from_str(&ev.contenido).unwrap_or_default();
                let Some(clase) = v["clase"].as_str() else {
                    continue;
                };
                let antes = EstadoAvisoMundo {
                    pasan: v["pasan"].as_u64().unwrap_or(0) as usize,
                    fallan: v["fallan"].as_u64().unwrap_or(0) as usize,
                    rotos: v["rotos"].as_u64().unwrap_or(0) as usize,
                };
                pendientes.push((clase.to_owned(), ev.tipo == EVENTO_AVISO, antes));
                hubo_edicion = false;
            }
            "herramienta" | "fallo_herramienta" => {
                let Ok(v) = serde_json::from_str::<Value>(&ev.contenido) else {
                    continue;
                };
                if ev.tipo == "fallo_herramienta"
                    && crate::contexto::es_bloqueo_previo_sin_ejecutar(&v)
                {
                    continue;
                }
                let nombre = v["nombre"].as_str().unwrap_or_default();
                let args = &v["argumentos"];
                if ev.tipo == "herramienta" && crate::contexto::cambia_codigo(nombre, args) {
                    hubo_edicion = true;
                }
                let bloques_antes = m.bloques;
                let _ = m.observar(ev, priors);
                if hubo_edicion && m.bloques > bloques_antes && !pendientes.is_empty() {
                    let ahora = estado_actual(&m);
                    for (clase, mostrado, antes) in pendientes.drain(..) {
                        let bien = match clase.as_str() {
                            "rotos" => ahora.rotos < antes.rotos,
                            _ => ahora.pasan > antes.pasan || ahora.fallan < antes.fallan,
                        };
                        salida.push((clase, mostrado, bien));
                    }
                    hubo_edicion = false;
                }
            }
            _ => {}
        }
    }
    salida
}

/// Al cerrar una tarea, actualiza la cuenta de efecto de `mundo_jepa` para su modelo. Una vez por tarea.
pub fn medir(db: &Almacen, tarea_id: &str, proyecto: &Path) -> Result<()> {
    if !crate::mejoras::activa("mundo_jepa") || !crate::mejoras::activa("mundo_con_control") {
        return Ok(());
    }
    sumar(db, tarea_id, proyecto)
}

fn sumar(db: &Almacen, tarea_id: &str, proyecto: &Path) -> Result<()> {
    if !db.recientes_tarea(tarea_id, EVENTO_EFECTO, 1)?.is_empty() {
        return Ok(());
    }
    let tarea = db.tarea(tarea_id)?;
    let eventos = db.eventos_tarea(tarea_id)?;
    let inicial = super::mundo::foto_inicial(db, proyecto)?.unwrap_or_default();
    let nuevos = resultados(&eventos, inicial, Priors::actuales());
    if nuevos.is_empty() {
        return Ok(());
    }
    let modelo = super::jepa::modelo_de(db, &tarea)?;
    let mut efecto = EfectoMundo::de(db, &modelo)?;
    for (clase, mostrado, bien) in nuevos {
        efecto
            .avisos
            .entry(clase)
            .or_default()
            .observar(mostrado, bien);
    }
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        EVENTO_EFECTO,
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

    fn edicion() -> Evento {
        ev(
            "herramienta",
            json!({"nombre": "editar_archivo", "argumentos": {"ruta": "src/lib.rs"}, "salida": "ok"}),
        )
    }

    fn corrida(salida: &str) -> Evento {
        ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": "cargo test"}, "salida": salida}),
        )
    }

    #[test]
    fn juzga_avisos_de_foco_y_rotos_contra_la_siguiente_corrida_tras_editar() {
        let priors = Priors::actuales();
        let falla_dos = "running 3 tests\ntest a ... ok\ntest b ... FAILED\ntest c ... FAILED\ntest result: FAILED. 1 passed; 2 failed; 0 ignored";
        let falla_uno = "running 3 tests\ntest a ... ok\ntest b ... ok\ntest c ... FAILED\ntest result: FAILED. 2 passed; 1 failed; 0 ignored";
        let rompe_a = "running 3 tests\ntest a ... FAILED\ntest b ... ok\ntest c ... FAILED\ntest result: FAILED. 1 passed; 2 failed; 0 ignored";
        let aviso_foco = ev(
            EVENTO_AVISO,
            json!({"paso": 1, "clase": "foco", "pasan": 1, "fallan": 2, "rotos": 0}),
        );
        let control_foco = ev(
            EVENTO_CONTROL,
            json!({"paso": 2, "clase": "foco", "pasan": 2, "fallan": 1, "rotos": 0}),
        );
        let aviso_rotos = ev(
            EVENTO_AVISO,
            json!({"paso": 3, "clase": "rotos", "pasan": 1, "fallan": 2, "rotos": 1}),
        );
        let sin_futuro = ev(
            EVENTO_AVISO,
            json!({"paso": 4, "clase": "foco", "pasan": 2, "fallan": 1, "rotos": 0}),
        );
        let eventos = [
            corrida(falla_dos),
            aviso_foco,
            corrida(falla_dos), // sin editar antes: no juzga todavía
            edicion(),
            corrida(falla_uno), // foco mostrado: 1->2 pasan -> bien=true
            control_foco,
            edicion(),
            corrida(rompe_a), // foco control: 2->1 pasan, rompe a -> bien=false
            aviso_rotos,
            edicion(),
            corrida(falla_uno), // rotos mostrado: 1->0 rotos -> bien=true
            sin_futuro,         // sin corrida posterior -> no se juzga
        ];
        assert_eq!(
            resultados(&eventos, MemoriaMundo::default(), priors),
            [
                ("foco".to_owned(), true, true),
                ("foco".to_owned(), false, false),
                ("rotos".to_owned(), true, true),
            ]
        );
    }

    #[test]
    fn mide_una_vez_por_tarea_y_acumula_entre_tareas() -> Result<()> {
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
        let falla = "running 2 tests\ntest a ... ok\ntest b ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored";
        let pasa = "running 2 tests\ntest a ... ok\ntest b ... ok\ntest result: ok. 2 passed; 0 failed; 0 ignored";
        for i in 0..2 {
            let mut t = db.encolar(&s.id, "x", 40, 1, ahora, ahora + 600)?;
            t.paso = 1;
            let anotar = |e: Evento| db.registrar_evento_tarea(&s.id, &t.id, &e.tipo, &e.contenido);
            anotar(corrida(falla))?;
            let dado = i == 0;
            let est = EstadoAvisoMundo {
                pasan: 1,
                fallan: 1,
                rotos: 0,
            };
            assert_eq!(entregar_con(&db, &t, "foco", est, &Fijo(dado))?, dado);
            anotar(edicion())?;
            anotar(corrida(pasa))?;
            sumar(&db, &t.id, &proy)?;
            sumar(&db, &t.id, &proy)?;
            let e = EfectoMundo::de(&db, &super::super::jepa::modelo_de(&db, &t)?)?;
            let c = e.avisos["foco"];
            assert!((c.con.n + c.sin.n) > f64::from(i) + 0.9, "{c:?}");
            assert!((c.con.n + c.sin.n) < f64::from(i) + 1.1, "{c:?}");
            assert_eq!(EfectoMundo::todos(&db)?, std::slice::from_ref(&e));
            assert!(if dado { c.con.k > 0.0 } else { c.sin.k > 0.0 });
        }
        Ok(())
    }
}
