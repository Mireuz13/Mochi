use crate::{
    persistencia::{Almacen, consulta_fts, terminos},
    tipos::{Criterio, Perfil, Recurso, Tarea},
};
use anyhow::{Result, ensure};
use rusqlite::{Row, Transaction, params};
use serde::Serialize;
use serde_json::json;
use std::collections::HashSet;

const CAMPOS: &str = "l.id,l.perfil,l.tarea,l.clase,l.clave,l.herramienta,l.perfil_herramienta,\
    l.revision_herramienta,l.perfil_observacion,l.revision_observacion,l.fallo,l.evidencia,l.cierre";

#[derive(Debug, Serialize)]
pub struct Leccion {
    pub id: i64,
    pub perfil: String,
    pub tarea: String,
    pub clase: String,
    pub clave: String,
    pub herramienta: String,
    pub perfil_herramienta: String,
    pub revision: i64,
    pub perfil_observacion: Option<String>,
    pub revision_observacion: Option<i64>,
    pub fallo: i64,
    pub evidencia: i64,
    pub cierre: i64,
    /// Desenlace en las tareas terminadas donde ya se mostró (se calcula al recuperarla).
    pub historial: Option<Historial>,
}

/// En cuántas tareas terminadas se mostró la lección y en cuántas ayudó (la tarea quedó completa y el
/// comando de la lección corrió con éxito). Es la revisión hacia atrás de ReHarness (arXiv 2610.12668):
/// el resultado de las tareas siguientes corrige una lección que se recupera donde no corresponde, la
/// "colisión de recuperación" de Chen et al. (arXiv 2610.25858).
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize)]
pub struct Historial {
    pub mostrada: u32,
    pub ayudo: u32,
}

impl Historial {
    /// Recuperada solo por parecido del objetivo, una lección que se mostró al menos dos veces sin ayudar
    /// nunca deja de aplicarse así: queda limitada a las tareas cuyo criterio exige su comando.
    pub fn limitada(&self) -> bool {
        self.ayudo == 0 && self.mostrada >= 2
    }
}

impl Leccion {
    pub(crate) fn recuerdo(&self) -> String {
        format!("leccion/{}", self.id)
    }

    pub(crate) fn texto(&self) -> String {
        let requisito = if self.clase == "observacion" {
            format!("obtener una observación nueva de {}", self.clave)
        } else {
            format!("ejecutar {} con éxito en esta tarea", self.clave)
        };
        let mut texto = format!(
            "Si corresponde {requisito}, llama a la herramienta registrada {} con argumentos vacíos antes de cerrar y valida su salida actual. \
             El fallo #{} se resolvió con la ejecución #{} y el cierre #{} (lección {}).",
            self.herramienta, self.fallo, self.evidencia, self.cierre, self.id
        );
        if let Some(h) = self.historial.filter(|h| h.mostrada > 0) {
            texto.push_str(&format!(
                " Desde entonces se mostró en {} tareas terminadas y ayudó en {}.",
                h.mostrada, h.ayudo
            ));
        }
        texto
    }
}

fn leer(r: &Row<'_>) -> rusqlite::Result<Leccion> {
    Ok(Leccion {
        id: r.get(0)?,
        perfil: r.get(1)?,
        tarea: r.get(2)?,
        clase: r.get(3)?,
        clave: r.get(4)?,
        herramienta: r.get(5)?,
        perfil_herramienta: r.get(6)?,
        revision: r.get(7)?,
        perfil_observacion: r.get(8)?,
        revision_observacion: r.get(9)?,
        fallo: r.get(10)?,
        evidencia: r.get(11)?,
        cierre: r.get(12)?,
        historial: None,
    })
}

/// Historial de la lección en las tareas terminadas (salvo `excepto`) cuyas decisiones la mostraron.
pub(crate) fn historial(db: &Almacen, l: &Leccion, excepto: &str) -> Result<Historial> {
    Ok(db.db.query_row(
        "WITH usos AS (
            SELECT DISTINCT e.tarea FROM eventos e
            WHERE e.id>?1 AND e.tipo='decision' AND e.tarea<>?2 AND json_valid(e.contenido)
              AND EXISTS (SELECT 1 FROM json_each(e.contenido,'$.lecciones_contexto') v WHERE v.value=?3)
        )
        SELECT count(*), coalesce(sum(t.estado='completa' AND EXISTS (
            SELECT 1 FROM eventos h WHERE h.tarea=u.tarea AND h.tipo='herramienta' AND json_valid(h.contenido)
              AND json_extract(h.contenido,'$.nombre')=?4)),0)
        FROM usos u JOIN tareas t ON t.id=u.tarea WHERE t.estado IN ('completa','fallida','cancelada')",
        params![l.cierre, excepto, l.id, l.herramienta],
        |r| {
            Ok(Historial {
                mostrada: r.get(0)?,
                ayudo: r.get(1)?,
            })
        },
    )?)
}

pub(crate) fn aprender(tx: &Transaction<'_>, t: &Tarea, c: &Criterio, cierre: i64) -> Result<()> {
    if c.herramientas.is_empty() && c.observaciones.is_empty() {
        return Ok(());
    }
    tx.execute(
        "WITH requisitos(clase,clave,confirmacion) AS (
            SELECT 'herramienta', k.value, min(e.id)
            FROM json_each(?3) k JOIN eventos e ON e.tarea=?1 AND e.tipo='herramienta'
            WHERE CASE WHEN json_valid(e.contenido) THEN json_extract(e.contenido,'$.nombre')=k.value END
            GROUP BY k.value
            UNION ALL
            SELECT 'observacion', k.value, min(e.id)
            FROM json_each(?4) k JOIN eventos e ON e.tarea=?1 AND e.tipo='observacion_confirmada'
            WHERE CASE WHEN json_valid(e.contenido) THEN json_extract(e.contenido,'$.clave')=k.value END
            GROUP BY k.value
        ), ejecuciones AS (
            SELECT r.clase,r.clave,
                 CASE WHEN r.clase='observacion' THEN json_extract(c.contenido,'$.evidencia') ELSE c.id END AS evidencia,
                 CASE WHEN r.clase='observacion' THEN json_extract(c.contenido,'$.perfil_observacion') END AS perfil_observacion,
                 CASE WHEN r.clase='observacion' THEN json_extract(c.contenido,'$.revision_observacion') END AS revision_observacion
            FROM requisitos r JOIN eventos c ON c.id=r.confirmacion
        ), recuperaciones AS (
            SELECT r.*, (SELECT max(f.id) FROM eventos f WHERE f.tarea=?1
                  AND f.tipo='fallo_verificacion' AND f.id<r.evidencia) AS fallo
            FROM ejecuciones r
        )
        INSERT INTO lecciones(perfil,tarea,clase,clave,herramienta,perfil_herramienta,
                              revision_herramienta,perfil_observacion,revision_observacion,fallo,evidencia,cierre)
        SELECT s.perfil,?1,r.clase,r.clave,json_extract(e.contenido,'$.nombre'),
               json_extract(e.contenido,'$.perfil_herramienta'),
               json_extract(e.contenido,'$.revision_herramienta'),r.perfil_observacion,
               r.revision_observacion,r.fallo,e.id,?2
        FROM recuperaciones r JOIN eventos e ON e.id=r.evidencia AND e.tarea=?1 AND e.tipo='herramienta'
        JOIN sesiones s ON s.id=e.sesion
        WHERE r.fallo IS NOT NULL AND e.id<?2 AND json_valid(e.contenido)
          AND (r.clase='herramienta' OR (r.perfil_observacion IS NOT NULL AND r.revision_observacion IS NOT NULL))
          AND json_extract(e.contenido,'$.nombre') GLOB 'comando.*'
          AND json_type(e.contenido,'$.perfil_herramienta')='text'
          AND json_type(e.contenido,'$.revision_herramienta')='integer'
        ON CONFLICT(tarea,clase,clave) DO NOTHING",
        params![
            t.id,
            cierre,
            serde_json::to_string(&c.herramientas)?,
            serde_json::to_string(&c.observaciones)?
        ],
    )?;
    Ok(())
}

pub fn listar(db: &Almacen, perfil: &str, limite: usize) -> Result<Vec<Leccion>> {
    ensure!(
        (1..=200).contains(&limite),
        "límite de lecciones de 1 a 200"
    );
    db.perfil(perfil)?;
    let mut lecciones: Vec<Leccion> = db
        .db
        .prepare(&format!(
            "SELECT {CAMPOS} FROM lecciones l WHERE l.perfil=?1 ORDER BY l.cierre DESC,l.id DESC LIMIT ?2"
        ))?
        .query_map(params![perfil, limite], leer)?
        .collect::<rusqlite::Result<_>>()?;
    for l in &mut lecciones {
        l.historial = Some(historial(db, l, "")?);
    }
    Ok(lecciones)
}

pub(crate) fn relevantes(
    db: &Almacen,
    linaje: &[Perfil],
    t: &Tarea,
    criterio: Option<&Criterio>,
    comandos: &[Recurso],
) -> Result<Vec<Leccion>> {
    if comandos.is_empty() {
        return Ok(Vec::new());
    }
    let objetivos = terminos(&t.objetivo).into_iter().collect::<HashSet<_>>();
    let fts = consulta_fts(&t.objetivo);
    let perfiles = linaje.iter().map(|p| &p.id).collect::<Vec<_>>();
    let vigentes = comandos
        .iter()
        .map(|r| json!([format!("comando.{}", r.clave), r.perfil, r.revision]))
        .collect::<Vec<_>>();
    let observaciones = db
        .recursos(&linaje[0].id, "observacion")?
        .into_iter()
        .map(|r| json!([r.clave, r.perfil, r.revision]))
        .collect::<Vec<_>>();
    let mut stmt = db.db.prepare(&format!(
        "WITH candidatas(id,fuerza) AS (
            SELECT id,1 FROM lecciones WHERE clase='herramienta' AND clave IN (SELECT value FROM json_each(?3))
            UNION ALL
            SELECT id,1 FROM lecciones WHERE clase='observacion' AND clave IN (SELECT value FROM json_each(?4))
            UNION ALL
            SELECT l.id,0 FROM eventos_fts JOIN eventos e ON e.id=eventos_fts.rowid
            JOIN lecciones l ON l.tarea=e.tarea
            WHERE e.tipo='usuario' AND eventos_fts MATCH ?5
        )
        SELECT {CAMPOS},max(c.fuerza),t.objetivo FROM candidatas c
        JOIN lecciones l ON l.id=c.id JOIN tareas t ON t.id=l.tarea
        WHERE l.tarea<>?1 AND l.perfil IN (SELECT value FROM json_each(?2))
          AND EXISTS (SELECT 1 FROM json_each(?6) v
            WHERE json_extract(v.value,'$[0]')=l.herramienta
              AND json_extract(v.value,'$[1]')=l.perfil_herramienta
              AND json_extract(v.value,'$[2]')=l.revision_herramienta)
          AND (l.clase='herramienta' OR EXISTS (SELECT 1 FROM json_each(?7) v
            WHERE json_extract(v.value,'$[0]')=l.clave AND json_extract(v.value,'$[1]')=l.perfil_observacion
              AND json_extract(v.value,'$[2]')=l.revision_observacion))
        GROUP BY l.id ORDER BY max(c.fuerza) DESC,l.cierre DESC,l.id DESC LIMIT 64"
    ))?;
    let mut filas = stmt.query(params![
        t.id,
        serde_json::to_string(&perfiles)?,
        serde_json::to_string(criterio.map_or(&[][..], |c| &c.herramientas))?,
        serde_json::to_string(criterio.map_or(&[][..], |c| &c.observaciones))?,
        fts.as_deref().unwrap_or("\"\""),
        serde_json::to_string(&vigentes)?,
        serde_json::to_string(&observaciones)?,
    ])?;
    let mut vistos = HashSet::new();
    let mut salida = Vec::new();
    while let Some(fila) = filas.next()? {
        let fuerte: bool = fila.get(13)?;
        let objetivo: String = fila.get(14)?;
        if !fuerte
            && terminos(&objetivo)
                .iter()
                .filter(|t| objetivos.contains(*t))
                .take(2)
                .count()
                < 2
        {
            continue;
        }
        let mut leccion = leer(fila)?;
        if crate::mejoras::activa("lecciones_historial") {
            let h = historial(db, &leccion, &t.id)?;
            if !fuerte && h.limitada() {
                continue;
            }
            leccion.historial = Some(h);
        }
        if vistos.insert(leccion.herramienta.clone()) {
            salida.push(leccion);
            if salida.len() == 2 {
                break;
            }
        }
    }
    Ok(salida)
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tipos::{MotorConfig, PresupuestoTarea};

    fn presupuesto() -> PresupuestoTarea {
        let ahora = chrono::Utc::now().timestamp();
        PresupuestoTarea {
            max_pasos: 6,
            reintentos: 1,
            disponible: ahora,
            limite: ahora + 3600,
        }
    }

    #[test]
    fn una_leccion_que_no_ayuda_por_parecido_queda_limitada_a_su_criterio() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        db.recurso(
            "raiz",
            "herramienta",
            "medir",
            Some("cat dato"),
            "Medir caudal",
        )?;
        let sesion = db.crear_sesion("raiz", None)?;
        let ahora = || chrono::Utc::now().timestamp();
        let criterio = Criterio {
            herramientas: vec!["comando.medir".into()],
            aprender: true,
            ..Default::default()
        };
        // Se aprende igual que en el worker: fallo de verificación, ejecución del comando y cierre.
        let t = db.encolar_con_criterio(
            &sesion.id,
            "Mide el caudal del estanque fluvial",
            presupuesto(),
            Some(&criterio),
        )?;
        let r = db.reclamar(ahora(), 10)?.unwrap();
        let faltan = db.criterios_pendientes(&t.id, "sin medición")?;
        db.fallo(&r, "fallo_verificacion", &faltan.join(" · "))?;
        let r = db.reclamar(ahora() + 2, 10)?.unwrap();
        let ejecucion = json!({"nombre":"comando.medir","perfil_herramienta":"raiz",
            "revision_herramienta":1,"salida":"D-1"});
        db.completar(&r, "herramienta", &ejecucion.to_string(), false, 0)?;
        let r = db.reclamar(ahora(), 10)?.unwrap();
        db.completar(&r, "respuesta", "D-1", true, 0)?;
        let leccion = listar(&db, "raiz", 10)?.remove(0);
        let comandos = db.recursos("raiz", "herramienta")?;
        let linaje = vec![db.perfil("raiz")?];
        let parecida = "Repite la medición de caudal para el estanque fluvial";
        // Dos tareas parecidas la muestran (por el objetivo) y terminan sin usar su comando.
        for k in 0..2 {
            let otra = db.encolar(&sesion.id, parecida, 6, 0, ahora(), ahora() + 600)?;
            let vistas = relevantes(&db, &linaje, &otra, None, &comandos)?;
            assert_eq!(vistas.len(), 1, "vuelta {k}");
            assert_eq!(
                vistas[0].historial,
                Some(Historial {
                    mostrada: k,
                    ayudo: 0
                })
            );
            let r = db.reclamar(ahora(), 10)?.unwrap();
            db.db.execute(
                "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES (?1,?2,'decision',?3,?4)",
                params![sesion.id, otra.id, json!({"lecciones_contexto":[leccion.id]}).to_string(), ahora()],
            )?;
            db.completar(&r, "respuesta", "sin medir", true, 0)?;
        }
        let tercera = db.encolar(&sesion.id, parecida, 6, 0, ahora(), ahora() + 600)?;
        assert!(relevantes(&db, &linaje, &tercera, None, &comandos)?.is_empty());
        // Con el criterio que exige el comando sigue valiendo, y el modelo ve su historial.
        let exigente =
            db.encolar_con_criterio(&sesion.id, parecida, presupuesto(), Some(&criterio))?;
        let vistas = relevantes(&db, &linaje, &exigente, Some(&criterio), &comandos)?;
        assert_eq!(vistas.len(), 1);
        assert!(
            vistas[0]
                .texto()
                .contains("se mostró en 2 tareas terminadas y ayudó en 0"),
            "{}",
            vistas[0].texto()
        );
        Ok(())
    }
}
