//! Auditoría de bugs silenciosos («pasados como verde»), bitácora JSONL rotada y diagnóstico en vivo.
//!
//! Detecta comandos que terminan con código 0 pero esconden fallas reales (0 pruebas ejecutadas,
//! todas omitidas, sanitizers/crashes/excepciones sin capturar, pipes que enmascaran errores o
//! degradaciones silenciosas), los persiste en SQLite (`anomalia_silenciosa`) y en una bitácora
//! rotada (`diagnostico.jsonl`, tope 5 MiB) y los expone por CLI (`harness-vivo diagnostico`) y HTTP
//! (`GET /api/diagnostico`).

use crate::{
    oop::{adaptador_regimen::EstadoAdaptador, adaptador_regimen_v2::AdaptadorV2},
    persistencia::{Almacen, EstadisticasMantenimiento},
    tipos::{ahora, cortar},
};
use anyhow::Result;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

/// Tamaño máximo de `diagnostico.jsonl` antes de rotar a `diagnostico.jsonl.1` (5 MiB).
const MAX_BITACORA_BYTES: u64 = 5 * 1024 * 1024;
/// Tipo de evento persistido en SQLite.
pub const EVENTO_ANOMALIA: &str = "anomalia_silenciosa";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AnomaliaSilenciosa {
    pub clase: &'static str,
    pub gravedad: &'static str,
    pub evidencia: String,
    pub bloquea_verde: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ResumenAdaptadorJepa {
    pub modelo: String,
    pub evidencia: f64,
    pub peso: f64,
    pub tareas: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ResumenJepaVivo {
    pub senales_total: i64,
    pub por_regimen: BTreeMap<String, i64>,
    pub intervenciones_frena: i64,
    pub intervenciones_atencion: i64,
    pub adaptadores: Vec<ResumenAdaptadorJepa>,
    /// Con `atencion_con_control`: por modelo y aviso, cómo salió dándolo y guardándolo (conteos con olvido).
    pub efecto_avisos: Vec<crate::oop::efecto_jepa::EfectoAvisos>,
    /// Con `mundo_con_control`: por modelo y aviso de `mundo_jepa`, cómo salió mostrándolo y guardándolo.
    pub efecto_mundo: Vec<crate::oop::efecto_mundo::EfectoMundo>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ResumenMemoria {
    pub vectores_f32: i64,
    pub vectores_compactos_i8: i64,
    pub pendientes_indexar: i64,
    pub lecciones_activas: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InformeDiagnostico {
    pub fecha: i64,
    pub rss_kb: Option<u64>,
    pub bitacora_bytes: u64,
    pub sqlite: EstadisticasMantenimiento,
    pub tareas_por_estado: BTreeMap<String, i64>,
    pub anomalias_por_clase: BTreeMap<String, i64>,
    pub anomalias_recientes: Vec<Value>,
    pub fallos_recientes: Vec<Value>,
    pub jepa: ResumenJepaVivo,
    pub memoria: ResumenMemoria,
}

/// Clase de un «0 passed» que no se puede juzgar porque la salida está recortada.
pub const PRUEBAS_SIN_VER: &str = "pruebas_sin_ver";
/// Lo que se le dice al modelo en ese caso.
pub const NOTA_PRUEBAS_SIN_VER: &str = "Ese «0 passed» es de una sola parte: `cargo test` corre varios binarios y \
     al final los ejemplos de la documentación, y tu `tail`/`head` dejó fuera el resto. No sé si las pruebas pasaron. \
     Para verlas todas: `cargo test 2>&1 | grep -E 'test result|FAILED|panicked|error'`.";

/// Audita un comando `bash` que salió con código 0 buscando bugs silenciosos pasados por verde.
pub fn auditar_verde_silencioso(comando: &str, salida: &str) -> Vec<AnomaliaSilenciosa> {
    let texto = crate::trabajador::sin_notas(salida);
    let mut halladas = Vec::new();
    let es_comp = crate::contexto::es_comprobacion_pub(comando);
    let es_prueba = es_comp && es_ejecutor_pruebas(comando);

    // 1) Sanitizers, crashes o excepciones no capturadas en salida con exit 0.
    let ignora_panic = texto.contains("test result: ok") || texto.contains("failed printing to ");
    if let Some(linea) = texto.lines().map(str::trim).find(|l| {
        l.contains("AddressSanitizer:")
            || l.contains("UndefinedBehaviorSanitizer:")
            || l.contains("LeakSanitizer:")
            || l.contains("ThreadSanitizer:")
            || l.contains("Segmentation fault")
            || l.contains("Aborted (core dumped)")
            || l.starts_with("Exception ignored in:")
            || l.contains("UnhandledPromiseRejection")
            || l.starts_with("AssertionError:")
            || (!ignora_panic && (l.starts_with("panic: ") || l.contains("fatal error: runtime:")))
    }) {
        halladas.push(AnomaliaSilenciosa {
            clase: "excepcion_en_salida_cero",
            gravedad: "alta",
            evidencia: cortar(linea, 180).to_owned(),
            bloquea_verde: true,
        });
    }

    // 2) Ejecutor de pruebas que salió 0 sin ejecutar ninguna prueba real (`0 passed`, `Ran 0 tests`, etc.)
    //    o con TODAS las pruebas omitidas/ignoradas.
    if es_prueba && !comando.contains("--no-run") && !comando.contains("--list") {
        let resumen = crate::contexto::leer_comprobacion(texto);
        let tuvo_positivas = resumen.pasan > 0 || tiene_pruebas_pasadas_en_texto(texto);
        if !tuvo_positivas {
            if let Some(linea) = linea_todas_omitidas(texto) {
                halladas.push(AnomaliaSilenciosa {
                    clase: "todas_omitidas",
                    gravedad: "alta",
                    evidencia: cortar(linea, 180).to_owned(),
                    bloquea_verde: true,
                });
            } else if let Some(linea) = linea_cero_pruebas(texto) {
                let a_medias = linea.starts_with("test result:") && cero_a_medias(comando, texto);
                halladas.push(AnomaliaSilenciosa {
                    clase: if a_medias {
                        PRUEBAS_SIN_VER
                    } else {
                        "pruebas_en_cero"
                    },
                    gravedad: if a_medias { "media" } else { "alta" },
                    evidencia: cortar(linea, 180).to_owned(),
                    bloquea_verde: !a_medias,
                });
            }
        }
    }

    // 3) Degradación silenciosa / fallback enmascarado por `exit 0` (solo observación, no bloquea).
    if halladas.is_empty()
        && let Some(linea) = texto.lines().map(str::trim).find(|l| {
            let low = l.to_ascii_lowercase();
            (low.contains("falling back to") || low.contains("fallback"))
                && (low.contains("error") || low.contains("failed") || low.contains("errno"))
        })
    {
        halladas.push(AnomaliaSilenciosa {
            clase: "fallback_silencioso",
            gravedad: "media",
            evidencia: cortar(linea, 180).to_owned(),
            bloquea_verde: false,
        });
    }

    halladas
}

fn es_ejecutor_pruebas(comando: &str) -> bool {
    // Revisa por tramo para evitar falsos positivos en `grep unittest ...` o `echo "cargo test"`.
    comando
        .split([';', '\n'])
        .flat_map(|t| t.split("&&"))
        .flat_map(|t| t.split("||"))
        .any(|tramo| {
            let low = tramo.trim().to_ascii_lowercase();
            let mut palabras = low.split_whitespace().skip_while(|w| {
                w.contains('=')
                    || matches!(
                        *w,
                        "env" | "timeout" | "time" | "uv" | "run" | "npx" | "pnpm"
                    )
            });
            let Some(primera) = palabras.next() else {
                return false;
            };
            if matches!(
                primera,
                "echo" | "printf" | "grep" | "rg" | "cat" | "ls" | "sed" | "head" | "tail"
            ) {
                return false;
            }
            low.contains("pytest")
                || low.contains("unittest")
                || low.contains("cargo test")
                || low.contains("cargo nextest")
                || low.contains("go test")
                || low.contains("node --test")
                || low.contains("vitest")
                || low.contains("jest")
                || low.contains("ctest")
        })
}

fn tiene_pruebas_pasadas_en_texto(texto: &str) -> bool {
    texto.lines().map(str::trim).any(|l| {
        // `Ran 5 tests` (unittest), `5 passed` (pytest/cargo/vitest), `ok  pkg` (go test), `pass 3` (node)
        (l.starts_with("Ran ") && !l.starts_with("Ran 0 "))
            || numero_antes(l, " passed").is_some_and(|n| n > 0)
            || l.starts_with("ok\t")
            || l.starts_with("PASS ")
    })
}

fn linea_todas_omitidas(texto: &str) -> Option<&str> {
    texto.lines().map(str::trim).find(|l| {
        let omitidas = numero_antes(l, " skipped").unwrap_or(0)
            + numero_antes(l, " ignored").unwrap_or(0)
            + numero_antes(l, " deselected").unwrap_or(0);
        omitidas > 0
            && numero_antes(l, " passed").unwrap_or(0) == 0
            && numero_antes(l, " failed").unwrap_or(0) == 0
            && (l.contains("test result: ok")
                || l.contains(" in ")
                || l.starts_with("===")
                || l.contains("deselected"))
    })
}

fn linea_cero_pruebas(texto: &str) -> Option<&str> {
    texto.lines().map(str::trim).find(|l| {
        l.starts_with("Ran 0 tests")
            || l.contains("collected 0 items")
            || l.contains("no tests ran")
            || l.contains("0 tests run")
            || l.contains("[no test files]")
            || (l.starts_with("test result: ok. 0 passed; 0 failed")
                && !texto.contains("Doc-tests"))
    })
}

/// `cargo test` corre un binario tras otro y termina con los ejemplos de la documentación, que casi siempre son 0:
/// `| tail -5` muestra solo ese cero y `| head`, el del primer binario. Del resto no dice nada.
fn cero_a_medias(comando: &str, texto: &str) -> bool {
    use crate::tuberia::canaliza_a;
    canaliza_a(comando, &["head"])
        || (canaliza_a(comando, &["tail"]) && !texto.contains("Running "))
}

fn numero_antes(linea: &str, sufijo: &str) -> Option<u32> {
    let (izq, _) = linea.split_once(sufijo)?;
    izq.rsplit(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?
        .parse::<u32>()
        .ok()
}

/// Ruta de la bitácora estructurada junto a `estado.sqlite`.
pub fn ruta_bitacora(db: &Almacen) -> PathBuf {
    db.ruta()
        .parent()
        .unwrap_or(Path::new("."))
        .join("diagnostico.jsonl")
}

/// Rota `diagnostico.jsonl` -> `diagnostico.jsonl.1` si supera `MAX_BITACORA_BYTES`.
pub fn rotar_bitacora_si_grande(ruta: &Path) -> Result<bool> {
    let tam = fs::metadata(ruta).map(|m| m.len()).unwrap_or(0);
    if tam >= MAX_BITACORA_BYTES {
        let respaldo = ruta.with_extension("jsonl.1");
        let _ = fs::rename(ruta, respaldo);
        return Ok(true);
    }
    Ok(false)
}

/// Registra una anomalía silenciosa en SQLite y en `diagnostico.jsonl` (con rotación acotada).
pub fn registrar_anomalia(
    db: &Almacen,
    sesion: &str,
    tarea: &str,
    paso: u32,
    comando: &str,
    anomalia: &AnomaliaSilenciosa,
) -> Result<()> {
    let registro = json!({
        "fecha": ahora(),
        "sesion": sesion,
        "tarea": tarea,
        "paso": paso,
        "clase": anomalia.clase,
        "gravedad": anomalia.gravedad,
        "bloquea_verde": anomalia.bloquea_verde,
        "comando": cortar(comando, 200),
        "evidencia": anomalia.evidencia,
    });
    let linea = registro.to_string();
    let _ = db.registrar_evento_tarea(sesion, tarea, EVENTO_ANOMALIA, &linea);
    let bitacora = ruta_bitacora(db);
    let _ = rotar_bitacora_si_grande(&bitacora);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&bitacora) {
        let _ = writeln!(f, "{linea}");
    }
    Ok(())
}

/// Lee `VmRSS` (en KiB) del proceso actual en Linux.
pub fn rss_actual_kb() -> Option<u64> {
    let texto = fs::read_to_string("/proc/self/status").ok()?;
    let linea = texto.lines().find(|l| l.starts_with("VmRSS:"))?;
    linea
        .split_whitespace()
        .nth(1)
        .and_then(|n| n.parse::<u64>().ok())
}

/// Recopila un diagnóstico completo sin mutar la base (apto para CLI y `GET /api/diagnostico`).
pub fn recopilar_diagnostico(db: &Almacen, ultimas: usize) -> Result<InformeDiagnostico> {
    let limite = ultimas.clamp(1, 50) as i64;
    let sqlite = estadisticas_solo_lectura(db)?;
    let bitacora_bytes = fs::metadata(ruta_bitacora(db))
        .map(|m| m.len())
        .unwrap_or(0);

    let mut tareas_por_estado = BTreeMap::new();
    {
        let mut q = db
            .db
            .prepare("SELECT estado, COUNT(*) FROM tareas GROUP BY estado")?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        for r in rows {
            let (e, n) = r?;
            tareas_por_estado.insert(e, n);
        }
    }

    let mut anomalias_por_clase = BTreeMap::new();
    {
        let mut q = db.db.prepare(
            "SELECT coalesce(json_extract(contenido,'$.clase'),'desconocida'), COUNT(*)
             FROM eventos WHERE tipo=?1 GROUP BY 1",
        )?;
        let rows = q.query_map([EVENTO_ANOMALIA], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })?;
        for r in rows {
            let (c, n) = r?;
            anomalias_por_clase.insert(c, n);
        }
    }

    let mut anomalias_recientes = Vec::new();
    {
        let mut q = db.db.prepare(
            "SELECT id, tarea, fecha, contenido FROM eventos WHERE tipo=?1 ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = q.query_map(rusqlite::params![EVENTO_ANOMALIA, limite], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for r in rows {
            let (id, tarea, fecha, contenido) = r?;
            let mut v = serde_json::from_str::<Value>(&contenido)
                .unwrap_or_else(|_| json!({"raw": contenido}));
            if let Some(obj) = v.as_object_mut() {
                obj.insert("evento_id".into(), json!(id));
                obj.entry("tarea").or_insert_with(|| json!(tarea));
                obj.entry("fecha").or_insert_with(|| json!(fecha));
            }
            anomalias_recientes.push(v);
        }
    }

    let mut fallos_recientes = Vec::new();
    {
        let mut q = db.db.prepare(
            "SELECT id, tarea, tipo, fecha, contenido FROM eventos
             WHERE tipo IN ('fallo_herramienta','error_motor','agotada')
             ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = q.query_map([limite], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?;
        for r in rows {
            let (id, tarea, tipo, fecha, contenido) = r?;
            let v = serde_json::from_str::<Value>(&contenido).unwrap_or_default();
            let detalle = v["error"]
                .as_str()
                .or_else(|| v["motivo"].as_str())
                .unwrap_or(&contenido);
            fallos_recientes.push(json!({
                "evento_id": id,
                "tarea": tarea,
                "tipo": tipo,
                "fecha": fecha,
                "nombre": v["nombre"].as_str().unwrap_or(""),
                "motivo": v["motivo"].as_str().unwrap_or(""),
                "detalle": cortar(detalle, 180),
            }));
        }
    }

    let jepa = recopilar_jepa(db)?;
    let memoria = recopilar_memoria(db)?;

    Ok(InformeDiagnostico {
        fecha: ahora(),
        rss_kb: rss_actual_kb(),
        bitacora_bytes,
        sqlite,
        tareas_por_estado,
        anomalias_por_clase,
        anomalias_recientes,
        fallos_recientes,
        jepa,
        memoria,
    })
}

fn estadisticas_solo_lectura(db: &Almacen) -> Result<EstadisticasMantenimiento> {
    let page_count: i64 = db
        .db
        .pragma_query_value(None, "page_count", |r| r.get(0))
        .unwrap_or(0);
    let freelist_count: i64 = db
        .db
        .pragma_query_value(None, "freelist_count", |r| r.get(0))
        .unwrap_or(0);
    let page_size: i64 = db
        .db
        .pragma_query_value(None, "page_size", |r| r.get(0))
        .unwrap_or(4096);
    let eventos_total: i64 = db
        .db
        .query_row("SELECT COUNT(*) FROM eventos", [], |r| r.get(0))
        .unwrap_or(0);
    let tareas_total: i64 = db
        .db
        .query_row("SELECT COUNT(*) FROM tareas", [], |r| r.get(0))
        .unwrap_or(0);
    let db_bytes = fs::metadata(db.ruta()).map(|m| m.len()).unwrap_or(0);
    let mut wal_path = db.ruta().as_os_str().to_os_string();
    wal_path.push("-wal");
    let wal_bytes = fs::metadata(PathBuf::from(wal_path))
        .map(|m| m.len())
        .unwrap_or(0);
    Ok(EstadisticasMantenimiento {
        wal_busy: 0,
        wal_log: 0,
        wal_checkpointed: 0,
        page_count,
        freelist_count,
        page_size,
        db_bytes,
        wal_bytes,
        eventos_total,
        tareas_total,
    })
}

fn recopilar_jepa(db: &Almacen) -> Result<ResumenJepaVivo> {
    let mut por_regimen = BTreeMap::new();
    let mut senales_total = 0i64;
    let mut intervenciones_frena = 0i64;
    let mut intervenciones_atencion = 0i64;
    {
        let mut q = db.db.prepare(
            "SELECT coalesce(json_extract(contenido,'$.clase'),'desconocido'),
                    COUNT(*),
                    SUM(CASE WHEN json_extract(contenido,'$.frena')=1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN json_extract(contenido,'$.atencion') IS NOT NULL THEN 1 ELSE 0 END)
             FROM eventos WHERE tipo='senal_jepa' GROUP BY 1",
        )?;
        let rows = q.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })?;
        for r in rows {
            let (clase, n, frena, atencion) = r?;
            senales_total += n;
            intervenciones_frena += frena;
            intervenciones_atencion += atencion;
            por_regimen.insert(clase, n);
        }
    }
    // Desde N39 la señal guarda solo la `propuesta`; la directiva que llegó al modelo queda en `aviso_jepa`.
    intervenciones_atencion += db.db.query_row(
        "SELECT COUNT(*) FROM eventos WHERE tipo='aviso_jepa' AND json_extract(contenido,'$.atencion') IS NOT NULL",
        [],
        |r| r.get::<_, i64>(0),
    )?;
    let mut vistos = BTreeMap::<String, ResumenAdaptadorJepa>::new();
    {
        let mut q = db.db.prepare(
            "SELECT contenido FROM eventos WHERE tipo='adaptador_jepa' ORDER BY id DESC LIMIT 64",
        )?;
        let rows = q.query_map([], |r| r.get::<_, String>(0))?;
        for r in rows {
            let c = r?;
            if let Ok(est) = serde_json::from_str::<EstadoAdaptador>(&c) {
                vistos
                    .entry(est.modelo.clone())
                    .or_insert_with(|| ResumenAdaptadorJepa {
                        modelo: est.modelo.clone(),
                        evidencia: est.evidencia,
                        peso: est.peso(),
                        tareas: est.tareas,
                    });
            }
        }
        // `jepa_adaptador_v2`: el peso es el de los dos expertos que adaptan (todo lo que no es la red sola).
        let mut q = db.db.prepare(
            "SELECT contenido FROM eventos WHERE tipo='adaptador_jepa_v2' ORDER BY id DESC LIMIT 64",
        )?;
        let rows = q.query_map([], |r| r.get::<_, String>(0))?;
        for r in rows {
            if let Ok(est) = serde_json::from_str::<AdaptadorV2>(&r?) {
                let peso = (1.0 - est.pesos()[0]).clamp(1e-9, 1.0 - 1e-9);
                let modelo = format!("{} (v2)", est.modelo);
                vistos
                    .entry(modelo.clone())
                    .or_insert_with(|| ResumenAdaptadorJepa {
                        modelo,
                        evidencia: (peso / (1.0 - peso)).ln(),
                        peso,
                        tareas: est.tareas,
                    });
            }
        }
    }
    Ok(ResumenJepaVivo {
        senales_total,
        por_regimen,
        intervenciones_frena,
        intervenciones_atencion,
        adaptadores: vistos.into_values().collect(),
        efecto_avisos: crate::oop::efecto_jepa::EfectoAvisos::todos(db)?,
        efecto_mundo: crate::oop::efecto_mundo::EfectoMundo::todos(db)?,
    })
}

fn recopilar_memoria(db: &Almacen) -> Result<ResumenMemoria> {
    let contar = |sql: &str| -> i64 { db.db.query_row(sql, [], |r| r.get(0)).unwrap_or(0) };
    Ok(ResumenMemoria {
        vectores_f32: contar("SELECT COUNT(*) FROM memoria_vectores"),
        vectores_compactos_i8: contar("SELECT COUNT(*) FROM memoria_compacta"),
        pendientes_indexar: contar("SELECT COUNT(*) FROM memoria_pendiente"),
        lecciones_activas: contar("SELECT COUNT(*) FROM lecciones WHERE activa=1"),
    })
}

/// Formato legible para consola del diagnóstico de `harness-vivo`.
pub fn formatear_diagnostico_texto(inf: &InformeDiagnostico) -> String {
    let mut out = String::new();
    let rss = inf
        .rss_kb
        .map(|k| format!("{:.1} MiB", k as f64 / 1024.0))
        .unwrap_or_else(|| "?".into());
    out.push_str(&format!(
        "=== Diagnóstico harness-vivo ===\n\
         RAM proceso (VmRSS): {rss} | SQLite: {:.2} MiB (WAL: {:.2} MiB, libres: {} págs) | Bitácora: {:.1} KiB\n\
         Tareas ({}): {:?} | Eventos totales: {}\n\
         Memoria: {} vec f32 · {} compactos i8 · {} pendientes · {} lecciones activas\n\
         JEPA: {} señales ({:?}) | frena={} | atención={}\n",
        inf.sqlite.db_bytes as f64 / (1024.0 * 1024.0),
        inf.sqlite.wal_bytes as f64 / (1024.0 * 1024.0),
        inf.sqlite.freelist_count,
        inf.bitacora_bytes as f64 / 1024.0,
        inf.sqlite.tareas_total,
        inf.tareas_por_estado,
        inf.sqlite.eventos_total,
        inf.memoria.vectores_f32,
        inf.memoria.vectores_compactos_i8,
        inf.memoria.pendientes_indexar,
        inf.memoria.lecciones_activas,
        inf.jepa.senales_total,
        inf.jepa.por_regimen,
        inf.jepa.intervenciones_frena,
        inf.jepa.intervenciones_atencion,
    ));
    for a in &inf.jepa.adaptadores {
        out.push_str(&format!(
            "  - FiLM [{}]: tareas={}, peso={:.3}, evidencia={:+.3}\n",
            a.modelo, a.tareas, a.peso, a.evidencia
        ));
    }
    for e in &inf.jepa.efecto_avisos {
        let partes: Vec<String> = e
            .avisos
            .iter()
            .map(|(k, c)| {
                format!(
                    "{k} con={:.1}/{:.1} sin={:.1}/{:.1}",
                    c.con.k, c.con.n, c.sin.k, c.sin.n
                )
            })
            .collect();
        if !partes.is_empty() {
            out.push_str(&format!(
                "  - Efecto avisos JEPA [{}]: {}\n",
                e.modelo,
                partes.join(" · ")
            ));
        }
    }
    for e in &inf.jepa.efecto_mundo {
        let partes: Vec<String> = e
            .avisos
            .iter()
            .map(|(k, c)| {
                format!(
                    "{k} con={:.1}/{:.1} sin={:.1}/{:.1}",
                    c.con.k, c.con.n, c.sin.k, c.sin.n
                )
            })
            .collect();
        if !partes.is_empty() {
            out.push_str(&format!(
                "  - Efecto mundo_jepa [{}]: {}\n",
                e.modelo,
                partes.join(" · ")
            ));
        }
    }
    out.push_str(&format!(
        "Anomalías silenciosas ({}): {:?}\n",
        inf.anomalias_por_clase.values().sum::<i64>(),
        inf.anomalias_por_clase
    ));
    for a in inf.anomalias_recientes.iter().take(8) {
        out.push_str(&format!(
            "  * [{}] ({}) tarea={} paso={} | {}\n",
            a["clase"].as_str().unwrap_or("?"),
            a["gravedad"].as_str().unwrap_or("?"),
            a["tarea"].as_str().unwrap_or("?"),
            a["paso"].as_u64().unwrap_or(0),
            a["evidencia"].as_str().unwrap_or(""),
        ));
    }
    out
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn detecta_pruebas_en_cero_y_no_marca_falsos_positivos_con_pruebas_reales() {
        let a = auditar_verde_silencioso(
            "pytest -k inexistente",
            "collected 0 items\nno tests ran in 0.01s\n",
        );
        assert!(
            a.iter()
                .any(|x| x.clase == "pruebas_en_cero" && x.bloquea_verde),
            "{a:?}"
        );

        let b = auditar_verde_silencioso(
            "python3 -m unittest test_x.py",
            "Ran 0 tests in 0.000s\n\nOK\n",
        );
        assert!(
            b.iter()
                .any(|x| x.clase == "pruebas_en_cero" && x.bloquea_verde),
            "{b:?}"
        );

        let ok_cargo = auditar_verde_silencioso(
            "cargo test",
            "test result: ok. 12 passed; 0 failed; 0 ignored\n\n   Doc-tests app\n\nrunning 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored\n",
        );
        assert!(ok_cargo.is_empty(), "{ok_cargo:?}");
    }

    #[test]
    fn un_cero_con_la_salida_recortada_no_es_un_fallo() {
        // LedgerPulse 1 (Glimmer, 21-12): pasaban 5 pruebas y se le dijo que no había corrido ninguna.
        let doc = "\nrunning 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        for comando in [
            "cargo test 2>&1 | tail -5; cargo build --release 2>&1 | tail -3",
            "cargo test 2>&1 | grep 'test result' | tail -1",
            "cargo test 2>&1 | head -12",
        ] {
            let a = auditar_verde_silencioso(comando, doc);
            assert_eq!(a.len(), 1, "{comando}: {a:?}");
            assert_eq!(a[0].clase, PRUEBAS_SIN_VER);
            assert!(!a[0].bloquea_verde);
            // Tampoco cuenta como verde.
            assert_eq!(crate::contexto::leer_comprobacion(doc).pasan, 0);
        }
        // Con la salida completa, o con el encabezado del binario a la vista, el cero sí vale.
        let binario = format!("     Running unittests src/main.rs (target/debug/deps/x-1)\n{doc}");
        for (comando, salida) in [
            ("cargo test", doc),
            ("cargo test 2>&1 | grep 'test result'", doc),
            ("cargo test 2>&1 | tail -20", binario.as_str()),
        ] {
            let a = auditar_verde_silencioso(comando, salida);
            assert!(
                a.iter()
                    .any(|x| x.clase == "pruebas_en_cero" && x.bloquea_verde),
                "{comando}: {a:?}"
            );
        }
    }

    #[test]
    fn detecta_todas_omitidas_y_sanitizers_con_exit_cero() {
        let skip = auditar_verde_silencioso("pytest tests/", "=== 5 skipped in 0.12s ===");
        assert!(
            skip.iter()
                .any(|x| x.clase == "todas_omitidas" && x.bloquea_verde),
            "{skip:?}"
        );

        let asan = auditar_verde_silencioso(
            "./bin",
            "==123==ERROR: AddressSanitizer: heap-use-after-free\n",
        );
        assert!(
            asan.iter()
                .any(|x| x.clase == "excepcion_en_salida_cero" && x.bloquea_verde),
            "{asan:?}"
        );

        let benigno = auditar_verde_silencioso(
            "cargo test",
            "test divide - should panic ... ok\nthread 'divide' panicked at src/a.rs:4:5\ntest result: ok. 1 passed; 0 failed\n",
        );
        assert!(benigno.is_empty(), "{benigno:?}");
    }

    #[test]
    fn detecta_fallback_silencioso_sin_bloquear_verde() {
        let fb = auditar_verde_silencioso(
            "python3 app.py",
            "WARNING: Chromium failed with errno 2, falling back to PIL renderer\n",
        );
        assert!(
            fb.iter()
                .any(|x| x.clase == "fallback_silencioso" && !x.bloquea_verde),
            "{fb:?}"
        );
    }

    #[test]
    fn registra_y_rota_bitacora_y_recopila_diagnostico() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let proy = dir.path().join("p");
        fs::create_dir(&proy)?;
        db.crear_raiz(
            "r",
            &proy,
            crate::tipos::MotorConfig::Demo,
            8192,
            false,
            false,
        )?;
        let ses = db.crear_sesion("r", None)?.id;
        let t = db.encolar(&ses, "probar", 10, 0, ahora(), ahora() + 60)?;
        let anom = AnomaliaSilenciosa {
            clase: "pruebas_en_cero",
            gravedad: "alta",
            evidencia: "collected 0 items".into(),
            bloquea_verde: true,
        };
        registrar_anomalia(&db, &ses, &t.id, 3, "pytest -k nada", &anom)?;
        assert!(ruta_bitacora(&db).is_file());
        db.registrar_evento_tarea(
            &ses,
            &t.id,
            crate::oop::efecto_mundo::EVENTO_EFECTO,
            r#"{"modelo":"demo","avisos":{"foco":{"con":{"k":3.0,"n":4.0},"sin":{"k":1.0,"n":4.0}}}}"#,
        )?;
        let inf = recopilar_diagnostico(&db, 10)?;
        assert_eq!(inf.anomalias_por_clase.get("pruebas_en_cero"), Some(&1));
        assert_eq!(inf.anomalias_recientes.len(), 1);
        assert_eq!(inf.jepa.efecto_mundo.len(), 1);
        let txt = formatear_diagnostico_texto(&inf);
        assert!(txt.contains("pruebas_en_cero"), "{txt}");
        assert!(
            txt.contains("Efecto mundo_jepa [demo]: foco con=3.0/4.0 sin=1.0/4.0"),
            "{txt}"
        );
        Ok(())
    }
}
