use anyhow::{Result, bail};
use harness_vivo::{
    contexto::{self, Politica},
    memoria::{Buscador, Codificador},
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
};
use std::sync::Arc;
use tempfile::TempDir;

struct Escenario {
    _dir: TempDir,
    db: Almacen,
    sesion: String,
}

impl Escenario {
    fn nuevo() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, false, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        Ok(Self {
            _dir: dir,
            db,
            sesion,
        })
    }

    fn evento(&self, s: &str) -> Result<i64> {
        self.db
            .encolar(&self.sesion, s, 2, 0, ahora(), ahora() + 600)?;
        Ok(self.db.historial(&self.sesion, None, 1)?[0].id)
    }

    fn sql(&self) -> Result<rusqlite::Connection> {
        let db = rusqlite::Connection::open(self._dir.path().join("estado.sqlite"))?;
        db.pragma_update(None, "foreign_keys", "ON")?;
        Ok(db)
    }
}

struct CodificadorPrueba {
    fallar_consulta: bool,
}

impl Codificador for CodificadorPrueba {
    fn identidad(&self) -> &str {
        "fixture-v1"
    }

    fn codificar(&self, textos: &[&str], consulta: bool) -> Result<Vec<Vec<f32>>> {
        if consulta && self.fallar_consulta {
            bail!("fallo simulado");
        }
        Ok(textos
            .iter()
            .map(|s| {
                let mut v = vec![0.0; 8];
                v[if s.contains("parada ferroviaria") || s.contains("viaje demorado") {
                    0
                } else {
                    1
                }] = 1.0;
                v
            })
            .collect())
    }
}

#[test]
fn un_pasaje_profundo_entra_en_el_prompt_acotado_y_sobrevive_al_reinicio() -> Result<()> {
    let mut e = Escenario::nuevo()?;
    let reciente = e.evento(&format!(
        "{} parada ferroviaria: clave RUTA-319.",
        "historial ".repeat(320)
    ))?;
    for i in 0..18 {
        e.evento(&format!(
            "Resumen de catálogo {i} {}",
            "inventario ".repeat(90)
        ))?;
    }
    let b = Buscador::nuevo(
        Arc::new(CodificadorPrueba {
            fallar_consulta: false,
        }),
        0.8,
    )?;
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 19);
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 0);
    drop(e.db);
    e.db = Almacen::abrir(&e._dir.path().join("estado.sqlite"))?;
    assert!(
        Buscador::default()
            .buscar(&e.db, &e.sesion, "viaje demorado", None, 8)?
            .hallazgos
            .is_empty()
    );
    let archivo = b.buscar(&e.db, &e.sesion, "viaje demorado", None, 8)?;
    assert_eq!(archivo.modo, "hibrido");
    assert_eq!(archivo.hallazgos[0].id, reciente);
    assert!(archivo.hallazgos[0].texto.contains("RUTA-319"));
    let t = e.db.encolar(
        &e.sesion,
        "Recupera el viaje demorado",
        4,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let ctx = contexto::preparar(&e.db, &Politica::nueva(None, 100)?.con_memoria(b), &t)?;
    assert!(ctx.prompt.contains("RUTA-319"));
    assert!(ctx.bytes <= 8192);
    assert!(ctx.ids_contexto.contains(&reciente));
    Ok(())
}

#[test]
fn vectores_estan_acotados_por_linaje_y_conservan_respaldo_lexico() -> Result<()> {
    let e = Escenario::nuevo()?;
    let original = e.evento("parada ferroviaria CLAVE-ANTIGUA")?;
    e.db.derivar("raiz", "hija", true, false)?;
    let hija = e.db.crear_sesion("hija", Some(&e.sesion))?;
    let nuevo = e.evento("parada ferroviaria CLAVE-FUTURA")?;
    let aparte = e.db.crear_sesion("hija", None)?;
    e.db.encolar(
        &aparte.id,
        "parada ferroviaria CLAVE-AJENA",
        2,
        0,
        ahora(),
        ahora() + 600,
    )?;
    let b = Buscador::nuevo(
        Arc::new(CodificadorPrueba {
            fallar_consulta: false,
        }),
        0.8,
    )?;
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 2);
    assert_eq!(b.indexar(&e.db, &aparte.id, 32)?, 1);
    let archivo = b.buscar(&e.db, &hija.id, "viaje demorado", None, 8)?;
    let ids = archivo.hallazgos.iter().map(|h| h.id).collect::<Vec<_>>();
    assert_eq!(ids, vec![original]);
    assert!(!ids.contains(&nuevo));
    let sql = e.sql()?;
    sql.execute("DELETE FROM memoria_compacta", [])?;
    let legado = b.buscar(&e.db, &hija.id, "viaje demorado", None, 8)?;
    assert_eq!(legado.indice.as_ref().unwrap().pendientes, 1);
    assert_eq!(legado.hallazgos[0].id, original);
    assert_eq!(b.compactar_pendientes(&e.db, &hija.id, 32)?, 1);
    assert_eq!(b.compactar_pendientes(&e.db, &hija.id, 32)?, 0);
    let pendientes: usize =
        sql.query_row("SELECT count(*) FROM memoria_pendiente", [], |r| r.get(0))?;
    assert_eq!(pendientes, 2, "la migración respeta el linaje congelado");
    let b = Buscador::nuevo(
        Arc::new(CodificadorPrueba {
            fallar_consulta: true,
        }),
        0.8,
    )?;
    let r = b.buscar(&e.db, &hija.id, "ferroviaria", None, 8)?;
    assert_eq!(r.modo, "lexico");
    assert!(r.respaldo.is_some());
    assert_eq!(
        r.hallazgos.iter().map(|h| h.id).collect::<Vec<_>>(),
        vec![original]
    );
    Ok(())
}

#[test]
fn compactar_los_pasajes_preserva_empates_exactos_tras_migrar() -> Result<()> {
    let mut e = Escenario::nuevo()?;
    let antiguo = e.evento("parada ferroviaria PRIMER-REGISTRO")?;
    let mut ids = Vec::new();
    for i in 0..42 {
        ids.push(e.evento(&format!(
            "parada ferroviaria REGISTRO-{i} {} parada ferroviaria TAMBIEN-EMPATA",
            "borde ".repeat(180)
        ))?);
    }
    let b = Buscador::nuevo(
        Arc::new(CodificadorPrueba {
            fallar_consulta: false,
        }),
        0.8,
    )?;
    assert_eq!(b.indexar(&e.db, &e.sesion, 2)?, 2);
    let antiguos_y_recientes = b.buscar(&e.db, &e.sesion, "viaje demorado", None, 32)?;
    assert_eq!(
        antiguos_y_recientes
            .hallazgos
            .iter()
            .map(|h| h.id)
            .collect::<Vec<_>>(),
        vec![ids[41], antiguo],
    );
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 32);
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 9);

    // Reproduce la estructura de v8 y deja que el arranque ejecute la migración real.
    let sql = e.sql()?;
    sql.execute_batch(
        "DROP TRIGGER memoria_vector_actualizado;
         DROP TRIGGER memoria_compacta_retirada;
         DROP TRIGGER memoria_vector_compactado;
         DROP TRIGGER memoria_vector_pendiente;
         DROP TABLE memoria_compacta;
         DROP TABLE memoria_pendiente;
         PRAGMA user_version=8;",
    )?;
    drop(sql);
    drop(e.db);
    e.db = Almacen::abrir(&e._dir.path().join("estado.sqlite"))?;
    let previo = b.buscar(&e.db, &e.sesion, "viaje demorado", None, 32)?;
    assert_eq!(previo.indice.as_ref().unwrap().pendientes, 85);
    assert_eq!(
        previo.hallazgos.iter().map(|h| h.id).collect::<Vec<_>>(),
        ids.into_iter().rev().take(32).collect::<Vec<_>>(),
    );
    assert!(
        previo
            .hallazgos
            .iter()
            .all(|h| h.texto.starts_with("parada ferroviaria REGISTRO-"))
    );
    assert_eq!(b.compactar_pendientes(&e.db, &e.sesion, 64)?, 64);
    let durante = b.buscar(&e.db, &e.sesion, "viaje demorado", None, 32)?;
    assert_eq!(durante.indice.as_ref().unwrap().pendientes, 21);
    assert_eq!(b.compactar_pendientes(&e.db, &e.sesion, 64)?, 21);
    let despues = b.buscar(&e.db, &e.sesion, "viaje demorado", None, 32)?;
    assert_eq!(despues.indice.as_ref().unwrap().compactos, 85);
    for fase in [durante, despues] {
        assert_eq!(
            serde_json::to_value(&previo.hallazgos)?,
            serde_json::to_value(&fase.hallazgos)?
        );
    }
    Ok(())
}

#[test]
fn el_hito_precede_a_recursos_extensos_en_un_contexto_de_ocho_kib() -> Result<()> {
    let mut e = Escenario::nuevo()?;
    e.db.derivar("raiz", "hija", true, false)?;
    e.sesion = e.db.crear_sesion("hija", Some(&e.sesion))?.id;
    for i in 0..20 {
        e.db.recurso(
            "hija",
            "memoria",
            &format!("nota-{i}"),
            Some(&"datos secundarios ".repeat(350)),
            "Detalle",
        )?;
    }
    let objetivo = format!("{} FIN-OBJETIVO", "objetivo ".repeat(450));
    let t =
        e.db.encolar(&e.sesion, &objetivo, 4, 0, ahora(), ahora() + 600)?;
    let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
    e.db.completar(&reserva, "hito", "REANUDAR-EN-PRUEBA-A17", false, 0)?;
    let ctx = contexto::preparar(&e.db, &Politica::nueva(None, 100)?, &e.db.tarea(&t.id)?)?;
    assert!(ctx.bytes <= 8192);
    assert!(ctx.prompt.contains("FIN-OBJETIVO"));
    let hito = ctx.prompt.find("REANUDAR-EN-PRUEBA-A17").unwrap();
    assert!(hito < ctx.prompt.find("Herramientas").unwrap());
    Ok(())
}

#[test]
fn las_consultas_de_archivo_no_reindexan_sus_propios_resultados() -> Result<()> {
    let mut e = Escenario::nuevo()?;
    let fuente = e.evento("parada ferroviaria CLAVE-ORIGINAL")?;
    for nombre in ["buscar_memoria", "leer_evento"] {
        let reserva = e.db.reclamar(ahora(), 10)?.unwrap();
        let salida =
            serde_json::json!({"nombre":nombre,"salida":"parada ferroviaria CLAVE-ORIGINAL"});
        e.db.completar(&reserva, "herramienta", &salida.to_string(), false, 0)?;
    }
    let b = Buscador::nuevo(
        Arc::new(CodificadorPrueba {
            fallar_consulta: false,
        }),
        0.8,
    )?;
    assert_eq!(b.indexar(&e.db, &e.sesion, 32)?, 1);
    let buscar_ids = |b: &Buscador, consulta| -> Result<Vec<i64>> {
        Ok(b.buscar(&e.db, &e.sesion, consulta, None, 8)?
            .hallazgos
            .into_iter()
            .map(|h| h.id)
            .collect())
    };
    assert_eq!(
        buscar_ids(&Buscador::default(), "CLAVE-ORIGINAL")?,
        vec![fuente]
    );
    assert_eq!(buscar_ids(&b, "viaje demorado")?, vec![fuente]);
    assert_eq!(e.db.historial(&e.sesion, None, 8)?.len(), 3);
    Ok(())
}

/// Comparación pequeña de recuperación. Todos los documentos y consultas son sintéticos.
#[cfg(feature = "memoria-onnx")]
#[test]
#[ignore = "requiere HARNESS_VIVO_MEMORIA_ONNX"]
fn mide_memoria_e5_en_espanol() -> Result<()> {
    use std::{env, path::PathBuf, time::Instant};
    let e = Escenario::nuevo()?;
    let temas = [
        (
            "La compilación se suspendió porque venció el certificado TLS del servidor.",
            "¿Qué interrumpió la construcción? ¿Perdió vigencia la credencial de seguridad?",
        ),
        (
            "Los gastos del encuentro se reembolsan depositando al titular la mitad del abono.",
            "¿Cómo devuelven el dinero que adelanté para la reunión?",
        ),
        (
            "La humedad desajustó el engranaje y trabó el descenso de la plataforma.",
            "¿Qué impidió bajar el ascensor? Al mecanismo le entró agua.",
        ),
        (
            "El taller se trasladó del martes por la tarde al jueves al amanecer.",
            "¿En qué momento quedó el seminario que cambiaron de jornada?",
        ),
        (
            "Se dividirá el terreno en parcelas para sembrar albahaca y orégano.",
            "¿Para qué secciones separaron el jardín de hierbas aromáticas?",
        ),
        (
            "El arrendador autoriza subarrendar el galpón siempre que se le notifique por escrito.",
            "¿Se puede alquilar a un tercero el almacén y avisar mediante una carta?",
        ),
        (
            "Se extravió el cargador del portátil durante el viaje de regreso en el tren nocturno.",
            "¿Dónde perdió la fuente de alimentación de la computadora?",
        ),
        (
            "Para abrir la bodega exterior se usa el código BRISA-403 junto al candado rojo.",
            "¿Cuál fue el código BRISA-403 anotado para abrir la bodega?",
        ),
        (
            "La señal de los sensores inalámbricos se degrada cuando el microondas está encendido.",
            "¿Qué electrodoméstico provoca interferencias en la red de medición?",
        ),
        (
            "Registro VENTANA-14. Se aprobó aplazar el cierre administrativo.",
            "¿Qué se aprobó en VENTANA-14?",
        ),
        (
            "Para mover la instancia de datos conviene reiniciar las reservas transaccionales.",
            "¿Qué hay que restablecer al migrar la base de información?",
        ),
        (
            "En el depósito no se permite almacenar pintura inflamable junto a las baterías.",
            "¿Qué sustancias combustibles deben mantenerse lejos de los acumuladores eléctricos?",
        ),
    ];
    let ids = temas
        .iter()
        .map(|(doc, _)| e.evento(doc))
        .collect::<Result<Vec<_>>>()?;
    let distractores = [
        "El informe enumera inventario de equipamiento en la sucursal y describe su embalaje.",
        "Las especies de la costa utilizan el viento para migrar al norte cada temporada.",
        "La cafetería recibió paquetes para el encuentro semanal de administración.",
        "Se revisó el presupuesto de seguridad con el equipo responsable de la construcción.",
        "El estudio histórico describe el cultivo de uvas en terraplenes y jardines.",
        "La caja contiene tornillos, bandejas de clasificación y accesorios de oficina.",
        "El ensayo compara latencia del televisor frente al televisor conectado por cable.",
        "Las mejoras pendientes se comentaron con el responsable del turno de la tarde.",
    ];
    for i in 0..512 {
        e.evento(&format!(
            "Bitácora rutinaria {:04}. {}",
            i,
            distractores[i % distractores.len()]
        ))?;
    }
    let ruta = PathBuf::from(
        env::var_os("HARNESS_VIVO_MEMORIA_ONNX").expect("configura el paquete ONNX E5"),
    );
    let sem = Buscador::abrir(Some(&ruta), 0.79)?;
    let lexico = Buscador::default();
    let inicio = Instant::now();
    let mut indexados = 0;
    loop {
        let n = sem.indexar(&e.db, &e.sesion, 16)?;
        if n == 0 {
            break;
        }
        indexados += n;
    }
    let index_ms = inicio.elapsed().as_millis();
    assert_eq!(indexados, temas.len() + 512);
    let instante = Instant::now();
    let mut top = [0; 4];
    for ((_, pregunta), id) in temas.iter().zip(ids) {
        let l = lexico.buscar(&e.db, &e.sesion, pregunta, None, 5)?;
        let h = sem.buscar(&e.db, &e.sesion, pregunta, None, 5)?;
        let r1 = l.hallazgos.iter().position(|h| h.id == id);
        let r2 = h.hallazgos.iter().position(|h| h.id == id);
        assert_eq!(h.modo, "hibrido", "{:?}", h.respaldo);
        top[0] += usize::from(r1 == Some(0));
        top[1] += usize::from(r2 == Some(0));
        top[2] += usize::from(r1.is_some());
        top[3] += usize::from(r2.is_some());
        println!(
            "#{id} rango lexico={r1:?} hibrido={r2:?} coseno={:?}",
            h.hallazgos
                .iter()
                .find(|h| h.id == id)
                .and_then(|h| h.similitud)
        );
    }
    let fuera = sem.buscar(
        &e.db,
        &e.sesion,
        "¿De qué color era la medusa de porcelana?",
        None,
        5,
    )?;
    println!(
        "eventos={indexados} indexado_ms={index_ms} consulta_ms_media={} top1 lexico={} hibrido={} top5 lexico={} hibrido={} ausente={}",
        instante.elapsed().as_millis() / (temas.len() as u128 + 1),
        top[0],
        top[1],
        top[2],
        top[3],
        fuera.hallazgos.len()
    );
    assert!(
        top[3] > top[2],
        "la búsqueda híbrida debe recuperar casos adicionales"
    );
    Ok(())
}

#[cfg(feature = "memoria-onnx")]
#[test]
#[ignore = "banco de 100000 pasajes; requiere HARNESS_VIVO_MEMORIA_ONNX"]
fn mide_indice_compacto_con_cien_mil_pasajes() -> Result<()> {
    use std::{env, path::PathBuf, time::Instant};

    const TOTAL: usize = 100_000;
    let e = Escenario::nuevo()?;
    let casos = [
        (
            "La compilación se suspendió porque venció el certificado TLS del servidor.",
            "¿Qué interrumpió la construcción? ¿Perdió vigencia la credencial de seguridad?",
        ),
        (
            "La humedad desajustó el engranaje y trabó el descenso de la plataforma.",
            "¿Qué impidió bajar el ascensor? Al mecanismo le entró agua.",
        ),
        (
            "El arrendador autoriza subarrendar el galpón siempre que se le notifique por escrito.",
            "¿Se puede alquilar a un tercero el almacén y avisar mediante una carta?",
        ),
        (
            "Se extravió el cargador del portátil durante el viaje de regreso en el tren nocturno.",
            "¿Dónde perdió la fuente de alimentación de la computadora?",
        ),
        (
            "Para abrir la bodega exterior se usa el código BRISA-403 junto al candado rojo.",
            "¿Cuál fue el código BRISA-403 anotado para abrir la bodega?",
        ),
        (
            "La señal de los sensores inalámbricos se degrada cuando el microondas está encendido.",
            "¿Qué electrodoméstico provoca interferencias en la red de medición?",
        ),
    ];
    let distraccion = [
        "Se catalogaron telas de algodón para reparar uniformes.",
        "Un biólogo marcó migraciones de aves con etiquetas.",
        "La cafetera usa filtros de papel de tamaño estándar.",
        "En la reunión se repartieron lápices y cuadernos.",
        "La batucada ensaya ritmos tradicionales cada semana.",
        "La exposición reúne esculturas de madera tallada.",
        "Las constelaciones se estudian con mapas del cielo nocturno.",
        "El huerto tiene cítricos, zanahorias y plantas trepadoras.",
        "El equipo visitante ganó el torneo amistoso de voleibol.",
        "Los músicos practicaron nuevas partituras para la orquesta.",
        "A la ruta costera le falta una señal de advertencia.",
        "La receta combina harina, manzana y una pizca de sal.",
        "Los peces forman cardúmenes para reducir el riesgo de depredación.",
        "El telar teje una manta gruesa de lana cruda.",
        "El club de ajedrez prepara un campeonato de partidas rápidas.",
        "Se organizaron cajas de accesorios de papelería en los estantes.",
    ];
    let ids = casos
        .iter()
        .map(|(doc, _)| e.evento(doc))
        .collect::<Result<Vec<_>>>()?;
    let ids_distraccion = distraccion
        .iter()
        .map(|doc| e.evento(doc))
        .collect::<Result<Vec<_>>>()?;
    let ruta = PathBuf::from(
        env::var_os("HARNESS_VIVO_MEMORIA_ONNX").expect("configura el paquete ONNX E5"),
    );
    let b = Buscador::abrir(Some(&ruta), 0.79)?;
    assert_eq!(
        b.indexar(&e.db, &e.sesion, 32)?,
        casos.len() + distraccion.len()
    );
    let mut sql = e.sql()?;
    let (tarea, modelo): (String, String) = sql.query_row(
        "SELECT e.tarea,m.modelo FROM eventos e JOIN memoria_vectores m ON m.evento=e.id LIMIT 1",
        [],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    let fondo = ids_distraccion
        .iter()
        .map(|id| {
            sql.query_row(
                "SELECT vector FROM memoria_vectores WHERE evento=?1",
                [id],
                |r| r.get::<_, Vec<u8>>(0),
            )
        })
        .collect::<rusqlite::Result<Vec<_>>>()?;
    {
        let tx = sql.transaction()?;
        tx.execute("DELETE FROM memoria_compacta", [])?;
        {
            let mut insertar = tx.prepare(
                "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha)
                 VALUES (?1,?2,'respuesta',?3,?4) RETURNING id",
            )?;
            let mut vector = tx.prepare(
                "INSERT INTO memoria_vectores(evento,modelo,comienzo,fin,vector)
                 VALUES (?1,?2,0,?3,?4)",
            )?;
            let fecha = ahora();
            for i in (casos.len() + distraccion.len())..TOTAL {
                let clase = i % fondo.len();
                let id: i64 = insertar.query_row(
                    rusqlite::params![e.sesion, tarea, distraccion[clase], fecha],
                    |r| r.get(0),
                )?;
                vector.execute(rusqlite::params![
                    id,
                    modelo,
                    distraccion[clase].len(),
                    fondo[clase]
                ])?;
            }
        }
        tx.commit()?;
    }
    let medir = |fase: &str| -> Result<_> {
        let mut resultados = Vec::new();
        let mut tiempos = Vec::new();
        let mut aciertos = 0;
        let mut max_exactos = 0;
        for ronda in 0..3 {
            for ((_, consulta), id) in casos.iter().zip(&ids) {
                let inicio = Instant::now();
                let resultado = b.buscar(&e.db, &e.sesion, consulta, None, 5)?;
                tiempos.push(inicio.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(resultado.modo, "hibrido");
                let indice = resultado.indice.unwrap();
                assert_eq!(indice.compactos + indice.pendientes, TOTAL);
                max_exactos = max_exactos.max(indice.exactos);
                if ronda == 0 {
                    aciertos += usize::from(resultado.hallazgos.iter().any(|h| h.id == *id));
                }
                resultados.push(serde_json::to_value(resultado.hallazgos)?);
            }
        }
        tiempos.sort_unstable_by(f64::total_cmp);
        println!(
            "{fase} pasajes={TOTAL} pruebas={} top5={aciertos}/{} mediana_ms={:.2} p95_ms={:.2} max_exactos={max_exactos}",
            tiempos.len(),
            casos.len(),
            tiempos[tiempos.len() / 2],
            tiempos[(tiempos.len() * 95).div_ceil(100) - 1],
        );
        assert!(aciertos >= 4);
        Ok(resultados)
    };
    let previo = medir("legado")?;
    let inicio = Instant::now();
    let mut procesados = 0;
    loop {
        let n = b.compactar_pendientes(&e.db, &e.sesion, 256)?;
        procesados += n;
        if n == 0 {
            break;
        }
    }
    assert_eq!(procesados, TOTAL);
    println!("compactacion_s={:.2}", inicio.elapsed().as_secs_f64());
    let siguiente = medir("compacto")?;
    assert_eq!(
        previo, siguiente,
        "se conservan puntajes y desempates exactos"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Pruebas Fase B: Agentic RAG en dos etapas, Reranker ONNX ocioso y degradación
// ---------------------------------------------------------------------------

#[test]
fn fase_b_reranking_dos_etapas_promueve_relevantes_sobre_ruido_de_recall() -> Result<()> {
    use harness_vivo::memoria::{
        CandidatoPasaje, FiltroFuente, Reranker, RerankerIdentidad, RerankerLexico, TipoFuente,
        registrar_pasaje_conocimiento, reranquear,
    };

    // Mock OOP determinista que premia explícitamente pasajes con palabra clave de destino.
    struct RerankerMock;
    impl Reranker for RerankerMock {
        fn nombre(&self) -> &'static str {
            "mock_determinista"
        }
        fn puntuar(&self, _consulta: &str, candidatos: &[CandidatoPasaje]) -> Result<Vec<f32>> {
            Ok(candidatos
                .iter()
                .map(|c| {
                    if c.texto.contains("OBJETIVO_EXACTO") {
                        0.98
                    } else if c.texto.contains("RELEVANTE") {
                        0.82
                    } else {
                        0.05
                    }
                })
                .collect())
        }
    }

    // 1. Recall inicial pone 5 pasajes de ruido con puntaje_recall más alto arriba.
    let mut candidatos = Vec::new();
    for i in 1..=5 {
        candidatos.push(CandidatoPasaje::nuevo(
            format!("ruido_{i}.pdf"),
            format!("p{i}"),
            TipoFuente::Pdf,
            format!("Acta administrativa genérica número {i} sin información técnica."),
            0.99 - i as f32 * 0.01,
        ));
    }
    candidatos.push(CandidatoPasaje::nuevo(
        "arquitectura_wal.pdf",
        "p12",
        TipoFuente::Pdf,
        "OBJETIVO_EXACTO: SQLite WAL evita bloqueos de lectura durante escrituras concurrentes.",
        0.22,
    ));
    candidatos.push(CandidatoPasaje::nuevo(
        "seguridad_tokens.pdf",
        "p4",
        TipoFuente::Pdf,
        "RELEVANTE: Los tokens de 256 bits en archivos 0600 se comparan en tiempo constante.",
        0.20,
    ));
    candidatos.push(CandidatoPasaje::nuevo(
        "cache_kv.pdf",
        "p7",
        TipoFuente::Pdf,
        "RELEVANTE: Preservar el prefijo del sistema mantiene intacta la caché KV en inferencia.",
        0.18,
    ));

    // Identidad conserva el ruido arriba (no-op).
    let sin_rerank = reranquear(
        &RerankerIdentidad,
        "SQLite WAL concurrencia",
        candidatos.clone(),
        5,
    )?;
    assert_eq!(sin_rerank[0].candidato.doc_id, "ruido_1.pdf");

    // Mock OOP reordena el top-5 subiendo los 3 relevantes por encima del ruido.
    let con_mock = reranquear(
        &RerankerMock,
        "SQLite WAL concurrencia",
        candidatos.clone(),
        5,
    )?;
    assert_eq!(con_mock.len(), 5);
    assert_eq!(con_mock[0].candidato.doc_id, "arquitectura_wal.pdf");
    assert_eq!(con_mock[1].candidato.doc_id, "seguridad_tokens.pdf");
    assert_eq!(con_mock[2].candidato.doc_id, "cache_kv.pdf");

    // RerankerLexico offline también promueve el documento WAL al #1 sin modelo externo.
    let con_lexico = reranquear(
        &RerankerLexico,
        "SQLite WAL bloqueos lectura escrituras concurrentes",
        candidatos,
        5,
    )?;
    assert_eq!(con_lexico[0].candidato.doc_id, "arquitectura_wal.pdf");

    // 2. Pipeline completo sobre Almacen SQLite (Etapa 1 FTS5 + Etapa 2 Reranker + filtro PDF).
    let e = Escenario::nuevo()?;
    let t = e.db.encolar(
        &e.sesion,
        "Ingesta de fuentes",
        4,
        0,
        ahora(),
        ahora() + 600,
    )?;
    registrar_pasaje_conocimiento(
        &e.db,
        &e.sesion,
        &t.id,
        &CandidatoPasaje::nuevo(
            "ruido_nota.md",
            "c1",
            TipoFuente::Nota,
            "SQLite notas varias de compras",
            0.9,
        ),
    )?;
    registrar_pasaje_conocimiento(
        &e.db,
        &e.sesion,
        &t.id,
        &CandidatoPasaje::nuevo(
            "manual_wal.pdf",
            "p9",
            TipoFuente::Pdf,
            "En modo WAL SQLite habilita lecturas concurrentes y checkpoints atómicos.",
            0.4,
        ),
    )?;
    let b = Buscador::default();
    let res_pdf = b.buscar_y_reranquear(
        &e.db,
        &e.sesion,
        "SQLite WAL checkpoints atómicos",
        FiltroFuente::Pdf,
        5,
        &RerankerLexico,
    )?;
    assert_eq!(res_pdf.len(), 1);
    assert_eq!(res_pdf[0].candidato.id_cita, "manual_wal.pdf#p9");
    Ok(())
}

#[test]
fn fase_b_reranker_onnx_carga_ociosa_y_degrada_sin_modelo_local() -> Result<()> {
    use harness_vivo::memoria::{CandidatoPasaje, RerankerOnnx, TipoFuente, reranquear};
    use std::path::PathBuf;

    // Sin ruta configurada: construcción inmediata, ociosa y sin tocar red/disco.
    let sin_ruta = RerankerOnnx::nuevo(None);
    assert!(!sin_ruta.inicializado());
    assert!(!sin_ruta.onnx_activo());

    // Con ruta inexistente: tampoco falla al construir.
    let ruta_ausente = RerankerOnnx::nuevo(Some(PathBuf::from("modelos/inexistente/reranker")));
    assert!(!ruta_ausente.inicializado());

    let cands = vec![
        CandidatoPasaje::nuevo(
            "otro.pdf",
            "p1",
            TipoFuente::Pdf,
            "Texto sin relación con la consulta solicitada.",
            0.95,
        ),
        CandidatoPasaje::nuevo(
            "exacto.pdf",
            "p6",
            TipoFuente::Pdf,
            "El cross-encoder cuantizado INT8 reordena top-50 pasajes a top-5.",
            0.15,
        ),
    ];

    let r1 = reranquear(
        &sin_ruta,
        "cross-encoder cuantizado INT8 top-50",
        cands.clone(),
        2,
    )?;
    assert!(sin_ruta.inicializado());
    assert!(!sin_ruta.onnx_activo());
    assert!(sin_ruta.motivo_respaldo().is_some());
    assert_eq!(r1[0].candidato.doc_id, "exacto.pdf");

    let r2 = reranquear(
        &ruta_ausente,
        "cross-encoder cuantizado INT8 top-50",
        cands,
        2,
    )?;
    assert!(ruta_ausente.inicializado());
    assert!(!ruta_ausente.onnx_activo());
    assert_eq!(r2[0].candidato.doc_id, "exacto.pdf");
    Ok(())
}
