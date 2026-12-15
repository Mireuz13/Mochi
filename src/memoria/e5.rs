use super::*;
use ort::{session::Session, value::Tensor};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader},
    sync::Mutex,
};
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

pub struct E5 {
    identidad: String,
    tokenizer: Tokenizer,
    sesion: Mutex<Session>,
}

impl E5 {
    pub fn abrir(ruta: &Path) -> Result<Self> {
        let modelo = ruta.join("model.onnx");
        let tok = ruta.join("tokenizer.json");
        let mut hash = Sha256::new();
        hash.update(b"multilingual-e5-mean-512-v2\0");
        for archivo in [&modelo, &tok] {
            let mut calculo = Sha256::new();
            io::copy(&mut BufReader::new(File::open(archivo)?), &mut calculo)?;
            hash.update(calculo.finalize());
        }
        let identidad = hex::encode(hash.finalize());
        let mut tokenizer = Tokenizer::from_file(tok).map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 512,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let pad_id = tokenizer
            .token_to_id("<pad>")
            .context("el tokenizador E5 debe declarar <pad>")?;
        tokenizer.with_padding(Some(PaddingParams {
            pad_id,
            pad_token: "<pad>".into(),
            ..Default::default()
        }));
        let sesion = Session::builder()?
            .with_intra_threads(crate::contexto::hilos_onnx("HARNESS_VIVO_MEMORIA_HILOS", 2))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(modelo)?;
        Ok(Self {
            identidad,
            tokenizer,
            sesion: Mutex::new(sesion),
        })
    }
}

impl Codificador for E5 {
    fn identidad(&self) -> &str {
        &self.identidad
    }

    fn codificar(&self, textos: &[&str], consulta: bool) -> Result<Vec<Vec<f32>>> {
        ensure!(!textos.is_empty() && textos.len() <= 8, "lote E5 inválido");
        let prefijo = if consulta { "query: " } else { "passage: " };
        let textos = textos
            .iter()
            .map(|s| format!("{prefijo}{s}"))
            .collect::<Vec<_>>();
        let items = self
            .tokenizer
            .encode_batch(textos, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let forma = [items.len(), items[0].len()];
        let ids = items
            .iter()
            .flat_map(|e| e.get_ids().iter().copied().map(i64::from))
            .collect::<Vec<_>>();
        let mask = items
            .iter()
            .flat_map(|e| e.get_attention_mask().iter().copied().map(i64::from))
            .collect::<Vec<_>>();
        let mut worker = self
            .sesion
            .lock()
            .map_err(|_| anyhow::anyhow!("sesión E5 inutilizable"))?;
        let mut entradas = ort::inputs![
            "input_ids"=>Tensor::from_array((forma,ids))?,
            "attention_mask"=>Tensor::from_array((forma,mask.clone()))?
        ];
        if worker.inputs().iter().any(|i| i.name() == "token_type_ids") {
            let tipos = items
                .iter()
                .flat_map(|e| e.get_type_ids().iter().copied().map(i64::from))
                .collect::<Vec<_>>();
            entradas.push((
                "token_type_ids".into(),
                Tensor::from_array((forma, tipos))?.into(),
            ));
        }
        let outputs = worker.run(entradas)?;
        let (shape, data) = outputs
            .get("last_hidden_state")
            .context("falta last_hidden_state")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape.len() == 3
                && shape[0] == forma[0] as i64
                && shape[1] == forma[1] as i64
                && (8..=4096).contains(&shape[2]),
            "salida E5 inválida"
        );
        let dim = shape[2] as usize;
        let salida = data
            .chunks_exact(forma[1] * dim)
            .zip(mask.chunks_exact(forma[1]))
            .map(|(fila, mascara)| {
                let mut promedio = vec![0.0; dim];
                for (token, activo) in fila.chunks_exact(dim).zip(mascara) {
                    if *activo != 0 {
                        for (acum, x) in promedio.iter_mut().zip(token) {
                            *acum += *x;
                        }
                    }
                }
                // El caller normaliza L2, por lo que promedio y suma tienen el mismo coseno.
                promedio
            })
            .collect();
        Ok(salida)
    }
}
