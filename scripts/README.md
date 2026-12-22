# scripts/

Utilidades de apoyo (Python 3.11+). No forman parte del binario `harness-vivo`.

- **Cosecha y entrenamiento:** `cosechar_lora.py`, `armar_dataset_qwen4_v8.py`, `entrenar_qwen4_l4.py`, `colab_qwen4_l4.py`, `colab_entrenar.py`, `fusionar_lora_v3.py`, `hpd_preparar.py`.
- **Evaluación:** `experimento_100x10.py`, `eval_ab_hpd7_vs_hpd8.py`, `eval_ab_estres_duro.py`, `eval_ab_largas.py`, `eval_continua.py` (con `proyecto_continuo.py` y `proyecto_pampa/`), `banco_tibio.py`, `ab_secuencial.py`, `eval_especialista_qa.py`, `intervenciones.py`.
- **Sin GPU:** `repeticion/repetir_bucle.py` repite el bucle de lecturas grabado en Pampa con un motor falso y compara «rama» con «mundo».
- **Interpretabilidad (requiere PolyStrata con sonda):** `mapear_circuitos_qwen4.py`, `ablar_circuitos_qwen4.py`.
- **JEPA / ciclo diario:** `jepa_nucleo_entrenar.py`, `nucleo_ciclo.py`, `ciclo_diario.py`.

Varios scripts suponen PolyStrata en `127.0.0.1:8080` y un directorio de caché en `~/.cache/harness-vivo/`. Las suites A/B se ajustan por entorno (ver la tabla del [README](../README.md#evaluaciones-ab)).
