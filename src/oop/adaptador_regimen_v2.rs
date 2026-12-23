//! Adaptador por modelo, versión 2 (interruptor experimental `jepa_adaptador_v2`, encima de `adaptacion_film`).
//!
//! La v1 ([`super::adaptador_regimen`]) aprende un sesgo por régimen con paso fijo y lo mezcla con la red. Con un
//! modelo nuevo tarda decenas de tareas en mover la clase ganadora y no corrige una red demasiado segura. La v2:
//!
//! * **Prior corregido (cambio de etiquetas).** Si un modelo se atasca más que los modelos con que se entrenó la red,
//!   la red lo subestima en todas las ventanas por igual. La corrección clásica es multiplicar por q(c)/π(c): q es
//!   cuánto ocurre cada régimen con este modelo y π cuánto lo espera la red en esas mismas ventanas. Se estiman con
//!   conteos que olvidan un 10 % por tarea (sigue al modelo si cambia) y un pseudo-conteo para no exagerar al inicio.
//!   Basta una tarea para que se note.
//! * **Temperatura y FiLM con AdaGrad amortiguado.** Un escalar τ sobre el logaritmo de la red y un sesgo lineal por
//!   régimen que depende del último paso, sin sumar encima el `prior` móvil (que ya cubre el experto anterior) y con
//!   amortiguación `ε` en el denominador de AdaGrad para que el primer gradiente chico no dispare saltos máximos.
//! * **Evidencia acotada por tarea.** Cada ventana aporta 1/6 de evidencia, con tope de 3 unidades por tarea, para que
//!   una sola corrida muy larga no borre lo aprendido en tareas previas ni vuelque de golpe los pesos de Hedge.
//! * **Frecuencia.** Cuánto ocurrió cada régimen con este modelo, sin mirar los pasos (la «climatología» de los
//!   pronósticos), con la red como prior de una ventana de evidencia. Con un modelo que casi siempre avanza sano es
//!   difícil de superar: en la base local (2026-12-22, 106 tareas) le ganaba a la mezcla sin ella por 5 %.
//! * **Mezcla de cuatro expertos** (la red, la red con el prior corregido, la red con temperatura + FiLM, y la
//!   frecuencia) con Hedge de parte fija: cada experto pesa según su pérdida logarítmica en tareas que todavía no había visto, y un 2 %
//!   vuelve al reparto parejo en cada tarea para poder cambiar de opinión. Sin datos los cuatro son la red: es la
//!   identidad.
//!
//! El estado es un evento `adaptador_jepa_v2` de la tarea de la que aprendió, aparte del de la v1, para que apagar o
//! prender el interruptor no mezcle estados. `harness-vivo jepa-repasar` compara las dos versiones en trazas reales.

use super::adaptador_regimen::{VentanaObservada, softmax};
use super::jepa::{DIM_OBSERVACION, NUM_REGIMENES, ObservacionPasoJepa};
use crate::{persistencia::Almacen, tipos::Tarea};
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Tipo del evento que guarda el estado.
const EVENTO: &str = "adaptador_jepa_v2";
/// Ventanas vecinas comparten 5 de sus 6 pasos futuros: cada una vale 1/6 de evidencia.
const EVIDENCIA: f64 = 1.0 / 6.0;
/// Tope de evidencia efectiva por tarea (~18 ventanas): evita que una sola tarea larga borre el historial.
const EVIDENCIA_MAX_TAREA: f64 = 3.0;
/// Fracción de los conteos que se conserva de una tarea a la siguiente.
const OLVIDO: f64 = 0.9;
/// Pseudo-conteo por régimen (en unidades de evidencia) para el prior corregido.
const PSEUDO: f64 = 1.0;
/// Tope del logaritmo de q/π.
const PRIOR_MAX: f64 = 3.0;
/// Paso de AdaGrad para el FiLM y para la temperatura, con amortiguación `EPS_ADAGRAD` en el denominador
/// (sin `ε`, un gradiente inicial de 1e-3 daba `g/√g² = 1` y saltaba todo el paso en cada coordenada).
const PASO_FILM: f64 = 0.15;
const PASO_TEMPERATURA: f64 = 0.1;
const EPS_ADAGRAD: f64 = 2.0;
const ENCOGER: f64 = 0.02;
const SESGO_MAX: f64 = 2.0;
const TEMPERATURA: (f64, f64) = (0.4, 2.5);
/// Fracción del peso de cada experto que vuelve al reparto parejo en cada tarea.
const RETORNO: f64 = 0.02;
const EXPERTOS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptadorV2 {
    pub modelo: String,
    /// Pesos de la red sobre la que se aprendió; con otra red no vale y se parte de cero.
    pub red: String,
    /// Cuánto ocurrió cada régimen (conteo con olvido, en unidades de evidencia).
    pub vistos: [f64; NUM_REGIMENES],
    /// Cuánta probabilidad le dio la red a cada régimen en esas mismas ventanas.
    pub esperados: [f64; NUM_REGIMENES],
    pub temperatura: f64,
    pub temperatura_g2: f64,
    /// Una fila por régimen: [`DIM_OBSERVACION`] rasgos y el término fijo.
    pub sesgo: Vec<Vec<f64>>,
    /// Suma de gradientes al cuadrado de cada coordenada de `sesgo` (AdaGrad).
    pub sesgo_g2: Vec<Vec<f64>>,
    /// Cuánto ocurrió cada régimen en todas sus tareas, sin olvido. Un estado anterior a este campo parte de cero.
    #[serde(default)]
    pub frecuencia: [f64; NUM_REGIMENES],
    /// Log-pesos de los expertos: red, red con prior, red con temperatura + FiLM, frecuencia.
    #[serde(deserialize_with = "leer_log_pesos")]
    pub log_pesos: [f64; EXPERTOS],
    pub tareas: u64,
}

/// Un estado guardado con menos expertos (hasta el 2026-12-22 eran tres) conserva sus pesos; el experto nuevo entra con
/// el promedio de los demás.
fn leer_log_pesos<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f64; EXPERTOS], D::Error> {
    let v = Vec::<f64>::deserialize(d)?;
    if v.is_empty() || v.len() > EXPERTOS {
        return Err(serde::de::Error::invalid_length(v.len(), &"de 1 a 4 pesos"));
    }
    let promedio = log_suma_exp(&v) - (v.len() as f64).ln();
    Ok(std::array::from_fn(|k| {
        v.get(k).copied().unwrap_or(promedio)
    }))
}

fn log_suma_exp(v: &[f64]) -> f64 {
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + v.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
}

fn finita(x: &ObservacionPasoJepa) -> bool {
    x.rasgos.iter().all(|v| v.is_finite())
}

impl AdaptadorV2 {
    pub fn nuevo(modelo: &str, red: &str) -> Self {
        let ceros = vec![vec![0.0; DIM_OBSERVACION + 1]; NUM_REGIMENES];
        Self {
            modelo: modelo.to_owned(),
            red: red.to_owned(),
            vistos: [0.0; NUM_REGIMENES],
            esperados: [0.0; NUM_REGIMENES],
            frecuencia: [0.0; NUM_REGIMENES],
            temperatura: 1.0,
            temperatura_g2: 0.0,
            sesgo: ceros.clone(),
            sesgo_g2: ceros,
            log_pesos: [0.0; EXPERTOS],
            tareas: 0,
        }
    }

    fn valido(&self) -> bool {
        let forma = |m: &Vec<Vec<f64>>| {
            m.len() == NUM_REGIMENES && m.iter().all(|f| f.len() == DIM_OBSERVACION + 1)
        };
        forma(&self.sesgo)
            && forma(&self.sesgo_g2)
            && self.temperatura.is_finite()
            && self.log_pesos.iter().all(|v| v.is_finite())
    }

    /// Lo último aprendido para este modelo con estos pesos, o un estado en blanco (que no cambia nada).
    pub fn de(db: &Almacen, modelo: &str, red: &str) -> Result<Self> {
        Ok(db
            .ultimo_evento_de_modelo(EVENTO, modelo, red)?
            .and_then(|t| serde_json::from_str::<Self>(&t).ok())
            .filter(Self::valido)
            .unwrap_or_else(|| Self::nuevo(modelo, red)))
    }

    pub fn ya_aprendio(db: &Almacen, tarea: &str) -> Result<bool> {
        Ok(!db.recientes_tarea(tarea, EVENTO, 1)?.is_empty())
    }

    pub fn guardar(&self, db: &Almacen, tarea: &Tarea) -> Result<()> {
        db.registrar_evento_tarea(
            &tarea.sesion,
            &tarea.id,
            EVENTO,
            &serde_json::to_string(self)?,
        )?;
        Ok(())
    }

    /// Peso de cada experto en la mezcla (suman 1).
    pub fn pesos(&self) -> [f64; EXPERTOS] {
        let z = log_suma_exp(&self.log_pesos);
        self.log_pesos.map(|l| (l - z).exp())
    }

    /// log q(c)/π(c), con pseudo-conteo y tope.
    fn prior(&self) -> [f64; NUM_REGIMENES] {
        std::array::from_fn(|c| {
            ((self.vistos[c] + PSEUDO).ln() - (self.esperados[c] + PSEUDO).ln())
                .clamp(-PRIOR_MAX, PRIOR_MAX)
        })
    }

    /// Lo que predice cada experto en una ventana.
    fn expertos(
        &self,
        base: &[f64; NUM_REGIMENES],
        x: &ObservacionPasoJepa,
    ) -> [[f64; NUM_REGIMENES]; EXPERTOS] {
        let ln_base = base.map(|p| p.max(1e-12).ln());
        let prior = self.prior();
        let film = |c: usize| {
            let f = &self.sesgo[c];
            f[DIM_OBSERVACION]
                + f.iter()
                    .zip(&x.rasgos)
                    .map(|(w, v)| w * f64::from(*v))
                    .sum::<f64>()
        };
        [
            softmax(ln_base),
            softmax(std::array::from_fn(|c| ln_base[c] + prior[c])),
            softmax(std::array::from_fn(|c| {
                self.temperatura * ln_base[c] + film(c)
            })),
            {
                let red = softmax(ln_base);
                let n: f64 = self.frecuencia.iter().sum();
                std::array::from_fn(|c| (self.frecuencia[c] + red[c]) / (n + 1.0))
            },
        ]
    }

    pub fn mezclar(
        &self,
        base: &[f64; NUM_REGIMENES],
        x: &ObservacionPasoJepa,
    ) -> [f64; NUM_REGIMENES] {
        if !finita(x) {
            return *base;
        }
        let (w, e) = (self.pesos(), self.expertos(base, x));
        std::array::from_fn(|c| (0..EXPERTOS).map(|k| w[k] * e[k][c]).sum())
    }

    pub fn aprender(&mut self, ventanas: &[VentanaObservada]) {
        let v: Vec<_> = ventanas.iter().filter(|v| finita(&v.ultimo)).collect();
        if v.is_empty() {
            return;
        }
        let evid = EVIDENCIA.min(EVIDENCIA_MAX_TAREA / v.len() as f64);
        // 1. Cada experto se juzga con lo que sabía ANTES de ver esta tarea.
        let mut perdida = [0.0; EXPERTOS];
        for o in &v {
            let y = o.regimen.indice();
            for (p, e) in perdida.iter_mut().zip(self.expertos(&o.base, &o.ultimo)) {
                *p += evid * -e[y].max(1e-6).ln();
            }
        }
        let mut pesos = self.pesos();
        for (w, p) in pesos.iter_mut().zip(perdida) {
            *w *= (-p).exp();
        }
        let suma: f64 = pesos.iter().sum();
        self.log_pesos = pesos.map(|w| {
            ((1.0 - RETORNO) * w / suma + RETORNO / EXPERTOS as f64)
                .max(1e-300)
                .ln()
        });

        // 2. Prior: conteos con olvido.
        for c in 0..NUM_REGIMENES {
            self.vistos[c] *= OLVIDO;
            self.esperados[c] *= OLVIDO;
        }
        for o in &v {
            self.vistos[o.regimen.indice()] += evid;
            self.frecuencia[o.regimen.indice()] += evid;
            for (e, b) in self.esperados.iter_mut().zip(&o.base) {
                *e += evid * b;
            }
        }

        // 3. Temperatura y FiLM: experto independiente del prior móvil, con AdaGrad amortiguado.
        let mut grad = vec![vec![0.0; DIM_OBSERVACION + 1]; NUM_REGIMENES];
        let mut grad_t = 0.0;
        for o in &v {
            let a = self.expertos(&o.base, &o.ultimo)[2];
            let y = o.regimen.indice();
            for c in 0..NUM_REGIMENES {
                let err = evid * (f64::from(u8::from(c == y)) - a[c]);
                grad_t += err * o.base[c].max(1e-12).ln();
                for (g, x) in grad[c].iter_mut().zip(o.ultimo.rasgos.iter().chain(&[1.0])) {
                    *g += err * f64::from(*x);
                }
            }
        }
        for ((fila, g2), g) in self.sesgo.iter_mut().zip(&mut self.sesgo_g2).zip(&grad) {
            for ((s, g2), g) in fila.iter_mut().zip(g2.iter_mut()).zip(g) {
                *g2 += g * g;
                let paso = PASO_FILM * g / (EPS_ADAGRAD + *g2).sqrt();
                *s = (*s * (1.0 - ENCOGER) + paso).clamp(-SESGO_MAX, SESGO_MAX);
            }
        }
        self.temperatura_g2 += grad_t * grad_t;
        self.temperatura = (self.temperatura
            + PASO_TEMPERATURA * grad_t / (EPS_ADAGRAD + self.temperatura_g2).sqrt())
        .clamp(TEMPERATURA.0, TEMPERATURA.1);
        self.tareas += 1;
    }
}

#[cfg(test)]
mod pruebas {
    use super::super::adaptador_regimen::EstadoAdaptador;
    use super::super::jepa::RegimenTrayectoria::{self, AtascadoCompilacion, AvanceSano};
    use super::*;

    const BASE: [f64; 4] = [0.6, 0.1, 0.1, 0.2];

    fn obs(v: f32) -> ObservacionPasoJepa {
        ObservacionPasoJepa {
            rasgos: [v; DIM_OBSERVACION],
        }
    }

    fn tarea_con(base: [f64; 4], regimen: RegimenTrayectoria) -> Vec<VentanaObservada> {
        (0..20)
            .map(|i| VentanaObservada {
                ultimo: obs(i as f32 / 20.0),
                base,
                regimen,
            })
            .collect()
    }

    fn tarea(regimen: RegimenTrayectoria) -> Vec<VentanaObservada> {
        tarea_con(BASE, regimen)
    }

    /// Pérdida logarítmica media de una predicción en ventanas que todavía no aprendió.
    fn perdida(f: impl Fn(&VentanaObservada) -> [f64; 4], v: &[VentanaObservada]) -> f64 {
        v.iter()
            .map(|o| -f(o)[o.regimen.indice()].max(1e-6).ln())
            .sum::<f64>()
            / v.len() as f64
    }

    #[test]
    fn sin_aprender_es_la_identidad() {
        let p = AdaptadorV2::nuevo("m", "r").mezclar(&BASE, &obs(0.7));
        assert!(p.iter().zip(&BASE).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn con_un_modelo_que_se_atasca_aprende_en_pocas_tareas_y_antes_que_la_v1() {
        let (mut v1, mut v2) = (
            EstadoAdaptador::nuevo("m", "r"),
            AdaptadorV2::nuevo("m", "r"),
        );
        // Pérdida de cada tarea ANTES de aprender de ella (como en el uso real).
        let (mut l1, mut l2) = (Vec::new(), Vec::new());
        for _ in 0..10 {
            let t = tarea(AtascadoCompilacion);
            l1.push(perdida(|o| v1.mezclar(&o.base, &o.ultimo), &t));
            l2.push(perdida(|o| v2.mezclar(&o.base, &o.ultimo), &t));
            v1.aprender(&t);
            v2.aprender(&t);
        }
        // Medido: tras una tarea 1,07 → 0,54; tras tres la v2 (0,04) ya está mejor que la v1 tras diez (0,25).
        assert!(l2[1] < l1[1] - 0.4, "{l1:?} {l2:?}");
        assert!(l2[3] < l1[9], "{l1:?} {l2:?}");
        let p = v2.mezclar(&BASE, &obs(0.5));
        assert!(
            p[3] > 0.9 && (p.iter().sum::<f64>() - 1.0).abs() < 1e-9,
            "{p:?}"
        );
    }

    #[test]
    fn con_regimenes_al_azar_no_pierde_contra_su_frecuencia() {
        // La red cree ver algo en cada ventana, pero el régimen no depende de lo que ve: 9 de cada 10 van bien.
        let red = |i: usize| std::array::from_fn(|c| if c == i % 4 { 0.7 } else { 0.1 });
        let mut e = AdaptadorV2::nuevo("m", "r");
        let (mut mezcla, mut n) = (0.0, 0.0);
        for q in 0..60 {
            let t: Vec<_> = (0..20)
                .map(|i| VentanaObservada {
                    ultimo: obs(0.5),
                    base: red(i * 7 + q),
                    regimen: if (i + q) % 10 == 0 {
                        AtascadoCompilacion
                    } else {
                        AvanceSano
                    },
                })
                .collect();
            if q >= 20 {
                mezcla += perdida(|o| e.mezclar(&o.base, &o.ultimo), &t);
                n += 1.0;
            }
            e.aprender(&t);
        }
        let entropia = -(0.9f64 * 0.9f64.ln() + 0.1 * 0.1f64.ln());
        assert!(mezcla / n < entropia + 0.02, "{} {entropia}", mezcla / n);
        assert!(e.pesos()[3] > 0.5, "{:?}", e.pesos());
    }

    #[test]
    fn un_estado_de_tres_expertos_se_conserva() {
        let mut e = AdaptadorV2::nuevo("m", "r");
        e.aprender(&tarea(AtascadoCompilacion));
        let mut v = serde_json::to_value(&e).unwrap();
        v["log_pesos"] = serde_json::json!([-2.0, -1.0, -0.7]);
        v.as_object_mut().unwrap().remove("frecuencia");
        let viejo: AdaptadorV2 = serde_json::from_value(v).unwrap();
        assert!(viejo.valido() && viejo.tareas == 1 && viejo.sesgo == e.sesgo);
        assert_eq!(viejo.log_pesos[..3], [-2.0, -1.0, -0.7]);
        assert!((viejo.pesos()[3] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn si_el_modelo_cambia_lo_sigue() {
        let mut e = AdaptadorV2::nuevo("m", "r");
        for _ in 0..15 {
            e.aprender(&tarea(AtascadoCompilacion));
        }
        assert!(e.mezclar(&BASE, &obs(0.5))[3] > 0.5);
        for _ in 0..6 {
            e.aprender(&tarea(AvanceSano));
        }
        let p = e.mezclar(&BASE, &obs(0.5));
        assert!(p[0] > p[3], "{p:?}");
    }

    #[test]
    fn si_adaptar_empeora_manda_la_red_y_no_pierde_contra_ella() {
        let mut e = AdaptadorV2::nuevo("m", "r");
        let (mut mezcla, mut red) = (0.0, 0.0);
        for i in 0..80 {
            let t = tarea(if i % 2 == 0 {
                AtascadoCompilacion
            } else {
                AvanceSano
            });
            // FiLM falso a propósito: siempre lo contrario de lo que viene.
            e.sesgo[3][DIM_OBSERVACION] = if i % 2 == 0 { -2.0 } else { 2.0 };
            mezcla += perdida(|o| e.mezclar(&o.base, &o.ultimo), &t);
            red += perdida(|o| o.base, &t);
            e.aprender(&t);
        }
        assert!(e.pesos()[2] < 0.1, "pesos {:?}", e.pesos());
        assert!(mezcla < red, "mezcla {mezcla:.2} red {red:.2}");
    }

    #[test]
    fn baja_la_temperatura_de_una_red_segura_que_no_acierta() {
        // La red siempre está 97 % segura, pero de la clase equivocada la mitad de las veces.
        let segura = |c: usize| std::array::from_fn(|i| if i == c { 0.97 } else { 0.01 });
        let mut e = AdaptadorV2::nuevo("m", "r");
        let lote = || {
            let mut t = tarea_con(segura(0), AvanceSano);
            t.extend(tarea_con(segura(0), AtascadoCompilacion));
            t.extend(tarea_con(segura(3), AvanceSano));
            t.extend(tarea_con(segura(3), AtascadoCompilacion));
            t
        };
        let antes = perdida(|o| e.mezclar(&o.base, &o.ultimo), &lote());
        for _ in 0..20 {
            e.aprender(&lote());
        }
        assert!(e.temperatura < 0.8, "τ {}", e.temperatura);
        let despues = perdida(|o| e.mezclar(&o.base, &o.ultimo), &lote());
        assert!(despues < antes - 0.5, "{antes:.3} → {despues:.3}");
    }

    #[test]
    fn ignora_rasgos_no_finitos_y_vuelve_de_json() {
        let mut e = AdaptadorV2::nuevo("m", "r");
        let mut t = tarea(AtascadoCompilacion);
        t[0].ultimo.rasgos[0] = f32::NAN;
        e.aprender(&t);
        assert!(e.valido());
        assert_eq!(e.mezclar(&BASE, &t[0].ultimo), BASE);
        let vuelta: AdaptadorV2 =
            serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert!(vuelta.valido() && vuelta.tareas == 1);
        let (a, b) = (
            vuelta.mezclar(&BASE, &obs(0.5)),
            e.mezclar(&BASE, &obs(0.5)),
        );
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn un_gradiente_inicial_chico_no_dispara_un_salto_maximo_y_una_tarea_larga_no_borra_el_historial()
     {
        // Un rasgo diminuto (1e-3) en una tarea corta no debe saltar al paso completo por dividir entre |g|.
        let mut e = AdaptadorV2::nuevo("m", "r");
        let chica = vec![VentanaObservada {
            ultimo: obs(1e-3),
            base: BASE,
            regimen: AtascadoCompilacion,
        }];
        e.aprender(&chica);
        assert!(e.sesgo[3][0].abs() < 1e-3, "sesgo {:?}", e.sesgo[3][0]);

        // Tras 10 tareas sanas, una sola tarea larga (180 ventanas) atascada queda acotada a EVIDENCIA_MAX_TAREA.
        let mut e = AdaptadorV2::nuevo("m", "r");
        for _ in 0..10 {
            e.aprender(&tarea(AvanceSano));
        }
        let larga: Vec<_> = (0..180)
            .map(|_| VentanaObservada {
                ultimo: obs(0.5),
                base: BASE,
                regimen: AtascadoCompilacion,
            })
            .collect();
        e.aprender(&larga);
        assert!(
            e.vistos[3] <= EVIDENCIA_MAX_TAREA + 1e-9,
            "vistos {:?}",
            e.vistos
        );
        assert!(
            e.vistos[0] > e.vistos[3],
            "una sola tarea larga no borra diez previas: {:?}",
            e.vistos
        );
    }
}
