//! Corre un proceso con plazo y salida acotada, y mata a todo su grupo al terminar.
//!
//! Un comando cortado devuelve lo que alcanzó a escribir ([`Cortado`]): sin eso el modelo solo sabía que «excedió el
//! plazo» y tenía que repetirlo para averiguar en qué punto se quedó (2026-12-13).

use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, VecDeque},
    fmt,
    process::Stdio,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
    time::sleep,
};

pub struct SalidaProceso {
    pub estado: std::process::ExitStatus,
    pub stdout: String,
    pub stderr: String,
    pub truncada: bool,
}

impl SalidaProceso {
    pub(crate) fn verificar(&self, nombre: &str) -> Result<()> {
        ensure!(
            self.estado.success(),
            "{nombre} salió con {}: {}",
            self.estado,
            crate::tipos::cortar(&self.stderr, 750)
        );
        ensure!(!self.truncada, "{nombre} superó el límite de salida");
        Ok(())
    }
}

/// Por qué se detuvo un proceso que no terminó solo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motivo {
    Plazo(Duration),
    /// Nadie de su árbol escribió ni usó CPU durante ese tiempo: espera algo que no llega.
    Quieto(Duration),
}

impl Motivo {
    pub const PLAZO: &'static str = "proceso excedió el plazo de ";
    pub const QUIETO: &'static str = "proceso detenido por estar quieto ";
}

impl fmt::Display for Motivo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plazo(d) => write!(f, "{}{} s", Self::PLAZO, d.as_secs()),
            Self::Quieto(d) => write!(f, "{}{} s", Self::QUIETO, d.as_secs()),
        }
    }
}

/// Un proceso detenido antes de terminar, con lo que alcanzó a escribir.
#[derive(Debug)]
pub struct Cortado {
    pub motivo: Motivo,
    pub stdout: String,
    pub stderr: String,
}

impl fmt::Display for Cortado {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.motivo.fmt(f)
    }
}

impl std::error::Error for Cortado {}

pub async fn proceso(
    cmd: Command,
    input: &[u8],
    plazo: Duration,
    max: usize,
) -> Result<SalidaProceso> {
    correr(cmd, input, plazo, None, max).await
}

/// Como [`proceso`] y sin entrada, pero lo detiene antes si pasa `quieto` sin escribir ni usar CPU. Es para comandos
/// del aislamiento, que no tiene red: ahí nada útil espera sin gastar CPU.
pub async fn proceso_vigilado(
    cmd: Command,
    plazo: Duration,
    quieto: Duration,
    max: usize,
) -> Result<SalidaProceso> {
    correr(cmd, b"", plazo, Some(quieto), max).await
}

async fn correr(
    mut cmd: Command,
    input: &[u8],
    plazo: Duration,
    quieto: Option<Duration>,
    max: usize,
) -> Result<SalidaProceso> {
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()?;
    let pid = child.id().context("proceso sin PID")? as i32;
    let mut grupo = Grupo(pid);
    let mut stdin = child.stdin.take().unwrap();
    let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let escribir = async move {
        match stdin.write_all(input).await {
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            r => r,
        }
    };
    let llegados = AtomicU64::new(0);
    let (mut out, mut err) = (Acotada::nueva(max), Acotada::nueva(max));
    let motivo = tokio::select! {
        r = async {
            tokio::try_join!(child.wait(), out.leer(stdout, &llegados), err.leer(stderr, &llegados), escribir)
        } => {
            let (estado, ..) = r?;
            grupo.limpiar();
            return Ok(SalidaProceso {
                estado,
                stdout: out.texto(),
                stderr: err.texto(),
                truncada: out.omitidos + err.omitidos > 0,
            });
        }
        () = sleep(plazo) => Motivo::Plazo(plazo),
        q = quedarse_quieto(pid, quieto, &llegados) => Motivo::Quieto(q),
    };
    grupo.limpiar();
    let _ = child.wait().await;
    Err(Cortado {
        motivo,
        stdout: out.texto(),
        stderr: err.texto(),
    }
    .into())
}

/// Termina cuando el árbol de `pid` lleva `limite` sin escribir ni gastar CPU. Sin límite, nunca.
async fn quedarse_quieto(pid: i32, limite: Option<Duration>, llegados: &AtomicU64) -> Duration {
    const PASO: Duration = Duration::from_secs(2);
    /// Un servidor en espera gasta casi nada; compilar o calcular, casi un núcleo entero. 5 % de un núcleo los separa.
    const CENTESIMAS: u64 = 10;
    /// Lo que se queda en un tubo cuenta si es texto: `curl` escribe 1 o 2 bytes internos por intento, y un bucle que
    /// espera a un servidor caído parecería avanzar.
    const BYTES: u64 = 64;
    let Some(limite) = limite else {
        return std::future::pending().await;
    };
    let (mut cpu, mut escritos) = actividad_del_arbol(pid);
    let (mut vistos, mut parado) = (0, Duration::ZERO);
    while parado < limite {
        sleep(PASO).await;
        let ((c, e), v) = (actividad_del_arbol(pid), llegados.load(Relaxed));
        let avanza = |ahora: u64, antes: u64, minimo: u64| ahora < antes || ahora - antes > minimo;
        if v != vistos || avanza(e, escritos, BYTES) || avanza(c, cpu, CENTESIMAS) {
            (escritos, parado) = (e, Duration::ZERO);
        } else {
            parado += PASO;
        }
        (cpu, vistos) = (c, v);
    }
    parado
}

/// Centésimas de segundo de CPU y bytes escritos por `raiz` y sus descendientes vivos, más los de los hijos que ya
/// recogieron. Lo escrito se mira en cada proceso porque con `pruebas | tail` no llega nada hasta el final, y se cortaban
/// pruebas que iban avanzando (2026-12-13).
fn actividad_del_arbol(raiz: i32) -> (u64, u64) {
    let mut procesos: HashMap<i32, (i32, u64)> = HashMap::new();
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse().ok()) else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else {
            continue;
        };
        // El nombre va entre paréntesis y puede traer espacios: los campos se cuentan desde el último ')'.
        let campos: Vec<&str> = stat
            .rsplit(')')
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        let n = |i: usize| {
            campos
                .get(i)
                .and_then(|c| c.parse::<u64>().ok())
                .unwrap_or(0)
        };
        procesos.insert(pid, (n(1) as i32, n(11) + n(12) + n(13) + n(14)));
    }
    let desciende = |mut pid: i32| {
        // Los padres forman un árbol; el tope solo cuida de una lectura a medias.
        for _ in 0..64 {
            if pid == raiz {
                return true;
            }
            match procesos.get(&pid) {
                Some((padre, _)) if *padre > 1 => pid = *padre,
                _ => return false,
            }
        }
        false
    };
    let escrito = |pid: i32| {
        let io = std::fs::read_to_string(format!("/proc/{pid}/io")).unwrap_or_default();
        io.lines()
            .find_map(|l| l.strip_prefix("wchar: ")?.parse::<u64>().ok())
            .unwrap_or(0)
    };
    procesos
        .iter()
        .filter(|(pid, _)| desciende(**pid))
        .fold((0, 0), |(cpu, bytes), (pid, (_, c))| {
            (cpu + c, bytes + escrito(*pid))
        })
}

struct Grupo(i32);

impl Grupo {
    fn limpiar(&mut self) {
        if self.0 > 1 {
            // PID de un hijo con grupo propio. El signo dirige la señal al grupo.
            unsafe { libc::kill(-self.0, libc::SIGKILL) };
            self.0 = 0;
        }
    }
}

impl Drop for Grupo {
    fn drop(&mut self) {
        self.limpiar();
    }
}

/// Lo leído de una salida: el comienzo y el final, hasta `max` bytes entre los dos. El resumen de unas pruebas y el último error van
/// al final, y se perdían por guardar solo el comienzo (2026-12-14). Vive fuera de la lectura para conservarse si el proceso se corta.
struct Acotada {
    cabeza: Vec<u8>,
    cola: VecDeque<u8>,
    max: usize,
    omitidos: usize,
}

impl Acotada {
    fn nueva(max: usize) -> Self {
        Self {
            cabeza: Vec::new(),
            cola: VecDeque::new(),
            max,
            omitidos: 0,
        }
    }

    async fn leer(
        &mut self,
        mut lectura: impl AsyncRead + Unpin,
        llegados: &AtomicU64,
    ) -> std::io::Result<()> {
        let mut buf = [0; 8192];
        loop {
            let n = lectura.read(&mut buf).await?;
            if n == 0 {
                return Ok(());
            }
            llegados.fetch_add(n as u64, Relaxed);
            let caben = (self.max / 4 - self.cabeza.len()).min(n);
            self.cabeza.extend_from_slice(&buf[..caben]);
            self.cola.extend(&buf[caben..n]);
            let sobran = self.cola.len().saturating_sub(self.max - self.max / 4);
            self.cola.drain(..sobran);
            self.omitidos += sobran;
        }
    }

    fn texto(&self) -> String {
        let mut bytes = self.cabeza.clone();
        if self.omitidos > 0 {
            bytes.extend(format!("\n[… {} bytes omitidos …]\n", self.omitidos).bytes());
        }
        bytes.extend(&self.cola);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::time::Instant;

    fn sh(guion: &str) -> Command {
        let mut c = Command::new("bash");
        c.args(["-c", guion]);
        c
    }

    fn cortado(r: Result<SalidaProceso>) -> Cortado {
        r.err()
            .expect("debía cortarse")
            .downcast()
            .expect("debía ser un corte")
    }

    #[tokio::test]
    async fn el_que_agota_el_plazo_devuelve_lo_que_alcanzo_a_escribir() {
        let c = cortado(
            proceso(
                sh("echo uno; echo dos >&2; sleep 30"),
                b"",
                Duration::from_secs(1),
                1024,
            )
            .await,
        );
        assert_eq!(c.motivo, Motivo::Plazo(Duration::from_secs(1)));
        assert_eq!((c.stdout.as_str(), c.stderr.as_str()), ("uno\n", "dos\n"));
        assert_eq!(c.to_string(), "proceso excedió el plazo de 1 s");
    }

    #[tokio::test]
    async fn el_que_espera_sin_hacer_nada_se_detiene_mucho_antes_del_plazo() {
        let inicio = Instant::now();
        let r = proceso_vigilado(
            sh("echo antes; sleep 60"),
            Duration::from_secs(50),
            Duration::from_secs(4),
            1024,
        );
        let c = cortado(r.await);
        assert!(matches!(c.motivo, Motivo::Quieto(_)), "{:?}", c.motivo);
        assert_eq!(c.stdout, "antes\n");
        assert!(
            inicio.elapsed() < Duration::from_secs(20),
            "{:?}",
            inicio.elapsed()
        );
    }

    #[tokio::test]
    async fn el_que_calcula_o_escribe_no_se_detiene() -> Result<()> {
        // Calcula en un nieto y en silencio; después avisa cada segundo sin gastar CPU.
        let guion = "(bash -c 'f=$((SECONDS+7)); while ((SECONDS<f)); do :; done'); for i in 1 2 3 4 5 6 7; do sleep 1; echo $i; done";
        let s = proceso_vigilado(
            sh(guion),
            Duration::from_secs(60),
            Duration::from_secs(4),
            1024,
        )
        .await?;
        assert!(
            s.estado.success() && s.stdout.ends_with("7\n"),
            "{}",
            s.stdout
        );
        // Una batería de pruebas detrás de `tail`: no llega nada hasta el final.
        let guion = "for i in 1 2 3 4 5 6 7; do sleep 1; echo \"test_numero_$i (paquete.modulo.Clase) ... ok\"; done | tail -1";
        let s = proceso_vigilado(
            sh(guion),
            Duration::from_secs(60),
            Duration::from_secs(4),
            1024,
        )
        .await?;
        assert!(
            s.estado.success() && s.stdout.starts_with("test_numero_7"),
            "{}",
            s.stdout
        );
        Ok(())
    }

    #[tokio::test]
    async fn insistirle_a_un_servidor_caido_es_estar_quieto() {
        let guion = "until curl -s http://127.0.0.1:9/; do sleep 1; done";
        let c = cortado(
            proceso_vigilado(
                sh(guion),
                Duration::from_secs(40),
                Duration::from_secs(6),
                1024,
            )
            .await,
        );
        assert!(matches!(c.motivo, Motivo::Quieto(_)), "{:?}", c.motivo);
    }

    #[tokio::test]
    async fn de_una_salida_larga_quedan_el_comienzo_y_el_final() -> Result<()> {
        let guion = "echo INICIO; seq 1 20000; echo 'test result: FAILED. 3 failed'";
        let s = proceso(sh(guion), b"", Duration::from_secs(20), 4096).await?;
        assert!(
            s.truncada && s.stdout.starts_with("INICIO\n1\n2\n"),
            "{}",
            &s.stdout[..40]
        );
        assert!(
            s.stdout
                .ends_with("\n20000\ntest result: FAILED. 3 failed\n")
                && s.stdout.contains(" bytes omitidos …]")
        );
        assert!(s.stdout.len() < 4200, "{}", s.stdout.len());
        // Lo que cabe llega entero, sin partir una letra que toma más de un byte.
        let s = proceso(
            sh("printf 'ñ%.0s' {1..2000}"),
            b"",
            Duration::from_secs(20),
            4096,
        )
        .await?;
        assert!(!s.truncada && s.stdout == "ñ".repeat(2000));
        Ok(())
    }

    #[tokio::test]
    async fn sin_vigilancia_una_espera_larga_llega_al_final() -> Result<()> {
        let s = proceso(
            sh("sleep 6; echo listo"),
            b"",
            Duration::from_secs(30),
            1024,
        )
        .await?;
        assert_eq!(s.stdout, "listo\n");
        Ok(())
    }
}
