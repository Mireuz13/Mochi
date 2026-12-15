//! El venv de HARNESS_VIVO_PYTHON_VENV es visible dentro del aislamiento (proceso propio: fija la variable).
use harness_vivo::aislamiento;

#[test]
fn python_del_venv_dentro_del_aislamiento() {
    let venv = std::env::var("PRUEBA_VENV_TORCH").unwrap_or_else(|_| {
        format!(
            "{}/ai/herramientas/venv-lora-qwen4",
            std::env::var("HOME").unwrap()
        )
    });
    if aislamiento::venv_python(Some(&venv)).is_none() || !aislamiento::estado().0 {
        eprintln!("sin venv o sin bubblewrap: se omite");
        return;
    }
    let dir = tempfile::Builder::new()
        .prefix("venv-")
        .tempdir_in(std::env::var("HOME").unwrap())
        .unwrap();
    let correr = |con_venv: bool| {
        // SAFETY: este binario de prueba tiene una sola prueba.
        unsafe {
            if con_venv {
                std::env::set_var("HARNESS_VIVO_PYTHON_VENV", &venv)
            } else {
                std::env::remove_var("HARNESS_VIVO_PYTHON_VENV")
            }
        }
        let (args, _) = aislamiento::comando("python3 -c 'import numpy, torch; print(\"np\", numpy.__version__, \"hilos\", torch.get_num_threads(), \"cuda\", torch.cuda.is_available())'",
                                             dir.path().to_str().unwrap(), None).unwrap();
        std::process::Command::new(&args[0])
            .args(&args[1..])
            .output()
            .unwrap()
    };
    let con = correr(true);
    assert!(
        con.status.success(),
        "con venv: {}",
        String::from_utf8_lossy(&con.stderr)
    );
    let salida = String::from_utf8_lossy(&con.stdout).to_string();
    assert!(salida.starts_with("np "), "{salida}");
    assert!(
        salida.contains("hilos 2 "),
        "torch debe quedar en 2 hilos: {salida}"
    );
    assert!(
        salida.trim_end().ends_with("cuda False"),
        "la GPU no debe verse desde el aislamiento: {salida}"
    );
    let sin = correr(false);
    assert!(
        !sin.status.success(),
        "sin venv numpy no debería estar disponible"
    );
    assert_eq!(aislamiento::venv_python(Some("relativo/venv")), None);
    assert_eq!(aislamiento::venv_python(Some("/no/existe")), None);
}
