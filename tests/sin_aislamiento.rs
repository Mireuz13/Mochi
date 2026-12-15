//! `HARNESS_VIVO_SIN_AISLAMIENTO=1` (Colab, sin espacios de nombres): el harness se llama a sí mismo en lugar de
//! `bwrap` con las mismas opciones. Estas pruebas pasan por ese camino el `argv` real de producción
//! (`aislamiento::comando` + `trabajador::con_toolchains` + `TmpTarea`), para que ninguna opción quede sin entender.
use harness_vivo::{
    aislamiento::{self, MARCA_SIN_AISLAMIENTO, TmpTarea},
    trabajador,
};

fn sin_jaula(mut argv: Vec<String>) -> std::process::Output {
    argv.splice(
        0..1,
        [
            env!("CARGO_BIN_EXE_harness-vivo").to_owned(),
            MARCA_SIN_AISLAMIENTO.to_owned(),
        ],
    );
    std::process::Command::new(&argv[0])
        .args(&argv[1..])
        .env("FUERA", "no-deberia-verse")
        .output()
        .unwrap()
}

#[test]
fn corre_el_comando_de_produccion_con_su_entorno_y_su_carpeta() {
    let home = std::env::var("HOME").unwrap();
    let raiz = tempfile::Builder::new()
        .prefix("sin-aislamiento-")
        .tempdir_in(&home)
        .unwrap();
    let proyecto = raiz.path().to_str().unwrap().to_owned();
    let (argv, _) = aislamiento::comando(
        "echo \"${FUERA:-limpio} $HOME $LANG\"; pwd; printf 'linea1\\nlinea2\\n' > a.txt; wc -l < a.txt; exit 3",
        &proyecto,
        Some((true, String::new())),
    )
    .expect("argv");
    let argv = TmpTarea::de("prueba-sin-aislamiento")
        .unwrap()
        .montar(trabajador::con_toolchains(argv));
    let out = sin_jaula(argv);
    let texto = String::from_utf8_lossy(&out.stdout);
    let lineas: Vec<&str> = texto.lines().collect();
    assert_eq!(
        out.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(lineas[0], format!("limpio {home} C.UTF-8"));
    assert_eq!(
        lineas[1],
        std::fs::canonicalize(&proyecto).unwrap().to_str().unwrap()
    );
    assert_eq!(lineas[2].trim(), "2");
    TmpTarea::de("prueba-sin-aislamiento").unwrap().borrar();
}

#[test]
fn una_opcion_desconocida_falla_en_vez_de_adivinar() {
    let out = sin_jaula(
        ["bwrap", "--opcion-nueva", "x", "--", "/bin/echo", "no"]
            .map(str::to_owned)
            .to_vec(),
    );
    assert_eq!(out.status.code(), Some(127));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--opcion-nueva"));
}

#[test]
fn sin_la_variable_no_cambia_nada() {
    // `.cargo/config.toml` no la define: los tests corren con Bubblewrap como siempre.
    assert!(!aislamiento::sin_aislamiento());
    assert!(!aislamiento::base()[0].ends_with("harness-vivo"));
}
