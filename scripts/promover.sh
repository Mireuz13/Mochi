#!/usr/bin/env bash
# Instala un release del harness solo si conserva lo que ya funcionaba: compila en una carpeta aparte,
# corre pruebas, clippy y el banco tibio con ESE binario, y lo copia a target/release solo con 24/24.
# Es la "evolución resguardada" de Harness Continual Learning (arXiv 2608.19013): quien propone un
# cambio no es quien lo acepta; el banco tibio es el conjunto ancla de retención.
# Uso: scripts/promover.sh [REPETICIONES]   (no correr con otra compilación o una evaluación en curso)
set -euo pipefail
cd "$(dirname "$0")/.."
reps=${1:-3}
candidato_dir=${XDG_CACHE_HOME:-$HOME/.cache}/harness-vivo/candidato
export CARGO_TARGET_DIR=$candidato_dir
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test 2>&1 | tee "$candidato_dir.pruebas.log" | grep -E "^test result" || true
if grep -qE "test result: FAILED|^error" "$candidato_dir.pruebas.log"; then
  echo "RECHAZADO: fallan pruebas (ver $candidato_dir.pruebas.log)"; exit 1
fi
cargo build --release
binario=$candidato_dir/release/harness-vivo
etiqueta="promover-$(date +%Y%m%d-%H%M%S)"
salida=$(HARNESS_VIVO_BINARIO=$binario python3 scripts/banco_tibio.py "$etiqueta" "$reps" | tail -1)
echo "$salida"
total=$((8 * reps))
if [[ "$salida" == *" $total/$total ok"* ]]; then
  install -m 0755 "$binario" target/release/harness-vivo.nuevo
  mv target/release/harness-vivo.nuevo target/release/harness-vivo
  echo "PROMOVIDO: target/release/harness-vivo ($etiqueta)"
else
  echo "RECHAZADO: el banco tibio no dio $total/$total; target/release no se tocó"; exit 1
fi
