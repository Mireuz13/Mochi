#!/bin/bash
# Guarda tu clave de OpenRouter cifrada: solo la abre tu usuario en este equipo. No se muestra en pantalla ni queda en el historial.
set -eu
umask 077
destino="$HOME/.config/harness-vivo/openrouter.cred"
mkdir -p "$(dirname "$destino")"
read -rsp "Pega la clave de OpenRouter (no se va a ver) y presiona Enter: " clave
echo
if [[ "$clave" != sk-or-* ]]; then
    echo "Eso no parece una clave de OpenRouter: empiezan con sk-or-. No guardé nada."
    exit 1
fi
# La clave va por la entrada de curl para que no aparezca en la lista de procesos.
datos=$(printf 'header = "Authorization: Bearer %s"\n' "$clave" | curl -s -m 20 -K - https://openrouter.ai/api/v1/key || true)
if ! python3 -Ic '
import json, sys
d = json.loads(sys.argv[1])["data"]
gratis = d.get("free_model_daily_requests") or {}
print("La clave funciona.")
print("Pedidos gratis al día:", gratis.get("limit", "no lo informa"), "| quedan hoy:", gratis.get("remaining", "no lo informa"))
' "$datos" 2>/dev/null; then
    echo "OpenRouter no aceptó la clave o no hay conexión. No guardé nada."
    exit 1
fi
printf %s "$clave" | systemd-creds --user encrypt --name=openrouter - "$destino"
echo "Guardada y cifrada en $destino"
