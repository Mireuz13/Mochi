"""Motor falso que repite, en orden, las llamadas que hizo Qwen en el turno 1 del brazo «mundo» del proyecto Pampa
(2026-12-17): un modelo terco que no lee lo que el harness le contesta. Sirve para ver qué hace cada harness con el
mismo bucle de lecturas, sin GPU."""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLAMADAS = json.load(open(sys.argv[2]))
# La base guarda cada evento recortado a 32 KB: un archivo más largo se escribe recortado y desde ahí la repetición ya no
# es la corrida real (el código queda con la marca del recorte y no corre).
_recortadas = [i for i, x in enumerate(LLAMADAS) if "recortado por el harness" in json.dumps(x, ensure_ascii=False)]
if _recortadas:
    print(f"aviso: la traza trae {len(_recortadas)} llamadas recortadas por la base (desde la n.º {_recortadas[0]}); "
          "desde ahí lo que escribe no es lo de la corrida real", file=sys.stderr, flush=True)
LOCK = threading.Lock()
N = [0]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json({"loaded": True, "model": "falso", "status": "ok"})
        # La misma ventana que tenía Qwen en la corrida grabada (32.768 tokens), para que el harness retire igual.
        if self.path.startswith("/props"):
            return self._json({"default_generation_settings": {"n_ctx": 32768}})
        return self._json({"data": [{"id": "falso", "meta": {"n_ctx": 32768}}]})

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.startswith("/api/models/load"):
            return self._json({"ok": True})
        if self.path.startswith("/v1/messages/count_tokens"):
            return self._json({"input_tokens": len(json.dumps(cuerpo, ensure_ascii=False)) * 2 // 7})
        if not cuerpo.get("tools"):
            # Pedidos sin herramientas (resúmenes del harness): no avanzan el guion.
            return self._json({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Resumen."}}],
                               "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}})
        with LOCK:
            # Opcional: cada tarea nueva (un pedido sin resultados de herramientas) vuelve a empezar el guion, para
            # correr varios brazos o turnos contra el mismo motor.
            if os.environ.get("MOTOR_REINICIAR") == "1" and not any(
                    m.get("role") == "tool" for m in cuerpo.get("messages", [])):
                N[0] = 0
            i = N[0]
            N[0] += 1
            # Opcional: guarda lo que el harness le habría puesto delante al modelo en cada paso.
            if os.environ.get("MOTOR_REGISTRO"):
                with open(os.environ["MOTOR_REGISTRO"], "a") as f:
                    f.write(json.dumps({"paso": i, "mensajes": cuerpo.get("messages", []),
                                        "tope": cuerpo.get("reasoning_budget_tokens"),
                                        "pensar": pensar(cuerpo)}, ensure_ascii=False) + "\n")
        # Opcional: espera antes de cada llamada, para ensayar una corrida con tiempos parecidos a los de Qwen.
        time.sleep(float(os.environ.get("MOTOR_PAUSA_S", "0")))
        if i < len(LLAMADAS):
            nombre, args = LLAMADAS[i]["nombre"], LLAMADAS[i]["argumentos"]
        else:
            nombre, args = "finalizar", {"respuesta": "Fin del guion."}
        argumentos_json = json.dumps(args)
        # Opcional (campo `cortar` de la traza): la llamada se corta a esos caracteres, como un tope de salida.
        corte = LLAMADAS[i].get("cortar") if i < len(LLAMADAS) else None
        if corte:
            argumentos_json = argumentos_json[:corte]
        fin = "length" if corte else "tool_calls"
        llamada = {"id": f"c{i}", "type": "function", "function": {"name": nombre, "arguments": argumentos_json}}
        razon = razonamiento(LLAMADAS[i].get("razonamiento") if i < len(LLAMADAS) else None, cuerpo)
        # Tokens de entrada estimados del largo real del pedido (~3,5 caracteres por token), para que la ventana del
        # harness retire pasos como lo haría con el modelo de verdad.
        entrada = len(json.dumps(cuerpo.get("messages", []), ensure_ascii=False)) * 2 // 7
        salida = 40 + int(len(razon) / CARACTERES_POR_TOKEN)
        uso = {"prompt_tokens": entrada, "completion_tokens": salida, "total_tokens": entrada + salida}
        if cuerpo.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tr in [*([{"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": razon}}]}] if razon else []),
                       {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "tool_calls": [{"index": 0, **llamada}]}}]},
                       {"choices": [{"index": 0, "delta": {}, "finish_reason": fin}]},
                       {"choices": [], "usage": uso}]:
                self.wfile.write(f"data: {json.dumps(tr)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._json({"choices": [{"index": 0, "finish_reason": fin,
                                 "message": {"role": "assistant", "content": "", "tool_calls": [llamada],
                                             **({"reasoning_content": razon} if razon else {})}}],
                    "usage": uso})


# Razonamiento grabado en la traza (campo opcional `razonamiento`): se devuelve como lo haría PolyStrata. Si el pedido
# apaga el razonamiento no hay; si el tope del pedido es menor que el largo, se corta con la frase de PolyStrata.
FRASE_DE_CORTE = "I have thought about this long enough; time to give my answer."
CARACTERES_POR_TOKEN = 3.9


def pensar(cuerpo: dict) -> bool:
    return (cuerpo.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False


def razonamiento(texto, cuerpo: dict) -> str:
    if not texto or not pensar(cuerpo):
        return ""
    sin_frase = texto.rstrip().removesuffix(FRASE_DE_CORTE).rstrip()
    tope = cuerpo.get("reasoning_budget_tokens")
    if tope and len(sin_frase) > tope * CARACTERES_POR_TOKEN:
        return sin_frase[:int(tope * CARACTERES_POR_TOKEN)] + "\n\n" + FRASE_DE_CORTE
    return texto


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
