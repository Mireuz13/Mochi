"""Motor falso que repite, en orden, las llamadas que hizo Qwen en el turno 1 del brazo «mundo» del proyecto Pampa
(2026-12-17): un modelo terco que no lee lo que el harness le contesta. Sirve para ver qué hace cada harness con el
mismo bucle de lecturas, sin GPU."""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLAMADAS = json.load(open(sys.argv[2]))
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
        return self._json({"data": [{"id": "falso"}]})

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.startswith("/api/models/load"):
            return self._json({"ok": True})
        if not cuerpo.get("tools"):
            # Pedidos sin herramientas (resúmenes del harness): no avanzan el guion.
            return self._json({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Resumen."}}],
                               "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}})
        with LOCK:
            i = N[0]
            N[0] += 1
        if i < len(LLAMADAS):
            nombre, args = LLAMADAS[i]["nombre"], LLAMADAS[i]["argumentos"]
        else:
            nombre, args = "finalizar", {"respuesta": "Fin del guion."}
        llamada = {"id": f"c{i}", "type": "function", "function": {"name": nombre, "arguments": json.dumps(args)}}
        uso = {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040}
        if cuerpo.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tr in [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "tool_calls": [{"index": 0, **llamada}]}}]},
                       {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                       {"choices": [], "usage": uso}]:
                self.wfile.write(f"data: {json.dumps(tr)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._json({"choices": [{"index": 0, "finish_reason": "tool_calls",
                                 "message": {"role": "assistant", "content": "", "tool_calls": [llamada]}}],
                    "usage": uso})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
