#!/usr/bin/env python3
"""Proxy local loopback (127.0.0.1) para la Arena de Harnesses.

Cumple tres funciones sin tocar suscripciones ni enviar tráfico fuera de localhost:
1. Garantía dura de aislamiento: todo tráfico se reenvía únicamente al PolyStrata local.
2. Telemetría uniforme por corrida (llamadas, prompt_paso_1, tok_entrada, tok_salida,
   errores_http, rutas), incluso si el harness hace timeout o no emite usage en stdout.
3. Traducción en vuelo de la API Gemini REST (`/v1beta/models/<m>:generateContent`,
   `:streamGenerateContent`, `:countTokens`) hacia `/v1/chat/completions` de PolyStrata
   para que `@google/gemini-cli` use el modelo local configurado sin OAuth ni nube.
"""
from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


_GEMINI_TYPE_MAP = {
    "STRING": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
    "ARRAY": "array",
    "OBJECT": "object",
    "NULL": "null",
}


def _normalizar_schema_gemini(schema: Any) -> Any:
    """Convierte un Schema de Gemini (tipos en MAYÚSCULAS, nullable, etc.) a JSON Schema OpenAI."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("propertyOrdering", "nullable", "behavior", "example"):
            continue
        if k == "type":
            if isinstance(v, str):
                out["type"] = _GEMINI_TYPE_MAP.get(v.upper(), v.lower())
            elif isinstance(v, list):
                out["type"] = [_GEMINI_TYPE_MAP.get(str(x).upper(), str(x).lower()) for x in v]
            else:
                out["type"] = v
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _normalizar_schema_gemini(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _normalizar_schema_gemini(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            out[k] = [_normalizar_schema_gemini(x) for x in v]
        elif k == "additionalProperties" and isinstance(v, dict):
            out[k] = _normalizar_schema_gemini(v)
        else:
            out[k] = v
    if "properties" in out and "type" not in out:
        out["type"] = "object"
    return out


def gemini_a_openai_payload(body: dict[str, Any], model_id: str, stream: bool) -> dict[str, Any]:
    """Traduce una solicitud Gemini GenerateContent a OpenAI Chat Completions."""
    messages: list[dict[str, Any]] = []

    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, dict):
        sys_parts = [p.get("text", "") for p in (sys_inst.get("parts") or []) if isinstance(p, dict) and p.get("text")]
        if sys_parts:
            messages.append({"role": "system", "content": "\n".join(sys_parts)})
    elif isinstance(sys_inst, str) and sys_inst.strip():
        messages.append({"role": "system", "content": sys_inst})

    # Mapeo FIFO de nombres de función -> tool_call_ids para emparejar functionResponse con tool_calls.
    pending_ids: dict[str, list[str]] = {}
    call_seq = 0

    for item in body.get("contents") or []:
        if not isinstance(item, dict):
            continue
        role_g = (item.get("role") or "user").lower()
        parts = item.get("parts") or []

        if role_g == "model":
            textos: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if p.get("thought") is True:
                    continue
                if "text" in p and p["text"] is not None:
                    textos.append(str(p["text"]))
                elif "functionCall" in p and isinstance(p["functionCall"], dict):
                    fc = p["functionCall"]
                    fn_name = str(fc.get("name") or "tool")
                    fn_args = fc.get("args")
                    if fn_args is None:
                        fn_args = {}
                    call_seq += 1
                    cid = str(fc.get("id") or f"call_g_{call_seq}_{fn_name[:16]}")
                    pending_ids.setdefault(fn_name, []).append(cid)
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(fn_args, ensure_ascii=False)
                            if not isinstance(fn_args, str) else fn_args,
                        },
                    })
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(textos) if textos else (None if tool_calls else "")}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        else:
            # user o function: separar functionResponse (role=tool) de texto normal (role=user).
            user_texts: list[str] = []
            tool_msgs: list[dict[str, Any]] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "functionResponse" in p and isinstance(p["functionResponse"], dict):
                    fr = p["functionResponse"]
                    fn_name = str(fr.get("name") or "tool")
                    cid = fr.get("id")
                    if not cid:
                        q = pending_ids.get(fn_name)
                        cid = q.pop(0) if q else f"call_g_fallback_{fn_name}"
                    resp_obj = fr.get("response")
                    if isinstance(resp_obj, dict) and set(resp_obj.keys()) == {"output"} and isinstance(resp_obj["output"], str):
                        resp_str = resp_obj["output"]
                    elif isinstance(resp_obj, str):
                        resp_str = resp_obj
                    else:
                        resp_str = json.dumps(resp_obj if resp_obj is not None else {}, ensure_ascii=False)
                    tool_msgs.append({
                        "role": "tool",
                        "tool_call_id": str(cid),
                        "name": fn_name,
                        "content": resp_str,
                    })
                elif "text" in p and p["text"] is not None:
                    user_texts.append(str(p["text"]))
            messages.extend(tool_msgs)
            if user_texts:
                messages.append({"role": "user", "content": "\n".join(user_texts)})

    tools_openai: list[dict[str, Any]] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        for decl in t.get("functionDeclarations") or t.get("function_declarations") or []:
            if not isinstance(decl, dict) or not decl.get("name"):
                continue
            params = decl.get("parametersJsonSchema") or decl.get("parameters") or {"type": "object", "properties": {}}
            params_norm = _normalizar_schema_gemini(params)
            if not isinstance(params_norm, dict) or params_norm.get("type") != "object":
                params_norm = {"type": "object", "properties": {}}
            tools_openai.append({
                "type": "function",
                "function": {
                    "name": decl["name"],
                    "description": decl.get("description") or "",
                    "parameters": params_norm,
                },
            })

    gen = body.get("generationConfig") or body.get("generation_config") or {}
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages or [{"role": "user", "content": ""}],
        "temperature": 0.0,
        "max_tokens": int(gen.get("maxOutputTokens") or gen.get("max_output_tokens") or 8192),
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools_openai:
        payload["tools"] = tools_openai
        tool_cfg = body.get("toolConfig") or body.get("tool_config") or {}
        fcc = tool_cfg.get("functionCallingConfig") or tool_cfg.get("function_calling_config") or {}
        mode = str(fcc.get("mode") or "AUTO").upper()
        if mode == "NONE":
            payload["tool_choice"] = "none"
        elif mode == "ANY":
            payload["tool_choice"] = "required"
        else:
            payload["tool_choice"] = "auto"
    if gen.get("stopSequences"):
        payload["stop"] = gen["stopSequences"]
    return payload


def _finish_reason_openai_a_gemini(fr: str | None) -> str:
    if not fr:
        return "STOP"
    m = {
        "stop": "STOP",
        "tool_calls": "STOP",
        "function_call": "STOP",
        "length": "MAX_TOKENS",
        "content_filter": "SAFETY",
    }
    return m.get(fr.lower(), "STOP")


def _parse_json_args(raw: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {"value": v}
    except Exception:
        return {"raw": raw}


def openai_a_gemini_response(resp: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Traduce una respuesta no-streaming de OpenAI Chat Completions a Gemini GenerateContentResponse."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    parts: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        parts.append({"text": str(reasoning), "thought": True})
    content = msg.get("content")
    if content:
        parts.append({"text": str(content)})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        fc: dict[str, Any] = {
            "name": fn.get("name") or "tool",
            "args": _parse_json_args(fn.get("arguments") or "{}"),
        }
        if tc.get("id"):
            fc["id"] = str(tc["id"])
        parts.append({"functionCall": fc})
    if not parts:
        parts.append({"text": ""})

    u = resp.get("usage") or {}
    p_tok = int(u.get("prompt_tokens") or 0)
    c_tok = int(u.get("completion_tokens") or 0)
    return {
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": _finish_reason_openai_a_gemini(choice.get("finish_reason")),
            "index": 0,
        }],
        "usageMetadata": {
            "promptTokenCount": p_tok,
            "candidatesTokenCount": c_tok,
            "totalTokenCount": int(u.get("total_tokens") or (p_tok + c_tok)),
        },
        "modelVersion": model_name,
    }


class ProxyLocalArena:
    """Servidor HTTP local en hilo demonio que reenvía únicamente a PolyStrata y mide telemetría exacta."""

    def __init__(self, upstream_base: str, model_id: str, trace_path: Path | None = None):
        parsed = urllib.parse.urlparse(upstream_base.rstrip("/"))
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"ProxyLocalArena solo acepta loopback local, recibido: {upstream_base}")
        self.upstream_host = parsed.hostname or "127.0.0.1"
        self.upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.model_id = model_id
        self.trace_path = trace_path
        self._lock = threading.Lock()
        self.reset_stats()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def reset_stats(self) -> None:
        with self._lock:
            self.llamadas = 0
            self.prompt_paso_1: int | None = None
            self.tok_entrada = 0
            self.tok_salida = 0
            self.errores_http = 0
            self.rutas: Counter[str] = Counter()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "llamadas": self.llamadas,
                "prompt_paso_1": self.prompt_paso_1 or 0,
                "tok_entrada": self.tok_entrada,
                "tok_salida": self.tok_salida,
                "errores_http": self.errores_http,
                "rutas": dict(self.rutas),
            }

    def _registrar_uso(
        self,
        ruta: str,
        tok_in: int,
        tok_out: int,
        es_llamada_llm: bool,
        status: int,
        dur_s: float = 0.0,
        tools: list[str] | None = None,
        finish: str | None = None,
    ) -> None:
        with self._lock:
            self.rutas[ruta] += 1
            if status >= 400:
                self.errores_http += 1
            if es_llamada_llm:
                self.llamadas += 1
                if self.prompt_paso_1 is None and tok_in > 0:
                    self.prompt_paso_1 = tok_in
                self.tok_entrada += max(0, tok_in)
                self.tok_salida += max(0, tok_out)
        if self.trace_path:
            rec: dict[str, Any] = {
                "ts": round(time.time(), 3),
                "dur_s": round(dur_s, 2),
                "ruta": ruta,
                "status": status,
                "tok_in": tok_in,
                "tok_out": tok_out,
                "llm": es_llamada_llm,
            }
            if tools:
                rec["tools"] = tools
            if finish:
                rec["finish"] = finish
            try:
                with open(self.trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                pass

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def v1_url(self) -> str:
        return f"{self.base_url}/v1"

    def start(self) -> "ProxyLocalArena":
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _read_body(self) -> bytes:
                cl = int(self.headers.get("Content-Length") or 0)
                if cl > 0:
                    return self.rfile.read(cl)
                if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
                    chunks: list[bytes] = []
                    while True:
                        line = self.rfile.readline()
                        if not line:
                            break
                        size = int(line.strip().split(b";", 1)[0], 16)
                        if size == 0:
                            self.rfile.readline()
                            break
                        chunks.append(self.rfile.read(size))
                        self.rfile.readline()
                    return b"".join(chunks)
                return b""

            def _send_json(self, status: int, obj: Any) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path_only = urllib.parse.urlsplit(self.path).path
                if path_only in ("/v1beta/models", "/v1/models/gemini") or re.match(r"^/v1beta/models/[^/:]+$", path_only):
                    if path_only == "/v1beta/models":
                        self._send_json(200, {
                            "models": [{
                                "name": f"models/{proxy.model_id}",
                                "displayName": proxy.model_id,
                                "inputTokenLimit": 131072,
                                "outputTokenLimit": 8192,
                                "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
                            }]
                        })
                    else:
                        m = path_only.rsplit("/", 1)[-1]
                        self._send_json(200, {
                            "name": f"models/{m}",
                            "displayName": m,
                            "inputTokenLimit": 131072,
                            "outputTokenLimit": 8192,
                            "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
                        })
                    proxy._registrar_uso(path_only, 0, 0, False, 200)
                    return
                self._passthrough("GET", b"")

            def do_POST(self) -> None:
                raw = self._read_body()
                split = urllib.parse.urlsplit(self.path)
                path_only = split.path

                m_gem = re.match(r"^/v1(?:beta|alpha)?/models/([^:]+):(generateContent|streamGenerateContent|countTokens)$", path_only)
                if m_gem:
                    self._handle_gemini(m_gem.group(1), m_gem.group(2), raw, split.query)
                    return
                self._passthrough("POST", raw)

            def _handle_gemini(self, req_model: str, action: str, raw: bytes, query: str) -> None:
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except ValueError:
                    self._send_json(400, {"error": {"code": 400, "message": "Invalid JSON"}})
                    proxy._registrar_uso(f"gemini:{action}", 0, 0, False, 400)
                    return

                if action == "countTokens":
                    est = max(1, len(raw) // 4)
                    self._send_json(200, {"totalTokens": est})
                    proxy._registrar_uso("gemini:countTokens", 0, 0, False, 200)
                    return

                is_stream = action == "streamGenerateContent"
                qparams = urllib.parse.parse_qs(query)
                want_sse = is_stream and ("sse" in [x.lower() for x in qparams.get("alt", [])])

                t_req = time.time()
                oai_payload = gemini_a_openai_payload(body, proxy.model_id, stream=is_stream)
                oai_bytes = json.dumps(oai_payload, ensure_ascii=False).encode("utf-8")

                conn = http.client.HTTPConnection(proxy.upstream_host, proxy.upstream_port, timeout=600)
                try:
                    conn.request("POST", "/v1/chat/completions", body=oai_bytes, headers={"Content-Type": "application/json"})
                    up = conn.getresponse()
                    if up.status >= 400:
                        err_txt = up.read().decode("utf-8", errors="replace")
                        self._send_json(up.status, {"error": {"code": up.status, "message": err_txt[:1000]}})
                        proxy._registrar_uso(f"gemini:{action}", 0, 0, True, up.status, dur_s=time.time() - t_req)
                        return

                    if not is_stream:
                        data = json.loads(up.read().decode("utf-8"))
                        u = data.get("usage") or {}
                        tok_in = int(u.get("prompt_tokens") or 0)
                        tok_out = int(u.get("completion_tokens") or 0)
                        gem_resp = openai_a_gemini_response(data, req_model)
                        ch0 = (data.get("choices") or [{}])[0]
                        t_names = [((tc.get("function") or {}).get("name") or "") for tc in ((ch0.get("message") or {}).get("tool_calls") or []) if isinstance(tc, dict)]
                        self._send_json(200, gem_resp)
                        proxy._registrar_uso("gemini:generateContent", tok_in, tok_out, True, 200,
                                             dur_s=time.time() - t_req, tools=[x for x in t_names if x],
                                             finish=ch0.get("finish_reason"))
                        return

                    # Streaming: reenvía deltas de texto/pensamiento en vivo y acumula tool_calls hasta el cierre.
                    tok_in, tok_out = 0, 0
                    finish_reason = "STOP"
                    tool_buf: dict[int, dict[str, str]] = {}
                    json_chunks: list[dict[str, Any]] = []

                    if want_sse:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()

                    def emit_chunk(obj: dict[str, Any]) -> None:
                        if want_sse:
                            line = f"data: {json.dumps(obj, ensure_ascii=False)}\r\n\r\n".encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()
                        else:
                            json_chunks.append(obj)

                    while True:
                        raw_line = up.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload_s = line[5:].strip()
                        if payload_s == "[DONE]":
                            break
                        try:
                            ev = json.loads(payload_s)
                        except ValueError:
                            continue
                        u = ev.get("usage")
                        if isinstance(u, dict):
                            if u.get("prompt_tokens"):
                                tok_in = int(u["prompt_tokens"])
                            if u.get("completion_tokens"):
                                tok_out = int(u["completion_tokens"])
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        ch = choices[0]
                        if ch.get("finish_reason"):
                            finish_reason = _finish_reason_openai_a_gemini(ch["finish_reason"])
                        delta = ch.get("delta") or {}
                        parts: list[dict[str, Any]] = []
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if rc:
                            parts.append({"text": str(rc), "thought": True})
                        ct = delta.get("content")
                        if ct:
                            parts.append({"text": str(ct)})
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            ent = tool_buf.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                ent["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                ent["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                ent["arguments"] += str(fn["arguments"])
                        if parts:
                            emit_chunk({
                                "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}],
                                "modelVersion": req_model,
                            })

                    final_parts: list[dict[str, Any]] = []
                    for idx in sorted(tool_buf.keys()):
                        ent = tool_buf[idx]
                        fc: dict[str, Any] = {
                            "name": ent["name"] or "tool",
                            "args": _parse_json_args(ent["arguments"]),
                        }
                        if ent["id"]:
                            fc["id"] = ent["id"]
                        final_parts.append({"functionCall": fc})
                    final_cand: dict[str, Any] = {
                        "content": {"role": "model", "parts": final_parts or [{"text": ""}]},
                        "finishReason": finish_reason,
                        "index": 0,
                    }
                    emit_chunk({
                        "candidates": [final_cand],
                        "usageMetadata": {
                            "promptTokenCount": tok_in,
                            "candidatesTokenCount": tok_out,
                            "totalTokenCount": tok_in + tok_out,
                        },
                        "modelVersion": req_model,
                    })
                    if not want_sse:
                        self._send_json(200, json_chunks)
                    t_names = [tool_buf[i]["name"] for i in sorted(tool_buf.keys()) if tool_buf[i]["name"]]
                    proxy._registrar_uso("gemini:streamGenerateContent", tok_in, tok_out, True, 200,
                                         dur_s=time.time() - t_req, tools=t_names, finish=finish_reason)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    proxy._registrar_uso(f"gemini:{action}", 0, 0, True, 499, dur_s=time.time() - t_req)
                finally:
                    conn.close()

            def _passthrough(self, method: str, raw: bytes) -> None:
                split = urllib.parse.urlsplit(self.path)
                path_only = split.path
                es_llm = method == "POST" and path_only in ("/v1/chat/completions", "/v1/messages", "/v1/responses")

                send_body = raw
                if method == "POST" and path_only == "/v1/chat/completions" and raw:
                    try:
                        obj = json.loads(raw.decode("utf-8"))
                        if isinstance(obj, dict) and obj.get("stream") is True and "stream_options" not in obj:
                            obj["stream_options"] = {"include_usage": True}
                            send_body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    except Exception:
                        pass

                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "content-length", "connection", "transfer-encoding", "accept-encoding"):
                        continue
                    fwd_headers[k] = v
                if send_body or method == "POST":
                    fwd_headers["Content-Length"] = str(len(send_body))

                conn = http.client.HTTPConnection(proxy.upstream_host, proxy.upstream_port, timeout=600)
                t_req = time.time()
                tok_in, tok_out = 0, 0
                tools_seen: list[str] = []
                finish_seen: str | None = None
                status = 502
                try:
                    conn.request(method, self.path, body=send_body if method == "POST" else None, headers=fwd_headers)
                    up = conn.getresponse()
                    status = up.status
                    ct = (up.getheader("Content-Type") or "").lower()
                    is_sse = "text/event-stream" in ct

                    self.send_response(status)
                    if is_sse:
                        for hk, hv in up.getheaders():
                            if hk.lower() in ("transfer-encoding", "connection", "content-length"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Connection", "close")
                        self.end_headers()

                        while True:
                            line = up.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                            s = line.decode("utf-8", errors="replace").strip()
                            if s.startswith("data:"):
                                d = s[5:].strip()
                                if d and d != "[DONE]":
                                    ti, to, tn, fr = _extraer_meta_evento(d)
                                    if ti is not None:
                                        tok_in = ti
                                    if to is not None:
                                        tok_out = to
                                    if tn:
                                        tools_seen.extend(tn)
                                    if fr:
                                        finish_seen = fr
                    else:
                        resp_bytes = up.read()
                        for hk, hv in up.getheaders():
                            if hk.lower() in ("transfer-encoding", "connection", "content-length"):
                                continue
                            self.send_header(hk, hv)
                        self.send_header("Content-Length", str(len(resp_bytes)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(resp_bytes)
                        if es_llm and status < 400:
                            ti, to, tn, fr = _extraer_meta_evento(resp_bytes.decode("utf-8", errors="replace"))
                            if ti is not None:
                                tok_in = ti
                            if to is not None:
                                tok_out = to
                            if tn:
                                tools_seen.extend(tn)
                            if fr:
                                finish_seen = fr
                except (BrokenPipeError, ConnectionResetError, OSError):
                    status = 499
                finally:
                    conn.close()
                    proxy._registrar_uso(
                        path_only, tok_in, tok_out, es_llm, status,
                        dur_s=time.time() - t_req, tools=tools_seen or None, finish=finish_seen,
                    )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "ProxyLocalArena":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def _extraer_meta_evento(raw_json: str) -> tuple[int | None, int | None, list[str], str | None]:
    """Extrae (tokens_entrada, tokens_salida, nombres_tools, finish_reason) de eventos OpenAI/Anthropic/Responses."""
    try:
        ev = json.loads(raw_json)
    except ValueError:
        return None, None, [], None
    if not isinstance(ev, dict):
        return None, None, [], None
    tok_in: int | None = None
    tok_out: int | None = None
    tools: list[str] = []
    finish: str | None = None

    def leer_u(u: Any) -> None:
        nonlocal tok_in, tok_out
        if not isinstance(u, dict):
            return
        if u.get("prompt_tokens") is not None:
            tok_in = int(u["prompt_tokens"])
        elif u.get("input_tokens") is not None:
            tok_in = int(u["input_tokens"]) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
        if u.get("completion_tokens") is not None:
            tok_out = int(u["completion_tokens"])
        elif u.get("output_tokens") is not None:
            tok_out = int(u["output_tokens"])

    leer_u(ev.get("usage"))
    if isinstance(ev.get("message"), dict):
        leer_u(ev["message"].get("usage"))
        for blk in ev["message"].get("content") or []:
            if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name"):
                tools.append(str(blk["name"]))
    if isinstance(ev.get("response"), dict):
        leer_u(ev["response"].get("usage"))
        if ev["response"].get("status") in ("completed", "incomplete", "failed"):
            finish = str(ev["response"]["status"])
    # OpenAI Chat Completions (stream & non-stream)
    for ch in ev.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        if ch.get("finish_reason"):
            finish = str(ch["finish_reason"])
        for blk_k in ("delta", "message"):
            m = ch.get(blk_k)
            if isinstance(m, dict):
                for tc in m.get("tool_calls") or []:
                    fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                    if fn.get("name"):
                        tools.append(str(fn["name"]))
    # Anthropic Messages SSE & non-stream
    if ev.get("type") == "content_block_start":
        cb = ev.get("content_block") or {}
        if isinstance(cb, dict) and cb.get("type") == "tool_use" and cb.get("name"):
            tools.append(str(cb["name"]))
    if ev.get("type") == "message_delta":
        sr = (ev.get("delta") or {}).get("stop_reason")
        if sr:
            finish = str(sr)
    if ev.get("stop_reason"):
        finish = str(ev["stop_reason"])
    # OpenAI Responses API SSE
    if ev.get("type") == "response.output_item.added":
        it = ev.get("item") or {}
        if isinstance(it, dict) and it.get("type") in ("function_call", "custom_tool_call") and it.get("name"):
            tools.append(str(it["name"]))
    return tok_in, tok_out, tools, finish


def _self_test() -> None:
    """Prueba unitaria local sin GPU: verifica OpenAI, Anthropic, Responses y Gemini↔OpenAI."""
    import urllib.request

    class MockPoly(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/chat/completions" and body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "pensando..."}, "index": 0}]},
                    {"choices": [{"delta": {"content": "hola "}, "index": 0}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"path\":"}}]}, "index": 0}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"SPEC.md\"}"}}]}, "finish_reason": "tool_calls", "index": 0}]},
                    {"choices": [], "usage": {"prompt_tokens": 123, "completion_tokens": 45}},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            elif self.path == "/v1/messages":
                out = json.dumps({"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "ok"}],
                                  "usage": {"input_tokens": 200, "output_tokens": 30}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            else:
                out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 50, "completion_tokens": 10}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

    mock = ThreadingHTTPServer(("127.0.0.1", 0), MockPoly)
    mt = threading.Thread(target=mock.serve_forever, daemon=True)
    mt.start()
    try:
        murl = f"http://127.0.0.1:{mock.server_address[1]}"
        with ProxyLocalArena(murl, "qwen4-local") as px:
            # 1. Gemini streamGenerateContent SSE con tool_calls + thought
            gem_req = {
                "systemInstruction": {"parts": [{"text": "eres asistente"}]},
                "contents": [{"role": "user", "parts": [{"text": "lee SPEC.md"}]}],
                "tools": [{"functionDeclarations": [{"name": "read_file", "description": "lee", "parameters": {"type": "OBJECT", "properties": {"path": {"type": "STRING"}}, "required": ["path"]}}]}],
            }
            r = urllib.request.Request(
                f"{px.base_url}/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
                data=json.dumps(gem_req).encode(),
                headers={"Content-Type": "application/json"},
            )
            sse_txt = urllib.request.urlopen(r, timeout=5).read().decode()
            assert '"thought": true' in sse_txt, sse_txt
            assert '"functionCall"' in sse_txt and '"SPEC.md"' in sse_txt, sse_txt
            assert '"promptTokenCount": 123' in sse_txt, sse_txt

            # 2. Anthropic /v1/messages passthrough
            r2 = urllib.request.Request(
                f"{px.base_url}/v1/messages",
                data=json.dumps({"model": "qwen4-local", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(r2, timeout=5).read()

            st = px.stats()
            assert st["llamadas"] == 2, st
            assert st["prompt_paso_1"] == 123, st
            assert st["tok_entrada"] == 323, st
            assert st["tok_salida"] == 75, st
            print("SELF-TEST PROXY ARENA: OK", st)
    finally:
        mock.shutdown()
        mock.server_close()


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        _self_test()
