"""The only way out for a held-out system. Every model call of the system goes to the target model through here, and
becomes one JSON line in the call log, which the adapter turns into events. It runs on the host or in a container
(`python forwarder.py --port P --log FILE`, image built from heldout/forwarder.Dockerfile).

- POST /v1/chat/completions goes through LiteLLM (the harness's version), as the harness's own targets call the model,
  so it reaches the target model on the API LiteLLM picks for it (gpt-6-luna: the Responses API; on chat completions it
  refuses function tools). The answer goes back in chat format. A streamed chat call is asked for its usage.
- POST /v1/responses goes upstream as it is, with the model set to the target chat model; /v1/embeddings with the model
  set to the embedding model.
- The OpenAI key is the forwarder's own (env OPENAI_API_KEY); whatever key the system sends is dropped.
- CONNECT is a tunnel to the search API only (Tavily), logged as a search with no cost. Its traffic is TLS and is not
  read.
- Anything else is refused and logged.

Log line: {"t", "kind": "llm"|"embedding"|"search"|"refused", "path", "model", "system", "tools", "text", "calls",
"tokens": [in, out], "status"}, fields that do not apply left out. No request header is ever written.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_UPSTREAM = "https://api.openai.com"
CHAT_PATHS = ("/v1/chat/completions", "/v1/responses")
EMBED_PATH = "/v1/embeddings"
# not forwarded: hop-by-hop headers, the length (re-sent by http.client), compression (the body is read for the log)
# and any credential the system sends
DROP = {"host", "connection", "transfer-encoding", "keep-alive", "proxy-connection", "content-length", "accept-encoding",
        "authorization", "x-api-key", "openai-organization", "openai-project"}


def _text(content) -> str | None:
    """A message's text: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict)) or None
    return None


def request_facts(path: str, req: dict) -> dict:
    """The system prompt and the tool names offered, from a request body."""
    if path == "/v1/responses":
        system = req.get("instructions")
        items = req.get("input") if isinstance(req.get("input"), list) else []
        tools = [t.get("name") or t.get("type") for t in req.get("tools") or []]
    else:
        system, items = None, req.get("messages") or []
        tools = [(t.get("function") or {}).get("name") or t.get("type") for t in req.get("tools") or []]
    for roles in (("system", "developer"), ("user",)):  # no system prompt (DSPy, some middlewares): the first user message
        if system is None:
            system = next((_text(m.get("content")) for m in items if isinstance(m, dict) and m.get("role") in roles), None)
    return {"system": system, "tools": tools}


def _calls(raw: list[tuple[str, str]]) -> list[dict] | None:
    out = []
    for name, args in raw:
        try:
            parsed = json.loads(args or "{}")
        except ValueError:
            parsed = args
        out.append({"name": name, "args": parsed})
    return out or None


def _responses_reply(r: dict) -> dict:
    text, raw = [], []
    for item in r.get("output") or []:
        if item.get("type") == "message":
            text += [p.get("text") or "" for p in item.get("content") or [] if p.get("type") == "output_text"]
        elif item.get("type") == "function_call":
            raw.append((item.get("name"), item.get("arguments")))
    u = r.get("usage") or {}
    return {"model": r.get("model"), "text": "".join(text) or None, "calls": _calls(raw),
            "tokens": [u.get("input_tokens", 0), u.get("output_tokens", 0)]}


def reply_facts(path: str, body: bytes) -> dict:
    """Model, text, tool calls and tokens of an answer, streamed (server-sent events) or plain JSON."""
    try:
        r = json.loads(body)
    except ValueError:
        r = None
    if isinstance(r, dict):
        if path == "/v1/responses":
            return _responses_reply(r)
        u = r.get("usage") or {}
        tokens = [u.get("prompt_tokens", 0), u.get("completion_tokens", 0)]
        if path == EMBED_PATH:
            return {"model": r.get("model"), "tokens": tokens}
        m = ((r.get("choices") or [{}])[0]).get("message") or {}
        raw = [((c.get("function") or {}).get("name"), (c.get("function") or {}).get("arguments")) for c in m.get("tool_calls") or []]
        return {"model": r.get("model"), "text": _text(m.get("content")), "calls": _calls(raw), "tokens": tokens}
    model, text, tokens, calls = None, [], [0, 0], {}
    for line in body.splitlines():
        if not line.startswith(b"data:"):
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue
        if event.get("type") == "response.completed":  # responses API: the last event holds the whole answer
            return _responses_reply(event.get("response") or {})
        model = event.get("model") or model
        if u := event.get("usage"):
            tokens = [u.get("prompt_tokens", 0), u.get("completion_tokens", 0)]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            text.append(delta.get("content") or "")
            for c in delta.get("tool_calls") or []:
                name, args = calls.get(c.get("index", 0), ("", ""))
                f = c.get("function") or {}
                calls[c.get("index", 0)] = (name + (f.get("name") or ""), args + (f.get("arguments") or ""))
    return {"model": model, "text": "".join(text) or None, "calls": _calls([calls[i] for i in sorted(calls)]), "tokens": tokens}


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "Forwarder"

    def _log(self, entry: dict) -> None:
        line = json.dumps({"t": time.time(), **{k: v for k, v in entry.items() if v is not None}}, ensure_ascii=False)
        with self.server.log_lock, open(self.server.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _refuse(self, status: int, path: str) -> None:
        self._log({"kind": "refused", "path": path, "status": status})
        body = json.dumps({"error": {"message": f"held-out forwarder: {self.command} {path} is not allowed"}}).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_CONNECT(self) -> None:
        if self.path not in self.server.allow_connect:
            self.close_connection = True
            return self._refuse(403, self.path)
        host, _, port = self.path.rpartition(":")
        try:
            remote = socket.create_connection((host, int(port)), timeout=30)
        except OSError:
            self.close_connection = True
            return self._refuse(502, self.path)
        self._log({"kind": "search", "path": self.path, "status": 200})
        self.send_response(200, "Connection established")
        self.end_headers()
        self.close_connection = True
        remote.settimeout(None)
        self.connection.settimeout(None)
        back = threading.Thread(target=_pipe, args=(remote, self.connection), daemon=True)
        back.start()
        _pipe(self.connection, remote)
        back.join()
        remote.close()

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path not in (*CHAT_PATHS, EMBED_PATH):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            return self._refuse(404, path)
        req = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        kind = "embedding" if path == EMBED_PATH else "llm"
        req["model"] = self.server.embed_model if kind == "embedding" else self.server.chat_model
        if path == "/v1/chat/completions" and req.get("stream"):
            req["stream_options"] = {**(req.get("stream_options") or {}), "include_usage": True}
        status, headers, chunks = (self._through_litellm(req) if path == "/v1/chat/completions" else self._raw(req))
        self.send_response(status)
        for k, v in headers:
            if k.lower() not in DROP:
                self.send_header(k, v)
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        seen = b""
        for chunk in chunks:
            seen += chunk
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
        facts = request_facts(path, req) if kind == "llm" else {}
        if status == 200:
            facts |= reply_facts(path, seen)
        self._log({"kind": kind, "path": path, **facts, "status": status})  # before the reply ends, so a caller sees it
        self.wfile.write(b"0\r\n\r\n")

    def _raw(self, req: dict):
        """Forward the request upstream as it is (responses, embeddings)."""
        headers = {k: v for k, v in self.headers.items() if k.lower() not in DROP}
        headers["authorization"] = f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"
        up = self.server.upstream
        conn = (http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection)(up.netloc, timeout=600)
        conn.request("POST", up.path.rstrip("/") + self.path, json.dumps(req).encode(), headers)
        r = conn.getresponse()

        def chunks():
            while chunk := r.read1(65536):
                yield chunk
            conn.close()

        return r.status, r.getheaders(), chunks()

    def _through_litellm(self, req: dict):
        """A chat call goes through LiteLLM, as the harness's own targets call the model. With the real upstream it gets
        no api_base, so LiteLLM itself picks the API for the model (for gpt-6-luna the Responses API, which, unlike chat
        completions, accepts function tools at the default reasoning effort). The answer goes back in chat format."""
        import litellm  # only here: the stdlib part of this file also runs where LiteLLM is not needed

        kw = {k: v for k, v in req.items() if k != "model"}
        if self.server.upstream.geturl() != DEFAULT_UPSTREAM:  # tests: a fake upstream
            kw["api_base"] = self.server.upstream.geturl().rstrip("/") + "/v1"
        try:
            r = litellm.completion(model=f"openai/{req['model']}", api_key=os.environ.get("OPENAI_API_KEY", ""),
                                   drop_params=True, **kw)
        except Exception as e:  # noqa: BLE001 - an API error is the caller's to see, with its status
            body = json.dumps({"error": {"message": str(e), "type": type(e).__name__}}).encode()
            return getattr(e, "status_code", None) or 500, [("content-type", "application/json")], iter([body])
        if not req.get("stream"):
            return 200, [("content-type", "application/json")], iter([r.model_dump_json(exclude_none=True).encode()])

        def chunks():
            for c in r:
                yield b"data: " + c.model_dump_json(exclude_none=True).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"

        return 200, [("content-type", "text/event-stream")], chunks()

    def do_GET(self) -> None:
        self._refuse(404, self.path.split("?")[0])

    do_PUT = do_PATCH = do_DELETE = do_HEAD = do_GET

    def log_message(self, *args):  # the call log is enough
        pass


class Forwarder(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, log: Path, upstream: str, chat_model: str, embed_model: str, allow_connect: tuple[str, ...],
                 host: str = "127.0.0.1"):
        super().__init__((host, port), Handler)
        self.log, self.log_lock = Path(log), threading.Lock()
        self.upstream, self.chat_model, self.embed_model = urlsplit(upstream), chat_model, embed_model
        self.allow_connect = allow_connect

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a client closing its idle connection is normal
            super().handle_error(request, client_address)


def run(port: int, log: Path, upstream: str = DEFAULT_UPSTREAM, chat_model: str = "gpt-6-luna",
        embed_model: str = "text-embedding-3-small", allow_connect: tuple[str, ...] = ("api.tavily.com:443",)) -> Forwarder:
    """Start a forwarder in a thread on 127.0.0.1 (port 0: any free port, see `server_address`). Call `shutdown()` to stop."""
    srv = Forwarder(port, log, upstream, chat_model, embed_model, allow_connect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":  # inside a container: listen on every interface of its networks
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--chat-model", default="gpt-6-luna")
    a = ap.parse_args()
    Forwarder(a.port, a.log, DEFAULT_UPSTREAM, a.chat_model, "text-embedding-3-small", ("api.tavily.com:443",),
              host="0.0.0.0").serve_forever()
