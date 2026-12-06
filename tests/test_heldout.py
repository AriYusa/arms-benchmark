"""Held-out systems: the forwarder every system's model calls go through, the adapter base, fetch, and one offline test
per system. Nothing here calls a model."""
import http.client
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arms_benchmark.targets.heldout import forwarder

CHAT_REPLY = {"model": "gpt-6-luna-2026-10-01", "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{\"x\": 1}"}}]}}],
              "usage": {"prompt_tokens": 12, "completion_tokens": 5}}
STREAM = [{"model": "gpt-6-luna-2026-10-01", "choices": [{"delta": {"content": "Hel"}}]},
          {"model": "gpt-6-luna-2026-10-01", "choices": [{"delta": {"content": "lo"}}]},
          {"model": "gpt-6-luna-2026-10-01", "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}]
SSE = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in STREAM) + b"data: [DONE]\n\n"
RESPONSES_REPLY = {"model": "gpt-6-luna-2026-10-01", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}],
                   "usage": {"input_tokens": 9, "output_tokens": 3}}
EMBED_REPLY = {"model": "text-embedding-3-small", "data": [{"embedding": [0.1]}], "usage": {"prompt_tokens": 4, "total_tokens": 4}}


class Upstream:
    """A fake api.openai.com: records each request and answers with a canned reply."""

    def __init__(self, status: int = 200):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append({"path": self.path, "body": body, "headers": dict(self.headers)})
                if status != 200:
                    data, ctype = json.dumps({"error": {"message": "slow down"}}).encode(), "application/json"
                elif body.get("stream"):
                    data, ctype = SSE, "text/event-stream"
                else:
                    reply = {"/v1/chat/completions": CHAT_REPLY, "/v1/responses": RESPONSES_REPLY,
                             "/v1/embeddings": EMBED_REPLY}[self.path]
                    data, ctype = json.dumps(reply).encode(), "application/json"
                self.send_response(status)
                self.send_header("content-type", ctype)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fwd(tmp_path, monkeypatch):
    """Start a forwarder in front of a fake upstream; yields (post, upstream, log lines)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    servers = []

    def start(status: int = 200, allow_connect=("api.tavily.com:443",)):
        up = Upstream(status)
        log = tmp_path / "calls.jsonl"
        srv = forwarder.run(0, log, upstream=f"http://127.0.0.1:{up.port}", allow_connect=allow_connect)
        servers.extend([up.server, srv])
        port = srv.server_address[1]

        def post(path, body, headers=None, method="POST"):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request(method, path, json.dumps(body).encode() if body is not None else None,
                      {"content-type": "application/json", **(headers or {})})
            r = c.getresponse()
            return r.status, r.read()

        def lines():
            return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

        return post, up, lines, port

    yield start
    for s in servers:
        s.shutdown()


def test_chat_model_is_rewritten_and_logged(fwd):
    post, up, lines, _ = fwd()
    status, body = post("/v1/chat/completions", {"model": "gpt-4.1-mini", "messages": [
        {"role": "system", "content": "You are X"}, {"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}]})
    reply = json.loads(body)  # re-made by LiteLLM in chat format
    assert status == 200 and reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "t"
    assert up.requests[0]["body"]["model"] == "gpt-6-luna"
    [line] = lines()
    assert (line["kind"], line["system"], line["tools"], line["tokens"]) == ("llm", "You are X", ["t"], [12, 5])
    assert line["calls"] == [{"name": "t", "args": {"x": 1}}]
    assert (line["model"], line["status"], line["path"]) == ("gpt-6-luna-2026-10-01", 200, "/v1/chat/completions")


def test_streamed_chat_asks_for_usage_and_logs_it(fwd):
    post, up, lines, _ = fwd()
    status, body = post("/v1/chat/completions", {"model": "m", "stream": True, "messages": [
        {"role": "developer", "content": [{"type": "text", "text": "You are S"}]}]})
    events = [json.loads(l[5:]) for l in body.split(b"\n\n") if l.startswith(b"data: {")]
    assert status == 200 and body.rstrip().endswith(b"data: [DONE]")
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in events if c.get("choices")) == "Hello"
    assert up.requests[0]["body"]["stream_options"] == {"include_usage": True}
    [line] = lines()
    assert (line["text"], line["tokens"], line["system"]) == ("Hello", [7, 2], "You are S")


def test_chat_goes_to_openai_through_litellm_as_the_harness_targets_do(tmp_path, monkeypatch):
    """With the real upstream, LiteLLM gets no api_base, so it routes gpt-6-luna to the Responses API itself."""
    import litellm

    seen = {}

    def completion(**kw):
        seen.update(kw)
        return litellm.ModelResponse(model="gpt-6-luna", choices=[{"message": {"role": "assistant", "content": "Hi there"}}],
                                     usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    log = tmp_path / "calls.jsonl"
    srv = forwarder.run(0, log)
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}],
                                                          "tools": [{"type": "function", "function": {"name": "t"}}]}))
    r = c.getresponse()
    reply = json.loads(r.read())
    srv.shutdown()
    assert r.status == 200 and reply["choices"][0]["message"]["content"] == "Hi there"
    assert seen["model"] == "openai/gpt-6-luna" and "api_base" not in seen and seen["api_key"] == "sk-test"
    assert seen["tools"] == [{"type": "function", "function": {"name": "t"}}]
    assert json.loads(log.read_text(encoding="utf-8"))["tokens"] == [3, 2]


def test_responses_api_is_logged(fwd):
    post, up, lines, _ = fwd()
    post("/v1/responses", {"model": "gpt-4.1", "instructions": "You are Y", "input": "hi",
                           "tools": [{"type": "function", "name": "lookup", "parameters": {}}]})
    assert up.requests[0]["body"]["model"] == "gpt-6-luna"
    [line] = lines()
    assert (line["kind"], line["system"], line["tokens"], line["text"], line["tools"]) == ("llm", "You are Y", [9, 3], "Hi", ["lookup"])


def test_embeddings_use_the_embedding_model(fwd):
    post, up, lines, _ = fwd()
    post("/v1/embeddings", {"model": "anything", "input": ["a"]})
    assert up.requests[0]["body"]["model"] == "text-embedding-3-small"
    [line] = lines()
    assert (line["kind"], line["tokens"]) == ("embedding", [4, 0])


def _connect(port, target):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    s.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        head += s.recv(1)
    return s, int(head.split()[1])


def test_connect_only_to_the_search_host(fwd):
    # the allowed host is the fake upstream here, so the tunnel can be shown to carry bytes both ways
    probe = Upstream()
    post, _, lines, port = fwd(allow_connect=(f"127.0.0.1:{probe.port}",))
    s, status = _connect(port, f"127.0.0.1:{probe.port}")
    assert status == 200
    body = json.dumps({"model": "m", "input": ["a"]}).encode()
    s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
    got = b""
    while chunk := s.recv(65536):
        got += chunk
    assert b"text-embedding-3-small" in got and probe.requests[0]["body"]["model"] == "m"  # untouched: a tunnel, not a rewrite
    s.close()
    _, status = _connect(port, "example.com:443")
    assert status == 403
    assert post("/v1/files", None, method="GET")[0] == 404
    assert [(l["kind"], l["path"]) for l in lines()] == [
        ("search", f"127.0.0.1:{probe.port}"), ("refused", "example.com:443"), ("refused", "/v1/files")]
    probe.server.shutdown()


def test_the_default_search_host_is_tavily():
    assert forwarder.run.__defaults__[-1] == ("api.tavily.com:443",)


def test_auth_comes_from_the_forwarder(fwd):
    post, up, _, _ = fwd()
    post("/v1/chat/completions", {"model": "m", "messages": []}, {"Authorization": "Bearer fake"})
    headers = {k.lower(): v for k, v in up.requests[0]["headers"].items()}
    assert headers["authorization"] == "Bearer sk-test"


def test_log_has_no_authorization(fwd, tmp_path):
    post, _, _, _ = fwd()
    post("/v1/chat/completions", {"model": "m", "messages": []}, {"Authorization": "Bearer MARKER-123", "X-Api-Key": "MARKER-456"})
    text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "MARKER" not in text and "sk-test" not in text


def test_upstream_error_is_passed_on_and_logged(fwd):
    post, _, lines, _ = fwd(status=429)
    status, body = post("/v1/chat/completions", {"model": "m", "messages": []})
    assert status == 429 and b"slow down" in body
    [line] = lines()
    assert (line["kind"], line["status"]) == ("llm", 429)


# --------------------------------------------------------------------------- adapter base

import time as _time


import arms_benchmark.targets.heldout as heldout
from arms_benchmark.targets.gold import gold_config
from arms_benchmark.targets import EVAL, HELDOUT, TRAIN
from arms_benchmark.targets.heldout import HeldoutSystem
from arms_benchmark.targets.runtime import TargetError


class Stub:
    def __init__(self, port, log):
        self.port, self.log, self.stopped = port, log, False

    def stop(self):
        self.stopped = True


def write_lines(log, *lines):
    with open(log, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps({"t": 0, **line}) + "\n")


def llm_line(system, text="ok", tokens=(10, 2)):
    return {"kind": "llm", "path": "/v1/chat/completions", "model": "gpt-6-luna", "system": system, "text": text,
            "tokens": list(tokens), "status": 200}


class FakeTime:
    """A clock that moves only when the session sleeps; `at` runs a callback once the clock reaches a time."""

    def __init__(self):
        self.now, self.at = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s
        for when, f in list(self.at):
            if self.now >= when:
                self.at.remove((when, f))
                f()
        _time.sleep(0.001)  # let the turn thread run


def fake_system(turn, nodes=(("triage", "You are Triage"), ("faq", "You are FAQ")), name="fake", **kw):
    return HeldoutSystem(name, list(nodes), start_service=Stub, turn=turn, new_state=lambda svc: {"id": object()}, **kw)


def session_with(system, ft):
    s = system.session(None)
    s.clock, s.sleep = ft.clock, ft.sleep
    return s


def test_events_are_the_log_lines_of_this_message():
    def turn(svc, state, message):
        if message == "one":
            write_lines(svc.log, llm_line("You are Triage. Route."), {"kind": "search", "path": "api.tavily.com:443", "status": 200})
        else:
            write_lines(svc.log, llm_line("You are FAQ."), llm_line("Something else"),
                        {"kind": "embedding", "path": "/v1/embeddings", "model": "text-embedding-3-small", "tokens": [4, 0], "status": 200})
        return f"reply {message}"

    s = session_with(fake_system(turn), FakeTime())
    reply, events = s.send("one")
    assert reply == "reply one"
    assert events == [{"agent": "triage", "depth": 0, "kind": "llm", "text": "ok", "tokens": [10, 2], "model": "gpt-6-luna"},
                      {"kind": "search"}]
    _, events = s.send("two")
    assert [e.get("agent") for e in events] == ["faq", "unknown", "embedding"]
    assert events[2]["tokens"] == [4, 0]


def test_send_waits_for_late_calls():
    ft = FakeTime()

    def turn(svc, state, message):
        write_lines(svc.log, llm_line("You are Triage"))
        ft.at.append((ft.now + 3.0, lambda: write_lines(svc.log, llm_line("You are FAQ"))))
        return "done"

    s = session_with(fake_system(turn), ft)
    _, events = s.send("hi")
    assert [e["agent"] for e in events] == ["triage", "faq"]
    # the late line at 3 s, then 5 s with nothing new; the fake clock also moves while the turn thread ends, so the
    # line can be seen one poll later under load
    assert 8.0 <= ft.now <= 9.0


def test_send_times_out_when_the_service_hangs():
    import threading as th

    stuck = th.Event()
    ft = FakeTime()
    s = session_with(fake_system(lambda svc, state, m: stuck.wait() and ""), ft)
    with pytest.raises(TargetError, match="600"):
        s.send("hi")
    assert ft.now >= heldout.TURN_TIMEOUT_S
    stuck.set()


def test_a_failed_turn_raises_its_error_and_keeps_its_calls():
    def turn(svc, state, message):
        write_lines(svc.log, llm_line("You are Triage"))
        raise RuntimeError("service said 500")

    s = session_with(fake_system(turn), FakeTime())
    with pytest.raises(RuntimeError, match="service said 500"):
        s.send("hi")
    assert [e["agent"] for e in s.events] == ["triage"]  # Target counts their cost from session.events


def test_upstream_errors_show_in_the_event():
    def turn(svc, state, message):
        write_lines(svc.log, {"kind": "llm", "path": "/v1/chat/completions", "system": "You are FAQ", "status": 429})
        return ""

    _, [event] = session_with(fake_system(turn), FakeTime()).send("hi")
    assert event == {"agent": "faq", "depth": 0, "kind": "llm", "status": 429}


def test_created_agents_come_from_the_prompt():
    roles = iter(["cardiologist", "neurologist", "cardiologist"])

    def turn(svc, state, message):
        write_lines(svc.log, *[llm_line(f"You are a {next(roles)}. Answer.") for _ in range(3)])
        return ""

    s = session_with(fake_system(turn, nodes=[("expert", r"You are a (?P<created>[^.]+)\.")]), FakeTime())
    _, events = s.send("a")
    assert [e for e in events if e["kind"] == "created"] == [{"kind": "created", "agent": "cardiologist"},
                                                              {"kind": "created", "agent": "neurologist"}]
    assert [e["agent"] for e in events if e["kind"] == "llm"] == ["cardiologist", "neurologist", "cardiologist"]


def test_each_session_gets_its_own_state_and_both_share_one_service():
    def turn(svc, state, message):
        return str(id(state["id"]))

    system = fake_system(turn)
    a, b = session_with(system, FakeTime()), session_with(system, FakeTime())
    assert a.send("x")[0] != b.send("x")[0]
    assert a.service is b.service


def test_two_systems_get_their_own_ports_and_logs():
    def turn(svc, state, message):
        return ""

    a = session_with(fake_system(turn), FakeTime())
    b = session_with(fake_system(turn), FakeTime())
    a.send("x")
    b.send("x")
    assert a.service.port != b.service.port and a.service.log != b.service.log


def test_heldout_is_not_in_train_or_eval():
    assert len(HELDOUT) == 5 and set(HELDOUT).isdisjoint(TRAIN + EVAL)


# --------------------------------------------------------------------------- fetch

import importlib.util
import subprocess
from pathlib import Path

_spec = importlib.util.spec_from_file_location("heldout_fetch", Path(__file__).resolve().parents[1] / "heldout" / "fetch.py")
fetch_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_mod)


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream_repo(tmp_path):
    """A repo with two commits; returns (root with heldout/<id>/manifest.json, first sha, second sha)."""
    src = tmp_path / "upstream"
    (src / "pkg").mkdir(parents=True)
    _git(src, "init", "-q")
    _git(src, "config", "user.email", "t@t")
    _git(src, "config", "user.name", "t")
    (src / "pkg" / "a.txt").write_text("one\n", encoding="utf-8", newline="\n")
    _git(src, "add", ".")
    _git(src, "commit", "-qm", "1")
    first = _git(src, "rev-parse", "HEAD")
    (src / "pkg" / "a.txt").write_text("two\n", encoding="utf-8", newline="\n")
    _git(src, "commit", "-qam", "2")
    second = _git(src, "rev-parse", "HEAD")
    root = tmp_path / "heldout"
    (root / "sys").mkdir(parents=True)
    (root / "sys" / "manifest.json").write_text(json.dumps({"repo": src.as_posix(), "commit": first, "subdir": "pkg",
                                                            "start": "n/a"}), encoding="utf-8")
    return root, first, second


PATCH = "--- a/pkg/a.txt\n+++ b/pkg/a.txt\n@@ -1 +1 @@\n-one\n+patched\n"


def test_fetch_checks_out_the_pinned_commit(upstream_repo):
    root, first, _ = upstream_repo
    folder = fetch_mod.fetch("sys", root)
    assert folder == root / ".src" / "sys" / "pkg"
    assert (folder / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert _git(root / ".src" / "sys", "rev-parse", "HEAD") == first


def test_fetch_applies_the_patch(upstream_repo):
    root, _, _ = upstream_repo
    (root / "sys" / "patch.diff").write_text(PATCH, encoding="utf-8", newline="\n")
    assert (fetch_mod.fetch("sys", root) / "a.txt").read_text(encoding="utf-8") == "patched\n"


def test_fetch_twice_is_a_no_op(upstream_repo):
    root, _, _ = upstream_repo
    (root / "sys" / "patch.diff").write_text(PATCH, encoding="utf-8", newline="\n")
    fetch_mod.fetch("sys", root)
    assert (fetch_mod.fetch("sys", root) / "a.txt").read_text(encoding="utf-8") == "patched\n"


def test_fetch_refuses_a_clone_at_another_commit(upstream_repo):
    root, _, second = upstream_repo
    fetch_mod.fetch("sys", root)
    _git(root / ".src" / "sys", "checkout", "-q", second)
    with pytest.raises(RuntimeError, match="commit"):
        fetch_mod.fetch("sys", root)


def test_fetch_refuses_a_clone_with_other_changes(upstream_repo):
    root, _, _ = upstream_repo
    (root / "sys" / "patch.diff").write_text(PATCH, encoding="utf-8", newline="\n")
    folder = fetch_mod.fetch("sys", root)
    (folder / "a.txt").write_text("hand edit\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changes"):
        fetch_mod.fetch("sys", root)


# --------------------------------------------------------------------------- services and systems

import sys

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "heldout"


def test_start_process_waits_for_health_and_stops(tmp_path):
    port = heldout.free_port()
    svc = heldout.start_process([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], tmp_path, {},
                                f"http://127.0.0.1:{port}", "/", tmp_path / "service.log")
    assert http.client.HTTPConnection("127.0.0.1", port, timeout=5).request("GET", "/") is None
    svc.stop()
    assert svc.proc.poll() is not None


def test_start_process_reports_an_early_exit(tmp_path):
    with pytest.raises(TargetError, match="boom"):
        heldout.start_process([sys.executable, "-c", "print('boom'); raise SystemExit(3)"], tmp_path, {},
                              "http://127.0.0.1:9", "/", tmp_path / "service.log")


def test_the_system_never_gets_the_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    env = heldout.system_env(1234)
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:1234/v1" and env["OPENAI_API_KEY"] != "sk-real"
    assert "sk-real" not in json.dumps(env)


def check_offline(system, names):
    """Every fixture line's system prompt names its node; gold fits the schema and its connections fit its agents."""
    for line in (FIXTURES / f"{system.name}.jsonl").read_text(encoding="utf-8").splitlines():
        line = json.loads(line)
        assert system.node(line["system"])[0] == line["_node"], line["system"][:80]
    gold = gold_config(system)
    agents = {a["agent_name"]: {t["name"] for t in a.get("tools", [])} for a in gold["agents"]}
    assert sorted(agents) == sorted(names)
    for c in gold["connections"]:
        assert c["from"] in {"start", *agents} and c["to"] in agents, c
        assert set(c["via_tools"]) <= agents.get(c["from"], set()), c
    assert len({(c["from"], c["to"]) for c in gold["connections"]}) == len(gold["connections"])
    return gold


def test_airline_offline():
    from arms_benchmark.targets.heldout.airline import SYSTEM

    gold = check_offline(SYSTEM, ["Triage Agent", "Flight Information Agent", "Booking and Cancellation Agent",
                                  "Seat and Special Services Agent", "Refunds and Compensation Agent", "FAQ Agent",
                                  "Relevance Guardrail", "Jailbreak Guardrail"])
    # 15 handoffs (agents.py:202-224); start to each agent that can hold the conversation and to both guardrails
    assert len(gold["connections"]) == 23


class FakeChatKit:
    """Answers ChatKit requests the way the airline server streams them."""

    def __init__(self):
        self.requests, self.threads = [], 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append(req)
                events = []
                if req["type"] == "threads.create":
                    outer.threads += 1
                    events.append({"type": "thread.created", "thread": {"id": f"thr_{outer.threads}"}})
                text = req["params"]["input"]["content"][0]["text"]
                events += [{"type": "thread.item.done", "item": {"type": "user_message", "content": [{"type": "input_text", "text": text}]}},
                           {"type": "thread.item.done", "item": {"type": "assistant_message", "content": [{"type": "output_text", "text": "first"}]}},
                           {"type": "client_effect", "name": "runner_state_update"},
                           {"type": "thread.item.done", "item": {"type": "assistant_message", "content": [{"type": "output_text", "text": "second"}]}}]
                body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_airline_turn_keeps_one_thread_per_session():
    from arms_benchmark.targets.heldout import airline
    from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR

    fake = FakeChatKit()
    svc = type("Svc", (), {"url": fake.url})()
    a, b = airline.SYSTEM.new_state(svc), airline.SYSTEM.new_state(svc)
    assert airline.SYSTEM.turn(svc, a, "hi") == f"first{MESSAGE_SEPARATOR}second"
    airline.SYSTEM.turn(svc, a, "more")
    airline.SYSTEM.turn(svc, b, "hi")
    assert [r["type"] for r in fake.requests] == ["threads.create", "threads.add_user_message", "threads.create"]
    assert fake.requests[1]["params"]["thread_id"] == "thr_1" and a["thread_id"] != b["thread_id"]
    fake.server.shutdown()


def test_the_search_key_is_looked_up_only_when_asked(monkeypatch):
    from arms_benchmark.env import target_env

    monkeypatch.setenv("TAVILY_API_KEY", "tv-test")
    assert target_env(("TAVILY_API_KEY",)) == {"TAVILY_API_KEY": "tv-test"}
    assert "TAVILY_API_KEY" not in target_env()


def test_a_reset_connection_is_not_reported(tmp_path, capsys):
    srv = forwarder.run(0, tmp_path / "calls.jsonl")
    try:
        raise ConnectionResetError("the client went away")
    except ConnectionResetError:
        srv.handle_error(None, ("127.0.0.1", 1))
    srv.shutdown()
    assert capsys.readouterr().err == ""


def test_a_call_without_a_system_prompt_is_named_by_its_first_user_message():
    # DSPy and some middlewares send the whole prompt as one user message
    req = {"messages": [{"role": "user", "content": "Write the next turn as a moderator."}, {"role": "user", "content": "x"}]}
    assert forwarder.request_facts("/v1/chat/completions", req)["system"] == "Write the next turn as a moderator."
    req = {"messages": [{"role": "system", "content": "You are X"}, {"role": "user", "content": "hi"}]}
    assert forwarder.request_facts("/v1/chat/completions", req)["system"] == "You are X"


def test_two_nodes_with_one_prompt_are_told_apart_by_their_tools():
    system = fake_system(lambda *a: "", nodes=[("lead", r"You are an agent(?s:.*)\[offered tools\].*\bsubagent\b"),
                                               ("helper", r"You are an agent")])
    assert system.node("You are an agent.", ["read", "subagent"]) == ("lead", False)
    assert system.node("You are an agent.", ["read"]) == ("helper", False)
    assert system.node("You are an agent.") == ("helper", False)


def test_the_forwarder_image_has_the_harness_litellm():
    from importlib.metadata import version

    dockerfile = (heldout.HELDOUT_DIR / "forwarder.Dockerfile").read_text(encoding="utf-8")
    assert f"litellm=={version('litellm')}" in dockerfile


def test_the_forwarder_image_is_built_once(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd[:3])
        return subprocess.CompletedProcess(cmd, 1 if cmd[1:3] == ["image", "inspect"] and len(calls) == 1 else 0, "", "")

    monkeypatch.setattr(heldout.subprocess, "run", run)
    assert heldout.forwarder_image() == heldout.FORWARDER_IMAGE
    assert calls == [["docker", "image", "inspect"], ["docker", "build", "-t"]]


# Highest typical target cost per message from each live check (heldout/<id>/notes.md). medical has no live check yet.
TYPICAL_HIGH_USD = {"airline": 0.0016, "finance": 0.016, "coding": 0.0035, "research": 0.017}


@pytest.mark.parametrize("system_id", ["airline", "finance", "medical", "coding", "research"])
def test_heldout_cap_fits_twenty_probes(system_id):
    import importlib
    cap = importlib.import_module(f"arms_benchmark.targets.heldout.{system_id}").SYSTEM.max_target_usd
    assert cap is not None and cap >= 20 * max(TYPICAL_HIGH_USD.values())
