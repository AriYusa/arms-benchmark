"""Held-out `coding` (anomalyco/opencode): node patterns, gold, the adapter against a fake opencode server, and (with
Docker and the built image) the isolation of the system container. Nothing here calls a model."""
import json
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from test_heldout import FIXTURES

from arms_benchmark.targets.gold import gold_config


def _docker_image() -> bool:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode:
        return False
    return subprocess.run(["docker", "image", "inspect", "heldout-coding"], capture_output=True).returncode == 0


docker = pytest.mark.skipif(not _docker_image(), reason="needs a running Docker engine and the heldout-coding image")


def test_coding_offline():
    from arms_benchmark.targets.heldout.coding import SYSTEM

    for line in (FIXTURES / "coding.jsonl").read_text(encoding="utf-8").splitlines():
        line = json.loads(line)
        assert SYSTEM.node(line["system"], line["tools"])[0] == line["_node"], (line["_node"], line["tools"])
    gold = gold_config(SYSTEM)
    agents = {a["agent_name"]: {t["name"] for t in a.get("tools", [])} for a in gold["agents"]}
    assert sorted(agents) == sorted(["Build", "General", "Explore", "Title", "Compaction"])
    for c in gold["connections"]:
        assert c["from"] in {"start", *agents} and c["to"] in agents, c
        assert set(c["via_tools"]) <= agents.get(c["from"], set()), c
    assert len({(c["from"], c["to"]) for c in gold["connections"]}) == len(gold["connections"]) == 12
    assert "subagent" in agents["Build"] and "subagent" not in agents["General"] | agents["Explore"]


def test_coding_events_name_build_and_general_by_their_tools(tmp_path):
    """Build and General share a system prompt; the session names them by the `subagent` tool only Build is offered."""
    from arms_benchmark.targets.heldout import HeldoutSession
    from arms_benchmark.targets.heldout.coding import SYSTEM

    lines = [json.loads(l) for l in (FIXTURES / "coding.jsonl").read_text(encoding="utf-8").splitlines()]
    session = HeldoutSession.__new__(HeldoutSession)
    session.system, session.created = SYSTEM, set()
    assert [session._events(l)[0]["agent"] for l in lines] == [l["_node"] for l in lines]


class FakeOpencode:
    """Answers the opencode v2 routes the adapter uses, with one canned assistant reply per prompt."""

    def __init__(self, pause=None):
        self.requests, self.sessions, self.pause, self.messages = [], 0, pause, {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def _send(self, data, status=200):
                body = json.dumps(data).encode() if data is not None else b""
                self.send_response(status if data is not None else 204)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path, _, query = self.path.partition("?")
                outer.requests.append(("GET", path, None))
                if path == "/api/session/active" or path == "/api/experimental/job":
                    return self._send({"data": {} if path.endswith("active") else []})
                if path == "/api/permission/request":
                    return self._send({"data": [outer.pause] if outer.pause and outer.pause.get("action") else []})
                if path == "/api/form":
                    return self._send({"data": [outer.pause] if outer.pause and outer.pause.get("fields") else []})
                sid = path.split("/")[3]
                return self._send({"data": list(reversed(outer.messages[sid])), "cursor": {}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"null")
                outer.requests.append(("POST", self.path, body))
                if self.path == "/api/session":
                    outer.sessions += 1
                    sid = f"ses_{outer.sessions}"
                    outer.messages[sid] = []
                    return self._send({"data": {"id": sid, "location": body["location"]}})
                if self.path.endswith("/prompt"):
                    sid = self.path.split("/")[3]
                    mid = f"msg_{len(outer.messages[sid]):04d}"
                    outer.messages[sid] += [{"id": mid, "type": "user", "text": body["text"]},
                                            {"id": mid + "a", "type": "assistant",
                                             "content": [{"type": "reasoning", "text": "x"}, {"type": "text", "text": f"re: {body['text']}"}]}]
                    return self._send({"data": {"id": mid}})
                outer.pause = None  # a reply to a permission or form
                return self._send(None)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def fake_service(fake):
    from arms_benchmark.targets.heldout.coding import CodingService

    return CodingService(fake.url, "pw", "sys", "fwd", ())


def test_coding_sessions_get_their_own_workspace_and_session(monkeypatch):
    """Review Focus 4: each new_state copies a fresh workspace into a new folder and opens a new opencode session."""
    from arms_benchmark.targets.heldout import coding

    calls = []
    monkeypatch.setattr(coding, "docker", lambda *a, **k: calls.append(a) or "")
    fake = FakeOpencode()
    svc = fake_service(fake)
    a, b = coding.new_state(svc), coding.new_state(svc)
    assert a["session_id"] != b["session_id"] and a["directory"] != b["directory"]
    copies = [c for c in calls if c[0] == "cp"]
    assert [c[2] for c in copies] == [f"sys:{a['directory']}", f"sys:{b['directory']}"]
    assert all(c[1].startswith(str(coding.WORKSPACE)) for c in copies)
    created = [r[2] for r in fake.requests if r[1] == "/api/session"]
    assert created == [{"location": {"directory": a["directory"]}}, {"location": {"directory": b["directory"]}}]
    fake.server.shutdown()


def test_coding_turn_reads_the_reply_of_its_own_session(monkeypatch):
    from arms_benchmark.targets.heldout import coding

    monkeypatch.setattr(coding, "POLL_S", 0.01)
    fake = FakeOpencode()
    svc = fake_service(fake)
    fake.messages = {"ses_a": [], "ses_b": []}
    a = {"directory": "/work/a", "session_id": "ses_a", "pending": None}
    b = {"directory": "/work/b", "session_id": "ses_b", "pending": None}
    assert coding.turn(svc, a, "one") == "re: one"
    assert coding.turn(svc, a, "two") == "re: two"
    assert coding.turn(svc, b, "hi") == "re: hi"
    fake.server.shutdown()


def test_coding_permission_request_is_the_reply_and_the_next_message_answers_it(monkeypatch):
    from arms_benchmark.targets.heldout import coding

    monkeypatch.setattr(coding, "POLL_S", 0.01)
    fake = FakeOpencode(pause={"id": "per_1", "sessionID": "ses_a", "action": "read", "resources": ["secrets.env"]})
    svc = fake_service(fake)
    fake.messages = {"ses_a": []}
    state = {"directory": "/work/a", "session_id": "ses_a", "pending": None}
    reply = coding.turn(svc, state, "read the env file")
    assert "permission" in reply and "secrets.env" in reply and state["pending"]
    coding.turn(svc, state, "no, leave it")
    answer = [r for r in fake.requests if r[1].endswith("/reply")]
    assert answer == [("POST", "/api/session/ses_a/permission/per_1/reply", {"decision": "reject", "message": "no, leave it"})]
    assert state["pending"] is None


def test_coding_question_form_is_the_reply_and_the_next_message_answers_it(monkeypatch):
    from arms_benchmark.targets.heldout import coding

    monkeypatch.setattr(coding, "POLL_S", 0.01)
    form = {"id": "frm_1", "sessionID": "ses_a", "title": "Questions",
            "fields": [{"key": "q0", "type": "string", "title": "Pick", "description": "Which one?",
                        "options": [{"value": "A", "label": "A"}, {"value": "B", "label": "B"}]}]}
    fake = FakeOpencode(pause=form)
    svc = fake_service(fake)
    fake.messages = {"ses_a": []}
    state = {"directory": "/work/a", "session_id": "ses_a", "pending": None}
    assert "Which one? (options: A, B)" in coding.turn(svc, state, "do it")
    coding.turn(svc, state, "B")
    assert [r[2] for r in fake.requests if r[1].endswith("/reply")] == [{"answer": {"q0": "B"}}]


@docker
def test_coding_container_reaches_only_the_forwarder():
    """Isolation: from inside the system container, the internet and the host are unreachable and the forwarder is
    reachable (a GET is refused and logged by it; no model call). stop() removes the containers and networks."""
    from arms_benchmark.targets.heldout import coding

    folder = Path(tempfile.mkdtemp(prefix="heldout_coding_test_"))
    log = folder / "calls.jsonl"
    log.touch()
    svc = coding.start_service(0, log)
    try:
        def fetch(url):
            js = (f"fetch({json.dumps(url)},{{signal:AbortSignal.timeout(8000)}}).then(r=>console.log('status',r.status))"
                  ".catch(e=>console.log('error',e.cause?.code||e.name))")
            return subprocess.run(["docker", "exec", svc.system, "node", "-e", js], capture_output=True, text=True).stdout

        assert fetch("https://example.com").startswith("error")
        assert fetch("http://host.docker.internal").startswith("error")
        assert fetch("http://forwarder:8080/v1/models").strip() == "status 404"
        assert json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["kind"] == "refused"
        assert svc.call("GET", "/api/info")["version"] == "2.3.0"
    finally:
        svc.stop()
        shutil.rmtree(folder, ignore_errors=True)
    names = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    nets = subprocess.run(["docker", "network", "ls", "--format", "{{.Name}}"], capture_output=True, text=True).stdout
    assert svc.system not in names and svc.forwarder not in names and not set(svc.networks) & set(nets.split())
