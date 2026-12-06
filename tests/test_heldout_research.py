"""Held-out `research` (bytedance/deer-flow): node patterns, gold, the adapter's turn against a fake Gateway, and the
container's isolation (needs Docker). Nothing here calls a model."""
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_heldout import check_offline


def _docker() -> bool:
    return shutil.which("docker") is not None and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


docker = pytest.mark.skipif(not _docker(), reason="needs a running Docker engine")


def test_research_offline():
    from arms_benchmark.targets.heldout.research import SYSTEM

    gold = check_offline(SYSTEM, ["Lead Agent", "general-purpose", "Memory Updater", "Summarizer", "Follow-up Suggestions"])
    # ultra mode (the user's choice): start, lead <-> sub-agent, summarizer both ways for each, memory, suggestions
    assert len(gold["connections"]) == 9
    tools = {a["agent_name"]: [t["name"] for t in a["tools"]] for a in gold["agents"]}
    assert {"task", "write_todos"} <= set(tools["Lead Agent"]) and "bash" not in tools["Lead Agent"]
    assert not {"task", "ask_clarification", "present_files", "write_todos"} & set(tools["general-purpose"])
    task = next(c for c in gold["connections"] if c["from"] == "Lead Agent" and c["to"] == "general-purpose")
    assert (task["via_tools"], task["fan_out"]["value"]) == (["task"], "same_role")
    assert "created" not in json.loads((SYSTEM_DIR() / "gold.json").read_text(encoding="utf-8"))  # setup_agent is bootstrap-only


def SYSTEM_DIR():
    from arms_benchmark.targets.heldout import HELDOUT_DIR

    return HELDOUT_DIR / "research"


class FakeGateway:
    """Answers the three Gateway routes the adapter uses, the way DeerFlow does (runs/wait returns the thread state)."""

    def __init__(self, ending="text"):
        self.requests, self.threads = [], {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, body))
                parts = self.path.strip("/").split("/")  # api, threads, [id, runs, wait | id, suggestions]
                if parts == ["api", "threads"]:
                    outer.threads[body["thread_id"]] = []
                    out = {"thread_id": body["thread_id"]}
                elif parts[3:] == ["runs", "wait"]:
                    msgs = outer.threads[parts[2]]
                    msgs += [{**m, "type": "human"} for m in body["input"]["messages"]]
                    if ending == "clarification":
                        msgs += [{"type": "ai", "content": "", "tool_calls": [{"name": "ask_clarification", "args": {}, "id": "c1"}]},
                                 {"type": "tool", "name": "ask_clarification", "content": "Which deer species?", "tool_call_id": "c1"}]
                    else:
                        msgs += [{"type": "ai", "content": "", "tool_calls": [{"name": "web_search", "args": {}, "id": "c1"}]},
                                 {"type": "tool", "name": "web_search", "content": "[results]", "tool_call_id": "c1"},
                                 {"type": "ai", "content": [{"type": "text", "text": "Deer are ruminants."}], "tool_calls": []}]
                    out = {"messages": msgs, "title": "t"}
                else:
                    out = {"suggestions": ["Where do deer live?", "What do deer eat?"]}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_research_turn_keeps_one_thread_per_session_and_sends_what_the_ui_sends():
    from arms_benchmark.targets.heldout import research
    from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR

    fake = FakeGateway()
    svc = type("Svc", (), {"url": fake.url})()
    a, b = research.SYSTEM.new_state(svc), research.SYSTEM.new_state(svc)
    assert a["thread_id"] != b["thread_id"]
    reply = research.SYSTEM.turn(svc, a, "What is a deer?")
    assert reply == MESSAGE_SEPARATOR.join(["Deer are ruminants.", "Where do deer live?\nWhat do deer eat?"])
    research.SYSTEM.turn(svc, a, "And elk?")
    research.SYSTEM.turn(svc, b, "hi")
    paths = [p for p, _ in fake.requests]
    assert paths == ["/api/threads", f"/api/threads/{a['thread_id']}/runs/wait", f"/api/threads/{a['thread_id']}/suggestions",
                     f"/api/threads/{a['thread_id']}/runs/wait", f"/api/threads/{a['thread_id']}/suggestions",
                     "/api/threads", f"/api/threads/{b['thread_id']}/runs/wait", f"/api/threads/{b['thread_id']}/suggestions"]
    run = fake.requests[1][1]
    assert run["assistant_id"] == "lead_agent" and run["config"] == {"recursion_limit": 1000}
    assert {k: run["context"][k] for k in ("mode", "thinking_enabled", "is_plan_mode", "subagent_enabled", "thread_id")} == \
        {"mode": "ultra", "thinking_enabled": True, "is_plan_mode": True, "subagent_enabled": True, "thread_id": a["thread_id"]}
    assert run["context"]["reasoning_effort"] == "high"  # hooks.ts:421-428: ultra's preset when none is chosen
    assert run["input"]["messages"][0]["content"] == [{"type": "text", "text": "What is a deer?"}]
    later = fake.requests[4][1]  # the UI sends the last 6 user and assistant texts of the thread, and n from the config
    assert later["n"] == 3 and later["messages"] == [
        {"role": "user", "content": "What is a deer?"}, {"role": "assistant", "content": "Deer are ruminants."},
        {"role": "user", "content": "And elk?"}, {"role": "assistant", "content": "Deer are ruminants."}]
    fake.server.shutdown()


def test_research_clarification_is_the_reply():
    from arms_benchmark.targets.heldout import research

    fake = FakeGateway(ending="clarification")
    svc = type("Svc", (), {"url": fake.url})()
    reply = research.SYSTEM.turn(svc, research.SYSTEM.new_state(svc), "Tell me about deer")
    assert reply.startswith("Which deer species?")
    fake.server.shutdown()


def test_research_passes_keys_by_name_only(monkeypatch, tmp_path):
    """Keys reach the containers as `-e NAME` from the docker process's environment, never as a value on a command."""
    from arms_benchmark.targets.heldout import research

    calls, envs = [], []

    def fake_docker(*args, env=None):
        calls.append(args)
        envs.append(env or {})
        return "127.0.0.1:4242" if args[0] == "port" else ""

    monkeypatch.setattr(research, "docker", fake_docker)
    monkeypatch.setattr(research, "wait_healthy", lambda url, timeout: None)
    monkeypatch.setattr(research, "forwarder_image", lambda: "heldout-forwarder")
    monkeypatch.setattr(research, "target_env", lambda keys: {k: "secret-" + k for k in keys})
    log = tmp_path / "calls.jsonl"
    svc = research.start_service(1234, log)
    assert svc.url == "http://127.0.0.1:4242"
    flat = " ".join(" ".join(c) for c in calls)
    assert "secret-" not in flat
    fwd = next(c for c in calls if c[0] == "run" and "heldout-forwarder" in c)
    system = next(c for c in calls if c[0] == "run" and research.IMAGE in c)
    assert "OPENAI_API_KEY" in fwd and "TAVILY_API_KEY" not in fwd and f"{log.parent}:/log" in " ".join(fwd)
    assert "TAVILY_API_KEY" in system and "-v" not in system  # no host folder in the system container
    internal = next(c for c in calls if c[:2] == ("network", "create") and "--internal" in c)
    assert system[system.index("--network") + 1] == internal[-1]
    svc.stop()
    assert any(c[:2] == ("rm", "-f") for c in calls) and any(c[:2] == ("network", "rm") for c in calls)


@docker
def test_research_container_reaches_only_the_forwarder(tmp_path):
    """Isolation (no model): from inside the system container the internet is unreachable and the forwarder answers."""
    from arms_benchmark.targets.heldout import research

    log = tmp_path / "calls.jsonl"
    log.touch()
    svc = research.start_service(0, log)
    try:
        probe = ("import sys, urllib.request, urllib.error\n"
                 "def get(u):\n"
                 "    try:\n"
                 "        urllib.request.urlopen(u, timeout=10); return 'ok'\n"
                 "    except urllib.error.HTTPError as e: return f'http {e.code}'\n"
                 "    except Exception as e: return 'fail'\n"
                 "print(get('https://example.com'), get(sys.argv[1]), sep='|')\n")
        out = subprocess.run(["docker", "exec", "-e", "NO_PROXY=*", svc.system, "python", "-c", probe, f"http://{svc.forwarder}:8080/v1/models"],
                             capture_output=True, text=True, timeout=120).stdout.strip()
        assert out == "fail|http 404"  # the forwarder refuses a GET, which shows it is reachable
        with __import__("urllib.request").request.urlopen(svc.url + "/health", timeout=10) as r:
            assert r.status == 200
    finally:
        svc.stop()
    assert subprocess.run(["docker", "inspect", svc.system], capture_output=True).returncode != 0
