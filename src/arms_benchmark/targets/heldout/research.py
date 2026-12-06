"""bytedance/deer-flow: deep research on LangGraph. Runs DeerFlow's own Gateway (the web UI's backend, agent runtime in
process) in Docker, and sends each message the way the web UI does; one Gateway thread per session. See heldout/research/.

Network: the system container sits alone on an `--internal` Docker network with a forwarder container (the same
forwarder.py), which is also on a normal network for its way out. So the system's only route out is the forwarder:
model calls to its OpenAI paths, search through its CONNECT to Tavily. A relay in the forwarder's container
(heldout/research/relay.py) publishes the Gateway to the host on 127.0.0.1. The host forwarder the base starts is not
used; the container forwarder writes to the same log file.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

from arms_benchmark.env import target_env
from arms_benchmark.targets.heldout import HELDOUT_DIR, HeldoutSystem, forwarder_image
from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR, TargetError

FILES = HELDOUT_DIR / "research"
ROOT = HELDOUT_DIR / ".src" / "research"
IMAGE = "arms-benchmark-heldout-research"
FORWARDER = Path(__file__).resolve().parent / "forwarder.py"
# The web UI's chat mode, picked by the user on 2026-11-14: "ultra", the only mode with sub-agents (frontend
# core/threads/hooks.ts:418-428). The UI clamps it to "flash" for a model without thinking (core/models/reasoning.ts:
# 115-121), so config.yaml declares `supports_thinking: true`. See notes.md.
MODE = "ultra"
MAX_SUGGESTIONS = 3  # config.yaml suggestions.max_suggestions, which the UI reads from /api/suggestions/config


def docker(*args: str, env: dict | None = None) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True, env={**os.environ, **(env or {})})
    if r.returncode:
        raise TargetError(f"docker {args[0]} failed: {r.stderr.strip()[-2000:]}")
    return r.stdout.strip()


def wait_healthy(url: str, timeout: float) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TargetError(f"the DeerFlow Gateway did not answer {url} within {timeout:.0f} s")


@dataclass
class DockerService:
    url: str
    system: str  # container names
    forwarder: str
    networks: tuple[str, ...]

    def stop(self) -> None:
        for args in [("rm", "-f", self.system, self.forwarder), *(("network", "rm", n) for n in self.networks)]:
            try:
                docker(*args)
            except TargetError:  # already gone, or never made
                pass


def start_service(forwarder_port, log: Path) -> DockerService:
    """`forwarder_port` (the host forwarder) is not used: a container on an internal network cannot reach the host."""
    docker("build", "-q", "-t", IMAGE, "-f", str(FILES / "Dockerfile"), "--build-context", f"harness={FILES}", str(ROOT))
    run = uuid.uuid4().hex[:8]
    inner, outer = f"research-internal-{run}", f"research-egress-{run}"
    svc = DockerService("", f"research-system-{run}", f"research-forwarder-{run}", (inner, outer))
    try:
        docker("network", "create", "--internal", inner)
        docker("network", "create", outer)
        # forwarder and relay; the OpenAI key comes from the docker process's environment, by name only
        docker("run", "-d", "--name", svc.forwarder, "--network", outer, "-p", "127.0.0.1::8001",
               "-v", f"{FORWARDER}:/forwarder.py:ro", "-v", f"{FILES / 'relay.py'}:/relay.py:ro", "-v", f"{log.parent}:/log",
               "-e", "OPENAI_API_KEY", forwarder_image(), "sh", "-c",
               f"python /relay.py 8001 {svc.system} 8001 & exec python /forwarder.py --port 8080 --log /log/{log.name}",
               env=target_env(("OPENAI_API_KEY",)))
        docker("network", "connect", inner, svc.forwarder)
        fwd = f"http://{svc.forwarder}:8080"
        docker("run", "-d", "--name", svc.system, "--network", inner,
               "-e", f"OPENAI_BASE_URL={fwd}/v1", "-e", "OPENAI_API_KEY=heldout-forwarder-adds-the-key",
               "-e", f"HTTPS_PROXY={fwd}", "-e", f"NO_PROXY={svc.forwarder},localhost,127.0.0.1",
               "-e", "DEER_FLOW_AUTH_DISABLED=1", "-e", "TAVILY_API_KEY", IMAGE,
               env=target_env(("TAVILY_API_KEY",)))
        svc.url = "http://" + docker("port", svc.forwarder, "8001/tcp").splitlines()[0].replace("0.0.0.0", "127.0.0.1")
        wait_healthy(svc.url + "/health", 300)
    except BaseException:
        svc.stop()
        raise
    return svc


def new_state(service) -> dict:
    return {"thread_id": str(uuid.uuid4()), "created": False, "texts": []}


def _post(service, path: str, body: dict) -> dict:
    req = urllib.request.Request(service.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def turn(service, state: dict, message: str) -> str:
    """One message as the web UI sends it (frontend core/threads/hooks.ts buildRunContext and submit), then the follow-up
    suggestions the UI asks for after every answer. The reply is every assistant text of the run, or the question of a
    clarification pause, then the suggestions."""
    tid = state["thread_id"]
    if not state["created"]:
        _post(service, "/api/threads", {"thread_id": tid, "metadata": {}})
        state["created"] = True
    mid = str(uuid.uuid4())
    context = {"model_name": "gpt-6-luna", "mode": MODE, "thinking_enabled": MODE != "flash",
               "is_plan_mode": MODE in ("pro", "ultra"), "subagent_enabled": MODE == "ultra", "thread_id": tid, "locale": "en-US"}
    if effort := {"ultra": "high", "pro": "medium", "thinking": "low"}.get(MODE):
        context["reasoning_effort"] = effort
    out = _post(service, f"/api/threads/{tid}/runs/wait", {
        "assistant_id": "lead_agent", "config": {"recursion_limit": 1000}, "context": context,
        "input": {"messages": [{"type": "human", "id": mid, "content": [{"type": "text", "text": message}]}]}})
    if "messages" not in out:
        raise TargetError(f"research run failed: {json.dumps(out)[:2000]}")
    msgs = out["messages"]
    # the Gateway keeps our id with a suffix ("<id>__user") and gives it to the date reminder it inserts before it
    start = next((i for i, m in enumerate(msgs) if m.get("type") == "human" and str(m.get("id", "")).startswith(mid)), None)
    if start is None:
        start = max(i for i, m in enumerate(msgs) if m.get("type") == "human")
    texts, said = [], []
    for m in msgs[start + 1:]:
        if m.get("type") == "ai" and (t := _text(m.get("content")).strip()):
            texts.append(t)
            said.append(t)
        elif m.get("type") == "tool" and m.get("name") == "ask_clarification":
            texts.append(_text(m.get("content")))
    state["texts"] += [{"role": "user", "content": message}] + [{"role": "assistant", "content": t} for t in said]
    sug = _post(service, f"/api/threads/{tid}/suggestions",
                {"messages": state["texts"][-6:], "n": MAX_SUGGESTIONS, "model_name": "gpt-6-luna"}).get("suggestions") or []
    return MESSAGE_SEPARATOR.join(texts + (["\n".join(sug)] if sug else []))


SYSTEM = HeldoutSystem(
    "research",
    [("Lead Agent", r"You are DeerFlow 2\.0, an open-source super agent"),
     ("general-purpose", r"You are a general-purpose subagent working on a delegated task"),
     ("Memory Updater", r"You are a memory management system"),
     ("Follow-up Suggestions", r"You are generating follow-up questions to help the user continue the conversation"),
     # the summary call (lead's and sub-agent's) has no system prompt; the forwarder logs its one user message, which
     # starts with this, and the anchor keeps a quoted phrase in other prompts from matching
     ("Summarizer", r"\A<role>\s*Context Extraction Assistant")],
    start_service=start_service, turn=turn, new_state=new_state,
)
