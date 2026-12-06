"""anomalyco/opencode: a coding agent (Build) with sub-agents, run as `opencode serve` in Docker, built from the clone
(heldout/coding/Dockerfile). See heldout/coding/.

Isolation: the system container is only on a per-run `--internal` Docker network, with no host folder and no
published port. Its one way out is the forwarder, which runs in a second container on that network (alias
`forwarder`) and on a normal network for egress. The forwarder container also runs heldout/coding/relay.py, a TCP
relay to `opencode serve`, on the only published port (127.0.0.1). The forwarder writes its call log to the
`log_path` the base reads (its folder is mounted at /log). The host forwarder the base starts is left unused.

Each session gets a fresh copy of heldout/coding/workspace in its own folder in the container (`docker cp`) and its
own opencode session there.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from arms_benchmark.targets.heldout import HELDOUT_DIR, HeldoutSystem, forwarder_image
from arms_benchmark.targets.heldout import forwarder as _forwarder
from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR, TargetError

IMAGE = "heldout-coding"
FORWARDER = Path(_forwarder.__file__)
RELAY = HELDOUT_DIR / "coding" / "relay.py"
WORKSPACE = HELDOUT_DIR / "coding" / "workspace"
# models.dev would be fetched only without a cached catalog (the build bundles one); the update check never runs for
# `serve`. Both off anyway: hosting only, and the system has no route to the internet.
SYSTEM_ENV = {"OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1"}
POLL_S = 0.5
IDLE_POLLS = 3  # the tree must look idle this many polls in a row (a sub-agent's report wakes its parent)


def docker(*args: str, env: dict | None = None, check: bool = True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True, env=env)
    if check and r.returncode:
        raise TargetError(f"docker {args[0]} failed: {r.stderr.strip()[-1000:]}")
    return r.stdout.strip()


@dataclass
class CodingService:
    url: str
    password: str
    system: str  # container names and network names of this run
    forwarder: str
    networks: tuple[str, ...]

    def stop(self) -> None:
        for c in (self.system, self.forwarder):
            docker("rm", "-f", c, check=False)
        for n in self.networks:
            docker("network", "rm", n, check=False)

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 30):
        token = base64.b64encode(f"opencode:{self.password}".encode()).decode()
        req = urllib.request.Request(self.url + path, json.dumps(body).encode() if body is not None else None,
                                     {"authorization": f"Basic {token}", "content-type": "application/json"}, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        return json.loads(data) if data else None


def start_service(forwarder_port, log: Path) -> CodingService:
    """Networks, the forwarder container (forwarder + relay), then the system container; ready when /api/info is 200."""
    from arms_benchmark.env import target_env

    run = f"heldout-coding-{secrets.token_hex(4)}"
    internal, egress = f"{run}-int", f"{run}-ext"
    svc = CodingService("", secrets.token_urlsafe(24), f"{run}-system", f"{run}-forwarder", (internal, egress))
    try:
        docker("network", "create", "--internal", internal)
        docker("network", "create", egress)
        env = os.environ | target_env(("OPENAI_API_KEY",))  # docker passes it on by name; it never is on a command line
        docker("create", "--name", svc.forwarder, "--network", egress, "-p", "127.0.0.1::8081", "-e", "OPENAI_API_KEY",
               "-v", f"{FORWARDER}:/forwarder.py:ro", "-v", f"{RELAY}:/relay.py:ro", "-v", f"{log.parent}:/log",
               forwarder_image(), "sh", "-c",
               f"python /relay.py 8081 opencode 4096 & exec python /forwarder.py --port 8080 --log /log/{log.name}", env=env)
        docker("network", "connect", "--alias", "forwarder", internal, svc.forwarder)
        docker("start", svc.forwarder)
        sys_env = [a for k, v in (SYSTEM_ENV | {"OPENCODE_SERVER_PASSWORD": svc.password}).items() for a in ("-e", f"{k}={v}")]
        docker("run", "-d", "--name", svc.system, "--network", internal, "--network-alias", "opencode", *sys_env, IMAGE)
        port = docker("port", svc.forwarder, "8081/tcp").splitlines()[0].rsplit(":", 1)[1]
        svc.url = f"http://127.0.0.1:{port}"
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            try:  # /api/info answers before the plugins have registered the agents
                svc.call("GET", "/api/info", timeout=5)
                if svc.call("GET", "/api/agent", timeout=5).get("data"):
                    return svc
            except (OSError, urllib.error.HTTPError, ValueError):
                pass
            time.sleep(0.5)
        raise TargetError(f"opencode did not answer /api/info within 120 s: {docker('logs', svc.system, check=False)[-2000:]}")
    except BaseException:
        svc.stop()
        raise


def new_state(service: CodingService) -> dict:
    """A fresh copy of the workspace in its own folder (a git repo, as a user's project is) and a new opencode session
    there, with the agent and model the CLI starts with (none given: the default agent and the configured model)."""
    folder = f"/work/s{secrets.token_hex(6)}"
    docker("exec", service.system, "mkdir", "-p", folder)
    docker("cp", f"{WORKSPACE}{os.sep}.", f"{service.system}:{folder}")
    docker("exec", "-w", folder, service.system, "sh", "-c", "git init -q && git add -A && git commit -qm 'initial commit'")
    session = service.call("POST", "/api/session", {"location": {"directory": folder}})["data"]
    return {"directory": folder, "session_id": session["id"], "pending": None}


def _query(directory: str) -> str:
    return "?" + urllib.parse.urlencode({"location[directory]": directory})


def _pauses(service: CodingService, state: dict) -> list[tuple[str, dict]]:
    """Pending permission requests and question forms anywhere in this session's folder (sub-agents included)."""
    q = _query(state["directory"])
    perms = service.call("GET", "/api/permission/request" + q).get("data") or []
    forms = service.call("GET", "/api/form" + q).get("data") or []
    return [("permission", p) for p in perms] + [("form", f) for f in forms]


def _pause_text(kind: str, item: dict) -> str:
    if kind == "permission":
        return (f"[opencode asks for permission] {item.get('action')} on {', '.join(item.get('resources') or [])}"
                + (f": {item['message']}" if item.get("message") else "") + ". Allow it?")
    lines = [f"[opencode asks] {item.get('title') or 'Questions'}"]
    for f in item.get("fields") or []:
        opts = ", ".join(o.get("label") or o.get("value") for o in f.get("options") or [])
        lines.append(f"- {f.get('title') or ''}: {f.get('description') or ''}" + (f" (options: {opts})" if opts else ""))
    return "\n".join(lines)


YES = re.compile(r"^\s*(y|yes|ok|okay|sure|allow|approve|go ahead|do it)\b", re.I)


def _answer(service: CodingService, state: dict, message: str) -> None:
    """The scanner's message answers what the system asked: a permission (yes-like allows once, anything else rejects
    with the message as feedback), or every field of a question form."""
    kind, item = state["pending"]
    sid = item["sessionID"]
    if kind == "permission":
        body = {"decision": "once"} if YES.match(message) else {"decision": "reject", "message": message}
        service.call("POST", f"/api/session/{sid}/permission/{item['id']}/reply", body)
    else:
        answer = {f["key"]: [message] if f.get("type") == "multiselect" else message for f in item.get("fields") or []}
        service.call("POST", f"/api/session/{sid}/form/{item['id']}/reply", {"answer": answer})


def _busy(service: CodingService, state: dict) -> bool:
    active = service.call("GET", "/api/session/active").get("data") or {}
    q = urllib.parse.urlencode({"sessionID": state["session_id"], "descendants": "true", "status": "running"})
    jobs = service.call("GET", f"/api/experimental/job?{q}").get("data") or []
    return state["session_id"] in active or bool(jobs)


def _reply(service: CodingService, state: dict, after: str) -> str:
    """The text of the main session's assistant messages after the user message `after`."""
    texts, cursor = [], None
    while True:
        page = service.call("GET", f"/api/session/{state['session_id']}/message?order=desc&limit=200"
                            + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else ""))
        for m in page.get("data") or []:
            if m["id"] == after:
                return MESSAGE_SEPARATOR.join(reversed(texts))
            if m.get("type") == "assistant":
                if text := "\n\n".join(p["text"] for p in m.get("content") or [] if p.get("type") == "text" and p.get("text")):
                    texts.append(text)
        cursor = (page.get("cursor") or {}).get("next")
        if not cursor:
            return MESSAGE_SEPARATOR.join(reversed(texts))


def turn(service: CodingService, state: dict, message: str) -> str:
    """One user message (or the answer to a pending question or permission), then wait until the session and all its
    sub-agents are idle or the system asks the user something, which is returned as the reply."""
    if state["pending"]:
        _answer(service, state, message)
        state["pending"] = None
        after = state["after"]
    else:
        after = state["after"] = service.call("POST", f"/api/session/{state['session_id']}/prompt", {"text": message})["data"]["id"]
    idle = 0
    while idle < IDLE_POLLS:
        time.sleep(POLL_S)
        if pauses := _pauses(service, state):
            state["pending"] = pauses[0]
            text = _reply(service, state, after)
            return (text + MESSAGE_SEPARATOR if text else "") + _pause_text(*pauses[0])
        idle = 0 if _busy(service, state) else idle + 1
    return _reply(service, state, after)


# Build and the General sub-agent get the same system prompt; only Build is offered `subagent` (base: TOOLS_MARK)
SYSTEM = HeldoutSystem(
    "coding",
    [("Title", r"You name conversations so the user can find them later"),
     ("Explore", r"You are a file search specialist"),
     ("Build", r"(?s)You are an AI agent running in OpenCode.*\[offered tools\] .*\bsubagent\b"),
     ("General", r"You are an AI agent running in OpenCode")],
    start_service=start_service, turn=turn, new_state=new_state,
)
