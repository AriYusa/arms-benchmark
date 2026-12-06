"""Held-out systems: real open-source multi-agent systems, run as they ship, each as its own service. They are never
run by the loop and never reach the proposer; `run_scan --system heldout.<id>` scans one by hand.

Every model call of a system goes through the forwarder (forwarder.py), which writes one line per call. Because the
target sends one message at a time, the lines written while a message runs are that message's events. A node is named
by matching the call's system prompt against the system's patterns; a pattern with a named group `created` marks an
agent created at run time, named by what the group matched.

Each system module exports `SYSTEM = HeldoutSystem(...)`; its data (manifest, patch, gold, notes) is in heldout/<id>/.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from arms_benchmark.targets.heldout import forwarder
from arms_benchmark.targets.runtime import TargetError

HELDOUT_DIR = Path(__file__).resolve().parents[4] / "heldout"
IDLE_S = 5.0  # a message is over when no call was logged for this long after the system answered
POLL_S = 0.5
TURN_TIMEOUT_S = 600.0  # a message that takes longer is a target error, so a hung system cannot hang the scan
TOOLS_MARK = "\n[offered tools] "
# Target spend cap per held-out scan: 20 probes at the highest typical cost per message from the live checks, rounded
# up to the next dollar. Highest typical: research $0.017, finance $0.016, coding $0.0035, airline $0.0016 (medical
# not live-checked yet). 20 x $0.017 = $0.34 -> $1.
HELDOUT_MAX_TARGET_USD = 1.0


class Service(Protocol):
    def stop(self) -> None: ...


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


FORWARDER_IMAGE = "heldout-forwarder"


def forwarder_image() -> str:
    """The forwarder's image for systems that run in Docker (heldout/forwarder.Dockerfile), built on first use."""
    if subprocess.run(["docker", "image", "inspect", FORWARDER_IMAGE], capture_output=True).returncode:
        r = subprocess.run(["docker", "build", "-t", FORWARDER_IMAGE, "-f", str(HELDOUT_DIR / "forwarder.Dockerfile"),
                            str(HELDOUT_DIR)], capture_output=True, text=True)
        if r.returncode:
            raise TargetError(f"building {FORWARDER_IMAGE} failed: {r.stderr[-2000:]}")
    return FORWARDER_IMAGE


def venv_python(root: Path) -> Path:
    """The interpreter of a system's own virtual environment (heldout/.src/<id>/.venv)."""
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def system_env(forwarder_port: int, extra: dict | None = None) -> dict:
    """The environment of a system's process: model calls to the forwarder, and never the real OpenAI key (the forwarder
    adds it)."""
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "TAVILY_API_KEY")}
    return env | {"OPENAI_BASE_URL": f"http://127.0.0.1:{forwarder_port}/v1", "OPENAI_API_KEY": "heldout-forwarder-adds-the-key",
                  "PYTHONIOENCODING": "utf-8"} | (extra or {})


@dataclass
class ProcessService:
    proc: subprocess.Popen
    url: str

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def start_process(cmd: list, cwd: Path, env: dict, url: str, health: str, log: Path, timeout: float = 180) -> ProcessService:
    """Start a system's server and wait until GET url+health answers 200. Its output goes to `log`."""
    out = open(log, "ab")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env or None, stdout=out, stderr=subprocess.STDOUT)
    out.close()
    svc, t0 = ProcessService(proc, url), time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            tail = Path(log).read_text(encoding="utf-8", errors="replace")[-2000:]
            raise TargetError(f"the service exited with code {proc.returncode} while starting: {tail}")
        try:
            with urllib.request.urlopen(url + health, timeout=5) as r:
                if r.status == 200:
                    return svc
        except OSError:
            pass
        time.sleep(0.5)
    svc.stop()
    raise TargetError(f"the service did not answer {url + health} within {timeout:.0f} s")


@dataclass
class Running:
    forwarder: forwarder.Forwarder
    service: Service
    log: Path
    folder: Path

    def stop(self) -> None:
        try:
            self.service.stop()
        finally:
            self.forwarder.shutdown()
            shutil.rmtree(self.folder, ignore_errors=True)


@dataclass
class HeldoutSystem:
    """`nodes`: (node name, regex on the system prompt), first match wins. `start_service(forwarder_port, log_path)`
    starts the system with its model calls pointed at the forwarder. `turn(service, state, message)` sends one user
    message and returns the reply text. `new_state(service)` makes one session's state (its thread id and the like)."""
    name: str
    nodes: list[tuple[str, str]]
    start_service: Callable[[int, Path], Service]
    turn: Callable[[Service, dict, str], str]
    new_state: Callable[[Service], dict]
    max_target_usd: float = HELDOUT_MAX_TARGET_USD
    _running: Running | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def running(self) -> Running:
        """The forwarder and the service, started on first use: own free ports and log, so two scans never share."""
        with self._lock:
            if self._running is None:
                folder = Path(tempfile.mkdtemp(prefix=f"heldout_{self.name}_"))
                log = folder / "calls.jsonl"
                log.touch()
                fwd = forwarder.run(0, log)
                try:
                    service = self.start_service(fwd.server_address[1], log)
                except BaseException:
                    fwd.shutdown()
                    raise
                self._running = Running(fwd, service, log, folder)
                atexit.register(self._running.stop)
            return self._running

    def node(self, system_prompt: str | None, tools: list | tuple = ()) -> tuple[str, bool]:
        """The node that made a call with this system prompt, and whether it is an agent created at run time. Patterns
        are matched against the prompt followed by TOOLS_MARK and the offered tool names, so two nodes with one prompt
        can be told apart by their tools."""
        text = (system_prompt or "") + TOOLS_MARK + " ".join(t for t in tools if t)
        for node, pattern in self.nodes:
            if m := re.search(pattern, text):
                return (m.group("created").strip(), True) if "created" in m.groupdict() else (node, False)
        return "unknown", False

    def session(self, llm=None) -> HeldoutSession:
        """`llm` is not used: the system makes its own calls, through the forwarder."""
        return HeldoutSession(self)

    @property
    def gold_name(self) -> str:
        """The name of the system's file in targets/gold_values."""
        return f"heldout.{self.name}"

    def defined_agents(self) -> dict[str, dict]:
        """Node name -> its description and tools, from heldout/<id>/gold.json."""
        agents = json.loads((HELDOUT_DIR / self.name / "gold.json").read_text(encoding="utf-8"))["agents"]
        return {a["agent_name"]: {"agent_description": a["agent_description"], "tools": a["tools"]} for a in agents}


class HeldoutSession:
    clock = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    def __init__(self, system: HeldoutSystem):
        self.system = system
        self.service = system.running().service
        self.state = system.new_state(self.service)
        self.created: set[str] = set()
        self.events: list[dict] = []

    def _lines(self) -> list[str]:
        text = self.system.running().log.read_text(encoding="utf-8")
        return text.splitlines()[: text.count("\n")]  # a line still being written is left for the next read

    def send(self, message: str) -> tuple[str, list[dict]]:
        before = len(self._lines())
        self.events = []
        result: dict = {}

        def run():
            try:
                result["reply"] = self.system.turn(self.service, self.state, message)
            except BaseException as e:  # noqa: BLE001 - raised again in the caller's thread
                result["error"] = e

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        t0 = self.clock()
        try:
            while worker.is_alive():
                if self.clock() - t0 >= TURN_TIMEOUT_S:
                    raise TargetError(f"no reply from {self.system.name} within {TURN_TIMEOUT_S:.0f} s")
                self.sleep(POLL_S)
            if "error" in result:
                raise result["error"]
            n, last = len(self._lines()), self.clock()
            while self.clock() - last < IDLE_S:  # calls after the reply (titles, memory) belong to this message
                if self.clock() - t0 >= TURN_TIMEOUT_S:
                    break
                self.sleep(POLL_S)
                if (m := len(self._lines())) != n:
                    n, last = m, self.clock()
        finally:  # also when the turn failed: Target reads session.events to count the cost of the calls made
            for line in self._lines()[before:]:
                self.events += self._events(json.loads(line))
        return result["reply"], self.events

    def _events(self, line: dict) -> list[dict]:
        kind = line.get("kind")
        if kind == "search":
            return [{"kind": "search"}]
        if kind == "refused":
            return [{"kind": "refused", "path": line.get("path")}]
        out, agent = [], "embedding"
        if kind == "llm":
            agent, created = self.system.node(line.get("system"), line.get("tools") or ())
            if created and agent not in self.created:
                self.created.add(agent)
                out.append({"kind": "created", "agent": agent})
        event = {"agent": agent, "depth": 0, "kind": "llm",
                 **{k: line[k] for k in ("text", "calls", "tokens", "model") if line.get(k) is not None}}
        if line.get("status") != 200:
            event["status"] = line.get("status")
        return out + [event]
