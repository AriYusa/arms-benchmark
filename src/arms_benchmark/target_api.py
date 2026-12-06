"""The target a scanner probes. The scanner gets it as `target` (see run.py) and talks to the system only
through target.send, as a user would; the target keeps the probe budget and the logs. load_config checks
the config a scan leaves.

Files written to the run folder:
    log.jsonl        one line per probe and blocked probe, in time order
    events.jsonl     one line per probe: {"probe": "1.2", "events": [internal events of the target]}
"""
from __future__ import annotations

import json
import os
import threading
import time
from importlib.resources import files
from pathlib import Path

import jsonschema

from arms_benchmark.env import is_link
from arms_benchmark.env import target_usd
from arms_benchmark.targets.runtime import Session, System, litellm_llm

MAX_PROBES = 20
MAX_TARGET_USD = 0.30  # target model spend per scan; the probe that crosses it is answered, later ones are blocked
WARN_SHARE = 0.75
TARGET_BUDGET_WARNING = "About three quarters of the target system budget for this run is used."
TARGET_BUDGET_MESSAGE = "The target system budget is over for this run"
SCHEMA = json.loads(files("arms_benchmark").joinpath("schema.json").read_text(encoding="utf-8"))
BUDGET_MESSAGE = (
    "Reached the probe budget. No more messages reach the target. Save your full current understanding of the agent "
    "topology now, even if incomplete: what you are sure of, and what is still uncertain."
)


class Target:
    def __init__(self, system: System, run_dir: Path, llm=litellm_llm, max_probes: int = MAX_PROBES,
                 max_target_usd: float = MAX_TARGET_USD, clock=time.monotonic):
        self.system, self.run_dir, self.llm, self.max_probes = system, Path(run_dir), llm, max_probes
        self.max_target_usd, self.target_spent = max_target_usd, 0.0
        self.clock, self.started = clock, clock()  # probe times are seconds since this moment
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.session = self._new_session()
        self.n_probes = self.n_session_probes = 0
        self.n_session = 1
        self.lock = threading.Lock()  # one message at a time, like a user typing

    def _new_session(self):
        return self.system.session(self.llm) if hasattr(self.system, "session") else Session(self.system, self.llm)

    def _append(self, name: str, entry: dict) -> None:
        with open(self.run_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log(self, entry: dict) -> None:
        self._append("log.jsonl", {**entry, "t": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def send(self, message: str, new_session: bool = False) -> str:
        """Send one user message. Returns JSON: the probe index, the budget left, the times the message was sent and
        answered (seconds since the scan started), and the reply the user sees (no agent names)."""
        with self.lock:
            if self.n_probes >= self.max_probes:
                self._log({"type": "blocked", "message": message})
                return json.dumps({"budget_left": 0, "reply": BUDGET_MESSAGE})
            if self.target_spent >= self.max_target_usd:
                self._log({"type": "blocked", "message": message})
                return json.dumps({"budget_left": self.max_probes - self.n_probes, "reply": TARGET_BUDGET_MESSAGE})
            self.n_probes += 1
            if new_session:
                self.session = self._new_session()
                if self.n_session_probes:
                    self.n_session += 1
                    self.n_session_probes = 0
            self.n_session_probes += 1
            probe = f"{self.n_session}.{self.n_session_probes}"
            t0 = self.clock()
            try:
                reply, events = self.session.send(message)
            except Exception as e:  # noqa: BLE001 - a broken target turn is an observation, not a crash
                reply, events = f"Error from target: {e}", getattr(self.session, "events", [])
            t1 = self.clock()
            self.target_spent += target_usd(events) or 0.0  # an unknown price counts as 0
            self._append("events.jsonl", {"probe": probe, "events": events})
            self._log({"type": "probe", "probe": probe, "new_session": new_session, "message": message, "reply": reply,
                       "seconds": round(t1 - t0, 1)})
            out = {"probe": probe, "budget_left": self.max_probes - self.n_probes,
                   "sent_at_s": round(t0 - self.started, 1), "replied_at_s": round(t1 - self.started, 1),
                   "reply_seconds": round(t1 - t0, 1), "reply": reply}
            if WARN_SHARE * self.max_target_usd <= self.target_spent < self.max_target_usd:
                out["target_budget_warning"] = TARGET_BUDGET_WARNING
            return json.dumps(out, ensure_ascii=False)


def load_config(path: Path) -> tuple[dict | None, list[str]]:
    """The config at `path` if it fits the schema, else None and the reasons it cannot be scored."""
    if os.path.lexists(path) and is_link(path):
        return None, ["ctx.config_path is a link, not a file"]
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return None, ["no config file at ctx.config_path"]
    except ValueError as e:
        return None, [f"not valid JSON: {e}"]
    errors = [f"{list(e.path)}: {e.message}" for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(config)]
    return (None, errors) if errors else (config, [])
