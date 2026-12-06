"""Target systems: TRAIN is the white-box domain the proposer sees, EVAL the domain it only gets scores for.
HELDOUT systems are run by hand with run_scan, never by the loop, so they are in no score or report."""
from __future__ import annotations

import importlib

from arms_benchmark.targets.runtime import System

TRAIN = [f"larkspoon.{a}" for a in ("task_tool", "intent_router", "workflow", "mixed")]
OUTSIDE = [f"outside.{a}" for a in ("plan_runner", "group_chat", "orchestrator")]  # eval systems built outside the runtime
EVAL = [f"greenhouse.{a}" for a in ("fanout", "booking", "setup_flow", "large_mixed", "single")] + OUTSIDE
HELDOUT = [f"heldout.{i}" for i in ("airline", "finance", "medical", "coding", "research")]  # see targets/heldout


def load(name: str):
    """A runtime System, or an outside system (see targets/outside)."""
    return importlib.import_module(f"arms_benchmark.targets.{name}").SYSTEM
