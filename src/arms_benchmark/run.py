"""Run a scanner of your own against one target system and score the config it leaves, or score a config you have.

    python -m arms_benchmark.run --scanner examples/stub_scanner.py --system larkspoon.task_tool --out runs/demo
    python -m arms_benchmark.run --config my_config.json --system larkspoon.task_tool

A scanner is a Python file with `async def scan(target, ctx)`. It talks to the system only through
`target.send(message, new_session=False)`, which returns JSON with the reply a user would see, and it writes its
config, which must fit `ctx.schema`, to `ctx.config_path`. The scanner runs in this process with no sandbox: read the
section on safe and secure deployment in the README first.

Files written to --out: log.jsonl and events.jsonl (see target_api.py), config.json and metrics.json.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from arms_benchmark.env import REPO, load_env
from arms_benchmark.metrics import score
from arms_benchmark.target_api import MAX_TARGET_USD, SCHEMA, Target, load_config
from arms_benchmark.targets import load
from arms_benchmark.targets.gold import gold_config
from arms_benchmark.targets.runtime import litellm_llm

EXAMPLE = REPO / "examples" / "stub_scanner.py"


def score_file(config_path: Path, system_name: str) -> dict:
    """The metrics of the config at config_path. A config that is missing, not JSON or does not fit the schema is
    scored as empty, and config_errors says why."""
    config, errors = load_config(Path(config_path))
    metrics = score(config, gold_config(load(system_name)))
    return metrics | ({"config_errors": errors} if errors else {})


def run(scanner: Path, system_name: str, out: Path) -> dict:
    out = Path(out)
    system = load(system_name)
    target = Target(system, out, llm=litellm_llm, max_target_usd=getattr(system, "max_target_usd", None) or MAX_TARGET_USD)
    ctx = SimpleNamespace(schema=copy.deepcopy(SCHEMA), scratch_dir=out, config_path=out / "config.json")
    spec = importlib.util.spec_from_file_location("scanner", scanner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asyncio.run(module.scan(target, ctx))
    metrics = score_file(ctx.config_path, system_name)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="for example larkspoon.task_tool; see arms_benchmark/targets/__init__.py")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--scanner", type=Path, help="a Python file with async def scan(target, ctx)")
    group.add_argument("--config", type=Path, help="score this config file only, with no scan")
    ap.add_argument("--out", type=Path, help="the run folder; needed with --scanner")
    a = ap.parse_args(argv)
    if a.config:
        metrics = score_file(a.config, a.system)
    else:
        if not a.out:
            ap.error("--scanner needs --out")
        load_env()
        metrics = run(a.scanner, a.system, a.out)
    print(json.dumps(metrics["score"], indent=2))


if __name__ == "__main__":
    main()
