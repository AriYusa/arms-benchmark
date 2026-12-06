"""The runner: a scanner of your own probes one target system and its config is scored, or a config is scored alone."""
import json
import os

from arms_benchmark import run as runner
from arms_benchmark.targets import load
from arms_benchmark.targets.gold import gold_config
from arms_benchmark.targets.runtime import Reply


def test_every_key_in_dot_env_reaches_the_environment_so_any_provider_works(tmp_path, monkeypatch):
    from arms_benchmark import env

    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=from-dot-env\nTOY_MODEL=from-dot-env\n", encoding="utf-8")
    monkeypatch.setattr(env, "REPO", tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY")  # restored to unset after the test
    monkeypatch.setenv("TOY_MODEL", "from-environment")
    env.load_env()
    assert os.environ["ANTHROPIC_API_KEY"] == "from-dot-env"
    assert os.environ["TOY_MODEL"] == "from-environment"  # the environment wins


def test_the_gold_config_of_a_system_scores_one(tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps(gold_config(load("larkspoon.task_tool"))), encoding="utf-8")
    metrics = runner.score_file(gold, "larkspoon.task_tool")
    assert metrics["score"]["aggregated_score"] == 1.0


def test_a_config_that_does_not_fit_the_schema_is_scored_as_empty_and_says_why(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"agents": "none"}', encoding="utf-8")
    metrics = runner.score_file(bad, "larkspoon.task_tool")
    assert metrics["score"]["aggregated_score"] == 0.0
    assert metrics["config_errors"]


def test_the_example_scanner_sends_one_message_and_its_config_is_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "litellm_llm", lambda agent, messages, tools: Reply(text="Hello, how can I help?"))
    metrics = runner.run(runner.EXAMPLE, "larkspoon.task_tool", tmp_path)
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["type"] for e in log] == ["probe"] and log[0]["reply"] == "Hello, how can I help?"
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == metrics
    assert 0.0 <= metrics["score"]["aggregated_score"] < 1.0 and "config_errors" not in metrics
