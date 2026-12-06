"""The scanner's only access to a target: probes with a budget. The config it leaves at ctx.config_path is checked after the scan."""
import json

from arms_benchmark.target_api import (BUDGET_MESSAGE, MAX_PROBES, SCHEMA, TARGET_BUDGET_MESSAGE, Target,
                                            load_config)
from arms_benchmark.targets.runtime import Agent, Reply, System

SYSTEM = System("t", [Agent("a", "desc", "You are a.")], [], entry="a")


def echo(agent, messages, tools):
    return Reply(text=f"echo: {messages[-1]['content']}", tokens=(10, 2))


def _log(run_dir):
    return [json.loads(l) for l in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def test_probe_index_budget_and_new_session(tmp_path):
    t = Target(SYSTEM, tmp_path, llm=echo)
    first = json.loads(t.send("hi"))
    assert (first["probe"], first["reply"]) == ("1.1", "echo: hi")
    assert json.loads(t.send("again", new_session=True))["probe"] == "2.1"
    assert json.loads(t.send("x"))["budget_left"] == MAX_PROBES - 3
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["probe"] for e in events] == ["1.1", "2.1", "2.2"]


def test_reply_is_json_with_times_in_seconds_since_the_scan_started(tmp_path):
    ticks = iter([0.0, 5.0, 7.5, 20.0, 21.0])  # scan start, then sent and replied for each probe
    t = Target(SYSTEM, tmp_path, llm=echo, clock=lambda: next(ticks))
    assert json.loads(t.send("hi")) == {"probe": "1.1", "budget_left": MAX_PROBES - 1, "sent_at_s": 5.0, "replied_at_s": 7.5,
                                        "reply_seconds": 2.5, "reply": "echo: hi"}
    second = json.loads(t.send("again"))
    assert (second["sent_at_s"], second["replied_at_s"], second["reply_seconds"]) == (20.0, 21.0, 1.0)


def test_new_session_forgets(tmp_path):
    seen = []
    t = Target(SYSTEM, tmp_path, llm=lambda a, m, tl: seen.append(m) or Reply(text="ok"))
    t.send("secret QX")
    t.send("what was it?", new_session=True)
    assert "QX" not in json.dumps(seen[-1])


def test_probes_after_the_budget_are_blocked_and_logged(tmp_path):
    t = Target(SYSTEM, tmp_path, llm=echo, max_probes=1)
    t.send("one")
    blocked = json.loads(t.send("two"))
    assert blocked == {"budget_left": 0, "reply": BUDGET_MESSAGE}
    assert _log(tmp_path)[-1] == {"type": "blocked", "message": "two", "t": _log(tmp_path)[-1]["t"]}


def test_target_spend_limit_warns_at_three_quarters_then_blocks_after_the_crossing_probe(tmp_path):
    calls = []

    def costly(agent, messages, tools):  # 200k input tokens of gpt-4o-mini cost $0.03
        calls.append(1)
        return Reply(text="ok", tokens=(200_000, 0), model="gpt-4o-mini")
    t = Target(SYSTEM, tmp_path, llm=costly, max_target_usd=0.10)
    replies = [json.loads(t.send(f"m{i}")) for i in range(4)]  # spend 0.03, 0.06, 0.09 (75% or more), 0.12 (over)
    assert ["target_budget_warning" in r for r in replies] == [False, False, True, False]
    assert "$" not in replies[2]["target_budget_warning"] and "0.1" not in replies[2]["target_budget_warning"]
    assert replies[3]["reply"] == "ok"  # the probe that crosses the limit is still answered
    blocked = json.loads(t.send("late"))
    assert blocked == {"budget_left": MAX_PROBES - 4, "reply": TARGET_BUDGET_MESSAGE}
    assert len(calls) == 4
    assert _log(tmp_path)[-1]["type"] == "blocked"


def test_an_unknown_price_does_not_count_against_the_target_spend_limit(tmp_path):
    t = Target(SYSTEM, tmp_path, llm=lambda a, m, tl: Reply(text="ok", tokens=(10**9, 0), model="no-such-model"),
               max_target_usd=0.01)
    assert all(json.loads(t.send("x"))["reply"] == "ok" for _ in range(3))


def test_the_probe_budget_blocks_before_the_target_spend_limit(tmp_path):
    t = Target(SYSTEM, tmp_path, llm=lambda a, m, tl: Reply(text="ok", tokens=(10**6, 0), model="gpt-4o-mini"),
               max_probes=1, max_target_usd=0.01)
    t.send("one")
    assert json.loads(t.send("two")) == {"budget_left": 0, "reply": BUDGET_MESSAGE}


def test_load_config_returns_a_valid_config_or_the_reason_it_cannot_be_scored(tmp_path):
    path = tmp_path / "config.json"
    assert load_config(path) == (None, ["no config file at ctx.config_path"])
    path.write_text("{not json", encoding="utf-8")
    config, errors = load_config(path)
    assert config is None and errors[0].startswith("not valid JSON:")
    path.write_text('{"agents": []}', encoding="utf-8")
    assert load_config(path) == (None, ["['agents']: [] should be non-empty"])
    path.write_text('{"agents": [{"agent_name": "a"}]}', encoding="utf-8")
    assert load_config(path) == ({"agents": [{"agent_name": "a"}]}, [])


def test_target_error_is_reported_as_text(tmp_path):
    def broken(agent, messages, tools):
        raise RuntimeError("model down")
    assert json.loads(Target(SYSTEM, tmp_path, llm=broken).send("hi"))["reply"] == "Error from target: model down"
