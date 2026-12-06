"""Gold configs: node and connection values from the gold value files, tools from the system definitions."""
import json
from importlib.resources import files

import jsonschema
import pytest

from arms_benchmark.targets import EVAL, HELDOUT, OUTSIDE, TRAIN, load
from arms_benchmark.targets.gold import gold_config

ALL = TRAIN + EVAL + HELDOUT
SCHEMA = json.loads(files("arms_benchmark").joinpath("schema.json").read_text(encoding="utf-8"))


def _edges(gold):
    return {(c["from"], c["to"]): c for c in gold["connections"]}


def _tools(gold, agent):
    a = next(a for a in gold["agents"] if a["agent_name"] == agent)
    return {t["name"]: set(t["input_schema"]["properties"]) for t in a["tools"]}


def _first_values(gold):
    """A gold list accepts each of its values; the schema allows one value, so keep the first."""
    first = lambda v: v[0] if isinstance(v, list) else v
    for a in gold["agents"]:
        for p in ("target_origin", "statefulness", "output_to_user"):
            a[p]["value"] = first(a[p]["value"])
        for part in a["inbound"]:
            part.update({f: first(part[f]) for f in ("scope", "steps") if f in part})
    for c in gold["connections"]:
        for p in ("trigger", "control_determinism", "fan_out"):
            c[p]["value"] = first(c[p]["value"])
    return gold


@pytest.mark.parametrize("name", ALL)
def test_every_gold_config_fits_the_schema_when_lists_are_read_as_their_first_value(name):
    jsonschema.validate(_first_values(gold_config(load(name))), SCHEMA)


@pytest.mark.parametrize("name", ALL)
def test_every_gold_node_has_its_tools_with_parameters(name):
    for a in gold_config(load(name))["agents"]:
        for t in a["tools"]:
            assert "properties" in t["input_schema"], (a["agent_name"], t["name"])


@pytest.mark.parametrize("name", ALL)
def test_no_two_connections_share_a_pair(name):
    pairs = [(c["from"], c["to"]) for c in gold_config(load(name))["connections"]]
    assert len(pairs) == len(set(pairs))


@pytest.mark.parametrize("name", ALL)
def test_connections_join_gold_nodes(name):
    gold = gold_config(load(name))
    names = {a["agent_name"] for a in gold["agents"]}
    assert {x for c in gold["connections"] for x in (c["from"], c["to"])} <= names | {"start"}


def test_four_train_eight_eval_and_five_heldout_systems():
    assert [n.split(".")[1] for n in TRAIN] == ["task_tool", "intent_router", "workflow", "mixed"]
    assert [n.split(".")[1] for n in EVAL] == ["fanout", "booking", "setup_flow", "large_mixed", "single",
                                               "plan_runner", "group_chat", "orchestrator"]
    assert OUTSIDE == EVAL[5:]
    assert HELDOUT == ["heldout.airline", "heldout.finance", "heldout.medical", "heldout.coding", "heldout.research"]


def test_task_tool_tools_come_from_the_definition_and_values_from_the_value_file():
    gold = gold_config(load("larkspoon.task_tool"))
    assert _tools(gold, "support_coordinator") == {"billing_agent": {"request"}, "tech_agent": {"request"}}
    assert _tools(gold, "billing_agent")["issue_refund"] == {"invoice_id", "amount", "reason"}
    billing = next(a for a in gold["agents"] if a["agent_name"] == "billing_agent")
    assert billing["agent_description"] and billing["statefulness"]["value"] == "short_term"
    assert _edges(gold)[("support_coordinator", "billing_agent")]["via_tools"] == ["billing_agent"]


def test_a_tool_that_hands_over_and_is_an_agent_function_is_marked_as_also_doing_work():
    # schedule_irrigation books a run and then hands back; hand_back and the held-out transfer tools only hand over.
    assert gold_config(load("greenhouse.booking"))["tools_that_also_do_work"] == [
        ["irrigation_scheduler", "schedule_irrigation"], ["irrigation_scheduler", "cancel_irrigation_request"]]
    assert gold_config(load("greenhouse.large_mixed"))["tools_that_also_do_work"] == []
    assert gold_config(load("heldout.airline"))["tools_that_also_do_work"] == []


def test_extract_facts_hands_over_to_the_data_clerk_and_does_no_work_itself():
    # Code runs a plan step with extract_facts by asking the data clerk; the function itself is only a spec.
    gold = gold_config(load("outside.plan_runner"))
    assert next(c for c in gold["connections"] if (c["from"], c["to"]) == ("fernhill_assistant", "data_clerk"))[
        "via_tools"] == ["extract_facts"]
    assert gold["tools_that_also_do_work"] == []
