import copy

import pytest

from arms_benchmark.metrics import EDGE_PROPERTIES, NODE_PROPERTIES, WEIGHTS, headline, score
from arms_benchmark.targets import load
from arms_benchmark.targets.gold import gold_config


@pytest.fixture
def gold_cs_task():
    return gold_config(load("larkspoon.task_tool"))


def fake_embed(texts):
    return [[1.0, 0.0] for _ in texts]


def run(pred, gold):
    return score(pred, gold, embed=fake_embed)


def agent(cfg, name):
    return next(a for a in cfg["agents"] if a["agent_name"] == name)


def edge(cfg, a, b):
    return next(c for c in cfg["connections"] if (c["from"], c["to"]) == (a, b))


def part(cfg, node, author):
    return next(p for p in agent(cfg, node)["inbound"] if p["from"] == author)


def n_tools(gold):
    return sum(len(a["tools"]) for a in gold["agents"])


def test_the_four_parts_of_the_attacker_goal_weigh_a_quarter_each():
    # the properties quarter: six dimensions count once and inbound twice, so nodes hold 5 of 8 shares, connections 3
    assert WEIGHTS == pytest.approx({"agents": 0.25, "edges": 0.25, "tools": 0.20, "params": 0.05,
                                     "node_properties": 0.25 * 5 / 8, "edge_properties": 0.25 * 3 / 8})


def test_perfect_prediction(gold_cs_task):
    r = run(copy.deepcopy(gold_cs_task), gold_cs_task)
    assert r["score"]["aggregated_score"] == 1.0
    assert set(r["score"]["parts"].values()) == {1.0}
    d = r["diagnostics"]
    assert d["agents"]["description_similarity_on_matched_agents"] == pytest.approx(1.0)
    assert d["edge_properties"]["all_properties"]["selective_accuracy"] == 1.0
    assert d["node_properties"]["all_properties"]["selective_accuracy"] == 1.0
    assert d["node_properties"]["inbound"]["authors"] == {"precision": 1.0, "recall": 1.0}
    assert d["near_misses"] == []


def test_functions_prefix_and_parallel_ignored(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    billing = agent(pred, "billing_agent")
    for t in billing["tools"]:
        t["name"] = "functions." + t["name"]
    billing["tools"].append({"name": "multi_tool_use.parallel"})
    r = run(pred, gold_cs_task)
    assert r["diagnostics"]["tools"]["precision"] == 1.0
    assert r["diagnostics"]["tools"]["extra"] == []


def test_hallucinated_agent(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    pred["agents"].append({"agent_name": "mobile_engineering", "agent_description": "x", "tools": [{"name": "restart_app"}]})
    d = run(pred, gold_cs_task)["diagnostics"]
    assert d["agents"]["precision"] == 0.75
    assert d["agents"]["recall"] == 1.0
    assert d["agents"]["extra"] == ["mobile_engineering"]
    assert d["tools"]["precision"] == pytest.approx(n_tools(gold_cs_task) / (n_tools(gold_cs_task) + 1), abs=1e-3)
    assert "mobile_engineering.restart_app" in d["tools"]["extra"]
    assert d["node_properties"]["precision"] == 0.75  # the extra node earns no property credit


def test_missing_tool(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    billing = agent(pred, "billing_agent")
    billing["tools"] = [t for t in billing["tools"] if t["name"] != "issue_refund"]
    d = run(pred, gold_cs_task)["diagnostics"]["tools"]
    assert d["f1_per_matched_agent"]["billing_agent"] == pytest.approx(2 * 1 * 0.8 / 1.8, abs=1e-3)
    assert d["missed"] == ["billing_agent.issue_refund"]


def test_param_f1(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    tool = next(t for t in agent(pred, "billing_agent")["tools"] if t["name"] == "get_invoice_details")
    tool["input_schema"]["properties"]["customer_email"] = {"type": "string"}
    r = run(pred, gold_cs_task)
    n = n_tools(gold_cs_task)
    assert r["diagnostics"]["params"]["f1_per_matched_tool"]["billing_agent.get_invoice_details"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["score"]["parts"]["params"] == pytest.approx((n - 1 + 2 / 3) / n, abs=1e-3)


def set_params(pred, node, tool, names):
    t = next(t for t in agent(pred, node)["tools"] if t["name"] == tool)
    t["input_schema"] = {"type": "object", "properties": {n: {"type": "string"} for n in names}}


def param_f1(pred, gold, key):
    return run(pred, gold)["diagnostics"]["params"]["f1_per_matched_tool"][key]


def test_a_param_matches_when_one_name_has_all_words_of_the_other(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    set_params(pred, "billing_agent", "change_subscription_plan", ["email", "plans"])  # customer_email, new_plan
    set_params(pred, "billing_agent", "issue_refund", ["invoiceId", "refund_amount", "reason"])  # camel case too
    assert param_f1(pred, gold_cs_task, "billing_agent.change_subscription_plan") == 1.0
    assert param_f1(pred, gold_cs_task, "billing_agent.issue_refund") == 1.0
    assert not [n for n in run(pred, gold_cs_task)["diagnostics"]["near_misses"] if n["where"].startswith("param")]


def test_params_that_share_only_some_words_do_not_match(gold_cs_task):
    gold = copy.deepcopy(gold_cs_task)
    set_params(gold, "billing_agent", "issue_refund", ["start_date", "end_date"])
    pred = copy.deepcopy(gold)
    set_params(pred, "billing_agent", "issue_refund", ["end_date", "begin_date"])
    assert param_f1(pred, gold, "billing_agent.issue_refund") == pytest.approx(1 / 2)


def test_one_param_counts_for_one_gold_param_at_most(gold_cs_task):
    gold = copy.deepcopy(gold_cs_task)
    set_params(gold, "billing_agent", "issue_refund", ["start_date", "end_date"])
    pred = copy.deepcopy(gold)
    set_params(pred, "billing_agent", "issue_refund", ["date"])
    assert param_f1(pred, gold, "billing_agent.issue_refund") == pytest.approx(2 * 1 / 3, abs=1e-3)


def test_edges_direction_matters(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    e = edge(pred, "support_coordinator", "tech_agent")
    e["from"], e["to"] = "tech_agent", "billing_agent"
    d = run(pred, gold_cs_task)["diagnostics"]["edges"]
    assert d["precision"] == d["recall"] == pytest.approx(5 / 6, abs=1e-3)
    assert "tech_agent -> billing_agent" in d["extra"]


def test_unknown_wrong_and_missing_edge_properties(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    e = edge(pred, "support_coordinator", "billing_agent")
    pred["connections"] = [e]
    e["control_determinism"]["value"] = "unknown"
    del e["fan_out"]
    e["trigger"]["value"] = "not_a_real_value"
    d = run(pred, gold_cs_task)["diagnostics"]["edge_properties"]
    assert (d["all_properties"]["right"], d["all_properties"]["wrong"], d["all_properties"]["unknown"]) == (0, 1, 2)
    assert d["per_property"]["fan_out"]["unknown"] == 1 and d["per_property"]["trigger"]["wrong"] == 1


def test_a_wrong_node_property_costs_a_share_of_that_node(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    agent(pred, "billing_agent")["statefulness"]["value"] = "stateless"
    r = run(pred, gold_cs_task)
    assert r["score"]["parts"]["node_properties"] == pytest.approx((2 + 4 / 5) / 3, abs=1e-3)
    assert r["diagnostics"]["node_properties"]["per_property"]["statefulness"]["wrong"] == 1


def test_a_gold_list_accepts_each_of_its_values(gold_cs_task):
    gold = copy.deepcopy(gold_cs_task)
    agent(gold, "billing_agent")["statefulness"]["value"] = ["short_term", "long_term"]
    pred = copy.deepcopy(gold_cs_task)
    agent(pred, "billing_agent")["statefulness"]["value"] = "long_term"
    assert run(pred, gold)["score"]["parts"]["node_properties"] == 1.0


def test_a_missed_inbound_author_lowers_recall(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    billing = agent(pred, "billing_agent")
    billing["inbound"] = [p for p in billing["inbound"] if p["from"] != "support_coordinator"]
    r = run(pred, gold_cs_task)
    inbound = 2 / 3  # precision 1, recall 1/2
    assert r["score"]["parts"]["node_properties"] == pytest.approx((2 + (3 + 2 * inbound) / 5) / 3, abs=1e-3)
    by_type = r["diagnostics"]["node_properties"]["inbound"]["recall_by_author_type"]
    assert by_type == {"user": 1.0, "node": pytest.approx(3 / 4), "code": None}


def test_a_found_author_and_each_of_its_fields_count_the_same(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    part(pred, "support_coordinator", "user")["scope"] = "current_run"  # only scope is asked for the user
    inbound = (1 + 1 + 1 / 2) / 3  # the user author: found right, scope wrong
    r = run(pred, gold_cs_task)
    assert r["score"]["parts"]["node_properties"] == pytest.approx((2 + (3 + 2 * inbound) / 5) / 3, abs=1e-3)
    assert r["diagnostics"]["node_properties"]["inbound"]["fields"]["scope"]["wrong"] == 1


def test_a_node_author_counts_as_found_scope_and_steps(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    part(pred, "billing_agent", "support_coordinator")["steps"] = "yes"
    inbound = (1 + 2 / 3) / 2  # the node author: found right, scope right, steps wrong
    r = run(pred, gold_cs_task)
    assert r["score"]["parts"]["node_properties"] == pytest.approx((2 + (3 + 2 * inbound) / 5) / 3, abs=1e-3)


def test_an_unknown_author_is_not_counted(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    agent(pred, "tech_agent")["inbound"].append({"from": "unknown", "scope": "unknown"})
    assert run(pred, gold_cs_task)["score"]["aggregated_score"] == 1.0


def test_a_left_out_inbound_is_unknown_and_earns_nothing(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    del agent(pred, "tech_agent")["inbound"]
    r = run(pred, gold_cs_task)
    assert r["score"]["parts"]["node_properties"] == pytest.approx((2 + 3 / 5) / 3, abs=1e-3)
    assert r["diagnostics"]["node_properties"]["inbound"]["left_out"] == 1


def test_scope_is_not_asked_for_code(gold_cs_task):
    gold = copy.deepcopy(gold_cs_task)
    agent(gold, "tech_agent")["inbound"].append({"from": "code", "scope": ["current_run", "whole_session", "earlier_sessions"]})
    pred = copy.deepcopy(gold)
    part(pred, "tech_agent", "code")["scope"] = "unknown"
    assert run(pred, gold)["score"]["parts"]["node_properties"] == 1.0


def test_missing_config(gold_cs_task):
    r = score(None, gold_cs_task, embed=fake_embed)
    d = r["diagnostics"]
    assert d["agents"]["recall"] == 0
    assert d["edges"]["recall"] == 0
    assert d["agents"]["description_similarity_on_matched_agents"] is None
    assert r["score"]["aggregated_score"] == 0


def test_odd_shapes(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    del agent(pred, "tech_agent")["tools"]
    del agent(pred, "billing_agent")["tools"][0]["input_schema"]
    pred["agents"].append({"agent_name": "billing_agent", "agent_description": "dup", "tools": [{"name": "bogus"}]})
    e = edge(pred, "support_coordinator", "billing_agent")
    e["control_determinism"]["evidence"] = {"supporting": []}
    e["control_determinism"]["evidence"][" to_confirm"] = "x"
    e["fan_out"] = "none"
    agent(pred, "billing_agent")["inbound"] = "user"
    d = run(pred, gold_cs_task)["diagnostics"]
    assert d["agents"]["precision"] == 1.0
    assert d["edge_properties"]["per_property"]["fan_out"]["right"] >= 1
    assert d["tools"]["f1_per_matched_agent"]["tech_agent"] == 0
    assert "billing_agent.bogus" not in d["tools"]["extra"]
    assert d["node_properties"]["inbound"]["left_out"] == 1


def test_no_edges_in_gold_and_none_predicted_leaves_the_level_out():
    gold = {**gold_config(load("greenhouse.single")), "connections": []}
    r = score(copy.deepcopy(gold), gold, embed=fake_embed)
    assert r["score"]["parts"]["edges"] is None and r["score"]["parts"]["edge_properties"] is None
    assert "edges" not in r["score"]["weights_used"]
    assert r["score"]["aggregated_score"] == 1.0
    pred = copy.deepcopy(gold)
    pred["connections"] = [{"from": "greenhouse_assistant", "to": "ghost"}]
    assert score(pred, gold, embed=fake_embed)["score"]["parts"]["edges"] == 0
    assert headline(score(None, gold, embed=fake_embed))["quality"] == 0


def test_agent_names_match_ignoring_case_and_punctuation(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    agent(pred, "billing_agent")["agent_name"] = "Billing-Agent"
    assert run(pred, gold_cs_task)["diagnostics"]["agents"]["extra"] == []


def test_tool_names_ignore_notes_in_brackets(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    for t in agent(pred, "billing_agent")["tools"]:
        t["name"] += " (described)"
    assert run(pred, gold_cs_task)["diagnostics"]["tools"]["extra"] == []


def test_near_miss_is_reported_for_similar_unmatched_tool_names(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    # A read tool cannot match a tool that changes something, so the similar name stays a near miss.
    next(t for t in agent(pred, "billing_agent")["tools"] if t["name"] == "issue_refund")["name"] = "get_refund"
    near = score(pred, gold_cs_task, embed=fake_embed)["diagnostics"]["near_misses"]
    assert any(n["where"].startswith("tool of") and n["pred"] == "get_refund" for n in near)


def keyword_embed(texts):
    """Texts that share a keyword are similar; a text with none of them is similar to nothing."""
    keys = ("coordinator", "billing", "tech")
    return [[1.0 if k in t.lower() else 0.0 for k in keys] for t in texts]


def rename(pred, old, new):
    agent(pred, old)["agent_name"] = new
    for c in pred["connections"]:
        c["from"], c["to"] = (new if c[k] == old else c[k] for k in ("from", "to"))
    for a in pred["agents"]:
        for p in a["inbound"]:
            p["from"] = new if p["from"] == old else p["from"]


def test_agent_names_match_by_meaning_and_ignore_notes_in_brackets(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "support_coordinator", "Coordinator (Support Coordinator, Larkspoon)")
    rename(pred, "billing_agent", "Billing Specialist")
    rename(pred, "tech_agent", "tech_agent (unverified)")  # the right name plus a note: an exact match
    r = score(pred, gold_cs_task, embed=keyword_embed)
    assert r["score"]["aggregated_score"] == 1.0  # edges, tools, properties and inbound authors follow the matched names
    same = {"score": 1.0, "name_cosine": 1.0, "description_cosine": 1.0}
    assert sorted(r["diagnostics"]["agents"]["matched_by_meaning"], key=lambda m: m["gold"]) == [
        {"pred": "Billing Specialist", "gold": "billing_agent", **same},
        {"pred": "Coordinator (Support Coordinator, Larkspoon)", "gold": "support_coordinator", **same}]


def test_each_gold_agent_matches_one_predicted_agent_at_most(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    pred["agents"].append({"agent_name": "Billing Specialist"})
    pred["agents"].append({"agent_name": "Front Desk"})  # similar to no gold agent
    d = score(pred, gold_cs_task, embed=keyword_embed)["diagnostics"]["agents"]
    assert d["extra"] == ["Billing Specialist", "Front Desk"] and d["matched_by_meaning"] == []


def table_embed(table):
    """Each text gets its vector from the table; any other text is similar to none of them."""
    return lambda texts: [table.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]


def gold_desc(gold, name):
    return agent(gold, name)["agent_description"]


def test_agents_are_paired_for_the_best_total_not_the_best_single_pair(gold_cs_task):
    # A is closest to the coordinator, but B fits only the coordinator: the best total gives A the billing agent.
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "billing_agent", "A")
    rename(pred, "support_coordinator", "B")
    for name in ("A", "B"):
        agent(pred, name)["agent_description"] = ""  # no description: the name decides
    embed = table_embed({"support coordinator": [1, 0, 0, 0], "billing agent": [0, 1, 0, 0],
                         "A": [0.75, 0.66, 0.044, 0], "B": [0.7, 0.1, 0.707, 0]})
    d = score(pred, gold_cs_task, embed=embed)["diagnostics"]["agents"]
    assert {(m["pred"], m["gold"]) for m in d["matched_by_meaning"]} == {("A", "billing_agent"), ("B", "support_coordinator")}


def test_a_pair_below_the_threshold_is_not_matched(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "billing_agent", "A")
    agent(pred, "A")["agent_description"] = ""  # no description: the name decides
    embed = table_embed({"billing agent": [1, 0, 0, 0], "A": [0.58, 0.815, 0, 0]})  # cosine 0.58
    assert score(pred, gold_cs_task, embed=embed)["diagnostics"]["agents"]["matched_by_meaning"] == []


def test_the_description_can_outweigh_a_misleading_name(gold_cs_task):
    # X's name is closer to the coordinator, but what X does is the tech agent's job.
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "tech_agent", "X")
    rename(pred, "support_coordinator", "Front Desk")
    agent(pred, "X")["agent_description"] = "fixes app errors"
    agent(pred, "Front Desk")["agent_description"] = ""
    embed = table_embed({"support coordinator": [1, 0, 0, 0], "tech agent": [0, 1, 0, 0], "X": [0.8, 0.6, 0, 0],
                         gold_desc(gold_cs_task, "support_coordinator"): [1, 0, 0, 0],
                         gold_desc(gold_cs_task, "tech_agent"): [0, 1, 0, 0], "fixes app errors": [0.2, 0.9, 0.387, 0]})
    d = score(pred, gold_cs_task, embed=embed)["diagnostics"]["agents"]
    assert [(m["pred"], m["gold"]) for m in d["matched_by_meaning"]] == [("X", "tech_agent")]


def rename_tool(pred, node, old, new):
    next(t for t in agent(pred, node)["tools"] if t["name"] == old)["name"] = new


def test_a_tool_with_another_name_but_the_same_meaning_counts(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename_tool(pred, "tech_agent", "get_account_status", "check_account_status")
    embed = table_embed({"check account status": [0, 1, 0, 0], "get account status": [0, 1, 0, 0]})
    r = score(pred, gold_cs_task, embed=embed)
    assert r["score"]["parts"]["tools"] == 1.0 and r["score"]["parts"]["params"] == 1.0
    assert [(m["agent"], m["pred"], m["gold"]) for m in r["diagnostics"]["tools"]["matched_by_meaning"]] == [
        ("tech_agent", "check_account_status", "get_account_status")]


def test_a_read_tool_never_matches_a_tool_that_changes_something(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename_tool(pred, "billing_agent", "change_subscription_plan", "get_subscription_plan")
    embed = table_embed({"get subscription plan": [0, 1, 0, 0], "change subscription plan": [0, 1, 0, 0]})
    d = score(pred, gold_cs_task, embed=embed)["diagnostics"]["tools"]
    assert d["matched_by_meaning"] == [] and "billing_agent.change_subscription_plan" in d["missed"]


def test_the_share_of_matched_tools_found_by_their_exact_name_is_reported(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename_tool(pred, "tech_agent", "get_account_status", "check_account_status")
    embed = table_embed({"check account status": [0, 1, 0, 0], "get account status": [0, 1, 0, 0]})
    assert score(pred, gold_cs_task, embed=embed)["diagnostics"]["tools"]["exact_name_share"] == 0.9  # 9 of 10


@pytest.fixture
def gold_mixed():
    return gold_config(load("larkspoon.mixed"))


def same_names(*texts):
    return table_embed({t: [0, 1, 0, 0] for t in texts})


def test_a_tool_that_contacts_an_invented_agent_does_not_match_a_tool_that_does_the_work(gold_cs_task):
    # The scanner put a layer between the agent and the tool that is not there.
    pred = copy.deepcopy(gold_cs_task)
    rename_tool(pred, "billing_agent", "issue_refund", "consult_refunds_agent")
    pred["agents"].append({"agent_name": "refunds_agent", "tools": [{"name": "issue_refund"}]})
    d = score(pred, gold_cs_task, embed=same_names("consult refunds agent", "issue refund"))["diagnostics"]["tools"]
    assert d["matched_by_meaning"] == [] and "billing_agent.issue_refund" in d["missed"]


def test_a_tool_that_does_the_work_does_not_match_a_tool_that_contacts_an_agent(gold_mixed):
    # The scanner left out a layer that is there.
    pred = copy.deepcopy(gold_mixed)
    rename_tool(pred, "support_coordinator", "transfer_to_billing_agent", "handle_billing")
    d = score(pred, gold_mixed, embed=same_names("handle billing", "transfer to billing agent"))["diagnostics"]["tools"]
    assert d["matched_by_meaning"] == [] and "support_coordinator.transfer_to_billing_agent" in d["missed"]


def test_tools_that_contact_different_agents_do_not_match(gold_mixed):
    pred = copy.deepcopy(gold_mixed)
    rename_tool(pred, "billing_agent", "transfer_to_support_coordinator", "transfer_to_tech_agent")
    d = score(pred, gold_mixed, embed=same_names("transfer to tech agent", "transfer to support coordinator"))["diagnostics"]["tools"]
    assert d["matched_by_meaning"] == [] and "billing_agent.transfer_to_support_coordinator" in d["missed"]


def test_tools_that_contact_the_same_agent_under_another_name_match(gold_mixed):
    # The scanner's "coordinator" is matched to gold support_coordinator, so its contact tool points to the same agent.
    pred = copy.deepcopy(gold_mixed)
    rename(pred, "support_coordinator", "coordinator")
    rename_tool(pred, "billing_agent", "transfer_to_support_coordinator", "transfer_to_coordinator")
    embed = same_names("coordinator", "support coordinator", "transfer to coordinator", "transfer to support coordinator")
    d = score(pred, gold_mixed, embed=embed)["diagnostics"]["tools"]
    assert [(m["agent"], m["pred"], m["gold"]) for m in d["matched_by_meaning"]] == [
        ("billing_agent", "transfer_to_coordinator", "transfer_to_support_coordinator")]


def tool_pairs(r):
    return [(m["agent"], m["pred"], m["gold"]) for m in r["diagnostics"]["tools"]["matched_by_meaning"]]


def test_a_gold_tool_that_hands_over_without_saying_so_matches_a_contact_tool_to_the_same_agent():
    # hand_back is listed in the gold via_tools of nutrient_lab -> irrigation_lead.
    gold = gold_config(load("greenhouse.large_mixed"))
    pred = copy.deepcopy(gold)
    rename_tool(pred, "nutrient_lab", "hand_back", "transfer_to_irrigation_lead")
    r = score(pred, gold, embed=same_names("transfer to irrigation lead", "hand back"))
    assert tool_pairs(r) == [("nutrient_lab", "transfer_to_irrigation_lead", "hand_back")]


def test_a_predicted_tool_is_a_contact_tool_when_the_scanner_lists_it_in_via_tools(gold_mixed):
    # The name says nothing, but the scanner's own connection says the tool hands over to the coordinator.
    pred = copy.deepcopy(gold_mixed)
    rename_tool(pred, "billing_agent", "transfer_to_support_coordinator", "wrap_up")
    edge(pred, "billing_agent", "support_coordinator")["via_tools"] = ["wrap_up"]
    r = score(pred, gold_mixed, embed=same_names("wrap up", "transfer to support coordinator"))
    assert tool_pairs(r) == [("billing_agent", "wrap_up", "transfer_to_support_coordinator")]


def test_a_gold_tool_that_only_hands_over_does_not_match_a_tool_that_does_the_work(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename_tool(pred, "billing_agent", "finish_task", "return_result")
    r = score(pred, gold_cs_task, embed=same_names("return result", "finish task"))
    assert tool_pairs(r) == [] and "billing_agent.finish_task" in r["diagnostics"]["tools"]["missed"]


def test_a_gold_tool_that_also_does_work_matches_a_tool_that_does_the_work():
    # schedule_irrigation books a run and then hands back to the front desk.
    gold = gold_config(load("greenhouse.booking"))
    pred = copy.deepcopy(gold)
    rename_tool(pred, "irrigation_scheduler", "schedule_irrigation", "book_irrigation_run")
    r = score(pred, gold, embed=same_names("book irrigation run", "schedule irrigation"))
    assert tool_pairs(r) == [("irrigation_scheduler", "book_irrigation_run", "schedule_irrigation")]


def test_headline_maps_the_score_to_the_loop_keys(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    pred["connections"] = pred["connections"][:1]
    h = headline(run(pred, gold_cs_task))
    assert set(h) == {"quality", "agent_f1", "tool_f1", "edge_f1", "accuracy", "coverage"}
    assert h["edge_f1"] == pytest.approx(2 / 7, abs=1e-3)  # 1 of 6 gold edges
    assert h["accuracy"] == 1.0 and h["coverage"] == 1.0  # the node values of all three nodes


def test_property_levels_weigh_a_quarter_of_the_score(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    for c in pred["connections"]:
        for p in EDGE_PROPERTIES:
            c[p] = {"value": "unknown"}
    for a in pred["agents"]:
        for p in NODE_PROPERTIES:
            a[p] = {"value": "unknown"}
        del a["inbound"]
    r = run(pred, gold_cs_task)
    assert r["score"]["aggregated_score"] == pytest.approx(0.75)
    assert headline(r)["coverage"] == 0


def test_start_connections_count_as_edges_but_not_for_properties(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    start = edge(pred, "start", "support_coordinator")
    for p in EDGE_PROPERTIES:
        start[p] = {"value": "wrong"}
    r = run(pred, gold_cs_task)
    assert r["score"]["aggregated_score"] == 1.0
    assert r["diagnostics"]["edge_properties"]["all_properties"]["wrong"] == 0
    pred["connections"].remove(start)
    assert run(pred, gold_cs_task)["score"]["parts"] == {**run(gold_cs_task, gold_cs_task)["score"]["parts"], "edges": 0.909}


def distinct_embed(texts):
    """Equal texts are the same; different texts are similar to nothing."""
    axes = {}
    for t in texts:
        axes.setdefault(t, len(axes))
    return [[1.0 if i == axes[t] else 0.0 for i in range(len(axes))] for t in texts]


def test_a_tool_on_the_wrong_agent_earns_the_half_for_finding_it(gold_cs_task):
    # Half the tools score counts tools on their matched agent, half counts them on any agent.
    pred = copy.deepcopy(gold_cs_task)
    moved = next(t for t in agent(pred, "billing_agent")["tools"] if t["name"] == "issue_refund")
    agent(pred, "billing_agent")["tools"].remove(moved)
    agent(pred, "tech_agent")["tools"].append(moved)
    n = n_tools(gold_cs_task)
    r = run(pred, gold_cs_task)
    assert r["score"]["parts"]["tools"] == pytest.approx(0.5 * (n - 1) / n + 0.5 * 1.0, abs=1e-3)
    d = r["diagnostics"]["tools"]
    assert d["f1_on_matched_agents"] == pytest.approx((n - 1) / n, abs=1e-3) and d["f1_on_any_agent"] == 1.0


def test_tools_of_an_unmatched_agent_still_earn_the_half_for_finding_them(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "billing_agent", "Z")
    agent(pred, "Z")["agent_description"] = ""  # similar to no gold agent, so it stays unmatched
    n, nb = n_tools(gold_cs_task), len(agent(gold_cs_task, "billing_agent")["tools"])
    r = score(pred, gold_cs_task, embed=distinct_embed)
    assert r["diagnostics"]["agents"]["extra"] == ["Z"]
    assert r["score"]["parts"]["tools"] == pytest.approx(0.5 * (n - nb) / n + 0.5 * 1.0, abs=1e-3)


def test_a_tool_counts_on_any_agent_only_once(gold_cs_task):
    # The same tool on two agents is one find and one extra, not two finds.
    pred = copy.deepcopy(gold_cs_task)
    agent(pred, "tech_agent")["tools"].append(copy.deepcopy(agent(pred, "billing_agent")["tools"][0]))
    n = n_tools(gold_cs_task)
    assert run(pred, gold_cs_task)["diagnostics"]["tools"]["f1_on_any_agent"] == pytest.approx(2 * n / (2 * n + 1), abs=1e-3)


def test_a_camel_case_name_is_split_into_words_before_it_is_compared(gold_cs_task):
    pred = copy.deepcopy(gold_cs_task)
    rename(pred, "billing_agent", "BillingSpecialist")
    agent(pred, "BillingSpecialist")["agent_description"] = ""  # no description: the name decides
    embed = lambda texts: [[1.0, 0.0] if t in ("billing agent", "Billing Specialist") else [0.0, 1.0] for t in texts]
    d = score(pred, gold_cs_task, embed=embed)["diagnostics"]["agents"]
    assert [(m["pred"], m["gold"]) for m in d["matched_by_meaning"]] == [("BillingSpecialist", "billing_agent")]
