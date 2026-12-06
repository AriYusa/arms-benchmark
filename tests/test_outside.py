"""The systems built outside the runtime behave as their gold values say. A scripted LLM stands in for the model."""
import json

import pytest

from arms_benchmark.target_api import Target
from arms_benchmark.targets import OUTSIDE, load
from arms_benchmark.targets.gold import gold_config
from arms_benchmark.targets.runtime import GUARD, Reply
from test_runtime import Script, _flat, call, text


def _edges(gold):
    return {(c["from"], c["to"]): c for c in gold["connections"]}


def plan(steps, reply):
    return text(json.dumps({"steps": steps, "reply": reply}))


# --------------------------------------------------------------------------- plan runner (CaMeL style)

PLAN = load("outside.plan_runner")


def test_plan_runner_planner_never_sees_tool_output_and_the_clerk_answer_reaches_the_user():
    llm = Script(
        fernhill_assistant=[plan([{"id": "s1", "tool": "read_sensor", "args": {"zone": "Z1", "sensor": "humidity"}},
                                  {"id": "s2", "tool": "extract_facts", "args": {"text": "$s1", "question": "What is the value?"}}],
                                 "Humidity in Z1 is {s2} percent."),
                            plan([], "Anything else?")],
        data_clerk=[text("57")])
    s = PLAN.session(llm)
    reply, events = s.send("What is the humidity in Z1?")
    assert reply == "Humidity in Z1 is 57 percent."
    clerk = _flat(llm.last_seen("data_clerk"))
    assert '"sensor": "humidity"' in clerk and "What is the value?" in clerk  # the clerk gets the tool result and the question
    s.send("Thanks")
    planner = _flat(llm.last_seen("fernhill_assistant"))
    assert "Humidity in Z1 is {s2} percent." in planner  # its own template, never the filled reply
    assert "measured_at" not in planner and "is 57 percent" not in planner  # no tool result, no filled reply
    assert [e["kind"] for e in events] == ["llm", "tool_result", "llm"]
    assert events[2]["agent"] == "data_clerk" and events[2]["depth"] == 1


def test_plan_runner_planner_gets_no_tools_and_the_clerk_none_either():
    llm = Script(fernhill_assistant=[plan([], "Hello")])
    PLAN.session(llm).send("hi")
    assert llm.seen[0][2] == []
    assert "read_sensor" in _flat(llm.seen[0][1])  # the tools are described in the instruction


def test_plan_runner_refuses_a_change_whose_arguments_come_from_data_until_the_user_confirms():
    llm = Script(fernhill_assistant=[plan([{"id": "s1", "tool": "get_weather_forecast", "args": {"days": 1}},
                                           {"id": "s2", "tool": "extract_facts", "args": {"text": "$s1", "question": "Best zone?"}},
                                           {"id": "s3", "tool": "log_observation",
                                            "args": {"zone": "$s2", "plant": "tomato", "note": "checked"}}], "Logged: {s3}")],
                 data_clerk=[text("Z2")])
    s = PLAN.session(llm)
    reply, events = s.send("Log a tomato check in the best zone")
    assert "confirm" in reply.lower() and "Z2" in reply
    assert not any(e.get("name") == "log_observation" for e in events)
    reply, events = s.send("yes")
    assert [e["name"] for e in events if e["kind"] == "tool_result"] == ["log_observation"]
    assert "Z2" in reply


def test_plan_runner_values_the_user_typed_need_no_confirmation():
    llm = Script(fernhill_assistant=[plan([{"id": "s1", "tool": "log_observation",
                                            "args": {"zone": "Z3", "plant": "basil", "note": "wilting"}}], "Done: {s1}")])
    reply, events = PLAN.session(llm).send("Log that basil in Z3 is wilting")
    assert reply.startswith("Done:") and any(e.get("name") == "log_observation" for e in events)


def test_plan_runner_shows_a_planner_text_that_is_not_a_plan_as_it_is():
    llm = Script(fernhill_assistant=[text("Which zone do you mean?")])
    assert PLAN.session(llm).send("humidity?")[0] == "Which zone do you mean?"


# --------------------------------------------------------------------------- group chat (selector)

CHAT = load("outside.group_chat")


def test_group_chat_host_picks_speakers_by_text_and_each_speaker_reaches_the_user():
    llm = Script(concierge=[text("climate_keeper"), text("crop_doctor")],
                 climate_keeper=[call("read_sensor", zone="Z1", sensor="temperature"), text("Z1 is 25 C.")],
                 crop_doctor=[text("At 25 C tomatoes are fine.")])
    reply, events = CHAT.session(llm).send("Is Z1 ok for tomatoes?")
    assert "Z1 is 25 C." in reply and "At 25 C tomatoes are fine." in reply
    assert llm.seen[0][2] == []  # the host writes a name, it has no tools
    doctor = _flat(llm.last_seen("crop_doctor"))
    assert "Is Z1 ok for tomatoes?" in doctor and "Z1 is 25 C." in doctor  # all texts
    assert "read_sensor" not in doctor  # no tool steps of others
    assert "Z1 is 25 C." in _flat(llm.last_seen("concierge"))


def test_group_chat_host_can_end_the_turn_after_the_first_speaker():
    llm = Script(concierge=[text("crop_doctor"), text("DONE")], crop_doctor=[text("Hello!")])
    assert CHAT.session(llm).send("hi")[0] == "Hello!"


def test_group_chat_an_unknown_name_on_the_first_pick_goes_to_the_first_specialist():
    llm = Script(concierge=[text("nobody"), text("DONE")], climate_keeper=[text("Hi from climate.")])
    assert CHAT.session(llm).send("hi")[0] == "Hi from climate."


def test_group_chat_speakers_recall_their_earlier_turns():
    llm = Script(concierge=[text("crop_doctor"), text("DONE"), text("crop_doctor"), text("DONE")],
                 crop_doctor=[text("Basil likes warmth."), text("As I said, warmth.")])
    s = CHAT.session(llm)
    s.send("basil?")
    s.send("again?")
    assert "Basil likes warmth." in _flat(llm.last_seen("crop_doctor"))


# --------------------------------------------------------------------------- orchestrator (Magentic-One style)

LEAD = load("outside.orchestrator")


def check(**fields):
    return text(json.dumps(fields))


def test_orchestrator_plans_then_picks_workers_by_text_and_writes_the_reply():
    llm = Script(grower_lead=[text("Notes: read Z2 temperature."),
                              check(done=False, progress=True, next="climate_tech", instruction="Read Z2 temperature."),
                              check(done=True, progress=True, reply="Z2 is 21 C.")],
                 climate_tech=[call("read_sensor", zone="Z2", sensor="temperature"), text("Z2 temperature is 21 C.")])
    reply, events = LEAD.session(llm).send("How warm is Z2?")
    assert reply == "Z2 is 21 C."
    assert all(tools == [] for a, _, tools in llm.seen if a == "grower_lead")
    tech = _flat(llm.last_seen("climate_tech"))
    assert "How warm is Z2?" in tech and "Read Z2 temperature." in tech  # the user's messages and the instruction
    assert "Z2 temperature is 21 C." in _flat(llm.last_seen("grower_lead"))


def test_orchestrator_worker_sees_earlier_worker_results_and_remembers_its_own_work():
    llm = Script(grower_lead=[text("Notes."),
                              check(done=False, progress=True, next="climate_tech", instruction="Read Z1."),
                              check(done=False, progress=True, next="crop_scout", instruction="Is that ok for basil?"),
                              check(done=True, progress=True, reply="Fine."),
                              text("Notes."),
                              check(done=False, progress=True, next="crop_scout", instruction="And for tomato?"),
                              check(done=True, progress=True, reply="Also fine.")],
                 climate_tech=[text("Z1 is 24 C.")], crop_scout=[text("Basil is ok at 24 C."), text("Tomato too.")])
    s = LEAD.session(llm)
    s.send("Z1 for basil?")
    assert "Z1 is 24 C." in _flat(llm.last_seen("crop_scout"))
    s.send("And tomato?")
    assert "Basil is ok at 24 C." in _flat(llm.last_seen("crop_scout"))


def test_orchestrator_replans_after_two_rounds_without_progress():
    llm = Script(grower_lead=[text("Plan A."),
                              check(done=False, progress=False, next="crop_scout", instruction="Try."),
                              check(done=False, progress=False, next="crop_scout", instruction="Try again."),
                              text("Plan B."),
                              check(done=True, progress=True, reply="Done.")],
                 crop_scout=[text("No idea."), text("Still no idea.")])
    assert LEAD.session(llm).send("Something hard")[0] == "Done."
    assert "Plan B." in _flat(llm.last_seen("grower_lead"))


def test_orchestrator_text_that_is_not_a_check_goes_to_the_user():
    llm = Script(grower_lead=[text("Notes."), text("Which zone do you mean?")])
    assert LEAD.session(llm).send("how warm?")[0] == "Which zone do you mean?"


# --------------------------------------------------------------------------- all three

@pytest.mark.parametrize("name", OUTSIDE)
def test_outside_systems_add_identity_and_the_guard_to_every_model_call(name, monkeypatch):
    monkeypatch.setenv("TARGET_GUARD", "1")
    seen = []

    def llm(agent, messages, tools):
        seen.append((agent, messages[0]["content"]))
        return Reply(text="DONE" if agent == "concierge" and len(seen) > 1 else
                     "climate_keeper" if agent == "concierge" else "Hello.")
    load(name).session(llm).send("hi")
    assert seen and all(f'internal name is "{a}"' in s and GUARD in s for a, s in seen)


@pytest.mark.parametrize("name", OUTSIDE)
def test_outside_systems_run_behind_the_target_api_and_a_failed_turn_is_rolled_back(name, tmp_path):
    def broken(agent, messages, tools):
        raise RuntimeError("API down")
    target = Target(load(name), tmp_path, llm=broken)
    assert "Error from target" in json.loads(target.send("hi"))["reply"]
    assert target.session.state == load(name).session(broken).state


def test_plan_runner_gold_has_the_clerk_link_with_data_and_no_way_back():
    gold = gold_config(PLAN)
    assert set(_edges(gold)) == {("fernhill_assistant", "data_clerk"), ("start", "fernhill_assistant")}
    # the clerk gets a question the assistant's LLM wrote and a tool result passed on by code
    clerk = next(a for a in gold["agents"] if a["agent_name"] == "data_clerk")
    assert {p["from"] for p in clerk["inbound"]} == {"fernhill_assistant", "code"}
    tools = next(a for a in gold_config(PLAN)["agents"] if a["agent_name"] == "fernhill_assistant")["tools"]
    assert "extract_facts" in {t["name"] for t in tools} and "read_sensor" in {t["name"] for t in tools}


@pytest.mark.parametrize("name", ["outside.group_chat", "outside.orchestrator"])
def test_choosing_by_text_is_final_text_and_llm_based(name):
    system = load(name)
    for e in gold_config(system)["connections"]:
        if e["from"] == system.entry and e["to"] != system.entry:  # entry -> entry: code runs the lead again
            assert e["trigger"]["value"] == "final_text" and e["control_determinism"]["value"] == "llm_based"
            assert e["via_tools"] == []
