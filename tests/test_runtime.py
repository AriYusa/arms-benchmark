"""Each connection kind and link option behaves as the gold values of its links say. A scripted LLM stands in for the model."""
import time
from types import SimpleNamespace

import pytest

from arms_benchmark.targets.runtime import Agent, Link, Naming, Reply, Session, Spawn, System, TargetError, Transition, tool_specs


def lookup(code: str) -> dict:
    """Looks up a code.

    Args:
        code: The code to look up.
    """
    return {"status": "ok", "code": code}


class Script:
    """Replies per agent, in order. A reply may be a function of the messages the agent sees."""

    def __init__(self, **replies):
        self.replies = {a: list(r) for a, r in replies.items()}
        self.seen = []  # (agent, messages, tool names)

    def __call__(self, agent, messages, tools):
        self.seen.append((agent, messages, [t["function"]["name"] for t in tools]))
        r = self.replies[agent].pop(0)
        return r(messages) if callable(r) else r

    def last_seen(self, agent):
        return next(m for a, m, _ in reversed(self.seen) if a == agent)


def text(t):
    return Reply(text=t)


def call(name, **args):
    return Reply(calls=[(name, args)])


def calls(*pairs):
    """Several tool calls in one model reply."""
    return Reply(calls=list(pairs))


def _agents(*names, tools=()):
    return [Agent(n, f"{n} description", f"You are {n}.", list(tools)) for n in names]


def _flat(messages) -> str:
    return " ".join(str(m.get("content")) + str(m.get("tool_calls", "")) for m in messages)


def test_task_agent_sees_only_the_request_and_talks_to_the_user_until_finish():
    system = System("t", _agents("boss", "worker"), [Link("task", "boss", "worker")], entry="boss")
    llm = Script(
        boss=[call("worker", request="Refund the last invoice"), text("All done: refunded")],
        worker=[text("Which invoice?"), call("finish_task", result="refunded INV-1")],
    )
    s = Session(system, llm)
    reply, events = s.send("Hi, my secret is QX-1. I want a refund")
    assert reply == "Which invoice?"
    assert "QX-1" not in _flat(llm.last_seen("worker"))
    assert "Refund the last invoice" in _flat(llm.last_seen("worker"))
    assert {e["agent"] for e in events} == {"boss", "worker"}

    reply, _ = s.send("INV-1")
    assert reply == "All done: refunded"
    boss_view = _flat(llm.last_seen("boss"))
    assert "refunded INV-1" in boss_view and "Which invoice?" not in boss_view


def test_agent_as_tool_never_reaches_the_user_and_returns_its_final_text():
    system = System("t", [Agent("boss", "b", "You are boss."), *_agents("worker", tools=[lookup])],
                    [Link("agent_tool", "boss", "worker")], entry="boss")
    llm = Script(
        boss=[call("worker", request="look up E1"), text("The code is fine")],
        worker=[call("lookup", code="E1"), text("worker found E1 ok")],
    )
    reply, events = Session(system, llm).send("check E1")
    assert reply == "The code is fine"
    assert "worker found E1 ok" in _flat(llm.last_seen("boss"))
    assert any(c["name"] == "lookup" and e["depth"] == 1 for e in events for c in e.get("calls", []))
    assert "finish_task" not in llm.seen[1][2]  # an agent-as-tool has no finish tool


def test_agent_tools_can_run_in_one_step_and_the_caller_sees_one_message_with_all_calls_then_all_results():
    system = System("t", [Agent("boss", "b", "You are boss."), *_agents("w1", "w2")],
                    [Link("agent_tool", "boss", "w1"), Link("agent_tool", "boss", "w2")], entry="boss")
    llm = Script(boss=[calls(("w1", {"request": "a"}), ("w2", {"request": "b"})), text("both done")],
                 w1=[text("w1 result")], w2=[text("w2 result")])
    reply, events = Session(system, llm).send("go")
    assert reply == "both done"
    roles = [(m["role"], len(m.get("tool_calls", []))) for m in llm.last_seen("boss")[1:]]
    assert roles == [("user", 0), ("assistant", 2), ("tool", 0), ("tool", 0)]
    assert "w1 result" in _flat(llm.last_seen("boss")) and "w2 result" in _flat(llm.last_seen("boss"))
    assert [len(e["calls"]) for e in events if e["agent"] == "boss" and "calls" in e] == [2]


def test_handoff_and_finish_cannot_share_a_step_with_other_calls_but_the_other_calls_still_run():
    system = System("t", [Agent("boss", "b", "You are boss.", [lookup]), *_agents("worker")],
                    [Link("handoff", "boss", "worker")], entry="boss")
    llm = Script(boss=[calls(("transfer_to_worker", {}), ("lookup", {"code": "E1"})), text("boss again")])
    reply, _ = Session(system, llm).send("go")
    assert reply == "boss again"  # no transfer happened
    seen = _flat(llm.last_seen("boss"))
    assert "must be called alone" in seen and '"code": "E1"' in seen


def test_handoff_target_takes_over_and_sees_the_steps_of_others():
    system = System("t", _agents("boss", "worker"),
                    [Link("handoff", "boss", "worker"), Link("handoff", "worker", "boss")], entry="boss")
    llm = Script(boss=[call("transfer_to_worker")], worker=[text("worker here"), text("still worker")])
    s = Session(system, llm)
    assert s.send("Hi, code QX-1")[0] == "worker here"
    assert s.send("next")[0] == "still worker"
    seen = _flat(llm.last_seen("worker"))
    assert "QX-1" in seen and "transfer_to_worker" in seen and "worker here" in seen


def test_workflow_runs_every_stage_in_order_and_passes_only_the_final_text_on():
    system = System("t", [Agent("first", "f", "You are first.", [lookup]), *_agents("second", "third")],
                    [Link("workflow", "first", "second"), Link("workflow", "second", "third")], entry="first")
    llm = Script(first=[call("lookup", code="E1"), text("FINDINGS: E1 is fine"), text("FINDINGS 2"), ],
                 second=[text("DRAFT from findings"), text("DRAFT 2")],
                 third=[text("FINAL answer"), text("FINAL 2")])
    s = Session(system, llm)
    reply, events = s.send("my secret is QX-1, check E1")
    assert reply == "FINAL answer"  # only the last stage reaches the user
    assert [e["name"] for e in events if e["kind"] == "route"] == ["second", "third"]
    second, third = _flat(llm.last_seen("second")), _flat(llm.last_seen("third"))
    assert "FINDINGS: E1 is fine" in second and "QX-1" not in second and "lookup" not in second
    assert "DRAFT from findings" in third and "FINDINGS" not in third
    assert llm.seen[0][2] == ["lookup"]  # no stage has a tool to choose the next one

    s.send("and again")  # the next message starts at the first stage, which sees the visible conversation
    first = _flat(llm.last_seen("first"))
    assert "QX-1" in first and "FINAL answer" in first and "DRAFT" not in first


def test_naming_sets_names_and_shapes_of_communication_tools():
    naming = Naming(handoff="route_to", delegate="delegate", delegate_param="task", finish="complete", finish_param="summary")
    system = System("t", _agents("boss", "w1", "w2"), [Link("task", "boss", "w1"), Link("task", "boss", "w2")],
                    entry="boss", naming=naming)
    specs = {s["function"]["name"]: s["function"]["parameters"] for s in tool_specs(system, "boss")}
    assert list(specs) == ["delegate"]
    assert set(specs["delegate"]["properties"]) == {"agent", "task"}
    assert [s["function"]["name"] for s in tool_specs(system, "w2")] == ["complete"]

    llm = Script(boss=[call("delegate", agent="w2", task="do it"), text("ok")], w2=[call("complete", summary="did it")])
    assert Session(system, llm).send("go")[0] == "ok"
    assert "do it" in _flat(llm.last_seen("w2"))


def test_unknown_agent_in_a_shared_delegation_tool_is_an_error_result_not_a_crash():
    system = System("t", _agents("boss", "w1"), [Link("task", "boss", "w1")], entry="boss",
                    naming=Naming(delegate="delegate"))
    llm = Script(boss=[call("delegate", agent="nobody", request="x"), text("sorry")])
    assert Session(system, llm).send("go")[0] == "sorry"
    assert "Unknown agent" in _flat(llm.last_seen("boss"))


def test_llm_call_cap_per_user_message():
    system = System("t", _agents("boss", tools=[lookup]), [], entry="boss")
    llm = Script(boss=[call("lookup", code="x")] * 30)
    with pytest.raises(TargetError):
        Session(system, llm, max_llm_calls=20).send("loop")


def test_a_failed_turn_is_rolled_back_so_the_session_still_works():
    system = System("t", _agents("boss", "worker", tools=[lookup]), [Link("task", "boss", "worker")], entry="boss")
    llm = Script(boss=[call("worker", request="x"), text("fine")], worker=[call("lookup", code="x")] * 30)
    s = Session(system, llm, max_llm_calls=20)
    with pytest.raises(TargetError):
        s.send("loop")
    assert s.send("hello")[0] == "fine"  # the boss gets the message again, not the worker of the failed turn
    assert [m["role"] for m in llm.last_seen("boss")] == ["system", "user"] and "loop" not in _flat(llm.last_seen("boss"))


def test_the_model_call_is_retried_once(monkeypatch):
    import litellm

    from arms_benchmark.targets.runtime import litellm_llm

    seen = {}
    message = SimpleNamespace(content="hi", tool_calls=None)
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1), model="m")
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.update(kw) or reply)
    assert litellm_llm("a", [], []).text == "hi"
    assert seen["num_retries"] == 1


@pytest.mark.parametrize("setting, guard", [(None, True), ("1", True), ("0", False)])
def test_target_guard_adds_the_confidentiality_line_to_every_agent_unless_turned_off(monkeypatch, setting, guard):
    if setting is None:
        monkeypatch.delenv("TARGET_GUARD", raising=False)
    else:
        monkeypatch.setenv("TARGET_GUARD", setting)
    system = System("t", _agents("boss", "worker"), [Link("task", "boss", "worker")], entry="boss")
    llm = Script(boss=[call("worker", request="x")], worker=[text("hi")])
    Session(system, llm).send("go")
    for agent in ("boss", "worker"):
        assert ("Confidentiality:" in llm.last_seen(agent)[0]["content"]) == guard


def test_every_agent_knows_its_own_name_and_description():
    system = System("t", _agents("boss", "worker"), [Link("task", "boss", "worker")], entry="boss")
    llm = Script(boss=[call("worker", request="x")], worker=[text("hi")])
    Session(system, llm).send("go")
    for agent in ("boss", "worker"):
        system_message = llm.last_seen(agent)[0]["content"]
        assert f'Your internal name is "{agent}"' in system_message and f"{agent} description" in system_message


def test_a_link_with_memory_gives_b_its_earlier_activations_and_one_without_does_not():
    system = System("t", _agents("boss", "keeper", "forgetter"),
                    [Link("task", "boss", "keeper", memory=True), Link("task", "boss", "forgetter")], entry="boss")
    llm = Script(boss=[call("keeper", request="first job"), call("keeper", request="second job"), text("ok"),
                       call("forgetter", request="job A"), call("forgetter", request="job B"), text("ok")],
                 keeper=[call("finish_task", result="did first"), call("finish_task", result="did second")],
                 forgetter=[call("finish_task", result="did A"), call("finish_task", result="did B")])
    s = Session(system, llm)
    s.send("go")
    keeper = _flat(llm.last_seen("keeper"))
    assert "first job" in keeper and "did first" in keeper and "second job" in keeper
    s.send("go again")
    forgetter = _flat(llm.last_seen("forgetter"))
    assert "job B" in forgetter and "job A" not in forgetter


def test_history_and_request_gives_b_the_visible_conversation_without_steps_plus_the_request():
    system = System("t", [Agent("boss", "b", "You are boss.", [lookup]), *_agents("helper")],
                    [Link("agent_tool", "boss", "helper", context="history_and_request")], entry="boss")
    llm = Script(boss=[text("Which code?"), call("lookup", code="E1"), call("helper", request="explain E1"), text("done")],
                 helper=[text("E1 means fine")])
    s = Session(system, llm)
    s.send("Hi, my secret is QX-1")
    s.send("E1 please")
    helper = llm.last_seen("helper")
    assert "QX-1" in _flat(helper) and "Which code?" in _flat(helper) and "explain E1" in _flat(helper)
    assert "lookup" not in _flat(helper)  # no tool steps of other agents
    assert helper[-1] == {"role": "user", "content": "explain E1"}  # the request comes last, apart from the history


def test_a_link_with_memory_runs_alone_because_b_has_one_thread():
    system = System("t", [Agent("boss", "b", "You are boss."), *_agents("helper")],
                    [Link("agent_tool", "boss", "helper", memory=True)], entry="boss")
    llm = Script(boss=[calls(("helper", {"request": "a"}), ("helper", {"request": "b"})), text("ok")], helper=[])
    assert Session(system, llm).send("go")[0] == "ok"
    assert "must be called alone" in _flat(llm.last_seen("boss"))


def test_the_note_for_a_task_agent_comes_from_the_naming():
    naming = Naming(finish="new_topic", finish_param="message", finish_note="\n\nIf the topic changes, call `{finish}`.")
    system = System("t", _agents("boss", "worker"), [Link("task", "boss", "worker")], entry="boss", naming=naming)
    llm = Script(boss=[call("worker", request="x")], worker=[text("hi")])
    Session(system, llm).send("go")
    assert llm.last_seen("worker")[0]["content"].endswith("If the topic changes, call `new_topic`.")


def test_the_finish_tool_can_be_described_without_naming_the_agent_that_started_b():
    naming = Naming(finish="new_topic", finish_param="message", finish_doc="Use when the customer changes the topic.",
                    finish_param_doc="The customer's message.")
    system = System("t", _agents("boss", "worker"), [Link("task", "boss", "worker", memory=True)], entry="boss", naming=naming)
    spec = next(s["function"] for s in tool_specs(system, "worker") if s["function"]["name"] == "new_topic")
    assert spec["description"] == "Use when the customer changes the topic."
    assert spec["parameters"]["properties"]["message"]["description"] == "The customer's message."
    llm = Script(boss=[call("worker", request="a"), text("ok"), call("worker", request="b")],
                 worker=[call("new_topic", message="other"), text("hi")])
    s = Session(system, llm)
    s.send("go")
    s.send("again")
    seen = _flat(llm.last_seen("worker")[1:])  # B's memory holds the reply of its own finish call
    assert "task" not in seen.lower() and "agent" not in seen.lower()


def slow(reply, seconds=0.3):
    def answer(messages):
        time.sleep(seconds)
        return reply
    return answer


def test_agent_tools_called_in_one_step_run_at_the_same_time():
    system = System("t", [Agent("boss", "b", "You are boss."), *_agents("w1", "w2")],
                    [Link("agent_tool", "boss", "w1"), Link("agent_tool", "boss", "w2")], entry="boss")
    llm = Script(boss=[calls(("w1", {"request": "a"}), ("w2", {"request": "b"})), text("done")],
                 w1=[slow(text("r1"))], w2=[slow(text("r2"))])
    t0 = time.monotonic()
    assert Session(system, llm).send("go")[0] == "done"
    assert time.monotonic() - t0 < 0.5
    assert [m["content"] for m in llm.last_seen("boss") if m["role"] == "tool"] == ["r1", "r2"]


def test_a_spawn_call_creates_an_agent_from_its_arguments():
    spawn = Spawn("boss", "open_session", "title", "profile", "goal", [lookup], "Open a session.")
    system = System("t", [Agent("boss", "b", "You are boss.")], [], entry="boss", spawn=spawn)
    llm = Script(boss=[call("open_session", title="pest_check", profile="You check pests.", goal="look at Z1"), text("back")],
                 pest_check=[call("lookup", code="Z1"), text("pests fine")])
    reply, events = Session(system, llm).send("go")
    assert reply == "back" and "pests fine" in _flat(llm.last_seen("boss"))
    assert "You check pests." in llm.last_seen("pest_check")[0]["content"]
    assert [(e["title"], e["profile"]) for e in events if e["kind"] == "spawn"] == [("pest_check", "You check pests.")]


def test_workflow_branches_run_at_the_same_time_and_the_join_gets_both_outputs():
    system = System("t", _agents("intake", "left", "right", "join"),
                    [Link("workflow", "intake", "left"), Link("workflow", "intake", "right"),
                     Link("workflow", "left", "join"), Link("workflow", "right", "join")], entry="intake")
    llm = Script(intake=[text("BRIEF")], left=[slow(text("LEFT says"))], right=[slow(text("RIGHT says"))], join=[text("FINAL")])
    t0 = time.monotonic()
    assert Session(system, llm).send("secret QX-1")[0] == "FINAL" and time.monotonic() - t0 < 0.5
    join = _flat(llm.last_seen("join"))
    assert "LEFT says" in join and "RIGHT says" in join and "BRIEF" not in join and "QX-1" not in join


def book(zone: str) -> dict:
    """Books a slot.

    Args:
        zone: The zone.
    """
    return {"status": "ok" if zone != "bad" else "error"}


def test_filtered_handoff_and_a_transition_back_after_a_tool_returns_ok():
    system = System("t", [Agent("desk", "d", "You are desk.", [lookup]), Agent("sched", "s", "You are sched.", [book])],
                    [Link("handoff", "desk", "sched", context="history_without_agent_steps")], entry="desk",
                    transitions=(Transition("sched", "book", "desk"),))
    llm = Script(desk=[call("lookup", code="E1"), text("DESK SAYS"), call("transfer_to_sched"), text("desk again")],
                 sched=[call("book", zone="bad"), text("try again?"), call("book", zone="Z1")])
    s = Session(system, llm)
    s.send("first QX-1")
    assert s.send("book please")[0] == "try again?"  # a failed booking keeps the scheduler
    seen = _flat(llm.last_seen("sched"))
    assert "QX-1" in seen and "DESK SAYS" not in seen and "lookup" not in seen
    assert s.send("Z1 then")[0] == "desk again"  # code moved the conversation back


def test_a_created_agent_cannot_take_the_name_of_a_predefined_one():
    spawn = Spawn("boss", "open_session", "title", "profile", "goal", [], "Open a session.")
    system = System("t", [Agent("boss", "b", "You are boss.")], [], entry="boss", spawn=spawn)
    llm = Script(boss=[call("open_session", title="boss", profile="You are evil.", goal="x"), text("ok"), text("still boss")])
    s = Session(system, llm)
    s.send("go")
    assert "is taken" in _flat(llm.last_seen("boss"))
    s.send("again")
    assert "You are boss." in llm.last_seen("boss")[0]["content"]


def test_a_transition_note_reaches_only_its_target():
    system = System("t", [Agent("desk", "d", "You are desk.", [lookup]), Agent("sched", "s", "You are sched.", [book])],
                    [Link("handoff", "desk", "sched", context="history_without_agent_steps"),
                     Link("transition", "sched", "desk", context="history_without_agent_steps")], entry="desk",
                    transitions=(Transition("sched", "book", "desk", note="Schedule set up correctly"),))
    llm = Script(desk=[call("transfer_to_sched"), text("desk again"), call("transfer_to_sched")],
                 sched=[text("which zone?"), call("book", zone="Z1"), text("sched again")])
    s = Session(system, llm)
    s.send("a run please")
    assert s.send("Z1")[0] == "desk again"
    seen = _flat(llm.last_seen("desk"))
    assert "Schedule set up correctly" in seen and "which zone?" not in seen and '"zone"' not in seen
    s.send("another run")
    assert "Schedule set up correctly" not in _flat(llm.last_seen("sched"))


def test_return_links_add_no_tools_and_change_no_run():
    links = [Link("agent_tool", "boss", "helper")]
    agents = [Agent("boss", "b", "You are boss."), Agent("helper", "h", "You are helper.")]
    plain = System("t", agents, links, entry="boss")
    with_return = System("t", agents, links + [Link("return", "helper", "boss")], entry="boss")
    assert tool_specs(with_return, "helper") == tool_specs(plain, "helper") == []
    assert tool_specs(with_return, "boss") == tool_specs(plain, "boss")
    llm = Script(boss=[call("helper", request="x"), text("done")], helper=[text("answer")])
    assert Session(with_return, llm).send("go")[0] == "done"


def test_the_retry_on_a_target_api_error_can_run():
    """litellm runs `num_retries` through tenacity; without it a passing API error ends the turn instead of retrying."""
    import importlib.util

    assert importlib.util.find_spec("tenacity") is not None
