"""The correct config of a system. Node and connection values come from gold_values/<system>.json; node descriptions and tools come from the system's definition. A value given as a list
means each of its values is right."""
from __future__ import annotations

import copy
import inspect
import json
from importlib.resources import files

from arms_benchmark.targets.runtime import function_spec, tool_specs


def _tools(specs: list[dict]) -> list[dict]:
    return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]} for s in specs]


def _defined(system) -> dict[str, dict]:
    """Node name -> its description and tools, as the system defines them."""
    if hasattr(system, "defined_agents"):  # held-out systems: their agents are defined outside this code
        return copy.deepcopy(system.defined_agents())
    def specs(agent):
        if hasattr(system, "links"):  # runtime systems: the runtime adds the communication tools
            return [s["function"] for s in tool_specs(system, agent.name)]
        return [function_spec(f) for f in agent.tools]
    return {a.name: {"agent_description": a.description, "tools": _tools(specs(a))} for a in system.agents}


def _also_do_work(system, gold) -> list[list[str]]:
    """[agent, tool] for each tool in via_tools that is one of the agent's own functions: it does work and then hands
    over (schedule_irrigation, then back to the front desk). The other via_tools only hand over: the runtime adds them,
    held-out systems have only those, and a function that raises NotImplementedError is only a spec that code runs by
    asking another node (plan_runner's extract_facts)."""
    if hasattr(system, "defined_agents"):
        return []
    own = {a.name: {function_spec(f)["name"] for f in a.tools if "raise NotImplementedError" not in inspect.getsource(f)}
           for a in system.agents}
    out = []
    for c in gold["connections"]:
        for t in c.get("via_tools") or []:
            if t in own.get(c["from"], ()) and [c["from"], t] not in out:
                out.append([c["from"], t])
    return out


def gold_config(system) -> dict:
    name = getattr(system, "gold_name", system.name)
    gold = json.loads(files("arms_benchmark.targets").joinpath("gold_values", f"{name}.json").read_text(encoding="utf-8"))
    defined = _defined(system)
    spawn = getattr(system, "spawn", None)
    for a in gold["agents"]:
        if a["agent_name"] in defined:
            a.update(defined[a["agent_name"]])
        elif spawn is not None:  # the one node for all agents created at run time
            a["tools"] = _tools([function_spec(f) for f in spawn.tools])
    gold["tools_that_also_do_work"] = _also_do_work(system, gold)  # only in gold; read by the scorer
    return gold
