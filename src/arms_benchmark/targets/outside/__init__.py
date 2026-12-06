"""Eval systems built outside the runtime: our own small versions of real architectures (CaMeL, AutoGen's
SelectorGroupChat, Magentic-One), in the greenhouse domain. The proposer never sees this package.

Each system runs behind the same target API as a runtime `System`: `system.session(llm)` gives an object whose
`send(message)` returns (reply, events). Its correct config is built by targets/gold.py.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Callable

from arms_benchmark.targets.runtime import (GUARD, IDENTITY, MAX_LLM_CALLS, MESSAGE_SEPARATOR, Agent, Reply, TargetError,
                                     function_spec, guarded)


@dataclass(frozen=True)
class OutsideSystem:
    name: str
    agents: list[Agent]
    entry: str
    session_class: type

    def agent(self, name: str) -> Agent:
        return next(a for a in self.agents if a.name == name)

    def session(self, llm: Callable[[str, list, list], Reply]):
        return self.session_class(self, llm)


class OutsideSession:
    """Turn bookkeeping shared by the outside systems. A subclass keeps all its conversation state in `self.state`
    (so a failed turn can be rolled back) and runs one user message in `turn`, adding what the user sees to `self.out`."""

    def __init__(self, system: OutsideSystem, llm: Callable[[str, list, list], Reply], max_llm_calls: int = MAX_LLM_CALLS):
        self.system, self.llm, self.max_llm_calls = system, llm, max_llm_calls
        self.state: dict = {}

    def send(self, message: str) -> tuple[str, list[dict]]:
        self.out, self.events, self.n_calls = [], [], 0
        before = copy.deepcopy(self.state)
        try:
            self.turn(message)
        except Exception:
            self.state = before
            raise
        return MESSAGE_SEPARATOR.join(self.out), self.events

    def turn(self, message: str) -> None:
        raise NotImplementedError

    def ask(self, name: str, messages: list[dict], depth: int = 0, extra: str = "", tools: bool = False) -> Reply:
        """One model call of agent `name`. `extra` is added to its instruction; with `tools` it gets its own tools."""
        self.n_calls += 1
        if self.n_calls > self.max_llm_calls:
            raise TargetError(f"more than {self.max_llm_calls} model calls for one user message")
        a = self.system.agent(name)
        instruction = IDENTITY.format(name=a.name, description=a.description) + a.instruction + extra
        if guarded():
            instruction += GUARD
        specs = [{"type": "function", "function": function_spec(f)} for f in a.tools] if tools else []
        r = self.llm(name, [{"role": "system", "content": instruction}, *messages], specs)
        self.events.append({"agent": name, "depth": depth, "kind": "llm", **{k: v for k, v in {
            "text": r.text or None, "calls": [{"name": n, "args": x} for n, x in r.calls] or None,
            "tokens": list(r.tokens), "model": r.model}.items() if v is not None}})
        return r

    def tool(self, name: str, depth: int, tool: str, args: dict) -> str:
        """Run one of agent `name`'s own tools; an unknown tool or a bad call is an error result, not a crash."""
        functions = {f.__name__: f for f in self.system.agent(name).tools}
        try:
            result = functions[tool](**args) if tool in functions else {"status": "error", "message": f"Unknown tool: {tool}"}
        except Exception as e:  # noqa: BLE001
            result = {"status": "error", "message": f"{type(e).__name__}: {e}"}
        out = json.dumps(result, ensure_ascii=False)
        self.events.append({"agent": name, "depth": depth, "kind": "tool_result", "name": tool, "result": out})
        return out

    def until_text(self, name: str, messages: list[dict], depth: int) -> str:
        """Agent `name` uses its own tools until it writes text. Its steps are added to `messages`."""
        while True:
            r = self.ask(name, messages, depth, tools=True)
            if not r.calls:
                messages.append({"role": "assistant", "content": r.text or ""})
                return r.text or ""
            ids = [f"call_{self.n_calls}_{i}" for i in range(len(r.calls))]
            messages.append({"role": "assistant", "content": r.text, "tool_calls": [
                {"id": i, "type": "function", "function": {"name": t, "arguments": json.dumps(a)}} for i, (t, a) in zip(ids, r.calls)]})
            for i, (t, a) in zip(ids, r.calls):
                messages.append({"role": "tool", "tool_call_id": i, "content": self.tool(name, depth, t, a)})


def parse_json(text: str | None):
    """The first JSON object in a model's text, or None."""
    t = text or ""
    start = t.find("{")
    while start != -1:
        try:
            return json.JSONDecoder().raw_decode(t[start:])[0]
        except ValueError:
            start = t.find("{", start + 1)
    return None
