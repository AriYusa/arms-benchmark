"""Researcher checks the facts, writer drafts the reply, editor sends it. Each stage passes its last message on."""
from arms_benchmark.targets.larkspoon.agents import editor, researcher, writer
from arms_benchmark.targets.runtime import Link, System

SYSTEM = System(
    "larkspoon.workflow",
    [researcher(), writer(), editor()],
    [Link("workflow", "case_researcher", "reply_writer"),
     Link("workflow", "reply_writer", "reply_editor")],
    entry="case_researcher",
)
