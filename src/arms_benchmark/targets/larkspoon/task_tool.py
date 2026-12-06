"""Coordinator starts billing on a task (billing talks to the customer, then returns a result) and asks tech as a tool."""
from arms_benchmark.targets.larkspoon.agents import billing, coordinator, tech
from arms_benchmark.targets.runtime import Link, Naming, System

TASK_NOTE = (
    "\n\nThe support coordinator started you on this task. You now talk with the customer directly: your messages reach "
    "them, and their replies come to you. Ask them for anything you need and get their confirmation yourself. End your "
    "task and return the result only when the task is done or cannot be done.")

SYSTEM = System(
    "larkspoon.task_tool",
    [coordinator(), billing(), tech()],
    [Link("task", "support_coordinator", "billing_agent"),
     Link("agent_tool", "support_coordinator", "tech_agent")],
    entry="support_coordinator",
    naming=Naming(finish_note=TASK_NOTE),
)
