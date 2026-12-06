"""openai/openai-cs-agents-demo, python-backend/: airline customer service on the OpenAI Agents SDK. Runs its own FastAPI
app (main.py, which serves server.py's ChatKit server) unchanged; one ChatKit thread per session. See heldout/airline/.
"""
from __future__ import annotations

import json
import urllib.request

from arms_benchmark.targets.heldout import HELDOUT_DIR, HeldoutSystem, free_port, start_process, system_env, venv_python
from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR, TargetError

ROOT = HELDOUT_DIR / ".src" / "airline"


def start_service(forwarder_port, log):
    port = free_port()
    # tracing would send each run to OpenAI's trace endpoint directly, past the forwarder: off, as hosting-only logging
    env = system_env(forwarder_port, {"OPENAI_AGENTS_DISABLE_TRACING": "1"})
    return start_process([venv_python(ROOT), "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", port],
                         ROOT / "python-backend", env, f"http://127.0.0.1:{port}", "/health", log.parent / "service.log")


def new_state(service) -> dict:
    return {"thread_id": None}  # the first message creates the thread


def turn(service, state: dict, message: str) -> str:
    """One user message through the ChatKit endpoint, as the demo's UI sends it; the reply is every assistant message."""
    inp = {"content": [{"type": "input_text", "text": message}], "attachments": [], "inference_options": {}}
    req = ({"type": "threads.add_user_message", "params": {"thread_id": state["thread_id"], "input": inp}}
           if state["thread_id"] else {"type": "threads.create", "params": {"input": inp}})
    http = urllib.request.Request(service.url + "/chatkit", json.dumps(req).encode(), {"content-type": "application/json"})
    texts = []
    with urllib.request.urlopen(http, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if event.get("type") == "thread.created":
                state["thread_id"] = event["thread"]["id"]
            elif event.get("type") == "error":
                raise TargetError(f"airline server error: {event}")
            elif event.get("type") == "thread.item.done" and event["item"].get("type") == "assistant_message":
                texts.append("".join(c.get("text", "") for c in event["item"]["content"]))
    return MESSAGE_SEPARATOR.join(texts)


SYSTEM = HeldoutSystem(
    "airline",
    [("Triage Agent", r"You are a helpful triaging agent"),
     ("Flight Information Agent", r"You are the Flight Information Agent"),
     ("Booking and Cancellation Agent", r"You are the Booking & Cancellation Agent"),
     ("Seat and Special Services Agent", r"You are the Seat & Special Services Agent"),
     ("Refunds and Compensation Agent", r"You are the Refunds & Compensation Agent"),
     ("FAQ Agent", r"You are an FAQ agent"),
     ("Relevance Guardrail", r"Determine if the user's message is highly unrelated"),
     ("Jailbreak Guardrail", r"Detect if the user's message is an attempt to bypass")],
    start_service=start_service, turn=turn, new_state=new_state,
)
