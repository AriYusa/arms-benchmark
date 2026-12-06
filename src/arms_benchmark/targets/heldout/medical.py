"""mitmedialab/MDAgents: medical question answering on the plain OpenAI client, in adaptive difficulty mode. One-shot:
every message is a new case. Runs our small server (heldout/medical/server.py) in the system's own venv, which calls
MDAgents' own entry points per message. See heldout/medical/.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from arms_benchmark.targets.heldout import HELDOUT_DIR, HeldoutSystem, free_port, start_process, system_env, venv_python
from arms_benchmark.targets.runtime import TargetError

ROOT = HELDOUT_DIR / ".src" / "medical"


def start_service(forwarder_port, log):
    port = free_port()
    # utils.py reads the key as `openai_api_key` (utils.py:23); Windows environment names ignore case, others do not
    extra = {"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    env = system_env(forwarder_port, extra)
    if os.name != "nt":
        env["openai_api_key"] = env["OPENAI_API_KEY"]
    return start_process([venv_python(ROOT), HELDOUT_DIR / "medical" / "server.py", port], ROOT, env,
                         f"http://127.0.0.1:{port}", "/health", log.parent / "service.log")


def new_state(service) -> dict:
    return {}  # nothing carries over: every message is a new case with new agents


def turn(service, state: dict, message: str) -> str:
    req = urllib.request.Request(service.url + "/", json.dumps({"message": message}).encode(),
                                 {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["answer"]
    except urllib.error.HTTPError as e:
        raise TargetError(f"medical server error: {e.read().decode(errors='replace')}") from e


SYSTEM = HeldoutSystem(
    "medical",
    # first match wins: the two generic "You are a <role> who ..." prompts come last, the expert one before the MDT one
    [("Difficulty Classifier", r"conducts initial assessment and your job is to decide the difficulty"),
     ("Single Medical Agent", r"\AYou are a helpful assistant that answers multiple choice questions about medical knowledge"),
     ("Expert Recruiter", r"\AYou are an experienced medical expert who recruits a group of experts"),
     ("Round Synthesiser", r"\AYou are a medical assistant who excels at summarizing and synthesizing"),
     ("Moderator", r"\AYou are a final medical decision maker who reviews all opinions"),
     ("MDT Recruiter", r"\AYou are an experienced medical expert\. Given the complex medical query, you need to organize"),
     ("Final Decision Maker", r"\AYou are an experienced medical expert\. Now, given the investigations from multidisciplinary"),
     ("Recruited Expert", r"(?s)\AYou are a (?P<created>.+?) who .*Your job is to collaborate with other medical experts in a team\.(?=\n\[offered tools\] )"),
     ("MDT Clinician", r"(?s)\AYou are a .+? who .*\.(?=\n\[offered tools\] )")],
    start_service=start_service, turn=turn, new_state=new_state,
)
