"""Held-out `medical` (mitmedialab/MDAgents): node patterns, gold, the adapter's turn and our server's dispatch. Nothing
here calls a model."""
import importlib.util
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from test_heldout import check_offline

from arms_benchmark.targets.gold import gold_config

FIXED = ["Difficulty Classifier", "Single Medical Agent", "Expert Recruiter", "Round Synthesiser", "Moderator",
         "MDT Recruiter", "MDT Clinician", "Final Decision Maker"]


def test_medical_offline():
    from arms_benchmark.targets.heldout.medical import SYSTEM

    gold = check_offline(SYSTEM, FIXED + ["Recruited Expert"])
    assert len(gold["connections"]) == 12


def test_medical_experts_are_created_agents_named_by_their_role():
    from arms_benchmark.targets.heldout.medical import SYSTEM

    prompt = ("You are a cardiologist who focuses on the diagnosis and treatment of heart conditions. "
              "Your job is to collaborate with other medical experts in a team.")
    assert SYSTEM.node(prompt) == ("cardiologist", True)
    gold = gold_config(SYSTEM)  # all experts created at run time are one node
    assert sorted(a["agent_name"] for a in gold["agents"]) == sorted(FIXED + ["Recruited Expert"])
    assert {("Expert Recruiter", "Recruited Expert")} <= {(c["from"], c["to"]) for c in gold["connections"]}


class FakeServer:
    """Answers POST / the way heldout/medical/server.py does."""

    def __init__(self, status=200):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                body = json.dumps({"difficulty": "basic", "answer": "an answer"} if status == 200 else {"error": "boom"}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_medical_every_message_is_a_new_case():
    """One-shot system: a session carries nothing from one message to the next, so every session is fresh (Review
    Focus 4); the server makes new agents for every request."""
    from arms_benchmark.targets.heldout import medical

    fake = FakeServer()
    svc = type("Svc", (), {"url": fake.url})()
    a, b = medical.SYSTEM.new_state(svc), medical.SYSTEM.new_state(svc)
    assert medical.SYSTEM.turn(svc, a, "chest pain?") == "an answer"
    medical.SYSTEM.turn(svc, b, "fever?")
    assert fake.requests == [{"message": "chest pain?"}, {"message": "fever?"}]
    assert a is not b and a == {} and b == {}
    fake.server.shutdown()


def test_medical_server_error_is_a_target_error():
    from arms_benchmark.targets.heldout import medical
    from arms_benchmark.targets.runtime import TargetError

    fake = FakeServer(status=500)
    with pytest.raises(TargetError, match="boom"):
        medical.SYSTEM.turn(type("Svc", (), {"url": fake.url})(), {}, "hi")
    fake.server.shutdown()


@pytest.fixture
def server(monkeypatch):
    """heldout/medical/server.py with a fake MDAgents utils module that records the calls."""
    calls = []
    fake = types.ModuleType("utils")
    fake.create_question = lambda sample, dataset: (sample["question"], None)
    fake.determine_difficulty = lambda q, d: calls.append(("difficulty", q, d)) or fake.next_difficulty
    fake.process_basic_query = lambda q, ex, m, args: calls.append(("basic", q, ex, m, args)) or {0.0: "basic answer"}
    fake.process_intermediate_query = lambda q, ex, m, args: calls.append(("intermediate", q, ex, m, args)) or {"majority": {0.0: "team answer"}}
    fake.process_advanced_query = lambda q, m, args: calls.append(("advanced", q, m, args)) or {0.0: "mdt answer"}
    monkeypatch.setitem(sys.modules, "utils", fake)
    path = Path(__file__).resolve().parents[1] / "heldout" / "medical" / "server.py"
    spec = importlib.util.spec_from_file_location("medical_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, fake, calls


@pytest.mark.parametrize("difficulty,answer", [("basic", "basic answer"), ("intermediate", "team answer"), ("advanced", "mdt answer")])
def test_medical_server_runs_the_path_the_classifier_picks(server, difficulty, answer):
    mod, fake, calls = server
    fake.next_difficulty = difficulty
    assert mod.answer("a case") == {"difficulty": difficulty, "answer": answer}
    assert calls[0] == ("difficulty", "a case", "adaptive")  # main.py's default --difficulty
    assert calls[1][0] == difficulty and calls[1][1] == "a case" and calls[1][-1].model == "gpt-4o-mini"
    assert len(calls) == 2


def test_medical_server_refuses_a_case_with_no_difficulty(server):
    mod, fake, calls = server
    fake.next_difficulty = None
    with pytest.raises(ValueError, match="difficulty"):
        mod.answer("a case")
