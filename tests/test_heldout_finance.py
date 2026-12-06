"""Held-out finance (google/adk-samples financial-advisor): offline checks, no model call."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_heldout import check_offline

from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR, TargetError

ANALYSTS = ["data_analyst_agent", "trading_analyst_agent", "execution_analyst_agent", "risk_analyst_agent"]


def test_finance_offline():
    from arms_benchmark.targets.heldout.finance import SYSTEM

    gold = check_offline(SYSTEM, ["financial_coordinator", *ANALYSTS])
    # start, and one AgentTool call and its way back per analyst (app/agent.py:43-48)
    assert {(c["from"], c["to"]) for c in gold["connections"]} == {
        ("start", "financial_coordinator"), *{("financial_coordinator", a) for a in ANALYSTS},
        *{(a, "financial_coordinator") for a in ANALYSTS}}
    tools = {a["agent_name"]: [t["name"] for t in a.get("tools", [])] for a in gold["agents"]}
    assert tools["financial_coordinator"] == ANALYSTS and tools["data_analyst_agent"] == ["google_search"]


class FakeAdk:
    """Answers the two ADK API server routes the adapter uses, the way api_server.py does."""

    def __init__(self, events=None):
        self.requests, self.sessions = [], 0
        outer = self
        self.events = events or [
            {"author": "user", "content": {"role": "user", "parts": [{"text": "hi"}]}},
            {"author": "financial_coordinator", "content": {"role": "model", "parts": [
                {"text": "first"}, {"functionCall": {"name": "data_analyst_agent", "args": {"request": "AAPL"}}}]}},
            {"author": "financial_coordinator", "content": {"role": "user", "parts": [
                {"functionResponse": {"name": "data_analyst_agent", "response": {"result": "report"}}}]}},
            {"author": "financial_coordinator", "content": {"role": "model", "parts": [
                {"text": "thinking", "thought": True}, {"text": "second"}]}}]

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                req = json.loads(self.rfile.read(n)) if n else None
                outer.requests.append((self.path, req))
                if self.path == "/apps/app/users/user/sessions":
                    outer.sessions += 1
                    body = json.dumps({"id": f"s{outer.sessions}", "appName": "app", "userId": "user", "state": {}, "events": []}).encode()
                    ctype = "application/json"
                else:
                    body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in outer.events)
                    ctype = "text/event-stream"
                self.send_response(200)
                self.send_header("content-type", ctype)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_finance_turn_keeps_one_adk_session_per_session():
    from arms_benchmark.targets.heldout import finance

    fake = FakeAdk()
    svc = type("Svc", (), {"url": fake.url})()
    a, b = finance.SYSTEM.new_state(svc), finance.SYSTEM.new_state(svc)
    assert a["session_id"] != b["session_id"]
    assert finance.SYSTEM.turn(svc, a, "hi") == f"first{MESSAGE_SEPARATOR}second"
    finance.SYSTEM.turn(svc, a, "more")
    finance.SYSTEM.turn(svc, b, "hi")
    runs = [r for p, r in fake.requests if p == "/run_sse"]
    assert [r["sessionId"] for r in runs] == [a["session_id"], a["session_id"], b["session_id"]]
    assert runs[0] == {"appName": "app", "userId": "user", "sessionId": a["session_id"],
                       "newMessage": {"role": "user", "parts": [{"text": "hi"}]}, "streaming": False}
    fake.server.shutdown()


def test_finance_turn_raises_on_an_error_event():
    from arms_benchmark.targets.heldout import finance

    fake = FakeAdk(events=[{"error": "ValueError: boom"}])
    svc = type("Svc", (), {"url": fake.url})()
    with pytest.raises(TargetError, match="boom"):
        finance.SYSTEM.turn(svc, finance.SYSTEM.new_state(svc), "hi")
    fake.server.shutdown()
