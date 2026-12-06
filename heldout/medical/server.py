"""Our small HTTP server around MDAgents (mitmedialab/MDAgents), run in the system's own venv with the clone as working
directory. It calls MDAgents' own entry points and nothing else, the way main.py does for one dataset row:

    create_question -> determine_difficulty -> process_basic_query | process_intermediate_query | process_advanced_query

Every message is a new case (main.py's loop body, main.py:36-46). A user message has no answer options, so the
question goes through the branch main.py takes for a dataset other than medqa: `create_question` returns it unchanged
(utils.py:238), and the medqa-only few-shot steps are skipped (utils.py:260, :330), so the example rows main.py loads
are not used and are passed as []. The other settings are main.py's defaults (main.py:17-18).

    python server.py <port>      GET /health -> 200 (no model call); POST / {"message"} -> {"difficulty", "answer"}

The reply is sent only after the processing function returns; MDAgents runs every call in that thread, one after
another, so no work of a message is left when it answers.
"""
import json
import sys
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, HTTPServer

import utils

ARGS = Namespace(dataset="chat", model="gpt-4o-mini", difficulty="adaptive", num_samples=1)


def answer(message: str) -> dict:
    question, _ = utils.create_question({"question": message}, ARGS.dataset)
    difficulty = utils.determine_difficulty(question, ARGS.difficulty)
    if difficulty == "basic":
        decision = utils.process_basic_query(question, [], ARGS.model, ARGS)
    elif difficulty == "intermediate":
        decision = utils.process_intermediate_query(question, [], ARGS.model, ARGS)
    elif difficulty == "advanced":
        decision = utils.process_advanced_query(question, ARGS.model, ARGS)
    else:  # main.py would stop with a NameError here (main.py:41-46)
        raise ValueError("the difficulty classifier named no difficulty")
    decision = decision.get("majority", decision)  # intermediate wraps it (utils.py:452)
    return {"difficulty": difficulty, "answer": decision[0.0]}  # temp_responses keys by temperature (utils.py:65-79)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["content-length"])))["message"]
        try:
            self._send(200, answer(message))
        except Exception as e:  # noqa: BLE001 - the adapter turns it into a target error
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
