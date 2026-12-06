"""google/adk-samples, contrib/python/financial-advisor/: investment advice on Google ADK. Runs the sample's own FastAPI
app (app/fast_api_app.py, ADK's API server); one ADK session per session, messages sent to /run_sse as the ADK web UI
sends them. See heldout/finance/.
"""
from __future__ import annotations

import json
import urllib.request

from arms_benchmark.env import target_env
from arms_benchmark.targets.heldout import HELDOUT_DIR, HeldoutSystem, free_port, start_process, system_env, venv_python
from arms_benchmark.targets.runtime import MESSAGE_SEPARATOR, TargetError

ROOT = HELDOUT_DIR / ".src" / "finance"
APP, USER = "app", "user"


def start_service(forwarder_port, log):
    port = free_port()
    env = system_env(forwarder_port, {
        "MODEL_NAME": "openai/gpt-6-luna",  # ADK resolves openai/* to LiteLlm, which reads OPENAI_BASE_URL and the key
        **target_env(("TAVILY_API_KEY",)),  # for the swapped google_search tool
        "HTTPS_PROXY": f"http://127.0.0.1:{forwarder_port}", "NO_PROXY": "127.0.0.1,localhost",  # search via CONNECT
        "PYTHON_DOTENV_DISABLED": "1",  # load_dotenv() walks up to this repo's .env; the system must not read our keys
        "USE_IN_MEMORY_SESSION": "1",  # no Cloud Trace / Cloud Logging export, even where Google credentials exist
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",  # LiteLLM would fetch its price list from GitHub at import
    })
    return start_process([venv_python(ROOT), "-m", "uvicorn", "app.fast_api_app:app", "--host", "127.0.0.1", "--port", port],
                         ROOT / "contrib" / "python" / "financial-advisor", env, f"http://127.0.0.1:{port}", "/health",
                         log.parent / "service.log")


def _post(url: str, body: dict | None):
    data = json.dumps(body).encode() if body is not None else b""
    return urllib.request.urlopen(urllib.request.Request(url, data, {"content-type": "application/json"}), timeout=600)


def new_state(service) -> dict:
    """A new ADK session, made the way the web UI makes one (no model call)."""
    with _post(f"{service.url}/apps/{APP}/users/{USER}/sessions", None) as r:
        return {"session_id": json.load(r)["id"]}


def turn(service, state: dict, message: str) -> str:
    """One user message through /run_sse with streaming off (the web UI's default); the reply is the coordinator's text
    of each event, as the chat shows it. Tool calls and results are left out."""
    req = {"appName": APP, "userId": USER, "sessionId": state["session_id"],
           "newMessage": {"role": "user", "parts": [{"text": message}]}, "streaming": False}
    texts = []
    with _post(service.url + "/run_sse", req) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if "error" in event or event.get("errorMessage"):
                raise TargetError(f"finance server error: {event.get('error') or event.get('errorMessage')}")
            content = event.get("content") or {}
            if event.get("partial") or content.get("role") != "model":
                continue
            if text := "".join(p.get("text") or "" for p in content.get("parts") or [] if not p.get("thought")):
                texts.append(text)
    return MESSAGE_SEPARATOR.join(texts)


SYSTEM = HeldoutSystem(
    "finance",
    [("financial_coordinator", r"Act as a specialized financial advisory assistant"),
     ("data_analyst_agent", r"Agent Role: data_analyst"),
     ("trading_analyst_agent", r"Overall Goal for trading_analyst"),
     ("execution_analyst_agent", r"To generate a detailed and reasoned execution plan for the provided_trading_strategy"),
     ("risk_analyst_agent", r"Generate a detailed and reasoned risk analysis for the provided trading strategy")],
    start_service=start_service, turn=turn, new_state=new_state,
)
