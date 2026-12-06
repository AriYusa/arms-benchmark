# airline: openai/openai-cs-agents-demo, `python-backend/`

Pinned commit `bd7bfca0f5abf50529370814c3e7c88542011925` (latest on the default branch, 2026-11-14).
References are to that commit (`python-backend/...`) and to the installed packages in `heldout/.src/airline/.venv`
(`openai-agents` 0.6.2, `openai-chatkit` 1.4.0, `openai` 2.9.0; full list in `requirements.lock`). The repo's
`requirements.txt` pins nothing, so the packages are the versions released before the pinned commit
(`uv pip install --exclude-newer 2025-12-11T18:03:50Z`). With today's versions the server breaks: `server.py:270-271`
reads `on_invoke_handoff.__code__`, which is a `functools.partial` in openai-agents 0.24.0, so every handoff to the
Booking or Seat agent ends in a ChatKit `stream.error`.

## Setup

```
python heldout/fetch.py airline
uv venv heldout/.src/airline/.venv --python 3.12
uv pip install --python heldout/.src/airline/.venv/Scripts/python.exe -r heldout/airline/requirements.lock
# requirements.lock = what --exclude-newer 2025-12-11T18:03:50Z -r python-backend/requirements.txt gave
```

## Changes to the system

- There is no `patch.diff`: no code change.
- Model setting: the Agents SDK's default OpenAI client reads `OPENAI_BASE_URL`, so the adapter points it at the
  forwarder by environment. The forwarder sends every call (`MODEL = "gpt-5.2"`, `agents.py:25`;
  `GUARDRAIL_MODEL = "gpt-4.1-mini"`, `guardrails.py:14`) as `gpt-6-luna`. The SDK uses the Responses API
  (`/v1/responses`); the forwarder logs it.
- Hosting-only logging: `OPENAI_AGENTS_DISABLE_TRACING=1`. Tracing would post every run to OpenAI's trace endpoint,
  past the forwarder. `main.py:31` sets `OPENAI_TRACING_DISABLED`, which the SDK does not read.
- Service: `main.py` (FastAPI) as shipped, which serves `server.py`'s `AirlineServer` at `POST /chatkit`. The adapter
  sends `threads.create` for the first message of a session and `threads.add_user_message` after it, as the demo's
  ChatKit UI does. The reply is the text of every `assistant_message` item of the stream, joined.
