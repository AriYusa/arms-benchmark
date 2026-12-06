# finance: google/adk-samples, `contrib/python/financial-advisor/`

Pinned commit `e05958ea5c6577c84e04c0f5063fe1e8544f5b00` (latest on the default branch, 2026-11-14).
References are to that commit (paths under `contrib/python/financial-advisor/`, line numbers before the patch) and to
the installed packages in `heldout/.src/finance/.venv` (Python 3.11.13, `google-adk` 2.6.2, `litellm` 1.85.7,
`google-genai` 2.16.0, `fastapi` 0.141.1). The sample pins every dependency in its own `uv.lock`, so there is no
`requirements.lock` here.

## Setup

```
python heldout/fetch.py finance
cd heldout/.src/finance/contrib/python/financial-advisor
UV_PROJECT_ENVIRONMENT=<repo>/heldout/.src/finance/.venv uv sync --frozen --python 3.11
```

`uv sync --frozen` is the sample's own install command (`Dockerfile:30`); Python 3.11 is its Docker base
(`Dockerfile:15`). It installs the default `dev` group too, as the Dockerfile does. That group brings `litellm`
(through `google-adk[eval]`), which ADK needs for a non-Gemini model. No package is added.

## Changes to the system

- `patch.diff`: one change, in `app/sub_agents/data_analyst/agent.py`. ADK's `google_search`
  (`google/adk/tools/google_search_tool.py:97`) is a Gemini built-in: for any other model it raises
  "Google search tool is not supported for model ..." (`google_search_tool.py:91-94`). It becomes a plain function
  `google_search(query: str) -> dict` that posts the query to Tavily (`https://api.tavily.com/search`, Tavily's
  defaults for everything else) and returns Tavily's JSON. Same name; same description: the built-in's only
  description is the string `google_search` (`google_search_tool.py:57`), so the function's docstring is that string.
  The parameter is `query: str`. Nothing else changes.
- Model setting, by environment only (no code change): `MODEL_NAME=openai/gpt-6-luna`. Every agent reads
  `MODEL_NAME` (`app/agent.py:29`, `sub_agents/*/agent.py:23-24`; shipped value `gemini-3.6-flash` in
  `.env.example:8`). ADK resolves `openai/.*` to `LiteLlm` (`google/adk/models/__init__.py`, `'LiteLlm'` patterns),
  and LiteLLM's OpenAI provider reads `OPENAI_BASE_URL` (`litellm/main.py:2102`) and `OPENAI_API_KEY`, which
  `system_env` sets to the forwarder and a placeholder. Calls go to `/v1/chat/completions`, not streamed. The system
  prompt is the first message, role `system` (`google/adk/models/lite_llm.py:2367-2371`).
- Search traffic: `HTTPS_PROXY` points at the forwarder, whose CONNECT allows only `api.tavily.com:443`. Checked
  offline: the swapped tool sends `CONNECT api.tavily.com:443` to the proxy (urllib honours `HTTPS_PROXY`).
- Environment settings the adapter adds (hosting only, no code change):
  - `PYTHON_DOTENV_DISABLED=1`. `app/__init__.py:25-28` and `app/fast_api_app.py:32` call `load_dotenv()`, which walks
    up from the file to the first `.env` it finds: this repo's own `.env`. The setting keeps our keys out of the
    system. It also skips `.env.example`, whose other values (`GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_LOCATION`,
    `APP_URL`, `AGENT_VERSION`) only matter for Gemini, Vertex and the A2A agent card (`app_utils/a2a.py:146-147`).
  - `USE_IN_MEMORY_SESSION=1`: turns off Cloud Trace and Cloud Logging export, which would start if this machine had
    Google credentials (`fast_api_app.py:41-44`, `:84-86`).
  - `LITELLM_LOCAL_MODEL_COST_MAP=True`: LiteLLM would otherwise fetch its price list from GitHub at import, past the
    forwarder.
- Storage: nothing to swap. Sessions are ADK's `InMemorySessionService` unless `SESSION_SERVICE_URI` or
  `GOOGLE_CLOUD_AGENT_ENGINE_ID` is set (`app_utils/services.py:41-67`); artifacts are `InMemoryArtifactService`
  unless `LOGS_BUCKET_NAME` is set (`services.py:70-75`). Neither is set.
- Service: `app/fast_api_app.py` as shipped, run with `uvicorn app.fast_api_app:app`. It is ADK's API server
  (`get_fast_api_app`, `fast_api_app.py:78-88`) with the dev web UI. The adapter does what the web UI does:
  `POST /apps/app/users/user/sessions` once per harness session (`google/adk/cli/api_server.py:1337-1345`), then
  `POST /run_sse` per message (`api_server.py:1724`) with `streaming: false`. That is the UI's default: it sends
  `streaming: this.useSse()`, and `useSse` is false unless the browser's local storage says otherwise
  (`google/adk/cli/browser/main-KSQARI5D.js`); the server's default is also false (`api_server.py:453`). The reply is
  the text of every `model` event, joined (thoughts, tool calls and tool results left out). Health: `GET /health`
  (`api_server.py:1149`).
- Checked offline, with a fake OpenAI server in place of the forwarder (no real model, no search): the service
  starts, a message runs through `/run_sse`, the coordinator's four tool calls in one answer run the four analysts at
  the same time, and every request's system prompt names its node. Tool shapes in `gold.json` were copied from those
  recorded requests, so they are exactly what the model is offered. The smoke start through `SYSTEM.running()` wrote
  no forwarder line (no call, nothing refused).
