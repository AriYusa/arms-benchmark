# research: bytedance/deer-flow (DeerFlow 2.3.0-dev, LangGraph)

Pinned commit `085b52b5f39a2dc6ca23f207584763bc17d3950b` (latest on the default branch, 2026-11-14, committed
2026-11-14T22:17:14+08:00). References are to that commit. `backend/...` paths are short for
`backend/packages/harness/deerflow/...` when they start with `deerflow/`; `frontend/src/...` is the web UI.
Framework references are to the installed packages: `langgraph` 1.2.14, `langchain` 1.3.14, `langchain-core` 1.4.9,
`langchain-openai` 1.2.1, `tavily-python` 0.7.23.

## Setup

Every dependency is pinned by the repo's own `backend/uv.lock`, so there is no `requirements.lock`. Both
environments install it frozen (`uv sync --locked`):

```
python heldout/fetch.py research
# host venv, only for reading the source and dumping prompts (not used by the adapter):
cd heldout/.src/research/backend && UV_PROJECT_ENVIRONMENT=../.venv uv sync --locked --python 3.12
# the image the adapter runs (the adapter also builds it, cached, on start):
docker build -t arms-benchmark-heldout-research -f heldout/research/Dockerfile --build-context harness=heldout/research heldout/.src/research
```

## Changes to the system

- There is no `patch.diff`: no code change.
- `config.yaml` here is the shipped `config.example.yaml` (what `make config` copies, `scripts/configure.py`) with
  three edits, each marked "held-out harness" in the file:
  1. Model setting: one model `gpt-6-luna`, `use: langchain_openai:ChatOpenAI`, `base_url: $OPENAI_BASE_URL`
     (the forwarder), placeholder key, `request_timeout: 600`, `max_retries: 2`: the fields of the example's
     "Example: OpenAI model" entry that are not about the model itself (`config.example.yaml:302-313`).
     `max_tokens`, `temperature`, `context_window` and `supports_vision` of that example are left out (they belong to
     gpt-4). Plus `supports_thinking: true`, added when the user chose `ultra` (2026-11-14): the UI turns any mode
     into `flash` for a model without thinking (`frontend/src/core/models/reasoning.ts:115-121`, called on every mode
     pick, `input-box.tsx:1224-1233`), so without it a UI user could not pick `ultra`. It changes no request body:
     the model has no `when_thinking_enabled` payload, so the legacy path adds nothing
     (`deerflow/models/factory.py:205-237`); checked in the recorded requests (body keys `model`, `stream`,
     `messages`, `tools` only; `reasoning_effort` is dropped as `effort_unsupported`).
  2. Search: `web_search` uses `deerflow.community.tavily.tools:web_search_tool` (the commented "requires Tavily API
     key" entry, `config.example.yaml:984-994`) instead of DuckDuckGo, the default (`:919-922`). Key from env
     `TAVILY_API_KEY` (`community/tavily/tools.py:30-31`).
  3. Fetch: `web_fetch` uses `deerflow.community.tavily.tools:web_fetch_tool` (Tavily extract, `tavily/tools.py:103`)
     instead of the Jina reader (`config.example.yaml:1241-1244`), because the forwarder lets only Tavily through.
     This tool is in the code but not listed in `config.example.yaml`. Its description differs from Jina's; gold
     has the Tavily one, as offered.
- Hosting only (no file change):
  - Auth: `DEER_FLOW_AUTH_DISABLED=1`, the Gateway's own local mode (`backend/app/gateway/auth_disabled.py:12-37`).
    Every request then runs as the one user `default`.
  - Stream bridge: in memory (no Redis): `DEER_FLOW_STREAM_BRIDGE_REDIS_URL` unset. The shipped compose file sets
    Redis (`docker/docker-compose.yaml:179`); the in-memory bridge is the framework's local default.
  - Sandbox: no change was needed. The shipped default is already `LocalSandboxProvider` with
    `allow_host_bash: false` (`config.example.yaml:1751-1756`), so the plan's "sandbox local" is the default, not a
    hosting change. "Local" here means inside our container.
  - Image: `heldout/research/Dockerfile`, like the shipped `backend/Dockerfile` (Python 3.12, uv 0.11.1,
    `uv sync --locked`, same uvicorn command), without Node, the Lark CLI and the Docker CLI, which a chat does not
    use, and without the `redis` extra. The skills and `config.yaml` are copied in where the compose file mounts them
    (`docker-compose.yaml:154-158`). The tiktoken encodings are fetched at build time, because the container cannot
    reach their download host (without them the memory module falls back to counting characters,
    `deermem/core/prompt.py:253-258`).
- Network: the system container is alone on a `docker network create --internal` network with a forwarder container
  (`python:3.12-slim` running the same `forwarder.py`, also on a normal network for egress). Inside the system
  container: `OPENAI_BASE_URL=http://<forwarder>:8080/v1`, `HTTPS_PROXY=http://<forwarder>:8080` (Tavily's httpx
  client honours it: checked in the image, `https://` is mounted on an `AsyncHTTPProxy`), `NO_PROXY=<forwarder>`.
  No host folder is mounted into the system container. The host reaches the Gateway through
  `heldout/research/relay.py`, a TCP relay in the forwarder container on a port published on 127.0.0.1. Names have a
  random suffix per run; `stop()` removes both containers and both networks. The host forwarder the base starts is not
  used; the container forwarder writes the same log file (`log.parent` mounted at `/log`).
