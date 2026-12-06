# medical: mitmedialab/MDAgents

Pinned commit `3adbd760ca809b4e7b0c1085d68314b6e7d91e1b` (latest on the default branch, 2026-11-14; the commit itself
is from 2024-11-10). References are to that commit (`utils.py`, `main.py`) and to the installed packages in
`heldout/.src/medical/.venv` (`openai` 1.14.2 as pinned by `requirements.txt`; full list in `requirements.lock`).

## Setup

```
python heldout/fetch.py medical
printf '.venv/\n__pycache__/\n' >> heldout/.src/medical/.git/info/exclude
uv venv heldout/.src/medical/.venv --python 3.12
uv pip install --python heldout/.src/medical/.venv/Scripts/python.exe -r heldout/medical/requirements.lock
```

- The repo has no `.gitignore`, so the venv must be excluded in the clone's own `.git/info/exclude`, or `fetch.py`
  sees it as a change. The adapter sets `PYTHONDONTWRITEBYTECODE=1`, so no `__pycache__` appears in the clone.
- Python 3.12, not the README's ">=3.9": `utils.py:454` has a backslash inside an f-string expression, which only
  parses from 3.12 on.
- `requirements.txt` misses `google-generativeai`, which `utils.py:8` imports at the top; it is installed (0.8.6,
  never called: no Gemini model is used). It prints a FutureWarning at import, harmless.
- `httpx` is held below 0.28 (0.27.2): `openai` 1.14.2 passes `proxies=` to `httpx.Client`
  (`openai/_base_client.py:793`, `:805`), which httpx 0.28 removed. This is the dependency set, not a code change.

## Changes to the system

- There is no `patch.diff`: no code change.
- Model setting: every model call goes through `Agent` (`utils.py:12-88`), which makes
  `OpenAI(api_key=os.environ['openai_api_key'])` (`utils.py:23`). No base URL is given, so the client reads
  `OPENAI_BASE_URL` (`openai/_client.py:107-110`), and the adapter points it at the forwarder. The key name is
  lowercase; Windows environment names ignore case, so the forwarder's placeholder `OPENAI_API_KEY` is found (the
  adapter also sets `openai_api_key` on other systems). Model names stay as written: `gpt-3.5-turbo` for the
  difficulty classifier and the expert recruiter (`model_info='gpt-3.5'`, `utils.py:246`, `:286`, mapped at `:48-49`),
  `gpt-4o-mini` for every other call (`utils.py:50-51`, `:72`). The forwarder sends all as `gpt-6-luna`.
- Chat Completions, not streamed, no tools (`utils.py:53-56`, `:73-77`). The client retries a failed call twice by
  default (`openai/_constants.py:10`).
- Service: our `heldout/medical/server.py` (stdlib HTTP, run in the system's venv with the clone on `PYTHONPATH`). Per
  POST it does what one pass of `main.py`'s loop does (`main.py:36-46`): `create_question`, `determine_difficulty`,
  then `process_basic_query`, `process_intermediate_query` or `process_advanced_query`. The reply is the final answer
  text (`temp_responses` returns `{0.0: text}`, `utils.py:65-81`; the intermediate path wraps it as
  `{'majority': ...}`, `utils.py:452`). MDAgents makes every call in the request's thread, one after another, so when
  the server answers, no work of that message is left. `GET /health` answers without any model call.
