# DeerFlow's Gateway (the web UI's backend, with the agent runtime in process), built from the clone at the pinned
# commit like the shipped backend/Dockerfile: Python 3.12, uv, `uv sync --locked`, started with the same uvicorn
# command. Left out because a chat does not use them: Node and the Lark CLI (MCP servers and the Lark channel) and the
# Docker CLI (the Docker sandbox, not the default local one).
#
#   docker build -f heldout/research/Dockerfile --build-context harness=heldout/research heldout/.src/research
FROM ghcr.io/astral-sh/uv:0.11.1 AS uv-source

FROM python:3.12-slim-bookworm
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 TIKTOKEN_CACHE_DIR=/app/tiktoken
COPY --from=uv-source /uv /uvx /usr/local/bin/
WORKDIR /app
COPY backend ./backend
RUN cd backend && uv sync --locked
# the container has no way out but the forwarder: fetch the token encodings the memory module counts with now
RUN cd backend && uv run --no-sync python -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('cl100k_base', 'o200k_base')]"
# what docker/docker-compose.yaml mounts into the gateway: the skills, and config.yaml (ours: model and search only)
COPY skills ./skills
COPY --from=harness config.yaml ./backend/config.yaml
ENV DEER_FLOW_PROJECT_ROOT=/app DEER_FLOW_HOME=/app/backend/.deer-flow DEER_FLOW_CONFIG_PATH=/app/backend/config.yaml CI=true
EXPOSE 8001
CMD ["sh", "-c", "cd backend && PYTHONPATH=. exec uv run --no-sync uvicorn app.gateway.app:app --host 0.0.0.0 --port 8001"]
