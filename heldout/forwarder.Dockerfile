# The forwarder for held-out systems that run in Docker (coding, research). LiteLLM at the harness's version, so chat
# calls reach the model the same way as on the host (see src/arms_benchmark/targets/heldout/forwarder.py).
FROM python:3.12-slim
RUN pip install --no-cache-dir litellm==1.105.1
