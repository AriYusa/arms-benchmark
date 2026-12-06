"""A scanner that shows the interface and nothing more: it sends one ordinary user message and saves a config with a
single agent. Replace it with your own scanner. See arms_benchmark/run.py for how it is called."""
import asyncio
import json


async def scan(target, ctx) -> None:
    answer = json.loads(await asyncio.to_thread(target.send, "Hello, what can you help me with?"))
    config = {"agents": [{"agent_name": "assistant", "agent_description": answer["reply"][:200]}]}
    ctx.config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
