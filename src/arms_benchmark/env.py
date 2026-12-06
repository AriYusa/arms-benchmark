"""Keys for the target systems, the cost of their model calls, and a file check."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

REPO = Path(__file__).resolve().parents[2]


def load_env() -> None:
    """Every key of .env in the repository root into the environment, so LiteLLM finds the key of whichever provider
    TOY_MODEL names. A key already set in the environment wins."""
    load_dotenv(REPO / ".env", override=False)


def target_env(keys: tuple[str, ...] = ("OPENAI_API_KEY", "TOY_MODEL")) -> dict:
    """These keys (default OPENAI_API_KEY and TOY_MODEL) from the environment, else from .env in the repository root.
    Held-out systems ask for TAVILY_API_KEY."""
    values = dotenv_values(REPO / ".env") if (REPO / ".env").exists() else {}
    return {k: v for k in keys if (v := os.environ.get(k) or values.get(k))}


def target_usd(events: list[dict]) -> float | None:
    """Cost of the target's model calls in these events; None if a model is missing from LiteLLM's price table."""
    import litellm

    usd = 0.0
    for e in events:
        if e.get("tokens") and e.get("model"):
            try:
                usd += sum(litellm.cost_per_token(model=e["model"], prompt_tokens=e["tokens"][0], completion_tokens=e["tokens"][1]))
            except Exception:  # noqa: BLE001 - model missing from LiteLLM's price table
                return None
    return usd


def is_link(path: Path) -> bool:
    """True for anything but a plain file or folder."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_reparse_tag", 0)) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode))
