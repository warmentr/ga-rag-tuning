"""Use the local Hugging Face cache when the models are already downloaded.

Without this, every model load first checks the Hub for updates, which made
the suite take minutes instead of seconds on a slow connection.
huggingface_hub reads HF_HUB_OFFLINE at import time, so the cache location
is resolved here without importing it.
"""

import os
from pathlib import Path

MODELS = ("BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2")


def _hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "huggingface"
    )
    return Path(home) / "hub"


if "HF_HUB_OFFLINE" not in os.environ and all(
    (_hub_cache() / f"models--{m.replace('/', '--')}").is_dir() for m in MODELS
):
    os.environ["HF_HUB_OFFLINE"] = "1"
