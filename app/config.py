"""Central settings: model names, token prices, SLO, data paths."""
import os
import threading
from pathlib import Path

ROUTER_MODEL = "gpt-4o-mini"
WORKER_MODEL = "gpt-4.1-mini"

# USD per 1M tokens (input, output) — OpenAI list prices given in the brief.
PRICES_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),  # flagship, used only for the comparison in DECISIONS.md
}

ROUTER_TIMEOUT_S = 5.0
WORKER_TIMEOUT_S = 10.0
RECURSION_LIMIT = 6
SLO_TARGET_MS = int(os.getenv("SLO_TARGET_MS", "6000"))

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# One process-wide lock around every read-modify-write of the JSON/CSV "databases".
file_lock = threading.RLock()


def DATA_DIR() -> Path:
    """Resolved on every call so tests can point DATA_DIR at a temp folder."""
    path = Path(os.getenv("DATA_DIR", _PROJECT_ROOT / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES_PER_1M[model]
    return (input_tokens * inp + output_tokens * out) / 1_000_000
