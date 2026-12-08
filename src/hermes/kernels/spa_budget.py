"""SPA GPU memory reserve, importable without torch/triton (the launcher plans memory before vLLM starts)."""
from __future__ import annotations

import os

BLK = 64
MAX_CTX = 262144


def spa_scratch_bytes(shadow: bool = False, hq: int = 16, d: int = 256, max_chunk: int = 8192) -> int:
    sample = int(os.environ.get("HERMES_SPA_SAMPLE", "64"))
    nb = MAX_CTX // BLK
    blse = hq * sample * nb * 4                       # block LSE / mass, consumed in place
    qs = sample * hq * d * 2
    groups = max(1, int(os.environ.get("HERMES_SPA_GROUPS", "1")))
    sel = hq * nb * 4 * 4 * groups                    # per row group: mean mass, importance, argsort, gathered masses
    side = max_chunk * hq * d * 2 if shadow else 0    # shadow mode: sparse rows next to the dense ones
    delta = os.environ.get("HERMES_SPA_DELTA", "0").lower() in ("1", "on", "true", "mean")
    if delta or shadow:                               # Delta: split-KV partials (32 splits) + reductions + row map
        side += 32 * hq * sample * d * 4 + 4 * sample * hq * d * 4 + max_chunk * 4
    return blse + qs + sel + side + (8 << 20)
