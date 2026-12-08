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
    sel = hq * nb * 4 * 4                             # mean mass, importance, argsort (int64), gathered masses
    side = max_chunk * hq * d * 2 if shadow else 0    # shadow mode: sparse rows next to the dense ones
    return blse + qs + sel + side + (8 << 20)
