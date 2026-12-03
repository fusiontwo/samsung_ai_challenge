"""Static checks on our own sources: no managed memory / UVM, no answer caching hooks."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
BANNED = ["cudaMallocManaged", "cudaMemAdvise", "managed_memory", "expandable_segments:True,managed",
          "torch.cuda.memory.CUDAPluggableAllocator"]


def test_no_managed_memory():
    for p in SRC.rglob("*.py"):
        t = p.read_text()
        for b in BANNED:
            assert b not in t, f"{b} in {p}"
