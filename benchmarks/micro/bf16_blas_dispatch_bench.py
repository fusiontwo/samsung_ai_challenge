"""A/B BF16 cuBLAS and cuBLASLt for the dominant Qwen prefill shapes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from hw_ceiling import SHAPES, ev_time


def compare(m, n, k, iters):
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    outputs = {backend: torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
               for backend in ("cublas", "cublaslt")}
    times = {backend: [] for backend in outputs}
    for order in (("cublas", "cublaslt"), ("cublaslt", "cublas"), ("cublas", "cublaslt")):
        for backend in order:
            torch.backends.cuda.preferred_blas_library(backend)
            y = outputs[backend]
            times[backend].append(ev_time(lambda: torch.mm(x, w.t(), out=y), iters))
    difference = outputs["cublas"].float() - outputs["cublaslt"].float()
    magnitude = outputs["cublas"].float().norm().item()
    return {
        "m": m, "n": n, "k": k, "flops": 2 * m * n * k,
        "cublas_ms": 1e3 * median(times["cublas"]), "cublaslt_ms": 1e3 * median(times["cublaslt"]),
        "different_bf16_elements": int(torch.count_nonzero(difference)),
        "max_absolute_error": difference.abs().max().item(), "relative_l2_error": difference.norm().item() / magnitude,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=(1088, 7616))
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(748)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    shapes = [(name, n, k, count) for name, (n, k, count) in SHAPES.items() if n <= 100000]
    rows = []
    for m in args.rows:
        for name, n, k, count in shapes:
            result = {"shape": name, "calls_per_full_forward": count, **compare(m, n, k, args.iters)}
            rows.append(result)
            print(json.dumps(result), flush=True)
    report = {"scope": "isolated synthetic BF16 GEMMs; cuBLASLt preference may fall back per operation",
              "gpu": torch.cuda.get_device_name(), "shapes": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
