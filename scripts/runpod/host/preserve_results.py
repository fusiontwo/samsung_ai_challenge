#!/usr/bin/env python3
"""Make a pulled pod results directory durable and re-verifiable (2026-12-12: q65/q66 raw files were lost with /tmp).

    preserve_results.py results/a100pod/<session> [--backup-root ~/hermes_a100_backup]

1. SHA256SUMS in the results directory: every file, including the git-ignored raw ones (server.log, requests.jsonl,
   trace.json). The manifest goes into git, so any later copy of a raw file can be checked against it.
2. <run>/engine_trace.log.gz next to each server.log: only the engine's own `[hermes] step|memtrace|stepprof|req|...`
   lines (no prompt, gold or output text; a line with a quote of more than 200 characters is dropped), the input of
   benchmarks/analysis/critical_path.py. Not git-ignored: the step-level evidence stays in the repository.
3. A tar.gz of the whole directory (raw files included) under the backup root, outside /tmp and outside any git
   worktree, with its own sha256 printed and appended to <backup-root>/INDEX.tsv.
Idempotent: re-running rewrites the manifest and makes a new tarball only when the content changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import tarfile
import time
from pathlib import Path

KEEP = re.compile(r"\[hermes\] (step|memtrace|stepprof|req|slo|sched|kv|ctrl|edf|settle|bank|sprint|pool|plugin|pth_seg|"
                  r"lldce|kernel_warm|prof|host kv)|^INFO .*(Avg prompt throughput|KV cache|Maximum concurrency)")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--backup-root", default=str(Path.home() / "hermes_a100_backup"))
    a = ap.parse_args()
    root = Path(a.results).resolve()
    for log in root.rglob("server.log"):
        out = log.with_name("engine_trace.log.gz")
        kept = [ln for ln in log.read_text(errors="replace").splitlines()
                if KEEP.search(ln) and not re.search(r'"[^"]{200,}"', ln)]
        with gzip.open(out, "wt") as f:
            f.write("\n".join(kept) + "\n")
        print(f"{out.relative_to(root)}: {len(kept)} engine lines")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    manifest = "".join(f"{sha256(p)}  {p.relative_to(root)}\n" for p in files)
    (root / "SHA256SUMS").write_text(manifest)
    digest = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    broot = Path(a.backup_root).expanduser()
    broot.mkdir(parents=True, exist_ok=True)
    tgz = broot / f"{root.name}-{digest}.tar.gz"
    if not tgz.exists():
        tmp = tgz.with_suffix(".part")
        with tarfile.open(tmp, "w:gz") as t:
            t.add(root, arcname=root.name)
        os.replace(tmp, tgz)
        with open(broot / "INDEX.tsv", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\t{root}\t{tgz.name}\t{sha256(tgz)}\t{len(files)} files\n")
    print(f"SHA256SUMS: {len(files)} files (manifest {digest}); backup {tgz} ({tgz.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
