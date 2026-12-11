"""Launcher configs: YAML files that may `extends` a parent (nested mappings are merged, the child wins)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


def load_config(path: str | os.PathLike) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("extends", None)
    if base:
        cfg = _deep_merge(load_config(Path(path).parent / base), cfg)
    return cfg


def _deep_merge(parent: dict, child: dict) -> dict:
    """child overrides parent; nested dicts (e.g. hermes.env) are merged recursively, not replaced."""
    out = dict(parent)
    for k, v in child.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
