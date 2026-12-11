"""Log lines of the HERMES vLLM plugin: `[hermes] (pid N) ...` on stderr (vLLM reconfigures logging after plugins
load, so the plugin does not use the logging module)."""
from __future__ import annotations

import os


def _log(msg: str, *args) -> None:
    # vLLM reconfigures logging after plugins load (existing loggers may be disabled): write to stderr directly.
    import sys
    print(f"[hermes] (pid {os.getpid()}) " + (msg % args if args else msg), file=sys.stderr, flush=True)
