"""Engine side of the launcher's JIT prewarm (HERMES_JIT_PREWARM=1, src/hermes/server/prewarm.py): after vLLM's
memory-profiling pass the marker is written and the prewarm process group exits."""
from __future__ import annotations

import os
import sys

from hermes.engine.plugin_log import _log


def _patch_jit_prewarm_exit() -> None:
    """Prewarm start (launch.py, `jit_prewarm`): run vLLM's memory profiling once so every kernel it compiles lands in
    the on-disk JIT caches, then exit the engine process. A100 2026-12-09: with empty Triton caches the profiling pass
    of the same build reports ~2.2 GiB more consumed memory (17.2-17.5 vs 15.0-15.3 GiB) and the 262144-token KV
    requirement no longer fits (v1.0.5 and v1.2.0 alike); the next start with filled caches is normal."""
    try:
        from vllm.v1.worker import gpu_worker
    except Exception as e:  # noqa: BLE001
        _log("jit prewarm: worker not patched (%s)" % e)
        return
    orig = gpu_worker.Worker.determine_available_memory

    def determine_available_memory(self):
        rc = 0
        try:
            orig(self)
        except Exception as e:  # noqa: BLE001
            rc = 3
            _log("jit prewarm: profiling raised %s: %s" % (type(e).__name__, e))
        marker = os.environ.get("HERMES_JIT_PREWARM_MARKER")
        if rc == 0 and marker:
            try:
                os.makedirs(os.path.dirname(marker), exist_ok=True)
                with open(marker, "w") as f:
                    f.write("profiling pass completed\n")
            except OSError as e:
                _log("jit prewarm: marker not written (%s)" % e)
        _log("jit prewarm: profiling pass done, JIT caches written; engine exits (rc %d)" % rc)
        sys.stdout.flush()
        sys.stderr.flush()
        # the launcher started the prewarm in its own session (process group): end the API server with us
        # instead of letting it wait for an engine that is gone
        import signal
        os.killpg(os.getpgrp(), signal.SIGKILL)
        os._exit(rc)
    gpu_worker.Worker.determine_available_memory = determine_available_memory
    _log("jit prewarm: engine will exit after the memory profiling pass")
