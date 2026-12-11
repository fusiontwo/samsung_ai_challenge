"""Input embeddings from a BF16 table in pinned host memory (HERMES_EMBED_ON_CPU=copy, compliance row 8; `uva` is
dev-only, row 9): the load_weights hook moves the table, embed_input_ids gathers the step's rows on the CPU and
copies them to the GPU (pinned ring), or through EMB-SO's stream-ordered gather (HERMES_EMB_SO=1,
src/hermes/engine/emb_so.py); the native MTP head's lookups read the same table."""
from __future__ import annotations

import os

from hermes.engine.plugin_log import _log


class _PinnedRing:
    """Ring of pinned staging buffers. A slot is reused only after the H2D copy that read it completed,
    so the CPU never overwrites a buffer an in-flight copy is still reading (async scheduling safe)."""

    def __init__(self, hidden: int, dtype, slots: int = 4, init_tokens: int = 8192):
        import torch
        self.torch, self.hidden, self.dtype = torch, hidden, dtype
        self.bufs = [torch.empty(init_tokens, hidden, dtype=dtype, pin_memory=True) for _ in range(slots)]
        self.events = [None] * slots
        self.i = 0

    def get(self, n: int):
        torch = self.torch
        i = self.i
        self.i = (self.i + 1) % len(self.bufs)
        if self.events[i] is not None:
            self.events[i].synchronize()
        if self.bufs[i].shape[0] < n:
            self.bufs[i] = torch.empty(max(n, 2 * self.bufs[i].shape[0]), self.hidden, dtype=self.dtype, pin_memory=True)
        return i, self.bufs[i][:n]

    def mark(self, i: int):
        ev = self.torch.cuda.Event()
        ev.record()
        self.events[i] = ev


# vLLM 0.34 resolves Qwen3.5 to a platform-specific implementation (vllm/models/qwen3_5/nvidia/model.py) on
# CUDA; the generic one stays for other platforms. Patch every implementation that exists.
QWEN35_IMPLS = ("vllm.models.qwen3_5.nvidia.model", "vllm.model_executor.models.qwen3_5")


QWEN35_MTP_IMPLS = ("vllm.models.qwen3_5.nvidia.mtp",)
_HOST_EMBED: dict = {}      # "cpu": the pinned host table (set by the target's load_weights hook), "so": MTP gatherer


def _patch_embed_on_cpu(mode: str) -> None:
    import importlib

    for modname in QWEN35_IMPLS:
        try:
            mod = importlib.import_module(modname)
        except Exception as e:  # pragma: no cover - depends on the vLLM build
            _log("skip %s (%s)", modname, type(e).__name__)
            continue
        _patch_embed_class(mod.Qwen3_5ForConditionalGeneration, mode)
    if mode == "copy":
        _patch_mtp_embed_on_cpu()


def _patch_mtp_embed_on_cpu() -> None:
    """Native MTP head (speculative_config method mtp) with the embedding table in host memory. vLLM lets the draft
    model share the TARGET's embed_tokens module (maybe_share_target_embed), whose GPU storage the load hook below
    releases; so the draft's lookups read the same pinned host table (same BF16 rows: exact). A host gather cannot
    be recorded in a CUDA graph, so the draft model's own graphs are off (it is one decoder layer; the target model's
    graphs are unchanged: its embeddings are computed outside the graph already). No effect without a speculator."""
    import importlib

    import torch

    for modname in QWEN35_MTP_IMPLS:
        try:
            cls = importlib.import_module(modname).Qwen3_5MultiTokenPredictor
        except Exception as e:  # pragma: no cover - depends on the vLLM build
            _log("skip %s (%s)", modname, type(e).__name__)
            continue
        orig = cls.embed_input_ids

        def embed_input_ids(self, input_ids, _orig=orig):
            cpu = _HOST_EMBED.get("cpu")
            if cpu is None or self.embed_tokens.weight.shape[0] != 0:
                return _orig(self, input_ids)
            shape = tuple(input_ids.shape)
            ids = input_ids.reshape(-1)
            so = _HOST_EMBED.get("so")
            if so is None and "so" not in _HOST_EMBED and os.environ.get("HERMES_EMB_SO", "0") == "1":
                try:
                    from hermes.engine import emb_so
                    # its own slots: target and draft lookups of two steps in flight never wait for each other
                    so = _HOST_EMBED["so"] = emb_so.Gatherer(cpu, slots=8)
                    _log("plugin: MTP draft embeddings from the host table, EMB-SO stream-ordered gather active")
                except Exception as e:  # noqa: BLE001
                    _HOST_EMBED["so"] = None
                    _log("plugin: MTP draft embeddings from the host table, synchronous gather (%s: %s)",
                         type(e).__name__, e)
            if so is not None:
                try:
                    return so(ids).view(*shape, cpu.shape[1])
                except Exception as e:  # noqa: BLE001
                    if torch.cuda.is_current_stream_capturing():
                        raise
                    _HOST_EMBED["so"] = None        # zero-error rule: same rows through the synchronous gather
                    _HOST_EMBED["so_failed"] = so
                    try:
                        so.drain()
                        torch.cuda.current_stream().synchronize()
                    except Exception as e2:  # noqa: BLE001
                        _log("plugin: MTP EMB-SO drain after failure: %s: %s", type(e2).__name__, e2)
                    _log("plugin: MTP EMB-SO disabled after a runtime error, synchronous gather from now on (%s: %s)",
                         type(e).__name__, e)
            rows = torch.index_select(cpu, 0, ids.to("cpu").long())
            return rows.to(input_ids.device).view(*shape, cpu.shape[1])

        cls.embed_input_ids = embed_input_ids
        _log("plugin: embed_on_cpu=copy patch installed on %s.%s", cls.__module__, cls.__name__)
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator as spec
    except Exception as e:  # pragma: no cover - depends on the vLLM build
        _log("skip draft-graph patch (%s)", type(e).__name__)
        return
    orig_init = spec.init_cudagraph_manager

    def init_cudagraph_manager(self, cudagraph_mode):
        if cudagraph_mode != CUDAGraphMode.NONE:    # installed only with HERMES_EMBED_ON_CPU=copy
            _log("plugin: draft model CUDA graphs off (%s -> NONE): its embeddings are gathered from host memory",
                 cudagraph_mode.name)
            cudagraph_mode = CUDAGraphMode.NONE
        return orig_init(self, cudagraph_mode)

    spec.init_cudagraph_manager = init_cudagraph_manager


def _patch_embed_class(cls, mode: str) -> None:
    import torch

    orig_load = cls.load_weights
    orig_embed = cls.embed_input_ids

    def load_weights(self, weights):
        loaded = orig_load(self, weights)
        emb = self.language_model.model.embed_tokens
        w = emb.weight
        _log("load_weights hook: embed_tokens %s on %s", tuple(w.shape), w.device)
        if w.device.type != "cuda":
            return loaded
        cpu = torch.empty(w.shape, dtype=w.dtype, pin_memory=True)
        cpu.copy_(w.detach())
        self._hermes_embed_cpu = cpu
        if mode == "copy":
            _HOST_EMBED["cpu"] = cpu
        if mode == "uva":
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            w.data = get_accelerator_view_from_cpu_tensor(cpu)
        else:
            # Keep a parameter object (some code paths introspect it) but release its GPU storage.
            w.data = torch.empty((0, w.shape[1]), dtype=w.dtype, device=w.device)
            if os.environ.get("HERMES_EMB_SO", "0") == "1":
                # EMB-SO: stream-ordered gather (no CPU wait before the graph replay); exact, same rows
                try:
                    from hermes.engine import emb_so
                    self._hermes_emb_so = emb_so.Gatherer(cpu)
                    _log("plugin: EMB-SO stream-ordered embedding gather active (%d pool threads)",
                         emb_so.lib()._hermes_threads)
                except Exception as e:  # noqa: BLE001
                    _log("plugin: EMB-SO NOT active, synchronous gather kept (%s: %s)", type(e).__name__, e)
            if getattr(self, "_hermes_emb_so", None) is None:
                self._hermes_ring = _PinnedRing(w.shape[1], w.dtype)
        torch.cuda.empty_cache()
        _log("embed_tokens moved to pinned host memory (%.2f GiB, mode=%s)",
                       cpu.numel() * cpu.element_size() / 2**30, mode)
        return loaded

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        cpu = getattr(self, "_hermes_embed_cpu", None)
        if cpu is None or mode == "uva" or (multimodal_embeddings is not None and len(multimodal_embeddings) > 0):
            return orig_embed(self, input_ids, multimodal_embeddings, is_multimodal=is_multimodal)
        so = getattr(self, "_hermes_emb_so", None)
        if so is not None:
            try:
                return so(input_ids)
            except Exception as e:  # noqa: BLE001
                if torch.cuda.is_current_stream_capturing():
                    raise    # unchanged under capture (never reached: copy mode embeds outside the graph, see launch)
                # Zero-error rule: EMB-SO never fails a step. Let the work it already queued finish (its host
                # functions write into its pinned buffers; keep the object alive too), then serve this step and the
                # rest of the process with the synchronous gather below (same rows).
                self._hermes_emb_so = None
                self._hermes_emb_so_failed = so
                try:
                    so.drain()
                    torch.cuda.current_stream().synchronize()
                except Exception as e2:  # noqa: BLE001
                    _log("plugin: EMB-SO drain after failure: %s: %s", type(e2).__name__, e2)
                _log("plugin: EMB-SO disabled after a runtime error, synchronous gather from now on (%s: %s)",
                     type(e).__name__, e)
        n = input_ids.shape[0]
        ids = input_ids.to("cpu", non_blocking=False).long()  # D2H + implicit stream sync
        ring = getattr(self, "_hermes_ring", None)
        if ring is None:
            # EMB-SO was active (no pinned ring allocated): pageable staging, synchronous H2D (exact, slower)
            return torch.index_select(cpu, 0, ids).to(input_ids.device)
        slot, stage = ring.get(n)
        torch.index_select(cpu, 0, ids, out=stage)
        out = torch.empty((n, cpu.shape[1]), dtype=cpu.dtype, device=input_ids.device)
        out.copy_(stage, non_blocking=True)
        ring.mark(slot)
        return out

    cls.load_weights = load_weights
    cls.embed_input_ids = embed_input_ids
    _log("plugin: embed_on_cpu=%s patch installed on %s.%s", mode, cls.__module__, cls.__name__)
