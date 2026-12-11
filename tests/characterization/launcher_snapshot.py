#!/usr/bin/env python3
"""Characterisation of the launcher (`python -m hermes.server.launch`): what every YAML under configs/ becomes.

For each config the snapshot holds the compliance verdict (with the error texts of a rejection), the exact
`vllm serve` argv, the complete environment handed to `os.execvpe`, the memory plan, the host KV plan, the JIT
prewarm calls and a digest of the launcher's stdout. The production config is run on several simulated hosts and
cache states with its stdout kept verbatim. Synthetic configs cover the branches no YAML in configs/ reaches.

Nothing here touches a GPU, a subprocess of the launcher or the network. The host is replaced at its boundaries:
  torch.cuda.mem_get_info      fake `torch` module in sys.modules
  NVML                         fake `pynvml` module in sys.modules (or an import failure)
  host memory                  `host_memory_bytes` replaced wherever a hermes module holds it
  prewarm passes               `_jit_prewarm` / `_jit_prewarm_serve` replaced the same way (they advance a fake clock)
  os.execvpe, time.time, importlib.metadata.version, os.environ
Every launcher function is reached through `hermes.server.launch` (the image's entry point), so the harness is the
same file before and after a refactor that moves the code into other modules.

  python tests/characterization/launcher_snapshot.py --check     compare with the fixture (exit 1 on a difference)
  python tests/characterization/launcher_snapshot.py --write     rewrite the fixture (golden commit, or an intended
                                                                 and reviewed behaviour change, only)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "launcher_snapshots.json"
PRODUCTION = "configs/production/submission.yaml"
GiB = 1 << 30
MiB = 1 << 20

# Simulated hosts (synthetic numbers of the right magnitude; they are inputs of the snapshot, not measurements).
# cuda_free / cuda_total: torch.cuda.mem_get_info(); nvml_total / nvml_used / procs: NVML device view (None = NVML
# cannot be imported); host: what host_memory_bytes() returns.
_HOST_512 = {"cgroup_limit": None, "cgroup_usage": 0, "mem_available": 512 * GiB, "usable": 512 * GiB,
             "shm_free": 64 * MiB}
HOSTS = {
    "a100_40": dict(cuda_free=int(39.25 * GiB), cuda_total=int(39.5 * GiB), nvml_total=40 * GiB,
                    nvml_used=int(0.25 * GiB), procs=0, host=_HOST_512),
    "a100_80": dict(cuda_free=int(78.9 * GiB), cuda_total=int(79.25 * GiB), nvml_total=80 * GiB,
                    nvml_used=int(0.75 * GiB), procs=0, host=_HOST_512),
    "a100_80_foreign": dict(cuda_free=int(66.4 * GiB), cuda_total=int(79.25 * GiB), nvml_total=80 * GiB,
                            nvml_used=int(13.25 * GiB), procs=1, host=_HOST_512),
    "dev_16": dict(cuda_free=int(14.9 * GiB), cuda_total=int(15.6 * GiB), nvml_total=16 * GiB,
                   nvml_used=int(0.7 * GiB), procs=1,
                   host={"cgroup_limit": None, "cgroup_usage": 0, "mem_available": 52 * GiB, "usable": 52 * GiB,
                         "shm_free": 31 * GiB}),
    "a100_40_ram48": dict(cuda_free=int(39.25 * GiB), cuda_total=int(39.5 * GiB), nvml_total=40 * GiB,
                          nvml_used=int(0.25 * GiB), procs=0,
                          host={"cgroup_limit": 64 * GiB, "cgroup_usage": 16 * GiB, "mem_available": 200 * GiB,
                                "usable": 48 * GiB, "shm_free": 64 * MiB}),
    "a100_40_ram_unknown": dict(cuda_free=int(39.25 * GiB), cuda_total=int(39.5 * GiB), nvml_total=40 * GiB,
                                nvml_used=int(0.25 * GiB), procs=0,
                                host={"cgroup_limit": None, "cgroup_usage": 0, "mem_available": None, "usable": None,
                                      "shm_free": None}),
    "a100_40_no_nvml": dict(cuda_free=int(39.25 * GiB), cuda_total=int(39.5 * GiB), nvml_total=None, nvml_used=None,
                            procs=0, host=_HOST_512),
}
DEFAULT_HOST = "a100_40"
# Seconds the fake prewarm passes take on the fake clock (A100 80GB PCIe pod 2026-12-09: 176 s; a slow host: 300 s).
T_PROFILE, T_PROFILE_SLOW, T_SERVE = 176.0, 300.0, 120.0
# importlib.metadata.version() as the image answers it: the distribution is called `hermes-serving`, so the
# launcher's lookup of "hermes" finds nothing there either.
VERSIONS = {"vllm": "0.34.0", "triton": "3.5.1"}
BASE_ENV = {"PATH": "/usr/bin:/bin"}
# docker/hermes/Dockerfile ENV + docker/hermes/entrypoint.sh (HOME of a uid without a passwd entry -> /tmp)
IMAGE_ENV = {"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
             "DO_NOT_TRACK": "1", "MODEL_PATH": "/model", "SERVED_MODEL_NAME": "submission", "PORT": "8000",
             "HERMES_CONFIG": "/opt/hermes/configs/production/submission.yaml", "XDG_CACHE_HOME": "/tmp/.cache",
             "VLLM_CACHE_ROOT": "/tmp/.cache/vllm"}

# Configs for the launcher branches that no file under configs/ reaches (written to a temporary directory).
SYNTHETIC = {
    "empty": {},
    "device_cap_guard": {"vllm_args": {"dtype": "bfloat16"},
                         "hermes": {"device_cap_guard": True, "memory_cap_gib": 24, "device_cap_slack_gib": 0.2,
                                    "nontorch_reserve_gib": 0.75}},
    "no_driver_reserved": {"vllm_args": {"dtype": "bfloat16"}, "hermes": {"count_driver_reserved": False}},
    "scratch_after_profile_spa_shadow": {
        "vllm_args": {"dtype": "bfloat16"},
        "hermes": {"seg_fa2": True, "scratch_after_profile": True, "spa": "shadow", "dev_only": True}},
    "uncapped_reference": {"vllm_args": {"dtype": "bfloat16"},
                           "hermes": {"memory_cap_gib": None, "reference_only": True}},
    "explicit_kv_bytes": {"vllm_args": {"kv_cache_memory_bytes": 12345678}, "hermes": {}},
    "explicit_gpu_util": {"vllm_args": {"gpu_memory_utilization": 0.5}, "hermes": {}},
    "util_clamped_high": {"vllm_args": {}, "hermes": {"memory_cap_gib": 400, "max_gpu_memory_utilization": 0.9}},
    "util_clamped_low": {"vllm_args": {}, "hermes": {"memory_cap_gib": 1, "memory_margin_gib": 2}},
    "host_kv_shm": {"vllm_args": {}, "hermes": {"host_kv_gib": 64, "host_kv_private": False}},
    "host_kv_small": {"vllm_args": {}, "hermes": {"host_kv_gib": 2}},
    "host_kv_backend_kept": {"vllm_args": {"kv_offloading_backend": "custom"}, "hermes": {"host_kv_gib": 8}},
    "argv_spelling": {"vllm_args": {"enable_prompt_embeds": False, "enforce_eager": False,
                                    "language_model_only": True, "kv_cache_dtype_skip_layers": ["3", "31"],
                                    "compilation_config": {"cudagraph_capture_sizes": [1, 2]},
                                    "limit_mm_per_prompt": [{"a": 1}], "seed": 0, "max_model_len": 1024},
                      "hermes": {"allow_eager": True}},
    "embed_true": {"vllm_args": {"enable_prompt_embeds": True, "language_model_only": True},
                   "hermes": {"embed_on_cpu": True, "metrics": False, "http_keep_alive_s": 20.9,
                              "ready_reserve": True, "gdn_flashinfer_sm80": True,
                              "env": {"HERMES_SLO_KAPPA": 4, "X_BOOL": True}}},
    "kvx_chain": {"vllm_args": {}, "hermes": {"seg_fa2": True, "kv_compress": True, "kv_exact": True, "lldce": True,
                                              "spa": True, "gray_ack": "synthetic"}},
    "jit_full": {"vllm_args": {"max_model_len": 32768},
                 "hermes": {"jit_prewarm": True, "jit_prewarm_mode": "full", "startup_budget_s": 780}},
    "extends_child": {"extends": "extends_parent.yaml", "name": "child",
                      "hermes": {"env": {"B": "2", "C": "3"}}},
    "extends_parent": {"name": "parent", "vllm_args": {"max_num_seqs": 4},
                       "hermes": {"prefix_defer": True, "env": {"A": "1", "B": "1"}}},
}
# (config, host, options) beyond "every config once on DEFAULT_HOST with an empty JIT cache"
SYNTHETIC_CASES = [
    ("device_cap_guard", "a100_80_foreign", {}), ("device_cap_guard", "a100_40_no_nvml", {}),
    ("host_kv_shm", "dev_16", {}), ("jit_full", "a100_40", {"t_profile": T_PROFILE_SLOW}),
    ("util_clamped_low", "dev_16", {}),
]
# Configs the compliance guard must refuse (the texts are part of the snapshot).
REJECTED = {
    "quantization": {"vllm_args": {"quantization": "fp8"}},
    "speculative_model": {"vllm_args": {"speculative_model": "x"}},
    "num_speculative_tokens": {"vllm_args": {"num_speculative_tokens": 2}},
    "load_format": {"vllm_args": {"load_format": "tensorizer"}},
    "dtype": {"vllm_args": {"dtype": "float16"}},
    "spec_not_mapping": {"vllm_args": {"speculative_config": "ngram"}},
    "spec_method": {"vllm_args": {"speculative_config": {"method": "draft_model", "model": "x"}}},
    "spec_other_weights": {"vllm_args": {"speculative_config": {"method": "mtp", "model": "/weights/other"}}},
    "spec_suffix_cache": {"vllm_args": {"speculative_config": {"method": "suffix",
                                                               "suffix_decoding_max_cached_requests": 100}}},
    "cap_none": {"vllm_args": {}, "hermes": {"memory_cap_gib": None}},
    "embed_uva": {"vllm_args": {}, "hermes": {"embed_on_cpu": "uva"}},
    "embed_copy_without_prompt_embeds": {"vllm_args": {}, "hermes": {"embed_on_cpu": "copy"}},
    "spa_gray": {"vllm_args": {}, "hermes": {"seg_fa2": True, "spa": True}},
    "spa_without_seg_fa2": {"vllm_args": {}, "hermes": {"spa": True, "dev_only": True}},
    "mtp_w": {"vllm_args": {}, "hermes": {"env": {"HERMES_MTP_W": "2176"}}},
    "mtp_vocab": {"vllm_args": {}, "hermes": {"env": {"HERMES_MTP_VOCAB": "98304"}}},
    "kv_fakequant": {"vllm_args": {}, "hermes": {"env": {"HERMES_KV_FAKEQUANT": "kv:fp8"}}},
    "step_prof": {"vllm_args": {}, "hermes": {"env": {"HERMES_STEP_PROF": "40"}}},
    "sched_prof_2": {"vllm_args": {}, "hermes": {"env": {"HERMES_SCHED_PROF": "2"}}},
    "cpu_offload": {"vllm_args": {"cpu_offload_gb": 4}},
    "enforce_eager": {"vllm_args": {"enforce_eager": True}},
    "several": {"vllm_args": {"cpu_offload_gb": 4, "quantization": "x", "dtype": "float32"},
                "hermes": {"dev_only": True, "embed_on_cpu": "uva", "spa": True}},
}
# feature_env() must raise for these
BAD_FEATURE_ENV = {"embed_mode": {"hermes": {"embed_on_cpu": "gpu"}}}


def _launch():
    for p in (str(ROOT / "src"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("hermes.server.launch")


def _fake_torch(host):
    m = types.ModuleType("torch")
    m.cuda = types.SimpleNamespace(mem_get_info=lambda *a, **k: (host["cuda_free"], host["cuda_total"]))
    return m


def _fake_pynvml(host):
    if host["nvml_total"] is None:
        return None                               # `import pynvml` raises ImportError
    m = types.ModuleType("pynvml")
    m.nvmlInit = lambda: None
    m.nvmlShutdown = lambda: None
    m.nvmlDeviceGetHandleByIndex = lambda i: i
    m.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(total=host["nvml_total"], used=host["nvml_used"])
    m.nvmlDeviceGetComputeRunningProcesses = lambda h: [object()] * host["procs"]
    return m


def _version(name):
    if name in VERSIONS:
        return VERSIONS[name]
    raise importlib.metadata.PackageNotFoundError(name)


def _patch_everywhere(stack, launch, name, new):
    """Replace `name` in every loaded hermes module that holds the launcher's object of that name."""
    orig = getattr(launch, name)
    for modname, mod in list(sys.modules.items()):
        if mod is not None and modname.split(".")[0] == "hermes" and getattr(mod, name, None) is orig:
            stack.enter_context(mock.patch.object(mod, name, new))


class _Run:
    """One launcher start on a simulated host: `main(argv)` up to (and including) os.execvpe."""

    def __init__(self, launch, host, tmp, *, t_profile=T_PROFILE, env=None, cache="empty", dry_run=False):
        self.launch, self.host, self.tmp = launch, host, Path(tmp)
        self.t_profile, self.cache, self.dry_run = t_profile, cache, dry_run
        self.cache_dir = self.tmp / "triton-cache"
        self.env = dict(BASE_ENV if env is None else env)
        self.env.update(HOME=str(self.tmp / "home"), TRITON_CACHE_DIR=str(self.cache_dir))
        self.clock = [1_000_000.0]
        self.prewarm, self.execs = [], []

    def _norm(self, x):
        if isinstance(x, str):
            return x.replace(str(self.tmp), "<TMP>").replace(sys.executable, "<PYTHON>")
        if isinstance(x, dict):
            return {self._norm(k): self._norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [self._norm(v) for v in x]
        return x

    def _env_delta(self, env):
        return {k: v for k, v in env.items() if os.environ.get(k) != v}

    def _fake_profile(self, cmd, env, timeout_s):
        self.prewarm.append({"pass": "profile", "cmd": list(cmd), "env_delta": self._env_delta(env),
                             "timeout_s": timeout_s})
        self.clock[0] += self.t_profile

    def _fake_serve(self, cmd, env, marker, timeout_s, max_model_len=262144):
        self.prewarm.append({"pass": "serve", "cmd": list(cmd), "env_delta": self._env_delta(env),
                             "marker": str(marker), "timeout_s": timeout_s, "max_model_len": max_model_len})
        self.clock[0] += T_SERVE

    @contextlib.contextmanager
    def mocks(self):
        launch = self.launch
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.dict(os.environ, self.env, clear=True))
            st.enter_context(mock.patch.dict(sys.modules, {"torch": _fake_torch(self.host),
                                                           "pynvml": _fake_pynvml(self.host)}))
            st.enter_context(mock.patch.object(importlib.metadata, "version", _version))
            st.enter_context(mock.patch.object(time, "time", lambda: self.clock[0]))
            st.enter_context(mock.patch.object(time, "sleep", lambda s: None))
            st.enter_context(mock.patch.object(os, "execvpe", lambda f, a, e: self.execs.append((f, list(a), dict(e)))))
            _patch_everywhere(st, launch, "host_memory_bytes", lambda *a, **k: dict(self.host["host"]))
            _patch_everywhere(st, launch, "_jit_prewarm", self._fake_profile)
            _patch_everywhere(st, launch, "_jit_prewarm_serve", self._fake_serve)
            yield

    def run(self, config_path: str) -> dict:
        launch = self.launch
        out, err = io.StringIO(), io.StringIO()
        code = None
        with self.mocks():
            if self.cache != "empty":
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                (self.cache_dir / "unrelated-kernel").mkdir(exist_ok=True)
            if self.cache == "marked":
                launch._jit_prewarm_marker(os.environ, launch.load_config(config_path)).write_text("x\n")
            argv = ["--config", config_path] + (["--dry-run"] if self.dry_run else [])
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    launch.main(argv)
                except SystemExit as e:
                    code = e.code
                except Exception as e:  # noqa: BLE001 - the failure text is the snapshot
                    code = "raised %s: %s" % (type(e).__name__, e)
        lines = self._norm(out.getvalue().splitlines())
        rec = {"exit": code, "prewarm": self._norm(self.prewarm), "stdout": lines}
        if err.getvalue():
            rec["stderr"] = self._norm(err.getvalue())
        for tag, key in (("[hermes] memory plan ", "memory_plan"), ("[hermes] host kv tier ", "host_kv")):
            hit = [ln[len(tag):] for ln in lines if ln.startswith(tag)]
            if hit:
                rec[key] = json.loads(hit[0])
        if self.execs:
            f, a, e = self.execs[0]
            rec["exec"] = {"file": f, "argv": self._norm(a), "env": self._norm(e), "calls": len(self.execs)}
        return rec


def _digest(rec: dict) -> dict:
    """Keep stdout as a digest (the exec and features lines repeat argv and env)."""
    rec = dict(rec)
    lines = rec.pop("stdout")
    rec["stdout_sha256"] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    rec["stdout_lines"] = [ln.split(" ", 2)[1] if ln.startswith("[hermes] ") else ln[:20] for ln in lines]
    return rec


def _config_files() -> list[str]:
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs").rglob("*.yaml"))


def _static(launch, cfg_path=None, cfg=None) -> dict:
    """Compliance verdict and feature env of one config (no host involved)."""
    rec = {}
    if cfg is None:
        try:
            cfg = launch.load_config(cfg_path)
        except Exception as e:  # noqa: BLE001
            return {"load_error": "%s: %s" % (type(e).__name__, e)}
    try:
        rec["compliance"] = launch.check_compliance(cfg)
    except Exception as e:  # noqa: BLE001
        rec["compliance"] = {"raises": "%s: %s" % (type(e).__name__, e)}
    try:
        rec["feature_env"] = launch.feature_env(cfg)
    except Exception as e:  # noqa: BLE001
        rec["feature_env"] = {"raises": "%s: %s" % (type(e).__name__, e)}
    return rec


def _units(launch, tmp: Path) -> dict:
    """Small pure functions of the launcher that the runs above replace or reach only partly."""
    out = {}
    # host_memory_bytes on fake cgroup trees (shm free space is the host's: pinned to a fixed value)
    trees = {
        "v2_limited": {"memory.max": "68719476736\n", "memory.current": "1073741824\n"},
        "v2_unlimited": {"memory.max": "max\n", "memory.current": "4096\n"},
        "v1_limited": {"memory/memory.limit_in_bytes": "34359738368\n", "memory/memory.usage_in_bytes": "2147483648\n"},
        "v1_unlimited": {"memory/memory.limit_in_bytes": "9223372036854771712\n",
                         "memory/memory.usage_in_bytes": "1\n"},
        "none": {},
    }
    import shutil
    hm = {}
    with mock.patch.object(shutil, "disk_usage", lambda p: types.SimpleNamespace(free=123456789)):
        for name, files in trees.items():
            root = tmp / "cg" / name
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text)
            root.mkdir(parents=True, exist_ok=True)
            for mi_name, mi in (("meminfo", "MemTotal: 1 kB\nMemAvailable:   8388608 kB\n"), ("nomeminfo", None)):
                mpath = root / "meminfo"
                if mi is None:
                    mpath = root / "missing"
                else:
                    mpath.write_text(mi)
                hm[f"{name}/{mi_name}"] = launch.host_memory_bytes(str(root), str(mpath), str(root))
    with mock.patch.object(shutil, "disk_usage", mock.Mock(side_effect=OSError("no shm"))):
        hm["v2_limited/no_shm"] = launch.host_memory_bytes(str(tmp / "cg" / "v2_limited"),
                                                            str(tmp / "cg" / "v2_limited" / "meminfo"), "/nonexistent")
    out["host_memory_bytes"] = hm
    out["prewarm_text_sha256"] = {f"{n}/{seed}": hashlib.sha256(launch._prewarm_text(n, seed).encode()).hexdigest()
                                  for n, seed in ((300, 2), (700, 4), (2000, 1), (40000, 1), (50, 10))}
    cfg = launch.load_config(str(ROOT / PRODUCTION))
    with mock.patch.object(importlib.metadata, "version", _version):
        env = {"TRITON_CACHE_DIR": "/cache"}
        out["prewarm_marker"] = {
            "production": str(launch._jit_prewarm_marker(env, cfg)),
            "production_home": str(launch._jit_prewarm_marker({"HOME": "/h"}, cfg)),
            "empty_config": str(launch._jit_prewarm_marker(env, {})),
        }
    out["deep_merge"] = launch._deep_merge({"a": {"b": 1, "c": {"d": 2}}, "x": [1]},
                                           {"a": {"c": {"e": 3}, "f": None}, "x": [2], "y": {}})
    out["constants"] = {"GiB": launch.GiB, "FORBIDDEN_ALWAYS": launch.FORBIDDEN_ALWAYS,
                        "FORBIDDEN_PRODUCTION": launch.FORBIDDEN_PRODUCTION,
                        "SPEC_METHODS_ALLOWED": launch.SPEC_METHODS_ALLOWED}
    return out


def build() -> dict:
    import yaml
    launch = _launch()
    old_cwd = os.getcwd()
    os.chdir(ROOT)                       # config paths are printed as given: relative to the repository root
    try:
        snap = {"meta": {"what": "launcher characterisation, see tests/characterization/launcher_snapshot.py",
                         "hosts": HOSTS, "versions": VERSIONS, "t_profile_s": T_PROFILE, "t_serve_s": T_SERVE,
                         "base_env": BASE_ENV, "image_env": IMAGE_ENV, "default_host": DEFAULT_HOST},
                "configs": {}, "production": {}, "synthetic": {}, "rejected": {}, "bad_feature_env": {}}
        for path in _config_files():
            rec = _static(launch, path)
            if "load_error" not in rec:
                rec.pop("feature_env")          # the run's env and its stdout digest carry it
                with tempfile.TemporaryDirectory() as tmp:
                    rec["run"] = _digest(_Run(launch, HOSTS[DEFAULT_HOST], tmp).run(path))
            snap["configs"][path] = rec
        cases = {h: dict(host=h) for h in HOSTS}
        cases.update({
            "a100_40_cache_marked": dict(host="a100_40", cache="marked"),
            "a100_40_cache_unrelated": dict(host="a100_40", cache="unrelated"),
            "a100_40_dry_run": dict(host="a100_40", dry_run=True),
            "a100_40_prewarm_child": dict(host="a100_40", env={**BASE_ENV, "HERMES_JIT_PREWARM": "1",
                                                              "HERMES_JIT_PREWARM_MARKER": "/cache/.marker"}),
            "a100_40_image_env": dict(host="a100_40", env=IMAGE_ENV),
            "a100_40_env_overrides": dict(host="a100_40", env={**BASE_ENV, "MODEL_PATH": "/m", "PORT": "9001",
                                                              "SERVED_MODEL_NAME": "s", "HERMES_BIND_HOST": "127.0.0.1",
                                                              "HERMES_NVML_INDEX": "0", "HF_HUB_OFFLINE": "0"}),
        })
        for name, kw in cases.items():
            kw = dict(kw)
            host = HOSTS[kw.pop("host")]
            with tempfile.TemporaryDirectory() as tmp:
                snap["production"][name] = _Run(launch, host, tmp, **kw).run(PRODUCTION)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, cfg in {**SYNTHETIC, **REJECTED}.items():
                (tmp / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            for name in SYNTHETIC:
                rec = _static(launch, str(tmp / f"{name}.yaml"))
                rec["run"] = {DEFAULT_HOST: _Run(launch, HOSTS[DEFAULT_HOST], tmp).run(str(tmp / f"{name}.yaml"))}
                snap["synthetic"][name] = rec
            for name, host, opts in SYNTHETIC_CASES:
                tag = host + "".join("+%s=%s" % kv for kv in sorted(opts.items()))
                snap["synthetic"][name]["run"][tag] = _Run(launch, HOSTS[host], tmp, **opts).run(
                    str(tmp / f"{name}.yaml"))
            for name, cfg in REJECTED.items():
                rec = _static(launch, cfg=cfg)
                rec.pop("feature_env")
                rec["run"] = _Run(launch, HOSTS[DEFAULT_HOST], tmp).run(str(tmp / f"{name}.yaml"))
                snap["rejected"][name] = rec
            for name, cfg in BAD_FEATURE_ENV.items():
                snap["bad_feature_env"][name] = _static(launch, cfg=cfg)
            snap["units"] = _units(launch, tmp)
        return json.loads(json.dumps(snap))          # what a reader of the fixture gets (tuples -> lists)
    finally:
        os.chdir(old_cwd)


def dumps(obj, indent: int = 0) -> str:
    """JSON with one line per dict entry and lists of scalars on a single line (readable diffs, key order kept)."""
    pad = " " * indent
    if isinstance(obj, dict) and obj:
        body = ",\n".join(f"{pad} {json.dumps(str(k), ensure_ascii=False)}: {dumps(v, indent + 1).lstrip()}"
                          for k, v in obj.items())
        text = pad + "{\n" + body + "\n" + pad + "}"
    elif isinstance(obj, list) and any(isinstance(v, (dict, list)) for v in obj):
        text = pad + "[\n" + ",\n".join(dumps(v, indent + 1) for v in obj) + "\n" + pad + "]"
    else:
        text = pad + json.dumps(obj, ensure_ascii=False)
    return text + ("\n" if indent == 0 else "")


def diff(old, new, path="") -> list[str]:
    """Paths (with both values) where two snapshots differ, including the ORDER of dict keys (env order is output)."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in old:
            if k not in new:
                out.append(f"{path}/{k}: missing now (was {json.dumps(old[k])[:200]})")
        for k in new:
            if k not in old:
                out.append(f"{path}/{k}: new ({json.dumps(new[k])[:200]})")
        for k in old:
            if k in new:
                out += diff(old[k], new[k], f"{path}/{k}")
        if not out and list(old) != list(new):
            out.append(f"{path}: key order changed")
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in diff(a, b, f"{path}[{i}]")]
    if old != new or type(old) is not type(new):
        return [f"{path}: {json.dumps(old)[:300]} -> {json.dumps(new)[:300]}"]
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    snap = build()
    if args.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(dumps(snap))
        print(f"wrote {FIXTURE.relative_to(ROOT)} ({len(snap['configs'])} configs)")
        return 0
    d = diff(json.loads(FIXTURE.read_text()), snap)
    print("\n".join(d) if d else "launcher snapshot: identical")
    return 1 if d else 0


if __name__ == "__main__":
    raise SystemExit(main())
