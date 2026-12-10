# Release artifact validation: the image itself on a pod ("image-overlay" mode)

Written 2026-12-10 19:15-20:10 KST. Dev host only: CPU-only containers (`--network none`, no `--gpus`), no server start,
no pod, no registry access, nothing pushed. **Everything pod-side below is NOT YET EXECUTED on a pod** (section 7).

## 1. Why

Release-process defect D8 (`docs/forensics/v130_official_failure/README.md` section 4): v1.3.0 was pushed although the
shipped combination (image files + the config inside the image + image ENV / ENTRYPOINT + every feature active + CUDA
graphs + an A100) had never been executed anywhere. A100 measurements run on RunPod pods; a pod is itself a container
(no docker inside), created from the image's BASE, and the campaign scripts pip-install the source, export tracing
variables and take configs from the repo. On 2026-12-10 that install ran all 28 runs without EMB-SO.

The image's own layers on top of the base are 8 layers, 1.8-1.9 MB of tar. So: **pod root filesystem + own layers =
the image's filesystem**, and the image config gives the rest (environment, entrypoint, working directory).

## 2. Tools

| step | where | tool | what it does |
|---|---|---|---|
| 1 | dev host | `scripts/release/image_manifest.py IMAGE [--base BASE] --out DIR` | identity (image id = OCI index digest, linux/amd64 manifest, config digest, all layer digests / diff_ids), proof that the base's layers are a strict prefix, full image config (Entrypoint, Cmd, Env, WorkingDir, User, ExposedPorts), the own layers as `DIR/layers/NN.tar` (sha256 == diff_id), `DIR/files.sha256` read from a container of the real image and cross-checked against the layers, `DIR/whiteouts.txt`, `DIR/base_probe.sha256` (6,453 base files the pod must have unchanged), `DIR/oci/{index,manifest,config}.json` (byte-exact documents a registry serves after a push), `DIR/tools/` (copies of the pod-side tools) |
| 2 | pod | `scripts/runpod/image_overlay_apply.sh DIR [--allow-site-drift]` / `--remove` | refuses a non-base root filesystem, applies the own layers (OCI whiteouts, opaque dirs, modes, owners, mtimes), removes everything of another build or of a pip source install, verifies every entry, writes `/opt/hermes/OVERLAY_IMAGE_ID`, prints `OVERLAY OK image=<id> files=<n>` |
| 3 | pod | `scripts/runpod/pod_image_bench.sh [--warm] [--uid N] [--config PATH] [--trace] DIR OUT_DIR [client]` | starts the server as a container would (`env -i` + image ENV + `HOME` / `HOSTNAME` + evaluator variables, image WorkingDir, Entrypoint + Cmd, cold caches, `/model`), readiness <= 900 s, same clients and output files as `pod_bench.sh`, provenance `mode: image-overlay` |
| 3b | pod | `scripts/runpod/image_overlay_ledger.sh`: `run_image NAME DIR BUNDLE CLIENT [options]` | `lib_ledger.sh run` for the artifact (`lib_ledger.sh` unchanged; `gate` works on the result dir) |
| 4 | dev host, after an approved push | `scripts/release/verify_pushed_identity.sh IMAGE_ID TAG [BUNDLE]` | read-only: registry index / manifest / config / layer digests vs the validated bundle and the local image; PASS / FAIL per item. Never pushes, never logs in |
| - | dev host | `scripts/release/overlay_equivalence_proof.sh A B OUT`, `scripts/release/overlay_bench_selftest.sh BUNDLE OUT` | the local proofs of sections 5 and 6 |

Shared logic: `scripts/release/image_overlay.py` (stdlib only; on the pod it runs as `python3 -I -S`, because the
pod's system python imports a CUDA package from a `.pth` file at every start).

## 3. A pod session, in order

```bash
# dev host (CPU only, ~45 s per image: `docker save` is read as a stream, 36 GB never touch disk or RAM)
python3 scripts/release/image_manifest.py hermes:v1.3.2-rc1 --out artifacts/image_overlay/v1.3.2-rc1
rsync -az -e "ssh -F $HOME/.runpod/ssh_config" artifacts/image_overlay/v1.3.2-rc1 a100:/root/overlay/   # pod_sync.sh excludes artifacts/

# pod, in /root/hermes
scripts/runpod/image_overlay_apply.sh /root/overlay/v1.3.2-rc1            # -> OVERLAY OK image=sha256:... files=156
#   refused with "python module directories differ from the base"? read the list, then add --allow-site-drift
#   (recorded in the OK line as site_drift=N and in provenance.json as overlay_site_drift)

# first: start-up / fidelity probe of the artifact (cold caches, no client)
scripts/runpod/pod_image_bench.sh /root/overlay/v1.3.2-rc1 $OUT/img-startup none
# release-deciding runs: no option = the release configuration
scripts/runpod/pod_image_bench.sh /root/overlay/v1.3.2-rc1 $OUT/img-official official
scripts/runpod/pod_image_bench.sh /root/overlay/v1.3.2-rc1 $OUT/img-w03 "stress:<loadgen args>"
scripts/runpod/pod_image_bench.sh --warm /root/overlay/v1.3.2-rc1 $OUT/img-official-warm official
# ARM (not the release configuration): same files / env / entrypoint, another config
scripts/runpod/pod_image_bench.sh --config /root/hermes/configs/experiments/a100/exp_v132_t075.yaml /root/overlay/v1.3.2-rc1 $OUT/arm-t075 official
# diagnostic run for critical_path.py / slo_forensics.py (adds only HERMES_STEP_TRACE=2 HERMES_SCHED_PROF=1)
scripts/runpod/pod_image_bench.sh --trace /root/overlay/v1.3.2-rc1 $OUT/img-w03-trace "stress:<loadgen args>"
# non-root server (D7): the model must be readable by that uid (not below a 0700 /root)
scripts/runpod/pod_image_bench.sh --uid 12345 /root/overlay/v1.3.2-rc1 $OUT/img-uid none

# with the ledger
source scripts/runpod/lib_ledger.sh; source scripts/runpod/image_overlay_ledger.sh
run_image img-official $OUT/img-official /root/overlay/v1.3.2-rc1 official
run_image arm-t075 $OUT/arm-t075 /root/overlay/v1.3.2-rc1 official --config /root/hermes/configs/experiments/a100/exp_v132_t075.yaml

# another image on the same pod (exact: the first image's files that the second lacks are removed)
scripts/runpod/image_overlay_apply.sh /root/overlay/v1.3.0
# back to the base BEFORE any source-install run (pod_bench.sh / `reinstall`) on this pod
scripts/runpod/image_overlay_apply.sh --remove

# dev host, only after a push that the user approved
scripts/release/verify_pushed_identity.sh sha256:<image id> <tag> artifacts/image_overlay/<tag>
```

`pod_image_bench.sh` prints, among others: the `OVERLAY OK ...` verification line, `ARM: config override PATH (not the
release configuration)` (only with `--config`), `model_ro: ...`, `caches: cold (removed ...)`, `startup_s=N`, and a last
line `IMAGE BENCH DONE mode=... image=... client=... startup_s=N jit_cache=N->M features=<verdict>(rc=..) out=...`.
Exit codes: 0 complete, 2 usage, 3 not ready within 900 s or server died (`STARTUP FAIL ...`), 4 provenance,
6 the server changed `/model`, 1 other refusal (overlay not applied or modified, another server running, port 8000
busy, a secret-looking variable name).

Output files in `OUT_DIR`: everything `pod_bench.sh` writes (`server.log`, `ready.json` with the `startup_s=` line,
`summary.json`, `requests.jsonl`, `gpu_mem.json` of the NVML sampler, `metrics.prom`, `provenance.json`, `pod.json`,
`features_active.json`, `warnings.txt`) plus `image_env.json` (the server's complete environment with the source of
every variable: image / docker / evaluator / override / trace), `jit_cache.json` (`{"dir", "at_ready", "at_end"}` =
entries of the server's Triton cache directory at readiness and after the client), `model_before.json` /
`model_after.json`. `provenance.json` gains: `mode` (`image-overlay` | `image-overlay-arm`), `image`, `image_id`,
`image_revision`, `image_manifest_digest`, `image_config_digest`, `own_layer_digests`, `own_layer_diff_ids`,
`overlay_manifest_sha256`, `overlay_verification`, `overlay_site_drift`, `config_path` (the path inside the image, or
the override), `image_config_path`, `image_config_sha256`, `trace`, `cache_state`, `server_uid`, `startup_s`,
`model_ro`, `model_dir_unchanged`, `cold_removed`, and for an arm `config_override`, `config_sha256`,
`config_chain_sha256` (the file and every file it `extends`).

## 4. What the mode proves, and what it does not

Proves, when a run with `mode: image-overlay`, `trace: false`, `overlay_site_drift: []` and verdict ALL_ACTIVE exists
on an A100:

- **same files**: every file the image adds to the base is on the pod byte for byte (156 files for v1.3.2-rc1), with
  type, mode, owner, mtime and link targets; nothing else is inside `/opt/hermes`, the `hermes` package or its
  dist-info; the vLLM package, every `.pth` file and every dist-info RECORD of the base are unchanged. The check is
  repeated read-only before every run.
- **same entrypoint and command**: argv = image Entrypoint + Cmd, cwd = image WorkingDir, stdin closed.
- **same environment**: `env -i`; image ENV + `HOME` + `HOSTNAME` + `MODEL_PATH=/model SERVED_MODEL_NAME=submission
  PORT=8000`; nothing of the pod shell (no `RUNPOD_*`, no `HERMES_*TRACE*`, no tokens; `NVIDIA_*`, `CUDA_VERSION`,
  `LD_LIBRARY_PATH` from the image).
- **same config**: `HERMES_CONFIG` of the image ENV, the file inside the image (its sha256 is in `files.sha256`).
- **the image's own mode on a real A100**: CUDA graphs, full context, the prebuilt `/opt/hermes/lib/*.so`, a cold JIT
  cache, start-up time against the evaluator's 900 s.

Does NOT prove (stays covered by `make validate-image` on the dev GPU, or by nothing):

| not covered | why | covered by |
|---|---|---|
| `--cap-drop ALL`, seccomp, no-new-privileges | the pod process keeps the pod's capabilities | validate-image |
| read-only bind mount of `/model` | a pod cannot mount; root ignores mode bits (`model_ro: not enforceable as root`). The script detects a write afterwards (`model_dir_unchanged`), it cannot prevent it | validate-image |
| `--network none` | the pod has network; `HF_HUB_OFFLINE=1` etc. come from the image ENV | validate-image |
| cgroup memory limit, `/dev/shm` size, ulimits | the launcher sizes the host KV tier from the cgroup limit and `MemAvailable`: on a pod these are the pod's values, not the evaluator's | nothing (evaluator values unknown) |
| PID 1 semantics | in docker the launcher is PID 1 (signal handling, zombie reaping); here it is a session leader | validate-image |
| the 40GB card, PCIe topology, driver version | whatever the pod has (80GB so far) | nothing unless a 40GB pod exists |
| files of the BASE outside the probe list | 6,453 base files are hashed (vLLM package, `.pth`, RECORDs, interpreter, os-release); other packages are pinned only through their RECORD file and the directory listings | pod is created from the base digest |
| the pushed bytes | the bundle describes the local image | `verify_pushed_identity.sh` after the push |

## 5. Local proof: overlay == image (dev host, CPU only)

Commands (2026-12-10 19:56-19:59 KST, docker 29.8.0, containerd image store, worktree at the commit of this file):

```bash
python3 scripts/release/image_manifest.py hermes:v1.3.2-rc1 --out artifacts/image_overlay/v1.3.2-rc1
python3 scripts/release/image_manifest.py hermes:v1.3.0     --out artifacts/image_overlay/v1.3.0
scripts/release/overlay_equivalence_proof.sh artifacts/image_overlay/v1.3.2-rc1 artifacts/image_overlay/v1.3.0 artifacts/image_overlay/proof
scripts/release/overlay_equivalence_proof.sh artifacts/image_overlay/v1.3.0 artifacts/image_overlay/v1.3.2-rc1 artifacts/image_overlay/proof_v130
```

### 5.1 Bundles

| | hermes:v1.3.2-rc1 | hermes:v1.3.0 |
|---|---|---|
| image id (= OCI index digest) | `sha256:d4da7f59d5c6ef14ff11909b1dc6a264cef11bc79add494293007a475318afdb` | `sha256:62987ac7efa5e960a17abb40a6dfd9fc8599ef10497f70e58dd0f2f7b6dbf9c3` |
| linux/amd64 manifest | `sha256:5be23877c8d90f2463d69f498fa3083468f72241dccbbd190cfc72b587d25db8` | `sha256:345180460362f7349883a7726b1a84c42e70f037fa10d159effbec2fa3cbfde2` |
| config digest | `sha256:d7a5021f512ed30f8a1f4d1ce5d519023910943d94e08db74aff956714d74562` | `sha256:d9a73e9438799ed72c63fb921b63f71241da766cfac2f265b4992b509954e3d7` |
| label `org.opencontainers.image.revision` | `60360ce14f0e92d0922f5b8ab2b3ca69c764ab90` | `cb7169f4d8c337d64984c88ddc6877f1ce21f543` |
| base | `vllm/vllm-openai:v0.34.0` = `sha256:cf5b2fdd…`, 40 layers, strict prefix: yes | same |
| own layers / tar bytes | 8 / 1,892,864 | 8 / 1,765,888 |
| paths the own layers define / regular files | 216 / 156 | 206 / 148 |
| whiteouts, opaque dirs, base files overridden | 0, 0, 0 | 0, 0, 0 |
| image-defined trees | `/opt/hermes`, `…/dist-packages/hermes`, `…/dist-packages/hermes_serving-1.2.2.dist-info` | same |
| `manifest.json` sha256 (no time stamp inside; a second build of v1.3.2-rc1 gave the byte-identical file) | `69b6fb238665e56328bba017b961798012c9348b5aaec80316cad0627140175b` | `1b4f828185afdae60fbc2724f8a2a0b6bc4ffdde8edf266a421767e567f217c7` |

The v1.3.0 values equal the ones recorded at the push (index `62987ac7…`, amd64 manifest `34518046…`, AGENTS.md
2026-12-10 11:24) and in the image audit; they were re-derived here from the `docker save` stream.

### 5.2 Equivalence cases

`entries` = every directory, file and link inside the image-defined trees, compared with a container of the real
image on type, mode, uid, gid, size, sha256, link target and file mtime. Both runs: **fails=0**.

| case | A = v1.3.2-rc1, B = v1.3.0 | A = v1.3.0, B = v1.3.2-rc1 |
|---|---|---|
| apply A on a fresh base container | `OVERLAY OK image=sha256:d4da7f59… files=156`; 210 entries, 156 files, 0 mismatches | `… files=148`; 200 entries, 148 files, 0 mismatches |
| coreutils `sha256sum -c files.sha256` in that container | 156 files OK | 148 files OK |
| `docker diff` of the base container vs the own-layer paths | 216 changed = 216 own paths, 0 unexpected, 0 missing | 206 = 206, 0, 0 |
| second apply (idempotent) | same line, 0 mismatches | same line, 0 mismatches |
| vLLM plugin entry points vs the real image | identical: `('vllm.general_plugins', 'hermes', 'hermes.engine.vllm_plugin:register')` | identical |
| `python3 -m hermes.server.launch --config $HERMES_CONFIG --dry-run` with the image ENV vs the real image | identical, 4 lines (the `host kv tier` line prints the host's free memory at that instant; those numbers are masked, the raw files differ in that 1 line) | identical, 4 lines |
| switch A -> B | 200 entries, 148 files, 0 mismatches vs real B; `sha256sum -c` 148 OK | 210 entries, 156 files, 0 mismatches; 156 OK |
| switch B -> A | 210 entries, 156 files, 0 mismatches vs real A; `docker diff` after A->B->A equals `docker diff` after A (216 paths) | 200 / 148 / 0; equal (206 paths) |
| pip-first: real `pip install --no-deps --no-build-isolation /root/hermes` of this checkout, plus a modified `__init__.py`, an extra module and package, a stale config in `/opt/hermes`, a `hermes_serving-9.9.9.dist-info` with a console script, an editable `.pth` | read-only verify detects it (rc 1, 119 problems); after apply: 210 entries, 156 files, 0 mismatches; 0 stale paths left; entry points identical; `docker diff` equals the one after a plain apply | detected (121 problems); 200 / 148 / 0; 0 left; identical; equal |
| `--remove`, then apply again | no added or deleted path left (docker diff), `/opt/hermes`, package, dist-info, state file gone; re-apply 0 mismatches | same |
| apply with the tool copies inside the bundle (`DIR/tools`, no repo checkout) | OK | OK |
| a modified vLLM file in the base (`vllm/version.py`) | refused, rc 1, `base file differs: …/vllm/version.py`, nothing written | refused |
| a foreign module in site-packages | refused, rc 1; with `--allow-site-drift`: `OVERLAY OK … site_drift=1` | refused; OK with the flag |

Logs: `artifacts/image_overlay/proof/proof.log`, `artifacts/image_overlay/proof_v130/proof.log` (not in git).

### 5.3 Pushed-identity check, dry test (offline, registry not asked)

`scripts/release/verify_pushed_identity.sh sha256:62987ac7… v1.3.0 artifacts/image_overlay/v1.3.0 --served DIR` with
`DIR` = the index and manifest documents of the local image as saved by `docker save`: 16 items, 15 PASS, 1 SKIP (served
image config not fetched), `IDENTITY PASS`. With the v1.3.2-rc1 documents served under the tag: 8 FAIL, `IDENTITY
FAIL`. **Against the live registry: NOT RUN** (needs the user's GHCR login; the shape of `docker buildx imagetools
inspect --raw` / `--format '{{json .Image}}'` output is assumed, not observed).

## 6. Self-test of `pod_image_bench.sh` (dev host, CPU only, stub server)

`scripts/release/overlay_bench_selftest.sh artifacts/image_overlay/v1.3.2-rc1 artifacts/image_overlay/selftest`: a base
container with the bundle applied; in a copy of the bundle the Entrypoint is replaced by a stub HTTP server that prints
what it was started with; the calling shell is polluted on purpose (`HF_TOKEN`, `RUNPOD_*`, `HERMES_STEP_TRACE`,
`HERMES_MEM_TRACE_S`, `HERMES_CONFIG`, `NVIDIA_VISIBLE_DEVICES`, `LD_LIBRARY_PATH`, `PYTHONPATH`). Result: **fails=0**.

| check | result |
|---|---|
| release mode: environment received by the server == `image_env.json` | 35 variables = image ENV (33) + `HOME` + `HOSTNAME`, every image value unchanged, nothing of the polluted shell |
| process | cwd `/vllm-workspace`, argv = Entrypoint + Cmd, uid 0, stdin `/dev/null`, own session |
| cold start | `/tmp/.cache` of the previous run gone when the server started; `cold_removed` recorded |
| provenance | `mode: image-overlay`, image id, 8 own-layer digests, `config_path` = the image's, existing fields kept |
| `/model` | symlink + write bits cleared, `model_ro: not enforceable as root`, removed and modes restored afterwards, `model_dir_unchanged: true` |
| readiness | `ready.json` with `startup_s=`, line `startup_s=N` printed |
| `jit_cache.json` | `{"dir": "/tmp/.cache/triton", "at_ready": 2, "at_end": 2}`, `jit_cache=2->2` in the summary line |
| ARM: `--warm --trace --config /root/hermes/arm.yaml --uid 12345` | line `ARM: config override … (not the release configuration)`; `mode: image-overlay-arm`, `config_override`, `config_sha256`, 2-file `extends` chain, `trace: true`, `cache_state: warm`; environment = image ENV + `HOME` + `HOSTNAME` + the 2 trace variables with only `HERMES_CONFIG` changed; uid = gid = 12345, no groups, `HOME=/` (docker's value for a uid without passwd entry), `/model` readable and not writable |
| the REAL entrypoint without a GPU | launcher dies in its prewarm pass (`Found no NVIDIA driver`), script exits 3 with `STARTUP FAIL`, `/model` and modes restored |
| secret-looking variable name (`GHCR_TOKEN` in the image ENV of a test bundle) | refused, rc 1, server not started |
| relative `--config`, unknown client | rc 2 |
| a file of the image edited on the "pod" | refused, rc 1, `content differs: /opt/hermes/entrypoint.sh`, server not started |

Unit tests (offline, no docker): `tests/unit/test_image_overlay.py`, `tests/unit/test_image_overlay_identity.py`
(57 tests: whiteouts and opaque directories, type changes, links, a symlinked parent, idempotence, A -> B -> A,
remove, pip-first, base refusal, site drift, damaged bundle, environment construction, secret names, provenance of
release mode and of an arm, `/model` locking, `docker save` parsing for the containerd, graph-driver and legacy
layouts, identity comparison, shell usage errors, `run_image` ledger lines). Whole suite:
`.venv/bin/python -m pytest -q tests/unit tests/compliance` -> 222 passed.

## 7. Findings and status

1. **`hermes:v1.3.2-rc1` carries the v1.3.0 production config.** `/opt/hermes/configs/production/submission.yaml` has
   the same sha256 in both images (`6a2aa6f160c197ed…`); the launcher's dry-run inside v1.3.2-rc1 prints
   `name=v1.3.0-exact config_hash=8a1924ed2ab9399d`. Between the two images 103 files are identical, 45 changed
   (13 of them not `.pyc`: package sources, `pyproject.toml`, `entrypoint.sh`), 8 exist only in v1.3.2-rc1
   (`sched_prof.py`, `csrc/*.cpp` in the installed package). A release-mode run of this image therefore measures the
   v1.3.2 code with the v1.3.0 configuration; a v1.3.2 candidate config can only be measured as an ARM (`--config`)
   until an image is built with it as `submission.yaml`. A release-deciding run needs that image.
2. `artifacts/` is not git-ignored as a whole (only single patterns are): the bundles under
   `artifacts/image_overlay/` are untracked and were not committed (3.3 MB each, regenerated in ~45 s).
3. Disk: 15 GB free on `/` during this work (below the 40 GB the task asked to keep); nothing large was written
   (bundles 3.3 MB each; the `docker save` stream is 10 GB and is read without being stored).
4. A pod's start command installs `openssh-server` and `rsync` with apt. Whether that adds python modules to
   `/usr/lib/python3/dist-packages` (42 entries in the base) is NOT OBSERVED; if it does, `image_overlay_apply.sh`
   refuses and lists them, and `--allow-site-drift` records them.

NOT VERIFIED (needs a real pod / GPU / registry):

- `image_overlay_apply.sh` on a real pod root filesystem (only on containers of the local base image).
- `pod_image_bench.sh` with the real server: start under `env -i` on a GPU, start-up time, NVML sampler, the real
  clients, `feature_check.py` on a real log, `jit_cache.json` on a real Triton cache, port 8000 free on RunPod.
- The read-only bind-mount branch of `/model` (pods normally cannot mount; only the symlink branch ran).
- `--uid N` with a GPU (device permissions for a non-root uid, model below `/root`).
- `run_image` on a pod (tested with the real `lib_ledger.sh` and a stub bench script only).
- `verify_pushed_identity.sh` against the registry.
- zstd-compressed layers, xattrs in layers, the graph-driver / legacy `docker save` layouts on a real daemon (unit
  tests with synthetic documents only; this daemon uses the containerd store, our layers are gzip without xattrs).

## 8. Hooks wanted in files outside this change

| file | hook |
|---|---|
| `scripts/runpod/lib_campaign.sh` (`reinstall`) | before the pip install: `[[ -f /opt/hermes/OVERLAY_IMAGE_ID ]] && scripts/runpod/image_overlay_apply.sh --remove --quiet`. Otherwise a source run after an overlay keeps the image's `/opt/hermes/lib/*.so` (the plugin prefers that path to building `csrc`) |
| `scripts/runpod/pod_bench.sh` | refuse, or at least write a warning and `overlay_image_id` into `pod.json`, when `/opt/hermes/OVERLAY_IMAGE_ID` exists: such a run is neither the source install nor the artifact |
| `scripts/release_check.sh` | a gate item "release artifact executed on an A100": a result directory whose `provenance.json` has `mode == "image-overlay"` (not `-arm`), `image_id` == the image being released, `trace == false`, `overlay_site_drift == []` (or accepted explicitly), feature verdict ALL_ACTIVE, `startup_s <= 900`; and `verify_pushed_identity.sh` as the step after a push |
| `benchmarks/evaluation/gates.py`, `slo_eval.py` | carry `provenance.mode` / `config_override` into the verdict, so that an arm cannot be reported as the release configuration |
| q-scripts (`scripts/runpod/q*.sh`) | a queue whose first block is: apply, `run_image … none` (start-up + fidelity), then the release-deciding runs with `run_image` |
| `.gitignore` | `artifacts/image_overlay/` |
| `scripts/runpod/pod_sync.sh` | excludes `artifacts/`: copy the bundle with the rsync line of section 3 (or add it there) |
