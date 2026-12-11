# Reproducibility of a HERMES release

What makes a release reproducible here is not a branch name but four pinned identities that are checked against
each other: the git commit, the image digest, the configuration inside the image, and the measurement that names
both. For the golden release v1.3.5 all four are recorded in `docs/release/v1.3.5/manifest.json` and pinned by
`tests/compliance/test_release_registry.py`.

## Golden release v1.3.5 (first official pass, 0.045 req/s)

| Item | Value | How it was checked |
|---|---|---|
| git commit | `35de7caa046d20f328b28ffcdb9b0416fcb4aa04` (tag `golden/v1.3.5`, branch `stable/v1.3.5`) | image label `org.opencontainers.image.revision` equals it |
| GHCR | `ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.5`, index `sha256:31a9730e...77e5bb`, linux/amd64 manifest `sha256:0dffac50...d9fa835` | `docker buildx imagetools inspect` (2026-12-12 01:45 KST) equals the local image id |
| base image | `vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd...c484` (amd64 manifest of index `sha256:20fdb089...`) | `docker/hermes/Dockerfile` at the commit |
| toolchain in the image | Python 3.12.3, vLLM 0.34.0 (build 62d4bc3c), torch 2.14.0 (CUDA 13.0, cuDNN 9.24), Triton 3.8.0, transformers 5.22.2, tokenizers 0.23.3, FlashInfer 0.7.3, g++ 13.3.0, Ubuntu 24.04.3 | read inside the image (`manifest.json` `versions`, `pip_freeze.txt`) |
| own native code | `libkvx.so` (AVX2/FMA/F16C, no -march=native), `libembso.so`; sha256 in `manifest.json` | built by the Dockerfile from `src/hermes/csrc/` |
| Python package | `src/hermes` of the commit, 39 files, tree sha256 `d3f3954b...` | installed package and source copy in the image compared file by file with `git archive` |
| production config | `configs/production/submission.yaml` sha256 `db048aa4...`, launcher hash `c33bcdb9c6ed1956`, name `v1.3.5-rc9-flush`; archived as `configs/archive/v1.3.5_submission.yaml` | config inside the image equals the commit's; archive byte-identical (test) |
| model | Qwen/Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, mounted read-only at `/model` | `scripts/fetch_model.sh` verifies the LFS sha256s |
| launch | entrypoint `/opt/hermes/entrypoint.sh` -> `python -m hermes.server.launch` -> `vllm serve ...` (full argv and the 60 feature variables in `manifest.json` `launcher`) | launcher `--dry-run` from the commit |
| measurements | A100 80GB PCIe (RunPod), same-pod uncapped cold reference: `results/a100pod/20261211-rc9-core`, `-rc9-holdout`, `-short-ab` | every run's `provenance.json` / `artifact_check.json` names image id `sha256:31a9730e...` |
| official result | PASSED, 0.045 req/s, team best (organizer e-mail, 2026-12-12 ~00:15 KST) | `docs/release/RELEASE_REGISTRY.json` |

Not reproducible bit for bit, and why: the CUDA graphs and Triton kernels are compiled at container start (JIT
prewarm, then the real start) for the GPU it runs on; they are not in the image. The startup log of every measured
run records the compile and `jit_cache.json` shows no compile while serving.

## Rolling back to the golden release

The image is immutable on GHCR. A rollback is a new submission of the same artifact under a new tag only if the
organizers' rules allow it (a re-push of the same tag is ignored by the submission workflow); a failed later
submission does not lower the banked best, so no rollback push is needed to keep 0.045. To rebuild locally:

    git checkout golden/v1.3.5
    make build IMAGE=hermes:v1.3.5-rebuild     # base pulled by digest; must give the same source tree hash
    scripts/release/collect_release_manifest.py hermes:v1.3.5-rebuild golden/v1.3.5 --out /tmp/rebuild-manifest

A rebuild is a different image id (layer timestamps); identity is then the source tree, config and native library
hashes in the manifest, not the digest.

## Checking any image against its commit

    scripts/release/collect_release_manifest.py IMAGE GIT_REV --out DIR [--remote-ref ghcr.io/...:TAG]

CPU only, no GPU, no push or pull. Verdict PASS requires: label revision == commit, installed package == source
copy == `git archive` of `src/hermes`, production config == the commit's, and (with `--remote-ref`) registry digest
== local image id. `scripts/release/verify_pushed_identity.sh` does the post-push check against the validated bundle.

## Pod measurements of an image

A100 pods cannot run docker; `scripts/release/image_manifest.py IMAGE --out artifacts/image_overlay/NAME` exports the
image's own layers (a few MB) and `scripts/runpod/image_overlay_apply.sh` lays them over the pod's base filesystem and
verifies every file. `scripts/runpod/pod_image_bench.sh` then starts the server from `env -i` with the image's ENV,
entrypoint and baked-in config. The host side of a session is `scripts/runpod/host/` (README there).
