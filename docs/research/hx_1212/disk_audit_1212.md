# Root disk audit, 2026-12-12 22:35 KST (read-only; nothing deleted)

`/dev/nvme0n1p2` 1.5 TB, 1.4 TB used, **27–28 GB free (99%)**.

## Who uses the space
| Owner | Path / object | Size | Note |
|---|---|---:|---|
| other projects | `~/proj/multi-speaker` | 504 GB | not HERMES; never touch |
| other projects | `~/speech-official-XyMSS1` | 209 GB | not HERMES |
| other projects | `~/proj/samsung_gpu` | 126 GB | not HERMES (name similar; separate project) |
| other projects | `~/proj/ship_ai_*`, `deep_voice`, ... | ~120 GB | not HERMES |
| other projects | docker image `pykaldi2docker/horovod-pykaldi` + 12 stopped containers | 26 GB + 1.8 GB | not HERMES |
| unknown owner | `~/baseline-backup-20261125-*` 23 GB, `~/baseline-build-20261125-*` 14 GB | 37 GB | owner not verified; ask the user |
| shared tools | `~/miniconda3` 43 GB, `~/Downloads` 21 GB, `~/actions-runner` 18 GB | 82 GB | not HERMES-specific |
| HERMES | model `~/models` | 19 GB | required |
| HERMES | docker `lmsysorg/sglang:v0.5.23-cu130` + `hermes-baseline:b2-sglang` (one shared 56.4 GB base) | 56.4 GB | official recommended SGLang base; re-pull over the slow link is impractical |
| HERMES | docker `vllm/vllm-openai:v0.34.0` base | 36.3 GB | required (every hermes image sits on it) |
| HERMES | ~45 `hermes:*` candidate tags | **3–7 MB unique each** | layers shared with the vLLM base; deleting old tags frees almost nothing |
| HERMES | docker build cache | 26.3 GB (85 MB reclaimable per docker) | mostly referenced by images |
| HERMES | 5 stopped `hermes-*` containers | ~70 MB | negligible |
| HERMES | repo + 30 worktrees + results | ~4 GB | negligible |

## What HERMES needs
- A new candidate image adds about 4–10 MB of unique layers. The build itself needs a few GB of temporary space (pip wheels, compile).
- An image-overlay bundle is a few MB. A100 results are about 0.5 MB per campaign as a tar.gz.
- No full `docker save` is used.
- **Conclusion: 27 GB free is enough for the HERMES build and release flow.** Track H's guard of 40 GB free for any build is stricter than this need. MEASURED-based proposal: lower it to 15 GB for a build and 20 GB for a dev server start, and keep the watcher flag at 15 GB.

## Options that free space, all needing the user's explicit approval
1. Remove the SGLang base (`lmsysorg/sglang:v0.5.23-cu130` + `hermes-baseline:b2-sglang`): **+56 GB**. The cost is that track D would need a re-pull to run SGLang again, which means 56 GB over the dev network. Recommendation: not now. Track D has finished its runtime measurements, so this becomes reasonable if space gets tight.
2. `docker builder prune` (unreferenced cache only): +0.1 GB. Not worth it.
3. Remove the 5 stopped `hermes-*` containers: +0.07 GB.
4. Anything outside HERMES (other projects, `baseline-*` dirs, miniconda, Downloads) is for the user or the other owners to decide.

The space was falling ~0.4 GB/min at 22:19–22:21 from an unknown writer. Track H's watcher logs free space every 30 s (`hx-wt/ng-integ/results/ng_resources/`).
