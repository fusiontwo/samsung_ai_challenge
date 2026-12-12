#!/usr/bin/env bash
# Build the attention probe extension (csrc/hx_attn/attn_probe.h + probe_*.cu; diagnostic only, never in an image) for
# sm_80 inside the golden image, from the same pinned headers as build_hx_attn.sh. Also rebuilds the HX serving
# extension into build/hx_attn_verify so its SASS can be compared with the shipped build (Probe = 0 must not change it).
# Compile only: no GPU, no network. Output build/attn_probe/attn_probe.so (+ .sha256), ptxas log.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXT=${HX_EXT:-$ROOT/../ext}
IMG=${HX_BUILD_IMAGE:-ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.5}
[[ -d $EXT/src/flash-attention-2.7.4.post1/csrc/flash_attn/src && -d $EXT/src/cutlass-3.6.0/include ]] \
  || { echo "run scripts/build_hx_attn.sh first (extracts the pinned headers)"; exit 2; }
docker run --rm --network none --memory=24g --entrypoint bash \
  -v "$ROOT":/w/prefill -v "$EXT/src":/w/ext/src:ro -w /w/prefill \
  -e PYTHONPATH=/w/prefill/src -e TORCH_CUDA_ARCH_LIST=8.0 -e NVCC_THREADS=2 -e MAX_JOBS=4 "$IMG" -c '
set -e
python3 -c "from hermes.kernels import hx_attn; m = hx_attn.build_probe(build_dir=\"/w/prefill/build/attn_probe/obj\", verbose=True); print(m.layout())" > /w/prefill/build/attn_probe/build.log 2>&1 || { tail -60 /w/prefill/build/attn_probe/build.log; exit 1; }
cp /w/prefill/build/attn_probe/obj/attn_probe.so /w/prefill/build/attn_probe/attn_probe.so
python3 -c "from hermes.kernels import hx_attn; m = hx_attn.build(\"a100\", build_dir=\"/w/prefill/build/hx_attn_verify\"); print(m.config())"'
( cd "$ROOT/build/attn_probe" && sha256sum attn_probe.so > attn_probe.so.sha256 && cat attn_probe.so.sha256 )
