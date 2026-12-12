#!/usr/bin/env bash
# Build the HX-PV2 hd256 attention extension (csrc/hx_attn) for sm_80 inside the golden image (same torch / CUDA ABI as
# the submission image), from pinned upstream headers: flash-attention 2.7.4.post1 sdist (csrc/flash_attn/src, BSD-3)
# and CUTLASS v3.6.0 (include/, BSD-3). Compile only: no GPU, no network. Output build/hx_attn/hx_attn_a100.so (+ .sha256,
# provenance.json); docker/hermes/Dockerfile copies it to /opt/hermes/lib (HERMES_HX_ATTN=1 turns it on, sm_80 only).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXT=${HX_EXT:-$ROOT/../ext}
IMG=${HX_BUILD_IMAGE:-ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.5}
FA_SHA=9a9ad997858f8a40ba1df70b36a87dceef984d15403a9cb66dffa1bc4168ade4    # flash_attn-2.7.4.post1.tar.gz (PyPI sdist)
CUT_SHA=7576f3437b90d0de5923560ccecebaa1357e5d72f36c0a59ad77c959c9790010   # NVIDIA/cutlass v3.6.0 source tarball
echo "$FA_SHA  $EXT/dl/fa.tgz" | sha256sum -c --quiet
echo "$CUT_SHA  $EXT/dl/cutlass.tgz" | sha256sum -c --quiet
mkdir -p "$EXT/src"
[[ -d $EXT/src/flash-attention-2.7.4.post1/csrc/flash_attn/src ]] || tar -xzf "$EXT/dl/fa.tgz" -C "$EXT/src"
[[ -d $EXT/src/cutlass-3.6.0/include ]] || tar -xzf "$EXT/dl/cutlass.tgz" -C "$EXT/src"
OUT=$ROOT/build/hx_attn; mkdir -p "$OUT"
docker run --rm --network none --memory=16g --entrypoint bash \
  -v "$ROOT":/w/prefill -v "$EXT/src":/w/ext/src:ro -w /w/prefill \
  -e PYTHONPATH=/w/prefill/src -e TORCH_CUDA_ARCH_LIST=8.0 -e NVCC_THREADS=4 -e MAX_JOBS=2 "$IMG" -c '
set -e
python3 -c "from hermes.kernels import hx_attn; m = hx_attn.build(\"a100\", build_dir=\"/w/prefill/build/hx_attn/obj\"); print(m.config())"
cp /w/prefill/build/hx_attn/obj/hx_attn_a100.so /w/prefill/build/hx_attn/hx_attn_a100.so
grep -E "registers|spill" /w/prefill/build/hx_attn/obj/*.log 2>/dev/null || true'
( cd "$OUT" && sha256sum hx_attn_a100.so > hx_attn_a100.so.sha256 )
python3 - "$OUT" "$IMG" "$FA_SHA" "$CUT_SHA" <<'PY'
import json, subprocess, sys, pathlib
out, img, fa, cut = sys.argv[1:]
root = pathlib.Path(out).parents[1]
src = {p: subprocess.run(["sha256sum", str(root / p)], capture_output=True, text=True).stdout.split()[0]
       for p in ("csrc/hx_attn/hx_fwd_kernel.h", "csrc/hx_attn/hx_api.cu", "src/hermes/kernels/hx_attn.py")}
iid = subprocess.run(["docker", "image", "inspect", img, "--format", "{{.Id}}"], capture_output=True, text=True).stdout.strip()
so = (pathlib.Path(out) / "hx_attn_a100.so.sha256").read_text().split()[0]
json.dump({"so_sha256": so, "build_image": img, "build_image_id": iid, "flash_attn_sdist_sha256": fa,
           "cutlass_tgz_sha256": cut, "arch": "sm_80", "tile": [128, 64, 8, 4], "sources_sha256": src},
          open(pathlib.Path(out) / "provenance.json", "w"), indent=1)
print(json.dumps({"so_sha256": so}))
PY
