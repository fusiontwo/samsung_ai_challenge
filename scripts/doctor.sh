#!/usr/bin/env bash
# Environment survey ("make doctor"). Writes raw command output to artifacts/environment/<host>-<date>/
# and prints a short PASS/WARN summary. Never modifies the system.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DOCTOR_OUT:-$ROOT/artifacts/environment/$(hostname)-$(date +%Y%m%d)}"
mkdir -p "$OUT"

run() {  # run <name> <cmd...>
  local name="$1"; shift
  { echo "\$ $*"; "$@" 2>&1; echo "[exit=$?]"; } > "$OUT/$name.txt"
}

run nvidia-smi nvidia-smi
run nvidia-smi-q nvidia-smi -q
run nvidia-smi-topo nvidia-smi topo -m
run lscpu lscpu
run numactl bash -c 'command -v numactl && numactl -H || echo "numactl not installed"'
run free free -g
run df df -h / "$ROOT"
run uname uname -a
run os-release cat /etc/os-release
run docker-info docker info
run docker-version docker version
run nvidia-ctk bash -c 'command -v nvidia-ctk && nvidia-ctk --version || echo "nvidia-ctk not found"'
run python bash -c 'python3 --version; command -v python3'
run gcc gcc --version
run nvcc bash -c 'command -v nvcc && nvcc --version || ls -d /usr/local/cuda* 2>/dev/null || echo "nvcc not found"'
run pcie bash -c 'nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv'
run git bash -c "cd '$ROOT' && git rev-parse HEAD && git status --short | head -50"

# GPU visible inside a container with the pinned vLLM image (torch/triton/vllm versions, CUDA test)
IMG="${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}"
if docker image inspect "$IMG" >/dev/null 2>&1; then
  run container-cuda docker run --rm --gpus all --entrypoint python3 "$IMG" -c '
import torch, triton, vllm, sys
print("python", sys.version.split()[0]); print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__); print("vllm", vllm.__version__)
p = torch.cuda.get_device_properties(0)
print("gpu", p.name, "cc", f"{p.major}.{p.minor}", "mem_GiB", round(p.total_memory/2**30, 2), "SMs", p.multi_processor_count)
free, total = torch.cuda.mem_get_info(); print("free_GiB", round(free/2**30,2))
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); b = a @ a; torch.cuda.synchronize()
print("bf16 matmul ok", float(b.float().abs().mean()) > 0)
try:
    import flashinfer; print("flashinfer", flashinfer.__version__)
except Exception as e: print("flashinfer", "unavailable", type(e).__name__)
try:
    import fla; print("fla", getattr(fla, "__version__", "?"))
except Exception as e: print("fla", "unavailable", type(e).__name__)
'
else
  echo "image $IMG not present" > "$OUT/container-cuda.txt"
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
FREE_DISK=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
{
  echo "host=$(hostname) date=$(date -Is)"
  echo "gpu=$GPU_NAME mem_MiB=$GPU_MEM"
  if [[ "$GPU_NAME" == *A100* ]]; then echo "PASS gpu is A100 (evaluation hardware class)";
  else echo "WARN gpu is NOT A100: functional validation only; no number from this host is an A100 result"; fi
  if (( GPU_MEM < 24*1024 )); then echo "WARN gpu memory < 24GiB: BF16 Qwen3.5-9B (~16.8GiB LM weights) needs CPU offload for local runs"; fi
  if (( FREE_DISK < 60 )); then echo "WARN free disk ${FREE_DISK}G < 60G"; else echo "PASS free disk ${FREE_DISK}G"; fi
  docker info >/dev/null 2>&1 && echo "PASS docker" || echo "FAIL docker"
  grep -q nvidia "$OUT/docker-info.txt" && echo "PASS nvidia runtime registered" || echo "FAIL nvidia runtime"
  grep -q "bf16 matmul ok True" "$OUT/container-cuda.txt" 2>/dev/null && echo "PASS CUDA in container" || echo "WARN CUDA-in-container test not passed (see container-cuda.txt)"
} | tee "$OUT/SUMMARY.txt"
echo "doctor: raw output in $OUT"
