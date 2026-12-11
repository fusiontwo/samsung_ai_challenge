# HERMES — entry points. Variables (override on the command line):
#   MODEL_DIR   host model directory (default ~/models/Qwen3.5-9B), mounted read-only at /model
#   IMAGE       image to benchmark (default hermes:dev)
#   CONFIG      config path *inside the image* (default: the image's production config)
#   OUT         result directory (default results/<target>/<timestamp>)
#   NET_PROXY   e.g. http://127.0.0.1:18888 on the dev box (throttled wired NIC)
SHELL := /bin/bash
ROOT := $(abspath .)
PY := $(ROOT)/.venv/bin/python
MODEL_DIR ?= $(HOME)/models/Qwen3.5-9B
VLLM_BASE := vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
SGLANG_BASE := lmsysorg/sglang:v0.5.23-cu130@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
IMAGE ?= hermes:dev
TS := $(shell date +%Y%m%d-%H%M%S)
PROXY_ENV := $(if $(NET_PROXY),HTTPS_PROXY=$(NET_PROXY) HTTP_PROXY=$(NET_PROXY),)
CFG_ENV := $(if $(CONFIG),HERMES_CONFIG=$(CONFIG),)

.PHONY: setup doctor test test-regression build validate-image baseline-vllm baseline-sglang bench-official \
        bench-single bench-stress profile compare release-check model analyze-workload memory-model

setup:  ## host venv with the official client pins + dev tools
	test -x $(PY) || python3 -m venv .venv
	$(PROXY_ENV) $(PY) -m pip install -q -r requirements-dev.txt
	$(PY) -c "import aiohttp, transformers, rouge_score, pynvml; print('setup ok')"

model:  ## download the pinned model revision with sha256 verification
	scripts/fetch_model.sh $(MODEL_DIR)

doctor:
	scripts/doctor.sh

memory-model:
	PYTHONPATH=src $(PY) -m hermes.memory.budget $(MODEL_DIR)

analyze-workload:
	$(PROXY_ENV) $(PY) benchmarks/workloads/analyze_official.py --tokenizer $(MODEL_DIR) \
	  --out results/workload_analysis/official_sample.json

test:   ## unit + compliance + failure-regression tests (no GPU needed)
	$(PY) -m pytest -q tests/unit tests/compliance tests/regression

test-regression:   ## one CPU test module per recorded failure (docs/slo_defense/FAILURE_REGISTRY.md); xfail = unprotected
	$(PY) -m pytest -q -rxX tests/regression

build:  ## build the submission image (local tag only; never pushes)
	docker build -f docker/hermes/Dockerfile -t $(IMAGE) \
	  --label org.opencontainers.image.revision=$$(git rev-parse HEAD) .
	docker image inspect -f '{{.Id}}' $(IMAGE) | tee artifacts/last_build_image_id

validate-image:  ## image hygiene + offline, cap-drop, read-only-model startup and API checks
	scripts/validate_image.sh $(IMAGE) $(MODEL_DIR)

baseline-vllm:  ## B0: the official vLLM example, unmodified, under the official client
	docker build -t hermes-baseline:b0-vllm third_party/official_challenge/2627/submissions/team_vllm
	MODEL_DIR=$(MODEL_DIR) scripts/run_bench.sh hermes-baseline:b0-vllm $(or $(OUT),results/baseline-vllm/$(TS)) official

baseline-sglang:  ## B2: SGLang BF16/BF16 under the official client
	docker build -t hermes-baseline:b2-sglang docker/baseline_sglang
	MODEL_DIR=$(MODEL_DIR) scripts/run_bench.sh hermes-baseline:b2-sglang $(or $(OUT),results/baseline-sglang/$(TS)) official

bench-official:
	MODEL_DIR=$(MODEL_DIR) $(CFG_ENV) scripts/run_bench.sh $(IMAGE) $(or $(OUT),results/official/$(TS)) official

bench-single:
	MODEL_DIR=$(MODEL_DIR) $(CFG_ENV) scripts/run_bench.sh $(IMAGE) $(or $(OUT),results/single/$(TS)) single

STRESS_ARGS ?= --books heldout:10 --arrival poisson --rate 0.2
bench-stress:
	MODEL_DIR=$(MODEL_DIR) $(CFG_ENV) scripts/run_bench.sh $(IMAGE) $(or $(OUT),results/stress/$(TS)) "stress:$(STRESS_ARGS)"

profile:  ## microbenchmarks on this host's GPU (PCIe bandwidth, embedding gather), labelled with the GPU name
	docker run --rm --gpus all --entrypoint python3 -v $(ROOT):/w:ro -w /w $(VLLM_BASE) \
	  benchmarks/microbench/pcie_bw.py | tee artifacts/microbench_pcie_$(TS).json

REF ?=
SINGLE ?=
compare:  ## gates for CAND against REF (and SINGLE for the SLO proxy)
	$(PY) benchmarks/evaluation/gates.py $(CAND) --ref $(REF) $(if $(SINGLE),--single $(SINGLE),)

release-check:  ## everything that must pass before asking the user to approve a submission
	scripts/release_check.sh $(IMAGE)
