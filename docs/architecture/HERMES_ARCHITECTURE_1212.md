# HERMES 아키텍처 문서 (2026-12-12 기준)

갱신: 2026-12-12 19:45 KST: rc10 A100 결과와 저녁 판정(12장).

Samsung AI System Challenge 26/27: Qwen3.5-9B BF16을 A100 40GB 한 장, GPU 메모리 24 GiB 상한 아래에서 서빙하고, 요청별 SLO를 지키면서 valid QPS를 최대화하는 HERMES의 구현을 정리한 문서다. 지금까지 구현된 것 전부를 다룬다. 공식 통과 릴리스 golden v1.3.5, 오늘의 후보 rc10, 릴리스에 들어가지 않은 연구 브랜치가 모두 포함된다.

## 0. 읽는 법: 규칙, 라벨, 출처

**기준 시점과 대상**

| 이름 | 정체 | 출처 |
|---|---|---|
| golden (v1.3.5) | git tag `golden/v1.3.5` = commit `35de7ca`, 이미지 `hermes:v1.3.5-rc9-flush` = `sha256:31a9730e…`, config `name: v1.3.5-rc9-flush` | `docs/release/RELEASE_REGISTRY.json` (branch `hx/trunk-1212`, `cand/hx-top8b-1212`), `git show golden/v1.3.5:configs/production/submission.yaml` |
| rc10 (오늘의 후보) | branch `cand/hx-top8b-1212`, commit `4b9f511` = golden + OPEN-CHUNK + n-gram lookup n=1..6. 이미지 `hermes:v1.3.6-rc10-chunk` (`sha256:e3542003…`, 호출자 제공 값이며 이 문서에서는 검증하지 않음) | `git show 4b9f511` |
| 연구 브랜치 | `hx/prefill-1212`, `cand/v136-rc6(-hx)`, `cand/hx-pool-1212`, `cand/hx-detok-1212`, `cand/hx-mtpw-1212`, `research/hx-mtpw-1211`, `hx/ceiling-1212`, `hx/eval-1212` | 9장 |

- **rc10의 소스 차이**: `git diff --stat golden/v1.3.5 cand/hx-top8b-1212 -- src/`의 결과는 `src/hermes/engine/initial_chunk.py` (+55)와 `src/hermes/engine/vllm_plugin.py` (+7) 두 파일뿐이다. 커널, 스케줄러, 런처는 golden과 바이트 단위로 같다.
- **줄 번호 기준**: 커널과 스케줄러 파일(`slo_controller.py`, `prefix_defer.py`, `pth_seg_patch.py`, `kernels/*.py`, `api_flush.py`, `fe_tok.py`)의 줄 번호는 golden 기준이며 직접 확인했다. 런처와 플러그인은 golden 이후 모듈로 분리됐다. 따라서 `server/resources.py`, `server/engine_args.py`, `server/prewarm.py`, `engine/host_embeddings.py` 같은 모듈 경로와 줄 번호는 branch `hx/clean-1212` 기준이다. 이 브랜치는 golden과 동작이 같다(`hx/clean-1212:docs/architecture/ARCHITECTURE.md` 0장).
- **선행 문서**: 이 문서는 `hx/clean-1212:docs/architecture/`의 다섯 문서를 바탕으로 쓰였다. `ARCHITECTURE.md`(15단계 요청 경로), `COMPONENT_MAP.md`, `OPTIMIZATION_INVENTORY.md`, `SLO_CONTROLLER_DECOMPOSITION.md`, `CLEANUP_CANDIDATES.md`다. 여기에 오늘의 측정, 후보, 연구 결과를 더했다.

**증거 라벨** (한 번 붙은 라벨을 더 강한 라벨로 올리지 않는다)

| 라벨 | 뜻 |
|---|---|
| OFFICIAL | 주최측 평가 (A100 40GB PCIe, 시나리오 비공개) |
| MEASURED (A100-80GB-PCIe) | RunPod A100 80GB PCIe pod에서 측정. 평가용 40GB 카드가 아니다 |
| MEASURED (SXM4) | RunPod A100-SXM4-80GB에서 측정 (12-08 ~ 12-09) |
| DEV (FUNCTIONAL ONLY) | 개발 GPU RTX 5080 16 GB. 기능 확인에만 쓰며 A100 속도로 읽으면 안 된다 |
| CPU | 개발 호스트 CPU에서만 확인 (정확성 확인, 하네스) |
| MODEL | 시뮬레이터(`benchmarks/sim/ctrl_sim.py` 등)나 산술 모델의 결과. 측정이 아니다 |
| NOT MEASURED | 측정 기록이 없음 |
| [inferred] | 코드나 문서에서 추론했고 직접 확인하지 않음 |
| NOT VERIFIED | 이 문서를 쓰면서 확인하지 못함 |

## 1. 개요

### 1.1 목표와 제약

목표는 AGENTS.md "Goal" 절과 `docs/competition_rules.md`에 있다.

- **모델과 하드웨어**: Qwen3.5-9B를 BF16 weight 그대로 쓴다(revision `c2022362…`). 평가 서버는 A100 40GB PCIe 1장이다. **GPU 메모리 상한은 weight를 포함해 24 GiB**이며, 초기화 시점부터 적용된다(Q&A 2026-12-10 item 7). 컨테이너는 15분 안에 ready가 되어야 한다.
- **유효성**: 다음 조건을 모두 만족하는 제출만 순위에 오른다.
  - 오류 0건
  - ROUGE-Lsum 평균이 BF16/BF16 baseline의 95% 이상, 요청마다 60% 이상
  - TTFT와 TPOT가 요청마다 **주최측 baseline 단일 실행 값의 10배 이하**. 이 baseline은 상한 없이, 요청마다 혼자, cold로 실행한 것이다(Q&A 12-10 items 1-3)
- **점수**: QPS = 성공 요청 수 / (마지막 완료 − 시작). 하루 1회 제출할 수 있다.
- **금지**:
  - weight 양자화, 가지치기, 별도의 draft 모델
  - prompt, max_tokens, temperature 변경, 더미 토큰
  - UVM, managed memory
  - 이미지 안에 모델이나 데이터를 넣는 것
- **명시적 허가 없음**: sparse/approximate attention은 명시적으로 허가되지 않았으므로 공식 후보에서 제외한다(compliance row 23).
- **모델 구조**: `src/hermes/memory/budget.py:Qwen35Text`
  - 32층 = Gated DeltaNet(GDN, 선형) 24층 + full attention 8층
  - full attention: Q head 16, KV head 4, head_dim 256
  - hidden 4096, FFN 12288, vocab 248,320
  - 같은 파일의 `report()`를 CPU에서 실행해 얻은 값: 파라미터 8.954B, BF16 weight 16.68 GiB, embedding table을 뺀 GPU 측 weight 14.78 GiB (MODEL, 산술). 실측 "Model loading took 15.08 GiB"는 5장에서 다룬다.

### 1.2 현재 상태

| 대상 | 상태 | 수치 | 라벨 / 출처 |
|---|---|---|---|
| golden v1.3.5 | **공식 평가 PASSED**, 팀 최고 기록 | **0.045 req/s**, 공개 리더보드 10위. 바로 위 팀은 0.0459 | OFFICIAL. AGENTS.md 2026-12-12 00:20, `RELEASE_REGISTRY.json` |
| v1.3.0 | **공식 평가 FAILED** (SLO) | 0.0383 req/s, SLO 이내 약 57%, 기록되지 않음 | OFFICIAL. `docs/forensics/v130_official_failure/README.md` §1 |
| golden, T8 (재사용 없음, 22요청) | 22/22 통과, 0 오류 | 0.0499 (12-11, client 기준) / 0.0502 (q67) / 0.0507 (q70) / 0.0509 (q65) | MEASURED (A100-80GB-PCIe). RP:18, `results/a100pod/20261212-*/ledger.tsv`. pod 간 편차 약 4% (RP 결론부) |
| rc10 `v1.3.6-rc10-chunk` | 후보, 검증 진행 중 | **MEASURED (A100 80GB proxy, 12-12 18:38–)**: T8 0.0518 공식 VALID, 내부 7× FAIL(기존과 같음); public 60/60. 12장 | `git show 4b9f511` 커밋 메시지: "NOT MEASURED on an A100" |

*RP = `hx/prefill-1212:docs/research/hx_1212/recovered_pod_results_1212.md`. PC = `hx/prefill-1212:docs/research/hx_1212/prefill_ceiling_a100.md`.*

**핵심 메시지** (추론이며 공식 시나리오의 측정이 아니다. `docs/research/hx_1212/bubble_inventory.md` §1):

- 0.045 req/s는 공개 샘플의 도착률 상한(60/554 s = 0.1083)의 42%다. 재사용이 없는 우리 T8 용량(0.0499 ~ 0.052)에 가깝다.
- 따라서 공식 점수는 **공유되지 않는 긴 문서의 prefill 용량**으로 결정된다고 본다. 남은 여지는 토큰당 prefill 계산과 KV 대기에 있다(9장).

## 2. 전체 구성도

### 2.1 프로세스와 HERMES 패치의 위치

<!-- FIGURE fig1 -->
```mermaid
flowchart LR
  client["Evaluation client<br/>POST /v1/completions, stream=true"]
  subgraph C["Docker container (base vllm/vllm-openai:v0.34.0)"]
    L["Launcher (process L, no vLLM import)<br/>config → compliance guard → JIT prewarm<br/>→ memory plan (24 GiB) → host KV plan → os.execvpe"]
    subgraph API["API server process"]
      HTTP["uvicorn / FastAPI (keep-alive 75 s)"]
      FE["renderer x4 + FE-TOK"]
      OUT["OutputProcessor + detokenizer<br/>API-FLUSH, OPEN-CHUNK (rc10 only)"]
    end
    subgraph EC["EngineCore process (uniproc: Worker + GPUModelRunner)"]
      SCH["Scheduler + SLO controller (S6-S14, I-12..I-19)<br/>+ prefix_defer (S3, I-16)"]
      KVM["KVCacheManager / BlockPool + I-13 overcommit"]
      OFF["OffloadingConnector (host KV tier)"]
      MR["GPUModelRunner: EMB-SO, CUDA graphs,<br/>I-14 attention (SEG-FA2, PthDecode, LL-DCE),<br/>GDN (GDN-BV8 installed), n-gram k=1, sampler"]
    end
  end
  GPU[("A100 GPU memory: weights 15.08, KV+GDN pool 4.61,<br/>transient 1.10, graphs 0.17 GiB")]
  HOST[("Pinned host memory: embedding table 1.89 GiB,<br/>host KV tier 32 GiB, EMB-SO staging")]
  client -- HTTP / SSE --> HTTP
  HTTP --> FE -- "EngineCoreRequest (ZMQ)" --> SCH
  SCH --> KVM --> MR
  MR -- "EngineCoreOutputs (ZMQ)" --> OUT --> client
  KVM <--> OFF <--> HOST
  HOST -- "H2D rows (EMB-SO)" --> MR
  MR --- GPU
  L -. "argv + HERMES_* env" .-> API
  L -. "argv + HERMES_* env" .-> EC
```
<!-- /FIGURE -->

**그림 1.** HERMES golden의 프로세스 구성. HTML 판 그림에서 색칠된 상자는 HERMES 코드나 패치이고, 흰 상자는 stock vLLM이다. 점선 윤곽선은 조건부로만 동작하는 구성요소다(rc10 전용, 또는 golden에 설치되지만 실행되지 않음). 실선 화살표는 데이터 흐름(요청, 토큰, KV), 점선 화살표는 제어 흐름(설정과 환경 변수)이다. 메모리 수치는 golden T8 run의 server.log와 `profiling/memory/memory_ledger.csv` (branch `cand/hx-top8b-1212`)에서 가져왔다.

**프로세스 계층** (`hx/clean-1212:docs/architecture/ARCHITECTURE.md` §2)

```
container
└─ /opt/hermes/entrypoint.sh                         docker/hermes/entrypoint.sh:11
   └─ exec python3 -m hermes.server.launch --config $HERMES_CONFIG     [launcher, vLLM import 없음]
      ├─ (Triton cache가 비었거나 이 빌드의 marker가 없을 때만) prewarm child: 같은 launcher를
      │    HERMES_JIT_PREWARM=1로 실행 → vllm serve → EngineCore가 memory profiling 직후 종료
      └─ os.execvpe("vllm", argv, env)   (같은 PID)
         ├─ API server process: uvicorn + OpenAI routes, AsyncLLM, renderer pool(4),
         │    OutputProcessor(detokenizer), AsyncMPClient(ZMQ)
         └─ EngineCore process (world_size 1 → executor "uni": Worker/GPUModelRunner도 같은 프로세스)
              Scheduler(+prefix_defer, SLO controller), KVCacheManager/BlockPool,
              OffloadingConnector(host KV), GPUModelRunner(CUDA graphs, attention, GDN, sampler, n-gram)
```

- **플러그인 진입점**: `pyproject.toml`의 `vllm.general_plugins: hermes = hermes.engine.vllm_plugin:register`. vLLM은 API server와 EngineCore 양쪽에서 이 함수를 부른다(`ARCHITECTURE.md` §2).
- **설치와 작용 위치**: 모든 패치는 두 프로세스에 모두 설치된다. 실제로 작용하는 곳은 패치된 클래스를 쓰는 프로세스뿐이다. 같은 환경 변수를 읽으므로 설치 결과는 같다.
- **설치 순서**: golden의 패치 23개와 로그 13줄의 설치 순서는 `tests/characterization/fixtures/plugin_inventory.json`이 고정한다(trace `9b96e0d340d6`, `ARCHITECTURE.md` §3.4).

| 프로세스 | HERMES 패치 (golden) | 패치 대상 vLLM 속성 |
|---|---|---|
| API server | FE-TOK | `BaseRenderer._tokenize_prompt` (`engine/fe_tok.py:install:165`) |
| API server | API-FLUSH | `AsyncMPClient.get_output_async` (`engine/api_flush.py:install:54`) |
| API server | **OPEN-CHUNK (rc10만)** | `RequestState.make_request_output` (`cand/hx-top8b-1212:src/hermes/engine/initial_chunk.py`) |
| EngineCore | S3 prefix hold + I-16 junction pin | `Scheduler._handle_blocked_waiting_request`, `Scheduler.schedule` (안쪽 wrapper) (`scheduler/prefix_defer.py:install:169`) |
| EngineCore | SLO controller (S6-S14, I-12, I-13, I-17-I-19) | `Scheduler.schedule` (가장 바깥), `Scheduler.update_from_output`, 인스턴스의 `kv_cache_manager.allocate_slots` (lazy) (`scheduler/slo_controller.py:install:1233`) |
| EngineCore | I-14 attention (pth_seg, PthDecode, LL-DCE, kernel warm) | `TritonAttentionMetadataBuilder.{reorder_batch_threshold, __init__, build}`, `TritonAttentionImpl.{__init__, forward}`, `kernel_warmup.qwen_triton_warmup` (`engine/pth_seg_patch.py:install:83`) |
| EngineCore | EMBED-CPU + EMB-SO | `Qwen3_5ForConditionalGeneration.{load_weights, embed_input_ids}` (`engine/host_embeddings.py:_patch_embed_class:135`, `engine/emb_so.py`) |
| EngineCore | GDN-BV8 | `fused_recurrent_gated_delta_rule_packed_decode`를 `exec`로 재정의 (`engine/gdn_bv8.py:install:46`) |
| EngineCore | HOST-KV private, expandable segments | `CPUOffloadingSpec._uses_shared_region`, allocator 설정 (`engine/memory_patches.py`) |
| EngineCore (prewarm child) | prewarm exit | `Worker.determine_available_memory` (`engine/prewarm_exit.py:11`) |

*설치되지만 golden에서 실행될 객체가 없는 패치(inert)*: LL-DCE의 FlashInfer wrapper(backend가 TRITON_ATTN), MTP embedding 패치, `TargetDependentARSpeculator` 패치. GDN-BV8의 커널도 n-gram 사용 시 호출되지 않는다[inferred, 6장]. 출처는 `COMPONENT_MAP.md` §6.2.

### 2.2 Launcher와 메모리 계획

Launcher(`hx/clean-1212:src/hermes/server/launch.py:main:32`)는 vLLM을 import하지 않는 한 프로세스에서 다음 순서로 실행된다.

1. **config 로드**: `server/config.py:load_config:10`
2. **compliance guard**: `server/compliance.py:check_compliance:50`. 위반하면 exit 2로 끝낸다.
   - dtype은 `bfloat16` 또는 `auto`여야 한다.
   - `quantization`, `speculative_model`, `num_speculative_tokens`, `load_format`은 금지다.
   - speculative method는 허용 목록(`mtp`, `qwen3_5_mtp`, `ngram`, `ngram_gpu`, `suffix`)에 있어야 하고, 외부 `model`은 금지다.
   - `embed_on_cpu: copy`는 `enable_prompt_embeds`와 `language_model_only`를 요구한다.
   - MTP-W와 SPA는 `dev_only` 또는 `gray_ack`가 있어야 한다.
3. **JIT prewarm 판단**: Triton cache가 비었거나 marker가 없으면 profile 모드 prewarm child를 실행한다. timeout은 900 s다(`server/prewarm.py:_jit_prewarm:43`).
4. **NVML probe와 메모리 계획**: `server/resources.py:memory_plan:12`
   - `budget = min(cap − margin, free − margin) − extra − driver_reserved`
   - `gpu_memory_utilization = clamp(budget / total, 0.05, 0.95) − 0.0005`
   - cap은 24 GiB, margin은 1.7 GiB다. driver_reserved는 NVML total − CUDA total이며, `count_driver_reserved: true`일 때 뺀다.
   - 평가 카드를 모사한 launcher snapshot(`production.a100_40`): free 39.25, total 39.5, reserved 0.5 → budget 21.8 GiB → util 0.551 (`ARCHITECTURE.md` §3.2).
   - A100 80GB pod 실측: budget 21.55 GiB, driver_reserved 0.749 GiB, util 0.271 (`results/a100pod/20261212-prefill-micro/base-nr-trace/server.log:3`).
5. **host KV 계획**: `server/resources.py:host_kv_plan:88`
   - `size = int(min(host_kv_gib, 0.5 × usable − 16))`. usable = min(cgroup 여유, MemAvailable)이다.
   - 4 GiB 미만이면 끈다.
   - pod 실측: allowed 106 GiB, size 32 GiB (같은 server.log:4).
6. **argv와 환경 조립 후 exec**:
   - argv: `server/engine_args.py:build_argv:9`. YAML에 없는 `--kv-offloading-backend native --kv-offloading-size 32 --gpu-memory-utilization <plan>`을 덧붙인다.
   - 환경: `feature_env:37`이 `HERMES_*`를 만들고, `os.execvpe`로 넘어간다.

**golden의 최종 `vllm serve` 인자** (`ARCHITECTURE.md` §1.1, snapshot `production.a100_40`):

```
vllm serve /model --served-model-name submission --host 0.0.0.0 --port 8000 --dtype bfloat16
  --language-model-only --enable-prompt-embeds --enable-prefix-caching --kv-cache-dtype int8_per_token_head
  --attention-backend TRITON_ATTN --max-model-len 262144 --max-num-seqs 16
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]}'
  --max-num-batched-tokens 8192 --generation-config vllm --max-logprobs 0 --renderer-num-workers 4
  --cache-aware-admission-window 64 --cache-aware-admission-threshold 0.0
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 1, "prompt_lookup_min": 2, "prompt_lookup_max": 4}'
  --kv-offloading-backend native --kv-offloading-size 32 --gpu-memory-utilization 0.551
```

rc10은 이 중 `prompt_lookup_min`/`prompt_lookup_max`만 1/6으로 바꾸고, `HERMES_INITIAL_CHUNK=1`과 `HERMES_INITIAL_CHUNK_TOKENS=7`을 더한다(`cand/hx-top8b-1212:configs/production/submission.yaml:81-82, 132-133`).

### 2.3 이미지 빌드와 pod에서의 image overlay

**이미지** (`docker/hermes/Dockerfile`)

- base는 `vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd…`로, index `20fdb089…`의 linux/amd64 manifest다(:1-3).
- hermes 패키지를 `pip --no-deps`로 설치하고 entry point가 있는지 확인한다(:6-9).
- `libkvx.so`(KVX, golden에서는 꺼짐)와 `libembso.so`(EMB-SO)를 g++로 빌드한다(:11-18).
- `configs/production`만 복사한다(:20).
- 환경은 offline으로 고정하고 `HERMES_CONFIG=/opt/hermes/configs/production/submission.yaml`을 둔다(:25-27).
- 진입점 `entrypoint.sh`는 두 가지를 한 뒤 launcher를 exec한다(:8-11).
  - 쓸 수 없는 HOME을 `/tmp`로 바꾼다. 결함 D7에 대한 수정이다.
  - cache 디렉터리를 `/tmp/.cache` 아래에 둔다.

**pod에서 이미지 그대로 실행하기 (image overlay)**

- 배경(`scripts/release/image_overlay.py:1-14`): A100 pod는 이미지의 base로 만든 컨테이너라 docker를 실행할 수 없다. 대신 이미지 자체 layer(수 MB)를 pod 루트 위에 OCI whiteout 규칙대로 펼친다. 결과는 실제 이미지 컨테이너에서 얻은 해시와 파일 단위로 대조한다. 서버 환경은 pod shell이 아니라 이미지 config에서 만든다.
- `scripts/release/image_manifest.py`가 bundle을 만든다. 구성은 manifest.json, layers/NN.tar, files.sha256, whiteouts.txt, tools/다.
- `scripts/runpod/image_overlay_apply.sh`가 pod 쪽에서 refuse → remove → extract → prune → verify를 수행한다.
- `scripts/runpod/pod_image_bench.sh`는 서버를 `env -i` 상태로 띄운다. 넘기는 것은 이미지 ENV, docker가 넣는 HOME/HOSTNAME, 평가 환경 변수뿐이고, argv는 이미지의 Entrypoint와 Cmd다(:24-29). 기본은 cold cache다.
- 이 경로가 생긴 이유는 결함 D8이다: v1.3.0은 "이미지 + production config + A100 + EMB-SO" 조합을 한 번도 실행해 보지 않은 채 제출됐다(forensics §4).
- `benchmarks/evaluation/artifact_check.py`가 다음을 확인한다.
  - mode가 `image-overlay` 또는 `docker`이고, image id가 릴리스 대상과 같아야 한다.
  - tracing이 꺼져 있어야 하고, 시작 시간이 900 s 이하여야 한다(:18-57).
- `scripts/release/overlay_equivalence_proof.sh`는 CPU에서 11개 경우를 증명한다.
- bundle은 `artifacts/image_overlay/` 아래에 있다(v1.3.0, v1.3.2-rc4..rc11, v1.3.5-rc1, rc3-rc6 등).

## 3. 요청 하나의 생애

<!-- FIGURE fig2 -->
```mermaid
sequenceDiagram
  participant Cl as Client
  participant API as API server
  participant EC as EngineCore (CPU)
  participant G as GPU
  Cl->>API: 1 POST /v1/completions (templated prompt, stream)
  API->>API: 2 tokenize (FE-TOK: 8 pieces, 4 workers)
  API->>EC: EngineCoreRequest (ZMQ)
  EC->>EC: 3 admission: S14 settle, EDF+S11/S13, S3 hold, cache-aware, I-13
  EC->>EC: 5-6 prefix-cache hit / host KV restore, KV+GDN pages (1088 tok)
  loop every engine step (prefill chunks, then decode steps of 1+k tokens)
    EC->>EC: 4 SLO plan_step (budget, order, kappa, banking, sprint)
    EC->>G: 7 EMB-SO gather → 8 GEMM → 9 attention x8 (SEG-FA2 / PthDecode / LL-DCE) → 10 GDN x24
    G->>G: 11 n-gram verify (k=1) → 12 sampling
    G-->>EC: update_from_output (StepModel.observe)
  end
  EC->>API: EngineCoreOutputs (ZMQ)
  API->>API: 13 output handler (API-FLUSH; OPEN-CHUNK in rc10) → 14 detokenize
  API->>Cl: 15 SSE chunks (TTFT at first non-empty text)
```
<!-- /FIGURE -->

**그림 2.** 요청 하나가 거치는 15단계. 열은 실행 위치(Client / API server / EngineCore CPU / GPU)이고, 색은 그림 1의 프로세스 색과 같다. 4, 7-12단계는 engine step마다 반복된다. 단계 번호는 `hx/clean-1212:docs/architecture/ARCHITECTURE.md` §4를 따른다.

| # | 단계 (프로세스) | 무엇을 하나 | HERMES 요소 / golden 값 | 정확성 |
|---|---|---|---|---|
| 1 | HTTP ingress (API) | `/v1/completions` stream 요청을 받는다. 서버는 chat template을 다시 적용하지 않는다 | `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`: client의 15 s idle timeout보다 길다(`server/engine_args.py:63-67`). 수정 전에는 60요청 중 1건이 ServerDisconnectedError로 실패했다(SXM4 `v105m8-official`) | 수치 영향 없음 |
| 2 | Tokenization (API) | 65,536자 이상인 prompt를 pre-token 경계에서 최대 8조각으로 나눠 한 번의 `encode_batch`로 처리한다. 동시 요청은 renderer 4개가 병렬로 처리한다 | FE-TOK `HERMES_FE_TOK=1`, `MIN_CHARS 65536`, `PIECES 8` (`fe_tok.py:fast_tokenize:135`) | IDS: `tokenizer(prompt)`와 같은 id. CPU에서 공식 prompt 60개, InfiniteBench 206개, fuzz 8,081개 모두 불일치 0 |
| 3 | Admission (EC) | 대기열에서 running으로 옮기고 KV/GDN block을 할당한다 | S14 settle → EDF(+S11/S13) → stock waiting loop[cache-aware reorder(window 64) → S3 hold → `allocate_slots`(I-13 credit)] (4장) | SCHED |
| 4 | SLO controller (EC, 매 step) | step의 토큰 예산, running 순서, kappa, banking, sprint, step cap을 정한다 | `slo_controller.py:schedule:1247`, `plan_step:1053` (4장) | SCHED |
| 5 | Prefix cache (EC) | full-attention KV block을 hash로 재사용한다. "align" 모드에서는 block 경계에서 GDN state를 checkpoint한다. host KV tier에서 복원도 한다 | S3가 junction을 step 끝으로 만들고, I-16이 hit page를 pin한다. `--kv-offloading-size 32` | DEV EXP-079: device에서 제공한 결과 = host에서 복원한 결과. cached prefix는 cold 재계산과 bit-identical이 아니다(chunk grid가 다름, DEV EXP-062) |
| 6 | KV/GDN 메모리 (EC) | int8_per_token_head KV(16.25 KiB/token)와 GDN state를 같은 pool에 둔다. page는 1088 토큰 | 5장 | GATED (KV 양자화) |
| 7 | 입력 embedding (EC→GPU) | embedding table은 pinned host에 있다. id를 비동기 D2H로 보내고, C++ host function이 row를 복사한 뒤 H2D로 올린다 | EMBED-CPU `copy` + EMB-SO (`host_embeddings.py:embed_input_ids:175`, `emb_so.py:Gatherer:88`) | BIT (byte copy) |
| 8 | Dense GEMM (GPU) | QKV, gate, o_proj, GDN in/out, MLP, lm_head가 모두 BF16 stock이다 | HERMES 패치 없음. `final_layer_rows.py`는 꺼져 있다 | stock |
| 9 | Full attention ×8 (GPU) | prefill row는 SEG-FA2로 처리한다(int8×scale을 16,384토큰 segment 단위로 BF16 dequant, FA2 varlen, LSE merge). decode row는 PthDecode split-KV, 2토큰 row는 multi-query, 섞인 row는 ragged pseudo-row로 처리한다. 마지막 층(31)은 prefill row 중 마지막 2개만 계산한다(LL-DCE) | I-14 `pth_seg_patch.py:forward:227`, `_split_forward:394` | ORDER (합산 순서만 다름). LL-DCE의 계산된 row는 BIT |
| 10 | GDN ×24 (GPU) | vLLM의 FLA chunk kernel(prefill)과 spec decode kernel을 쓴다 | GDN-BV8 설치됨. n-gram이 켜져 있으면 모든 decode row가 spec row가 되어 BV8 커널에 닿지 않는다[inferred] | BIT (BV8 자체) |
| 11 | Speculation (GPU) | 요청 자신의 prompt와 출력에서 n-gram을 찾아 1토큰을 제안하고 target이 검증한다 | golden n=2..4, k=1. **rc10 n=1..6, k=1**. controller는 decode row당 1+k=2토큰을 예산에 넣는다(`dec_budget:179`) | GATED (greedy 검증; batch 수치 차이) |
| 12 | Sampling (GPU) | stock sampler와 rejection sampler | LL-DCE는 prefill에서 마지막 row만 sample된다는 가정에 의존한다. prompt logprob 요청이 살아 있는 동안 LL-DCE는 멈춘다 | stock |
| 13 | Output processing (EC→API) | `EngineCoreOutputs` → ZMQ → `output_handler` | API-FLUSH: 어떤 요청의 첫 토큰을 실은 batch 앞에서 event loop에 3번 양보한다(`api_flush.py:needs_flush:29`). **rc10 OPEN-CHUNK**: 7토큰 미만이고 끝나지 않은 동안 RequestOutput을 만들지 않다가, 7-8토큰째(또는 finish 시점)에 모아서 첫 chunk로 보낸다 | IDS (토큰과 텍스트 변경 없음) |
| 14 | Detokenization (API) | vLLM `FastIncrementalDetokenizer`는 prompt 전체로 priming하므로 요청의 첫 step이 O(prompt)다. 120K 토큰에서 dev CPU 22-25 ms, pod 46-52 ms(`api_flush.py:6-11` 주석) | golden에는 패치 없음. DETOK-TAIL은 `cand/hx-detok-1212`에만 있다(9장) | stock |
| 15 | SSE streaming (API) | `completion_stream_generator`가 chunk를 만든다. client는 첫 비어 있지 않은 text에서 TTFT를 기록하고, TPOT = (done − first)/(n − 1)로 계산한다 | rows 14/15: prompt 변경 금지, 더미 토큰 금지 | — |

**rc10에서 달라지는 점**

- **OPEN-CHUNK** (`cand/hx-top8b-1212:src/hermes/engine/initial_chunk.py`):
  - API 프로세스의 `RequestState.make_request_output`만 감싼다. engine, scheduler, sampling, stop 처리는 그대로다(docstring :7-13).
  - n-gram k=1이면 한 engine step이 최대 2토큰을 더하므로, THRESHOLD=7이면 첫 chunk는 7개 또는 8개 토큰이다.
  - 근거: Q&A 2026-12-12 17:54 KST(discussion comment 20336450)가 "첫 N(예: 4-8)개 생성 토큰을 하나의 SSE chunk로 보내도 된다, TTFT는 그 chunk까지의 시간"이라고 답했다(compliance row 15a).
  - 목적은 문서에 없다[inferred]: client의 TPOT 정의상 첫 text 시각이 뒤로 가므로, 짧은 답의 "TPOT 추첨"(11장 위험)과 관련이 있다고 본다.
- **n-gram n=1..6**: 오프라인 replay(golden T8 run 출력, MODEL)에서 출력이 50토큰을 넘는 답의 forward 수가 6354에서 6074로 줄었다(−4.4%). k=1 기준 토큰/forward는 1.117에서 1.169, 제안 수락률은 11.8%에서 17.0%가 됐다(`results/recovery_1212/lookup-t8.json`, `lookup-longmatch-t8.json`의 policy "1" 행을 합산해 이 문서에서 다시 계산). 이 replay의 수락 765건은 q67 실측 accepted 765와 같다. A100 측정은 없다.

## 4. SLO controller 상세

### 4.1 한 번의 `schedule()` 호출

<!-- FIGURE fig3 -->
```mermaid
flowchart LR
  A["S14 settle check<br/>idle engine + cold head ≥ 32K tok"] -->|hold| E0["empty step (budget 0)"]
  A --> B["EDF reorder<br/>+ S11 Moore-Hodgson, S13 slack 0.03"]
  B --> P["plan_step: S8 kappa parity → S12 tau → allowance a_i<br/>→ I-12 sprint + S7/S10 guard → step cap 1.5 s<br/>→ I-19 banking / S7-A2 ready-first"]
  P --> S["I-17 sibling step"]
  S --> O["I-13 / I-18 overcommit pacing"]
  O --> V["stock vLLM schedule: running first;<br/>waiting: cache-aware → S3 hold → allocate_slots (I-13 credit)"]
  V --> U["I-16 unpin_due"]
  U --> G["GPU step"]
  G --> F["update_from_output → StepModel.observe"]
  F -. "observed step time" .-> P
```
<!-- /FIGURE -->

**그림 3.** golden의 `Scheduler.schedule` wrapper 체인(바깥 → 안)과 피드백. 실선은 한 호출 안의 실행 순서, 점선은 다음 step으로 넘어가는 제어 신호(측정된 step 시간)다. 출처는 `SLO_CONTROLLER_DECOMPOSITION.md` §1.1-1.2, `slo_controller.py:schedule:1247-1371`.

- **wrapper 순서**: `Scheduler.schedule`은 SLO wrapper(가장 바깥) → prefix_defer wrapper(stock 호출 후 `unpin_due`) → stock 순이다. `kv_cache_manager.allocate_slots`는 첫 `schedule()`에서 인스턴스 단위로 감싼다(`install_overcommit:919`).
- **async scheduling**: golden은 vLLM의 `AsyncScheduler`로 동작한다. batch queue가 2라서 step k+1의 `schedule()`이 step k의 `update_from_output()`보다 먼저 실행된다. 그래서 controller는 in-flight step을 identity로 맞춘다(`ARCHITECTURE.md` stage 4).
- **매 step 바꾸는 것**:
  - `max_num_scheduled_tokens`와 `long_prefill_token_threshold`. 이 호출에서만 바꾸고 `finally`에서 복원한다(:1355-1371).
  - running 순서: decode 먼저, prefill은 shortest-remaining 순.
  - waiting 순서: EDF/S11.
  - sibling skip(`next_decode_eligible_step`).
  - 빈 step: S14, I-18 idle wait.
- **오류 처리**: 부분마다 다르다.
  - `plan_step`, step shape, `update_from_output`에서 예외가 나면 `st.failed = True`가 되어 프로세스가 끝날 때까지 stock 스케줄링으로 돌아간다(:1291, :1311, :1378, :1415).
  - settle, EDF, sibling, overcommit pacing의 예외는 그 step에서만 무시한다(`ARCHITECTURE.md` §5).

### 4.2 핵심 수식 (S6 + S12 + S10)

출처는 `slo_controller.py:decode_allowance:1024-1052`, `ref_ratio:184-188`, 모듈 docstring :1-34다.

- 요청 i의 TPOT 목표: `tau_i = kappa × ref_ratio(c_i) × min(decode_ref(c_i), DEC_CAP_S)`
  - c_i: 요청 i의 문맥 길이(Mtok)
  - `ref_ratio(c) = clamp((REF_DEC0 + REF_DEC_CTX·c) / (OWN_CAL0 + OWN_CAL_CTX·c), 0.5, 1.5)`
    - 분자는 reference의 TPOT 선: 0.01186 + 0.01986·c s. uncapped BF16 cold baseline을 A100 80GB PCIe에서 2026-12-10에 측정했다(긴 답 10개, 잔차 ≤ 0.5%).
    - 분모는 같은 pod에서 측정한 우리 batch-1 decode step: 0.01344 + 0.0126·c (주석 :150-157).
  - `decode_ref`: 온라인으로 측정한 decode-only step의 하위 사분위. fit보다 커지지 않는다(S10, `StepModel.decode_ref:271`).
- 이번 step이 써도 되는 시간: `a_i = tau_i × max(n_i − 1, 1) − (t_start − f_i)`
  - n_i: in-flight step까지 포함한 출력 토큰 수
  - f_i: 첫 토큰 시각
  - 모든 step이 `min_i a_i`를 지키면, client가 계산하는 평균 TPOT `(t_last − t_first)/(n−1)`은 **어느 토큰에서 EOS가 와도** tau_i 이하로 유지된다(docstring :15-21).
- step 예산 = `dec_budget(decodes) + p_allow`
  - `dec_budget` = (1 + k) × decode row 수 = 2 × row 수 (golden k=1)
  - `p_allow` = 예측 step 시간이 min a_i에 들어가는 가장 큰 prefill chunk. attention 때문에 chunk 크기에 대해 2차식이다.
- step 시간 모델: step 모양(prefill 토큰 수, Σn(start + n/2), decode 수, decode 문맥)에 대한 온라인 ridge 회귀다(`StepModel:242`). window 400, refit은 8 step마다.

### 4.3 메커니즘별 설명, production 값, 생긴 이유

production 값은 `golden/v1.3.5:configs/production/submission.yaml`의 `hermes.env`에서 가져왔다. 증거 라벨은 `OPTIMIZATION_INVENTORY.md` §1과 같다.

| ID | 무엇 | production env (golden) | 생긴 이유 / 막은 실패 | 증거 |
|---|---|---|---|---|
| S6 | SLO controller 본체: 온라인 step 모델, 요청별 평균 TPOT 불변식, decode 우선, cold 문서 EDF(deadline = 도착 + 10 × 예측 단일 prefill) | `HERMES_SLO=1` (launcher가 export) | stock vLLM은 cold prefill chunk(8192토큰, 0.5-2 s)를 뒤에 들어온 짧은 요청보다 먼저 스케줄하므로 worst TPOT이 27-72×다 | MODEL `a100_sim.py`; DEV EXP-008 (TPOT ≤ kappa_eff); SXM4 EXP-057/058 v1.0.2 worst TPOT 143× → 9.0× (빌드 차이가 커서 A/B가 아님) |
| S7 | v1.3.0 실패 후의 여유 확보: ready-first(A2), 모든 step에 step cap(A3), sprint guard(A5) | `READY_FIRST=1`, `SPRINT_GUARD=1`, `TTFT_TARGET=4.0` (S8에서는 inert), `REF_STEP_RATIO=0.85` (S12가 켜져 있으면 inert) | 결함 D3(banking 뒤에서 ready follow-up 대기), D4(decode가 없으면 step 길이 무제한), D6(sprint가 다른 decode의 allowance를 보지 않음) | forensics §4, §6; DEV EXP-069 FUNCTIONAL |
| S7-A3 / S13 | step cap: 어떤 step도 T_MAX_S를 넘겨 계획하지 않는다. chunk는 한 page(1088) 아래로 자르지 않는다 | `TMAX_S=1.5` | D4. 1.0 s일 때 returning books에서 600 중 2-3건을 잃었다 | MODEL `results/sim/ctrl_sim/s13_slack_stepcap.txt` |
| S8 | margin parity: `kappa = clamp(예상 worst TTFT 비율, 3.0, 6.0)` | `KAPPA=3.0`, `KAPPA_MAX=6.0`, `KAPPA_PARITY=1` | D1: v1.3.0은 kappa 9.0-9.5를 **자기 step 기준**으로 적용해, pacing이 걸리면 reference TPOT의 10.0-11.7×가 됐다 | DEV EXP-070; MODEL ctrl_sim; rc11 이후 이미지에 포함 (A100, 단독 arm 없음) |
| S10 | 견고한 decode 기준(decode-only step의 하위 사분위). sprint guard가 다음 step도 센다 | `DEC_REF_Q=0.25`, `SPRINT_GUARD_NEXT=1` | 다음 chunk의 launch 비용이 decode-only step에 얹히는 바람에, 지속적인 prefill 아래에서 fit이 실제 step의 1.4-1.9×로 올라갔다 | MODEL `s10_s11_matrix.txt`; DEV EXP-066/067 |
| S11 | 과부하 순서(Moore-Hodgson): 아직 bound를 지킬 수 있는 가장 큰 집합을 deadline 순으로 먼저 처리한다. 모든 bound를 지킬 수 있으면 EDF와 같다. 900 s 기다린 문서는 뒤로 미루지 않는다 | `EDF_FACTOR=10`, `EDF_SHED=1` | 재사용 없는 과부하. 0.04/0.05/0.07 req/s에서 300 중 SLO 이내가 298/291/265, S11 없으면 283/265/172 | MODEL (submission.yaml 헤더). A100 22책 무재사용에서는 rc11과 v1.3.0 모두 22/22로 구분되지 않았다 |
| S12 | reference anchor: TPOT 목표 = kappa × 이 요청 문맥에서의 reference TPOT, TTFT deadline = 1.08 × 자기 cold prefill의 배수 | `REF_DEC0=0.01186`, `REF_DEC_CTX=0.01986`, `OWN_CAL0=0.01344`, `OWN_CAL_CTX=0.0126`, `REF_PF_RATIO=1.08` | Q&A 12-10: reference는 상한 없는 baseline을 요청마다 혼자 cold로 실행한 값이다 | MODEL burst 180/180 vs 162/180 |
| S13 | S11의 slack: (1 + slack) × bound를 넘을 때만 늦었다고 판정한다 | `SHED_SLACK=0.03` | slack 0이면 T2 burst가 600 중 588 (한 문서 = 6요청이 15-16×) | MODEL only |
| S14 | burst settle: idle engine의 head가 ≥ 32,768 uncached 토큰인 cold prefill이면, 0.3 s 동안 새 요청이 없을 때까지(최대 2.5 s) 빈 step을 낸다 | `SETTLE_QUIET_S=0.3`, `SETTLE_MAX_S=2.5`, `SETTLE_MIN_TOKENS=32768` | rc6 T2: 첫 번째로 보인 요청(book 5, 144.7K 토큰)이 나머지가 tokenize되기 전에 idle engine에서 시작했고, EDF는 시작된 prefill을 재정렬하지 않으므로 book 147이 8.27×가 됐다 (AGENTS.md 12-11 18:40) | MODEL T2 worst 9.08-9.56× → 7.26-7.57×; A100 rc9 hold 0.445 s 후 "quiet"로 풀림(60 중 4건만 보인 상태), worst TTFT 8.294× |
| I-12 | whole-answer sprint: max_tokens ≤ 128인 요청은 128토큰 또는 2.5 s까지 단독으로 decode한다 | `SPRINT=128`, `SPRINT_T=2.5` | `w03-next-i18-1`의 짧은 답 TPOT 12× | A100 N10 |
| I-13 | overcommit admission: 지금 남은 block에 더해, 끝나는 decode가 반환할 block까지 믿고 문서를 받는다. prefill은 남은 block에 맞춰 pace한다 | `OVERCOMMIT=1` (`OC_RESERVE` 2 기본값) | whole-ISL admission이 너무 보수적이었다 | A100 N10 단독 arm: off 0.2477 vs on 0.2531 |
| I-16 | junction pin: hold가 풀린 요청이 스케줄될 때까지 hit page를 참조로 붙잡는다(pool의 15%, 30 s 상한) | `HERMES_PREFIX_PIN=1` | v1.2.2의 18.65× sibling stall | A100 N10 (I-17과 함께) |
| I-17 | sibling reserve / sibling step | `SIB_RESERVE=1` | 위와 같음 | A100 N10: worst TPOT 12.05× → 4.99× |
| I-18 | decode가 없을 때도 남은 block에 맞춰 prefill을 pace한다(자기 preemption 없음) | `OC_PACE_IDLE=1` | v1.2.2: 재계산 토큰 171,058 | A100 N10: I-18이 있는 모든 arm에서 재계산 0 |
| I-19 | full-chunk banking: allowance가 full chunk의 90%를 덮을 때까지 decode-only step을 돌고, 그다음 full step을 한 번 낸다 | `BANK=1` (`BANK_FRAC` 0.9, `BANK_MAX_STEPS` 32 기본값) | mixed step의 고정비 | A100 N10 단독 A/B: mixed step 713 → 152, makespan 259.2 → 236.3 s |
| S3 | prefix-family hold: owner가 공유 prefix를 아직 prefill 중이면 새 요청을 기다리게 하고, owner의 chunk를 junction에서 끊어 GDN state를 남긴다 | `HERMES_PREFIX_DEFER=1` (min 2 blocks, max hold 600 s) | hybrid 모델은 hit 끝에 GDN state가 필요하다. 없으면 host fetch나 전체 재prefill이 된다 | DEV EXP-002/003: prefill 510,209 → 152,257 토큰 |

**golden에서 꺼진 것**: S5 ready reserve(S6에 흡수됨), S9 late binding(`DEFER_S=0`), I-15 KV-pressure kappa("worse, discarded", 12-09), EASY backfill, `KAPPA_EMERG`, `REF_ABS`. 출처는 `OPTIMIZATION_INVENTORY.md` §1, §8.

## 5. 메모리 아키텍처

<!-- FIGURE fig4 -->
```
GPU memory, golden T8 start-up (A100 80GB PCIe, own peak 22.764 GiB)            24 GiB cap |
|drv 0.749|ctx 0.52|========== weights 15.08 ==========|nt 0.14|act 1.10|g 0.17|== KV+GDN 4.61 ==|? 0.39|   1.236 free
0         1         ...                                                  ...          22.37  22.76      24.0
```
<!-- /FIGURE -->

**그림 4.** golden이 시작했을 때 GPU 메모리 구성. 출처는 `cand/hx-top8b-1212:profiling/memory/memory_ledger.csv`이며, 원 자료는 `results/a100pod/20261211-rc9-holdout/release-no-reuse/server.log`이고 MEASURED (A100-80GB-PCIe)다. "unattributed"(ASCII 판의 "?")는 귀속되지 않은 0.39 GiB(MODEL: 측정 peak − 귀속 합)다. 빨간 선이 24 GiB 상한, 점선이 내부 gate 23.5 GiB다.

| 구성요소 | GiB | 위치 | 출처 |
|---|---:|---|---|
| driver reserved (NVML total − CUDA total) | 0.749 | GPU, 24 GiB 상한에 포함 | ledger; T8 server.log:3 `driver_reserved_GiB` 0.749 |
| CUDA context + 이전부터 있던 사용량 | 0.52 | GPU | ledger |
| weight (decoder + lm_head, embedding 제외) | 15.08 | GPU | "Model loading took 15.08 GiB" |
| embedding table 248,320 × 4096 BF16 | 1.89 | **pinned host** (GPU 0) | ledger; `host_embeddings.py:load_weights:141-158` |
| non-torch (로드 후) | 0.14 | GPU | ledger |
| transient activation 유지분 (pth_seg / SEG-FA2 scratch 포함) | 1.10 | GPU | "1.1 GiB kept for transient activations" |
| CUDA graph pool (sizes 1-64) | 0.17 | GPU | "Graph capturing … took 0.17 GiB" |
| KV + GDN state pool | 4.61 | GPU | "Extended KV cache to 273 blocks (4.61 GiB)" |
| 귀속 합 / 측정 own peak | 22.37 / 22.764 | | ledger (MODEL 합 / MEASURED peak) |
| 상한까지 남은 공간 | 1.236 | | ledger (MODEL: 24 − 22.764) |
| host KV tier | 32 | **pinned host**, private tensor | `memory_patches.py:_patch_hostkv_private:81`, server.log:4 |
| EMB-SO staging (4 slot × 8192 × 4096 BF16) | 0.25 (필요하면 두 배로) | pinned host | `ARCHITECTURE.md` §3.5 [computed] |

**KV 형식과 page**

- `int8_per_token_head`: int8 값에 토큰·KV head마다 fp32 scale 하나를 붙인다.
  - 토큰당 8층 × 2(K, V) × 4 head × 256 × 1 B = 16,384 B, 여기에 scale 8 × 2 × 4 × 4 B = 256 B → **16,640 B = 16.25 KiB/token** [computed, `budget.py`]. 주석 `pth_seg_patch.py:5`와 일치한다.
  - BF16 KV(32 KiB/token)의 정확히 절반에 가깝다.
- 이 형식을 고른 이유(SXM4 측정): FP8 per-tensor KV는 경계선에 있는 객관식 답을 뒤집었다. int8 per-token-head는 유지했다(W03 평균 1.002, 최소 0.95. `pth_seg_patch.py:3-7` 주석, `OPTIMIZATION_INVENTORY.md` I-14 행).
- **hybrid page**: vLLM은 attention page가 mamba page 이상이 되도록 attention block을 **1088 토큰**으로 정한다. mamba page는 **4.64% padding**해서 두 page 크기를 같게 맞춘다(같은 server.log:122-123은 prewarm child, :246-247은 실제 서버). 이 1088토큰 page가 S7 step cap의 하한(`TMAX_FLOOR=1088`)이 되고, S3 junction의 단위가 된다.
- **GDN state**: 요청당 24층 × 32 head × 128 × 128 × fp32 = 48.0 MiB recurrent + 1.125 MiB conv = **49.1 MiB** [computed, `budget.py:gdn_state_bytes`]. KV와 같은 pool의 Mamba group에 들어간다.
- `max_num_seqs: 16`과 graph size ≤ 64는 speculation을 쓸 때 262K KV가 들어가도록 고른 값이다. 64 seqs에서는 3.95 / 4.32 GiB라 들어가지 않았다(`OPTIMIZATION_INVENTORY.md` SPEC-NGRAM 행, `break_local_optimum.md`).

**pool 크기는 이렇게 정해진다** (golden T8 run, `results/a100pod/20261212-prefill-micro/base-nr-trace/server.log`)

1. launcher가 budget 21.55 GiB에서 util 0.271을 정한다. vLLM에 요청되는 양은 0.271 × 79.25 = 21.48 GiB다(:3, :263).
2. profile 단계: 21.48 − 15.22(weight + non-torch) − 0.75(activation peak) = **5.51 GiB** "Available KV cache memory"(:249). 같은 줄의 "0.17 GiB for CUDAGraph"와 "Current kv cache memory in use is 5.51 GiB"는 :263에 있다.
3. warm-up 뒤 extensible KV cache: "1.1 GiB kept for transient activations … 273 KV cache blocks (4.6 GiB) fit within the requested 21.48 GiB"(:265). 이어서 "GPU KV cache size: **286,261 tokens**, Maximum concurrency for 262,144 tokens per request: **1.09x**"(:266)와 "Extended KV cache to 273 blocks (4.61 GiB)"(:270)가 나온다.
4. 따라서 실제 pool은 **273 block = 4.61 GiB = 286,261 토큰**이다. 262,144토큰 요청 하나의 1.09배이고, 긴 요청 두 개가 겨우 들어간다(PC §4).

> **출처 불일치 1**: 작업 지시는 "KV pool 5.51 GiB = 286,261 tokens"라고 적었다. 로그에서 5.51 GiB는 profile 시점의 "Available KV cache memory"(:249)다. 286,261 토큰은 warm-up 후 273 block = 4.61 GiB(:266, :270)에 해당한다. 이 문서는 후자를 pool 크기로 쓴다. `bubble_inventory.md` §2는 이전 run(rc11 trace)의 pool을 290,799 토큰으로 적는다.

**host 쪽**

- embedding table: CPU에서 lookup을 할 수 있는 것은 Q&A 12-10 item 5가 허가했기 때문이다.
- host KV tier: vLLM native `OffloadingConnector`에 HERMES 패치를 더해 `/dev/shm` mmap 대신 private pinned tensor를 쓴다(docker 기본 shm은 64 MiB).
- 재사용 없는 T8에서는 GPU→CPU로 46.8 GB가 저장되고, CPU→GPU 복원은 0이었다(`results/a100pod/20261212-dec-ab/ledger.tsv`, `golden-t8-kv` 줄).
- returning books(rc11)에서는 host tier가 prompt 토큰 7.190M 중 4.652M을 제공했고, 79.5 GB를 3.3 s에 복원했다(MEASURED, `OPTIMIZATION_INVENTORY.md` HOST-KV 행).

**24 GiB 상한은 계획일 뿐 강제되지 않는다**

- `gpu_memory_utilization`은 vLLM 자신의 accounting만 묶는다. DEVICE-CAP guard(`memory_patches.py:_patch_device_cap_torch_limit:29`)는 golden에서 꺼져 있다.
- 과거 SXM4 run에서 device-used가 24.18 GiB까지 간 기록이 있다(EXP-060).
- golden은 margin 1.7 GiB에 의존한다. A100 rc9 run의 own peak는 ≤ 22.764 GiB였다.
- RunPod host가 잠깐 더하는 외부 메모리(foreign blip)는 0.41 GiB다(PC §4: own peak 22.76 GiB + provider blip 0.41 GiB를 24 GiB 아래로 유지).

## 6. 커널과 패치 목록 (정확성)

정확성 등급은 `OPTIMIZATION_INVENTORY.md`의 정의를 따른다.

- **BIT**: 비트 동일, 테스트로 확인
- **IDS**: 같은 토큰 id / 텍스트
- **SCHED**: 스케줄링만 바뀜
- **ORDER**: 같은 값, 다른 합산 순서
- **GATED**: 수치가 바뀌어 정확도 gate가 판정

### 6.1 golden에 들어 있는 것

| 커널 / 패치 | 코드 (golden) | 쓰이는 때 | 정확성 | 테스트 / 확인 |
|---|---|---|---|---|
| SEG-FA2 prefill (gather-dequant → FA2 varlen → LSE merge, short chunk KV packing 2048) | `kernels/seg_fa2.py:SegFA2:144`, `gather_dequant:69`, `_merge_kernel:97` | I-14 prefill row | ORDER. packing은 LSE로 정확. merge kernel의 warp race(A100에서 비결정적)는 `tl.debug_barrier()`로 고쳤다(`seg_fa2.py:118`, commit 8f2e6e4, golden 포함) | `tests/correctness/test_pth_seg.py`, `test_seg_fa2_pack.py`, `test_kernel_warm.py`. 시작 시 stock `unified_attention`과 rel-L2 < 0.02 대조 |
| PthDecode split-KV decode | `kernels/pth_decode.py:_pth_decode_split:23`, merge `:229`, `PthDecode:258` (splits = [8, 256] 범위의 2의 거듭제곱 중 SM 수 기준 8 wave가 되는 가장 작은 값) | `max_query_len == 1` (full graph 포함) | ORDER (scale을 score/확률에 접어 넣음, LSE merge) | `test_pth_decode.py` (CUDA graph replay 포함). SXM4: stock decode 24 ms vs 16 ms (FP8, 100K+, 주석 `pth_decode.py:4-6`) |
| PthDecode.mq (multi-query) | `_pth_decode_split_mq:138` | 모든 row가 정확히 2토큰(n-gram 검증) | ORDER | DEV EXP-081 (3토큰 비용이 1토큰의 0.98-1.07×); A100 한 층 micro 1.06-1.11× |
| ragged decode (pseudo-row) | `pth_seg_patch.py:_ragged_decode:353`, `ragged_rows:78`, `spec_pseudo_rows:66` | 1/2토큰 row가 섞인 step (capture 밖) | ORDER | `tests/unit/test_ragged_rows.py`, `test_spec_pseudo_rows.py`. failure 10(spec row의 잘못된 길이)의 보호 장치 |
| LL-DCE (I-14 경로) | `pth_seg_patch.py:457-462`, `last_layer_dce.py` | 마지막 층(31)의 prefill row 중 마지막 2개만 계산. 나머지는 0으로 채운다 | BIT (계산되는 row, FA2 경로 ≥ 2 row). prompt logprob 요청이 있으면 멈춘다 | `test_last_layer_dce.py`는 SEG-FA2/FlashInfer 경로만 검사한다. **I-14 row cut을 직접 검사하는 테스트는 없다**(`OPTIMIZATION_INVENTORY.md`) |
| kernel warm-up | `engine/kernel_warm.py:run:101` | 시작 시. GDN norm 변형, SEG-FA2 4가지 chunk 길이, PthDecode n = 1..64 형태를 컴파일하고 대조 | 수치 영향 없음 | `test_kernel_warm.py`. rc9: 7 run에서 runtime compile 0 |
| GDN-BV8 | `engine/gdn_bv8.py:install:46` (vLLM PR #68576 backport) | SM80 + fp32 state의 packed non-spec decode | BIT | `test_gdn_bv8.py` DEV 6/6. **n-gram을 쓰면 kernel에 닿지 않음**[inferred, vLLM 0.34 소스: speculative config가 있으면 모든 decode row가 spec row] |
| EMB-SO | `engine/emb_so.py:Gatherer:88`, `csrc/emb_gather.cpp` | 매 step 입력 embedding | BIT (byte copy) | `test_emb_so.py` DEV 21/21. 12-10 A100 28 run에서는 **비활성**(pip install에 csrc가 빠짐). rc9 run에서는 활성 41/41 |
| FE-TOK | `engine/fe_tok.py` | 65,536자 이상 prompt | IDS | CPU 불일치 0 (row 13f). dev CPU에서 `encode_batch` 8조각 22.8 ms vs `tokenizer()` 105 ms |
| API-FLUSH | `engine/api_flush.py` | 첫 토큰을 실은 batch | IDS | `tests/unit/test_api_flush.py`. **A100 7 run에서 0회 발동** (CPU harness에서만 효과 증명) |
| int8_per_token_head KV 쓰기 | vLLM stock `do_kv_cache_update` (HERMES 패치 없음) | 모든 step | GATED (양자화, row 5) | 정확도 gate |
| n-gram speculation | vLLM `NgramGPUSpeculator` | decode | GATED (greedy 검증; batch 수치) | A100 진단: 짧은 출력 10/10 같음, 요약 하나 990 → 1,056 토큰. DEV EXP-077 16/19 같음 |

### 6.2 rc10이 더하는 것

| 패치 | 코드 | 정확성 | 테스트 |
|---|---|---|---|
| OPEN-CHUNK | `cand/hx-top8b-1212:src/hermes/engine/initial_chunk.py` | IDS (모든 토큰과 텍스트가 정확히 한 번, finish는 즉시 flush) | `tests/correctness/test_opening_chunk.py` (실제 vLLM `RequestState`, CPU). `feature_check.py`에 `initial_chunk: installed` 정규식 추가. **A100 NOT MEASURED** |
| n-gram n=1..6 | config만 | GATED | 오프라인 replay MODEL만 |

### 6.3 릴리스에 없는 커널 연구 (모두 기본값 off. 결과는 9.3절)

HX-PV2, KSQ, PPG, lazy rescale(prefill attention), CONV / page-scalar / tiled merge(decode attention), GDN-TRIL, fused gate_up+SiLU, K3(KV eviction), KVX(CPU exact attention), SPA(sparse prefill, GRAY), MTP-W(RULE_UNCERTAIN), `final_layer_rows`, GDN FlashInfer SM80.

## 7. Compliance 매핑

- 출처: 최신 matrix인 `cand/hx-top8b-1212:docs/compliance_matrix.md`. trunk의 8776f5a 수정과 row 15a가 반영돼 있다.
- 열 설명: "golden" / "rc10"은 production config에서 켜져 있는지 여부다.

| 기능 | Row | 상태 | golden | rc10 |
|---|---|---|---|---|
| BF16 weight 그대로 / 양자화·가지치기 금지 | 1 / 2 | REQUIRED / PROHIBITED | 준수 | 준수 |
| 별도 draft 모델 | 3 | PROHIBITED | 없음 | 없음 |
| native MTP head | 4 | ALLOWED* | off | off |
| n-gram / prompt lookup | 4b | ALLOWED* | **on** (k=1, n 2-4) | **on** (k=1, n 1-6) |
| MTP-W (window draft + draft vocab 98,304) | 4c | **RULE_UNCERTAIN** | off (코드 있음) | off |
| KV 양자화 (int8_per_token_head) | 5 | ALLOWED* | on | on |
| K3 KV eviction / KVX | 5a / 5b | ALLOWED* / ALLOWED | off | off |
| prefix caching (GDN checkpoint 포함) | 6 | ALLOWED | on | on |
| KV / state CPU offload (host KV tier) | 7 | ALLOWED | on (32 GiB 계획) | on |
| embedding CPU offload (copy) + EMB-SO | 8, 13g | ALLOWED | on | on |
| zero-copy UVA | 9 | UNCLEAR | off (dev 전용) | off |
| UVM / managed memory | 10 | PROHIBITED | 없음 | 없음 |
| peak ≤ 24 GiB | 11 | REQUIRED | margin 1.7 GiB | 같음 |
| chunked prefill / admission | 12 | ALLOWED | on | on |
| I-16, I-17, I-18, I-19, sprint | 12a | ALLOWED | on | on |
| S7 | 12b | ALLOWED | on | on |
| S8 / S9 | 12c | ALLOWED | S8 on, S9 off | 같음 |
| S10 / S11 | 12d | ALLOWED | on | on |
| S12 | 12e | ALLOWED | on | on |
| S13 | 12f | ALLOWED | on | on |
| DETOK-TAIL | 12g (row는 `cand/hx-detok-1212`에만 있음) | ALLOWED* | off | off |
| S14 burst settle | 12h (12-12 추가) | ALLOWED | on | on |
| API-FLUSH | 12i (12-12 추가) | ALLOWED | on | on |
| custom kernel 일반 | 13 | ALLOWED* | — | — |
| SEG-FA2 FP8 backend | 13a | ALLOWED* | backend off (커널은 I-14가 사용) | 같음 |
| SPA sparse prefill | 13b, 23 | UNCLEAR (GRAY) / 공식 후보 제외 | off (guard) | off |
| LL-DCE | 13c | ALLOWED | on (I-14 경로) | on |
| I-14 커널 | 13d | ALLOWED* | on | on |
| JIT prewarm | 13e | ALLOWED | on (profile) | on |
| FE-TOK | 13f | ALLOWED | on | on |
| GDN-BV8 | 13h | ALLOWED | on (설치; kernel 미도달[inferred]) | 같음 |
| prompt / max_tokens 변경 | 14 | PROHIBITED | 없음 | 없음 |
| 더미 토큰 / 가짜 timing | 15 | PROHIBITED | 없음 | 없음 |
| OPEN-CHUNK | 15a | ALLOWED (Q&A 12-12) | **없음** | **on** (7토큰) |
| 응답 캐시, 이미지 안 KV, 다중 GPU, 재시도로 숨기기, 이미지 안 모델·자격증명, 평가 데이터로 튜닝 | 16-20 | PROHIBITED | 없음 | 없음 |
| 관측 도구 (step trace, profiler) | 21 | ALLOWED (진단) | off | off |
| calibration 파일 | 22 | ALLOWED | 없음 (scale은 런타임 계산) | 없음 |
| SLO reference = uncapped cold baseline | 24 | REQUIRED | 모든 gate에서 사용 | 같음 |

> **출처 불일치 2**: 메인 repo(`research/hx-final-1211`)의 `docs/compliance_matrix.md` row 4b는 아직 prompt lookup을 "**off in production**"이라고 적고 있다. golden은 n-gram을 켠다. trunk와 top8b가 12-12에 고쳤다. 메인 repo에는 row 12h, 12i, 15a가 없다. trunk의 row 12i는 "DETOK-TAIL (row 12g, candidate rc3)"을 참조하는데, row 12g는 `cand/hx-detok-1212`에만 있다. 전용 row가 없는 기능도 있다: HTTP keep-alive, kernel warm-up, cache-aware admission, expandable segments(`OPTIMIZATION_INVENTORY.md` §6 item 2).

## 8. 검증과 릴리스 도구 체인

### 8.1 Reference와 workload

- **SLO reference (row 24)**
  - 정의: `configs/baseline/ref_bf16_uncapped_cold.yaml`. prefix cache off, `memory_cap_gib: null`, util 0.9. `ref_bf16_uncapped.yaml`(BF16/BF16 KV)을 상속한다.
  - 실행: `benchmarks/official/single_run.py`가 공식 client 코드를 수정 없이 재사용해 60요청을 하나씩 보낸다. 같은 pod에서 돌린다.
  - `slo_eval.py`는 reference 네 종류를 구분한다(:15-20). R1 BF16 cold만 공식에 가까운 기준이고, R2 BF16 warm, R3 자기 cold, R4 자기 warm은 진단용이다.
- **workload**: `benchmarks/stress/loadgen.py:SCENARIOS` (:60-123). 공식 `sample_workloads.generate()`를 수정 없이 쓴다.
  - **T2** `t2-burst`: 공개 샘플 60요청을 t=0에 한꺼번에 보낸다. 재사용이 있을 때의 용량을 본다.
  - **T5** `t5-interleave`: 책 단위 round-robin, Poisson 0.1.
  - **T8** `t8-overload`: held-out 책 22권, 각자 다른 71-209K토큰 문서, Poisson 0.1 req/s. 재사용 없이 용량 이상의 부하를 건다(:114).
  - **T10** `t10-holdout`: 54요청.
  - **mixed**: 책별 도착.
- **6-run 릴리스 suite**: `scripts/runpod/q42_hx_final.sh`와 `final_run_gate.py:SUITE`(:100-107). release-official(cold start + 공개 샘플) → 같은 pod cold reference → burst → holdout → returning → burst-repeat → no-reuse 순이다.

### 8.2 두 단계 gate

| 항목 | 공식 기준 (`gates.py:OFFICIAL`, :25) | 내부 기준 (`gates.py:INTERNAL`, :29) |
|---|---|---|
| 평균 정확도 비율 | ≥ 0.95 | ≥ 0.98 |
| 요청별 최소 비율 | ≥ 0.60 | ≥ 0.80 |
| TTFT / TPOT 배수 (요청마다) | ≤ 10× | ≤ 7× |
| GPU peak | ≤ 24 GiB | ≤ 23.5 GiB |
| 오류 | 0 | 0 |

`final_run_gate.py`가 run마다 확인하는 항목(:45-60):

- reference 동일성: 같은 A100 host, 같은 model revision, prefix cache off, 같은 요청 집합
- artifact
- cold start
- features
- errors
- accuracy (공식 / 내부)
- SLO (공식 10× / 내부 7×)
- **sensitivity 0.8×**: reference가 0.8배 빨라도 모든 요청이 통과해야 한다. 사실상 8× 기준이다
- memory (공식 / 내부)
- **runtime_triton_jit**: ready 시점과 끝의 Triton cache 항목 수가 같아야 한다

gates.py의 판정 규칙:

- TPOT가 1토큰 이하이면 검사하지 않는다.
- 검사하지 못한 요청이 있으면 결과는 UNKNOWN이고 PASS가 되지 않는다(:97-109).

> **출처 불일치 3**: `gates.py` 주석은 내부 SLO를 "5-7x"라 하는데 코드 값은 7.0이다(:26-29). 메모리 판정에 쓰는 peak도 두 도구가 다르다. `gates.py`는 baseline을 뺀 peak(`peak_used_GiB`)를 쓰고, `final_run_gate.py`는 raw device peak(`peak_device_used_GiB`)를 쓴다.

### 8.3 feature check, artifact check, image 검사

- **`benchmarks/evaluation/feature_check.py`**: server.log의 마지막 `[hermes] features {json}` 줄과 각 기능의 활성화/실패/저하 정규식을 대조한다(:31-104).
  - SLO 하위 값은 controller가 출력하는 `slo: installed (...)`와 1e-9 이내로 맞아야 한다.
  - 하나라도 ACTIVE가 아니면 **MISMATCH**이고, 그 run은 그 config의 측정이 아니다.
  - 이 규칙의 계기: 12-10 A100 28 run 전부에서 EMB-SO가 꺼져 있었다.
- **`artifact_check.py`**: 2.3절을 보라.
- **`scripts/validate_image.sh`**: 9가지 검사다. 하나라도 FAIL이면 exit 1이다.
  1. history_secrets
  2. fs_no_model_data
  3. plugin_entry_point
  4. plugin_matches_source (sha256)
  5. nonroot_imports (uid 12345, cap-drop ALL)
  6. offline_startup (`--network none`, `/model` ro, `/v1/models` 확인 + 1토큰 stream)
  7. clean_startup_log
  8. memory_plan_logged
  9. restart

### 8.4 release check와 제출 규칙

**`scripts/release_check.sh`** (스스로 push하지 않는다):

1. pytest(unit, compliance)
2. clean git, 이미지 revision label = HEAD
3. validate_image
4. 성능 gate: `FINAL_SUITE_DIR`(final_run_gate suite), 또는 A100 결과에 대해 feature_check `--strict` + artifact_check + gates.py를 공식과 내부 두 기준으로 실행해 모두 VALID여야 한다. `DEV_CONFIG`면 BLOCKED다.

최종 줄은 둘 중 하나다:

- "RELEASE-CHECK PASS (still requires explicit user approval before any push)"
- "NOT PASSED"

**GHCR 제출 규칙** (AGENTS.md "Hard prohibitions"):

- `ghcr.io/fusiontwo/fusiontwo1ssai`에 새 tag를 push하는 것이 곧 공식 제출이다. 하루 1회, KST 자정에 초기화되고, 실패한 제출도 횟수에 들어간다.
- push는 `make release-check` PASS **그리고** 그 tag에 대한 사용자의 명시적 승인이 있을 때만 한다.
- 주최측 workflow `.github/workflows/aisc-submission.yml`:
  - registry package의 published/updated 이벤트에서 tag 이름으로 GitHub release를 만든다.
  - `latest`, `aisc-registration`, 이미 있는 release는 건너뛴다. 따라서 같은 tag를 다시 push해도 재제출되지 않는다.
- 같은 workflow의 `link` job은 push / workflow_dispatch 이벤트에서 돌며 placeholder `:aisc-registration`을 push한다(`.github/workflows/aisc-submission.yml:36-56`). 이것은 제출이 아니다.
- push 후에는 `scripts/release/verify_pushed_identity.sh`로 index digest, amd64 manifest, config, layer를 bundle과 대조한다(v1.3.5: 23/23 PASS).

### 8.5 pod 운영 도구

- **AGENTS.md "Shared A100 operating rule"**: 계획, 코드 작성, 분석 중에는 A100을 끈다. 승인된 측정 창에서만 켜고, 끝나면 즉시 해제하고 API로 종료를 확인한다.
- **스크립트** (`scripts/runpod/`):
  - `pod_chain.sh`: 대기열 실행. bare 이름을 해석하도록 고쳤다.
  - `pod_deadman.sh`: dev host에서 마감 시각에 종료한다.
  - `pod_selfterm.sh`: pod 안에서 스스로 종료한다.
  - `pod_watch.sh`: 60 s마다 확인하고, done / hard cap / SSH 10분 실패 시 종료한다.
  - `lib_ledger.sh`: TSV ledger. OK / FAIL / INCOMPLETE / MISMATCH / REUSED로 기록한다.
- **결과 보존**: 12-12 재부팅 때 `/tmp`의 q65/q66 원자료가 사라졌다. 그래서 결과는 repo의 `results/`로 당긴다(RP 머리말).

### 8.6 CPU 회귀 테스트와 failure registry (branch `hx/trunk-1212`, rc10에 포함)

- `docs/slo_defense/FAILURE_REGISTRY.md`에는 실패 12건이 기록돼 있다. 각 실패에 대해 증상, 원인, 보호 장치, 회귀 테스트가 있다.
- `tests/regression/*`는 실제 controller를 ctrl_sim으로 돌리거나, vLLM 0.34 API 경로를 모사하는 asyncio harness를 쓴다.
- strict xfail은 golden이 막지 못하는 패턴을 뜻한다. 해당 항목: 4 S14 early quiet release, 1 coalescing lottery, 2 tail 안의 새 stream, 6 returning documents preemption.
- `release_check.sh`는 아직 `tests/regression`을 실행하지 않는다(registry :34-35).

| # | 실패 | 보호 장치 |
|---|---|---|
| 1 | 짧은 출력의 stop-token forward (첫 text 뒤에 한 forward) | n-gram k=1 + `dec_budget` |
| 2 | API detokenizer head-of-line blocking (43.67× / 51.0×) | API-FLUSH + sprint |
| 3 | burst 첫 요청 독점 (8.27×) | S14 |
| 4 | S14가 일찍 "quiet"로 풀림 (8.29×) | 없음 (xfail) |
| 5 | prefix producer 지연 (book 147) | S3, I-16, I-17, ready-first |
| 6 | KV overcommit preemption (재계산 171K 토큰) | I-18 |
| 7 | 재사용 없는 지속 과부하 (v1.3.0 57%) | S11/S13 |
| 8 | prefill-decode 간섭 (D1/D4/D6) | S8, S12, S7 step cap + guard, S10 |
| 9 | 서빙 중 커널 컴파일 | JIT prewarm + kernel warm + `runtime_triton_jit` 검출 |
| 10 | 거부된 draft 뒤 spec row 길이 오류 | `spec_pseudo_rows` / `ragged_rows` (device 길이) |
| 11 | token 경로의 CPU/GPU sync (copy-event 7-8 ms) | n-gram + EMB-SO guard |
| 12 | image/config 불일치 (D7, D8, pod_chain bare name) | feature_check, entrypoint HOME, artifact_check |

### 8.7 기타 모델과 감사 도구 (MODEL / 감사, 측정 아님)

- `benchmarks/sim/ctrl_sim.py`: 실제 `slo_controller.install()`과 `prefix_defer.install()`을 vLLM 0.34 scheduler 모델(7 × 1,088토큰 chunk, depth-2 pipeline, 12-10 PCIe 측정 비용) 안에서 돌린다.
- `hx/eval-1212`의 `official_like` 층(rc10에 merge됨): 우리 client 지표를 수정하지 않은 공식 client와 대조한다. `docs/evaluation/evaluator_audit.md`는 gate와 공식 해석의 차이 C1-C16을 정리했고, gate 수정 6건을 반영했다.

## 9. 성능 그림

### 9.1 golden T8의 critical path

<!-- FIGURE fig5 -->
```
golden T8 (22 cold docs, 2,756,743 prompt tok), A100 80GB PCIe 300 W, client makespan 438.4 s
Dense GEMM (prefill)            ████████████████████████████████████████████████  ~169
Full attention (prefill)        █████████████████████████████████████            ~131
Other prefill kernels + idle    ██████████                                       ~36.3
Decode-only, KV-paced           █████████████                                     45.8
Decode-only, policy (banking)   ██████                                            19.8
Decode-only, nothing waiting    ███                                                9.2
Before first send (workload)    ███████                                           26.5
Engine idle                     ▏                                                  0.3
```
<!-- /FIGURE -->

**그림 5.** golden T8 run의 시간 분해(초). MEASURED (A100-80GB-PCIe, 300 W).

- 원 자료: q67 trace `results/a100pod/20261212-prefill-micro/base-nr-trace/critical_path/critical_path.md`와 PC §3, §9.
- prefill 세 항목은 prefill을 실은 step(336.3 s) 안을 kernel family 단위로 나눈 근사값이다(PC §9). "Other prefill"은 336.3 − 169 − 131로 계산한 값[computed]이다. GDN chunk chain ~15 s, memory-bound kernel ~11 s, chunk 안 idle 3-6 s가 들어간다.
- decode-only 세 항목의 합은 74.8 s다. 여기에 prefill 336.3 s와 idle 0.3 s를 더하면 engine span 411.3 s가 된다.
- 첫 전송 전 26.5 s는 workload의 첫 Poisson 도착이며 engine 시간이 아니다.

| 부분 | 초 | 무엇에 달렸나 | 근거 |
|---|---:|---|---|
| Dense GEMM | ~169 | prompt 토큰 수 × 300 W 아래 FLOP당 에너지. 이미 clock 제한 peak의 88-92%다(cuBLAS 220-223 TF/s @ 1.09-1.11 GHz) | PC §1. 6종 GEMM을 FLOP 모델로 172.8 s, shape별 최선 backend로 172.3 s(−0.5 s) |
| Full attention | ~131 | 문맥에 대한 2차항. FA2 hd256이 clock 제한 peak의 68%(187 TF/s @ 1239 MHz)이고, shared memory와 tensor core가 함께 한계다 | PC §2. stock TTFT ≈ 7.99 s × (n/100K) + 4.99 s × (n/100K)². 2차항은 100K prompt에서 38%, 200K에서 56%(bubble_inventory §2) |
| 기타 prefill | ~36.3 | GDN chunk kernel, act_and_mul, norm, chunk 안 launch 간격 | PC §9 |
| Decode-only, KV-paced | 45.8 | pool이 긴 요청 2개분이다. 남은 5 block(5,440토큰)은 실행 중인 요약의 성장 예약이라 7-block chunk를 시작할 수 없다 | PC §9.1, `results/recovery_1212/pressure.json` (2,949 step, 31.49 s가 정확히 free 5 page) |
| Decode-only, policy | 19.8 | TPOT pace에 필요한 토큰. 요청당 chunk 하나에 실을 수 있는 토큰은 하나뿐이다 | PC §8.3 (줄일 수 있는 bubble이 아니다) |
| Decode-only, 대기 없음 | 9.2 | 마지막 요약이 혼자 decode하는 꼬리 | |
| decode step 하나 | 14.5 ms (1 row) | weight GEMV 10.3 ms(15.86 GB @ ~1,540 GB/s) + decode attention 2.70 + GDN 0.46 + 기타 0.6 | PC §3 profile |

**숫자로 읽는 결론** (PC 요약):

- prefill이 engine 시간의 ~82%다.
- GEMM은 300 W 상한에 묶인 power-bound라 schedule로는 줄일 수 없다.
- mixed batching은 이미 가능한 모든 chunk(219/219)에 decode row를 태우고 있다.
- 평균 1.27 row는 구조적인 값이다. 요약 8개가 직렬 cold prefill 사이에 흩어져 있고, pool에 긴 요청이 2개만 들어간다.

### 9.2 상한(ceiling) 모델 (MODEL)

| 모델 | 기존 커널 + 최선 스케줄 | 새 구조 (정확) | 출처 |
|---|---:|---:|---|
| PC §6 joint model (A100 80GB PCIe 300 W) | engine span ~384 s → T8 **~0.0536 QPS** | ~342 s → **~0.060** (MTP 포함 ~0.062, RULE_UNCERTAIN) | PC §6 |
| PERFORMANCE_CEILING (finite / capacity / SLO-constrained) | 0.0545 / 0.0555 / **0.0411** (40GB 투영 0.0528 / 0.0539 / 0.0398) | best rates 0.0614 / 0.0631 / 0.0509 | `cand/hx-top8b-1212:docs/performance/PERFORMANCE_CEILING.md:60` |

- PC는 0.08 QPS가 이 카드에서 정확한 계산으로는 도달할 수 없다고 본다. engine 시간 248.5 s가 필요한데 GEMM + attention FLOP만으로 300 W에서 ≥ 272 s가 걸린다.
- 평가 카드(250 W)는 더 power-bound다(NOT MEASURED on 40GB).
- 두 모델은 가정이 다르다. 숫자를 섞어 쓰면 안 된다.

### 9.3 시도한 것과 결과

| 시도 | 결과 | 라벨 / 출처 |
|---|---|---|
| MTP-W (k=2, window 2,176, draft vocab 98,304) | T2 0.2844 vs 0.2497 (makespan 240.26 → 210.99 s, rc11 base). T8 0.0532 vs golden 0.0509 (+4.5%), 단 **accuracy_internal FAIL**, internal 7× FAIL | MEASURED. `docs/research/hx_1211/final_1211.md`, RP:20. RULE_UNCERTAIN(row 4c)이라 parked |
| pool +0.5 GiB (rc2, margin 1.2) | T8 0.0491 vs 0.0509 (−3.5%). 공개 샘플 slo_official **FAIL**. own peak 23.341 GiB | MEASURED (RECOVERED, 원자료 유실), RP. **기각** |
| decode attention CONV + page-scalar | micro 1.21× (bit-identical, SM80 18/18). E2E는 측정하지 않았다 | MEASURED micro, PC §8.2 |
| CONV + tiled merge (rc4-dec) | T8 0.0504 vs golden 0.0507. decode 1-row step 14.5 → 13.7 ms. 출력 길이가 +4% / +10% 달라져 판정할 수 없다 | MEASURED, PC §10 |
| kappa floor 4.5 | 0.0503. 기각 | MEASURED, PC §10 |
| cand/v136-rc6 (golden + CONV + page-scalar) | 공개 샘플 0.1082. T8(rc6x) 0.0509, 내부 7× FAIL | MEASURED. 공개 샘플 gate 기록은 출처 불일치 4를 보라 |
| HX-PV2 (prefill attention) | bit-identical이지만 **8-10% 느림** (×0.902-0.924). T8 attention 모델 120.6 → 130.9 s | MEASURED micro, PC:384-392 |
| KSQ | 정확, **~0%** (−0.12 / +0.12 / −0.14%). 예측(−2 ~ −5%)이 반증됐다 | MEASURED micro, PC:642-658 |
| PPG | 정확. turn order +2.2-3.4% 느림, free-running ±1% | MEASURED micro, PC:696-704 |
| lazy rescale | ~−1% (q77 −1.43 / −1.16 / −1.20%, q78 −0.80 / −0.50 / −1.01%). subnormal V에서 bit-identical 아님 | MEASURED micro |
| 결론 (attention) | 300 W 상한에서 시간은 에너지를 따른다. 일을 재배치하는 설계는 효과가 없고, 바이트와 명령을 줄이는 것만 효과가 있다 | PC:706-734 |
| GDN-TRIL | 37/37 bit-identical, solve_tril 1.26×, T8 약 0.4 s. 채택하지 않음 | MEASURED micro |
| fused gate_up + SiLU | 정확하지만 9.61 vs 7.39 ms로 느림. 기각(dev에서는 이겼으니 잘못된 proxy였다) | MEASURED, PC §1 |
| GEMM backend 교체 / TunableOp | 최선 backend가 −0.5 s. TunableOp은 steady state에서 이득이 사라짐 | MEASURED, PC §1 |
| FlashInfer / cuDNN attention | 모든 의미 있는 shape에서 FA2가 가장 빠르다 | MEASURED, PC §2 |
| 두 stream 동시 실행 (prefill + decode) | ≤ −2.5 ~ −5.4 s (power-bound) | MEASURED micro, PC §5 |
| DETOK-TAIL | 첫 detokenizer step 17.5 → 0.004 ms, stream pair 15,828개 차이 0 | CPU only. A100 NOT MEASURED |
| n-gram n=1..6 (rc10) | 긴 답 forward −4.4% | MODEL (오프라인 replay) |
| decode pairing | −5.6 s 추정 철회. SLO-safe 방식으로는 ~0-2 s | MODEL, PC §8.4 |
| 예전에 기각된 것 | two-stream prefill+decode (bubble_inventory 표기 −8.5%), final-row elimination + shared KV (231.8 → 244.8 s), 전체 prompt native MTP (prefill 154 → 169 s), 4,096토큰 chunk cap (0.2385 vs 0.2510), BF16 KV (pool 부족), tile-local INT8 attention, segment 크기 4K-32K | MEASURED, bubble_inventory §3 |

> **출처 불일치 4**: cand/v136-rc6 공개 샘플 gate는 ledger에 FAIL(이유 없음)로 남아 있다(`results/a100pod/20261212-v136-rc6/ledger.tsv:14-15`). 반면 `release-official/final_gate.json`은 13개 검사 모두 PASS다. 커밋 5204bb3은 gate 도구가 `--requests-csv`에서 충돌했고 host에서 다시 돌린 gate가 통과했다고 설명한다. **출처 불일치 5**: MTP-W T8 결과의 날짜를 PC:187은 "A100 12-11"로, RP:10은 q65 12-12 02:02로 적는다. `bubble_inventory.md`는 MTP-W가 "rc9 base에서 측정되지 않았다"고 적는데, q65 이전에 쓰인 문서다. **출처 불일치 6**: HX-PV2의 느려진 폭이 측정마다 다르다. q72 bench는 8-10%, probe는 +4.6-9.6%, q76은 +7.2% (ms) / +9.8% (cycles)다. PC:422-424는 q72를 더 믿을 만하다고 본다.

## 10. 히스토리 타임라인

<!-- FIGURE fig6 -->
```
12-04  v1.0.0  placeholder (busybox) submitted 01:57                       [no result on record]
12-05  v1.0.2  S6 + S3 + cache-aware admission + host KV tier (00:00:30)    [no result on record]
12-06  v1.0.3  + SEG-FA2 + EDF + K3 + LL-DCE (22:59:50)                     [fails to start on SM80, found 12-08]
12-08  v1.0.4  + SEG-FA2 KV packing (20:39:45)                              [same start failure]
12-09  v1.2.2  I-14 int8 KV + pth_seg + split-KV decode + JIT prewarm + LL-DCE + I-13 (22:55)  [no result on record]
12-10  v1.3.0  + FE-TOK, EMB-SO, GDN-BV8, I-16..I-19, sprint (11:24)        [FAILED: 0.0383 req/s, ~57% within SLO]
12-11  v1.3.5  rc9 = S7..S14 + n-gram k=1 + kernel warm + LSE fix + API-FLUSH (23:16)  [PASSED: 0.045 req/s, rank 10]
12-12  rc10    golden + OPEN-CHUNK + n-gram n=1..6 (candidate)              [A100 80GB: T8 0.0518]
```
<!-- /FIGURE -->

**그림 6.** GHCR에 push된 tag(공식 제출)와 오늘의 후보.

- 출처: AGENTS.md "Decisions so far", `RELEASE_REGISTRY.json`, `docs/competition_rules.md` "Submission".
- 굵은 빨간 글씨는 공식 실패, 굵은 검은 글씨는 공식 통과, 점선은 후보(미측정)다.

| 날짜 (KST) | 버전 / 사건 | 바뀐 것 | 결과 |
|---|---|---|---|
| 12-04 | base 결정 | `vllm/vllm-openai:v0.34.0`, branch `dev/hermes`, SGLang은 두 번째 baseline | — |
| 12-04 01:57 | v1.0.0 | busybox placeholder (그날 쿼터 사용) | — |
| 12-04 | v1.0.1 | 승인됐지만 push하지 않음 (v1.0.2로 대체) | — |
| 12-05 00:00:30 | **v1.0.2** | HERMES v2: S6 metric-exact SLO controller, S3, cache-aware admission, host KV tier (32 GiB) | 기록된 공식 결과 없음 (registry) |
| 12-06 22:59:50 | **v1.0.3** | + SEG-FA2 + EDF + K3 + LL-DCE | 이후 A100에서 확인: SM80 Triton에 e4m3가 없어 **상한 아래에서 시작하지 못함** (12-08 발견, a0c6928에서 수정) |
| 12-08 | HERMES v5 (연구) | SPA (GRAY, dev 전용), hard-scenario suite | SPA 요약 drift (EXP-047 비율 0.26) → 릴리스 제외 |
| 12-08 20:39:45 | **v1.0.4** | + SEG-FA2 KV packing | 같은 시작 실패 |
| 12-09 07:15 | v1.2.1 (production, 미제출) | I-14 int8_per_token_head + pth_seg + aligned split-KV decode + JIT prewarm | SXM4 공식 샘플 cold-gate VALID 0.1082, W03 0.2473 |
| 12-09 22:55 | **v1.2.2** | v1.2.1 + I-14 경로 LL-DCE + overcommit admission (I-13) | SXM4 W03 0.2768 VALID. 기록된 공식 결과 없음 |
| 12-10 11:24 | **v1.3.0** | + FE-TOK, EMB-SO, GDN-BV8, renderer 4, I-16, I-17, I-18, I-19, sprint, margin 1.7 | **FAILED** 0.0383 req/s, SLO 이내 ~57%, 0 오류, 정확도 PASS. 원인은 미확정, 결함 D1-D8 확인 |
| 12-10 오후 | S7 → S8-S11 | margin 확보, parity, 견고한 decode 기준, 과부하 순서 | MODEL 중심 |
| 12-10 21:30 | Q&A 12-10 | reference = uncapped cold baseline. MTP, prompt lookup, embedding offload, calibration 허용 | S12 reference anchor |
| 12-11 | rc11 → rc5 → rc6 → rc7 → rc9 | S13. LSE race 수정 + kernel warm (rc5). n-gram k=1 (rc6, 짧은 답 stop-token forward). S14 settle (rc7). API-FLUSH (rc9) | A100 80GB PCIe: rc9 7 run 모두 공식 기준 통과 |
| 12-11 23:16 | **v1.3.5 = rc9** | 위 전부 (35de7ca) | **PASSED 0.045 req/s**, 팀 최고, 10위 |
| 12-12 | 분석·연구 | bubble inventory, T8 critical path, attention 커널 연구, pool 후보 기각, MTP-W 보류, DETOK-TAIL, failure registry 12건 + CPU 회귀 테스트, 감사 층 | 9장 |
| 12-12 18:24 | rc10 commit | golden + OPEN-CHUNK (Q&A 12-12 17:54) + n-gram n=1..6 | A100 검증 18:38– (12장) |

## 11. 열린 위험과 남은 여지

**rc10 고유의 위험**

1. **[갱신 19:45] 측정.** A100 80GB proxy에서 T8, public sample이 공식 기준을 통과했다(12.2). OPEN-CHUNK의 TTFT 비용은 public에서 최대 +0.21 s였다(12.4). 40GB 카드 측정은 없다.
2. **API-FLUSH와의 상호작용.** API-FLUSH는 "첫 토큰을 실은 batch"를 보고 판단하는데, OPEN-CHUNK는 첫 RequestOutput 생성을 늦춘다. 두 패치가 어떻게 상호작용하는지는 분석되지 않았다(NOT VERIFIED).
3. **n=1..6의 정확도.** 검증 형태(k=1)는 같지만 제안 토큰이 달라진다. 출력이 batch 수치에 따라 달라질 수 있으므로 정확도 gate가 판정해야 한다.

**golden의 알려진 문제** (`RELEASE_REGISTRY.json` known_issues + failure registry xfail)

4. **API-FLUSH**는 A100 7 run에서 한 번도 발동하지 않았다. 효과는 CPU harness에서만 증명됐다.
5. **S14**는 0.445 s 만에 "quiet"로 풀렸다(60 중 4건만 보인 상태). burst TTFT는 6.6-8.3×이고, 보호 장치가 없다(xfail).
6. **짧은 답의 TPOT는 coalescing에 좌우된다.** 같은 pod 기준 worst 7.0×, 지금까지 관측된 가장 빠른 reference 기준으로는 60 중 1-2건이 11-20×다.
7. **측정 공백.** T5는 rc9에서 측정되지 않았다. A100 40GB(250 W)에서는 한 번도 측정되지 않았다. 내부 7× / 0.8× gate는 깨끗하게 통과하지 못했다.

**시스템 수준 위험**

8. **24 GiB 상한은 계획이지 강제가 아니다**(DEVICE-CAP off). 남은 공간은 1.236 GiB(MODEL)이고, pod host의 foreign blip은 0.41 GiB다(PC §4).
9. **controller 자기 비활성화.** controller가 `st.failed`로 꺼지면, overcommit admission은 계속 켜진 채 pacing만 꺼진다. 이때 vLLM은 preemption으로 pool 부족을 해결한다[inferred, `ARCHITECTURE.md` stage 3].
10. **prewarm.** prewarm timeout 900 s는 readiness 창과 같다. prewarm의 return code는 확인하지 않는다(`prewarm.py:71`).
11. **공식 시나리오는 비공개다.** 0.045는 우리 재사용 없는 용량의 ~0.85배이고, "평가 host가 우리 pod보다 ~15% 느리다"는 가정과 맞는다. 이는 가설이며 확인되지 않았다(bubble_inventory:17-19).

**남은 여지** (라벨 유지)

- **이미 만든 정확한 항목**: 약 3.2 s(0.8%)다. 모든 항목을 합하면 ~12-19 s(3-5%)로 T8 0.0502 → 0.052-0.053이 된다(MODEL, PC:286-287).
- **attention**: 새 SM80 hd256 kernel로 ≤ 18 s(MODEL, 여러 날 필요, 합산 순서가 바뀜). 300 W 아래에서 overlap형 설계는 효과가 없었다(KSQ, PPG MEASURED).
- **KV-paced 45.8 s**: 성장 예약을 빌렸다가 되돌리는 Track B는 ≤ ~5 s다(MODEL, 만들지 않음). pool을 늘리는 것은 측정에서 기각됐다.
- **MTP-W**: T8 +4.5%(MEASURED)지만 RULE_UNCERTAIN이고 내부 정확도 gate에 걸렸다. 주최측 답이나 사용자 결정이 필요하다.
- **sparse attention**: 2차항의 38-56%를 없앨 수 있지만 허가되지 않았다(row 13b, 23).

## 12. rc10 A100 검증과 12-12 저녁 판정 (갱신 19:45 KST)

> **요약.** rc10은 A100(80GB PCIe proxy)에서 T8과 public sample의 공식 기준(10×, 정확도, 메모리, 오류 0)을 통과했다. T8 0.0518 QPS(golden 같은 pod 0.0511). 내부 7× TTFT는 T8에서 6건 실패하며, golden에도 있던 실패다(v1.3.5 T8 최대 7.81×, rc10 7.62×). public(19:35)과 T2 shuffled(19:41)는 내부 gate까지 전부 통과했다. 같은 pod A/B에서 rc10은 T8 makespan 5.9 s(1.4%) 짧고, 7× 초과 6건은 golden과 같은 요청이며 rc10에서 모두 낮다. pod 19:52:57 종료(API 404). 저녁에 검토한 구조적 후보는 모두 오늘 NO-GO다(12.7).

### 12.1 후보와 검증 환경

| 항목 | 값 | 라벨 |
|---|---|---|
| 이미지 | `hermes:v1.3.6-rc10-chunk` = `sha256:e35420036d05…`, label 4b9f511 (`cand/hx-top8b-1212`) | MEASURED |
| 변경 | golden 35de7ca 런타임 + OPEN-CHUNK (`initial_chunk.py`, 7토큰) + n-gram n=1..6 (k=1); kernel, scheduler, launcher는 같다 | SOURCE |
| GPU | RunPod A100 80GB PCIe (300 W, ~1.94 TB/s) = proxy; 공식 A100 40GB PCIe (250 W, ~1.56 TB/s), 40GB 실측 없음 | MEASURED / NOT MEASURED |
| 기준값 | 같은 pod, uncapped BF16 cold single-run | MEASURED |
| release run | trace 끔, 큐 `q79_hx_rc10_val.sh` (val/rc10-1212 3e23ea1) | MEASURED |
| dev release check | tests PASS, git clean @4b9f511, image = HEAD, validate-image 9/9, gates BLOCKED (DEV_CONFIG); `tests/regression` 133 passed, 18 xfailed | MEASURED (dev) |

### 12.2 gate 결과 (A100 80GB proxy)

| run | 요청 | 오류 | QPS | worst TTFT | worst TPOT | 정확도 mean / min | raw peak | 공식 10× | 내부 7× | 0.8× |
|---|---|---|---|---|---|---|---|---|---|---|
| T8 cold start | 22/22 | 0 | 0.0518 | 7.62× (en_sum_next/14/0) | 5.69× (en_sum/39/0) | 1.0032 / 0.9155 | 22.764 GiB | VALID | FAIL (TTFT 6건 7.11–7.62×) | 22/22 |
| public sample | 60/60 | 0 | 0.1082 | 3.26× | 1.17× | 1.0034 / 0.9418 | 22.705 GiB | VALID | VALID (전체 gate PASS) | 60/60 (0.5×도 60/60) |
| T2 shuffled | 60/60 | 0 | 0.2641 | 6.63× | 3.40× | 1.0023 / 0.8348 | 22.783 GiB | VALID | VALID (전체 gate PASS) | 60/60 (0.6× 48/60) |
| golden v1.3.5 T8 (같은 pod) | 22/22 | 0 | 0.0511 | 7.78× | 5.64× | 1.0049 / 0.9126 | 22.705 GiB | VALID | FAIL (TTFT 6건 7.27–7.78×) | 22/22 |

T8: artifact OK, 실행 중 compile 0, feature 전부 ACTIVE, startup 313 s.

### 12.3 같은 pod A/B: golden 대 rc10 (T8, 19:52)

| 지표 | golden v1.3.5 | rc10 | 차이 |
|---|---|---|---|
| makespan | 430.3 s | 424.4 s | **−5.9 s (−1.4%)** |
| QPS | 0.0511 | 0.0518 | +1.4% |
| 출력 토큰 | 7,024 | 6,935 | −1.3% |
| 출력 step 수 | 4,857 | 4,516 | −7.0% |
| decode 행 forward | 6,246 | 5,907 | −5.4% |
| forward당 확정 토큰 | 1.125 | 1.174 | +4.4% |
| draft 수락률 | 12.5% | 17.4% | +40% |
| worst TTFT / TPOT | 7.78× / 5.64× | 7.62× / 5.69× | |
| 7× 초과 TTFT | 6건 (7.27–7.78×) | 같은 6건 (7.11–7.62×) | 6건 모두 rc10이 낮다 |
| 0.8× / 0.7× | 22/22 / 16/22 | 22/22 / 16/22 | |
| 정확도 mean / min | 1.0049 / 0.9126 | 1.0032 / 0.9155 | |
| raw device peak | 22.705 GiB | 22.764 GiB | 둘 다 foreign blip 1회 |

MEASURED, 같은 pod, 같은 cold 기준값; rc10 먼저, golden 마지막. 7× 실패는 golden에 이미 있는 것이다. public / T2 shuffled는 rc9(다른 pod) 대비 decode forward −4.0% / makespan −5.5%(출력 −2.9%): 가속률로 쓰지 않는다.

### 12.4 OPEN-CHUNK의 효과 (연산 가속 아님)

- 짧은 답(4–6토큰) TPOT: public worst 7.55× → 1.05×(다른 pod 기준값), T8 0.17–0.36×.
- TTFT: public 중앙값 −0.04 s, 최대 +0.21 s (en_sum_next/43/2), 짧은 답 +0.05–0.1 s; 같은 pod 기준 worst TTFT 3.26×, TPOT 1.17×.
- API-FLUSH와의 관계: 소스로 확인, 충돌 없음(API-FLUSH는 엔진 출력의 첫 토큰에서 양보, OPEN-CHUNK는 그 뒤 RequestOutput 생성만 보류).

### 12.5 감사에서 나온 사실

- **GDN-BV8은 실행되지 않는다**: speculator가 있으면 draft 없는 decode 행도 spec 경로로 가고(vLLM `mamba_hybrid.py`), BV8이 고치는 packed decode kernel은 spec이 없을 때만 불린다. feature_check는 설치 로그로 ACTIVE라고 쓴다. 측정 수치는 그대로다.
- release check의 tests 단계는 `tests/regression`을 돌리지 않는다(캠페인 뒤 도구에서 수정).
- KV pool: 5.51 GiB는 profiling 값, 최종 4.61 GiB = 273 block = 286,261 tokens.
- GDN 그룹(3개)마다 요청당 k개의 spec state block 예약(`mamba/abstract.py`); ReplaySSM은 Mamba2 전용.

### 12.6 7×를 넘은 6개 요청의 TTFT 분해 (golden traced T8, 단위 초)

| 요청 | client TTFT | API·토큰화 | 대기: 다른 요청 prefill | 대기: KV 부족 decode-only | 대기: 정책 decode-only | 자기 prefill | 자기 KV 대기 | 7×까지 필요 (rc10) |
|---|---|---|---|---|---|---|---|---|
| en_sum_next/14/0 | 292.6 | 0.14 | 202.8 | 23.1 | 20.3 | 30.7 | 15.5 | 23.2 |
| en_sum_blank/52/0 | 275.6 | 0.13 | 197.1 | 35.6 | 14.0 | 28.5 | 0 | 19.3 |
| en_sum_next/29/0 | 251.4 | 0.13 | 174.0 | 35.6 | 13.8 | 27.7 | 0 | 3.9 |
| en_sum/28/0 | 239.8 | 0.12 | 181.9 | 23.3 | 9.0 | 25.2 | 0 | 12.9 |
| en_sum_next/43/0 | 231.3 | 0.11 | 163.5 | 15.4 | 19.9 | 24.5 | 7.7 | 18.5 |
| en_sum/112/0 | 118.1 | 0.11 | 87.3 | 7.8 | 9.6 | 13.2 | 0 | 4.1 |

### 12.7 저녁에 검토한 후보와 판정

| 후보 | 회수 가능 비용 | 판정 | 근거 |
|---|---|---|---|
| lookup n=1..6 (k=1) | forward −4.0..−4.6% (MEASURED) | rc10에 포함 | 같은 검증 형태 |
| OPEN-CHUNK | QPS 0, 짧은 답 TPOT 안정 | rc10에 포함 | Q&A 20336450 |
| Marconi식 hybrid checkpoint | T2 ≤1.6%, T8 0 | NO | 재계산 = 정확한 LCP 최소치 + 블록 정렬 33.5K |
| Hydragen / cascade | T2 1–2 s, T8 0 | NO | int8용 새 kernel |
| 후보 순위 (freq / backoff / online) | 요약 forward −2.2..−2.7% → ~1.9 s | NO | 5 s 미달, CPU proposer 비용 |
| 확신 시 k≤4 | −3.2..−3.5% → ~2.6 s | NO | 요청당 page 6개 추가(k=3), 길이 섞이면 stock kernel |
| KV 여유분 축소 | ≤2.8% | NO | 사용자 지시, 재검증 |
| K8V4 | +33% tokens → ≤30.1 s (6.9%) | 오늘 NO | 비대칭 layout, block 1408, 정확도; 4–6일 |
| KVX | — | NO | FP8/FlashInfer 전용, CPU 13.7–28.5 ms/token |
| SEG-HOST | ≤32.4 s (7.5%), H2D 45 GB | 오늘 NO | block manager 변경 8–12일 |
| Stream-K / dispatch | ~0.02 s | NO | cuBLAS가 최선 |
| Mirage식 fusion | 2–3 s | NO | kernel 개발 시간 |
| CONV + page-scalar | 0.0504 vs 0.0507 | NO | 이득 없음 |

### 12.8 KV 용량이 주는 것 (MODEL 상한, golden trace)

| 추가 page | GiB | makespan 절감 | 6개 TTFT 절감 |
|---|---|---|---|
| +30 | 0.51 | ≤22.3 s (5.1%) | 15.2–22.3 s |
| +60 | 1.01 | ≤29.6 s (6.8%) | 20.0–29.6 s |
| +89 (K8V4 상당) | 1.50 | ≤30.1 s (6.9%) | 20.5–30.1 s |

### 12.9 장기 연구 주제

- **Dynamic Memory Partitioning**: activation, attention KV, GDN state의 수명 차이로 유효 KV 용량 확대.
- **Stage-aware heterogeneous KV residency**: prefill KV는 host 사본에서 stream, decode KV는 GPU.

기록: `docs/research/hx_1212/sota_triage_1212.md`, `results/analysis/20261212-lookup-oracle/` (val/rc10-1212).

## 부록 A. 출처 간 불일치 목록

| # | 내용 | 출처 A | 출처 B |
|---|---|---|---|
| 1 | KV pool 크기 | 작업 지시 "5.51 GiB = 286,261 tokens" | server.log:249 (profile 5.51 GiB) vs :266/:270 (273 blocks 4.61 GiB = 286,261 tokens). 이전 run은 290,799 tokens (bubble_inventory) |
| 2 | prompt lookup 상태 | 메인 repo compliance row 4b "off in production" | golden config (ngram on). trunk/top8b에서 수정됨 |
| 3 | 내부 SLO / memory gate | `gates.py` 주석 "5-7x" | 코드 7.0. baseline을 뺀 peak (gates.py) vs raw peak (final_run_gate.py) |
| 4 | rc6-exact 공개 샘플 gate | ledger FAIL | final_gate.json PASS (gate 도구 충돌, 커밋 5204bb3) |
| 5 | MTP-W T8 날짜 / 상태 | PC:187 "12-11" | RP:10 q65 12-12 02:02. bubble_inventory "not measured on rc9 base" |
| 6 | HX-PV2 느려진 폭 | q72 8-10% | probe +4.6-9.6%, q76 +7.2% (ms) / +9.8% (cycles) |
| 7 | lazy rescale | q77 −1.43 / −1.16 / −1.20% | q78 −0.80 / −0.50 / −1.01% |
| 8 | reference / 자기 cold prefill 비율 | submission.yaml 헤더 "1.08-1.12× (PCIe), 1.03-1.14× (SXM4)" | `slo_controller.py:158-159` "1.12-1.22 on the PCIe pod". golden은 1.08 사용 |
| 9 | host KV tier 크기 | `RELEASE_REGISTRY.json` v1.3.5 "host KV tier 5 GiB" | config `host_kv_gib: 32`, pod server.log:4 size 32 GiB. 평가 host에서의 실제 값은 NOT VERIFIED |
| 10 | T8 golden QPS | 0.0499 (12-11 client) / 0.0531 (첫 전송부터) | 0.0502 (q67), 0.0507 (q70), 0.0509 (q65). pod 간 편차 ~4% |
| 11 | production config 헤더 | "v1.3.2 CANDIDATE, NOT MEASURED, not submitted", step cap 1.0 s | 실제로는 golden v1.3.5, 제출되어 통과. 값은 1.5 s (`OPTIMIZATION_INVENTORY.md` §6 item 7) |
| 12 | decode 경로 설명 | `pth_seg_patch.py:503` 로그와 `vllm_plugin.py` docstring "decode rows stock kernel" | golden `HERMES_PTH_DEC=1` → split-KV kernel |
| 13 | "online agreement checks" | submission.yaml `HERMES_PTH_SEG_CHECKS` 주석 | `HERMES_KERNEL_WARM=1`이 시작 시 검사를 마치므로 요청 안에서는 돌지 않음 |
| 14 | GDN-BV8 활성 | `feature_check.py`가 "installed"를 활성으로 셈 | n-gram에서는 kernel에 닿지 않음 [inferred] |
| 15 | ceiling 모델 | PC §6: 0.0536 / 0.060 | PERFORMANCE_CEILING: 0.0545 / 0.0555 / 0.0411 (가정이 다른 MODEL) |

## 부록 B. 이 문서가 확인하지 못한 것 (NOT VERIFIED)

- rc10 이미지 digest `sha256:e3542003…`: 작업 지시에 있는 값이며 registry나 로그에서 확인하지 않았다.
- rc10의 A100 결과: 다른 worktree에서 검증 중이며 이 문서는 읽지 않았다.
- 평가 host에서의 host KV tier 크기와 driver reserved 값.
- OPEN-CHUNK의 목적: 문서에 적힌 근거는 Q&A뿐이다. TPOT 관련성은 [inferred]다.
- 그림 1의 GPU 메모리 수치는 80GB pod에서 측정했다. 40GB 카드의 util 0.551에서 같은 pool이 나오는지는 확인하지 않았다.

---
그림 규칙 점검 (`~/.research/paper-figure-rules.md`, 번호는 그 파일의 절-항목):

- **적용**:
  - 1-01 / 11-03: SVG 안 텍스트를 Times New Roman 계열로 지정했다. 같은 위계는 같은 크기(제목 12.5, 상자 11-12, 범례 11.5)다.
  - 1-02, 2-03, 2-04, 11-01, 11-02: 텍스트는 검은색, 윤곽선은 검은색 0.8 pt(1.07 px)다. 빨간색은 실패와 상한에만 썼다.
  - 2-05, 6-47, 11-10..12: 화살표 모양을 하나로 통일했다. 데이터는 실선, 제어(argv/env, 다음 step으로 가는 step 시간)는 점선이다.
  - 3-08, 3-10, 3-11: 한 팔레트를 썼다. API server는 파랑, EngineCore는 주황, GPU는 초록, host는 보라, launcher는 청록이고, 그림 1-3에서 같다. 그림 5의 prefill 막대는 GPU 초록 계열이다.
  - 3-12: 같은 계열은 한 색상의 농담으로 나눴다(prefill 3단계, decode-only 3단계).
  - 3-13, 11-06: 빗금은 흰색이다.
  - 3-14, 11-07: 실패는 빨간 굵은 글씨다(v1.3.0 FAILED, SM80 시작 실패).
  - 3-15, 11-08: 24 GiB 상한은 빨간 기준선이다.
  - 5-27 ~ 5-29, 11-09: 막대그래프는 tick, 단위가 있는 축 제목, 네 변이 닫힌 플롯 테두리, 얇은 막대를 갖췄다.
  - 5-35, 12-09: 그림 안의 수치는 원 자료와 대조했다(출처는 캡션과 본문 표에 있다).
  - 6-49: 조건부 구성요소(rc10 전용, inert, fresh cache일 때만)는 점선 윤곽선이다.
  - 6-51, 12-10: 프로세스와 패치 위치는 코드에서 확인한 구현과 맞췄다.
  - 7-52: 타임라인은 실제 시각에 비례해 배치했다.
  - 8-64, 12-11, 12-12: 캡션은 짧게 썼고, 모든 그림은 본문에서 순서대로 참조된다.
  - 12-13: 1280 px 창에서 렌더링하고 글자가 겹치지 않는지 검수했다.
- **적용하지 못함 / 해당 없음**:
  - 1-01 / 12-02의 폰트: 이 기계에 Times New Roman이 설치돼 있지 않다. 렌더링 검수는 metric 호환 폰트인 Liberation Serif로 했다. 사용자 PC에 TNR이 있으면 그것으로 표시된다.
  - 3-16 팔레트 후보 비교: 하지 않았다.
  - 12-01 "피규어 파일당 그래프 하나": SVG가 HTML 안에 있어서 부분 적용에 그쳤다. 같은 SVG를 `img_1212/fig1.svg` … `fig6.svg`에 따로 두었다.
  - Markdown 판의 Mermaid/ASCII 도식: 폰트와 색 규칙을 적용할 수 없다.
  - 3-09 baseline 색, 4-18 / 8-62 / 11-14 subfigure 번호: subfigure와 baseline 비교 그래프가 없어서 해당 없다.

적용한 규칙: 1-01(폰트 지정; TNR 미설치로 Liberation Serif 렌더), 1-02, 2-03..05, 3-08, 3-10..15, 5-27..29, 5-35, 6-47, 6-49, 6-51, 7-52, 8-64, 11-01..04, 11-06..12, 12-02..07, 12-09..13 / 적용하지 못한 규칙: TNR 실제 렌더(미설치), 3-16 팔레트 후보 비교, 12-01 파일당 단일 그림(인라인 SVG; img_1212/에 사본), Markdown 도식의 폰트·색 규칙, subfigure 규칙(해당 없음).
