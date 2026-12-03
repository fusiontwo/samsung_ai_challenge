# Samsung AI System Challenge 26/27

대회 안내 · 규칙 · 제출 가이드: **<https://aisystemchallenge.github.io/>**

참가팀이 제출한 **서빙 Docker 이미지**를 서버로 띄우고, 사무국이 **클라이언트로 접속**해
throughput · latency · accuracy를 재는 평가 예제입니다.

```
참가팀 이미지 ─▶ 서버 127.0.0.1:${PORT}  (GPU 1장, 인터넷 차단)
                      ▲            │
  client/bench.py ────┘            └─ 토큰 스트림 ─▶ 채점 · 지표 ─▶ results/
```

## 파일

| 파일 | 내용 |
|---|---|
| **`client/bench.py`** | **클라이언트 예제** — 문제 생성 · 서버 연결 · 요청 전송 · 채점 · 지표 |
| **`client/sample_workloads.py`** | **샘플 워크로드** — 문제를 만드는 `generate()`와 채점 함수 `score()` |

## 클라이언트 → 서버 연결

참가팀 서버는 OpenAI 호환 API만 열면 되고, 클라이언트는 이 방식으로만 접속합니다.

```bash
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"submission","prompt":"Hello","max_tokens":16,"temperature":0,"stream":true}'

data: {"choices":[{"text":" there", ...}]}   # 토큰마다 한 줄 — 첫 줄 도착 = TTFT
data: {"choices":[{"text":"!", ...}]}
data: [DONE]                                 # 끝 = E2E latency
```

## 실행

준비 (한 번만):

```bash
python3 -m venv .venv && .venv/bin/pip install -r client/requirements.txt
mkdir -p models && cp -rLl ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/<hash> models/Qwen3.5-9B
```

이미 실행 중 서버에 클라이언트를 붙여 측정할 때:

```bash
.venv/bin/python client/bench.py --base-url http://127.0.0.1:8000 \
  --tokenizer models/Qwen3.5-9B --out results/my_test
```

- 요청 수와 부하는 `bench.py`의 상수가 정합니다. 기본값은 60개 요청과 `RATE_RPS = 0.1`입니다.
- `--out` 디렉터리는 덮어쓰므로 런마다 다른 이름을 주세요.

## 워크로드

채점은 `sample_workloads.py`의 `score()`가 합니다. 참가팀 서버의 출력과 정답의
**ROUGE-Lsum F1**(`rouge_score`의 `rougeLsum`)을 점수로 기록하고, 기준 판정은 평가 기준의 Baseline 대비 비율로 합니다).

## 산출물

`--out`으로 준 디렉터리에 아래 파일들이 생깁니다.

| 파일 | 내용 |
|---|---|
| `summary.json` | 스테이지 집계 — 요청 수, 오류 수, `duration_s`, `req_throughput`, `output_tok_throughput`, `accuracy`(요청별 score의 평균) |
| `tasks.log` | 요청별 표 — `in_tok`, `out_tok`, `TTFT s`, `E2E s`, `TPOT ms`, `Accuracy` |
| `tasks.json` | `tasks.log`와 같은 내용 (단위는 전부 ms) |
| `requests.jsonl` | 요청별 원본 — 프롬프트 정답(`gold`), 서버 출력(`output`), `score` |

## 평가 환경

참가팀은 서빙 시스템을 **Docker 이미지**로 제출하고, 사무국 평가 서버가 아래 격리 조건에서 실행합니다.
서빙 프레임워크는 자유입니다 (vLLM, SGLang, 직접 구현 등).

Base Docker 이미지로 아래 3개 중 하나를 활용하는 것을 추천합니다.
- `lmsysorg/sglang:v0.5.23-cu130@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
- `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`
- `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04@sha256:0230b7f243483cb15969fa3cc724a9459599604427052fc2a0d4291c7c0647dd`

### 하드웨어 · 격리

- GPU 1장: NVIDIA A100 40GB (PCIe 4.0 x16)
  - GPU 메모리 사용 상한: 24GiB (모델 weight 포함하여 24GiB)
  - LLM 모델: Qwen3.5-9B (BF16). `/model`에 읽기 전용으로 마운트 (모델은 도커 내 포함 금지, 평가 시스템에서 마운트)
- CPU
  - AMD EPYC 7543 32-Core Processor x 2 sockets
  - 시스템 메모리 1,024GiB
- 테스트 환경 내 인터넷 차단, 평가 클라이언트 접속만 허용, 컨테이너 권한 제한 (`--cap-drop ALL`)
- `/v1/models` 응답과 1토큰 생성이 모두 성공해야 준비 완료로 판정

### 인터페이스 규약

- `0.0.0.0:${PORT}`에 `GET /v1/models`, `POST /v1/completions` (SSE 스트리밍)
- `POST /v1/completions`: `stream=true` (SSE) 필수
- `GET /v1/models`: 모델 이름은 `SERVED_MODEL_NAME`
- 환경변수
  - `MODEL_PATH="/model"`
  - `SERVED_MODEL_NAME="submission"`
  - `PORT=8000`

## 평가 기준

- **핵심 평가 원칙**: 정확도와 응답 지연시간에 대한 최소 품질 기준을 보장하면서, 해당 조건을 충족하는 시스템 중 비공개 LLM serving 시나리오에서 가장 높은 처리량(QPS)을 달성한 참가팀을 우선 평가함.
- **정확도 (Accuracy)**
  - 각 요청에 대한 출력의 ROUGE-L F1 Score를 기준으로 정확도를 평가
  - NVIDIA A100에서 Qwen 3.5 9B (Model: BF16, KV Cache: BF16) 환경으로 측정한 값을 Baseline으로 정의
  - 다음 두 조건을 모두 충족하는 경우 정확도 기준을 만족한 것으로 판정
    - 평균 정확도: 평균 ROUGE-L F1 Score가 해당 워크로드의 실측 Baseline 대비 **95% 이상**
    - 개별 요청 정확도: 각 요청의 ROUGE-L F1 Score가 해당 Query의 실측 Baseline 대비 **60% 이상**
- **서비스 수준 목표 (SLO)**
  - 응답 지연시간은 TTFT(Time To First Token)와 TPOT(Time Per Output Token)를 기준으로 평가
  - TTFT 및 TPOT의 SLO 임계값은 오프라인 단독 실행(Single Run) 환경에서 다른 워크로드의 간섭 없이 측정한 각 지표의 **10배**로 설정
  - TTFT 및 TPOT가 각각 설정된 SLO 임계값 이하인 경우 SLO 기준 충족
  - 두 지표 중 하나라도 SLO 임계값을 초과하는 경우 SLO 미충족으로 판단
- **처리량 (QPS) 기반 순위 산정**
  - 정확도 및 응답 지연시간(SLO) 기준을 모두 충족한 참가팀을 대상으로 최종 순위 산정
  - QPS가 높은 순서대로 순위를 부여
- **순위 인정 조건 (모두 충족)**
  - 오류 0건: HTTP 오류, 연결 끊김, Timeout, OOM(Out of Memory) 등 모든 오류가 발생하지 않아야 함
  - 정확도 기준 충족: 평균 ROUGE-L F1이 Baseline 대비 95% 이상, 각 요청이 Baseline 대비 60% 이상
  - SLO 기준 충족: TTFT 및 TPOT가 각각 설정된 임계값 이하

### 측정 원칙

- 모든 시간 관련 지표는 사무국 평가 클라이언트에서 측정한 Wall-clock 시간을 기준으로 산정합니다.
- 출력 토큰 수는 사무국이 지정한 모델의 토크나이저를 평가 클라이언트에서 동일하게 적용하여 산정하며, 참가팀 서버가 반환하는 Usage 값은 평가에 사용하지 않습니다.

## 참가팀 제출 규약

- 인터페이스와 환경변수는 [인터페이스 규약](#인터페이스-규약)을 따릅니다.
- **GPU 메모리는 24GiB만 사용 가능** (모델 weight 포함). vLLM의 `--gpu-memory-utilization`은 전체 메모리 대비 비율이라 그대로 두면 기동에 실패하므로, 시작 시점의 남은 메모리로 다시 계산해야 합니다.
- CPU offload(가중치 · KV cache를 호스트 메모리로) 허용 — 컨테이너 메모리 한도 안에서
- **제출**: 팀의 GitHub 저장소를 대회 사이트에서 한 번 등록한 뒤(저장소에 `AISystemChallenge`를 쓰기(Write) 권한 협업자로 초대하고 Releases webhook 설정), 직접 빌드한 이미지를 등록한 이름으로 `docker push ghcr.io/<owner>/<name>:<태그>` 하면 제출됩니다. `latest` 태그는 제출로 인정되지 않고, 새 태그를 push할 때마다 제출 1회로 처리됩니다. 팀당 하루 최대 1회(0시 KST 기준 초기화)입니다. 등록 절차와 자세한 내용은 [제출 가이드](https://aisystemchallenge.github.io/submission/)를 참고하세요.

---

# Samsung AI System Challenge 26/27

Competition guide · rules · submission guide: **<https://aisystemchallenge.github.io/>**

This is an evaluation example: the **serving Docker image** submitted by a team is launched as a server,
and the organizers connect to it with a **client** to measure throughput · latency · accuracy.

```
team image ─▶ server 127.0.0.1:${PORT}  (1 GPU, no internet)
                   ▲            │
  client/bench.py ─┘            └─ token stream ─▶ grading · metrics ─▶ results/
```

## Files

| File | Description |
|---|---|
| **`client/bench.py`** | **Example client** — problem generation · server connection · request sending · grading · metrics |
| **`client/sample_workloads.py`** | **Sample workload** — `generate()` builds the problems and `score()` grades them |

## Client → Server Connection

A team's server only needs to expose an OpenAI-compatible API, and the client connects in this way only.

```bash
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"submission","prompt":"Hello","max_tokens":16,"temperature":0,"stream":true}'

data: {"choices":[{"text":" there", ...}]}   # one line per token — the first line arriving = TTFT
data: {"choices":[{"text":"!", ...}]}
data: [DONE]                                 # the end = E2E latency
```

## Running

Setup (once):

```bash
python3 -m venv .venv && .venv/bin/pip install -r client/requirements.txt
mkdir -p models && cp -rLl ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/<hash> models/Qwen3.5-9B
```

To attach the client to an already running server and measure it:

```bash
.venv/bin/python client/bench.py --base-url http://127.0.0.1:8000 \
  --tokenizer models/Qwen3.5-9B --out results/my_test
```

- The number of requests and the load are set by the constants in `bench.py`. The default is 60 requests with `RATE_RPS = 0.1`.
- The `--out` directory is overwritten, so use a different name for each run.

## Workload

Grading is done by `score()` in `sample_workloads.py`. The
**ROUGE-Lsum F1** (`rougeLsum` of `rouge_score`) between the output and the reference answer is recorded as the score,
and the pass/fail decision is made by the ratio to the Baseline defined in the evaluation criteria.

## Outputs

The files below are created in the directory given by `--out`.

| File | Description |
|---|---|
| `summary.json` | Stage aggregates — number of requests, number of errors, `duration_s`, `req_throughput`, `output_tok_throughput`, `accuracy` (mean of the per-request scores) |
| `tasks.log` | Per-request table — `in_tok`, `out_tok`, `TTFT s`, `E2E s`, `TPOT ms`, `Accuracy` |
| `tasks.json` | Same content as `tasks.log` (all units in ms) |
| `requests.jsonl` | Raw per-request data — reference answer (`gold`), server output (`output`), `score` |

## Evaluation Environment

Teams submit their serving system as **a Docker image**, and the organizers' evaluation server runs it under the isolation conditions below.
Any serving framework may be used (vLLM, SGLang, a custom implementation, etc.).

We recommend using one of the following three base Docker images:
- `lmsysorg/sglang:v0.5.23-cu130@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
- `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`
- `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04@sha256:0230b7f243483cb15969fa3cc724a9459599604427052fc2a0d4291c7c0647dd`

### Hardware · Isolation

- 1 GPU: NVIDIA A100 40GB (PCIe 4.0 x16)
  - GPU memory limit: 24GiB (including the model weights)
  - LLM model: Qwen3.5-9B (BF16). Mounted read-only at `/model` (do not include the model in the Docker image; the evaluation system mounts it)
- CPU
  - AMD EPYC 7543 32-Core Processor x 2 sockets
  - System memory 1,024GiB
- No internet inside the test environment, only the evaluation client may connect, container privileges are restricted (`--cap-drop ALL`)
- The server is considered ready only when both the `/v1/models` response and a 1-token generation succeed

### Interface Contract

- `GET /v1/models` and `POST /v1/completions` (SSE streaming) on `0.0.0.0:${PORT}`
- `POST /v1/completions`: `stream=true` (SSE) is required
- `GET /v1/models`: the model name is `SERVED_MODEL_NAME`
- Environment variables
  - `MODEL_PATH="/model"`
  - `SERVED_MODEL_NAME="submission"`
  - `PORT=8000`

## Evaluation Criteria

- **Core evaluation principle**: Priority is given to participating teams that achieve the highest throughput (QPS) in undisclosed LLM serving scenarios while satisfying the minimum quality requirements for accuracy and response latency.
- **Accuracy**
  - Accuracy is evaluated based on the ROUGE-L F1 Score of the output for each request.
  - The Baseline is defined as the values measured on an NVIDIA A100 using Qwen 3.5 9B (Model: BF16, KV Cache: BF16).
  - The accuracy requirement is satisfied only when both of the following conditions are met:
    - Average Accuracy: The average ROUGE-L F1 Score is at least 95% of the measured Baseline for the corresponding workload.
    - Per-Request Accuracy: The ROUGE-L F1 Score of each request is at least 60% of the measured Baseline for the corresponding query.
- **Service Level Objective (SLO)**
  - Response latency is evaluated using TTFT (Time to First Token) and TPOT (Time per Output Token).
  - The SLO thresholds for TTFT and TPOT are set to ten times the respective values measured in an offline Single Run environment without interference from other workloads.
  - The SLO requirement is satisfied when both TTFT and TPOT are at or below their respective SLO thresholds.
  - If either metric exceeds its SLO threshold, the SLO requirement is not satisfied.
- **Throughput (QPS) Based Ranking**
  - Final rankings are determined among participating teams that meet both the Accuracy and response latency (SLO) requirements.
  - Teams are ranked in descending order of QPS.
- **Ranking Eligibility Requirements (all must be satisfied)**
  - Zero errors: No errors of any kind, including HTTP errors, connection failures, timeouts, or OOM (Out of Memory), are permitted.
  - Accuracy criterion met: average ROUGE-L F1 at least 95% of the Baseline, and each request at least 60% of the Baseline
  - SLO requirement: Both TTFT and TPOT must be at or below their respective predefined thresholds.

### Measurement Principles

- All time-related metrics are calculated based on wall-clock time measured by the organizing committee’s evaluation client.
- Output token counts are calculated by applying the tokenizer of the model designated by the organizing committee in the evaluation client. Usage values returned by participating teams’ servers are not used for evaluation.

## Team Submission Rules

- Follow the [Interface Contract](#interface-contract) for the interface and environment variables.
- **Only 24GiB of GPU memory is usable** (including the model weights). vLLM's `--gpu-memory-utilization` is a ratio of the total memory, so leaving it as is makes startup fail; recompute it from the memory remaining at startup.
- CPU offload (weights · KV cache to host memory) is allowed — within the container memory limit
- **Submission**: after registering your team's GitHub repository once on the competition site (invite `AISystemChallenge` as a collaborator with Write permission and set up the Releases webhook), run `docker push ghcr.io/<owner>/<name>:<tag>` with the image you built yourself, under the registered name, and it is submitted. The `latest` tag is not accepted as a submission, and each new tag you push counts as one submission. Each team may submit at most once per day (reset at 00:00 KST). For the registration procedure and details, see the [Submission Guide](https://aisystemchallenge.github.io/submission/).
