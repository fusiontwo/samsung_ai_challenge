# HERMES-X 12월 11일 최종 SLO 검증 (rc6 실물 이미지)

작성 중: A100 세션 `20261211-rc6-val` 결과가 들어오는 대로 채운다. 이 문서의 모든 수치는 A100 80GB PCIe 실측이며, 별도 표시가 없는 한 같은 Pod의 uncapped BF16/BF16 cold proxy reference로 판정했다. 이 reference는 사무국의 비공개 Baseline이 아니라 Official-like Proxy Reference다.

## 0. 세션

- 승인: 사용자, 2026-12-11 약 18:15 KST, A100 1세션 135분 상한 (약 $4.7). GHCR 제출은 결과 보고 후 별도 승인.
- Pod `o15jjft26ocqeb`, A100 80GB PCIe secure, $2.09/h, 18:16:25 KST 생성, 마감 20:31:23 KST. 40GB PCIe(community·secure)와 80GB community는 HTTP 400(재고 없음).
- 큐 `scripts/runpod/q57_hx_rc6_validate.sh` (브랜치 `val/rc6-1211`, 커밋 3d5ea93, 깨끗한 worktree에서 실행). 후보는 `hermes:v1.3.5-rc6` = `sha256:28aca4bcb3d62530674c472ffa4a861d3cf00f2d71445d7397dbd654afecda1d` (빌드 커밋 e953ca2) 그대로다.

## 1. Reference 감사 (지시서 4절)

근거: `results/a100pod/20261211-rc6-final/release-ref/provenance.json`, 같은 디렉터리의 `server.log`, `configs/baseline/ref_bf16_uncapped_cold.yaml`.

| 항목 | 확인 결과 |
|---|---|
| 모델 revision | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (후보와 동일 체크포인트) |
| Tokenizer | 같은 체크포인트 디렉터리의 tokenizer (공식 client가 출력 토큰 수를 이 tokenizer로 센다) |
| Weight / KV | `--dtype bfloat16`, `--kv-cache-dtype auto` = BF16/BF16 |
| 메모리 | `--gpu-memory-utilization 0.9`, `memory_plan.cap_GiB = null`. 상위 설정의 39 GiB는 cold 설정이 덮어써서 적용되지 않았다 |
| Prefix cache | `--disable-prefix-caching` |
| Cold 조건 | `single` client가 요청을 하나씩 순차 실행, prefix cache 없음. 따라서 각 요청은 단독·cold다 |
| `--warm` | Triton 디스크 캐시만 유지한다 (`cache_state: warm`). KV/prefix와 무관하다. JIT가 reference 요청 시간에 들어가 reference를 느리게 만드는 방향(우리에게 유리한 방향)을 줄인다 |
| Reference 중 JIT | 1건 (`_fused_gdn_gated_rms_norm_kernel`, 07:39:31 UTC). 해당 시각의 book 39 요청 TTFT 8.844 / 8.845 / 8.865 s는 같은 book의 다른 요청(8.796–8.840 s)과 구분되지 않는다. 영향은 관측 범위 내에서 보이지 않는다 |
| Sampling | 공식 client는 `temperature: 0.0`, `max_tokens`, `stream`만 보낸다. 체크포인트에 `generation_config.json`이 없으므로 `--generation-config vllm`과 공식 예제의 기본값(auto)은 같은 기본값을 쓴다 |
| 공식 예제와의 차이 | `--max-num-seqs 8`(순차 실행이라 무관), `--language-model-only`(비전 인코더 미적재), `--disable-prefix-caching`(cold 구현) |
| TTFT/TPOT 계산 | 공식 client의 SSE 기준 (첫 텍스트 시각, (E2E−TTFT)/(n−1), n은 지정 tokenizer로 센 출력 토큰) |
| 공식 client | `third_party/official_challenge/2627` 무수정 (`2627.SHA256SUMS`) |
| GPU | A100 80GB PCIe (HBM 1,935 GB/s, 300 W). 평가 GPU는 A100 40GB PCIe (1,555 GB/s, 250 W): 미측정, 재고 없음 |
| 간섭 | Reference는 순차 단일 요청이며 같은 Pod에서 후보 실행과 겹치지 않는다 |

짧은 출력의 reference TPOT는 Pod마다 크게 다르다. 같은 4토큰 요청 `en_sum_blank/114/1`이 0.3 ms/token(rc5 Pod), 3.76–4.32 ms/token(진단 Pod 5회), 2.6 ms/token(rc6 Pod)이었다. 수 ms의 절대 차이가 배율을 크게 바꾸므로 짧은 응답은 가장 빠른 관측값(0.3 ms/token)으로도 따로 본다.

## 2. T2 최악 TTFT의 원인과 S14 (rc7)

### 2.1 원인 (A100 실측 trace, rc6-final `release-burst`)

60개 요청이 t=0에 동시에 보내져도 엔진에 보이는 시각은 frontend 토큰화 순서대로 다르다. 처음 보인 요청은 book 5
(144,726 tokens, 같은 Pod cold reference TTFT 21.5 s)였고, 엔진이 비어 있었으므로 그 prefill이 engine 0.12 s에 바로
시작되었다. 2.0 s 뒤에는 54개가 대기 중이었다. EDF는 시작하지 않은 요청만 재정렬한다(시작된 prefill은 선점하지
않는다). 그래서 book 5가 약 20 s 동안 GPU를 먼저 썼고, 마감이 더 가까운 모든 book이 그만큼 늦게 시작되었다.

| Book | 첫 TTFT (s) | Reference (s) | 최악 배율 |
|---|---:|---:|---:|
| 5 (144.7K) | 19.6 | 21.5 | 0.947 |
| 134 | 28.7 | 8.0 | 3.563 |
| 39 | 46.3 | 8.8 | 5.363 |
| 32 | 57.9 | 8.4 | 6.873 |
| 114 | 71.3 (최대 81.6) | 12.8 | 6.398 |
| 48 | 97.4 | 13.6 | 7.158 |
| 86 | 113.7 | 15.9 | 7.130 |
| 147 | 136.6 | 16.5 | **8.266** |
| 43 | 171.9 | 29.8 | 5.763 |
| 14 | 212.7 | 37.4 | 5.686 |

`profiling_continuation.md`의 book 147 분석(KV-paced decode 29.2 s, prefill 6.3 s 간격 제거만으로는 약 7.89x)과 함께
보면, 남은 큰 항목은 순서 자체(가장 긴 문서가 먼저 시작됨)다.

### 2.2 S14 burst settle (rc7, `cand/hx-settle-1211`)

- 조건: 엔진이 비어 있고(`running` 없음), 대기 요청이 있으며, EDF 적용 후 맨 앞 요청이 계산할 토큰이 32,768 이상인 cold
  prefill일 때만 시작을 미룬다. 새 요청이 0.3 s 동안 더 보이지 않거나(quiet), 유휴 구간 시작 후 2.5 s가 지나면(max)
  즉시 시작한다. 실행 중인 decode·prefill이 있으면 절대 미루지 않는다. 짧은 요청과 cache-hit 요청(남은 토큰 < 32K)이
  맨 앞이면 미루지 않는다.
- 구현: S9가 쓰는 empty step(`max_num_scheduled_tokens = 0`) 재사용. 출력·프롬프트·max_tokens·스트림 시각 조작 없음.
  스케줄링 순서만 바뀐다. 기본값 off. 보류 구간마다 로그 한 줄
  (`settle: held Xs steps=N waiting a->b running=0 release=quiet|max|short_head head=... head_tokens=...`).
- 이미지: `hermes:v1.3.5-rc7-settle` = `sha256:65e5d41295b5fa4230c3492feddc0cfb6daabb827ce78bcb767200b57f53aedf`,
  label revision `be54299`. 이후 커밋(e7388b9까지)은 benchmarks/tests/results만 바꾸며 `src configs docker pyproject.toml`
  diff는 비어 있다. 이미지 안에서 `SETTLE_*` 기본값 0 / config 값 0.3 / 2.5 / 32768을 확인했다. 단위 테스트 378 pass.
- vLLM 0.34 실제 경로(이미지의 `vllm/v1/engine/core.py`, 정적 확인): 대기 요청이 있으면 `has_work()`가 참이라
  `_process_input_queue`는 막히지 않고 새 요청을 매 반복 받아들인다. empty output은 `execute_model`이 즉시 끝나고,
  `_process_engine_step`이 `time.sleep(0.001)` 후 다시 schedule을 부른다. 따라서 timer는 약 1 ms 간격으로 다시
  판정된다. A100에서의 실제 동작은 위 로그 줄과 `settle_steps` / `settle_episodes` 카운터로 확인한다(아래 결과).

### 2.3 시뮬레이터 비교 (MODEL, A100 측정 아님)

`benchmarks/sim/settle_offon.py`: 같은 seed·같은 arrival trace·같은 cost model에서 S14를 OFF(0)와 ON(0.3 / 2.5 / 32768)으로
명시 고정했다. 15개 시나리오 × seed 4개, 모든 요청의 TTFT / TPOT / joint(1.0 / 0.9 / 0.8 / 0.7) / makespan. 로그는
`results/sim/settle_1211/` (cand/hx-settle-1211). 처음 replay에서 base config가 S14 ON으로 바뀐 뒤 rc6 arm이 S14 ON이
되는 대조군 오류가 있었다. rc6 arm을 명시적 OFF로 고정해 고쳤고(6c03203), 아래는 모두 고친 뒤의 결과다.

| 시나리오 | OFF→ON 최악 TTFT | 0.8x joint OFF→ON | ON에서 새로 실패한 요청 |
|---|---|---|---|
| T2 원래 순서, 측정 A100 reference | 9.08–9.56 → 7.26–7.57 | 42–54 → 60 (4 seeds) | 0 (book 5: 1.0 → 7.0–7.2x, 8x 이내) |
| T2 원래 순서, 시뮬레이터 reference | 10.37–10.92 → 8.30–8.68 | 36–42 → 48 | **book 5의 6건이 0.8x에서 새로 실패** (다른 12–18건은 회복) |
| T2 무작위 순서, 측정 reference | 6.89 / 7.07 / 7.18 / 14.38 → 7.03 / 7.30 / 7.21 / 6.98 | 60/60/60/36 → 60 ×4 | 0.8x 0건, 0.7x seed 0에서 60 → 56 |
| T2 무작위 순서, 시뮬레이터 reference | 7.90 / 8.11 / 8.20 / 16.42 → 8.06 / 8.37 / 8.24 / 7.98 | 60/54/54/12 → 56/54/54/60 | seed 0: book 147 4건(7.90 → 8.06x) |
| T1 공개 샘플 | +0.04–0.06x | 60 → 60 | 0 |
| T3 sibling, T4, T5, T6, T9, P(독립 문서), OS(0.2 rps), ILV(재방문), SUM | ±0.1x (T3 seed 0: 5.31 → 4.64) | 변화 없음 | 0 |
| T7 cache pressure (OFF도 실패) | ±0.03x | 51–59 → 52–59 | seed 0 0.7x에서 1건 |
| T8 / T8S 재사용 없음, 용량 초과 (OFF도 실패) | T8 ±0.03x; T8S 혼재 | T8S 43/34/44/28 → 41/33/44/31 | T8S seed 0: 1.0x 4건, seed 1: 0.8x 1건, seed 3: 0.9x 3건 |

해석: 시뮬레이터에서도 S14가 모든 요청을 좋게 만들지는 않는다. T2에서 book 5는 맨 앞에서 뒤로 가므로 배율이 1.0에서 약
7x로 오른다. 측정 reference(book 5 = 21.5 s)로는 8x 이내지만, 시뮬레이터 reference로는 8x를 넘는다. 용량 초과
시나리오에서는 0.3 s 이동이 이후 순서를 바꿔 개별 요청이 양쪽으로 흔들린다. 채택은 A100 측정(같은 Pod cold reference)에서
새 실패가 없을 때만 한다(사용자 지시 2).

## 3. T8 (재사용 없음, 용량 초과)의 0.8x 한계

rc6 실측(`20261211-rc6-val/release-no-reuse`, A100 80GB PCIe, 같은 Pod cold reference): 22/22, 오류 0, 0.052 QPS, 최악
TTFT 8.552x(`en_sum_next/43/0`, 180,141 tokens, TTFT 253.3 s / reference 29.6 s), 최악 TPOT 5.63x. 공식 10x는 VALID이고,
내부 7x는 FAIL, 0.8x는 21/22로 FAIL이다. 정확도 1.008 / 0.962, peak 22.764 GiB, 실행 중 JIT 0.

22개 cold 문서가 158.7 s 안에 모두 도착하고, reference prefill 합은 401.4 s다. 한 대의 GPU가 prefill만 하는 이상적 선점형
EDF로도 최악 배율의 하한은 reference 속도의 1.08배로 처리할 때 6.98x, 1.00배일 때 7.83x다
(`t8_bound.py`, MODEL: decode 작업 무시). 측정된 8.55x는 실효 prefill 속도 약 0.95배(decode 병행 포함)에 해당하고,
EDF 계수(6–12)를 바꿔도 같은 속도에서 0.03–0.25x만 달라진다. 따라서 T8의 0.8x(≤ 8x) 실패는 순서 문제가 아니라
처리량 문제다. 통과하려면 decode 병행 중 실효 prefill 속도가 reference 대비 약 1.0배 이상이어야 한다. S14는 엔진이
비어 있을 때만 작동하므로 이 시나리오에는 거의 영향이 없다(시뮬레이터 T8 ±0.03x).

## 4. rc7 S14 반복 실패 (0.3 s quiet window의 조기 종료)

같은 rc7 이미지와 같은 Pod에서 T2를 세 번 실행했다. 서버 로그의 S14 줄(`slo: settle: held ...`)은 다음과 같다.

| 실행 | Hold | 보이는 요청 | 해제 이유 | 처음 시작한 문서 | Book 147 최악 | 판정 |
|---|---:|---|---|---|---:|---|
| T2 | 2.501 s | 1 → 60 | max | book 134 (71,051 tok) | 6.82x | PASS |
| T2 shuffled | 0.535 s | 1 → 5 | quiet | book 32 (73,797 tok) | 6.58x | PASS |
| T2 repeat | 0.623 s | 1 → 5 | quiet | **book 5 (144,436 tok)** | **8.004x** | FAIL (0.8x 59/60) |

repeat에서는 요청 5개가 보인 뒤 frontend 토큰화 간격이 0.3 s보다 길어 S14가 quiet로 해제했다. 그 순간 EDF가 고를 수
있었던 5개 중 가장 앞이 book 5였고, rc6와 같은 순서(book 5 먼저)가 되었다. shuffled 실행도 5개 시점에 해제됐지만 그
5개 안에 가장 긴 문서가 없어 통과했다. 즉 S14의 효과는 버스트가 0.3 s 안에 계속 보이느냐에 달려 있고, 실측 3회 중 1회는
실패했다. 이 원인은 아래 T8의 처리량 한계와 별개다. quiet 1.0 s / max 3.0 s 이미지(rc8, e740a12)는 만들었지만 22시까지
검증을 끝낼 수 없어 측정하지 않았고 후보가 아니다.

## 5. 가장 빠른 기존 reference 대비 short-output (같은 요청끼리)

공개 요청 60개의 cold uncapped BF16 reference를 A100 80GB PCIe에서 7회 측정했다(20261210/ref-single-cold, 20261211-mtpw,
20261211-s2, rc5-final, rc6-final, rc6-val, rc7-val). 요청마다 7회 중 최솟값을 reference로 쓰고 같은 요청의 후보 측정값과
비교했다(`fastest_ref.py`).

| 실행 | 최악 TPOT (최속 ref) | 요청 | 10x 통과 |
|---|---:|---|---:|
| rc6 public (rc6-final) | 10.53x | `en_sum_blank/14/1` 3.95 ms vs 0.38 ms | 58/60 |
| rc6 public (rc6-val) | 11.13x | `en_sum_blank/14/1` 4.18 ms vs 0.38 ms | 59/60 |
| rc7 public | 11.33x | `en_sum_blank/14/1` 4.25 ms vs 0.38 ms | 59/60 |
| rc6 T2 / repeat | 7.27x / 7.29x | | 60 / 60 |
| rc7 T2 / shuffled / repeat | 14.36x / 8.60x / 18.27x | `en_sum_blank/39/0` 10.05 ms vs 0.55 ms | 59 / 60 / 59 |

같은 5토큰 요청 `en_sum_blank/39/0`의 reference TPOT는 Pod마다 6.9 / 0.6 / 7.8 ms/token이었다. rc7은 같은 Pod 세 번의 T2에서
7.9 / 0.6 / 10.0 ms/token이었다. 짧은 답의 TPOT는 남은 토큰이 첫 텍스트 조각과 함께 전달되느냐에 따라 한 자릿수 배로
변하며, reference와 후보 모두 같은 영향을 받는다. 같은 Pod 비율은 이 요청에서 최대 1.83x였다. 따라서 이 분석은 두 후보 모두에
남은 공통 위험(공개 샘플 약 11x)을 보여 주며, rc6와 rc7의 우열을 가리는 근거로는 쓰지 않는다.

## 6. Short-output TPOT 44x / 51x (rc6 T2 shuffled)의 원인: API 프로세스의 detokenizer 첫 step

### 6.1 실패 (A100 실측)

`results/a100pod/20261211-rc6-val/release-burst-shuffled` (rc6, T2 60건, seed 4242, 오류 0): 58/60, slo_official FAIL.

| 요청 | 토큰 | 첫 텍스트 (s) | 완료 (s) | 꼬리 지연 | TPOT | 같은 Pod reference | 비율 |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum/147/0 | 945 | 123.218 | 157.472 | | 36.3 ms | 14.3 ms | 2.54x |
| en_sum_blank/147/0 | 5 | 123.218 | 123.323 | 104.8 ms | 26.2 ms | 0.6 ms | 43.67x |
| en_sum_blank/147/1 | 4 | 123.218 | 123.326 | 107.3 ms | 35.7 ms | 0.7 ms | 51.0x |
| en_sum_next/147/1 | 15 | 123.326 | 123.329 | 3.5 ms | 0.3 ms | 7.3 ms | 0.04x |
| en_sum_next/147/0 | 19 | 123.326 | 123.360 | 34.6 ms | 1.9 ms | 8.6 ms | 0.22x |

en_sum_next/147/1의 15토큰이 첫 텍스트 3.5 ms 뒤에 모두 도착했다. 13.5 ms/step인 엔진이 15토큰을 만들려면 첫 토큰을
123.14 s 이전에 만들었어야 하므로, 엔진은 API 프로세스보다 180 ms 이상 앞서 있었다. 두 짧은 답의 나머지 토큰도 첫 텍스트
(123.218 s) 이전에 GPU에서 이미 생성돼 있었다. 105 ms는 스케줄러 대기, decode 예산, prefill 간섭, GPU 커널, CUDA 동기화가
아니고 API 프로세스 안에서 발생했다. 이 실행은 release 모드여서 step trace가 없으므로 엔진 쪽 시각은 클라이언트 시각과
소스 코드에서 역산한 값이다(직접 측정 아님).

### 6.2 메커니즘 (이미지의 vLLM 0.34 소스, `vllm/v1/engine/{detokenizer,output_processor,async_llm,core_client}.py`)

1. `FastIncrementalDetokenizer`는 `DecodeStream(ids=prompt_token_ids)`로 프롬프트 전체를 넣고, 요청의 **첫** `step`에서
   프롬프트를 두 번 decode한다. O(prompt)이고 GIL을 잡은 채 event loop 위에서 실행된다.
2. `output_handler`는 엔진 출력 배치를 하나 처리한 뒤 `await outputs_queue.get()`으로 돌아간다. 큐에 배치가 쌓여 있으면
   이 await는 양보하지 않으므로, 쌓인 배치를 모두 처리할 때까지 SSE를 쓰는 stream task가 실행되지 못한다.
3. book 147: 배치 k에 summary와 blank 두 건의 첫 토큰이 있었다(첫 step 3건, Pod에서 약 150 ms). 그 사이 엔진은 sprint로
   blank의 나머지 토큰을 만들고(k+1..k+4), 이어서 next 두 건의 첫 토큰(k+5)을 만들었다. handler가 k를 끝내고 한 번
   양보하면서 첫 텍스트가 나갔고(123.218 s), 이어서 쌓인 배치를 양보 없이 처리했다. k+5의 첫 step 2건(약 52 ms x 2)이
   끝난 뒤에야 blank의 나머지 토큰이 전송됐다(123.323 / 123.326 s). 105 / 4 = 26.2 ms, 107 / 3 = 35.7 ms로 실측과 일치한다.

### 6.3 CPU 재현 (dev host CPU, 엔진 시각은 MODEL 13.5 ms/step, A100 측정 아님)

`benchmarks/micro/api_tail_repro.py` (branch `cand/hx-flush-1211`): 이미지의 실제 `AsyncLLM` output handler,
`AsyncMPClient.get_output_async`, `OutputProcessor`, `RequestOutputCollector`, tokenizers `DecodeStream`, 모델의 tokenizer,
120,720토큰 프롬프트. 엔진은 별도 프로세스가 socket으로 step 출력을 보낸다. HTTP는 없다.
결과: `results/dev/api_stall_1211/` (같은 branch).

| 조건 | rc7 이미지 (stock 경로) 짧은 답 TPOT | rc9 이미지 (API-FLUSH) |
|---|---|---|
| 짧은 답 단독 (5토큰) | 6.5-7.9 ms (자기 첫 step 22-28 ms 뒤 엔진 속도로 도착) | 7.3-7.7 ms (같음) |
| 짧은 답 + summary 동시 시작 | 0.65-0.92 ms | 2.3-2.6 ms (첫 step 시간 차이, flush 미발동) |
| 짧은 답 2건 + summary 동시 시작 | 0.05-0.14 ms | 0.05-0.20 ms |
| 위 + 5 step 뒤 follow-up 2건 시작 (**실패 패턴**) | **9.3-15.9 ms** (5회 중 4회, 꼬리 37-48 ms) | **0.05-0.15 ms** (3/3, 꼬리 0.2-0.45 ms) |
| 위 + 1 / 3 step 뒤 시작 (꼬리 생성 중) | 11.6-15.6 ms | 9.6-14.0 ms (**개선 없음**) |
| 다른 문서의 첫 토큰이 3 step 뒤 | 10.3-13.9 ms | 8.4-12.4 ms (**개선 없음**) |

"개선 없음" 행은 짧은 답의 꼬리가 아직 생성되는 중에 다른 요청의 첫 토큰이 엔진에서 나오는 경우다. 실제 엔진에서는
controller의 sprint(`HERMES_SLO_SPRINT=128`, 2.5 s)가 짧은 답이 끝날 때까지 decode만 실행하고 prefill을 넣지 않으므로
이 순서는 sprint가 유지되는 한 생기지 않는다. 이 가정은 A100에서 따로 측정하지 않았다.

### 6.4 API 프로세스의 다른 blocking 후보 (dev host CPU, `benchmarks/micro/api_loop_lag_probe.py`)

0.5 ms ticker의 최대 공백 = 그 작업 동안 모든 stream이 기다린 시간. 120,720토큰 / 208,000토큰 프롬프트.

| 작업 | 소요 | event loop 최대 공백 |
|---|---:|---:|
| 요청 body `json.loads` | 0.4 ms | 영향 없음 (ticker 해상도 1.1-1.5 ms) |
| `tokenizer(prompt)` (worker thread, stock) | 105 ms | 2.6 ms (GIL 해제) |
| `encode_batch` 8조각 (FE-TOK) | 22.8 ms | 2.7 ms (GIL 해제) |
| EngineCoreRequest msgpack encode (IPC) | 0.4 ms | 영향 없음 |
| `OutputProcessor.add_request` (DecodeStream 생성) | 0.9 ms | 영향 없음 |
| **detokenizer 첫 step** | **19.4 ms / 33.6 ms** | **19.4 ms / 33.7 ms** |
| detokenizer 둘째 step | 0.01 ms | 영향 없음 |
| detokenizer 첫 step을 worker thread에서 | 20.3 ms / 35.0 ms | 19.3 ms / 33.3 ms (**GIL을 잡는다: thread로는 해결 안 됨**) |
| 끝난 요청 state 해제 | 0.01 ms | 영향 없음 |

API 프로세스에서 event loop를 1 ms 이상 막는 작업은 detokenizer 첫 step 하나다. Pod에서는 이 값이 46-52 ms였다
(`docs/research/hx_1211/short_response_forensics.md`, 100,081토큰).

### 6.5 수정: API-FLUSH (rc9 = rc7 + `HERMES_API_FLUSH=1`, `src/hermes/engine/api_flush.py`)

`AsyncMPClient.get_output_async`가 "어떤 요청의 첫 토큰이 들어 있는 배치"를 handler에 넘기기 전에, handler가 마지막으로
대기한 뒤 넘긴 출력이 아직 전달되지 않았을 수 있으면 `asyncio.sleep(0)`으로 3회 양보한다. stream task가 가진 토큰을
먼저 쓰고, 그다음 O(prompt) step이 시작된다. timer, 재정렬, 보류가 없고 토큰, 텍스트, finish reason, 엔진 쪽 동작은 그대로다.
요청이 하나뿐이면 발동하지 않는다(자기 첫 step 뒤 handler는 stock과 같이 빈 큐에서 대기). 이 코드에서 예외가 나면
스스로 꺼지고 stock 동작으로 돌아간다. 요청 자신의 첫 조각은 늦추지 않는다(양보는 수십 µs).
한계: 6.3의 "개선 없음" 행, 그리고 첫 step 자체의 길이(요청마다 20-52 ms)는 그대로다.

## 7. 결과: rc9 A100 검증과 v1.3.5 제출 (2026-12-11 23:17 KST)

모든 수치는 A100 80GB PCIe 실측(40GB SKU는 하루 종일 재고 없음), 같은 Pod의 cold uncapped BF16 reference 기준이다.
CPU harness / 시뮬레이션 결과는 6.3절에만 있고 이 절의 표에는 없다. 원본: `results/a100pod/20261211-{rc9-core,rc9-holdout,short-ab,rc7-val,rc7-holdout,rc6-val}`.

### 7.1 제출

| 항목 | 값 |
|---|---|
| 제출 태그 | `ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.5` |
| 이미지 | `hermes:v1.3.5-rc9-flush` = `sha256:31a9730ea49e182e3c1d27eb602804d57a9de3550baad97159786fb61b77e5bb` |
| 빌드 commit / config | `35de7ca` (`cand/hx-flush-1211`) / `v1.3.5-rc9-flush` = rc7 (S14) + `HERMES_API_FLUSH=1` |
| push 완료 | 23:16:23 KST, index digest = 위 image id, linux/amd64 manifest `sha256:0dffac50...` |
| registry 동일성 | `verify_pushed_identity.sh` 23 / 23 PASS (manifest byte 동일, 48 layers, config, entrypoint, env, label) |
| 접수 | submission workflow run 48800568159 success, release v1.3.5 published 23:16:36 KST |
| 승인 | 사용자 명시 승인 (~23:09 KST "Push rc9", "rc9를 최종 제출 후보로 확정한다") |
| fallback | rc7 `sha256:65e5d412...` (be54299) 로컬 보존, 미변경 |
| 로그 | `artifacts/submissions/v1.3.5/push.log`, `artifacts/submissions/v1.3.5/evidence/` |

공식 평가 결과는 주최 측 통보 전까지 알 수 없다. 위 항목은 "접수됨"까지만 확인한 것이다.

### 7.2 Build / Workload 표

| Build | Workload | Joint SLO 10x | 0.8x | 0.7x | Worst TTFT | Worst TPOT | Accuracy mean / min | Peak GiB (own) | Valid QPS | Gate |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| rc9 | public, cold start 340 s | 60/60 | 60/60 | 59/60 | 3.502x | 7.000x | 1.0034 / 0.9424 | 22.705 | 0.1082 | PASS |
| rc9 | mixed short/long (book 단위 도착) | 60/60 | 60/60 | 60/60 | 3.890x | 4.000x | 1.0002 / 0.9088 | 22.705 | 0.1991 | PASS |
| rc9 | T2 shuffled (seed 4242) | 60/60 | 60/60 | 60/60 | 6.688x | 4.333x | 1.0030 / 0.9756 | 22.764 | 0.2497 | PASS |
| rc9 | T2 | 60/60 | 54/60 | 42/60 | 8.294x | 4.833x | 1.0034 / 0.8877 | 22.764 | 0.2519 | FAIL 7x, 0.8x |
| rc9 | T2 repeat | 60/60 | 60/60 | 60/60 | 6.812x | 5.333x | 1.0019 / 0.8928 | 22.764 | 0.2454 | PASS |
| rc9 | T10 holdout | 54/54 | 54/54 | 54/54 | 1.744x | 5.857x | 1.0221 / 0.9255 | 22.707 | 0.0883 | PASS |
| rc9 | T8 재사용 없음 | 22/22 | 22/22 | 16/22 | 7.813x | 5.694x | min 0.8704 | 22.764 | 0.0499 | FAIL 7x |
| rc9 | T5 returning | NOT MEASURED | | | | | | | | |
| rc7 | public | 60/60 | 60/60 | 60/60 | 3.453x | 4.200x | 1.0039 / 0.8914 | 22.707 | 0.1082 | PASS |
| rc7 | T2 | 60/60 | 60/60 | 60/60 | 6.823x | 4.333x | 1.0033 / 0.9372 | 22.865 | 0.2516 | PASS |
| rc7 | T2 repeat | 60/60 | 59/60 | 52/60 | 8.004x | 4.500x | 1.0015 / 0.8894 | 22.764 | 0.2596 | FAIL 7x, 0.8x |
| rc7 | T2 shuffled | 60/60 | 60/60 | 60/60 | 6.585x | 3.200x | 1.0003 / 0.8452 | 22.793 | 0.2605 | PASS |
| rc7 | T5 | 60/60 | 60/60 | 57/60 | 7.786x | 3.441x | 1.0023 / 0.8256 | 22.726 | 0.0970 | FAIL 7x |
| rc7 | T8 | 22/22 | 21/22 | 16/22 | 8.431x | 5.637x | 1.0019 / 0.9012 | 22.793 | 0.0507 | FAIL 7x, 0.8x |
| rc7 | T10 holdout | 54/54 | 54/54 | 54/54 | 1.571x | 4.500x | 0.9996 / 0.8313 | 22.707 | 0.0883 | PASS |
| rc7 | mixed, 처음 4 book만 (24 요청) | 24/24 | - | - | 1.455x | 3.700x | - | - | 부분 실행 | - |

rc9 합계: 공식 10x 376 / 376, 내부 0.8x 370 / 376. 모든 run에서 오류 0, 서빙 중 Triton compile 0 (242→242, 254→254),
feature check 41 / 41 active, artifact check OK (image id 일치), `validate-image` 9 / 9 PASS (dev GPU, 20:45).

rc7 mixed 전체 실행은 내 client bound 실수(`cand`의 bound가 서버 시작 시간을 포함)로 잘렸다. 같은 Pod에서 처음 4 book만
같은 id / 같은 도착 offset으로 다시 실행했다 (rc9의 같은 24 요청: 24/24, TTFT 1.444x, TPOT 4.4x).

### 7.3 API-FLUSH: A100에서 한 번도 실행되지 않았다

- rc9의 7개 A100 run 전부에서 `api_flush: installed`는 기록됐고 `api_flush: flushes=` 줄은 0개다 (첫 flush에서 반드시
  기록된다). 즉 "먼저 넘긴 output이 아직 전달되지 않은 상태에서 다른 요청의 첫 토큰 batch가 backlog에 있는" 조건이
  376 요청 동안 한 번도 생기지 않았다. rc6에서 실패한 T2 shuffled(seed 4242)도 rc9에서는 두 번째 sibling 묶음이
  0.36-11.7 s 뒤에 도착해 조건 밖이었다.
- 따라서 **A100에서 이 수정이 실패 패턴을 제거한다는 증거는 없다.** 증거는 6.3절의 CPU harness(이미지의 실제 vLLM
  class, engine은 모델)뿐이다. "재발하지 않았다"와 "고쳤다"는 다르다: 분류는 UNVERIFIED.
- 부작용은 관측되지 않았다: public / T2 / T2 shuffled의 short answer 50개가 rc7과 byte 동일, summary는 rc7-vs-rc7과
  같은 비율로 다름(부하에 따른 수치 차이), TTFT 분포 / QPS / 메모리 / cold start(340 s) 동일, 오류로 인한 자체 비활성 0회.
- 이론상 역효과: 첫 텍스트가 아직 전달되지 않은 짧은 답변의 tail 중간에 다른 요청의 첫 토큰이 끼면, stock은 늦게
  한 번에 보내고(TPOT≈0) flush는 앞부분을 먼저 보낸다(TPOT = 상대 요청의 첫 step / (n-1)). sprint guard(짧은 답변의
  decode step에는 prefill 없음) 때문에 engine이 그런 순서를 만들지 않는다는 것은 설계상 추론이고 A100 실측은 없다.

### 7.4 Burst settle(S14)이 일찍 풀린 이유 (rc9 T2, 8.29x)

`slo: settle: held 0.445s steps=234 waiting 1->4 running=0 release=quiet head_tokens=144436`: quiet 규칙(0.3 s 동안 새 요청
없음)으로 풀렸고 그때 engine이 본 요청은 60개 중 4개였다. 나머지는 API 프로세스에서 아직 tokenize 중이었다(요청 사이
간격 > 0.3 s). T2 shuffled는 1.000 s 유지, 1→10개. engine은 API 쪽에 대기 중인 요청 수를 모르므로 quiet window만으로는
burst의 끝을 알 수 없다. 수정 방향(미구현, 12-12): API 프로세스의 in-flight(수신했지만 engine에 아직 안 넘긴) 요청 수를
engine에 알려 hold 해제 조건에 넣는다. 오늘은 구현, 빌드, A100 검증, push를 23:40 전에 끝낼 수 없어 손대지 않았다.

### 7.5 공식 TPOT 계산과 short-answer 위험

공식 client(`third_party/official_challenge/2627/client/bench.py`): `sent` = POST 직전, `first_token` = 내용이 있는 첫 SSE
chunk, `done` = stream 종료 후. TTFT = first_token - sent, TPOT = (done - first_token) / (output_tokens - 1)
(output_tokens > 1일 때만), 둘 다 0.1 ms로 반올림. 4-6 토큰 답변은 분모가 3-5라서 첫 텍스트 이후 수 ms가 그대로
비율이 된다. reference는 첫 detokenizer step(수십 ms) 동안 나머지 토큰이 쌓여 한 번에 나가면 0.4-0.7 ms/token,
그렇지 않으면 2-8 ms/token이 된다(같은 요청, Pod / 실행마다 다름). 우리 쪽도 같은 복권이다.

| rc9 run | same-pod worst TPOT | 가장 빠른 reference(9회 관측) 기준 worst TPOT | 10x 초과 | 8x 초과(joint) | 7x 초과(joint) |
|---|---:|---:|---:|---:|---:|
| public | 7.00x | 11.07x (`en_sum_blank/14/1`), 10.36x (`/39/0`) | 2 | 3 | 3 |
| mixed | 4.00x | 4.40x | 0 | 0 | 0 |
| T2 shuffled | 4.33x | 20.09x (`en_sum_blank/39/0`, 11.05 ms/token) | 1 | 2 | 3 |
| T2 | 4.83x | 7.73x | 0 | 6 (TTFT) | 19 (TTFT) |
| T2 repeat | 5.33x | 8.53x | 0 | 1 | 2 |

가장 빠른 reference 기준은 공식 방식이 아니다(주최 측은 자신의 single run 한 번을 쓴다). 보수적 위험 지표로만 본다.
rc7도 같은 지표에서 1-2 / 60이 10x를 넘는다(5절). 분류: UNRESOLVED. `mixgap.py`의 stall-signature 열은 send
timestamp가 없는 공식 client run에서는 무효이므로 public run에는 쓰지 않았다.

### 7.6 위험 검증표

| 위험 요소 | 기존 실패 증거 | 이번 수정 | 실제 검증 조건 | 수정 후 worst case | 분류 |
|---|---|---|---|---|---|
| Short-answer TPOT (복권) | 가장 빠른 reference 기준 11-18x; rc6 same-pod 9.83x | 없음 | rc9 A100 7 run | same-pod 7.00x; 가장 빠른 reference 기준 20.09x | UNRESOLVED |
| API detokenizer stall | rc6 T2 shuffled 44x / 51x | API-FLUSH (rc9) | CPU harness 3/3; A100에서 flush 0회 | A100에서 패턴 미발생 | UNVERIFIED |
| Burst 초기 scheduling | rc6 8.27x, 0.8x 54/60 | S14 (rc7) | rc7 3 run + rc9 3 run | 6.59-8.29x; 6 run 중 2 run이 0.8x 실패 | MITIGATED |
| T5 | rc7 7.79x (7x 실패) | 없음 | rc9 미측정 | - | UNVERIFIED (rc9) |
| T8 | rc7 8.43x, 0.8x 21/22 | 없음 | rc9 22/22, 0.8x 22/22 | 7.81x | UNRESOLVED (공식 PASS, 내부 7x FAIL) |
| Reference sensitivity | run마다 편차 | 없음 | 1.0 / 0.9 / 0.8 / 0.7x 표 | 0.8x 370/376 | UNRESOLVED |
| A100 40GB | 미검증 | 없음 | 재고 없음; plan은 24 GiB cap 기준, own peak 22.76 GiB | - | UNVERIFIED |
| Accuracy regression | - | - | 7 run 공식 scorer | mean >= 1.0002, min 0.8704 | 공식 PASS |
| Memory / OOM | - | - | 7 run NVML | own 22.764 GiB (+0.41 GiB 외부 blip = 23.117) | 공식 PASS |
| Runtime JIT | - | - | Triton cache 수 | 0 | PASS |
| Cold-start | - | - | 빈 cache에서 시작 | 340 s (한도 900 s) | PASS |
| Image / submission integrity | - | - | identity 23/23, workflow, release | - | PASS |

### 7.7 Pod와 비용 (모두 A100 80GB PCIe secure, 2.09 $/h)

| Session | Pod | 시간 (KST) | 분 | 비용 |
|---|---|---|---:|---:|
| A: rc7 / rc9 mixed A/B + reference | `3669zbm3mzloha` | 22:02:00-22:47:50 | 45.8 | ~1.60 $ |
| B: rc9 public, T2 x3 | `ek0ng98grbwssz` | 22:06:19-23:05:38 | 59.3 | ~2.07 $ |
| C: rc9 holdout, T8 | `8hht48ukdxb2gi` | 22:08:07-23:16:39 | 68.5 | ~2.39 $ |

합계 ~6.05 $ (승인 7.8 $, Pod 3개). 23:17:04 KST 인증 API 조회: Pod 0개.

### 7.8 23:12 KST "FINAL RELEASE HARDENING" 지시에 대해

마감 28분 전에 도착했다. 새 수정은 구현 + 이미지 빌드 + A100 검증(Pod 부팅 5분, 시작 3분, run, same-pod reference
22분) + push가 23:40 전에 불가능했고, Pod는 승인된 3개를 모두 썼다. 지시문의 10절(시간이 부족하면 새 변경을 멈추고
검증된 후보 제출을 우선) 그대로 처리했다: 검증 뒤 코드 / 이미지 변경 없음. 남은 항목(7.4의 hold 조건, short-answer
tail의 원인 trace, API-FLUSH의 A100 강제 재현, rc9 T5, 40GB)은 12-12 작업이다.
