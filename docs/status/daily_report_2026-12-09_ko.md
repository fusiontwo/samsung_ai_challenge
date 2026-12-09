# HERMES 일일 보고 — 2026-12-09 (KST)

측정 환경: RunPod A100-SXM4-80GB, launcher가 24 GiB 상한 강제. 평가 GPU(A100 40GB PCIe, 1.555 TB/s)와 다르므로 절대 속도는
낙관적. W03 = 공식 책 60건 동시 burst(반복 튜닝했으므로 독립 holdout 아님), 공식 = 공식 샘플 60건(Poisson 0.1, seed 20261201).
표기: MEASURED(A100 실측) / MODEL(보정 시뮬레이터) / NOT MEASURED / INVALID / RULE UNCERTAIN / HYPOTHESIS.

## HERMES NEXT 요약
| Version | Valid QPS | Raw QPS | Speedup vs v1.2.2 | Mean Accuracy | Worst Accuracy | SLO Violations | Peak Memory | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1.2.2 — W03 1회차 | 0.2768 | 0.2768 | 1.000× | 0.9999 | 0.841 | 0 | 23.760 GiB | 0 |
| v1.2.2 — W03 2회차(반복) | INVALID | 0.2742 | 0.991× | 1.0023 | 0.936 | 3 (TTFT 10.097×) | 23.775 GiB | 0 |
| v1.2.2 — 공식 샘플 | 0.1082 | 0.1082 | 도착 상한 0.1083 | 1.0015 | 0.876 | 0 | 23.699 GiB | 0 |
| Best Exact = v1.2.3 후보 rc2 (FE-TOK + EMB-SO + GDN-BV8) | NOT MEASURED | NOT MEASURED | MODEL +0.45~1.5 % (W03) | 정확 연산(테스트) | NOT MEASURED | NOT MEASURED | NOT MEASURED | 0 (개발 GPU A/B, 4/4 출력 동일) |
| Best Research (pin I-16 / JCK) | NOT MEASURED | NOT MEASURED | MODEL JCK +1~2 % (W03) | — | — | — | — | — |
| Best Valid | v1.2.2 W03 1회차 0.2768 (2회 중 1회만 VALID) | | | | | | | |
| Submission Candidate | v1.2.2 = 오늘 제출 태그 (22:55 push 성공, 제출 workflow 성공, release v1.2.2) | | | | | | | |

정확 연산 상한(MODEL): 남은 정확 headroom을 모두 합쳐도 < ~10 % → W03 ≈ 0.30. 0.6은 정확 연산으로 불가(W03 floor ~96.5 s @100 % peak,
현실적 MFU에서 ≤ 0.51). 그 이상은 sparse prefill 등 계산량 자체를 줄이는 방법뿐인데 RULE UNCERTAIN → 제출 제외.

## 오늘의 핵심
1. 제출: v1.2.2를 사용자 승인 조건(validate-image 8/8 PASS) 그대로 22:55:25–22:55:33 KST에 push. GHCR digest
   sha256:1fd1ed17…(로컬 이미지 ID와 동일), 제출 workflow run 48317762976 성공, release v1.2.2 22:55:46 KST.
   기록: artifacts/submissions/v1.2.2/push.log, AGENTS.md (커밋 1775236).
2. A100: 15:35 이후 측정 0회 — 400(재고 없음)과 402(잔액이 최소 대여 금액 미만)가 번갈아 나옴(마지막 402: 22:01).
   402는 재고가 잡힌 시점에만 나오므로, 재고가 있어도 잔액에서 막히는 상태로 보입니다. 오늘 만든 v1.2.3 후보는 A100 미측정.
5. 새 위험(22:30 발견, 22:35 보고): 공식 샘플을 warm 단일 실행 기준으로 판정하면 v1.2.2는 INVALID(TTFT 위반 7건, 최악 22.6×).
   cold 기준은 VALID(1.43×). 지금까지 측정한 모든 빌드가 warm 기준에서 실패하며, 평가 측 기준은 공개되지 않음(커밋 01d0c06).
3. 구현(모두 정확 연산, 플래그 뒤): FE-TOK(긴 프롬프트 병렬 토크나이즈), EMB-SO(임베딩 gather를 stream 순서로 비동기화),
   GDN-BV8(vLLM PR #68576 backport). 독립 리뷰 후 강화: EMB-SO 실행 중 실패 → 동기 경로로 자동 전환(요청 오류 0),
   FE-TOK 토크나이저 상태 점검, A100에서 GDN-BV8 비트 동일성 직접 검사(캠페인 19 단계 T).
4. 예산 안전장치: 세션·개발 PC가 죽어도 pod가 생성 + (상한 + 90분)에 반드시 종료(호스트 측 dead-man + pod 측 self-terminate).

## 요구 항목
- 줄인 시간: A100 실측 없음. MODEL: EMB-SO W03 −0.8~−2.5 s(216 s 중), GDN-BV8 −0.2~−0.8 s, FE-TOK 공식 꼬리 −0.15~−0.25 s(추정).
- FLOPs / pairs / HBM: W03 dense 17.21 PF, attention 9.95–11.37 PF, GDN 0.157 PF, q·k pairs 86.78 G, decode 15.87 GB/step.
  오늘 변경은 모두 계산량 0 변화(정확 연산; 순서·타일·CPU 경로만 바뀜).
- Overlap: EMB-SO는 decode step마다 있던 CPU 동기화(D2H → gather → H2D)를 stream 순서 host function으로 바꿔 async 스케줄링의
  한 step 선행을 유지. 대상: graph 사이 idle 0.78 ms/step(profiler on 값, HYPOTHESIS).
- 재계산: 형제 요청 재계산 ~938 토큰/요청(W03 합계 ~46.9K 토큰, ~7 G pairs). JCK가 1,050 → 154 토큰으로 줄일 수 있으나
  vLLM 3곳 수정 필요(1곳은 upstream #66234에서 해결) → 보류.
- Forward 수: W03 prefill-only 28 + mixed 448 + decode-only 4,396 step.
- 용량: KV pool 330 page(350K 토큰, 책 ~2.4권). 용량 대기 57.8 s(26.7 %)가 1순위 병목(RCR-1).
- 임계 경로: 216.3 s = prefill-only 26.1 + mixed 114.1 + 용량 대기 57.8 + 마지막 단독 decode 18.4.
- 새 병목: A100 신규 측정 없음. CPU 경로 분해(dev CPU): 긴 프롬프트 토크나이즈 101.6 ms(공식 꼬리의 주 성분), 기타 ~5 ms.
- 위험: (1) W03 TTFT 경계(9.992× VALID / 10.097× INVALID; burst 전용, 공식은 1.428×). (2) held-out en_sum_next/1/0 정확도 0.2
  (v1.2.1부터 모든 빌드에서 동일, 부하 의존 수치; 사용자 승인 시 수용). (3) 메모리 마진 0.24–0.30 GiB(내부 목표 23.0 미달).
  (4) 평가 GPU A100 40GB 미측정(재고 없음). (5) v1.2.3 코드 A100 미측정. (6) warm 단일 실행 기준이면 공식 샘플 INVALID
  (7건, 최악 22.6×; 같은 책 첫 요청이 prefill 중일 때 도착한 형제 요청; 모든 빌드 공통, 평가 기준 미공개).
- 가장 빠른 제출 가능 버전: v1.2.2.
- GPU 비용: 누적 $20.09(pod 6개, 12.18 h). 오늘 17:02 이후 $0(생성 실패는 무과금). 잔액: 최소 대여 금액 미만(402).

## 31-1 실제 성능 (오늘 A100 전 실행, 실패 포함, 선택 없음)
| 실행 | 워크로드 | QPS | 판정 | 평균 정확도 | 최저(요청) | 위반 | 최악 TTFT | 최악 TPOT | Peak GiB |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| v1.2.2 (oc) 1회차 | W03 | 0.2768 | VALID | 0.9999 | 0.841 (en_sum/5/0) | 0 | 9.992× | 6.276× | 23.760 |
| v1.2.2 (oc) 2회차 | W03 | 0.2742 | INVALID | 1.0023 | 0.936 | 3 | 10.097× | 6.496× | 23.775 |
| v1.2.2 (oc) | 공식 | 0.1082 | VALID | 1.0015 | 0.876 (en_sum/147/0) | 0 | 1.428× | 3.571× | 23.699 |
| v1.2.2 (oc), warm 기준 재판정 | 공식 | 0.1082 | INVALID (SLO만) | 0.9997 | 0.869 | 7 | 22.631× | 8.75× | 23.699 |
| v1.2.2 (oc 없음), warm 기준 재판정 | 공식 | 0.1082 | INVALID (SLO만) | 1.0016 | 0.914 | 7 | 22.659× | 7.25× | 23.699 |
| v1.2.2 (oc 없음) | 공식 | 0.1082 | VALID | 1.0034 | 0.976 | 0 | 1.446× | 3.571× | 23.699 |
| v1.2.2 (oc 없음) | W03 | 0.2560 | INVALID | 1.0014 | 0.925 | 12 | 11.094× | 5.425× | 23.820 |
| κ6 | W03 | 0.2597 | VALID | 0.9999 | 0.888 | 0 | 9.817× | 4.603× | 23.762 |
| κ4 | W03 | 0.2380 | INVALID | 1.0021 | 0.939 | 6 | 10.258× | 6.000× | 23.762 |
| dec2 | W03 | 0.2766 | INVALID | 0.9976 | 0.857 | 16 | 18.362× | 12.768× | 23.740 |
| dec2 | 공식 | 0.1082 | INVALID | 1.0003 | 0.962 | 2 | 1.554× | 18.5× | 24.211 (상한 초과) |
| v1.2.2 (oc) ×2 | held-out h10 | 0.1698 / 0.1677 | INVALID* | 1.0048 / 1.0038 | 0.2 (en_sum_next/1/0) | 45 / 45* | — | 4.15× / 4.27× | 23.781 / 23.756 |
*h10의 SLO 기준은 burst 실행 값이라 참고용. 정확도 0.2는 실제 실패(경계 객관식 답 뒤집힘).

## 31-2 가장 큰 병목 (W03, v1.2.2, 엔진 구간 216.3 s 기준)
| 순위 | 병목 | 임계 경로 비용 | 근거 | 현실적 정확(exact) 이득 | 상태 |
|---:|---|---:|---|---|---|
| 1 | RCR-1 KV 용량 대기 (다음 책이 페이지를 기다리는 decode-only 구간) | 57.8 s (26.7 %) | MEASURED: 차단 구간의 91–96 %가 요약 종료 0.25 s 안에 끝남, 풀 97–99 % | host-streamed prefill 15–45 s (설계 추정), 풀 +8 %는 0 (MODEL) | ROOT CAUSE CONFIRMED |
| 2 | RCR-2 prefill 연산 | ~125 s | MEASURED: GEMM ~80 %, attention 58 % of peak | 5–15 s (커널) | MEASURED |
| 3 | RCR-5 decode step 고정비 (12.2 ms vs 바닥 7.8 ms) | 19–22 s (1·4 안에 포함) | MEASURED: GEMV 92 %; 그래프 사이 idle 0.78 ms/step (profiler on) | 3–9 s | HYPOTHESIS (nsys 미측정) |
| 4 | RCR-3 마지막 요약 단독 decode | 18.4 s | MEASURED | 1–4 s (RCR-5 경유) | ROOT CAUSE CONFIRMED |
| 5 | RCR-4 mixed step 오버헤드 | 15.1 s | MODEL 차감 | 2–4 s | HYPOTHESIS |
| 6 | RCR-6 형제 요청 정체 (유효성) | 7.1 s + TTFT 9.992× / 10.097× | MEASURED | 유효성 마진 | HYPOTHESIS (pin 구현, A100 미측정) |
| 공식 | RCR-8 마지막 요청 지연 | 0.65 s (= 0.1082) | MEASURED | FE-TOK −0.15~−0.25 s (추정), JCK −0.13~−0.20 s (MODEL) | 토크나이즈 비중 CONFIRMED (dev CPU) |

## 31-3 하드웨어 활용도 (A100-SXM4-80GB, prof-prod trace; profiler on 값은 표시)
| 구간 | 지표 | 값 | 기준 대비 |
|---|---|---|---|
| prefill | 문맥 무관부 유효 처리량 | ~214 TFLOPS | 69 % (BF16 312) |
| prefill | cuBLAS GEMM | ~250 TFLOPS | ~80 % |
| prefill | prefix attention (FA2 hdim 256, 7/8 층) | ~182 TFLOPS | 58 % |
| prefill | GPU busy | ~95 % | — |
| decode | GEMV (15.87 GB/step) | 1.87 TB/s | 92 % (2.04 TB/s) |
| decode | KV read (split-KV) | 1.03–1.47 TB/s | 50–72 % |
| decode | step 고정부 | 12.16 ms | 바닥 7.8 ms 대비 +4.4 ms |
| decode | 그래프 사이 GPU idle | 0.78 ms/step (profiler on) | EMB-SO 대상 |
| 하드웨어 카운터 | ncu/nsys | NOT MEASURED (pod 미가동) | — |

## 31-4 메모리 (NVML peak 23.76 GiB, W03)
| 항목 | GiB |
|---|---:|
| driver/context | 0.749 |
| torch live (가중치 15.07) | 15.325 |
| allocator cache (8192-token step 활성값 0.98) | 1.058 |
| KV pool (int8_per_token_head, 330 pages) | 5.564 |
| 기타 device | 1.064 (세부 NOT MEASURED) |
| 합계 / 상한 | 23.76 / 24.00 (마진 0.24; 내부 목표 23.0 미달) |

## 31-5 최적화 성과 (2026-12-09)
| 항목 | 대상 병목 | 정확성 | 검증 | A100 효과 | 상태 |
|---|---|---|---|---|---|
| FE-TOK (병렬 정확 토크나이즈 + renderer 4) | RCR-8 공식 꼬리 | 정확 (토큰 ID 동일) | 퍼즈 8,081 텍스트 0 불일치, 샘플 60/60, InfiniteBench 206; 토크나이저 상태 점검(padding 거부, truncation에 잘리면 fallback) | NOT MEASURED (추정 −0.15~−0.25 s) | 구현, campaign 19 7b |
| EMB-SO (stream-ordered 임베딩 gather) | RCR-5 decode 고정비 | 정확 (행 복사) | 테스트 23/23 (중간 실패 시 slot 보호, 실행 중 실패 → 동기 gather 전환 포함) | NOT MEASURED (MODEL W03 +0.35~1.15 %) | 구현, 7c |
| GDN-BV8 (vLLM PR #68576 backport) | RCR-5 | 비트 동일 | 개발 GPU 6/6 (SM80 분기 강제 비교); A100 자체 비교(BV 32 vs BV 8)는 campaign 19 단계 T | NOT MEASURED (MODEL +0.1~0.35 %) | 구현, 7d |
| 번들 = v1.2.3 후보 (hermes:v1.2.3-rc2, sha256:12a57f17…, 8440adb, 로컬 전용) | — | 정확 | 유닛 111/111, 컨테이너 정확성 36/36(CPU), 개발 GPU 테스트 29/29, dev A/B 출력 4/4 동일·오류 0 (지연 +1.5~4.7 %는 개발 설정의 weight PCIe offload와 고정 순서 때문에 A100 판단 불가) | NOT MEASURED | campaign 19 블록 R(맨 앞) |
| pin (I-16) MODEL 점검 | RCR-6 | — | 보정 모델 27개 격자 모두 효과 0 → 모델에 RCR-6 메커니즘이 없어 판단 불가(문서의 "모델도 동의" 표현 정정) | — | A100 A/B만 판단 가능 |
| kv-paced(incremental) admission MODEL | RCR-1/유효성 | 정확(스케줄링) | 보정 모델: W03 −3.1 % QPS, 최악 TTFT 10.23× → 8.80× (신뢰도 낮음) | NOT MEASURED | burst 대비 TTFT 여유용 후보 (vLLM 변경 필요) |
| pod 예산 안전장치 | 비용 | — | 호스트 dead-man(가짜 pod ID로 404·0 pods 확인) + pod 자체 종료(다음 pod에서 확인) | — | 적용 (생성 + 상한 + 90분에 강제 종료) |
| JCK (junction checkpoint) | RCR-8 재계산 1,050→154 토큰 | FP 순서만 다름 | MODEL | — | 보류 (stock v0.34 경로로는 발동 안 함, vLLM 3곳 수정 필요) |
| 요청 CPU 경로 분해 | RCR-8 | — | dev CPU 측정: HF 토크나이저 101.6–108.1 ms → FE-TOK 23.9 ms(ID 동일), 기타 ~5 ms, detokenizer priming 18.6–19.5 ms(유지) | pod CPU 측정은 campaign 19 단계 T2 | 기록 |
| DSP / ReplaySSM / LL-DCE 확장 | RCR-1 / RCR-5 / RCR-2 | — | 기존 MODEL ±1 % / batch ≥32 전용 / torch.compile 그래프 변경 필요 | — | 제외 |

## 31-6 다음 실행 작업
| 순서 | 작업 | 필요 자원 | 기대 효과 | 조건 |
|---:|---|---|---|---|
| 1 | RunPod 충전 → campaign 19 자동 시작 (단계 T: A100 커널 테스트 → T2: pod CPU의 요청 CPU 경로 → 블록 R: v1.2.2 대조 + 번들 W03·공식·held-out 게이트 ~42분 ≈ $1 → pin A/B, 단일 arm, profiling) | A100 ≤150분 + 설치 ≈ $4 ($1.39/h), 재시도 루프 내일 09:00까지 | v1.2.3 release 판정, W03 TTFT 마진(pin), decode 고정비 원인 | 잔액 충전 (402 지속: 17:02 … 22:01; 400과 교대) |
| 2 | 번들 게이트 통과 시 production 승격 → v1.2.3 빌드 → validate-image → ~23:00 push | 개발 GPU 13 GB 여유 | 공식 꼬리 −0.15~−0.25 s, W03 +0.5~1.5 % (MODEL) | A100 게이트 VALID |
| 3 | pin 3/3 VALID면 v1.2.4 = v1.2.3 + pin | — | burst TTFT 마진 | A100 |
| 4 | nsys로 decode 고정비 원인 확정 → 커널 융합/호스트 작업 제거 | A100 | −0.5~−1 ms/step → W03 +1.2~2.3 % (MODEL) | campaign 19 step 10 |
| 5 | JCK: vLLM KV 관리자 CPU 테스트 → dev 정확성 → A100 | 개발 GPU + A100 | 공식 꼬리 −0.13~−0.20 s, W03 +1~2 % | 정확성 검증 |
| 6 | RCR-7 메모리 마진 결정 (23.76 vs 24 GiB) | — | 마진 0.2 GiB당 −0.5 % QPS | 사용자 결정 |

