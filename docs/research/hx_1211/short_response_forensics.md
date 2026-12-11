# 공개 샘플 4토큰 응답 분석

| Build | GPU | Workload | Raw QPS | Valid QPS | Joint SLO | Worst TTFT | Worst TPOT | Accuracy 평균 / 최저 | Peak Memory |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| rc5 | A100 80GB PCIe | 공개 샘플 | 0.1082 | 0 | 59/60 | 3.482× | 11.667× | 1.0026 / 0.9666 | 23.115 GiB |
| rc5 | A100 80GB PCIe | T2 | 0.2478 | 0.2478 | 60/60 | 8.419× | 3.127× | 1.0031 / 0.9567 | 22.701 GiB |
| MTP-W | A100 80GB PCIe | T2 | 0.2844 | 미확정 | 레거시 기준 60/60 | 7.697× | 3.143× | 1.0019 / 0.8547 | 23.277 GiB |

T2 Valid QPS 0.2478은 같은 Pod의 단독 uncapped Cold BF16 reference와 비교한 대회 기준 로컬 판정이다. [rc5 판정](break_local_optimum.md#rc5-실물-이미지-최종-판정)

## 최초 실패 기록

`en_sum_blank/114/1`은 입력 100,081토큰, 출력 4토큰이다. 다음 세 실행의 응답 텍스트 SHA-256이 모두 같았다.

| 실행 | TTFT | E2E | E2E − TTFT | Client TPOT |
|---|---:|---:|---:|---:|
| rc5 공개 샘플 | 341.2ms | 351.8ms | 약 10.6ms | 3.5ms/token |
| 같은 Pod BF16 단독 cold | 13,166.7ms | 13,167.7ms | 약 1.0ms | 0.3ms/token |
| rc5 T2 | 75,235.9ms | 75,238.6ms | 약 2.7ms | 0.9ms/token |

판정에 사용한 TPOT를 기준으로 첫 텍스트 이후 허용 구간은 9.0ms이고 rc5는 10.5ms로 초과했다. 원본 `requests.jsonl`의 TTFT와 E2E는 각각 0.1ms 단위로 반올림된 값이다. 두 열의 차이로 구한 약 10.6ms와 1.0ms의 비율은 반올림된 TPOT 판정과 다르다. 공식 client는 처음 빈 값이 아닌 `choices[0].text`를 처리할 때 첫 텍스트를 기록하고, HTTP body를 끝까지 읽고 응답 context를 나간 다음 완료를 기록한다. 원래 실행에는 GPU 토큰 commit과 개별 SSE 타임스탬프가 없었다. [공개 샘플 요청별 판정](../../../results/a100pod/20261211-rc5-final/release-official/request_slo_breakdown.csv) [T2 요청별 판정](../../../results/a100pod/20261211-rc5-final/release-burst/request_slo_breakdown.csv) [공식 client](https://github.com/AISystemChallenge/2627/blob/ef2c45b33f88582ecc296211ed95f9ffb8bc8eb6/client/bench.py)

rc11의 이전 공개 샘플 세 실행에서 같은 요청의 4토큰 TPOT는 3.9, 3.9, 3.3ms/token이고, 당시 BF16 단독 cold는 4.3ms/token이었다. rc11과 rc5는 동일한 SLO scheduler 구현과 설정을 쓴다. rc5의 서빙 시작 시 커널 warmup 및 SEG-FA2의 warp 간 LSE 갱신 순서가 달라졌다. rc11의 과거 측정에서도 rc5와 같은 수준의 TPOT가 있었으므로 이미지 차이와 과거 reference 차이를 교차 대조한다.

## rc5 재현에서 확인한 지연

| 재현 조건 | 최초 텍스트→완료 | 최초 텍스트→종료 토큰 확정 | 이후 IPC·API·SSE·완료 |
|---|---:|---:|---:|
| 단독, cold prefix | 10.041ms | 7.374ms | 2.667ms |
| 단독, prefix 재사용 | 11.288ms | 8.545ms | 2.743ms |
| 다른 요약 생성과 동시 실행 | 11.014ms | 8.123ms | 2.891ms |
| 동일 book 6건, 원래 상대 도착 간격 | 4.111ms | 1.372ms | 2.739ms |

네 실행 모두 텍스트 토큰을 4번 확정한 뒤 다음 forward에서 tokenizer의 문장 종료 토큰을 확정했다. 앞의 세 재현에서 GPU 토큰 readout은 클라이언트 첫 텍스트 시점 이후 7.125–8.294ms에 끝났고 스케줄러 확정 자체에는 0.261–0.279ms가 걸렸다. 최초 detokenizer 호출이 CPU를 45.96–52.28ms 사용하면서 이미 진행 중인 후속 decode와 겹쳤다. 최초 detokenizer의 단독 CPU 실험에서도 프롬프트 100,081토큰 조건의 첫 호출 중앙값은 15.14ms였고 이후 세 호출 합은 0.004ms였다. 마지막 처리 구간에서 detokenizer는 0.001ms 미만, ASGI의 `[DONE]` 전송 호출은 0.033–0.040ms였다. ASGI 반환과 client EOF 사이에는 TCP loopback 및 client 실행이 함께 포함된다. GPU readout 계측은 기존 CUDA event 대기와 결과 회수의 CPU 시간 범위이며 GPU 커널 단독 시간에는 해당하지 않는다.

기존 9.0ms 예산으로 재현 단독 2회와 요약 동시 실행은 각각 약 1.04ms, 2.29ms, 2.01ms 초과했다. 원래 실패 회차의 커널 및 SSE 타임스탬프는 복구할 수 없었으나 같은 입력으로 초과 구간을 재현하고 종료 forward를 기다리는 위치를 확인했다. 별도 book 39의 5토큰 응답에서도 종료 토큰 확정 전 대기가 30.56–30.96ms로 post-first 구간을 지배했다. [진단 산출물](../../../results/a100pod/20261211-tpot-clock/)

동일 Pod의 BF16 uncapped 단독 cold 3회에서 4토큰 응답 TPOT는 3.761–4.318ms/token이었다. 첫 엔진 출력에서 종료 토큰까지는 54.898–55.198ms, 첫 detokenizer CPU는 42.13–43.82ms였다. BF16 실행에서도 종료 토큰은 첫 텍스트 수신 시점보다 8.777–10.226ms 늦게 확정됐다. 과거 레퍼런스 0.3ms/token은 이번 반복에서 재현되지 않았다. 같은 진단의 참조값을 적용하면 rc5 측정 4건은 10×를 모두 충족한다. 원래 공개 샘플의 판정은 59/60이고, 과거 기준으로 본 짧은 출력의 민감도는 계속 검증한다.

같은 Pod와 계측의 rc11 대조에서 단독 2회, 요약 혼합, 동일 book 도착 간격 순으로 최초 텍스트부터 완료까지 11.781, 11.482, 12.701, 5.457ms였다. rc11도 첫 텍스트가 발생한 뒤 마지막 forward가 진행됐다. 동일 Pod에서 얻은 가장 빠른 BF16 기준 3.761ms/token 대비 rc11 최대 1.126×, rc5 최대 약 1.00×였다. 과거 기준의 9.0ms 예산에서는 두 이미지 모두 4회 중 3회 초과했다. 7배 기준의 6.3ms를 맞추려면 계측한 rc5의 세 초과 사례에서 3.741–4.988ms를 줄여야 한다. 이 A/B에서는 rc5 변경으로 인한 재현 가능한 악화를 관측하지 못했다.

서버 계측을 끈 동일 rc5와 client 진단의 네 실행은 13.713, 8.281, 12.159, 2.012ms였다. 서버 계측 유무와 관계없이 9.0ms 초과를 재현했고 유무에 따른 차이는 조건마다 방향이 달랐다. 같은 book 간격 재현에서 계측을 켠 rc5는 최초 CPU detokenizer가 단독 실행보다 약 6ms 길었으나 GPU 생성 span은 56.55ms로 약 0.24ms 범위에 있었다. API collector는 emitter가 아직 큐를 소비하지 않은 경우 이미 생성된 델타를 합친다. 첫 텍스트가 관찰될 때 더 많은 모델 연산이 끝나 있으면 같은 생성 span에서도 client TPOT는 작아진다. 과거 0.3ms/token이 나온 실행의 원래 phase별 계측은 없으므로 당시의 정확한 델타 집계 횟수와 CPU 시간을 역산할 수 없다.

추가 rc5 단독 2회는 기존 copy-event 동기화와 device event를 분리했다. 최초 텍스트 이후 완료는 10.183–11.218ms다. 종료 forward의 CUDA event span은 12.779–12.840ms, 뒤따르는 LM head를 포함한 샘플링 span은 1.161–1.163ms다. 기존 CUDA copy-event 호출은 CPU에서 10.800–10.858ms를 기다렸고 최초 텍스트 후 남은 부분은 7.088–8.065ms였다. 이 CUDA 대기는 이미 진행 중인 GPU 실행 및 출력 복사에 종속되므로 GPU 시간과 합산할 수 없다. Readout에서 CUDA 대기를 제외한 CPU 비용은 7.9–8.7µs, 해당 step의 scheduler는 176–216µs, 확정은 266–297µs다. GPU event span은 해당 stream의 실행 구간을 측정하며 커널 전용 합집합과 CPU 스케줄링을 별도 하드웨어 trace로 나누지는 않았다. [Device event run](../../../results/a100pod/20261211-tpot-clock/rc5-device-clock/)

같은 CUDA 계측의 BF16 단독 cold 추가 2회도 첫 엔진 출력부터 종료 확정까지 54.701–54.836ms, 종료 forward 12.526ms와 샘플링 1.165ms였다. Client TPOT는 4.198–4.276ms/token이었다. 계측을 추가한 뒤에도 앞선 BF16 세 반복과 범위가 겹친다. 원본 이벤트는 monotonic nanosecond 단위로 저장했고 공개 요청 기준 배율과 이번 반복의 최솟값에 대한 배율을 요청별 표에 기록했다. [요청별 µs 분해와 배율](../../../results/a100pod/20261211-tpot-clock/request_tpot_breakdown.csv)

## 종료 forward를 앞당긴 수정 후보

| 조건 | rc5 첫 텍스트→완료 | 1토큰 검증 후보 | 절감 |
|---|---:|---:|---:|
| 4토큰, 단독 cold prefix | 10.041ms | 1.900ms | 8.141ms |
| 4토큰, 단독 prefix 재사용 | 11.288ms | 2.006ms | 9.283ms |
| 4토큰, 요약과 동시 실행 | 11.014ms | 2.153ms | 8.861ms |
| 4토큰, 동일 book 원래 상대 도착 간격 | 4.111ms | 2.023ms | 2.088ms |
| 독립 5토큰, 단독 cold prefix | 33.583ms | 20.590ms | 12.993ms |
| 독립 5토큰, 단독 prefix 재사용 | 33.056ms | 22.982ms | 10.075ms |

같은 요청의 입력과 현재 생성 토큰에서 2–4그램으로 후보 한 토큰을 제안하고 BF16 Target이 검증한다. 4토큰 사례에서 두 토큰을 하나의 실행에서 확정해 출력 packet이 5→4개로 줄었다. 종료 토큰도 그대로 생성됐으며 최초 엔진 출력부터 종료 확정까지 56.297–56.790ms에서 42.437–43.827ms로 줄었다. 수정 후보의 네 번 모두 종료 토큰이 최초 텍스트보다 먼저 확정돼 이후 GPU 결과 대기가 0ms였다. 과거 0.3ms/token에 대한 7배 판정은 1/4→4/4, 최악 2.39배로 6.3ms 예산에서 4.15ms를 남겼다. 5토큰 사례는 절감 이후에도 마지막 토큰 확정 전 대기가 17.87–20.39ms였으며 합성한 0.3ms/token을 적용할 근거는 없다.

같은 probe의 출력 128토큰 이하 10건은 클라이언트 텍스트와 재인코딩 토큰 ID가 대조군과 모두 같았다. 요약 하나는 990→1,056토큰으로 바뀌었다. 후보 arm의 peak는 22.637 GiB, Triton cache 항목은 269→269였다. Arm은 rc5 바이너리에 별도 설정을 적용했다. Production 후보 rc6는 rc5의 시작 시 예열을 보존했고, 동일 n-gram 검증과 graph 크기 제한을 이미지에 포함했다. 실제 rc6 이미지의 정확도, 최대 문맥, 모든 workload의 SLO 및 Valid QPS는 완전한 release 검증에서 판정한다. [실험 설정](../../../configs/experiments/a100/exp_v135_short_lookup_one.yaml) [진단 실행](../../../results/a100pod/20261211-tpot-clock/rc5-lookup-clock/)

별도 승인된 40분 진단에서 A100 80GB PCIe Pod는 15:27:40–16:00:43 KST에 사용했다. 33분 3초, 시간당 $2.09 기준 약 $1.15다. 40GB PCIe는 재고를 확보하지 못했다. 별도의 최종 이미지 검증 잔여 67분 36초에서 이번 비용을 차감하지 않았다. [실행 원장](../../../results/a100pod/20261211-tpot-clock/ledger.tsv)

## T2 TTFT 위험

Rc5의 0.8× 민감도에서 실패한 6건은 모두 book 147이다. TTFT는 143.855–144.091초, 단독 cold는 17.088–17.184초였다. 8×를 모두 통과하려면 같은 요청 중 가장 큰 초과분인 7.160초를 줄여야 한다. 각 요청을 7× 이내로 제한하려면 최대 24.248초의 절감이 필요하다. 한 book의 6건은 0.24초 안에 첫 텍스트를 받았다. 이전 rc11 계열 trace에서도 첫 텍스트는 141.43–141.73초에 몰렸다. 해당 trace의 전체 workload에서 prefill이 KV 용량 때문에 진행되지 않은 동안 decode-only 단계는 51.5초였다. rc5의 깨끗한 T2에는 요청별 admission 및 prefill 시작 타임스탬프가 없어서 51.5초를 book 147의 대기 시간으로 귀속할 수 없다. [rc5 T2 개별 판정](../../../results/a100pod/20261211-rc5-final/release-burst/request_slo_breakdown.csv) [rc11 계열 engine trace](../../../results/a100pod/20261211-mtpw/w03s-base/critical_path/critical_path.md)

그 rc11 계열 T2에서 첫 workload prefill이 시작된 뒤 book 147 producer의 최초 schedule까지 118.34초가 지났다. 앞선 prefill 포함 step이 80.67초, KV 용량으로 앞선 prefill이 막힌 decode-only step이 31.74초, 기타 정책과 겹친 decode-only step이 5.93초였다. Producer가 처음 schedule된 뒤 첫 토큰까지 22.52초에서 mixed execution은 16.43초, KV 용량 때문에 prefill이 막힌 decode-only는 약 6.09초였다. 재사용 요청 5건은 producer의 최초 schedule보다 20.38초 후에 처음 schedule됐고 각각 GPU prefix 119,680토큰을 재사용했다. 호스트 복원과 preemption은 0회였다. 최초 prefill 이전 CPU tokenization 및 정확한 API 도착부터의 대기는 이 trace에 별도 시계 기준이 없다. 구간들은 같은 벽시계 구간에 대한 분해라 여러 요청 시간을 합산하지 않았다. [Archived step trace](../../../results/a100pod/20261211-mtpw/w03s-base/critical_path/steps.csv)

## Dense와 Attention의 후속 측정 대상

고정 체크포인트의 248개 BF16 행렬을 vLLM의 packed projection에 대응했다. 내역은 32개 레이어의 MLP 2개씩, GDN 24개 레이어의 3개씩, Full Attention 8개 레이어의 2개씩 반영해 152개 operator다. 같은 T2 rc11 계열의 실제 scheduler step으로 `M`을 집계했다. Prefill을 포함한 191단계에서 padding 이전 `M=7,616/7,617/7,618`은 Dense의 논리 연산량 59.65%를 차지한다. 전체에서 MLP gate/up 7.979 PFLOP, down 3.990 PFLOP, GDN qkvz 2.992 PFLOP다. 이 표에는 packed operand size와 source 기준 호출 추정이 있으며, 실제 CUPTI 호출별 시간·workspace·HBM 바이트에는 추가 계측이 필요하다. [행렬과 operator 대응](../../../results/a100pod/20261211-architecture/dense_checkpoint_operator_map.csv) [스케줄러 형상과 논리 연산량](../../../results/a100pod/20261211-architecture/dense_scheduler_shapes.csv)

보존된 A100 trace에서 Full Attention Prefill 61.412초는 주로 head-dim 256, Query tile 128, KV tile 64인 FA2 kernel 두 형태에서 관측됐다. Masking template이 다른 두 형태의 inclusive 시간은 57.940초와 3.472초였다. INT8 복원 0.833초와 LSE 병합 1.190초를 모두 제거해도 약 2.02초의 GPU 구간이다. 큰 절감에는 QK/PV를 수행하는 주 FA2 kernel의 실행 시간이나 실제 필수 작업을 줄여야 한다. 82.08초 조건부 하한은 exact trie, 마지막 레이어의 필요한 row만 계산, dense BF16 312 TFLOP/s를 적용한 값이다. [GPU trace 요약](../../../results/a100pod/20261211-exact/t2-timeline/gpu_timeline.json) [하한 및 연구용 대안](break_local_optimum.md)

## MTP-W reference 설정 감사

39 GiB 값은 런타임에 적용됐다. vLLM에 전달된 `--gpu-memory-utilization`은 0.479였고 현재 uncapped 설정은 0.9다. BF16 weight 및 KV, cold prefix 초기화 조건과 최대 문맥 262,144는 같았다. 레거시에서 사용 가능 KV는 21.02 GiB 및 657,930토큰, uncapped에서는 54.39 GiB 및 1,741,915토큰이다. 각각 최대 길이 단독 요청에는 충분했다. KV pool 크기가 달라졌으며 개별 요청의 실행 시간 동등성은 미검증이다. MTP-W의 0.2844는 Raw QPS로 유지한다. 대회 규정에서 이 구현에 적용되는 제한 draft window와 vocabulary의 허용 여부도 확인되지 않았다. [39 GiB run](../../../results/a100pod/20261211-mtpw/ref-cold/provenance.json) [uncapped run](../../../results/a100pod/20261211-rc5-final/release-ref/provenance.json) [규정 행 4c](../../compliance_matrix.md)
