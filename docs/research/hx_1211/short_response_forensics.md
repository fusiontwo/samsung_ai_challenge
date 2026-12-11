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

## T2 TTFT 위험

Rc5의 0.8× 민감도에서 실패한 6건은 모두 book 147이다. TTFT는 143.855–144.091초, 단독 cold는 17.088–17.184초였다. 8×를 모두 통과하려면 같은 요청 중 가장 큰 초과분인 7.160초를 줄여야 한다. 각 요청을 7× 이내로 제한하려면 최대 24.248초의 절감이 필요하다. 한 book의 6건은 0.24초 안에 첫 텍스트를 받았다. 이전 rc11 계열 trace에서도 첫 텍스트는 141.43–141.73초에 몰렸다. 해당 trace의 전체 workload에서 prefill이 KV 용량 때문에 진행되지 않은 동안 decode-only 단계는 51.5초였다. rc5의 깨끗한 T2에는 요청별 admission 및 prefill 시작 타임스탬프가 없어서 51.5초를 book 147의 대기 시간으로 귀속할 수 없다. [rc5 T2 개별 판정](../../../results/a100pod/20261211-rc5-final/release-burst/request_slo_breakdown.csv) [rc11 계열 engine trace](../../../results/a100pod/20261211-mtpw/w03s-base/critical_path/critical_path.md)

## MTP-W reference 설정 감사

39 GiB 값은 런타임에 적용됐다. vLLM에 전달된 `--gpu-memory-utilization`은 0.479였고 현재 uncapped 설정은 0.9다. BF16 weight 및 KV, cold prefix 초기화 조건과 최대 문맥 262,144는 같았다. 레거시에서 사용 가능 KV는 21.02 GiB 및 657,930토큰, uncapped에서는 54.39 GiB 및 1,741,915토큰이다. 각각 최대 길이 단독 요청에는 충분했다. KV pool 크기가 달라졌으며 개별 요청의 실행 시간 동등성은 미검증이다. MTP-W의 0.2844는 Raw QPS로 유지한다. 대회 규정에서 이 구현에 적용되는 제한 draft window와 vocabulary의 허용 여부도 확인되지 않았다. [39 GiB run](../../../results/a100pod/20261211-mtpw/ref-cold/provenance.json) [uncapped run](../../../results/a100pod/20261211-rc5-final/release-ref/provenance.json) [규정 행 4c](../../compliance_matrix.md)
