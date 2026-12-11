# HERMES-X 요청 지연 및 커널 재계측

## 공개 샘플과 짧은 응답

rc6 `sha256:28aca4bc…`는 A100 80GB PCIe에서 같은 Pod의 요청별 uncapped BF16/BF16 cold reference와 비교했다. 60/60이 TTFT와 TPOT를 모두 통과했고 오류는 0건이다. Valid QPS는 0.1082, 최악 TTFT와 TPOT는 3.126배와 5.571배다. 평균·최저 정확도 비율은 1.0028·0.9236, NVML 장치 피크는 23.117 GiB다. Reference의 0.8배와 0.7배 민감도에서도 각 60/60을 통과했다. 빈 캐시 기동은 331초였고 Triton 캐시 항목은 242→242였다. [공개 샘플 게이트](../../../results/a100pod/20261211-rc6-final/release-official/final_gate.json)

| 공개 요청 `en_sum_blank/114/1` | rc5 | rc6 |
| --- | ---: | ---: |
| 텍스트 출력 토큰 | 4 | 4 |
| TTFT | 341.2 ms | 318.2 ms |
| Client completion | 351.8 ms | 320.2 ms |
| 첫 텍스트 이후 완료 | 10.6 ms | 2.0 ms |
| 반올림된 client TPOT | 3.5 ms/token | 0.7 ms/token |

두 clean 실행의 client 텍스트 해시는 같다. 두 값은 서로 다른 Pod에서 측정했다. 실제 마지막 target forward가 줄어든 근거는 같은 진단 Pod에서 설정을 교차 적용한 네 반복이다. 기존 경로에서는 첫 텍스트 수신 뒤 7.09–8.06 ms가 CUDA copy-event 대기에 남았다. CUDA event로 측정한 종료 forward는 12.78–12.84 ms, 이후 sampling은 약 1.16 ms였다. 대기와 device span은 중첩된다. 신규 1토큰 검증 경로에서는 최초 SSE 전에 EOS 확정이 끝났고 네 반복의 client tail은 1.90–2.15 ms였다. EOS와 client 텍스트는 같은 target model에서 검증됐다. [µs 단위 원장](../../../results/a100pod/20261211-tpot-clock/request_tpot_breakdown.csv) · [디버깅 기록](short_response_forensics.md) · [rc6 요청별 게이트](../../../results/a100pod/20261211-rc6-final/release-official/request_slo_breakdown.csv)

0.3 ms/token은 최초 SSE 텍스트부터 HTTP 응답 완료까지의 관측 구간을 세 텍스트 간격으로 나눈 원래 cold proxy의 값이다. 당시에는 client 관측 전에 몇 개의 델타가 처리됐는지 기록하지 않았다. 반복 진단의 같은 요청 BF16 reference는 3.76–4.32 ms/token이고, 이번 release Pod에서는 2.6 ms/token이었다. 기존 0.3 ms/token도 그대로 비교하면 rc6의 배율은 2.33배다. 다른 5토큰 응답 `en_sum_blank/14/1`은 기존 proxy 기준 7.8배이고, 같은 Pod 기준 5.571배다. [원래 reference를 포함한 요청별 비교](short_response_forensics.md)

## T2의 KV 대기

과거 rc11 계열 T2의 book 147 producer는 첫 workload prefill 기준 118.338초에 처음 스케줄됐다. 이전 prefill-only는 19.082초, mixed는 61.583초, KV-paced decode는 31.744초, 그 밖의 정책상 decode-only는 5.929초다. producer를 스케줄한 뒤 첫 engine output까지 mixed 16.435초, KV-paced 6.070초, KV-admission 0.016초였다. 이 합은 각 구간을 한 번씩 세며 다른 요청과 중첩된 mixed 연산의 요청별 GPU 귀속은 남겨 둔다. 입력 토큰 수가 이 실행에서 유일한 producer를 engine lifecycle과 연결했다. [단계별 page 기록](../../../results/a100pod/20261211-profile-audit/t2_producer_page_intervals.json)

31.744초 중 21.055초는 업데이트 이후 자유 페이지가 6–8개였다. 그 시점의 자유 페이지 전체를 고정 decode 예약만으로 설명할 수 있는 노출은 0.115초였다. 이는 업데이트 이후 snapshot의 상계다. 해당 prefilling 요청의 다음 chunk와 lookahead에 필요한 실제 물리 페이지, 남겨야 할 sibling 상태, GDN/Conv 슬롯, 실행 중인 decoder가 완료·fence 이후에만 돌려주는 블록을 함께 확인해야 한다. 이전 raw trace의 `outstanding_prefill_pages`는 전체 남은 프롬프트 요구량이다. 새 상세 진단은 각 allocator 호출이 계산한 whole-sequence·chunk 페이지 수와 rejection 단계, 스케줄 전후 GDN 페이지, decode 종료 후 해제 가능한 독점 페이지, waiting·parked 순서를 저장한다. [관측된 간격 CSV](../../../results/a100pod/20261211-profile-audit/bubble_intervals.csv)

## GPU 임계 구간과 연구 결과

별도 A100 80GB PCIe T2 GPU trace에서 장치 구간 239.279초의 활동 합집합은 235.805초, 비활동은 3.474초다. 분류하지 못한 활동은 4.310초다. Prefill을 포함한 단계에서 Dense GEMM 74.163초와 Full Attention Prefill 61.412초가 관측됐다. 단계 귀속이 없는 Dense 6.339초는 이 수치에서 제외했다. HBM 및 SM80 카운터는 미측정이다. [GPU 구간과 출처](../../../results/a100pod/20261211-profile-audit/critical_path.json) · [컴포넌트 분해](../../../results/a100pod/20261211-profile-audit/component_breakdown.csv) · [operator 표](../../../results/a100pod/20261211-profile-audit/operator_breakdown.csv)

| Prefill 작업 | GPU 관측 시간 | 조건부 최소 | 낙관적 차이 |
| --- | ---: | ---: | ---: |
| Dense BF16, 마지막 레이어의 필요한 행만 계산하는 하한 | 74.163 s | 51.877 s | 22.286 s |
| Dense causal QK/PV, 마지막 레이어의 필요한 행만 계산하는 하한 | 61.412 s | 30.206 s | 31.206 s |

82.083초는 체크포인트의 필요한 Dense BF16과 causal QK/PV FLOP을 합해 A100의 dense BF16 312 TFLOP/s로 나눈 값이다. 정확한 prefix trie 공유를 가정하며 GDN, softmax, DMA와 decode 비용은 별도로 든다. 60건을 0.8 QPS로 처리하는 75초보다 길기 때문에 이 연산 분해를 유지하면 커널 가속만으로 목표를 달성할 수 없다. 다른 합법 계산 분해의 하한은 이 계산의 범위 밖이다. [체크포인트 산술](../../../results/a100pod/20261211-architecture/prefill_budget.json) · [NVIDIA A100 데이터시트](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)

Full Attention의 상위 커널은 head dim 256, Query tile 128, KV tile 64인 FA2 두 형태다. 두 형태의 누적 관측 시간은 57.940초와 3.472초다. 기존 RTX 직접 dequant 경로는 DRAM read를 줄였으나 Tensor Core active가 65.10%로 내려갔고 큰 shape의 latency는 악화됐다. 이 경로는 채택 기준을 충족하지 않았다. 분할 복원과 LSE 병합을 제거할 수 있다고 가정해도 약 2.02초의 GPU 시간이 해당된다. [FA2 연구](https://arxiv.org/abs/2307.08691) · [기존 NCU 결과](../../../results/a100pod/20261211-architecture/prefill_ncu_rtx5080.json)

Dense 연구에서는 가장 많은 prefill 논리 FLOP을 차지한 MLP gate/up의 BF16 GEMM과 SiLU를 register epilogue로 결합했다. RTX 5080에서 M=7,617, N=24,576, K=4,096의 stock CUDA activation 경로와 비교했다. Nsight Systems의 알려진 CUDA dependency chain은 14.176→13.524ms, 재생 없는 CUDA event 반복 중앙값은 15.127→13.907ms였다. Nsight Compute의 DRAM read/write 합은 3.450→1.908GB다. Stock GEMM과 fused kernel의 Tensor Core active는 97.85%와 97.75%, registers/thread는 230과 140이다. 같은 합성 shape의 CUDA 활성화 단계와 실제 vLLM MLP 객체의 개발 GPU 테스트에서 출력이 비트 단위로 일치했다. Native compiler activation에는 BF16 rounding 경계가 달라 기존 경로를 사용한다. A100의 모델 전체 정확도·startup JIT·유효 QPS 및 SM80 counter는 미측정이다. [RTX 5080 반복 A/B](../../../results/a100pod/20261211-profile-audit/packed_swiglu_rtx5080_ab.json) · [RTX 5080 GPU 카운터와 의존성](../../../results/a100pod/20261211-profile-audit/packed_swiglu_rtx5080_counters.json) · [CUTLASS dual GEMM](https://github.com/NVIDIA/cutlass/blob/main/examples/45_dual_gemm/dual_gemm.cu)

## 재현 도구와 관측 범위

`research/hx-admission-1211`에는 KV decision 진단, decode 성장량 기반 reserve 실험, 과거 요청별 대기 분해가 있다. `research/hx-prefill-kernels-1211`의 profile bundle은 11개 CSV·JSON을 생성하고 측정별 출처를 별도로 기록한다. CUDA correlation 및 stream order로 구성한 DAG는 개별 이벤트가 남아 있는 새 Nsight SQLite에서 계산한다. 보존된 전체 T2에는 GPU 합집합과 그룹별 요약이 있어 GPU 이벤트 간 DAG는 미측정으로 남겼다. [기존과 신규 실행 증거](../../../results/a100pod/20261211-profile-audit/)

## rc6 T2 및 제출 검증

| A100 80GB PCIe 검증 | Valid QPS | Joint SLO | 최악 TTFT / TPOT | 정확도 평균 / 최저 | 장치 피크 |
| --- | ---: | ---: | ---: | ---: | ---: |
| rc5 T2 | 0.2478 | 60/60 | 8.419× / 3.127× | 1.0031 / 0.9567 | 22.701 GiB |
| rc6 T2 | 0.2676 | 60/60 | 8.266× / 3.857× | 1.0010 / 0.9316 | 22.766 GiB |

두 실행은 각각 같은 Pod의 uncapped cold proxy로 판정했다. Makespan은 242.17→224.22초였고 생성 토큰은 9,638→9,086개였다. 측정된 Valid QPS 차이는 +0.0198이다. 출력 토큰 수가 552개 달라 makespan 차이 전체를 실행 가속으로 귀속할 수 없다. rc6는 preemption, 런타임 Triton 컴파일 및 요청 오류가 각각 0건이었다. [rc5 T2](../../../results/a100pod/20261211-rc5-final/release-burst/request_slo_breakdown.csv) · [rc6 T2 게이트](../../../results/a100pod/20261211-rc6-final/release-burst/final_gate.json)

0.8×에서 공동 SLO 54/60, 0.7×에서는 42/60이다. 0.8×를 놓친 여섯 요청은 rc5와 같은 book 147이다. 차이가 가장 큰 rc6 요청에서 7× 내에 들어오려면 20.95초를 추가로 줄여야 한다. rc6 clean T2에는 allocator trace가 들어 있지 않아 이전 31.74초가 그대로 남았는지는 미측정이다. 동일 4토큰 요청의 T2 tail은 rc5 약 2.7ms, rc6 약 7.2ms였고, rc6 TTFT는 80.835초였다. 공개 샘플의 2.0ms는 이 부하에서 재현되지 않았다. [요청별 TTFT·TPOT](../../../results/a100pod/20261211-rc6-final/release-burst/request_slo_breakdown.csv)

독립 5토큰 요청의 동일 진단 Pod A/B에서 cold tail은 33.58→20.59ms, prefix 재사용은 33.06→22.98ms였다. 독립 문서도 절감이 있었으나 2ms 수준은 관측되지 않았다. 문제의 4토큰 요청과 요약을 동시에 낸 실험에서는 11.01→2.15ms였고, 짧은 출력 열 건의 텍스트와 재인코딩 토큰은 같았다. 긴 요약 하나는 출력 길이가 바뀌었다. 독립 holdout, T5, T8 및 T2 반복은 내부 게이트 중단으로 rc6 실물 검증 결과가 없다. [진단 분해](short_response_forensics.md) · [전체 제출 게이트](../../../results/a100pod/20261211-rc6-final/release_gate.json)

A100 40GB PCIe는 재고가 없었다. 검증 Pod는 16:11:14–16:58:14 KST에 켰고 정상 종료 뒤 세 인증 항목 모두 Pod 0개였다. 앞선 provider 기동 실패 7분 19초를 합하면 이 최종 검증 배정 사용량은 54분 19초, $2.09/h 기준 약 $1.89다. 승인된 67분 36초 중 약 13분 17초가 남았다. [실행 원장](../../../results/a100pod/20261211-rc6-final/ledger.tsv)

## 147번 문서의 공통 TTFT 지연

두 A100 80GB PCIe 실행의 prefix hold 로그에서 첫 producer 순서는 5 → 134 → 32 → 39 → 114 → 48 → 86 → 147 → 43 → 14였다. 과거 자세한 trace에서는 처음 prefill한 시점을 기준으로 147번 producer가 118.338초에 스케줄됐다. 119,680토큰의 KV와 GDN checkpoint가 사용 가능하다는 pin 관측은 137.578–137.586초 사이에 나왔고, 다섯 consumer는 138.716초에 스케줄됐다. producer의 첫 engine output은 140.858초였고 consumer는 140.858–141.145초였다. 이 기록은 CPU의 관측 시점을 제공한다. 정확한 GPU kernel 시작과 완료 시점은 해당 기록에서 분리하지 못했다. [요청별 lifecycle](../../../results/a100pod/20261211-profile-audit/prefix-family-147/family_requests.csv) · [엔진 이벤트와 KV 스냅샷](../../../results/a100pod/20261211-profile-audit/prefix-family-147/engine_resources.csv)

과거 producer가 처음 스케줄되기 전의 31.744초 KV-paced 구간 중 나머지 요청의 첫 엔진 출력과 완료를 기준으로 5·134번 문서가 함께 decode 중인 시간은 11.077초, 32·39·114는 10.679초, 48·114는 6.377초였다. 114번 producer는 112.645초에 엔진 완료로 기록됐다. 다음 단계에서 관측된 자유 페이지는 7개였다. 이 끝 시각에 반환된 페이지를 식별하려면 실제 allocator 이벤트와 fence 완료를 연결해야 한다. 단계별 CSV에는 이전 단계와 이후 단계의 free 수, 해당 시점의 whole-prompt 요구량 및 남은 prefill 페이지가 기록된 경우에 한해 들어 있다. [의존성과 페이지 관측](../../../results/a100pod/20261211-profile-audit/prefix-family-147/family_summary.json)

rc6에서는 119,680토큰을 pin했을 때 273개 중 자유 페이지가 35개였다. 다섯 consumer가 같은 prefix를 재사용했고 대기 구간은 pin 이후 스케줄까지 네 건 1.0초, 한 건 2.3초였다. 첫 client 토큰은 여섯 건 모두 136.625–137.503초 안에 도달했다. 0.8배 reference를 통과하려면 개별 요청에서 3.79–4.39초, 7배 안전 기준을 충족하려면 20.41–20.95초가 더 필요하다. 과거 producer의 약 118초 대기와 rc6에서 직접 관측한 consumer 지연의 크기 차이로 공통 prefix를 시작하기 전의 경로를 우선한다. Clean rc6의 31.744초 재현 및 그 내부의 정확한 GDN·페이지 해제 귀속은 별도 계측 대상이다. [rc6 pin 기록과 고객 측 시각](../../../results/a100pod/20261211-profile-audit/prefix-family-147/family_summary.json)

### Causal scheduling 정책 비교

현재 rc6의 EDF·prefix deferral·chunk banking과 네 가지 실행 구조를 동일한 입력과 동일 seed에서 비교했다. T2의 입력 길이, 요청별 상한 및 실제 도착 간격을 재생했다. 정책은 큐에 들어온 요청의 입력과 현재 런타임 상태를 사용한다. 실제 EOS 위치 대신 모델이 seed별로 뽑은 종료 길이가 시뮬레이션 환경에서만 소비된다. T2 TTFT에는 rc6의 관측 cold reference를 대입했고 TPOT에는 합성 참조를 썼다. SSE와 n-gram 수락은 모델링 범위 밖이다.

| 정책 | T2 평균 makespan | T2 최악 TTFT | T2 공동 통과 0.8× / 0.7× |
| --- | ---: | ---: | ---: |
| rc6 EDF | 258.84 s | 9.560× | 204/240 · 145/240 |
| Least-slack-time-first | 258.84 s | 9.560× | 204/240 · 145/240 |
| Prefix-family-aware | 258.84 s | 9.560× | 204/240 · 145/240 |
| Memory-cost-aware admission | 258.84 s | 9.560× | 204/240 · 145/240 |
| Time-budgeted prefill | 261.62 s | 9.724× | 204/240 · 145/240 |

순서를 바꾼 T2에서 least-slack과 family 정책은 0.8배 공동 통과를 216/240에서 210/240으로 줄였다. 독립 문서 T8에서도 229/240에서 220/240으로 감소했다. Memory-fit은 실제 whole-prompt 검사와 overcommit credit 뒤에도 앞 요청이 막히고, 대체 요청의 page·state와 추정 완료 시간이 들어맞는 경우에만 순서를 바꾼다. 273개 페이지의 원래 T2에서는 개선이 없었다. 모든 T5 변형의 0.7배 공동 SLO는 240/240이었다. 이 네 정책은 제출 후보 선정 조건을 충족하지 못했다. [16개 paired 시나리오의 요청별 결과](../../../results/a100pod/20261211-profile-audit/prefix_policy_replay.json)

물리 페이지를 24개 늘리는 가상 arm은 T2 평균 11.07초를 줄였고 0.8배 통과를 204/240에서 216/240으로 높였다. 48개를 늘려도 최악 TTFT는 8.902배였으며 216/240에 머물렀다. 추가 페이지가 실제 24 GiB 내에 들어가는지와 end-to-end 효과는 검증하지 않았다. 기존 KV 압력 감지로 decode pacing을 강화한 두 arm도 원래 T2의 TTFT와 통과율에서 악화됐다. 고정 reserve를 성장량 기반으로 바꾼 RTX 5080 합성 A/B에서 양쪽 8/8 완료, 0 오류, 짧은 출력과 모든 finish reason은 일치했다. 긴 출력 하나의 텍스트 해시는 달라 해당 경로도 연구용으로 유지했다. [페이지 수와 pacing 민감도](../../../results/a100pod/20261211-profile-audit/kv_capacity_policy_sensitivity.json)

### Full Attention 작업공간의 별도 검증

LSE 동기화 수정이 들어간 SEG-FA2에서 RTX 5080으로 GPU resident와 pinned host staging을 비교했다. 119,680 컨텍스트와 7,616개 query 형태에서 단일 레이어의 KV 할당은 264.78→160.68 MB, CUDA event 중앙값은 161.71→162.06 ms였으며 결과는 비트 단위로 같았다. 이 형상에서 여덟 레이어가 같은 두 슬롯과 CUDA event를 재사용하도록 구현했다. 고정된 checkpoint 네 개를 교대로 검증한 모든 출력이 resident 결과와 동일했다. 별도 슬롯 대비 staging 할당은 1,158.68→144.84 MB, 단계 전체 H2D는 2.046 GB였다. 반복 중앙값 차이는 1291.86→1283.32 ms였다. 이 수치는 staging이 이미 필요한 경로의 작업공간 비교다. rc6 전체 메모리 또는 A100 처리량 개선으로 환산하지 않았다. [Host staging 계측](../../../results/a100pod/20261211-profile-audit/host_prefill_rc6_rtx5080.json) · [공유 staging CUDA event 및 출력 검증](../../../results/a100pod/20261211-profile-audit/shared_host_staging_rtx5080.json)

이전 GPU archive의 operator 표에서 `fused_recurrent_gated_delta_rule_packed_decode_kernel` 0.940초가 attention pack에 포함된 것을 찾아 C09로 수정했다. Kernel별 누적 시간의 분류를 갱신했고, 개별 이벤트가 없는 과거 구간의 exclusive 합은 그대로 보존했다. 분리된 C08 대표 커널은 chunk recurrence 1.601초, chunk output 1.283초, causal convolution 0.890초다. 기존 BV8 경로의 CUDA 출력과 recurrent state를 RTX 5080에서 네 batch shape로 교차 검증하는 테스트는 6/6 통과했다. 이 구간의 A100 hardware counter는 미측정이다. [교정한 operator 표](../../../results/a100pod/20261211-profile-audit/operator_breakdown.csv)

## rc6 A100 allocator 및 fence 재계측

별도 승인으로 A100 80GB PCIe에서 rc6와 같은 모델·스케줄링 설정으로 T2를 계측했다. 공개 clean T2와 입력 해시 60개가 모두 같았다. 계측 이미지 `sha256:0a374e147b8d…`는 진단 모듈과 로깅 설정을 추가했다. 259초에 준비됐고 3,244개 스케줄링 결정, 3,242개 대응 output step, 물리적 반환 61건을 저장했다. 승인된 시간 내에 종료하여 부하 요청의 엔진 완료는 53건까지 관측했으며 147번 여섯 건은 모두 남았다. 전체 client 결과와 독립 holdout은 확보하지 못했으므로 진단 실행의 Valid QPS와 SLO를 산출하지 않았다. [진단 provenance](../../../results/a100pod/20261211-rc6-ttft-diagnostic/diagnostic_provenance.json)

| 엔진 이벤트 | 첫 workload 스케줄 기준 | 관측 자원 |
| --- | ---: | --- |
| 114번 요약의 CUDA fence 이후 KV 반환 | 113.082 s | 자유 페이지 5 → 104 |
| 48번 요약의 CUDA fence 이후 KV 반환 | 114.662 s | 자유 페이지 87 → 191 |
| 147번 producer가 처음 실행을 요청한 스케줄러 결정 | 120.950 s | 156개 중 whole-prompt 검사 117개, 첫 3,264토큰 chunk에 9개 요구 |
| 147번 producer 최초 스케줄 기록 | 120.955 s | 물리 자유 156 → 143, GDN 페이지 12 → 18 |
| 119,680토큰 prefix를 다섯 consumer가 사용할 수 있다는 CPU 관측 | 142.303–142.311 s | 물리 자유 38개, 전체 273개 |
| 다섯 consumer 최초 스케줄 | 142.914 s | 모두 해당 prefix에서 재개 |
| 여섯 요청의 첫 엔진 출력 | 144.183–145.129 s | 두 blank와 producer가 첫 구간에서 출력 |

99개와 104개 반환은 CUDA fence와 동일 물리 페이지 ID 집합으로 원 요청을 연결했다. 직전 여러 step의 GDN 페이지 수, reclaimable prefix 페이지, 전체 메모리 검사, 실제 chunk 검사와 실패한 요청은 iteration별로 저장했다. 147번 producer는 첫 시도 전까지 해당 요청의 실제 할당 거부가 한 건도 없었다. 마지막 104개 반환부터 첫 시도까지 6.288초 동안 이미 실행 중이던 86번 문서 prefill에만 스케줄된 토큰을 관측했다. 첫 시도 당시의 117개 요구량과 물리 자유 페이지로 이전 모든 iteration의 실행 가능성을 소급 판정할 수 없다. [할당 시도와 상태](../../../results/a100pod/20261211-rc6-ttft-diagnostic/family/producer_iteration_decisions.csv) · [실제 블록 반환](../../../results/a100pod/20261211-rc6-ttft-diagnostic/family/kv_page_events.csv)

Producer 최초 스케줄 전 120.955초에는 prefill-only 25.093초, prefill·decode 혼합 62.513초, 앞서 입장한 prefill의 KV-paced decode 29.186초, 그 밖의 decode 정책 4.163초가 있다. 이전 trace의 31.744초와 같은 종류의 대기를 현재 rc6에서 다시 관측했다. n-gram verify가 한 요청에 여러 토큰을 스케줄하므로, 단순 토큰 수로 prefill을 구분하지 않고 dispatch 당시의 요청 상태를 사용했다. FIFO 순서의 3,242개 스케줄과 output step에서 총 토큰 수가 일치했고 async launch 시간 귀속은 엔진 타이머로 보정했다. 이 분해는 관측 구간의 분류이며 29.186초를 줄일 수 있다고 가정할 근거는 없다. [엔진 단계별 분해](../../../results/a100pod/20261211-rc6-ttft-diagnostic/family/engine_step_attribution.csv)

실패의 공통 구간은 147번 producer가 자기 prefill을 시작하기 전이다. 그 뒤 다섯 consumer는 사용 가능한 prefix를 관측한 후 약 0.602초 내에 같은 iteration에서 스케줄됐다. 6.288초를 다른 요청에 비용을 옮기지 않고 전부 없앤다는 가상 계산에서도 clean T2의 147번 최악 TTFT는 약 7.89배다. 7배 안전 기준에 도달하려면 이전 문서들의 KV-paced 실행 시간을 줄이거나 GPU prefill 비용을 낮추는 작업이 함께 필요하다. [요청별 엔진 타임라인](../../../results/a100pod/20261211-rc6-ttft-diagnostic/family/rc6_family_engine_summary.json)

두 진단 Pod의 배정 시간은 각각 3분 41초와 10분 45초였다. 첫 Pod의 provision 단계는 HTTP 409에서 진행되지 않았다. 두 번째 trace를 최종 수집하고 17:35:40 KST에 종료했다. 총 14분 26초의 GPU 시간은 시간당 $2.09 기준 약 $0.50이다. 종료 뒤 인증 항목 세 개에서 Pod 0개를 확인했다. 최종 이미지 검증용 13분 17초는 이 진단에 쓰지 않았다. [실행 및 종료 원장](../../../results/a100pod/20261211-rc6-ttft-diagnostic/diagnostic_provenance.json)
