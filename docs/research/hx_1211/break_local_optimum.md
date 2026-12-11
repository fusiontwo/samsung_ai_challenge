# HERMES-X 12월 11일 실행 구조 검증

| Build | GPU | Workload | Raw QPS | Valid QPS | Joint SLO | Worst TTFT | Worst TPOT | Accuracy 평균 / 최저 | Peak Memory |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rc11 대조군 | A100 80GB PCIe | T2 60건 | 0.2497 | 미확정¹ | 60/60 | 8.380× | 3.358× | 1.0023 / 0.9090 | 22.785 GiB |
| MTP-W 연구 | A100 80GB PCIe | 동일 T2 | 0.2844 | 미확정¹ | 60/60 | 7.697× | 3.143× | 1.0019 / 0.8547 | 23.277 GiB |
| rc1 | A100 80GB PCIe | 공개 샘플 | 0.1082 | 0 | 59/60 | 2.918× | 11.600× | 1.0034 / 0.9335 | 23.115 GiB |

¹ 동일 Pod의 단독 cold BF16 proxy 기준이다. 해당 연구 회차의 reference에는 39 GiB 설정이 남아 있었다. 최종 후보 검증에서는 이를 제거했다. MTP-W는 규정 확인이 필요한 연구 기능이다. 엔진 합계 9,851→9,853은 1토큰 기동 검사를 포함한다. 실제 workload는 9,850→9,852다. Decode 시간만 생성 토큰 수에 비례한다고 놓은 정규화 모델은 약 0.2844 QPS로 실측과 소수점 넷째 자리까지 같다. [최초 요청별 Gate 및 실측](final_1211.md)

| Rank | Bottleneck | Before | After | Saved Time | Root Cause | Applied Solution |
|---|---|---:|---:|---:|---|---|
| 1 | T2 Prefill 포함 Dense | 74.163초 | NOT MEASURED | NOT MEASURED | 긴 입력에서 동일 BF16 weight를 사용해 projection/MLP 연산을 모두 수행 | 대표 격리 GEMM과 기존 루틴의 조건부 roofline 산출 |
| 2 | T2 Full Attention Prefill | 61.412초 | NOT MEASURED | NOT MEASURED | head dimension 256 GQA의 기존 문맥을 각 새 query가 읽음 | INT8을 그대로 둔 호스트 페이지 비동기 staging과 기존 FA2/LSE 병합을 연결 |
| 3 | T2 Decode 전용 Dense | 49.077초 | NOT MEASURED | NOT MEASURED | 작은 행 수로 반복해서 BF16 weight 읽기. q40에서 active prefill이 용량 때문에 기다리는 동안 51.497초는 decode-only 실행. | 동일 요청 prompt lookup의 실제 짧은 출력 경로를 진단. 병렬 Prefill이 가능하도록 호스트 staging을 별도 구현 |

위 세 kernel 비용은 q41의 배타적 GPU 분류다. q40의 scheduler 51.497초는 세 번째 구간의 일부와 겹칠 수 있으므로 별도 시간 절감으로 더하지 않았다. q41에서 GPU 활성 합집합 235.805초, GPU 비활성 3.474초, GPU span 외부의 클라이언트 구간 0.511초였다. 미분류 단계, `other`와 여러 GPU 분류가 겹친 구간 10.744초를 따로 두면 클라이언트 wall time 239.79초의 95.31%에 GPU 분류 또는 idle 분류가 있다. CPU 동기화 156.629초는 GPU와 겹쳤다. GPU 비활성 구간의 동기화 교집합은 1.673초였다. PCIe copy와 HBM DRAM 트래픽은 서로 다른 계측값으로 관리한다. [Critical Path](../../../results/a100pod/20261211-architecture/critical_path.csv) [명시적 CUDA copy](../../../results/a100pod/20261211-architecture/memory_traffic.csv)

보존된 trace의 `fused_recurrent_gated_delta_rule_packed_decode_kernel`은 이름의 `_pack` 때문에 병합 범주에 들어갔다. GPU inclusive 0.940초로 확인했고 이후 분석기의 분류를 수정했다. 원본 trace로 이 구간의 배타적 합계를 재계산해야 한다. 이번 Top 3에는 영향이 없다.

### 실행 구조 비교

- **대형 GPU 커널 교체.** 7,616행 실제 BF16 GEMM 대표 격리 성능은 216.7–240.1 TFLOP/s다. 현재 연산량에서 A100 피크 312 TFLOP/s를 완전히 사용한다고 가정한 정도의 차이는 Prefill Dense에서 17–23초다. 동일 형상의 FA2 165–178 TFLOP/s 결과에 같은 계산을 적용하면 26–29초다. 두 값은 각각 독립된 조건부 headroom이며 end-to-end 개선 추정에 합산하지 않았다. 대표 형상의 `M`, `N`, `K` 및 연산량과 실측 TFLOP/s를 기록했다. [GEMM roofline](../../../results/a100pod/20261211-architecture/kernel_roofline.csv) [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- **공동 실행.** 7,616행 Prefill과 4개 Decode의 A100 멀티스트림 격리 조합은 전체 실행을 713.03→652.34ms로 줄였지만 Decode step은 9.86→28.71ms로 늘었다. SLO 보호를 위해 이 조합을 후보에 넣지 않았다. 공개 POD의 원리를 적용하더라도 실제 per-token-head INT8 scale 및 GDN 상태와 혼합 실행이 보존돼야 한다. [공동 실행 간섭](../../../results/a100pod/20261211-architecture/execution_interference.csv) [POD-Attention](https://arxiv.org/abs/2410.18038)
- **호스트 상주 Prefill.** 활성 Decode의 KV는 GPU에 둔다. 이미 도착한 다음 Prefill의 과거 KV를 pinned host에서 2개 GPU 버퍼로 교대 적재하고, INT8 값과 FP32 scale을 기존 FA2 호출 직전에 복원한다. 기존 LSE 병합 순서와 causal suffix를 유지한다. 요청이 Decode 단계에 진입할 때 전체 필요 KV를 게시하므로 GPU 용량을 확보해야 한다. 10개 T2 producer를 모두 호스트에 둔 7,616행 모델은 읽기 179.65 GB, 최종 restore 19.99 GB, D2H 기록 19.99 GB이며 측정 PCIe 속도에 대입한 직렬 전송 비용은 14.16초다. 실제 packing과 실행 중첩은 이 계산에서 빠져 있다. [호스트 전송 모델](../../../results/a100pod/20261211-architecture/host_prefill_budget.json) [LayerKV](https://arxiv.org/abs/2410.00428) [HeadInfer](https://arxiv.org/abs/2502.12574) [Exact LSE merge](https://docs.flashinfer.ai/tutorials/recursive_attention.html)

보존된 T2 엔진 요청 로그에서 실제 첫 prefix hit를 적용하면 두 실행 모두 1,238,317개 prompt 토큰과 85,985,697,716개의 논리 causal pair를 가진다. 기동 검사 1개 토큰을 제외했다. 이상적 exact trie와 비교하면 33,524개 초기 중복, 1.0278× 토큰, 1.0464× 논리 pair다. Preemption은 0이다. 마지막 레이어 제거, masked tile 및 reject된 speculative 연산을 포함하는 하드웨어 실행 FLOP과 HBM traffic amplification은 별도 계측이 필요하다. 순수 GPU 하한은 정확한 고전 행렬곱을 가정할 때 82.08초이며 decode·GDN·전송은 빠져 있다. 75초를 맞추려면 이 가정에서 2.21 PFLOP 이상을 추가로 줄여야 한다. [연산 증폭](../../../results/a100pod/20261211-architecture/compute_amplification.json) [조건부 계산 하한](../../../results/a100pod/20261211-architecture/prefill_budget.json)

### 계측 경로

Nsight Systems 2025.6.3에서 CUDA, NVTX, OSRT를 캡처해 SQLite로 export했다. RTX 5080의 195,840문맥·7,616행 단일 레이어에서 408.94 MB의 H2D는 중앙값 7.56ms 동안 GPU 계산과 겹쳤고, copy-only 구간은 0.16ms였다. 깨끗한 synthetic 실행은 245.86→246.73ms였으며 resident KV와 staging KV의 할당량은 425.95→161.81 MB였다. 공개 입력을 바꾸지 않은 A100 T2 절감값은 아직 없다. [RTX 5080 측정](../../../results/a100pod/20261211-architecture/rtx5080-final.json) [GPU launch shape](../../../results/a100pod/20261211-architecture/kernel_shape_histogram.csv)

진단 코드가 스케줄러, 입력 준비, model forward, output 처리 및 CPU 토큰화 범위를 표시한다. 3건의 RTX 5080 functional 실행에서 HTTP 오류 0건, 계획 NVTX 17개, 대응한 완료 NVTX 15개를 확인했다. 캡처 종료 시점과 겹친 2개는 구간 산출에서 제외했다. 계획에는 요청별 신규 토큰·context·cache hit·draft·GPU 페이지와 모델 예측을 넣었다. 전체 A100 실행의 반복별 GDN state와 CUDA graph 모드 등 추가 metadata는 미계측이다. Nsight Compute가 GA100에 표시하는 DRAM, Tensor Core, L2 및 scoreboard metric 이름을 확인했다. A100 provider에서 DRAM 하드웨어 카운터는 확보하지 못했다. [개발 장비 실행 trace](../../../results/a100pod/20261211-architecture/rtx5080_engine_trace.json) [Nsight Systems SQLite schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

### A100 80GB PCIe 재측정

공개 샘플에서 실패한 동일 71,128토큰 입력은 cold BF16 5회와 rc1 혼합 부하 포함 7회에서 응답 네 토큰이 모두 일치했다. 첫 엔진 출력부터 마지막 엔진 출력은 cold reference에서 53.67–53.98ms, rc1에서 51.59–54.71ms였다. 클라이언트 TPOT는 각각 2.06–5.55ms, 0.53–5.18ms였다. Reference의 첫 detokenizer 처리에 37.29–48.11ms가 걸렸다. 가장 빠른 reference의 첫 텍스트 이후 완료까지 6.17ms였다. 최근 실패 회차의 0.5ms/token과 차이가 크다. 이 진단에서는 별도 GPU 처리 지연 악화를 재현하지 못했다. rc1의 가장 큰 TPOT 5.18ms는 이전 0.5ms reference를 적용하면 10.36×다. SSE 처리나 생성 설정은 변경하지 않았다. [동일 요청의 타임스탬프 및 출력 일치 여부](../../../results/a100pod/20261211-architecture/short_path_timing.csv)

Prompt lookup 진단은 262,144토큰에 필요한 KV 4.32 GiB 중 3.95 GiB만 할당할 수 있어 기동에 실패했다. CUDA Graph allocation은 대조군 0.26 GiB, lookup 0.62 GiB였고 transient 예약은 0.98→1.12 GiB였다. 모델 최대 문맥을 유지한 상태에서 CUDA Graph를 줄인 새 로컬 이미지 rc3을 별도 검증 대상으로 만들었다.

호스트 페이지 staging의 대표 195,840문맥·7,616행은 A100에서 131.28→131.47ms였고 KV 할당은 423.19→160.68 MB였다. 256행에서는 6.57→16.89ms여서 짧은 chunk에는 적합하지 않았다. 6개 형상 중 3개에서 attention bit 비교가 실패했고 같은 resident FA2를 반복했을 때도 결과가 달랐다. 이 세 형상 모두 staging으로 복원된 K·V는 해당 resident K·V와 segment별로 일치했다. 195,840·7,616 형상의 최대 출력 오차는 0.01062였다. FA2 반복 차이의 원인과 전체 모델 품질은 추가 검증 대상이며 host-backed 경로는 제출 이미지에 넣지 않았다. [A100 대표 형상 측정](../../../results/a100pod/20261211-architecture/a100_pcie_host_prefill.json)

첫 진단 Pod에서 Hugging Face manifest 조회가 일시 실패했다. 재시도 후 원래 체크포인트의 shard 해시를 확인했다. 모델 준비 스크립트는 조회를 제한적으로 재시도하고 기존 manifest에는 성공한 결과만 설치하도록 수정했다. q43 Pod는 15분 1초 사용 후 종료했으며 GPU 비용은 시간당 $2.09 기준 약 $0.52다.

### 최대 문맥을 유지한 Prompt lookup

rc3은 `max_num_seqs` 16과 CUDA Graph capture size 상한 64로 262,144토큰을 지원하는 조건에서 기동했다. A100 기동 시간은 355초, Graph pool 0.17 GiB, KV 4.52 GiB였다. 7개 진단 응답은 이전 BF16과 모두 일치했고 Triton 항목 266→266, GPU peak 22.557 GiB였다. 동일 SKU의 별도 Pod에서 엔진 생성 구간 중앙값은 rc1 54.33ms, rc3 43.09ms였다. 공개 샘플의 이전 0.5ms proxy를 대입한 5.0ms 한도는 7/7이었다. 0.8×의 4.0ms는 5/7, 0.7×의 3.5ms는 1/7이었고 최악 TPOT는 4.333ms였다. 따라서 rc3은 전체 release suite에 들어가지 않았다. 측정된 개선은 GPU 생성 구간의 11.24ms이며 T2 QPS는 미측정이다. [타임스탬프](../../../results/a100pod/20261211-architecture/short_path_timing.csv) [짧은 요청 판정](../../../results/a100pod/20261211-architecture/short_path_screen.json)

rc3의 진단 당시 집계는 draft 1,713개 중 65개를 채택했으며 위치별 채택률은 8.1%, 2.5%, 0.9%였다. 이 분포에 근거해 한 개만 제안하는 rc4를 준비했다. 공개 T2 응답에 대한 offline token replay에서는 한 개 제안의 target forward 감소 여지가 약 14.1%였으며, 이 값에는 GPU 비용·runtime acceptance·스케줄링이 들어 있지 않다.

rc4도 262,144토큰 설정으로 기동했으며 시작 시간 265초, peak 22.586 GiB, 런타임 Triton 항목 242→242였다. 응답은 7/7이 BF16과 일치했다. 엔진 생성 구간 중앙값은 41.90ms였으나 최악 TPOT는 5.056ms였다. 이전 0.5ms proxy로 10×, 0.8×, 0.7× sensitivity를 계산하면 각각 6/7, 6/7, 5/7이다. 실제 생성이 빨라졌지만 rc1의 짧은 요청 SLO 실패를 완전히 해결하지 못했다. 110분 최종 검증용 예산은 사용하지 않았다. [진단 판정](../../../results/a100pod/20261211-architecture/short_path_screen.json) [단일 draft T2 모델](../../../results/a100pod/20261211-architecture/prompt_lookup_model_k1.json)

A100에서 고정 7,616 query rows와 3개 key 길이의 직접 FA2는 출력 및 LSE 반복 차이가 0이었다. 반면 host staging을 제외한 resident SEG-FA2에서 동일한 버퍼를 재사용한 5회 반복 모두 기준 실행과 달랐다. 차이가 난 출력은 1,404–2,038개였고 최대 절대 오차가 0.02696이었다. A100에서 관측한 변동은 기존 resident 경로에서도 발생했다. [A100 고정 입력 반복](../../../results/a100pod/20261211-architecture/a100_fa2_repeat.json)

### SEG-FA2 병합 결함 수정

같은 65,280토큰 문맥의 resident 실행에서 K/V 복원, 각 FA2 출력 및 LSE는 GPU에서 반복 간 모두 일치했다. 첫 병합도 일치했고 두 번째 segment의 병합 출력에서 처음 766–1,022개 값이 달라졌다. `_merge_kernel`에서는 CTA의 여러 warp가 한 LSE 값을 읽는다. 한 warp가 자기 출력을 계산한 뒤 같은 주소를 먼저 덮어쓸 수 있었다. 모든 warp가 기존 LSE를 사용해 출력을 계산할 때까지 CTA 내 barrier로 scalar overwrite를 정렬했다. 계산식과 segment 순서는 유지했다. [수정 전](../../../results/a100pod/20261211-architecture/a100_lse_before.json) [수정 후](../../../results/a100pod/20261211-architecture/a100_lse_after.json)

수정 후 A100에서 4회 반복의 모든 단계별 차이가 0이었다. Host-backed 경로는 대표 4개 형상 모두 resident 출력과 비트 단위로 같았다. 195,840문맥·7,616행 한 레이어는 resident 134.58ms, staged 139.44ms였다. GPU KV 할당이 423.19→160.68 MB로 줄었고 PCIe H2D 418.66 MB가 추가됐다. 256행에서는 6.57→23.86ms로 늘어 전송을 숨기기 어려웠다. 서버의 KV ownership 및 Decode 전환은 이 작은 실험의 범위 밖이다. 전체 T2에서 제거된 시간과 유효 QPS는 미측정이다. [수정 후 A100 형상별 측정](../../../results/a100pod/20261211-architecture/a100_pcie_host_prefill_fixed.json)

추가 승인 후 진단용 A100은 총 35분 13초 사용했고 계산 기준 추정 비용은 $1.23이다. 이 진단의 마지막 Pod는 14:04:37 KST에 종료했고 API로 Pod 0개를 확인했다. 추가 진단 40분 중 4분 47초가 남았다. 40GB PCIe 재고는 네 진단 세션에서 확보하지 못했다. A100은 측정·컴파일·프로파일링·검증 중에만 사용하고 종료를 API에서 확인하는 원칙을 프로젝트 `AGENTS.md`와 로컬 메모리에 저장했다.

### 제출 상태

rc1의 공개 샘플 Gate는 FAIL이다. rc3과 rc4는 제한된 같은 요청 진단의 출력과 메모리 기준을 충족했으며, 역사적 reference의 0.8× latency screen에서 실패했다. rc5(`8f2e6e4`, `sha256:94fe9a2bba0c331e404cbb88776110361ac892e4864bdc1c3f1a1ab4d648cb36`)에는 검증한 LSE 병합 수정만 패키징했다. 동일 이미지의 RTX 5080 dev 설정에서 `validate-image` 9/9, 오프라인 기동 127초 및 재기동 49초를 확인했다. [기존 Release Gate](../../../results/a100pod/20261211-architecture/release_gate.json) [rc5 개발 장비 검증](../../../results/a100pod/20261211-architecture/rc5_dev_validate.json) [실측 실행 시간 차이](../../../results/a100pod/20261211-architecture/optimization_waterfall.csv)

### rc5 실물 이미지 최종 판정

| Build | GPU | Workload | Raw QPS | Valid QPS | Joint SLO | Worst TTFT | Worst TPOT | Accuracy 평균 / 최저 | Peak Memory |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| rc5 | A100 80GB PCIe | T2 60건 동시 도착 | 0.2478 | 0.2478¹ | 60/60 | 8.419× | 3.127× | 1.0031 / 0.9567 | 22.701 GiB |
| rc5 | A100 80GB PCIe | 공개 샘플 | 0.1082 | 0 | 59/60 | 3.482× | 11.667× | 1.0026 / 0.9666 | 23.115 GiB |

¹ 같은 Pod의 uncapped BF16/BF16 단독 cold reference와 비교한 대회 기준의 로컬 판정이다. 실제 평가 장비 대상 수치는 미측정이다.

T2는 242.17초, 생성 9,638토큰, 오류·preemption·런타임 JIT 각각 0건이다. 0.9×·0.8×·0.7× Reference에서 각각 60/60·54/60·42/60이다. 0.8×에서 놓친 6건은 같은 prefix 계열이며 TTFT가 원인이다. 0.8 QPS 달성에는 167.17초를 추가로 줄여야 한다. [T2 요청별 결과](../../../results/a100pod/20261211-rc5-final/release-burst/request_slo_breakdown.csv)

공개 샘플은 554.38초, 생성 9,836토큰, 오류·런타임 JIT 0건이다. `en_sum_blank/114/1`의 4토큰 응답에서 Reference 0.3ms/token 대비 3.5ms/token이 걸렸다. 이 요청의 TTFT는 341.2ms이고 정확도는 Reference와 일치했다. 최초 텍스트 이후 수신 완료까지의 허용 9.0ms를 약 1.5ms 초과했다. 이번 clean execution에는 단계별 GPU부터 SSE까지의 계측을 넣지 않았으므로 그 초과분의 발생 위치는 미확인이다. [공개 샘플 요청별 결과](../../../results/a100pod/20261211-rc5-final/release-official/request_slo_breakdown.csv)

rc5의 공개 샘플 빈 캐시 기동은 202초, Reference 60건은 1,205.25초였다. A100 40GB PCIe 재고를 확보하지 못해 80GB PCIe에서 동일 OCI 레이어와 설정을 검증했다. A100은 파일별 레이어 적용 방식으로 실행했고, Docker 격리는 RTX 5080에서 검증했다. 공개 샘플의 SLO 실패로 T2 반복, 독립 holdout, 반환 요청, 지속 무재사용 workload는 생략했다. 따라서 rc5 제출 Gate는 FAIL이며 GHCR 제출 없이 검증을 종료했다. [최종 Release Gate](../../../results/a100pod/20261211-rc5-final/release_gate.json)

Pod는 14:15:59 KST에 시작해 14:58:23 KST에 종료했다. 최종 검증용 110분 중 42분 24초를 사용했고 시간당 $2.09로 계산한 GPU 비용은 약 $1.48이다. 인증된 API에서 연결된 계정의 Pod가 모두 0개임을 확인했다. [A100 실행 기록](../../../results/a100pod/20261211-rc5-final/ledger.tsv)

### 아키텍처 후속 검증

- **BF16 GEMM dispatch.** 큰 MLP의 M=7,616, N=24,576, K=4,096에서 RTX 5080 단일 호출은 14.49→14.99ms였다. 비교는 cuBLAS와 cuBLASLt 우선 설정으로 동일한 BF16 입력과 출력 버퍼에서 실행했다. 12개 형상의 출력은 비트 단위로 일치했다. 측정값에 레이어별 횟수를 곱한 대형 GEMM 합은 994.0→1,015.4ms였다. T2 시간을 단축할 근거를 확보하지 못해 현행 dispatch를 채택했다. [격리 GEMM 실측](../../../results/a100pod/20261211-architecture/bf16_blas_dispatch_rtx5080.json) [cuBLASLt](https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api)
- **INT8 KV 직접 복원.** 현재 SEG-FA2는 context segment당 K/V를 한 번 복원한다. 새 Triton 경로는 Query 타일마다 해당 페이지를 직접 읽고 FP32 scale 적용과 BF16 변환 후 online softmax로 전체 causal 구간을 처리한다. 무작위 물리 페이지 순서, 비정렬 causal 경계, 마지막 레이어 행 일부를 포함한 5개 형상에서 허용 오차를 통과했다. 가장 큰 형상에서 한 레이어가 259.47→388.20ms로 늘었다. 반복되는 tile-local 복원과 달라진 행렬곱 실행 구조를 각각 분리 계측할 필요가 있다. A100 T2 개선으로 이어질 근거를 확보하지 못했다. [직접 복원 실측](../../../results/a100pod/20261211-architecture/fused_prefill_rtx5080.json) [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- **CPU의 INT8 KV attention.** 기존 KVX AVX2 worker pool에 per-token-head INT8 scale을 지원하는 계산을 추가했다. CPU가 하나의 195,840토큰 요청에서 K/V 407.35MB를 읽는 데 Ryzen 7 9800X3D 8스레드로 레이어당 8.68ms가 걸렸다. 4,313토큰의 두 개 이상 split에서 float64 기준 최대 output/LSE 차이는 각각 2.16e−7 및 6.66e−7이었다. 8개 레이어 직렬 합인 69.44ms는 모델값이며 PCIe와 동시 실행은 미측정이다. 전체 prefix를 CPU에서 처리하는 방식은 이 개발 장비의 대역폭에서 기존 15.5ms decode 단계보다 비쌌다. 평가 장비의 양쪽 EPYC 소켓에서 소량 KV만 떼어 내는 방식의 임계 경로 절감은 미측정이다. [CPU 실측](../../../results/a100pod/20261211-architecture/pth_cpu_attention_dev.json) [NEO](https://arxiv.org/abs/2411.01142)
- **스케줄러 예측 여유.** Decode, Prefill, Mixed의 최근 양의 예측 잔차에서 각각 P95를 구해 chunk 허용 시간과 진행 중 step 비용에 적용했다. 단독 Cold Reference 추정치에는 실행 지연을 섞지 않았다. 실제 정책을 돌린 시뮬레이션에서 1% stall 가정의 T2는 공동 통과 162/180을 유지했지만 0.8×에서 114→108건으로 줄었다. T5의 최악 TPOT는 7.42→9.92×였다. 이 조건에서 안전성이 약해져 후보에 포함하지 않았다. [시뮬레이션](../../../results/a100pod/20261211-architecture/slo_tail_margin_model.csv)

체크포인트 헤더의 BF16 행렬 248개에서 `2 × M × N × K`를 다시 합산했다. 마지막 레이어에서 필요한 KV projection과 sampling 행만 포함하면 Dense 16.1856 PFLOP다. Exact trie에서 계산한 QK/PV 9.4243 PFLOP를 더하면 25.60996 PFLOP다. A100의 dense BF16 피크 312 TFLOP/s를 적용한 82.08초는 이 연산 분해의 조건부 하한이다. 측정 GPU에서도 mask 및 tile padding의 실제 실행 FLOP과 HBM 하드웨어 읽기 양은 확보하지 못했다. [행렬 헤더 기반 산출](../../../results/a100pod/20261211-architecture/prefill_budget.json) [NVIDIA A100 사양](https://www.nvidia.com/en-us/data-center/a100/)

Nsight Systems 2025.6.3의 RTX 5080 functional trace에서 Scheduler 계획, CUDA Graph dispatch, GPU launch와 engine commit을 13회 모두 동일 ID로 연결했다. FULL Graph가 11회였고 실제 commit은 18토큰이었다. 21개 SSE frame의 전달 시작과 반환 시각을 각각 기록했다. A100의 전체 T2에서는 기존 Kineto trace에서 분류한 구간을 썼다. RTX 5080 trace는 계측 기능 검증에 사용했다. [RTX 5080 SQLite 분석 결과](../../../results/a100pod/20261211-architecture/nvtx_iteration_rtx5080.json) [Nsight Systems SQLite](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

RTX 5080에서 65,280문맥과 7,616행의 attention kernel을 Nsight Compute로 각각 replay했다. 분할 FA2의 attention 호출 3개 합계에서 DRAM 읽기는 564.67MB였고 직접 복원 커널에서는 319.83MB였다. Tensor Core active 비율은 분할 호출마다 88.64–89.65%, 직접 복원은 65.10%였다. 분할 측정 범위는 attention 호출 3개이며 별도 복원과 merge는 kernel 카운터 범위 밖이다. A100 hardware counter는 미측정이다. [RTX 5080 커널 카운터](../../../results/a100pod/20261211-architecture/prefill_ncu_rtx5080.json)

rc5에 포함된 FlashInfer 0.7.3의 BatchPOD API는 head dimension을 인자로 받는다. K/V scale 인자는 scalar이고 I-14는 각 token과 KV head마다 별도 FP32 scale이 필요하다. 현재 인터페이스에서 이 표현을 직접 전달할 수 없으므로 비교한 공동 실행은 기존 CUDA 스트림 격리 실험까지다. [FlashInfer POD API](https://docs.flashinfer.ai/api/pod.html)
