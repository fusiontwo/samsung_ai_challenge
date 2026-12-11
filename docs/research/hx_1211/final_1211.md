# HERMES-X 12월 11일 검증 기록

| Build | GPU | Workload | Raw QPS | Valid QPS | Joint SLO | Worst TTFT | Worst TPOT | Accuracy 평균 / 최저 | Peak Memory |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rc11 | A100 80GB PCIe | T2, 60건 동시 도착 | 0.2537 | 0.2537 | 60/60 | 8.32× | 7.75× | 1.001 / 0.941 | 22.75 GiB |
| MTP-W 설정의 대조군 | A100 80GB PCIe | 같은 T2 | 0.2497 | 0.2497¹ | 60/60 | 8.380× | 3.358× | 1.0023 / 0.9090 | 22.785 GiB |
| MTP-W | A100 80GB PCIe | 같은 T2 | 0.2844 | 0.2844¹ | 60/60 | 7.697× | 3.143× | 1.0019 / 0.8547 | 23.277 GiB |
| v1.3.5-rc1 | A100 80GB PCIe | 공식 공개 샘플 | 0.1082 | 0 | 59/60 | 2.918× | 11.600× | 1.0034 / 0.9335 | 23.115 GiB |
| v1.3.5-rc1 | A100 80GB PCIe | 독립 홀드아웃 T10 | 0.0883 | 0.0883 | 54/54 | 1.691× | 5.000× | 1.0006 / 0.9379 | 23.115 GiB |
| v1.3.5-rc1 | A100 80GB PCIe | Prefix 재사용 없는 지속 부하 T8 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |

¹ 각 요청을 단독 cold 실행한 동일 Pod BF16/BF16 Official-like Proxy Reference로 평가했다. 이 실험의 Reference에는 24 GiB 상한을 적용하지 않았으며 실험 당시 legacy 구성의 39 GiB 예산이 남아 있었다. 이후 검증 구성에서 이 예산을 제거했다. v1.3.0의 공식 57%를 일으킨 상세 실행 조건은 확인되지 않았다.

## 동일 pod에서 비교한 실행 시간

| 구간 | rc11 설정 | MTP-W | 실측 차이 |
|---|---:|---:|---:|
| Client makespan | 240.26초 | 210.99초 | −29.27초 |
| Prefill 포함 단계 | 154.54초 | 154.57초 | +0.03초 |
| Decode만 수행한 단계 | 85.21초 / 5,403회 | 55.24초 / 3,011회 | −29.97초 / −2,392회 |
| 실제 prompt 계산 | 1,238,318토큰 | 1,238,318토큰 | 0 |
| GPU prefix 재사용 | 5,951,360토큰 | 5,951,360토큰 | 0 |
| Preemption / 재계산 | 0 / 0 | 0 / 0 | 0 |
| KV GPU→CPU 전송 | 21,156,626,432바이트 | 21,173,927,936바이트 | +17,301,504바이트 |
| KV CPU→GPU 복원 | 0바이트 | 0바이트 | 0 |
| 생성 토큰, 엔진 기준 | 9,851 | 9,853 | +2 |

Prefill 포함 단계는 Target Prefill과 Draft Prefill을 모두 포함한다. MTP-W에서는 기존 엔진 trace상 이 단계에 별도 decode 요청이 없었다. 우선 두 실행의 공동 SLO는 10×에서 60/60이다. 0.8×에서 대조군 54/60, MTP-W 60/60이며 0.7×에서 42/60, 54/60이다. 나머지 6건은 같은 책의 Burst TTFT다. 6토큰 이하 응답 20개 모두 0.7×에서도 TPOT를 충족했다. MTP-W는 9,274개 draft 중 5,235개를 채택했으며 신규 Triton cache 엔트리는 0개, 런타임 JIT 로그는 0건이었다. 실제 응답은 짧은 50건이 일치했고 요약 10건은 차이가 있었다. Target의 GDN·Conv rollback은 별도의 RTX 5080 GPU 검사에서 3개 케이스를 통과했다. MTP-W는 규정 4c 확인이 필요한 연구 전용이다.

각 60건의 TTFT, TPOT, ROUGE-Lsum F1, 10×·8×·7× 판정을 CSV에 보존했다. GPU peak는 배치 전체의 NVML 측정값이다. [대조군 요청별 결과](../../../results/a100pod/20261211-mtpw/w03s-base/request_slo.csv), [MTP-W 요청별 결과](../../../results/a100pod/20261211-mtpw/w03s-mtpw/request_slo.csv)

MTP-W 전체 T2 profile의 gzip export가 중단되어 83.49초의 GPU 타임라인을 복구했다. 복구된 구간은 GPU 활동이 81.07초이고 비활동이 2.42초였다. Dense GEMM 45.97초, Full Attention Prefill 21.86초, Full Attention Decode 3.86초, GDN 2.80초를 포함한다. 이 수치를 전체 154.57초에 외삽하지 않았다. [복구 구간 GPU 타임라인](../../../results/a100pod/20261211-exact/mtpw-timeline/partial_gpu_timeline.json)

### rc11 실행 경로의 T2 전체 GPU 타임라인

프로파일용 이미지로 rc11 실행 경로를 구동했다. 요청 60건은 239.79초에 완료됐고 오류는 0건, 장치 전체 GPU peak는 23.213 GiB였다. GPU 실행 구간 239.279초에서 커널과 복사의 합집합은 235.805초, GPU 비활동은 3.474초였다. 3.71 GB의 전체 trace 파일을 Pod에서 분석했다. 프로파일 종료 요청의 CUDA 시간 합계 출력이 지연돼 이미 저장이 끝난 파일을 회수했다. JSON의 annotation 개수는 CUDA stream별 이벤트 수이며 실제 스케줄러 단계 수는 엔진 타임라인에 있다.

| Exclusive GPU 시간 | Prefill 포함 단계 | Decode 전용 단계 |
|---|---:|---:|
| Dense GEMM | 74.163초 | 49.077초 |
| Full Attention Prefill | 61.412초 | 0초 |
| Full Attention Decode | 0.822초 | 22.861초 |
| Gated DeltaNet | 5.364초 | 0.781초 |
| Norm, activation, elementwise | 3.940초 | 2.614초 |
| KV dequantization | 0.833초 | 0초 |
| Attention merge/pack | 1.190초 | 0.925초 |
| State/checkpoint copy | 0.0566초 | 0.0133초 |
| GPU 비활동 | 1.235초 | 1.900초 |

이번 타임라인의 mixed GEMM에는 Prefill과 Decode 행이 모두 들어 있다. 단계 귀속이 없는 Dense 6.339초는 표에 추가하지 않았다. CUDA 동기화 156.629초는 GPU 실행과 겹쳤다. GPU가 비활동인 동안 동기화 호출은 1.673초, PyTorch CPU 활동은 0.764초, 기타 CUDA API는 0.159초였으며 세 항목은 서로 겹칠 수 있다. 계측된 명시적 CUDA 복사는 pinned H2D 10.227 GB, pinned D2H 21.162 GB, D2D 257.699 GB다. 장치의 HBM read/write 카운터는 미측정이다. [전체 GPU 타임라인](../../../results/a100pod/20261211-exact/t2-timeline/gpu_timeline.json), [엔진 단계 타임라인](../../../results/a100pod/20261211-exact/t2-timeline/critical_path/critical_path.md)

## 연산량 하한과 병목

원본 60개 프롬프트를 고정 체크포인트 tokenizer로 다시 인코딩했다. 모든 프롬프트를 안다고 가정한 exact prefix trie에 1,204,793개 고유 토큰과 82,172,505,736개의 causal query-key pair가 있었다. 현재 런타임은 prefix 페이지 경계 등의 비용을 포함해 1,238,318개를 계산했다. 차이 33,525개는 이상적인 재사용 대비 여유의 상한이다.

| 가정 | Dense BF16 | Full attention | 312 TFLOP/s 조건부 하한 |
|---|---:|---:|---:|
| Prefix trie, 모든 마지막 레이어 행 계산 | 16.671 PFLOP | 10.771 PFLOP | 87.95초 |
| Prefix trie, 필요한 마지막 레이어 행만 계산 | 16.186 PFLOP | 9.424 PFLOP | 82.08초 |

82.08초에는 GDN, softmax, 캐시 이동, decode, CPU 처리가 빠져 있다. 이 계산 구조의 순수 GPU 상한은 0.731 QPS다. 목표 75초에는 decode를 제외한 현재 필수 행렬 연산부터 최소 2.21 PFLOP가 더 줄어야 한다. 페이지 재사용 확대와 커널 가속은 실제 실행을 이 하한으로 당길 수 있다. 두 PCIe SKU의 BF16 이론 피크는 같고 HBM 대역폭은 40GB 1,555 GB/s, 80GB 1,935 GB/s다. [NVIDIA A100 데이터시트](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)

대조군은 Prefill 포함 단계에 154.5초, 별도 decode에 85.2초를 썼다. GPU 메모리 압박으로 prefill을 함께 제출하지 못한 decode는 후자의 51.5초다. 진단 수치는 각 실행의 [MTP-W trace](../../../results/a100pod/20261211-mtpw/w03s-mtpw/critical_path/critical_path.md)와 [대조군 trace](../../../results/a100pod/20261211-mtpw/w03s-base/critical_path/critical_path.md)에 있다.

이전 80GB PCIe 측정에서 7,616행 BF16 GEMM은 주요 형태에서 219–240 TFLOP/s, head dim 256의 SEG-FA2는 165–178 TFLOP/s였다. HBM read microbenchmark는 1,784 GB/s, pinned H2D / D2H는 15.43 / 16.31 GB/s였다. 40GB PCIe에는 이 지속 성능을 외삽하지 않았다. 별도 CUDA stream으로 실행한 합성 prefill·decode는 직렬 합산 713.0ms를 652.3ms로 줄였다. 개별 prefill은 496.2→652.3ms, decode는 9.86→28.71ms로 늘었다. 실제 serving과 POD-style 조합은 미측정이다. [하드웨어 측정](../../../results/a100pod/20261210/hw_ceiling_pcie.json), [멀티스트림 측정](../../../results/a100pod/20261210/overlap_bench_pcie_b4.json), [POD-Attention](https://arxiv.org/abs/2410.18038)

### 연산 구조 비교

| 접근 | T2 시간 예산 및 검증 결과 |
|---|---|
| 실제 체크포인트의 정확한 희소성 및 행 공유 | Prefill의 BF16 행렬 248개에서 69.19억 값을 읽었다. INT8로 바꾸거나 가지치기하지 않고 SM80의 2:4 sparse Tensor Core에 전달할 수 있는 행렬과 행렬 내부 중복 행은 각각 0개였다. |
| 필수 Dense 연산 | 마지막 레이어의 불필요한 행을 모두 생략할 때 MLP 11.28 PFLOP, GDN projection 3.90 PFLOP, Full Attention projection 1.01 PFLOP다. QK·PV 9.42 PFLOP가 추가된다. 이전 동일 SKU의 실측 microbenchmark 범위를 각 연산군에 적용하면 약 120.4–131.0초이며 실제 serving 예측 범위다. |
| 비인과 prefix의 GQA lane 공유 | BF16 query를 KV head별로 묶어 한 타일에 실었고 partial LSE를 직접 읽어 병합했다. RTX 5080에서 4개 형상 모두 기준과 비트 단위로 일치했다. 대표 7,616×195,840은 268.31→269.32 ms, 7,616×65,280은 93.45→94.33 ms였다. 가장 큰 형상에서 이득이 없어 채택하지 않았다. |
| CPU와 GPU의 Prefill 분담 | 이상적인 동시 실행으로도 75초를 맞추려면 CPU가 최소 29.47 TFLOP/s를 추가해야 한다. 7543 두 소켓에 FP32 FMA 2개/코어·사이클과 2.8 GHz를 가정한 수치는 5.73 TFLOP/s다. 통신과 모든 다른 연산을 제외한 동시 실행 조건부 하한은 80.60초다. CPU decode attention을 통해 GPU KV 동시성을 늘리는 별도의 경로는 이 계산에 포함하지 않았다. [AMD EPYC 7543 사양](https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7543.html) |
| Layer-sliced Prefill와 공동 실행 | 현재 7,616행 chunk를 더 작게 잘라 비용을 되풀이하는 대신, 독립 요청의 decode를 layer 구간 사이에 배치할 수 있다. 안정성 평가에는 최장 layer 구간과 같이 제출한 GPU 커널 간 간섭이 필요하다. 표준 연산량 하한은 유지된다. 두 CUDA 스트림에서 계측한 위 간섭 결과로는 그대로 배포할 근거가 없다. [PipeAxes](https://arxiv.org/abs/2611.34615), [Layered Prefill](https://arxiv.org/abs/2510.08055) |

체크포인트 헤더에서 decoder와 LM head의 BF16 합계는 15,873,361,408바이트이며 체크포인트 원본 FP32 파라미터는 15,360바이트다. CPU embedding은 2,034,237,440바이트다. INT8 KV는 토큰당 데이터 16,384바이트와 scale 256바이트가 필요하다. 한 요청의 FP32 recurrent state는 50,331,648바이트, BF16 Conv state는 1,179,648바이트다. rc11 서버 로그의 반올림 수치는 model load 15.07 GiB, peak activations 0.75 GiB, CUDA Graph pool 0.26 GiB, 사용 가능한 KV 메모리 5.47 GiB, driver 예약 0.749 GiB다. Model load에는 scratch 등이 포함된다. Transfer staging과 전체 workspace를 각각 센 피크는 미측정이다.

## 검증용 구현

- 같은 물리 페이지가 실제로 두 요청 이상에서 읽힐 때만 split-KV decode 타일을 공유한다. CUDA Graph에서 block table과 길이가 바뀌는 경우까지 비교했고, RTX 5080 마이크로벤치의 5개 형상에서 결과가 비트 단위로 일치했다. 208K 두 요청의 한 레이어는 0.678→0.546ms, 71K 네 요청은 0.439→0.214ms였다. 계산한 중복 tile load 감소량은 각각 429 MB와 431 MB이며 HBM 하드웨어 카운터 실측값은 아니다. [Cascade Inference](https://flashinfer.ai/2024/02/02/cascade-inference.html)
- 마지막 레이어는 모든 KV를 만들고 샘플러가 읽는 행에서 O projection과 FFN을 수행한다. RTX 5080으로 실제 이미지 기반 CUDA Graph 서버의 13개 요청에서 오류 0건, 반복 응답 동일을 확인했다. A100 절감량은 q41에서 대조군과 비교한다.
- rc11의 옛 release 증거를 재감사했다. 공개 샘플 cold startup에서 Triton cache가 182→187로 증가했고, 일부 실행에서 7× 기준이 실패했다. 새 reference는 39 GiB 고정값을 제거하고 공개 예제의 90% 최대 GPU 사용률과 cold 조건을 사용한다. 최종 검증 도구는 같은 pod·프롬프트 집합·이미지 ID, 짧은 응답을 포함한 latency, 메모리와 JIT를 확인한다.
- 실행 중인 prefill을 KV eviction 없이 양보시키는 정책은 시뮬레이션에서 탈락했다. T2의 0.8× 공동 통과는 204/300→184/300, raw QPS는 0.2345→0.2328이었다. 실제 후보 코드에서 제거했다.

### 최종 레이어 행 생략과 공유 KV A/B

동일 A100 80GB PCIe Pod의 T2에서 rc11 대조군은 231.78초, 0.2589 QPS였다. 두 정확 연산 경로를 켠 실험군은 244.84초, 0.2451 QPS로 13.06초 늘었다. Client 생성 토큰은 약 9,109개에서 9,255개로 늘었다. 실제 prefill 토큰은 양쪽 모두 1,238,317개였다. 다른 A100 80GB PCIe Pod에서 측정한 cold proxy에 대한 진단에서는 60/60→54/60, 최악 TTFT는 8.25×→13.90×였다. 6건 모두 동일한 Prefix family였다. GPU 전체 peak는 22.785→23.175 GiB였고 실험군의 요청 중 Triton cache 증가는 0이었다.

실험군은 131개 decode 단계에 잘못 귀속된 다음 prefill의 launch 시간이 90.2초였고, 대조군은 102개에서 8.6초였다. 최종 레이어 O projection 앞의 GPU 인덱스를 CPU tensor에서 blocking copy한 지점을 찾아 기존 device offset으로 계산하도록 바꿨다. 이 변경은 A100에서 재측정해야 하며, 두 기능과 prewarm을 함께 켠 A/B로 GPU 시간 차이 전체를 하나의 원인에 귀속할 수 없다. 최종 검증은 별도 이미지 `hermes:v1.3.5-rc1`로 진행한다. 검증 이미지에는 rc11 정책과 시작 시 커널 예열이 들어 있다. [대조군 Phase 시간](../../../results/a100pod/20261211-exact/burst-control/critical_path/critical_path.md), [실험군 Phase 시간](../../../results/a100pod/20261211-exact/burst-exact/critical_path/critical_path.md)

rc11의 실측 컨트롤러 예측과 실행 시간에서 Prefill 전용 단계 p95 오차는 +293ms였고 43단계 중 7개가 예측보다 30% 넘게 걸렸다. Mixed-full p95 오차는 −62ms였으나 최대 부족분은 +235ms였다. 실험군에서는 Prefill 전용 p95 오차 +688ms, Decode 전용의 p99 상대 과소예측 +47.93으로 악화됐다. 엔진의 비동기 단계 귀속 변경이 포함된 수치다. [rc11 예측 오차](../../../results/a100pod/20261211-exact/burst-control/controller_prediction.md), [실험군 예측 오차](../../../results/a100pod/20261211-exact/burst-exact/controller_prediction.md)

Device offset을 쓰는 수정은 RTX 5080 CUDA Graph 모드에서 기능만 검증했다. 16K context와 CPU offload로 구성했고 7건 모두 오류 없이 처리했으며 반복 프롬프트의 응답이 같았다. 최종 레이어에서 4,096행 중 4행을 실제로 선택했다. 첫 시도는 16 GiB 장치에서 GPU 메모리 부족으로 기동하지 못했다. 수정 경로의 A100 처리량과 SLO는 미측정이다.

### 짧은 응답의 실제 타임스탬프

같은 A100에서 208,571토큰 입력과 5개 출력 토큰을 단독으로 보낼 때와 다른 요약이 생성 중일 때 계측했다. 첫 Engine Output에서 마지막 Engine Output까지는 각각 79.65ms, 81.09ms였다. 첫 출력의 detokenizer 처리 시간은 62.78ms, 65.42ms였다. 마지막 Engine Output부터 클라이언트의 마지막 SSE 수신까지 1.95ms, 3.30ms가 걸렸고, 서버의 마지막 SSE 전송 호출 자체는 0.02ms, 0.03ms였다. 마지막 SSE 프레임까지의 진단 TPOT는 클라이언트가 실제 센 5토큰 기준 3.987ms, 4.213ms다. 이후 진단 도구는 마지막 SSE와 별도로 HTTP 수신 완료 시각을 기록한다. [타임스탬프 연결](../../../results/a100pod/20261211-exact/stream-timing/stream_ms.md), [실제 출력 토큰 분모](../../../results/a100pod/20261211-exact/stream-timing/client_tpot.csv)

규정에 명시된 same-request prompt lookup의 여유를 공개 T2 대조군 응답으로 별도 재생했다. 고정 설정으로 2–4 token suffix와 최대 3개 draft를 사용했다. GPU 및 검증 비용을 제외한 토큰 기준으로 전체 순차 forward 9,729개가 7,866개로 줄었으며, 답변 종류별 감소는 요약 13.85%, 다음 문장 71.49%, 빈칸 27.78%였다. 이를 기존 별도 Decode 시간 85.21초에 그대로 적용한 낙관적 추정은 약 16.3초다. 실제 제안·검증 커널과 혼합 배치에서는 달라진다. 이 기법은 Prefill 연산량을 줄이지 않으며 이번 제출 이미지에 들어 있지 않다. [Prompt lookup 재생](../../../benchmarks/analysis/prompt_lookup_bound.py)

## 최종 이미지의 공식 공개 샘플

`hermes:v1.3.5-rc1`은 빌드 커밋 `729bfe9`의 이미지다. ID는 `sha256:80fb61e9302f23ca2330b3046916e48dccd4a604bffda9bf244d6407364c8209`다. 로컬 RTX 5080에서 오프라인 Docker의 시작과 재시작, 읽기 전용 모델 마운트, capability 제거 검사를 통과했다. 런타임 설정은 dev 기능 검사용이었다. A100 80GB PCIe는 고정된 베이스에 해시를 검증한 이미지 레이어와 원본 entrypoint 및 설정을 적용했다. 이 Pod에서는 Docker 내부에 별도 컨테이너 격리를 만들 수 없었다. 40GB PCIe는 RunPod에서 확보하지 못했다.

공개 샘플은 554.50초에 60건을 오류 없이 마쳤다. Raw QPS 0.1082, GPU 전체 peak 23.115 GiB, 빈 캐시 기동 286초, 런타임 Triton cache 항목 193→193이다. 동일 Pod에서 단독 cold BF16/BF16 reference 60건을 확보했다. 평균 및 최저 정확도 비율은 100.34%와 93.35%이며 최악 TTFT는 2.918×다. 출력 4토큰인 요청에서 TPOT 5.8ms가 reference 0.5ms의 11.600×에 해당해 10× SLO는 59/60, Valid QPS는 0이다. Reference 0.8×는 59/60, 0.7×는 58/60이다. [요청별 판정](../../../results/a100pod/20261211-final/release-official/request_slo.csv), [공개 샘플 Release Gate](../../../results/a100pod/20261211-final/release-official/final_gate.json)

이 요청에서 첫 응답 텍스트부터 client 수신 완료까지는 17.4ms였다. 같은 reference에서 10× 허용 구간은 15.0ms, 0.8× 조건에서는 12.0ms다. 앞의 5토큰 타임스탬프는 별도 요청에서 얻었다. 그 계측으로 이번 4토큰 요청의 2.4ms 초과분을 특정 GPU 단계나 CPU 구간에 귀속할 수 없다.

첫 Pod에서 Gate 실행 인자에 여분의 문자 하나가 있어 자동 평가가 중단되고 Pod가 종료됐다. 확보된 두 실행으로 동일 Gate를 로컬에서 재계산했다. 남은 승인 시간에 같은 이미지로 독립 Holdout과 무재사용 지속 부하를 실행했다. T2의 최종 이미지 재측정은 시작하지 못했다.

## 독립 홀드아웃

고정 seed 303의 T10에 포함된 책 10권 중 모델 최대 문맥을 넘는 281,330토큰 책 한 권을 기존 workload 규칙에 따라 제외했다. 나머지 9권의 54건은 동일 입력과 생성 설정으로 A100 80GB PCIe의 동일 Pod에서 짝지었다. BF16 cold 단독 reference는 1,620.11초, v1.3.5-rc1은 포아송 도착 구간 598.332초를 포함해 611.32초였다. 오류는 0건이다. SLO는 10×, reference 0.8×와 0.7×에서 모두 54/54였다. Triton 항목은 요청 전후 202개였고 GPU 전체 peak는 23.115 GiB였다. [요청별 판정](../../../results/a100pod/20261211-final/release-holdout/request_slo.csv), [홀드아웃 Gate](../../../results/a100pod/20261211-final/release-holdout/final_gate.json)

## Prefix 재사용 없는 지속 부하와 최종 판정

22건, 입력 총 2,756,743토큰의 T8에서 BF16 cold reference는 514.51초에 오류 없이 끝났다. 후보에는 158.697초 동안 22건을 공급했다. Pod 종료 직전인 13:10:35 KST, 엔진에 7건이 capacity 사유로 대기했고 1건이 실행 중이었다. 약 13분 동안 후보가 계산한 prompt 토큰은 1,377,378개였다. 장치와 호스트의 prefix 재사용, H2D 복원, preemption은 모두 0이었다. 세 시점의 KV 사용률은 83.0%, 87.9%, 55.4%였다. 직전 로그의 생성 속도는 7.1–8.7토큰/초, 순간 GPU 활용률은 100%였다. 예정 도착 시각에 요청별 10× reference TTFT를 더한 마지막 마감은 도착 시작 후 506.699초였다. 이 값과 종료 직전 대기열은 해당 부하의 TTFT 위험을 보여준다. 전체 클라이언트 결과가 없으므로 개별 SLO 판정, QPS, 전체 peak는 `NOT MEASURED`다. [엔진 계측](../../../results/a100pod/20261211-final/release-no-reuse/engine_snapshots.txt), [cold reference 요약](../../../results/a100pod/20261211-final/release-no-reuse/cold_reference_summary.json)

| Release Gate | 결과 | 근거 |
|---|---|---|
| Rules | PASS | 문서화한 BF16·INT8 KV 및 허용 실행 경로. 규정 확인이 필요한 MTP-W는 연구 이미지에만 적용. |
| Functional | PASS | 완료한 공개 샘플 60건과 독립 홀드아웃 54건에서 오류 0건. |
| Accuracy | PASS | 완료한 두 workload에서 평균과 개별 정확도 통과. |
| SLO | FAIL | 공개 샘플의 4토큰 응답에서 TPOT 11.600×. |
| Robustness | FAIL | 공개 샘플에서 0.8× 59/60, 0.7× 58/60. |
| Memory | PASS | 완료한 두 workload와 공개 샘플 기동에서 장치 전체 peak 23.115 GiB. |
| Compilation | PASS | 완료한 두 workload에서 요청 중 Triton cache 항목 증가 0개. |
| Generalization | NOT MEASURED | 독립 홀드아웃 PASS. T8 후보 미완료, T5와 최종 이미지의 T2 미실행. |
| Artifact | PASS | 동일 OCI 이미지 ID, 레이어 해시, entrypoint와 원본 설정 확인. A100은 레이어 적용 방식이었으며 Docker의 별도 격리는 RTX 5080에서 검증. |
| Startup | PASS | A100 빈 캐시 기동 286초. |
| Submission | BLOCKED | `make release-check` 성능 Gate FAIL. Git remote 및 GHCR push 없음. |

최종 이미지의 동일 T2 Valid QPS는 미측정이며 0.8 QPS 목표는 미달성이다. 가장 빠른 연구 실행도 210.99초로 75초에서 135.99초를 더 줄여야 한다. T2에서 분리한 가장 큰 세 구간은 Prefill 포함 단계의 Dense 74.163초, Full Attention Prefill 61.412초, Decode 전용 Dense 49.077초다. MTP-W는 별도 Decode를 줄였으며 Prefill FLOP 절감과 하드웨어 HBM 읽기 감소는 실측되지 않았다. 새 exact 경로의 동기 복사 제거 수정도 A100 end-to-end 효과는 미측정이다. [최종 suite 판정](../../../results/a100pod/20261211-final/release-check/final_suite.txt)

승인 시간 210분 중 약 199분 27초를 사용했다. $2.09/h 기준 GPU 사용료 추정은 $6.95이며 최종 검증에 약 107분 41초를 사용했다. 마지막 Pod는 13:10:54 KST에 종료했다. 40GB PCIe 재고는 확보하지 못했다.
