# VTA (Versatile Tensor Accelerator) 아키텍처 및 최적화 총정리

## 1. VTA의 개념과 핵심 특징
NPU·딥러닝 가속기 문맥에서 **VTA(Versatile Tensor Accelerator)**는 워싱턴대학교(University of Washington) 연구진에서 출발해 **Apache TVM** 컴파일러 스택과 함께 발전한 오픈소스 텐서 가속기(레퍼런스 NPU) 아키텍처입니다.

* **모듈형 데이터플로우 구조:** `Fetch`, `Load`, `Compute`, `Store` 모듈이 온칩 SRAM 버퍼를 사이에 두고 동작하며, 메모리 전송과 연산을 중첩(파이프라이닝)해 지연 시간을 숨깁니다.
* **연산 코어 구성:** 행렬곱(GEMM) 중심의 텐서 연산 코어와 활성화·산술 등 요소별 연산을 담당하는 ALU(Tensor ALU)를 분리해 다룹니다.
* **명령어·UOP 추상화:** 호스트 CPU가 만든 고수준 명령어(LOAD/STORE, GEMM, ALU 등)와 micro-op(UOP) 캐시를 조합해 블록 단위 텐서 연산을 실행합니다.
* **TVM·FPGA 연계:** 워크스테이션용 시뮬레이터부터 FPGA 배포 흐름, Python/RPC 기반 검증까지 연결되어 **컴파일러 패스 실험**이나 **HW/SW co-design 교육·연구용 기준 모델**로 자주 인용됩니다.

---

## 2. NVDLA vs. VTA 비교
**NVDLA**는 고정 기능 파이프라인 블록을 조합하는 ASIC 지향 레퍼런스 IP에 가깝고, **VTA**는 컴파일러(Apache TVM)와 함께 진화하는 파라미터화 가능한 텐서 코어·DAE(Decoupled Access/Execute) 아키텍처입니다.

| 비교 항목 | NVDLA (NVIDIA Deep Learning Accelerator) | VTA (Versatile Tensor Accelerator) |
| :--- | :--- | :--- |
| **핵심 설계 방향** | 연산 그룹별 전용 하드웨어 블록 조합 (ASIC/SoC 통합 지향) | 파라미터화 가능한 GEMM+ALU 코어 & 태스크 파이프라인 (HW/SW co-design) |
| **연산 블록 구성** | Convolution Core, Activation, Pooling, LRN, Reshape/BDMA 등 기능별 블록 | `Fetch`, `Load`, `Compute`(GEMM 코어 + Tensor ALU), `Store` 4모듈 |
| **메모리 계층 특징** | 기능별 버퍼와 주 메모리/세컨드 SRAM 인터페이스(SRAMIF) 및 DMA 중심 | 큐·공유 SRAM 버퍼 기반 파이프라이닝 + UOP 캐시/누산기 버퍼 성격 |
| **컴파일러·런타임** | 전용 컴파일러/UMD 기반 그래프 매핑 중심 | Apache TVM(Relay, 스케줄링·타일링·텐서화·JIT 런타임) 네이티브 통합 |

### 선택 기준
* **고정 블록형 NPU IP 검증·SoC 통합·전용 툴체인 흐름** → NVDLA
* **컴파일러 패스 실험, 커스텀 GEMM 타일링/정밀도 탐색, FPGA 기반 HW/SW co-design** → VTA

---

## 3. VTA 파이프라인(`Fetch` · `Load` · `Compute` · `Store`)과 UOP 기반 GEMM

### 3.1 4단계 파이프라인 구조
| 모듈 | 주요 역할 | 주요 버퍼/인터페이스 | 다음 단계로의 전달 |
| :--- | :--- | :--- | :--- |
| **Fetch** | DRAM에서 명령 스트림을 읽어 디코딩 후 큐로 분배 | `load_queue`, `gemm_queue`, `store_queue` | `LOAD` / `COMPUTE` / `STORE` 명령 패킷 |
| **Load** | DRAM에서 입력 활성화·가중치·바이어스/UOP 타일을 온칩 SRAM으로 DMA 전송 | `inp_mem`, `wgt_mem`, `uop_mem`, `acc_mem` | 온칩 SRAM 준비 완료 및 의존성 토큰 |
| **Compute** | UOP를 읽어 GEMM 텐서 코어 및 Tensor ALU 연산 수행 | `uop_mem`, `inp_mem`, `wgt_mem`, `acc_mem` | 누산기(`acc_mem`) 갱신 결과 |
| **Store** | 최종 출력 타일을 양자화/패킹해 DRAM으로 기록 | `acc_mem` → DRAM DMA | 출력 버퍼 커밋 및 완료 신호 |

* **의존성 동기화:** 각 명령에 push/pop 동기화 플래그가 붙어 선행/후행 모듈 간 데이터 의존성을 보장합니다.
* **더블 버퍼링(Ping-Pong):** `Load(타일 k+1)`, `Compute(타일 k)`, `Store(타일 k-1)`를 동시에 중첩합니다.

### 3.2 UOP 기반 GEMM 실행 흐름 ($Y = X \cdot W + B$)
1. **명령 생성 및 Fetch:** TVM 런타임이 타일링된 명령 버퍼를 DRAM에 배치하고, `Fetch`가 읽어 각 모듈 큐에 분배합니다.
2. **UOP 및 텐서 타일 Load:** `uop_mem`에 루프 인덱스를 적재하고, `inp_mem`/`wgt_mem`에 입력·가중치 타일을, 필요 시 `acc_mem`에 편향/부분합 초기값을 올립니다.
3. **UOP 디코드 및 루프 전개:** `Compute`가 `uop_beg ~ uop_end` 구간을 읽어 단일 텐서 마이크로-타일 연산을 반복 전개합니다.
4. **GEMM 텐서 코어 누산:** MAC 연산 결과를 입출력보다 넓은 비트폭의 `acc_mem`에 누적합니다.
5. **Tensor ALU 후처리 (선택):** ReLU/클리핑, 스케일 시프트, 요소별 덧셈 등 후속 UOP를 처리합니다.
6. **Store 및 DRAM 커밋:** 최종 타일을 타깃 정밀도(예: INT8)로 내리면서 DRAM에 기록하고 동기화 신호를 올립니다.

### 3.3 병목·튜닝 포인트
* **UOP 캐시 압력:** 타일이 너무 작거나 불규칙하면 `uop_mem` 미스·재로딩이 잦아집니다.
* **메모리 대역폭 vs. MAC 비율:** 연산 강도가 낮은 레이어에서는 DMA가 임계 경로가 됩니다.
* **ACC 포트 경합:** GEMM 쓰기, ALU 읽기/쓰기, `Store` 읽기가 `acc_mem`에 몰리므로 타일 경계와 동기화를 분리해야 합니다.

---

## 4. Apache TVM에서의 타일링 및 텐서화(Tensorization)

### 4.1 전체 컴파일·스케줄링 파이프라인
1. **그래프 최적화 및 양자화:** Conv+Bias+ReLU 융합, 패킹된 타일 레이아웃 변환, 정밀도(INT8/FP16 등) 확정
2. **루프 타일링 & 재정렬:** 공간/채널/축소(K) 차원을 온칩 SRAM 용량에 맞춰 분할
3. **메모리 스코프 지정:** 버퍼를 가속기 전용 SRAM 스코프로 올리고 정렬·더블버퍼링 적용
4. **텐서화(`tensorize`):** 내측 루프 패턴을 가속기 인트린직(`intrin_desc` + `intrin_impl`)과 매칭
5. **파이프라이닝·동기화 및 코드젠:** 큐 의존성 및 DMA 디스크립터 삽입, 명령 스트림/바이너리 생성

### 4.2 스케줄 작성 단계별 설계 기준
| 단계 | 대표 조작 | 설계 포인트 |
| :--- | :--- | :--- |
| **1. 타일링** | `split` | `inp_mem`, `wgt_mem`, `acc_mem` 용량 제약을 넘지 않는 최대 블록 선택 |
| **2. 순서 재배치** | `reorder` | 외부 루프에 메모리 전송·UOP 루프, 내측에 텐서 코어 축 배치 |
| **3. 텐서화** | `tensorize` | 마이크로타일 형상이 하드웨어 GEMM 코어 입력 폭과 1:1 일치 |
| **4. 버퍼·계산 결합** | `compute_at` / `cache_read` / `cache_write` | 중간 텐서가 DRAM으로 새지 않게 `acc_mem`·SRAM에 유지 |
| **5. 중첩·동기화** | `bind` / `pragma` | `Load(t+1)`–`Compute(t)`–`Store(t-1)` 중첩을 깨는 동기화 병목 제거 |

---

## 5. 타일 크기와 더블버퍼링 깊이 탐색 (제약 조건 & 비용 모델)

### 5.1 핵심 하드 제약 조건
* **온칩 SRAM 용량:** $D_{\text{inp}} \cdot S_{\text{inp}} \le C_{\text{inp}}$, $D_{\text{wgt}} \cdot S_{\text{wgt}} \le C_{\text{wgt}}$, $D_{\text{acc}} \cdot S_{\text{acc}} \le C_{\text{acc}}$
  * 더블버퍼링($D=2$) 시 유효 용량이 절반이 되어 타일이 작아지고 DRAM 재전송이 늘 수 있음
* **텐서 코어 정렬:** $T_M, T_N, T_K$가 하드웨어 인트린직 폭의 배수
* **UOP 캐시 한계:** 타일당 생성 UOP 수 $\le C_{\text{uop}}$
* **DMA 버스트 정렬:** 전송 바이트가 버스 폭·캐시라인 배수

### 5.2 파이프라인 비용 모델
* **Load 시간:** $t_{\text{load}} \approx t_{\text{dma\_ovh}} + \frac{\text{Bytes}_{\text{inp}} + \text{Bytes}_{\text{wgt}} + \text{Bytes}_{\text{uop}}}{BW_{\text{eff}}}$
* **Compute 시간:** $t_{\text{comp}} \approx t_{\text{uop\_ovh}} + \frac{\text{MACs}_{\text{tile}}}{\text{MAC}_{\text{per\_cycle}} \cdot f_{\text{clk}} \cdot \eta_{\text{util}}}$
* **Store 시간:** $t_{\text{store}} \approx t_{\text{dma\_ovh}} + \frac{\text{Bytes}_{\text{out}}}{BW_{\text{eff}}}$
* **단일 버퍼($D=1$):** $T_{\text{iter}}(D=1) \approx t_{\text{load}} + t_{\text{comp}} + t_{\text{store}}$
* **더블 버퍼($D=2$):** $T_{\text{total}} \approx T_{\text{prologue}} + N_{\text{tile}} \cdot \max(t_{\text{load}},\, t_{\text{comp}},\, t_{\text{store}}) + T_{\text{epilogue}}$

### 5.3 버퍼별 더블버퍼링 전략
* **`inp_mem`, `wgt_mem`:** 메모리 바운드 레이어에서 재사용률이 낮은 쪽부터 $D=2$ 적용
* **`acc_mem`:** 비트폭이 넓어 SRAM을 많이 차지하므로, 필요 시 **$D=1$로 두고 남는 용량을 `inp_mem`/`wgt_mem` 타일 확대에 쓰는 편**이 유리한 경우가 많음

---

## 6. 루프라인(Roofline) 분석 방법

### 6.1 핵심 지표
* **연산 강도(AI):** $\text{AI} = \frac{\text{Ops}_{\text{layer}}}{\text{Bytes}_{\text{DRAM, total}}}$ (타일링 재전송/spill 포함)
* **피크 연산 성능($P_{\text{peak}}$):** $P_{\text{peak}} = \text{MAC}_{\text{per\_cycle}} \cdot f_{\text{clk}} \cdot \eta_{\text{eff}}$
* **실효 메모리 대역폭($B_{\text{eff}}$):** 프로토콜 오버헤드·아비터 경합을 반영한 DRAM 전송률
* **릿지 포인트(Ridge Point):** $\text{AI}_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{eff}}}$
* **달성 가능 성능 상한:** $P_{\text{roof}}(l) = \min\bigl(P_{\text{peak}},\; B_{\text{eff}} \cdot \text{AI}_l\bigr)$

### 6.2 진단 규칙
* **메모리 바운드 ($\text{AI}_l < \text{AI}_{\text{ridge}}$):** DRAM 트래픽 감축(타일링, SRAM 재사용, 융합, 양자화) 우선
* **연산 바운드 ($\text{AI}_l \ge \text{AI}_{\text{ridge}}$):** UOP 전개 효율, 마이크로타일 정렬, MAC 가동률 우선
* **천장 아래 괴리 ($P_{\text{actual}} \ll P_{\text{roof}}$):** 파이프라인 버블, `acc_mem` 포트 경합, UOP 미스, 경계 타일 패딩 손실 점검

---

## 7. 정량 계산 예시: 융합 · INT8 양자화 · INT32 누산기 Spill

### 기준 스펙
* **레이어:** $H=56, W=56, C_{\text{in}}=64, C_{\text{out}}=64, K=3 \times 3$ (총 연산량 약 $\mathbf{231.6\text{ MFLOPs}}$)
* **가속기:** $B_{\text{eff}} = 10\text{ GB/s}$, FP16 $P_{\text{peak}} = 1.0\text{ TOPS}$ ($\text{AI}_{\text{ridge}} = 100$), INT8 $P_{\text{peak}} = 2.0\text{ TOPS}$ ($\text{AI}_{\text{ridge}} = 200$)

### 7.1 Conv2d + Bias + ReLU 융합 및 INT8 양자화 효과
| 구성 단계 | 총 DRAM 트래픽 | 연산 강도 (AI) | 릿지 포인트 ($\text{AI}_{\text{ridge}}$) | 루프라인 상태 | 달성 가능 상한 ($P_{\text{roof}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **비융합 + FP16** | 2.48 MB | **93.4 Ops/B** | 100 Ops/B | 메모리 바운드 | 934 GOPS |
| **융합 + FP16** | 0.88 MB | **264.2 Ops/B** | 100 Ops/B | 연산 바운드 | 1,000 GOPS |
| **융합 + INT8** | 0.44 MB | **528.4 Ops/B** | **200 Ops/B** | 연산 바운드 (여유 ↑) | **2,000 GOPS** |

* **융합:** 릿지 포인트는 그대로 둔 채 AI만 오른쪽으로 크게 이동시켜 메모리 벽을 넘게 만듭니다.
* **INT8 양자화:** $P_{\text{peak}}$와 릿지 포인트가 2배 상승하지만, 트래픽도 절반이 되어 AI 역시 2배 이동하므로 절대 성능 상한이 2배로 올라갑니다.

### 7.2 INT32 누산기(`acc_mem`) DRAM Spill 영향
`K`-차원(입력 채널)을 $S_K$개로 분할해 $(S_K-1)$번의 경계마다 INT32(4B) 부분합을 Write+Read 할 때의 추가 트래픽:
$$\Delta \text{Bytes}_{\text{spill}} = (S_K - 1) \times 2 \times (H \cdot W \cdot C_{\text{out}} \times 4\text{ B})$$

| $K$-분할 ($S_K$) | 추가 Spill 트래픽 | 총 DRAM 트래픽 | 연산 강도 ($\text{AI}$) | 하락 폭 (기준 대비) | 루프라인 상태 ($\text{AI}_{\text{ridge}}=200$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Spill 없음)** | 0 MB | **0.44 MB** | **528.4 Ops/B** | 기준 (100%) | 연산 바운드 (2.0 TOPS) |
| **2 (1회 Spill)** | 1.61 MB | **2.04 MB** | **113.3 Ops/B** | **-78.6% (4.7배↓)** | **메모리 바운드** (1.13 TOPS) |
| **4 (3회 Spill)** | 4.82 MB | **5.26 MB** | **44.1 Ops/B** | **-91.7% (12.0배↓)** | **심각한 메모리 바운드** (0.44 TOPS) |
| **8 (7회 Spill)** | 11.24 MB | **11.68 MB** | **19.8 Ops/B** | **-96.3% (26.7배↓)** | **극심한 메모리 바운드** (0.20 TOPS) |

* **시사점:** 단 1회의 `acc_mem` spill만으로도 융합·양자화 이득이 대부분 사라집니다. 따라서 VTA 타일링에서는 `K`-차원을 쪼개기보다 온칩 `acc_mem` 안에 머무르는 **출력 공간 타일($T_H, T_W, T_{C_{\text{out}}}$)을 먼저 줄여** INT32 Read+Write 왕복을 피하는 것이 훨씬 유리합니다.