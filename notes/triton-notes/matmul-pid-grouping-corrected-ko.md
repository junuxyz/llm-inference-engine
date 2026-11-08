# Triton matmul의 PID 매핑과 grouped ordering: 원문 검증 및 교정본

## 결론

원문의 앞부분인 **출력 타일 분할과 K 방향 누적**은 대체로 맞다. 그러나 캐시와
스케줄링을 설명하는 중간 이후에는 중요한 오류가 여러 개 있다.

가장 큰 문제는 다음 네 가지다.

1. 서로 다른 Triton program이 같은 SM에 있다는 이유만으로 shared memory를
   직접 공유할 수 있다고 설명한다.
2. `tl.load()`가 다른 program이 넣어 둔 값을 "SRAM에서 확인하여 재사용한다"고
   설명한다.
3. PID가 번호 순서대로 SM에 배정된다고 단정한다.
4. `GROUP_SIZE_M`이 정의하는 super-group과 그림의 2×2 사분면을 같은 것으로
   설명한다.

정확한 성능 모델은 다음과 같다.

> 각 program은 C의 출력 타일 하나를 소유하고, FP32 accumulator를 유지한 채
> K 방향으로 A/B operand tile을 스트리밍한다. 서로 다른 program은 각각
> 독립적으로 load를 수행한다. Grouped PID mapping은 같은 operand 주소를
> 사용하는 output tile들을 논리적으로 가까운 PID에 배치하여, 주로 L2 cache
> locality가 좋아질 가능성을 높인다. 이는 shared-memory 공유도 아니고
> PID→SM 배치 보장도 아니다.

---

## 검증 범위와 가정

- 예제: `M=N=K=8`
- `BLOCK_SIZE_M=BLOCK_SIZE_N=BLOCK_SIZE_K=2`
- `A.shape=(8,8)`, `B.shape=(8,8)`, `C.shape=(8,8)`
- NVIDIA GPU의 일반적인 Triton launch를 가정한다.
- thread-block cluster나 distributed shared memory 같은 특수 기능은 사용하지
  않는다.
- `block`이라는 모호한 단어 대신 다음 용어를 사용한다.
  - **output tile**: 한 program이 계산하는 C의 `BM×BN` 영역
  - **A operand tile**: 한 K-loop에서 읽는 A의 `BM×BK` 영역
  - **B operand tile**: 한 K-loop에서 읽는 B의 `BK×BN` 영역
  - **K chunk**: `BK`개씩 나눈 reduction 구간
  - **program/PID**: launch grid의 논리적 program instance

---

## 먼저 확정해야 할 수학과 실행 구조

### 출력 공간

```text
A: (M, K) = (8, 8)
B: (K, N) = (8, 8)
C: (M, N) = (8, 8)
```

C를 `2×2` output tile로 나누면:

```text
num_pid_m = M / BM = 8 / 2 = 4
num_pid_n = N / BN = 8 / 2 = 4
output tile 수 = 4 × 4 = 16
```

따라서 row-major mapping은 다음과 같이 쓸 수 있다.

```text
[ 0,  1,  2,  3]
[ 4,  5,  6,  7]
[ 8,  9, 10, 11]
[12, 13, 14, 15]
```

각 숫자는 C의 원소 하나가 아니라 `2×2 output tile` 하나를 뜻한다.

### PID 0의 K 방향 계산

PID 0이 `C[0:2, 0:2]`를 소유한다고 하자. `K=8`, `BK=2`이므로 K-loop는
4번 돈다.

```text
k=0: A[0:2, 0:2] @ B[0:2, 0:2]
k=1: A[0:2, 2:4] @ B[2:4, 0:2]
k=2: A[0:2, 4:6] @ B[4:6, 0:2]
k=3: A[0:2, 6:8] @ B[6:8, 0:2]
```

각 결과는 모두 `2×2`이고 같은 accumulator에 더해진다.

```python
acc = zeros((2, 2), fp32)
for k0 in (0, 2, 4, 6):
    a = A[0:2, k0:k0 + 2]
    b = B[k0:k0 + 2, 0:2]
    acc += a @ b
C[0:2, 0:2] = acc
```

논리적으로 각 K iteration은 A operand tile 하나와 B operand tile 하나를
소비한다. accumulator는 K-loop 전체에 걸쳐 살아 있다. 다만
`num_stages>1`이면 compiler가 여러 K iteration의 load와 compute를 겹쳐
여러 operand stage를 동시에 유지할 수 있다. 실제 register/shared-memory
배치는 Triton compiler와 target lowering이 결정하므로, “항상 정확히 두
타일만 SRAM에 있다”거나 “여덟 타일이 모두 SRAM에 있다”고 단정하면 안 된다.

---

## 문장별 검증

판정 기준:

- **정확**: 그대로 받아들여도 된다.
- **조건부 정확**: 핵심은 맞지만 조건이나 용어 보완이 필요하다.
- **부정확**: 방향은 일부 맞지만 잘못된 실행 모델을 만든다.
- **오류**: CUDA/Triton이 보장하지 않거나 사실과 반대다.

| # | 원문 주장 | 판정 | 검증 및 교정 |
|---:|---|---|---|
| 1 | 먼저 각 program id를 그것이 계산할 C block에 매핑해야 한다. | 정확 | 한 program이 한 output tile을 소유하는 일반 GEMM mapping이다. 여기서 `block`은 `output tile`이라고 불러야 명확하다. |
| 2 | `M=N=K=8`, `BM=BN=BK=2` 예제를 보자. | 정확 | A/B/C는 원소 기준 8×8이고, C의 output-tile grid는 4×4다. |
| 3 | naive mapping은 PID 0~15를 4×4로 배치한다. | 조건부 정확 | 이는 1D PID를 `(pid_m,pid_n)`으로 row-major decode했을 때의 **논리적 output-tile mapping**이다. 물리적 SM 배치를 나타내는 그림이 아니다. |
| 4 | 각 PID는 8×8 C의 2×2 block에 대응한다. | 정확 | 정확히는 `BM×BN=2×2 output tile`이다. |
| 5 | PID 0의 C block을 만들기 위해 필요한 A/B 부분을 보자. | 정확 | PID 0이 `C[0:2,0:2]`를 소유한다고 가정한다. |
| 6 | A의 위쪽 row에서 2×2 block 네 개, B의 첫 column에서 2×2 block 네 개가 필요하다. | 조건부 정확 | “위쪽 **block row**”와 “첫 **block column**”이라고 해야 한다. A operand tile 4개와 B operand tile 4개가 K 전체에서 필요하다. |
| 7 | 8개 block을 SRAM에 한꺼번에 올리지 않고 A의 column/B의 row 방향으로 순회한다. | 부정확 | K 방향으로 matching A/B operand tile을 스트리밍한다는 뜻은 맞다. 그러나 “8개를 SRAM에 한꺼번에 올린다”는 비교는 실제 compiler storage를 지나치게 단순화한다. |
| 8 | 대응하는 두 block의 mini matmul 결과를 계속 더한다. | 정확 | 각 K-loop에서 `BM×BK @ BK×BN -> BM×BN`을 계산해 같은 FP32 accumulator에 누적한다. |
| 9 | 이 알고리즘대로 구현하면 동작한다. | 정확 | 이것이 blocked GEMM의 기본 구조다. |
| 10 | 하지만 PyTorch 방식보다 훨씬 느릴 것이다. | 검증 불가 | 구현, GPU, dtype, shape, autotuning에 대한 benchmark 없이 단정할 수 없다. Blocked GEMM 자체는 고성능 GEMM의 기본 구조다. |
| 11 | PyTorch는 훨씬 더 영리한 방법을 구현한다. | 부정확 | 비교 대상을 정의하지 않은 수사적 표현이다. 실제 `torch.matmul` backend와 Triton kernel 성능은 환경별로 측정해야 한다. |
| 12 | 이유를 보려면 SRAM 사용량을 생각해야 한다. | 부정확 | 이 문단에서 핵심은 주로 **L2 working set과 cache locality**다. accumulator/register pressure와 compiler-managed on-chip storage도 중요하지만, 서로 다른 PID의 shared-memory 공유가 핵심은 아니다. |
| 13 | PID 0~3은 A의 같은 block row를 사용한다. | 정확 | row-major output mapping에서 네 PID는 같은 `pid_m=0`이고 서로 다른 `pid_n`을 가지므로 같은 A block row 주소를 요청한다. |
| 14 | 한 SM에 여러 program이 동시에 있을 수 있다. | 조건부 정확 | register, shared memory, warp/CTA 한도가 허용하면 여러 program/CTA가 한 SM에 resident할 수 있다. |
| 15 | 그 program들은 같은 SRAM pool을 공유한다. | 부정확 | 물리적 SM 자원 용량을 나누어 쓰지만, 일반적인 shared-memory 주소 공간은 CTA/program별로 독립적이다. 같은 SM의 L1 cache는 공유될 수 있고 L2는 모든 SM이 공유한다. |
| 16 | 한 PID가 A block을 load하면 다른 세 PID가 그것을 재사용할 수 있다. | 부정확 | 다른 PID도 자기 `tl.load()`를 실행한다. 같은 cache line이 L1/L2에 남아 있으면 hardware cache hit로 HBM fetch를 피할 수 있을 뿐, 다른 PID의 shared-memory tile을 직접 참조하는 것이 아니다. |
| 17 | 이 재사용을 Triton에 명시적으로 말할 필요가 없다. | 조건부 정확 | cache lookup은 hardware가 투명하게 수행한다. 하지만 cache residency는 보장되지 않으며 correctness가 이에 의존하면 안 된다. |
| 18 | `tl.load()`는 다른 PID가 SRAM에 넣은 데이터가 있는지 먼저 확인한다. | 오류 | `tl.load()`의 의미는 주어진 주소에서 값을 load하는 것이다. NVIDIA에서는 cache policy에 따라 L1/L2를 거칠 수 있지만 “다른 PID의 SRAM tile 확인”이라는 program-level 동작은 없다. |
| 19 | PID 순서를 조작해 이 능력을 최대한 활용해야 한다. | 조건부 정확 | linear PID에서 output-tile 좌표로 가는 mapping을 바꾸면 가까운 작업들의 operand overlap을 높일 수 있다. 목적은 보통 L2 locality 향상이며 효과는 hardware/shape/config에 따라 측정해야 한다. |
| 20 | PID는 SM에 번호 순서대로 배정된다. | 오류 | CUDA는 thread block/program의 SM 배정 및 실행 순서를 보장하지 않는다. 서로 다른 program은 어떤 순서로든, 병렬 또는 직렬로 실행 가능해야 한다. |
| 21 | PID 순서가 어떤 C block들이 SRAM을 공유할지 결정한다. | 오류 | 일반 program 사이에 그런 shared-memory 공유는 없다. PID mapping은 어떤 output tile들이 논리적으로 가까운 program id를 갖는지 결정하며, 이것이 L2 cache locality에 영향을 줄 수 있다. |
| 22 | PID 0~3은 같은 A block row와 B의 네 다른 block column을 사용한다. | 정확 | output tiles `(0,0)~(0,3)`을 계산하므로 A 주소는 겹치고 B block-column 주소는 서로 다르다. |
| 23 | 이들은 A의 첫 block row를 공유하여 다른 세 row를 load하지 않는다. | 부정확 | 각 program의 수학적 작업에 다른 A row가 **필요 없기 때문** load하지 않는 것이다. 서로 공유해서 다른 A row load를 제거한 것이 아니다. |
| 24 | 반면 B의 모든 block column을 load한다. | 조건부 정확 | 네 program을 합쳐 보면 B의 네 block column 주소를 모두 요청한다. 각 program은 그중 자기 `pid_n`에 해당하는 한 block column을 K 방향으로 읽는다. |
| 25 | 같은 수의 PID로 더 적은 A/B block을 사용할 수 있는가? | 정확 | 이는 일정한 output-tile window의 **고유 operand working set**을 줄일 수 있는지 묻는 올바른 최적화 질문이다. |
| 26 | row-major에서는 A block row 1개 + B block column 4개, 총 5개를 SRAM에 load한다. | 부정확 | 이는 행/열 묶음 수를 센 shorthand다. 실제 고유 2×2 operand tile 주소는 A 4개 + B 16개 = 20개다. 네 program이 실행하는 논리적 tile-load 요청 수는 cache 여부와 무관하게 총 32개다. |
| 27 | PID 0,1,4,5를 같은 SM에 넣어 보자. | 오류에 가까운 가정 | 일반 launch에서는 특정 PID들을 같은 SM에 넣도록 보장할 수 없다. 정확한 질문은 “가까운 program-id window가 output tiles 0,1,4,5에 대응하도록 mapping할 수 있는가?”다. |
| 28 | PID 0,1,4,5는 A block row 2개와 B block column 2개를 필요로 한다. | 정확 | 고유 operand tile 주소는 A 8개 + B 8개 = 16개다. row-major의 첫 네 output tiles가 요구하는 20개보다 working set이 작다. |
| 29 | 그래서 4개의 row/column만 SRAM에 load하면 된다. | 부정확 | 4는 block-row/column 묶음 수다. 실제 고유 2×2 operand tile은 16개이며, cache hit가 없다고 가정한 논리적 load 요청 수는 여전히 32개다. |
| 30 | 같은 수의 C block 네 개를 얻는다. | 정확 | 두 경우 모두 output tile 네 개를 계산한다. |
| 31 | 이것을 group-major ordering이라고 한다. | 조건부 정확 | 공식 Triton 문서는 보통 grouped ordering 또는 M-axis super-grouping이라고 부른다. 핵심은 flattened PID를 M-supergroup 안에서 column-major로 decode하는 것이다. |
| 32 | 행렬 block 수가 늘수록 효과가 계속 커진다. | 검증 불가 | 단조 증가를 보장할 수 없다. L2 용량, tile 크기, dtype, `GROUP_SIZE_M`, concurrent workload와 GPU에 따라 이득이 달라진다. |
| 33 | 중복 A/B load를 다른 SM들에서 크게 줄인다. | 부정확 | program-level load instruction은 그대로 수행된다. 줄어들 수 있는 것은 cache miss와 HBM/L2 하위 계층 traffic이다. 같은 SM일 필요도 없으며 L2는 device-wide다. |
| 34 | Triton은 PID 순서에 따라 block을 SM에 load한다. | 오류 | PID는 논리적 program id다. CUDA scheduler의 SM 배치는 program에서 제어하거나 순서대로 가정할 수 없다. |
| 35 | PID 0,1,4,5가 같은 SRAM을 공유하기 원하지만 PID 3,4가 방해한다. | 오류 | shared-memory 공동 소유라는 전제가 틀렸다. 올바른 설명은 row-major mapping의 가까운 PID window가 operand overlap이 덜 좋은 output tiles를 가리킨다는 것이다. |
| 36 | PID 4,5를 PID 0,1과 같은 SM에 넣어야 한다. | 오류 | grouped mapping의 목표는 특정 SM 배치가 아니다. operand overlap이 큰 output tiles를 가까운 logical PID에 대응시켜 L2 temporal locality를 높이는 것이다. |
| 37 | 이를 위해 PID를 reorder하여 다른 C block에 재할당한다. | 조건부 정확 | PID 자체의 실행 순서를 바꾸는 것이 아니라 `pid -> (pid_m,pid_n)` decode를 바꾼다. 같은 PID가 다른 output tile을 소유하게 된다. |
| 38 | launch grid는 원소 하나짜리 tuple로 정의된 1D grid다. | 정확 | 이 구현은 `(num_pid_m*num_pid_n,)` 형태의 1D grid를 사용한다. 2D grid도 가능하지만 custom grouped mapping에는 flattening이 편리하다. |
| 39 | 커널 안에서 1D PID를 원하는 2D shape로 바꾼다. | 조건부 정확 | shape를 물리적으로 바꾸는 것이 아니라 정수 나눗셈/나머지로 `(pid_m,pid_n)` 좌표를 decode한다. |
| 40 | 숫자가 가까운 PID는 같은 SM에 들어갈 가능성이 더 높다. | 보장 없음 | 일부 구현에서 경험적 경향이 있을 수 있지만 CUDA programming contract가 아니다. 이 주장에 correctness나 필수 성능 논리를 의존하면 안 된다. |
| 41 | naive grid에서는 PID 0~3이 함께 group된다. | 부정확 | 이들은 연속된 logical PID이고 C의 첫 block row를 가리킨다. 같은 SM 또는 같은 resident group에 묶인다는 보장은 없다. |
| 42 | PID 2,3이 이전의 PID 4,5 output tile을 담당하도록 옮긴다. | 오류 | 새 그림과도 맞지 않는다. `GROUP_SIZE_M=2`일 때 PID 0,1,2,3은 각각 기존 row-major tiles 0,4,1,5의 위치를 담당한다. 기존 4,5 위치로 이동한 숫자는 PID 1,3이다. 본질은 PID를 이동시키는 것이 아니라 `pid -> (pid_m,pid_n)` ownership decode를 바꾸는 것이다. |
| 43 | 새 ordering은 `[0,2,4,6] / [1,3,5,7] / ...`다. | 정확 | `num_pid_m=num_pid_n=4`, `GROUP_SIZE_M=2`인 공식 M-supergroup decode와 일치한다. 숫자는 각 output tile을 소유하는 linear PID다. |
| 44 | PID 0~3이 group-major ordering에 해당한다. | 조건부 정확 | 첫 네 PID가 operand overlap이 좋은 2×2 output-tile window를 덮는다는 뜻은 맞다. 그러나 실제 첫 **super-group 전체**는 PID 0~7이다. |
| 45 | 점선으로 나눈 2×2 사분면이 group이다. | 오류 | 공식 algorithm에서 `GROUP_SIZE_M=2`는 M 방향 output-tile row 두 개를 묶고 N 방향 전체를 순회한다. 따라서 group 경계는 2×4 띠이며, 세로 점선은 실제 super-group 경계가 아니다. |
| 46 | group 크기는 `GROUP_SIZE` meta-parameter로 정한다. | 부정확 | 정확히는 `GROUP_SIZE_M`이 한 super-group에 포함할 **M 방향 tile-row 수**를 정한다. program 수는 보통 `GROUP_SIZE_M * num_pid_n`이며 마지막 M group은 더 작을 수 있다. |
| 47 | 이 reorder에는 단순하지만 추적하기 어려운 수학이 필요하다. | 정확 | flattened PID를 group id, group-local id, `(pid_m,pid_n)`으로 decode하는 정수 산술이다. |

### #42의 그림 해석 보충

원문의 “PID 2와 3을 PID 4와 5 자리로 옮긴다”는 표현은 단순히 모호한
것이 아니라 새 그림과 맞지 않는다. 다음 그림에서 **칸의 위치가 output-tile
좌표**이고 **숫자가 그 칸을 담당하는 PID**다.

```text
row-major ownership            grouped ownership (GROUP_SIZE_M=2)

[ 0,  1,  2,  3]              [ 0,  2,  4,  6]
[ 4,  5,  6,  7]              [ 1,  3,  5,  7]
[ 8,  9, 10, 11]              [ 8, 10, 12, 14]
[12, 13, 14, 15]              [ 9, 11, 13, 15]
```

Grouped mapping에서 PID 0~3의 실제 output-tile 좌표는:

```text
PID 0 -> (pid_m=0, pid_n=0)
PID 1 -> (pid_m=1, pid_n=0)
PID 2 -> (pid_m=0, pid_n=1)
PID 3 -> (pid_m=1, pid_n=1)
```

Grouped 그림에서 기존 row-major PID 4와 5의 위치를 차지하는 숫자는 PID 1과
3이다. 따라서 원문의 PID 번호 설명은 틀렸다. 정확한 설명은
**linear PID의 output ownership을 다시 decode한다**는 것이다.

---

## 정확한 한국어 교정본

### 1. 한 Triton program이 담당하는 출력 타일

먼저 각 Triton program id를 그 program이 계산할 C의 output tile에
매핑해야 한다.

다음 예제를 사용하자.

```text
M=N=K=8
BLOCK_SIZE_M=BLOCK_SIZE_N=BLOCK_SIZE_K=2
```

A와 B는 각각 8×8이고 C도 8×8이다. C를 2×2 output tile로 나누면 M
방향으로 4개, N 방향으로 4개이므로 총 16개의 output tile이 생긴다.
단순한 row-major ownership은 다음과 같다.

```text
[ 0,  1,  2,  3]
[ 4,  5,  6,  7]
[ 8,  9, 10, 11]
[12, 13, 14, 15]
```

여기서 각 숫자는 C의 원소가 아니라 C의 2×2 output tile 하나를 담당하는
program id다.

### 2. PID 0이 C의 2×2 output tile을 계산하는 방법

PID 0은 `C[0:2,0:2]`를 계산한다고 하자. 이 출력 타일은 A의 첫 block
row와 B의 첫 block column을 K 방향으로 contraction하여 만든다.

```text
A operand tiles: A00, A01, A02, A03
B operand tiles: B00, B10, B20, B30
```

하지만 여덟 타일을 모두 동시에 유지할 필요는 없다. output accumulator는
K-loop 동안 유지하고, 논리적으로 각 iteration에서 matching A/B operand
tile 한 쌍을 처리한다. Software pipelining을 사용하면 compiler가 여러
iteration의 operand stage를 겹쳐 유지할 수 있다.

```text
acc = 0
acc += A00 @ B00
acc += A01 @ B10
acc += A02 @ B20
acc += A03 @ B30
C00 = acc
```

`BK=2`, `K=8`이므로 K-loop는 네 번이다. 각 iteration에서
`2×2 @ 2×2 -> 2×2` partial result를 계산하여 같은 FP32 accumulator에
더한다. accumulator는 보통 program 내부의 on-chip state로 유지되지만,
operand가 register와 shared memory에 어떻게 배치되는지는 compiler와
target에 따라 달라진다.

### 3. 서로 다른 output program 사이의 operand overlap

Row-major mapping에서 PID 0~3은 모두 C의 첫 output-tile row를 계산한다.
따라서 이들은 같은 A block row 주소를 읽고 서로 다른 B block column 주소를
읽는다.

```text
PID 0 -> A row 0, B column 0
PID 1 -> A row 0, B column 1
PID 2 -> A row 0, B column 2
PID 3 -> A row 0, B column 3
```

네 program이 요청하는 고유 operand tile 주소를 세면:

```text
A: block row 1개 = 4개의 2×2 tile
B: block column 4개 = 16개의 2×2 tile
합계: 고유 operand tile 20개
```

각 program은 여전히 자신의 `tl.load()`를 수행한다. 다른 program이 먼저
같은 global-memory cache line을 읽었다면 이후 load가 L1 또는 L2 cache
hit로 처리될 수 있지만, 이는 cache가 해당 line을 아직 보유하고 있을 때만
가능하다. 서로 다른 program이 같은 SM에 resident해도 일반적인 shared-memory
영역은 program/CTA별로 독립적이며, 다른 program의 shared-memory tile을 직접
읽는 것은 아니다.

또한 program id가 번호 순서대로 특정 SM에 배정된다는 보장은 없다.
CUDA scheduler는 program/CTA를 사용 가능한 SM에 동적으로 배치하며 서로
다른 program은 임의의 순서로 실행될 수 있다. 따라서 grouped ordering의
정확성은 특정 PID들이 같은 SM에 배치된다는 가정에 의존해서는 안 된다.

### 4. Grouped ordering이 바꾸는 것

우리가 바꾸는 것은 PID의 물리적 실행 순서나 SM assignment가 아니다.
1D linear PID에서 2D output-tile 좌표 `(pid_m,pid_n)`를 얻는 decode
방식을 바꾼다.

예를 들어 output tiles `(0,0),(0,1),(1,0),(1,1)` 네 개를 가까운 PID
window가 담당하도록 하면 고유 operand working set은 다음과 같다.

```text
A: block row 2개 = 8개의 2×2 tile
B: block column 2개 = 8개의 2×2 tile
합계: 고유 operand tile 16개
```

같은 네 output tile을 계산할 때 row-major 첫 네 PID의 20개보다 고유 operand
working set이 작다. 각 program의 논리적 load가 사라지는 것은 아니지만,
시간적으로 가까운 program들이 겹치는 global-memory 주소를 요청하게 만들면
cache line이 L2에 남아 있을 가능성이 커지고 HBM traffic이 감소할 수 있다.

이것이 grouped ordering의 실제 목표다.

```text
operand overlap이 큰 output tile들을 가까운 logical PID에 배치
    -> 일정한 실행 window의 고유 working set 감소
    -> L2 cache hit 가능성 증가
    -> HBM traffic 감소 가능
```

효과는 GPU, tile 크기, dtype, matrix shape, `GROUP_SIZE_M`, L2 용량과
다른 concurrent workload에 따라 달라지므로 benchmark로 확인해야 한다.

### 5. `GROUP_SIZE_M=2`의 정확한 mapping

`num_pid_m=num_pid_n=4`, `GROUP_SIZE_M=2`이면 grouped ownership은 다음과
같다.

```text
[ 0,  2,  4,  6]
[ 1,  3,  5,  7]
----------------
[ 8, 10, 12, 14]
[ 9, 11, 13, 15]
```

`GROUP_SIZE_M=2`는 M 방향 output-tile row 두 개를 하나의 super-group으로
묶는다는 뜻이다. 첫 super-group에는 PID 0~7이 포함되고 N 방향의 모든
output-tile column을 순회한다. 따라서 원문의 세로 점선으로 나눈 2×2
사분면은 실제 group 경계가 아니다.

개념적인 decode는 다음과 같다.

```python
pid = tl.program_id(0)

num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group

first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)

pid_in_group = pid % num_pid_in_group
pid_m = first_pid_m + (pid_in_group % group_size_m)
pid_n = pid_in_group // group_size_m
```

마지막 M super-group에서는 남은 tile row 수가 `GROUP_SIZE_M`보다 작을 수
있으므로 `group_size_m`을 조정한다.

---

## 메모리 계층을 이렇게 구분해야 한다

| 저장 위치 | 일반적인 범위 | 이 설명에서의 역할 |
|---|---|---|
| Registers | thread/program 내부 | output accumulator와 compiler-generated temporaries |
| Shared memory | CTA/program 내부 | compiler가 operand staging이나 layout 변환에 사용할 수 있음 |
| L1 cache | SM 단위 | 같은 SM의 global load가 hit할 수 있으나 residency는 보장되지 않음 |
| L2 cache | device 전체 | 서로 다른 SM의 program 사이에서도 global-memory line 재사용 가능 |
| HBM/global memory | device 전체 | cache miss 시 operand를 가져오는 하위 저장소 |

`tl.load()`는 다른 PID의 shared memory를 검색하는 연산이 아니다. 주어진
global-memory 주소를 load하며, NVIDIA target에서는 `cache_modifier`에 따라
L1/L2 cache policy가 달라질 수 있다. Cache line은 언제든 eviction될 수
있으므로 cache reuse는 성능 최적화이지 correctness contract가 아니다.

---

## 검증 가능한 성능 가설

Grouped ordering에 대한 올바른 가설은 다음과 같다.

> 같은 GEMM shape와 tile config에서 grouped mapping은 row-major mapping보다
> 일정한 program window의 고유 A/B operand working set을 줄이므로 L2 hit
> rate를 높이고 DRAM traffic을 낮출 수 있다.

이를 검증하려면 mapping만 바꾼 두 kernel을 동일 조건에서 비교한다.

1. 동일한 `BM/BN/BK`, `num_warps`, `num_stages`, dtype을 사용한다.
2. JIT/autotuning 시간을 제외하고 충분히 warmup한다.
3. 여러 `M/N/K`와 edge shape를 사용한다.
4. 결과를 `torch.matmul`과 비교해 correctness를 먼저 확인한다.
5. Nsight Compute에서 kernel duration, L2 hit rate, DRAM bytes/throughput을
   비교한다.
6. grouped ordering이 항상 이긴다고 가정하지 말고 `GROUP_SIZE_M`도 별도로
   튜닝한다.

---

## 재사용할 mental model

```text
한 program의 내부:
    C output tile은 resident
    A/B operand tile은 K 방향으로 stream

program 사이:
    shared memory를 직접 공유하지 않음
    같은 global address의 cache line을 L1/L2에서 재사용할 가능성만 있음

grouped PID mapping:
    PID를 특정 SM에 강제 배치하는 기능이 아님
    operand overlap이 큰 output ownership을 가까운 linear PID에 배치하는
    L2-locality 정책
```

자기 점검 질문:

> `GROUP_SIZE_M=2`, `num_pid_n=4`일 때 첫 super-group에 program이 왜
> 4개가 아니라 8개 포함되는가?

---

## 근거 자료

- [Triton 공식 Matrix Multiplication 튜토리얼](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
  - 각 program이 C output tile 하나를 계산
  - K-tiled accumulation
  - grouped ordering의 목적을 L2 reuse로 명시
- [Triton `tl.load` API](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
  - load 의미, mask, cache modifier와 NVIDIA L1/L2 policy
- [Triton Programming Guide: Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)
  - blocked program model과 compiler-managed register/shared-memory 배치
- [CUDA Programming Guide: Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
  - thread block의 SM 배정 순서가 보장되지 않음
  - 서로 다른 block은 임의 순서, 병렬 또는 직렬로 실행 가능
  - 일반 shared memory의 block scope
- [CUDA Programming Guide: Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
  - 한 SM에 여러 block이 resident할 수 있는 조건과 memory hierarchy
