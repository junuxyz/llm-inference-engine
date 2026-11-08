# DeepSeek Sparse Attention



## Lightning Indexer

132바이트는 **토큰·레이어당** Indexer 캐시 크기로, 64개 Query head가 공유하는 128차원 Key 하나를 FP8로 저장한 `128 × 1B = 128B`에 FP8 블록 스케일 `1 × FP32 = 4B`를 더한 값입니다. 

132 bytes / token

128 bytes for k cache for token, fp8 block scale 4b

### Fine-grained FP8 Quantization


**Overflow는 숫자가 너무 커서, underflow는 숫자의 크기가 너무 작아서 제대로 저장하지 못하는 문제**예요. 컴퓨터가 저장할 수 있는 숫자 범위에는 한계가 있기 때문입니다.

- **Overflow(오버플로)**: 계산 결과가 **표현 가능한 최댓값을 넘는 것**입니다. 세 자리 계산기에 $999$까지만 표시할 수 있는데 $1000$을 넣는 상황과 비슷해요. 컴퓨터에서는 형식·연산 방식에 따라 무한대가 되거나 최댓값으로 잘려, 이후 계산이 망가질 수 있습니다.
- **Underflow(언더플로)**: 계산 결과가 **0에 너무 가까워 표현하기 어려워지는 것**입니다. 소수 둘째 자리까지만 표시하는 계산기에 $0.0001$을 넣으면 $0.00$으로 보이는 것과 비슷해요. 컴퓨터에서도 정밀도가 떨어지거나 아예 $0$이 됩니다. 학습 중 작은 기울기가 $0$이 되면, 그만큼의 학습 신호가 사라질 수 있어요.

여기서 “작다”는 **큰 음수라는 뜻이 아니라 절댓값이 작다는 뜻**입니다. FP8은 지수에 쓰는 비트가 적어 표현 범위가 좁으므로, 두 문제가 생기기 쉽다는 의미예요. [FP8 Range](https://www.alphaxiv.org/abs/2412.19437?page=16)


쉽게 말해, **입력값들 중 가장 큰 절댓값을 FP8이 담을 수 있는 가장 큰 수에 맞춰 전체 숫자를 일정 비율로 줄이거나 키운다**는 뜻이에요.

예를 들어 FP8이 최대 $100$까지 담을 수 있고 입력에 $200$이 있다면, 모든 값을 절반으로 줄여 $200 \to 100$으로 맞춥니다. 이렇게 하면 큰 값이 범위를 벗어나는 걸 막을 수 있어요. 대신 아주 작은 값도 함께 줄어들어, 일부가 $0$에 가까워져 정밀도를 잃을 수 있습니다.

FP8 블록 스케일은 128개 실숫값을 FP8로 양자화할 때 공유하는 FP32 배율 하나로, 대략 𝑘 ≈scale ×𝑘FP8로 복원합니다. 따라서 토큰·레이어당 key는 128 elements ×1 B +1 scale ×4 B =132 B입니다.

네, **그런 trade-off가 있어요.** 큰 값에 맞춰 전체를 스케일하면 overflow는 피할 수 있지만, 작은 값들이 FP8에서 구분하기 어려울 만큼 작아져 **반올림 오차가 커지거나 0으로 사라질 수** 있습니다. 특히 큰 값 하나가 다른 값들보다 유난히 큰 *outlier*라면, 나머지 값의 정밀도가 나빠질 수 있어요. [Quantization](https://www.alphaxiv.org/abs/2412.19437?page=16)

그래서 이 보고서는 텐서 전체에 같은 스케일을 쓰는 대신, 작은 묶음별로 스케일을 정하는 **fine-grained quantization**으로 outlier의 영향을 줄입니다. 즉, 스케일링은 표현 범위를 맞추는 방법이지, 정밀도 손실을 완전히 없애는 방법은 아니에요. [Fine-Grained Quantization](https://www.alphaxiv.org/abs/2412.19437?page=16)


![[Pasted image 20261019095552.png]]


Block 

여기서 **FP8 block scale**은 캐시를 128개 원소씩 묶어, 각 블록이 FP8의 좁은 표현 범위를 잘 쓰도록 별도의 배율 \(s\) 하나를 저장하는 block-wise quantization입니다. 저장할 때 대략 \(q_i=\operatorname{FP8}(x_i/s)\), 사용할 때 \(\hat{x}_i=s\cdot q_i\)로 복원하며, \(s\)는 보통 블록의 최대 절댓값에 맞춰 계산됩니다. 예를 들어 Indexer key `[128]` 하나는 FP8 값 \(128\times1=128\)바이트와 그 블록의 FP32 scale \(1\times4=4\)바이트를 합쳐 **132바이트**가 됩니다. Scale 없이 FP8로 바로 캐스팅하면 큰 값은 overflow되고 작은 값은 0으로 뭉개질 수 있지만, 블록별 scale은 이런 오차를 낮추면서도 오버헤드가 \(4/128\approx3.1\%\)에 불과합니다.

introduced in DeepSeek-V3 Technical report



Yes. **네 목표라면 양자화 전체를 공부할 필요 없이, “FP8으로 Q·K 내적을 어떻게 싸고 정확하게 계산하는가”를 이해하면 돼.** 그 과정에서 DeepSeek-V3의 FP8 설계가 좋은 기초가 돼.

먼저 구분할 게 있어. **V3의 FP8 training과 DSA Lightning Indexer의 FP8 연산은 서로 다른 적용 사례야.** V3는 주로 Linear의 행렬곱을 FP8로 가속하면서 attention 연산 등은 높은 정밀도로 유지했고, 이후 V3.2-Exp의 DSA는 indexer의 Q/K를 FP8로 만들어 점수를 계산해. 따라서 “V3의 attention이 원래 FP8이었다”라고 연결하면 안 돼. [arxiv.org](https://arxiv.org/html/2412.19437v2?utm_source=chatgpt.com)

아래 순서로 이해해보자.

**1. 양자화는 숫자를 더 적은 선택지로 표현하는 거야.**

실수는 무한히 많지만, 컴퓨터의 숫자 형식이 표현할 수 있는 값은 유한해. FP32도 이미 근사 표현이고, FP8은 그 선택지를 훨씬 줄인 형식이야.

예를 들어 원래 값이 \(1.06\)인데 저장 형식이 그 근처에서 \(1.0\), \(1.125\)만 표현할 수 있다면, 가까운 \(1.0\)으로 저장해야 해. 이렇게 생기는 차이가 **quantization error, 양자화 오차**야.

그 대가로 저장하고 이동하는 데이터가 줄어들어.

|형식|원소 하나의 저장량|128개 원소|
|---|---|---|
|FP32|4 bytes|512 bytes|
|BF16 / FP16|2 bytes|256 bytes|
|FP8|1 byte|128 bytes|

FP8을 지원하는 하드웨어에서는 행렬곱 처리량도 높일 수 있어. 다만 변환과 scale 처리 비용이 있어서, **데이터가 절반이라고 전체 실행 시간이 자동으로 절반이 되는 건 아니야.**

**2. FP8도 floating point다. 정수로 바꾸는 것과는 달라.**

일반적인 정규화된 이진 부동소수점 수는 다음 구조로 생각할 수 있어.

\[ x=(-1)^{\text{sign}}\times 2^{\text{exponent}}\times(1+\text{fraction}) \]

- **Exponent:** 아주 작은 수부터 큰 수까지 어느 범위를 표현할지 결정해.
- **Fraction, 흔히 mantissa라고 부르는 부분:** 같은 크기 근처에서 얼마나 촘촘하게 표현할지 결정해.

이 두 가지를 각각 **범위(dynamic range)**와 **정밀도(precision)**라고 구분하면 좋아.

|형식|부호|지수|fraction|
|---|---|---|---|
|FP16|1 bit|5 bits|10 bits|
|BF16|1 bit|8 bits|7 bits|
|FP8 E4M3|1 bit|4 bits|3 bits|
|FP8 E5M2|1 bit|5 bits|2 bits|

E4M3는 E5M2보다 범위가 좁은 대신 숫자를 더 촘촘하게 표현해.

E4M3의 간격을 보면 감이 와. \([1,2)\)에서는 다음 값들을 표현할 수 있어.

\[ 1.000,\ 1.125,\ 1.250,\ldots,\ 1.875 \]

\([2,4)\)로 가면 간격이 \(0.25\)가 돼. **FP8은 일정 간격의 눈금이 아니라, 숫자의 크기에 따라 눈금 간격이 바뀌는 형식**이야.

**3. 그냥 FP8로 cast하면 안 되나? → 그래서 scale이 등장해.**

DeepSeek 공식 양자화 커널에서 사용하는 E4M3 형식의 최대 유한값은 \(448\)이야. 원래 tensor 값이 이보다 훨씬 크거나 지나치게 작으면, 단순 cast로는 문제가 생겨. [GitHub](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/kernel.py?utm_source=chatgpt.com)

그래서 tensor 또는 작은 원소 그룹마다 scale \(s\)를 정해.

$$[ s=\frac{\max_i |x_i|}{448} ][ x_{8,i}=\operatorname{cast}_{FP8}\left(\frac{x_i}{s}\right) ]$$

이제 저장하는 것은 **FP8 값들과 scale 하나**야. 원래 값의 근사치는 다음처럼 해석해.

\[ \hat{x}_i=s\,x_{8,i} \]

여기서는 \(s\)를 **원래 크기로 복원할 때 곱하는 scale**로 정의했어. 코드에 따라 그 역수를 scale이라고 부르기도 하니, 이름보다 실제 수식을 확인해야 해.

예를 들어:

\[ x=[100,\ 200,\ 400],\qquad s=\frac{400}{448} \]

그러면 FP8로 cast하기 전 값은:

\[ x/s=[112,\ 224,\ 448] \]

가 돼. 이 예에서는 세 값이 모두 표현 가능해서 scale을 다시 곱하면 원래 값을 복원할 수 있어. 일반적인 값은 중간에 반올림되므로 오차가 생겨.

여기서 중요한 한 가지:

> **Scaling은 숫자를 표현 가능한 범위에 맞춰줘. FP8의 부족한 mantissa bit 자체를 늘려주지는 않아.**

그래서 범위를 잘 맞춰도 반올림 오차는 남아.

**4. DeepSeek-V3의 핵심은 “어떤 원소들이 scale 하나를 공유하는가”야.**

큰 tensor 전체가 scale 하나를 공유하면, 특정 위치의 아주 큰 값인 **outlier**가 나머지 값들의 표현 범위까지 결정하게 돼. 작은 값들은 너무 작게 정규화되어 정밀도를 잃거나 0으로 사라질 수 있어.

DeepSeek-V3는 이를 줄이려고 그룹을 잘게 나눠:

|대상|scale을 공유하는 단위|
|---|---|
|Activation|한 token의 연속된 128 channels: \(1\times128\)|
|Weight|128 output channels × 128 input channels: \(128\times128\)|

또한 현재 그룹의 최대 절댓값으로 scale을 계산하는 **online quantization**을 사용해. 이 세밀한 scaling 덕분에 FP8 GEMM 입력에 E4M3를 사용할 수 있게 한 거야. [arxiv.org](https://arxiv.org/html/2412.19437v2?utm_source=chatgpt.com)

예를 들어 activation shape이 \([T,4096]\)이면:

- token 하나마다 4096개 값이 있고,
- 이를 128개씩 32그룹으로 나누고,
- 각 그룹이 자기 scale을 가져.

따라서 scale shape은 \([T,32]\)가 돼.

Scale을 FP32로 저장한다고 가정하면, 그룹 하나의 저장량은:

\[ 128\times1+4=132\text{ bytes} \]

BF16의 256 bytes에 비해 약 절반이야. Scale이라는 추가 정보를 저장해도 이득이 남는 거지.

**5. FP8로 곱한다는 것이 합까지 FP8에 저장한다는 뜻은 아니야.**

네가 이미 알고 있는 내적을 보자.

\[ q^\top k=\sum_{i=1}^{d}q_i k_i \]

FP8로 표현된 두 벡터가:

\[ q\approx s_q q_8,\qquad k\approx s_k k_8 \]

라면:

\[ q^\top k \approx s_qs_k \underbrace{\sum_{i=1}^{d}q_{8,i}k_{8,i}}_{\text{FP8 입력으로 계산하는 내적}} \]

이렇게 계산할 수 있어.

**곱셈 입력의 dtype, 누적하는 dtype, 최종 출력 dtype은 각각 다른 선택이야.** FP8 입력을 사용하면서 부분합과 출력은 더 높은 정밀도로 다룰 수 있어.

V3는 긴 내적에서 누적 오차가 커지는 문제도 다뤄. H800에서 계산한 부분합을 내적 차원 128개 간격으로 CUDA Core의 FP32 누적으로 넘기는 방법을 사용했어. 따라서 논문의 FP8 설계에는 **입력을 어떻게 양자화하는가**와 **곱한 결과를 어떻게 누적하는가**라는 두 문제가 함께 들어 있어. [arxiv.org](https://arxiv.org/html/2412.19437v2?utm_source=chatgpt.com)

**6. 이제 이걸 Lightning Indexer에 연결하면 돼.**

Indexer는 현재 token \(t\)가 과거의 어떤 token \(j\)를 자세히 볼지 고르는 역할을 해.

그 점수의 구조를 단순화하면 다음과 같아.

\[ I_{t,j} = \sum_h w_{t,h}\, \operatorname{ReLU} \left(q_{t,h}^{\top}k_j\right) \]

여기서 \(q,k\)는 **indexer가 만드는 벡터**야. 실제 attention 출력을 만드는 MLA의 Q/K와 구분해야 해.

현재 token의 query head별로 과거 key와 내적하고, ReLU와 head별 가중합을 거쳐 token마다 점수를 만든 뒤, top-k token을 골라. 공식 구현에서는 Q/K에 Hadamard 변환을 적용하고 FP8로 양자화하며, key는 FP8 값과 scale을 함께 cache에 저장해. [GitHub](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py?utm_source=chatgpt.com)

FP8 부분만 떼어 보면:

\[ q_{t,h}^{\top}k_j \approx s_{q,t,h}s_{k,j} \left(q_{8,t,h}^{\top}k_{8,j}\right) \]

이제 코드에 등장하는 다음 이름들이 연결될 거야.

```
q_fp8, q_scale = act_quant(q, ...)
k_fp8, k_scale = act_quant(k, ...)
```

**`q_fp8`만으로는 원래 query를 표현할 수 없어. `q_scale`까지 함께 있어야 해.** Key도 마찬가지야.

Scale이 양수이므로 다음 관계도 성립해.

\[ \operatorname{ReLU}(s_qs_k z) = s_qs_k\operatorname{ReLU}(z) \]

따라서 scale을 다른 곱셈에 합쳐 처리할 수 있어. 실제 구현에서 `q_scale`이 `weights` 계산에 들어가는 것도 이런 수학적 구조와 연결돼. [GitHub](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py?utm_source=chatgpt.com)

**7. Hadamard 변환은 왜 하는 걸까?**

여기서는 **내적은 유지하면서, 좌표별로 몰린 큰 값을 퍼뜨리는 변환**으로 이해하면 돼.

정규화된 Hadamard 행렬 \(R\)은 직교행렬이므로:

\[ R^\top R=I \]

따라서 정확한 산술에서는:

\[ (Rq)^\top(Rk)=q^\top k \]

야. 양쪽 벡터를 같은 방식으로 회전해도 원래 내적은 유지돼.

예를 들어 한 좌표에 몰린 벡터:

\[ q=[8,0,0,0] \]

는 정규화된 Hadamard 변환 후:

\[ Rq=[4,4,4,4] \]

처럼 퍼질 수 있어. 이런 변환은 양자화에 불리한 outlier의 영향을 완화하려는 목적이야. 다만 **변환 후 FP8로 반올림하면 내적이 정확히 보존되는 것은 아니고**, 그 오차를 작게 만드는 게 목표야. 공식 indexer도 양자화 전에 이 변환을 적용해. [Hugging Face](https://huggingface.co/docs/transformers/en/model_doc/deepseek_v32?utm_source=chatgpt.com)

네가 DSA를 읽으면서 잡아야 할 질문은 결국 이거야.

**“FP8로 계산한 점수가 조금 달라져도, 중요한 token을 제대로 선택하는가?”**

점수의 절대 오차뿐 아니라 **선택되는 top-k가 어떻게 바뀌는지**, 특히 선택 경계 근처 token의 순위가 뒤집히는지가 중요해. 반면 경계에서 충분히 떨어진 점수들은 작은 오차가 있어도 선택 결과가 유지될 수 있어. 이것은 FP8 indexer의 정확도를 분석할 때 유용한 관점이지, indexer가 오차에 무조건 안전하다는 보장은 아니야.

지금은 **FP8 값 + scale → 근사 내적 → 높은 정밀도 누적 → top-k 선택**이라는 연결을 이해하면 충분해. 이 상태에서 [V3 논문 §3.3](https://arxiv.org/html/2412.19437v2#S3.SS3)을 읽으면, fine-grained quantization과 accumulation precision이 각각 어떤 문제를 해결하는지 구분해서 볼 수 있어.

---





Lightning Indexer는 현재 토큰의 64개 query와 과거 각 토큰의 공유 key를 내적해 `ReLU`와 학습된 head별 가중합으로 점수 $(I_{t,s}=\sum_{j=1}^{64}w_{t,j}\mathrm{ReLU}(q_{t,j}\!\cdot k_s)$ 하나를 만듭니다. 모든 $S$개 토큰을 이 저렴한 방식으로 훑어 상위 2,048개 위치만 고른 뒤, 실제 MLA는 그 위치들의 큰 KV(각 656B)만 읽습니다. 즉 **64 heads × 128B가 아닌 이유는 Key를 모든 head가 공유하는 MQA이며**, Indexer는 순위만 매기므로 Value 캐시도 필요 없기 때문입니다.


Decode에서는 현재 토큰 하나만 query를 만들므로 \(X_t:[1,\text{hidden}]\rightarrow Q_t^I:[1,64,128]\)이고, `[S,64]`가 아닙니다. 각 과거 토큰은 head들이 공유하는 key 하나를 캐시하므로 전체 key cache는 \(K^I:[S,1,128]\)이며, 각 head가 이를 읽어 \(64\times S\)개의 내적 점수를 계산한 뒤 head 축을 가중합해 최종 `[S]` 점수를 만듭니다. FP8 블록 스케일은 128개 실숫값을 FP8로 양자화할 때 공유하는 FP32 배율 하나로, 대략 \(k \approx \text{scale}\times k_{\mathrm{FP8}}\)로 복원합니다. 따라서 토큰·레이어당 key는 \(128\text{ elements}\times1\text{ B}+1\text{ scale}\times4\text{ B}=132\text{ B}\)입니다.