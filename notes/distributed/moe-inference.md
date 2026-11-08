## Introduction

In this note, we will examine what MoE(Mixture-of-Experts) is, how MoE inference works, its challenges when it comes to serving, and inference optimization techniques. I am planning to iteratively add on more contents and deeper explanations as I continue my journey on MoE inference.

Since specific configuration of MoEs (such as activation ratio or ratio of shared vs routed experts etc.) all differ, we will specifically use Qwen3-235B-A22B as an example, while sometimes use other models for explanation.

## Table of Content

1. What are Mixture-of-Experts Models?
2. Overview of Qwen3-235B-A22B
3. Serving MoE model
4. Challenges in Serving MoE Models
5. MoE Inference Optimization

## What are Mixture-of-Experts Models?

To give a brief introduction of Mixture-of-Experts models, it is a variation of transformer architecture where it uses Sparse MoE layers instead of dense feed-forward network (FFN) layers (so called _experts_).

!TODO: add diagram

As you can see in the diagram, process besides the FFN in Transformer block is the same. However after the self-attention phase, a router model chooses to which experts each tokens should be sent. Each tokens are sent to the chosen experts (which is a subset of the total model's parameters). I will explain this later again, but keep in mind that each tokens are sent to set of experts, not the entire sequence.

This is the part that differs from dense models. So the _**sparse_** just means it uses only a subset of parameters in all the FFN parameters.

> ![NOTE] Note
> [_Sparse Attention_](https://arxiv.org/abs/2502.11089) is a completely independent term. It is related to select only few K,Vs for Q to reduce the computation of Attention. Again, sparse in MoE is sparse FFNs, not sparse Attention.


Input token vectors:       [B, T, D]
Router weight in PyTorch:  [E, D]

scores = x @ weight.T

Expert scores:             [B, T, E]
Top-k expert IDs:           [B, T, k]
Selected mixing weights:   [B, T, k]

It picks the top experts using the raw scores, then applies softmax over just those selected scores. Those normalized weights multiply each chosen expert output and then add them together. Softmax isn’t the only possible choice in general, but it’s what this implementation uses to get positive weights that sum to one.


Curious if they don't normalize on raw expert scores??


## Overview of Qwen3-235B-A22B

If we look into the model card

First of all why is the name annoyingly long? Usually MoE models names can be read as [Model name]-[total parameter size]-A(activated)[activated parameter size]

So Qwen3-235B-A22B means the total parameter is 235B while for each tokens, only 22B parameters, which is about ~9.36%, is activated.

![Pasted image 20260527230740](../../assets/notes/moe-inference/moe-inference-1.png)
Figure. https://magazine.sebastianraschka.com/p/qwen3-from-scratch


### So, Why Did MoEs Got Popular?

In order to understand this, we need to understand the inference economics. As explained in this article(MoE Inference from first principles), tokens are the fundamental currency in the inference field.

How do we make tokens cheaper? In a given GPU, the only way to make tokens cheaper is to generate more. A full forward pass on all parameters are expensive, while MoEs only load activated parameters on 

You might ask, isn't Attention dense though? Yes we are only dividing experts on FFNs. However Attention is relatively cheap here. If we inspect the percentage of FFNs from the full model parameter in Qwen3, it is (todo: add this).

Another reason is latency. On real time chatbots or agents, users usually want low latency (find the SLO). Running the full forward pass takes time

### Sparse vs Dense In Terms of Performance

A MoE model is generally not as _"intelligent"_ as a same-size dense model. Its performance is more comparable to a dense model somewhere between its active parameters (e.g. 22B) and its total parameters (e.g. 235B).

While there isn't a strict comparison between DeepSeek 3.1 671B model specifically, there is a helpful diagram that we can speculate(추측) the overall trajectory.

![Pasted image 20260527220958](../../assets/notes/moe-inference/moe-inference-2.png)
Figure (deepseekmoe paper https://arxiv.org/pdf/2401.06066)

This is a plot from DeepSeekMoE paper, which is a 16B sparse model with ~2.8B parameter activated per token.

As we can see, while only ~2.8B parameters were activated, it is much better than similar size dense models  such as OPT 2.7B and is as performant as LLaMA2 7B.

TODO: add diagram

Another comparison of Qwen3-30B-A3B with other models, we can see that the performance is almost the same as Qwen3-14B.

So while it is hard to compare dense models vs sparse models in an apples-to-apples comparison (TODO: 맞는 표현?), we can roughly say that MoE models at least perform much better than same size in activated parameters dense models.

Probably same size dense model will perform better than MoE models, since MoE model has a massive capacity of knowledge and capability, but may lack the deep reasoning density that a dense model of the same total size would have.

### Are Experts really _domain specific_?

This is another point I wanted to clear. I am pretty sure many people heard of experts being an expert in some kind of domain/field and tokens related to it is routed to that part. I myself first heard the analogy of certain expert is good at math, other expert is good at science etc. While this can be intuitive, in reality this is a misleading analogy.

Todo: add diagram from mixtral of experts
We don't even need to dig deep into the literature to find out this. In the Mixtral of Experts paper, which is one of the most influential MoE paper, their experiment shows that there is almost no bias in different domain dataset. Yes the yellow part (DM Mathematics) in layer 31 is a little bit higher but overall there is no meaningful difference.

제한적으로 (todo: translate) there were expert that took responsibility of opening and closing paranthesis or using 띄어쓰기.

## 2. Challenges of Serving MoE Models

### How amount of tokens impact MoE Serving

Theoretically we only process few FFN experts for each token - which is much effecient(37B in DeepSeek V3.1) - as the amount tokens processed together increases, which can be due to either the growth of batch size or the growth of sequence length, each token may require to load a different part of the model as demonstrated in the figure below.

So as the number of requests in a batch increases, there is a highly likely chance of activating other experts, eventually might end up activating most of the parameters of the whole model (~671B).

What does this imply? This means when we serve a single token (theoretically), the memory bandwidth and compute are both small (We only activate 37B from 671B parameter). However as batch sizes grow and other tokens activate other experts as well, the workload for moving memory increases while compute increases only linearly.

In my previous note, I explained the memory needed for each forward pass roughly costs:
$$Memory move = Total model weight + KV cache read/write + activation memory$$

Since dense model always need to load all the parameters of the model, the cost of model weight doesn't increase when the size of processed tokens get bigger. Only the KV Cache scales in terms of sequence size and batch size.

However for Mixture-of-Expert models, the memory move for model weight also increases, (while capped by the total model parameter) additionally to the KV Cache growth, leading to a relatively worse compute:memory ratio than dense models. It is captured in the graph below, which shows a steeper slope compared to dense models.

$$Memory move = (activated expert weights + other shared weights) + KV Cache read/write + activation memory$$


The graph below shows the difference between MoE model and dense model as batch size(x axis) increases.

To summarize, while we still have the FLOPs efficiency and [memory sharing advantage](https://github.com/junuxyz/mlsys-notes/blob/main/notes/llm-inference-intro-p1.md#why-batching-requests-makes-each-token-generation-cheaper) due to batching, the relative burden of memory movement increases, leading to an already memory-bound LLM serving task into an even more memory-bound task.


### Scaling to Multi Node

Large-scale MoE models typically require multiple GPU nodes to serve efficiently. A _node_ usually refers to one physical server containing CPUs, RAM, NICs, local storage, and multiple GPU chips. The number of GPUs per node depends on the hardware setup, but in modern LLM serving contexts, one node commonly means an 8-GPU server.

Why do we need to go node scale? If we think of H100 GPUs(https://www.nvidia.com/en-us/data-center/h100/) which has 80GB of VRAM per chip, one node of H100 GPUs have 80x8=640GB of chip. However DeepSeek-V3.1 with 671B parameters needs at least 1.34TB just to store its model weights (if fp16). Since we also need to consider memory for KV Cache and activation memory, we need at least 3 nodes of H100 GPUs in order to load the model weight and run inference on it.

> Increasing the number of nodes operating within a single setup has a beneficial effect  
not only on the end-to-end performance but also on the per node performance.

According to an experiment on Perplexity's DeepSeek serving, they compared two setups - single 8-GPU H200 devices vs two 8-GPU H100 devices.

While serving large MoE models on a single H200 or B200 node is theoretically feasable and easier to maintain, this setup is usually far from optimal due to the reason explained above.


## MoE Inference Optimization

### Parallelism Overview

Here, we focus again the two major components of Transformer layer - Self Attention and FFN(MLP).

### Data Parallel Attention


### Expert Parallel FFN

While dense model can use TP(Tensor Parallelism) on both operations, since MoE model only shares self attention and then each tokens are routed into subset of experts, TP may be inefficient during FFN.

This is because tensor parallelism shards the FFN weight matrices themselves. Applying TP further splits a single expert’s weights across multiple GPUs, or even multiple nodes. As a result, computing one routed expert may require coordinated execution across several devices, introducing synchronization and communication on the latency-critical path.

The small expert dimension, such as `d_moe = 2048`, further worsens this by making each TP-sharded GEMM fragment too small for efficient blocked matrix multiplication.

Therefore we usually prefer Expert Parallelism(EP) which divides FFN weights in terms of experts to GPU nodes. Expert networks' parameters are the majority of the entire model parameters, which is 661B out of 671B.

### Considerations When Using Expert Parallelism

By using Expert Parallelism, it is very easy to make inference inefficient, so we need to carefully set and tune the configuration to seek maximum throughput and lowest latency.

**1. Communication overhead**

Expert parallelism increases total communication overhead to $d \times (n^E_r + n^E_s)$ where 
- $d$: model's hidden size(7168)
- $n^E_r$: the number of specialized experts a token is sent to by the router. For DeepSeek V3.1, $n^E_r = 8$.
- $n^E_s$: the number of common experts that process *every* token, regardless of the router's decision. For DeepSeek V3.1, $n^E_s = 1$.

While the dense model only interact with one set of weight per layer, DeepSeek V3.1's communication overhead is 9 times higher.

This means communication can become the bottleneck when using small number of devices(e.g., single or dual node) or bad inter-node communication (e.g., no NVLink support). Thus in these cases, considering tensor parallelism might be better.

**2. Expert Parallel Load Balancing**

Experts usually has non-uniform distribution, causing some experts to recieve more requests while other experts remain underutilized.

By naively serving this, it leads to uneven communication patterns and assymmetric computational loads across devices. Thus we use load balancing strategies that can mitigate these issues through intelligent expert distribution across devices to achieve more uniform computational loads.

Usually it is harder to load balance experts as the node scales. If there are not much nodes, more experts reside per GPU, which has less overall variance in terms of tokens routed. However, as experts per GPU decreases due to multi-node configuration, the gap between GPU with popular experts and unpopular (not frequently used) experts will increase leading to ineffeciency and performance degradation.


> Increasing the capacity factor (CF) increases the quality but increases communication costs and memory of activations. If all-to-all communications are slow, using a smaller capacity factor is better. A good starting point is using top-2 routing with 1.25 capacity factor and having one expert per core. During evaluation, the capacity factor can be changed to reduce compute.



In the perspective of resource management, we might need to load balance the tokens to all the experts to utilize the parallelism at most. For example, let's say we have 16 experts and only four experts gets selected most of the time while other twelve experts gets selected none. Then the GPU node where the "unpopular" expert network's parameter resides will stay underutilized, while the "popular" expert is busy processing most of the tokens given. The more time it takes for the four tokens to process all tokens, the more time the GPU nodes for unpopular expert network will be underutilized, which is significantly inefficient.

In order to solve this, Gshard paper introduces Expert Capacity - which is a threshold of how many tokens can be processed by one expert. If expert is at capacity, additional tokens are considered overflowed, and sent to the next layer via residual connections.


### Speculative Decoding in MoE models

https://apxml.com/courses/mixture-of-experts-advanced-implementation/chapter-4-efficient-moe-inference/speculative-decoding-moe
https://cohere.com/blog/mixture-of-experts-models-get-more-from-speculative-decoding



## User

>  highest Kᵣ/M affinity scores for experts distributed on each node, where Kᵣ represents the number of routed experts and M the maximum number of nodes per token.

so to be more accurate, K_r is the number of routed experts in "that" node right?

## Aurelle

사실 이 문맥에서 $K_r$은 특정 노드에 있는 전문가 수가 아니라, **모델 전체에서 한 토큰당 선택되는 총 라우팅 전문가 수**를 의미합니다.

DeepSeek V3/R1 아키텍처를 기준으로 설명하면 다음과 같습니다:
*   **$K_r = 8$**: 한 토큰이 매 레이어마다 선택하는 총 전문가 수입니다.
*   **$M$**: 한 토큰이 거칠 수 있는 최대 노드(GPU 서버) 수입니다.

문장의 정확한 메커니즘은 이렇습니다:
1.  각 노드별로 해당 노드에 할당된 전문가들 중 토큰과의 친화도(affinity)가 가장 높은 전문가들을 찾습니다.
2.  노드별로 상위 전문가들의 점수를 합산하여 "노드별 대표 점수"를 냅니다.
3.  이 점수가 가장 높은 **$M$개의 노드**를 선택합니다.
4.  선택된 $M$개의 노드 안에서만 최종적으로 $K_r$개의 전문가를 골라 토큰을 보냅니다.

따라서 여기서 $K_r$은 노드 내부의 전문가 숫자가 아니라, **"토큰 하나가 최종적으로 할당받아야 하는 전체 전문가 목표치(8개)"**를 의미하는 고정된 하이퍼파라미터입니다. [Locality Routing](https://alphaxiv.org/abs/N/A?page=14)

## User

그러면 M도 고정이고 K_r도 고정인거 아닌가..? 친화도가 뭔소리야

## Aurelle

네, 말씀하신 대로 **$K_r$(8개)**과 **$M$**은 모델 설정 시 정해지는 **고정된 숫자**가 맞습니다. 여기서 **친화도(Affinity Score)**는 모델의 **라우터(Router)**가 계산하는 확률값입니다.

이 과정을 더 쉽게 풀어서 설명해 드릴게요.

### 1. 친화도(Affinity Score)란?
토큰이 들어오면 모델 내부의 '라우터'라는 신경망이 "이 토큰은 1번 전문가와 0.8만큼 어울리고, 2번과는 0.1만큼 어울린다..."와 같은 점수를 매깁니다. 이 점수가 바로 **친화도**입니다.

### 2. 왜 그냥 높은 순서대로 안 고르고 $M$을 따지나요?
단순히 친화도가 높은 전문가 8개($K_r$)를 골랐는데, 하필 그 8개가 각각 서로 다른 8개의 노드(서버)에 흩어져 있다면 어떨까요? 토큰 하나를 처리하려고 서버 8대 사이에 데이터를 주고받아야 하므로 **통신 비용**이 너무 커집니다.

### 3. $K_r/M$의 의미 (친화도 합산 과정)
그래서 DeepSeek는 통신을 줄이기 위해 **"최대 $M$개의 서버만 방문하자"**는 제약을 둡니다.

*   **계산 방식:** 각 노드(서버)는 자기한테 있는 전문가들 중 상위 몇 개($K_r/M$개)의 친화도 점수를 합쳐서 **"우리 서버로 오면 이만큼 이득이다"**라는 대표 점수를 냅니다.
*   **결정:** 이 대표 점수가 가장 높은 **$M$개의 노드**를 먼저 찍습니다.
*   **최종 선택:** 그 선택된 $M$개의 노드 안에 있는 전문가들 중에서만 최종적으로 $K_r$(8개)를 골라 작업을 보냅니다.

> "During training, DeepSeek V3 implemented expert routing constraints ensuring each token routes to at most M nodes. Node selection follows the sum of the highest $K_r/M$ affinity scores for experts distributed on each node..." [Expert Routing](https://alphaxiv.org/abs/N/A?page=14)

결국 **친화도**는 라우터가 계산한 '적합도'이고, 이 과정을 거치는 이유는 **"전문가들 실력(친화도)도 중요하지만, 너무 여기저기 서버를 옮겨 다니면 느려지니까(통신 병목) 한 서버에 모여 있는 전문가들을 우선적으로 쓰겠다"**는 전략입니다.

## User

근데 이해가 안 되는 게 K_r = 8 이고 M=4라고 하면 친화도 점수라는 게 없고 그냥 2 만 나오고 끝이잖아 "가장 높은" 친화도 점수가 뭔소리야

## Aurelle

질문하신 부분의 핵심은 **친화도(Affinity Score)**가 '개수'가 아니라 **'점수(확률값)'**라는 점에 있습니다.

예를 들어 $K_r=8$, $M=4$라면, 한 노드당 **"가장 점수가 높은 전문가 2명($K_r/M$)의 점수를 합산"**하여 노드를 평가한다는 뜻입니다.

---

### 이해를 돕기 위한 구체적인 예시

한 토큰이 들어왔을 때, **노드 A**와 **노드 B**에 각각 전문가들이 있다고 가정해 보겠습니다. 라우터가 계산한 전문가별 친화도(점수)는 다음과 같습니다.

*   **노드 A (전문가 1~4번 보유)**
    *   전문가 1: **0.9** (매우 높음)
    *   전문가 2: **0.1** (낮음)
    *   전문가 3: 0.05
    *   전문가 4: 0.01
    *   👉 **노드 A의 평가 점수:** 상위 2명($K_r/M$)의 합 = **0.9 + 0.1 = 1.0**

*   **노드 B (전문가 5~8번 보유)**
    *   전문가 5: **0.5** (적당함)
    *   전문가 6: **0.4** (적당함)
    *   전문가 7: 0.3
    *   전문가 8: 0.2
    *   👉 **노드 B의 평가 점수:** 상위 2명($K_r/M$)의 합 = **0.5 + 0.4 = 0.9**

### 왜 이렇게 하나요?
위 예시에서 **노드 A**가 선택될 확률이 더 높습니다. 왜냐하면 노드 A에는 비록 2번 전문가는 별로지만, **1번 전문가가 압도적으로 뛰어나기 때문**입니다.

반면 **노드 B**는 전문가들이 골고루 괜찮지만, 노드 A의 1번 전문가만큼의 실력자는 없습니다.

결국 이 프로세스는 다음과 같은 의미입니다:
1.  **친화도 점수:** 라우터가 계산한 0~1 사이의 실수 값 (예: 0.95, 0.42 등).
2.  **가장 높은 $K_r/M$개:** 각 노드 내에서 "에이스 2명"을 뽑는 것.
3.  **점수의 합:** 그 에이스 2명의 실력 합계를 노드의 점수로 간주하여, **최종적으로 방문할 서버 $M$개**를 결정하는 기준이 됩니다.

> "Node selection follows the sum of the highest $K_r/M$ affinity scores for experts distributed on each node" [Node Selection](https://alphaxiv.org/abs/N/A?page=14)

즉, **$K_r/M$**은 **"합산할 전문가의 머릿수"**를 정하는 기준이고, **"가장 높은 친화도 점수"**는 그 머릿수만큼 에이스를 뽑을 때 기준이 되는 **라우팅 확률값**을 의미합니다.

## User

>  with prefill usually needing fewer resources than decode due to better compute utilization.

i think not only better compute utilization but also because prefill is much shorter(one time) isn't it?

## Aurelle

You are correct. The paper's claim that prefill needs fewer resources because of "better compute utilization" refers to **efficiency per GPU**, but your point explains why we need **fewer GPUs total** for that phase.

There are two distinct reasons why prefill requires fewer resources in a disaggregated (separated) setup:

### 1. Higher Compute Efficiency (The Paper's Point)
Prefill processes the entire input prompt at once as a large matrix multiplication. This is **compute-bound**, meaning the GPUs can run at nearly 100% of their theoretical peak performance (TFLOPS). In contrast, decoding generates one token at a time and is **memory-bound**, meaning the GPU spends most of its time waiting for data to move, leading to very low utilization of its actual processing power.

### 2. Execution Frequency (Your Point)
As you noted, prefill is a "one-time" event per request, while decoding is an iterative process that can run for thousands of steps.
*   **Prefill:** Processes $N$ tokens once.
*   **Decode:** Processes 1 token, $M$ times (where $M$ is the output length).

Because prefill is so much faster and more efficient, a small "prefill cluster" can handle the incoming traffic for a much larger "decode cluster." For example, if a prefill takes 100ms and the subsequent decode takes 10 seconds, that single prefill server is free to handle 99 other requests while the first one is still being decoded.

> "The prefill instance typically operates on fewer GPUs than the decode instance, reflecting the shorter duration and different resource requirements of prefill operations." [Disaggregation](https://alphaxiv.org/abs/N/A?page=34)

## User

> Specifically, in configurations exceeding 64 GPUs, the MLA weight parameters can consume greater memory resources than the expert layers themselves

근데 어차피 MLA weight이나 FFN(Expert) weight이나 같이 같은 비율로 복사되는거 아냐? 왜 갑자기 더 비중이 높아진다는거야?

## Aurelle

그 이유는 **Expert(FFN) 층은 '나눠서' 저장(Expert Parallelism)할 수 있지만, MLA 층은 모든 GPU에 '전체'를 복사(Data Parallelism)해야 하기 때문**입니다.

이 구조적 차이 때문에 GPU 숫자가 늘어날수록 MLA가 차지하는 비중이 급격히 커집니다.

### 1. Expert Layers (Expert Parallelism)
*   **전략:** 전체 671B(약 661B)의 파라미터를 GPU 개수만큼 **나눠서(Sharding)** 가집니다.
*   **비중:** GPU가 64대라면, 각 GPU는 전체 Expert 가중치의 $1/64$만 들고 있으면 됩니다. 즉, GPU를 늘릴수록 각 GPU가 부담하는 Expert 가중치 메모리는 **줄어듭니다.**

### 2. MLA Layers (Data Parallel Attention)
*   **전략:** MLA 가중치(약 10GB~11.4GB)는 모든 GPU가 **통째로(Replication)** 가지고 있어야 합니다.
*   **이유:** 논문에서 언급하듯, DeepSeek는 통신 효율을 위해 **Data Parallel(DP)** 방식으로 Attention을 처리합니다. 즉, 각 GPU가 서로 다른 문장을 처리하되, Attention 계산에 필요한 가중치는 모두 똑같이 들고 있어야 합니다. [Data Parallel Attention](https://alphaxiv.org/abs/N/A?page=14)

### 왜 64대 이상에서 역전되나요?
*   **GPU 1대일 때:** Expert(661GB) >> MLA(11GB)
*   **GPU 64대일 때 (Expert Sharding):** 
    *   Expert 메모리: $661GB / 64 \approx 10.3GB$
    *   MLA 메모리: **11.4GB (복사본)**
    *   👉 이 시점부터 **MLA 가중치가 Expert 가중치보다 더 많은 메모리를 차지**하게 됩니다.

> "Specifically, in configurations exceeding 64 GPUs, the MLA weight parameters can consume greater memory resources than the expert layers themselves. This duplication reduces available KV cache capacity..." [MLA Memory](https://alphaxiv.org/abs/N/A?page=14)

결국 GPU를 많이 쓸수록 Expert는 '엔빵'해서 가벼워지는데, MLA는 '복사본' 때문에 무게가 그대로라 비중이 역전되는 것입니다. 이 때문에 GPU를 무한정 늘리는 것이 무조건 유리하지 않고, KV 캐시를 저장할 공간이 부족해지는 트레이드오프가 발생합니다.


# Chat Transcript: MoE Perf Model TBO

## User

> With communication computation overlap, we define the total system performance as: Theoretical Performance Model ttotal = max(tbottleneck_MLA + tbottleneck_EP, tcommunication) 5/7/26, 2:29 PM MoE Inference Economics from First Principles https://www.tensoreconomics.com/p/moe-inference-economics-from-first 16/46  Without TBO, we can (1) look at the memory loading time and compute time for each block (EP and attention) and take the maximum; (2) add the communication time; and (3) consider imbalanced experts: The model operates under the following assumptions: No computational and memory loading overhead from the DeepEP TBO communication library. This assumption does not hold in practice, as the library launches a non-negligible number of CUDA kernels. All computations and weights are performed and stored in FP8, with the exception of communication operations, where dispatch occurs in BF16. This assumption is largely accurate since over 98% of parameters reside in expert weights, which utilize 8-bit quantization. The analysis focuses exclusively on decode performance without considering prefill operations. Theoretical derivations for prefill performance will be presented.

이 부분부터 확 이해가 안 가는데 쉽게 설명해줄래?

## Aurelle

이 논문에서 설명하는 성능 모델은 **'토큰 한 개를 만드는 데 시간이 얼마나 걸리는가'**를 계산하는 식입니다. 핵심 내용을 3가지 포인트로 요약해 드립니다.

### 1. 병목 현상(Bottleneck) 찾기
모델은 크게 세 부분으로 나뉩니다:
*   **MLA (어텐션):** 문맥을 이해하는 단계
*   **EP (전문가 연산):** MoE 모델의 핵심 계산 단계
*   **Communication (통신):** 여러 GPU 간에 데이터를 주고받는 시간

각 단계에서 **'메모리 읽기 속도'**와 **'연산 속도(GPU 파워)'** 중 더 느린 쪽이 그 단계의 시간이 됩니다.

### 2. TBO(Two-Batch Overlap) 유무의 차이
*   **TBO가 없을 때 ($t_{total} = MLA + EP + 통신$):** 요리를 할 때 재료 손질하고, 요리하고, 서빙하는 것을 순서대로 하는 것과 같습니다. 모든 단계의 시간을 다 더해야 합니다.
*   **TBO가 있을 때 ($t_{total} = \max(\text{계산}, \text{통신})$):** 재료 손질(계산)과 서빙(통신)을 동시에 하는 방식입니다. 이 경우 **둘 중 더 오래 걸리는 쪽**이 전체 작업 시간이 됩니다. 즉, 계산하는 동안 통신을 미리 끝내버려 시간을 아끼는(Hiding) 전략입니다.

### 3. 주요 가정 (단순화)
*   **FP8 사용:** 모델의 대부분을 8비트(FP8) 데이터 타입으로 처리한다고 가정합니다. 용량은 줄이고 속도는 높이는 방식입니다.
*   **디코딩(Decode) 전용:** 긴 문장을 처음 읽는 '프리필(Prefill)' 단계는 제외하고, 답변을 한 글자씩 생성하는 '디코딩' 단계의 경제성만 분석합니다.
*   **오버헤드 무시:** 소프트웨어가 작동하며 발생하는 아주 미세한 지연 시간은 계산에서 제외한 '이론적 최댓값' 모델입니다.

결국 **"통신 속도가 계산 속도보다 빠르면 통신 시간은 '0'이나 다름없게 만들 수 있다"**는 것이 이 수식의 핵심 아이디어입니다. [Inference Economics](https://alphaxiv.org/abs/None?page=16)

## User

No computational and memory loading overhead from the DeepEP TBO communication library. This assumption does not hold in practice, as the library launches a non-negligible number of CUDA kernels.

이건 뭔데?

## Aurelle

이 문장은 **"이론은 완벽해 보이지만, 실제로는 공짜가 아니다"**라는 경고입니다. 구체적인 의미는 다음과 같습니다.

### 1. DeepEP와 TBO의 역할
DeepSeek이 만든 **DeepEP**라는 라이브러리는 여러 GPU 사이에서 데이터를 주고받는 역할을 합니다. **TBO(Two-Batch Overlap)**는 '계산하는 동안 통신을 동시에 해서' 시간을 아끼는 기술입니다.

### 2. 이론적 가정 (현실과 다른 점)
논문의 수식에서는 이 "동시 처리"를 관리하는 데 드는 비용이 **0(무시 가능)**이라고 가정했습니다. 즉, 계산과 통신을 겹치게 만드는 '관리자'가 아무런 대가 없이 일한다고 본 것입니다.

### 3. 실제 발생하는 비용 (CUDA 커널)
하지만 실제로는 이 관리 작업을 위해서 GPU에 **CUDA 커널(작은 실행 단위)**을 아주 많이 던져야 합니다. 
*   **커널 실행 오버헤드:** GPU에게 "이제 통신 시작해", "데이터 다 왔니?"라고 명령을 내리는 것 자체가 GPU의 자원과 시간을 잡아먹습니다.
*   **결과:** 이론상으로는 계산과 통신을 완벽히 겹쳐서 시간을 획기적으로 줄일 수 있을 것 같지만, 실제로는 이 '관리용 커널'들이 실행되느라 이론만큼의 속도는 안 나온다는 뜻입니다.

결론적으로, 이 수식으로 계산한 결과는 **"최상의 시나리오"**이며 실제 성능은 이보다 조금 더 느릴 수 있음을 인정하는 대목입니다. [Inference Economics](https://alphaxiv.org/abs/None?page=16)




## References

https://huggingface.co/blog/moe
https://arca.live/b/alpaca/139244272
