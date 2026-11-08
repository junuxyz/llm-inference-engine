
# Cohere:


> But during verification, K+1K+1 tokens may each route to different experts, potentially loading far more weights from memory than a single-token decode would. Does this extra loading erase the speedup that speculative decoding is supposed to deliver?


MoESD paper: gains first increase with non-monotonic(비단조적인) speedup curve where gains first increase with batch size before declining.

temporal correlation in expert routing.

Using vLLM, we benchmarked SD speedup across batch sizes for both a dense and a MoE model
gains are highest at low BS where the model is bandwidth-bound.
![Pasted image 20260731143741](../assets/notes/moesd/moesd-1.png)

Q. what is the draft model that is used?
=> not shared

artithmetic intensity analysis

AI = T(k+S) / N + S => this is kinda hard to understand because k is highly dependent per T so there is no nuance of "uniqueness" here.

three groups
1. low bs: Verification adds extra expert weight loading on top of decode cost, limiting SD gains.
2. moderate bs (sweet spot): decode and verification load nearly all experts -- almost no verification overhead because decode already loads almost all experts 
		Because AI remains low (thanks to sparsity), the model stays bandwidth-bound, making verification tokens nearly free. SD gains peak here.
		-> q. i dont get this part. also why is low AI good? isn't it bad ?? => o ok i get the low AI part (because we can use additional compute for draft tokens but still don't get "thanks to sparsity" does this mean it loads partial FFN so the AI increase is much lower than dense network ? e.g. dense network needs to load N x FFN weights while moe just needs to load N x FFN weights /k => this means even though after all experts are activated (all loaded) only k experts are calculated which makes smaller ops ?)
		
3. high bs: AI is compute bound so SD is no longer useful. the sparser model (lower k / N) it is, the longer the bandwidth-bound.


Two levers of architecture:
- sparser model (lower k:N): widens the sweet spot
- shared experts: reduce cost for low BS but reaches to compute bound transition earlier because effective k/N is also raised. -> Q. don't exactly understand this part. => this means shared experts makes routed token ratio smaller, so better in low BS, but it also makes AI higher from k/N to k+s/N+s


for high target bs: SD benefits maximally at: 
- lowering k / N
- increasing routed (Reducing shared)

for low target bs: shared experts are benefitial

but these are architectural twerks not necessarily what inference eng can knob / tune


## expert routing and verification cost

1. uniform baseline: all k are independent
![Pasted image 20260731153227](../assets/notes/moesd/moesd-2.png)
2. independence baseline: p_e from data but tokens are still independent
![Pasted image 20260731153239](../assets/notes/moesd/moesd-3.png)

Dont exactly understand this part
Uniform baseline imagines every expert is equally popular and each token routes independently: overlap happens only by random chance. Independence baseline uses the model’s real expert popularities ($p_e$)—some experts may be selected 10× more often—but conceptually shuffles token order, so adjacent tokens remain unrelated. Empirical means measuring the actual expert sets of consecutive tokens without shuffling, preserving both popularity and temporal correlation.

Therefore, `independence − uniform` measures overlap caused by popular experts, while `empirical − independence` isolates extra overlap because neighboring tokens tend to express related features. In the reported result, overlap is 6.25% uniform, 11.8% from real popularity alone, and 38.1% empirically—so temporal correlation explains most of the additional overlap.


3. empirical (actual data): measure directly from consecutive toekns preserving temporal correlation

the more experts are shared between consecutive verification tokens, the fewer unique weights must be loaded.

### bs = 1 is good

at bs 1, Tt(1)/Tt(4) = 0.8 while this drops to 0.65 at BS=2

At very low bs, non-expert operations such as attn, norms, communication, kernel launches are overheads.

>  At BS=1, verifying 4 tokens in one pass amortizes these fixed overheads unusually well.

q. what does this exactly mean without abstracting it

## conclusion

1. MoE’s low arithmetic intensity (k/N) keeps the model bandwidth-bound to much higher batch sizes than dense models, creating a non-monotonic speedup curve with a sweet spot at moderate BS where verification is nearly free.
-> q. so if i understood it correctly:
- without thinking about SD at the moment: As MoE model's batch size increases, the experts activated is already somewhat non-linear (because each tokens in the batch can activate experts in a certain probability)
- so with low batch size, SD can be limited because verification for k tokens are additional cost (we load just to verify)
- but when batch size of SD is not that big to be compute bound but still activates almost all weights, SD is even better because verification cost relatively decreases as experts are all activated.
- one question tho: isn't the main advantage of MoE loading less experts? if we increase the batch size so almost all experts are loaded, what's the advantage of using MoE against dense models? => still use fraction (k) of experts on compute -> low AI so MoE does loses its memory-loading advantage but remains computation and large parameter capacity.
- also so there's a period of "use all experts but still memory bound" before we hit compute bound due to increased BS?

1. temporal correlation in expert routing significantly reduces the number of unique experts loaded during verification, from the naïve (K+1)(K+1) x worst case to just 1.25–1.42× at BS=1.


https://cohere.com/blog/mixture-of-experts-models-get-more-from-speculative-decoding
https://huggingface.co/blog/lujangusface/tw-eagle3-minimax



---


The Hidden Expansion Between MoE Routing and GPU Work During Speculative Decoding


How much does a speculative MoE routing trace expand as it passes through expert alignment, block padding, kernel launch, and memory access in production inference engines?


Model:
Qwen3-30B-A3B-FP8

Engine/backend:
SGLang EAGLE-3 + Triton MoE
EP=1
eager mode first

Shapes:
AR M=1
chain M=2,4,8
tree node budgets 7,15,31,63

Metrics:
logical assignments
unique experts
padded rows
valid blocks
capacity/early-exit blocks
gate-up/down latency
DRAM/L2 traffic

Counterfactual:
concentrated / uniform / same-U-skew / real tree routing replay

Second engine:
vLLM Triton operator replay


논리적 routing 결과가 실제 GPU work로 변환되는 각 단계의 정확한 accounting을 만들고, 어디에서 amplification이 생기는지—혹은 생기지 않는지—밝히는 것.

