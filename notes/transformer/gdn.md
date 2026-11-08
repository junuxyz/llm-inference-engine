
# Gated DeltaNet Explained

I couldn't find a clear explanation of GDN, for someone who likes simple explanation like I do. I especially found out it was hard to understand GDN since many variables and states come out from no where, which hindered me to understand the bigger picture. So I decided to write about it myself. I will write in the similar style I did in the [MLA note](../transformer/mla.md).

## What is GDN and Why do we use it?

I think it's always good to have a clear picture of the overview before going into the details right away, since you can at least understand what it is and why we use it.

You might have heard GDN or GDN-derived Attention 
GDN, or GatedDeltaNet is a form of linear attention method, that tries to reduce the memory cost especially when context length increases. So we're essentially just changing the Attention module to GDN, instead of GQA or MLA etc.


If KV Cache (whether it be MHA, GQA, or MLA) is the information of past tokens are saved, $S$ does the same 역할 for GatedDeltaNet.




- `α` (decay gate) controls how fast the memory decays or resets over time,
- `β` (update gate) controls how strongly new inputs modify the state.


- `A_init` is a temporary random **initial decay-rate magnitude** for each head; it initializes `A_log` and is not used afterward.
- `A_log` is the learned log-parameterization of that positive rate, so `exp(A_log) > 0`; the minus sign then guarantees decay rather than growth.
- `dt_bias` is a learned per-head offset controlling the effective step size via `softplus(W_alpha(x) + dt_bias)`.

Thus $\alpha_t=\exp[-\exp(A_{\log})\,\mathrm{softplus}(W_\alpha x_t+dt_{\text{bias}})]\in(0,1]$: larger rate or step size means faster forgetting.

맞습니다. 학습되는 파라미터는 `A_log`이고, forward 시 실제 양수 decay rate를 `A = exp(A_log)`로 복원합니다. 즉 optimizer는 `A_log`를 업데이트하지만, 모델 계산에는 `A_log.exp()`가 사용되어 𝐴 >0이 항상 보장됩니다.




# Prerequisites

## Some GDN Maths


![[Pasted image 20261029225132.png]]

https://arxiv.org/pdf/2312.06635
## Inside H100

