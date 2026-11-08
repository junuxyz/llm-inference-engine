# Gated DeltaNet Inference Arithmetic

Gated DeltaNet (GDN) is a linear recurrent token mixer that combines two memory operations: 
1. a scalar gate can erase the whole state
2. while the delta rule can overwrite the value associated with one key.<sup><a href="#reference-1">[1]</a></sup> 

GDN is no longer only a research architecture, but appears in modern frontier models such as Qwen3-Next, Qwen3.5, and OLMo Hybrid.<sup><a href="#reference-2">[2]</a></sup>

This note develops a performance model for GDN inference heavily inspired by *Transformer Inference Arithmetic*.<sup><a href="#reference-3">[3]</a></sup>

1. How many FLOPs does one GDN token require?
2. How large is the recurrent state?
3. What changes between prefill and decode?
4. When does the recurrent core matter more than the surrounding projections?
5. What does “constant-memory decode” actually mean in a hybrid model?

## Scaled Dot Product Attention

SDPA, introduced in Attention is All You Need can be written as:

O = softmax(qK^T/sqrt(dk)) V

### FLOP counting for SDPA

Assumptions:
- We exclude special functions such as `exp`, `sqrt`, `comparison` etc. in FLOP count and primarily count matmul FLOPs which are the dominant factor.

which can be decomposed as:

S=QK⊤ S~=dk​​S​ S~=S~+M A=softmax(S~) O=AV

1. QK^T is (n,d) (d,n) => 2n^2d

2. S/sqrt(d_k)
sqrt and division 1 + sqrt for n^2 elements so approximately n^2

3. softmax()

n(n-1) comparison
n subtraction per row (xn) = n^2
sum n-1 per row(xn) = n(n-1)
normalize (n^2)

adds up to 3n^2 - n FLOPs

Leading to about 3n^2

4. AV (n,n) (n, d) => 2n^2d

So the total FLOPs are about (4+4d)n^2 which in dominant terms is O(n^2d).


## Linear Attention

The quadratic increase in FLOPs becomes 


## Assumptions and notation

We count a multiply-add as two FLOPs.

| Symbol        | Meaning                                                              |
| ------------- | -------------------------------------------------------------------- |
| $B$           | batch size, or number of live sequences                              |
| $T$           | prompt or current context length                                     |
| $C$           | prefill chunk size, commonly 64                                      |
| $d$           | model hidden size                                                    |
| $H_k$         | number of query/key heads                                            |
| $H_v$         | number of value/state heads                                          |
| $d_k$         | key dimension per head                                               |
| $d_v$         | value dimension per head                                             |
| $D_k=H_kd_k$  | total projected query/key width                                      |
| $D_v=H_vd_v$  | total projected value width                                          |
| $c$           | causal depthwise-convolution width                                   |
| $s_w,s_a,s_S$ | bytes per weight, activation/KV element, and recurrent-state element |

The original formulation uses the same number of heads for $q$, $k$, and $v$. Production variants may use grouped value attention (GVA), with $H_v>H_k$. This is easy to understand if you already know GQA (Grouped-Query Attention), which groups multiple query heads to a key head. Likewise, GVA groups multiple value heads to key head.

## The answer in four equations

Let us first assume single head for simplicity. For one value head, the persistent state is a matrix $S_t\in\mathbb{R}^{d_v\times d_k}$. The recurrent step can be written as:

1. decay the original State vector.
$$\bar S_t=\alpha_tS_{t-1}$$

For $\alpha_t$ we use a scaling factor 

2. apply the new key vector to the decayed State vector, which approximates value vector.
$$\hat v_t=\bar S_tk_t$$

However there are some errors . In order to minimize it, we apply delta amount in the strength of $\beta_t$. $\beta_t$ means how strong we want to add the correction.

3. apply only the delta amount in the strength of $\beta_t$ 
$$S_t=\bar S_t+\beta_t(v_t-\hat v_t)k_t^\top$$

$$o_t=S_tq_t$$

From these equations, the main decode results follow immediately:

$$\text{state elements}=BH_vd_kd_v$$

$$\text{recurrent-core FLOPs/token}\approx 7BH_vd_kd_v$$

$$\text{ideal recurrent-state traffic/token}\approx 2s_SBH_vd_kd_v$$

$$\text{core arithmetic intensity}\lesssim\frac{7}{2s_S}\ \text{FLOP/byte}$$

If the state is FP32, the last number is only $7/8=0.875$ FLOP/byte. The decode recurrence is therefore intrinsically bandwidth-bound. It also remains bandwidth-bound as the batch grows because every sequence owns a different state.

The important qualification is that this describes the **recurrent core**, not the entire GDN layer. Dense projections often cost far more FLOPs and move far more bytes at small batch sizes.

## From the paper equation to executable math

The GDN paper defines the update as:<sup><a href="#reference-1">[1]</a></sup>

$$S_t=S_{t-1}\left(\alpha_t(I-\beta_tk_tk_t^\top)\right)+\beta_tv_tk_t^\top$$

Because $\alpha_t$ and $\beta_t$ are scalars for a head, this is equivalent to:

$$S_t=\alpha_tS_{t-1}+\beta_t(v_t-\alpha_tS_{t-1}k_t)k_t^\top$$

The second form exposes the execution order:

1. **Forget:** decay every element of the fast-weight matrix by $\alpha_t$.
2. **Read old value:** retrieve the value currently associated with $k_t$.
3. **Compute error:** compare that old value with the new target $v_t$.
4. **Delta write:** write the error back along the $k_t$ direction.
5. **Read output:** query the updated state with $q_t$.

If $k_t$ is unit-normalized, reading the state back at the same key gives:

$$S_tk_t=(1-\beta_t)\bar S_tk_t+\beta_tv_t$$

Thus $\beta_t=1$ replaces the old value at that key, while $\beta_t=0$ performs no key-specific write. Separately, $\alpha_t\rightarrow0$ clears the entire old state. This is the useful intuition behind combining a delta rule with a forget gate.

In common implementations, the model predicts raw gate values $a_t,b_t$ and applies parameterizations such as:

$$g_t=-\exp(A_{\log})\operatorname{softplus}(a_t+\text{dt\_bias}),\qquad \alpha_t=\exp(g_t),\qquad \beta_t=\sigma(b_t)$$

Queries and keys are usually L2-normalized, and $q$, $k$, and $v$ pass through short causal depthwise convolutions before the recurrence.<sup><a href="#reference-1">[1]</a></sup><sup><a href="#reference-5">[5]</a></sup>

## Decode FLOPs: the recurrent core

Let $D=d_kd_v$ for one state head. A direct logical FLOP count is:

| Operation | Shape | FLOPs per value head |
| --- | --- | ---: |
| $\bar S_t=\alpha_tS_{t-1}$ | $d_v\times d_k$ | $D$ |
| $\hat v_t=\bar S_tk_t$ | matrix-vector | $2D$ |
| $e_t=\beta_t(v_t-\hat v_t)$ | vector | $2d_v$ |
| $S_t=\bar S_t+e_tk_t^\top$ | rank-1 update | $2D$ |
| $o_t=S_tq_t$ | matrix-vector | $2D$ |
| **Total** |  | **$7D+2d_v$** |

Across the batch and all value heads:

$$F_{\text{recur,decode}}=BH_v(7d_kd_v+2d_v)\approx7BH_vd_kd_v$$

L2-normalizing $q$ and $k$, forming $\alpha$ and $\beta$, and applying output RMSNorm/gating add only $O(B(H_kd_k+H_vd_v))$ work. They can still affect latency because reductions and transcendental instructions do not run like tensor-core GEMMs, but they do not change the leading arithmetic term.

Kernel fusion does not remove these mathematical operations. It reduces memory round trips. FLA's fused recurrent kernel keeps a tile of $S$ in FP32 registers, applies decay, retrieval, rank-1 update, and output read, then writes the final state once.<sup><a href="#reference-4">[4]</a></sup> For single-token decode, the optimistic state traffic is therefore one state load plus one state store:

$$M_{\text{recur,decode}}\gtrsim2s_SBH_vd_kd_v$$

An unfused implementation that materializes $\bar S$, $\hat v$, and the updated $S$ can move several times more data.

## The full GDN token mixer

The recurrence is surrounded by projections, convolution, normalization, and an output gate. A common GDN layer computes:

$$q,k,v,z,a,b=\operatorname{Linear}(x)$$

where $z$ gates the normalized output and $a,b$ parameterize $\alpha,\beta$. Ignoring small vectors such as $A$ and `dt_bias`, the number of dense projection parameters is:

$$P_{\text{proj}}=d(2D_k+3D_v+2H_v)$$

The terms are two $d\rightarrow D_k$ projections for $q,k$; three value-width matrices for $v,z$, and the output projection; and two $d\rightarrow H_v$ gate projections.

For one token per sequence:

$$F_{\text{proj}}=2BP_{\text{proj}}$$

The three depthwise convolutions add approximately:

$$F_{\text{conv}}\approx2Bc(2D_k+D_v)$$

Putting the leading terms together:

$$F_{\text{GDN,decode}}\approx B\left[2P_{\text{proj}}+2c(2D_k+D_v)+7H_vd_kd_v\right]$$

At batch one, projection weights alone contribute about $s_wP_{\text{proj}}$ bytes of HBM traffic if they are not already resident on chip. Batching reuses those weights across sequences, so projection arithmetic intensity rises roughly with $B$. The recurrent state cannot be shared across sequences, so its arithmetic intensity does not receive the same benefit.

This produces a useful serving rule:

> Small-batch GDN decode is usually dominated by reading layer weights. As batch size grows and weight reads are amortized, the fixed per-sequence state traffic and the low-throughput recurrent kernel become increasingly visible.

## Prefill: same recurrence, different schedule

### Naive recurrent prefill

Running the decode recurrence $T$ times is mathematically valid:

$$F_{\text{recur,prefill}}\approx7BTH_vd_kd_v$$

It is linear in sequence length and can keep one state tile on chip for many tokens, but the loop is sequential along $T$. That makes it difficult to use the GPU's tensor cores efficiently.

### Chunkwise parallel prefill

The hardware-efficient algorithm divides the sequence into chunks of $C$ tokens. Within a chunk, the product of the delta-rule transition matrices is represented in compact WY form. The state transfer across each chunk and the outputs inside it are then expressed mostly as matrix multiplications.<sup><a href="#reference-1">[1]</a></sup>

Conceptually, each chunk $j$ computes a state transform and a write term:

$$S_{j+1}=S_jF_j+G_j$$

and its token outputs combine reads from the incoming state with causal, within-chunk interactions. The exact coefficients are more involved than the recurrent equation, but the performance shape is simple. For fixed $C$, the work remains linear in $T$:

$$F_{\text{chunk core}}=\Theta\left(BH_vT\left[d_kd_v+C(d_k+d_v)+C^2\right]\right)$$

The $Td_kd_v$ term comes from state-to-chunk and chunk-to-state matrix multiplications. The $TC(d_k+d_v)$ and $TC^2$ terms come from the within-chunk key interactions and triangular/WY transform. GVA can reuse some query/key-side work when several value heads share a key head, so this expression is a deliberately simple upper-level model rather than an exact kernel instruction count.

Chunking improves speed for two reasons:

- It converts matrix-vector and rank-1 operations into matrix multiplications with a token dimension of $C$.
- It amortizes reading a state across $C$ prompt tokens instead of one decode token.

Chunking does **not** change the model's result, remove the recurrence between chunks, or make the prompt free. Prefill still performs work proportional to $T$.

### Persistent cache versus prefill scratch

After prefill, only the final state must persist for decode:

$$M_{\text{persistent state}}=s_SBH_vd_kd_v$$

However, a chunkwise kernel may materialize one boundary state per chunk so that a later kernel can compute all chunk outputs in parallel. For such an implementation, temporary state scratch is approximately:

$$M_{\text{boundary scratch}}\approx s_aB\left\lceil\frac{T}{C}\right\rceil H_vd_kd_v$$

FLA's current chunked forward path allocates a tensor with this shape, while the final recurrent state is stored separately in FP32.<sup><a href="#reference-6">[6]</a></sup> This is an implementation workspace, not a context-growing inference cache, but it can dominate peak memory during a long prefill. More fused, split, or recompute-heavy implementations may make a different time-memory tradeoff.

## Cache arithmetic: GDN versus attention

A full-attention layer stores one key and one value per context token:

$$M_{\text{KV}}(T)=s_{KV}BT(H_{KV,k}d_{KV,k}+H_{KV,v}d_{KV,v})$$

A GDN layer stores one fixed matrix per value head plus a small convolution history:

$$M_{\text{GDN cache}}=B\left[s_SH_vd_kd_v+s_a c(2D_k+D_v)\right]$$

Ignoring the smaller convolution state, the capacity crossover is:

$$T_{\text{capacity cross}}=\frac{s_SH_vd_kd_v}{s_{KV}(H_{KV,k}d_{KV,k}+H_{KV,v}d_{KV,v})}$$

For an apples-to-apples single-head comparison with $d_k=d_v=d_h$, equal K/V head counts, an FP32 GDN state, and a BF16 KV cache:

$$T_{\text{capacity cross}}=d_h$$

Below this length, the fixed GDN matrix may occupy more capacity than a short KV cache. Above it, attention cache grows without bound while GDN state stays fixed.

Decode traffic has a similar but not identical crossover. Attention reads the old KV cache once per step; an optimized GDN kernel reads and writes its state. Under the same simplified dimensions:

$$T_{\text{traffic cross}}\approx2d_h$$

These are arithmetic crossover points, not guaranteed latency crossover points. Attention and GDN kernels have different parallelism, occupancy, layouts, and precision behavior.

| Phase | Full attention core, per head | GDN core, per state head |
| --- | --- | --- |
| Prefill compute | $\Theta(T^2d_h)$ | $\Theta(T[d_kd_v+C(d_k+d_v)+C^2])$ |
| Persistent cache | $\Theta(Td_h)$ | $\Theta(d_kd_v)$ |
| Decode compute at context $T$ | $\Theta(Td_h)$ | $\Theta(d_kd_v)$ |
| Decode cache traffic | $\Theta(s_{KV}Td_h)$ read | $\Theta(2s_Sd_kd_v)$ read/write |

“GDN decode is $O(1)$” means constant with respect to context length. It does not mean one arithmetic operation, zero cache, or necessarily lower latency at every sequence length.

## Worked example: Qwen3-Next-80B-A3B

Qwen3-Next is a useful concrete example because its public config and implementation expose all relevant dimensions.<sup><a href="#reference-5">[5]</a></sup><sup><a href="#reference-7">[7]</a></sup>

| Quantity | Value |
| --- | ---: |
| $d$ | 2,048 |
| $H_k,d_k$ | $16,128$ |
| $H_v,d_v$ | $32,128$ |
| convolution width $c$ | 4 |
| total layers | 48 |
| GDN / full-attention pattern | 3 / 1, hence 36 GDN and 12 attention layers |
| weight/activation dtype | BF16 |
| recurrent-state dtype in the FLA path | FP32 |

### One GDN layer

The state contains:

$$H_vd_kd_v=32\cdot128\cdot128=524{,}288\ \text{elements}$$

At FP32 this is exactly 2 MiB per request. An optimized decode step reads and writes it, so the state contributes an optimistic 4 MiB of HBM traffic per GDN layer per generated token.

The recurrent arithmetic is:

$$7H_vd_kd_v=3{,}670{,}016\ \text{FLOPs/token}\approx3.67\ \text{MFLOPs/token}$$

The dense projection parameter count is:

$$P_{\text{proj}}=2048[2(2048)+3(4096)+2(32)]=33{,}685{,}504$$

Thus the projections cost about 67.37 MFLOPs/token and occupy about 64.25 MiB in BF16. The depthwise convolution adds only about 65.5 KFLOPs/token. Before the MoE block is even considered, the GDN recurrent core is only about five percent of this token mixer's arithmetic.

At batch one, a useful idealized lower-bound ledger is therefore:

| Component | FLOPs/token | Dominant bytes/token |
| --- | ---: | ---: |
| Input/output projections | 67.37M | 64.25 MiB of BF16 weights |
| Recurrent core | 3.67M | 4 MiB FP32 state read + write |
| Depthwise convolution | 0.066M | small weights and 64 KiB conv cache |

The table explains why “the state update is bandwidth-bound” and “the layer is weight-bandwidth-bound at batch one” can both be true.

### Whole-model persistent cache

Across 36 GDN layers, the recurrent states occupy:

$$36\cdot2\ \text{MiB}=72\ \text{MiB/request}$$

The GDN convolution histories add roughly 2.25 MiB per request in BF16.

Qwen3-Next is hybrid, so its 12 full-attention layers still allocate a normal KV cache. Each attention layer stores:

$$2\cdot H_{KV}\cdot d_h\cdot2\ \text{bytes}=2\cdot2\cdot256\cdot2=2\ \text{KiB/token}$$

Across 12 attention layers that is 24 KiB per context token per request. Consequently:

- at 3,072 tokens, the attention KV cache is about 72 MiB, equal to all GDN recurrent states;
- at 32K tokens, attention KV is about 768 MiB;
- at 262,144 tokens, attention KV is about 6 GiB.

GDN removes context growth from three quarters of the token-mixing layers, not from the model as a whole.

### Long-prefill scratch

With $C=64$, a straightforward chunk implementation stores a BF16 boundary state of about 1 MiB for each chunk. At $T=4{,}096$, 64 boundaries require roughly 64 MiB of temporary state storage for one GDN layer. At $T=262{,}144$, 4,096 boundaries would require roughly 4 GiB. This memory can be released or reused layer by layer and is not retained during decode, but it is a real prefill peak-memory concern.

## Roofline and latency estimates

For any component, an optimistic device-time floor is:

$$t\ge\max\left(\frac{F}{\text{peak FLOP/s}},\frac{M}{\text{HBM bandwidth}}\right)$$

For the recurrent decode core with an FP32 state:

$$\frac{F}{M}\lesssim0.875\ \text{FLOP/byte}$$

This is far below the ridge point of modern accelerators, so adding tensor-core throughput alone cannot materially accelerate the recurrence. Useful optimizations instead target state traffic and overhead: fuse the entire recurrence, choose a state layout with coalesced access, keep tiles in registers, reduce redundant $q/k$ loads under GVA, and launch enough independent state/value-head tiles to fill the GPU.

The full layer has a mixed roofline:

- projection GEMMs become more compute-efficient as batch or prefill token count grows;
- the decode recurrence remains a low-intensity per-sequence operation;
- chunkwise prefill turns the recurrence into higher-intensity GEMMs but may consume substantial boundary-state scratch;
- hybrid attention layers eventually reintroduce context-length-dependent KV traffic.

A single “FLOPs per token” number therefore cannot predict GDN latency. At minimum, keep separate ledgers for projection weights, recurrent state, prefill workspace, and any attention KV cache.

## Tensor parallelism

GDN state is naturally shardable across value heads. If tensor parallelism assigns different state heads to different devices, the recurrent core itself needs no cross-device communication. The output projection then combines head shards in the same way a row-parallel attention output projection does, usually requiring a reduction of a $d$-wide activation per layer.

The arithmetic per device is approximately divided by the tensor-parallel degree only when the head and projection dimensions shard evenly. Small head counts, GVA mappings, replicated gate parameters, and the output collective can prevent ideal scaling. Decode can become launch- or communication-bound before it becomes compute-bound.

## Common mistakes

1. **Counting only $7H_vd_kd_v$ FLOPs.** This ignores the usually larger input, gate, and output projections.
2. **Calling the state a zero-sized KV cache.** GDN has no per-token KV cache, but its fixed $d_k\times d_v$ state can be larger than a short attention cache.
3. **Assuming the state uses the model dtype.** Optimized implementations commonly keep the final recurrent state in FP32 even when weights and activations are BF16.
4. **Treating linear-time prefill as fully parallel.** The naive recurrence is sequential; chunkwise parallelism is the algorithm that exposes useful GEMMs.
5. **Confusing persistent cache with workspace.** The final GDN state is constant-size, while a chunkwise prefill may allocate boundary states proportional to $T/C$.
6. **Forgetting the convolution cache.** It is small relative to the recurrent matrix, but it is part of the per-request state.
7. **Forgetting hybrid attention.** A 3:1 GDN/attention model still has a context-growing KV cache in one quarter of its layers.
8. **Equating asymptotic complexity with latency.** At short context, a highly optimized attention kernel may beat a recurrent kernel despite worse asymptotics.

## A compact calculator

For a model config, the following ledger is usually enough:

$$\boxed{P_{\text{proj}}=d(2H_kd_k+3H_vd_v+2H_v)}$$

$$\boxed{F_{\text{decode}}\approx B\left[2P_{\text{proj}}+2c(2H_kd_k+H_vd_v)+7H_vd_kd_v\right]}$$

$$\boxed{M_{\text{persistent}}\approx B\left[s_SH_vd_kd_v+s_a c(2H_kd_k+H_vd_v)\right]}$$

$$\boxed{M_{\text{state traffic/decode}}\gtrsim2s_SBH_vd_kd_v}$$

Then add the MLP or MoE arithmetic, weight bytes, hybrid attention KV cache, tensor-parallel communication, and implementation-specific prefill workspace. Those additions turn a GDN token-mixer estimate into a full-model serving estimate.

## References

<ol>
  <li id="reference-1"><a href="https://arxiv.org/abs/2412.06464">Yang, Kautz, and Hatamizadeh, “Gated Delta Networks: Improving Mamba2 with Delta Rule,” ICLR 2025</a>.</li>
  <li id="reference-2"><a href="https://github.com/NVlabs/GatedDeltaNet">NVLabs, official Gated DeltaNet implementation and adoption notes</a>.</li>
  <li id="reference-3"><a href="https://kipp.ly/p/transformer-inference-arithmetic">Kipply, “Transformer Inference Arithmetic”</a>.</li>
  <li id="reference-4"><a href="https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py">Flash Linear Attention, fused recurrent gated-delta-rule kernel</a>.</li>
  <li id="reference-5"><a href="https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modular_qwen3_next.py">Hugging Face Transformers, Qwen3-Next GatedDeltaNet implementation</a>.</li>
  <li id="reference-6"><a href="https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py">Flash Linear Attention, chunk boundary-state forward kernel</a>.</li>
  <li id="reference-7"><a href="https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json">Qwen3-Next-80B-A3B-Instruct model configuration</a>.</li>
</ol>
