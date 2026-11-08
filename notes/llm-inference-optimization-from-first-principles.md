Treat this as part 2 of the LLM Inference Intro p1.
# Uncursifying the Chaotic State of LLM Inference

## The Chaotic State of LLM Inference

This article does not claim to go in-depth in all the topics (which would end up to a thick book), but rather a practical overview and playbook for infra engineers. I will add useful resources I've found along the way for those who want to go deeper in certain topics.

Motivation of this article
I see many resources on LLM Inference are fragmented -- they are based on individual deep dives on inference optimization techniques compared to. For example, while KV Cache quantization or Prefill Decode disaggregation are all important terms and they eventually lead to enhanced throughput and latency, there are lots of nuances to these techniques in global manner.

While deep diving in each inference techniques has its own importance, for inference engineers who wants to lower the cost of serving and improve the speed "today", understanding the current performance and "knowing what inference optimization to include or exclude" is often more if not equally important. I am pretty sure there is always at least 10~50% of optimizations (or cost reduction) that can be made for companies that run/serve LLM services just by knowing and applying the right techniques that has emerged recently if carefully tuned for their specific workloads.

I have to admit. AI inference, more concretely LLM inference is **chaotic**. It's complexity stems from multiple criterions and numerous knobs such as -- which AI accelerator you're using and their features, what kind of user base you're dealing with, what kind of workload character it has. It will be suboptimal (for example, just running vLLM with basic command) if these aren't considered.

Since it's chaotic to talk about this without explaining in a single pov, I will try to reframe the messy landscape into a uni point of view from first principles. The goal is to consider AI accelerators and server we can use as _token factory_ -- a machine that takes input prompts and output tokens. We set this as the fundamental 기준, because hardware is physical and we cannot beat speed of light in the laws of physics and chip manufacturing.

For individual inference optimization techniques, we will classify in terms of the fundamental bottlenecks that blocks the token factory to generate tokens cheaper(usually related to throughput) or generate tokens slower(latency). Recently there is an emerging term called **_goodput_** which assesses tokens that only achieved the SLO. 

Roughly speaking, we can say the ultimate objective for LLM serving in most cases is to maximize Goodput in the given hardware. Again, the chaotic state of LLM inference can be 함축 in one phrase: **maximize Goodput in the given hardware.** This sentence might sound trivial and somewhat obvious to inference people but it will be a helpful compass when you get lost of the vast scenarios. Whenever you get lost of all the inference techniques, come back to this and rethink. In the rest of the post we will look at what can become the bottleneck in the given hardware, that is capping the Goodput. In this way, after the investigation is finished, we can exclude some previous inference techniques used or include techniques that can enhance the Goodput.

You might ask, "doesn't SLO differ between the service companies are trying to serve?" This is very true. The priorities and design choices we use for chat application differs to how we would design coding agents. We will use four main workloads to assess each inference optimization techniques - long prefill/short decode, long prefill/long decode, short prefill/long decode, and long prefill/long decode. To briefly explain each workloads and its examples, (todo: table)

While this article will mainly introduce about the various techniques, as an example we will do some minimal experiments and benchmarks on vLLM to show how the bottleneck and goodput changes.

In summary, LLM inference is a hard and dirty problem due to the fact that it needs to deal with multiple layers (hardware, kernels, character of model, the user requirements, character of users, how bottleneck and user requirements can change instantly) and these layers are quite tightly coupled we often need to think some if not all of them.

My goal is to explain the overall landscape of the recent progresses done in the field while keeping things less abstract. Hopefully at the end of this post you will have a better sense of the considerations -- and make practical judgement not just on one layer (ex. since our users mostly end up using short prefill and long decode, we should consider using decode optimization such as speculative decoding) but considering end-to-end (ex. while decode optimization is important to us, we serve to millions of users so speculative decoding might not work. Instead let's make decoding kernels faster).

> [!Note]
> I will be regularly updating this article as more frontier inference optimization techniques get introduced. However since I divided the bottlenecks in first principle (the limits of physical hardware) I believe any inference optimization techniques can easily be categorized below the category.

## Let's start from first principles...

### Hardware (Chip)

Hardware in terms of LLM inference usually refers to AI accelerators. While various heterogenous computing(GPUs, TPUs, LPUs, CPUs for Agents, and other Neural Processing Units) are emerging, we will primarily focus on NVIDIA GPUs and more specifically Hopper generation in this post. There is another very long form that can be written about how hardware differs -- which I am looking forward to go over in upcoming articles.

What is a program and what does computer do? Whatever program it is, what it fundamentally does is:
1. load data from memory to compute unit.
2. compute the data
3. store data back into memory

To elaborate more on what memory is - there are largely two kinds of memories which is DRAM and SRAM.

DRAM is what we usually call as "memory", which is usually located off-chip (outside the chip) so it is slower to retrieve memory. However, DRAM is very small so can be located more in a given space. This is crucial for memory capacity.

SRAM is usually located on-chip (inside the chip) which is very fast. This is because SRAM itself has high memory bandwidth and is located near to the compute unit. However since SRAM is bigger and more expensive, it can be located fewer. Since SRAM capacity is much smaller, we usually load data from DRAM and compute unit computes the data in SRAM.

So "loading data" means moving data from DRAM to SRAM and "storing data" means moving data from SRAM to DRAM.

Since what a program does can fundamentally break down to either 1. moving data 2. computing data, if we run a program, it ultimately gets bounded by either one. The memory bandwidth of DRAM, SRAM, and cache heirarchy differs among all kinds of chips (Cerebras uses a huge chip that only uses SRAM), it is important to understand the character of the chip you are trying to use.

A helpful analysis we can do is roofline analysis - 

### Models

As mentioned in Scaling book, while hybrid architectures are emerging, Transformer is still largely the de facto of LLM models. Therefore it is important to know the model's architecture. We will first go over the basic Transformer math end to end, and use Qwen 3 14B throughout this article.

Let's first fix the hardware to NVIDIA GPUs, and specifically  For model, we will use Qwen 3 14B.

Now our goal is to maximize the goodput on the given hardware and model.

## Fundamental Bottlenecks

All the inference techniques that have emerged as Transformer architecture got popular (continuous batching, PagedAttention, speculative decoding, Prefill-Decode disaggregation, MLA, quantization, etc.) are ultimately attempts to relieve one or more of the fundamental physical bottlenecks that limit goodput. While this may differed(at most +-2) based on perspectives, the bottlenecks can be largely divided into follows:

1. **Memory Capacity**: How much memory (weights + KV cache + activations) can we actually hold?
2. **Compute (FLOPS)**: How fast can we perform the necessary matmuls and attention operations?
3. **Memory Bandwidth**: How fast can we move data between memory and compute units?
4. **Request Scheduling and Queuing**: How efficiently can we decide _what_ to compute next without wasting factory capacity?
5. **Intra and Interconnects (Communication)**: How costly is it to coordinate work across multiple GPUs or nodes?

1~3 are more fundamental physical limit of how a chip is designed while 4 is Inference "Engine" specific, and 5 is the physical limit of the network.

> [!note]
> For most inference optimization techniques, there are secondary causes based on or that optimizes two or more bottleneck at the same time (Ex. Quantization mitigates memory capacity pressure but also reduces compute and memory bandwidth). I tried to classify based on the primary objective and will mention about their secondary effects on the total system if they have.

Largely speaking we can say that serving tokens is either bounded by one or more of these and inference optimization techniques are used to cleverly twerk the bottleneck to get more tokens as lossless as possible.

## I. Memory Capacity

As mentioned in Chip section, memory capacity is a given physical limit and our role on the software side is to maximize on efficiently using the given amount of memory. As discussed from my last post(https://github.com/junuxyz/mlsys-notes/blob/main/notes/llm-inference-intro-p1.md), memory is largely consisted of three components:

todo: model weight + activation memory + KV Cache memory

In order to avoid memory capacity being the bottleneck, the natural thing to do is either reduce at least one of above. We will first see techniques that reduce memory for model weight and activation memory and then we will see KV Cache optimizations.

> [!note] Why is efficiently using memory capacity important?
> First of all, sometimes we cannot serve a model if the model weight exceeds the memory capacity. In this case we should reduce the model weight memory.
> Secondly, the more memory we can use, the more memory for KV cache we can use. This lets us batch more (leading to better throughput) or serve longer context length.

## Weight / Activation Memory Quantization

One of the most direct way to reduce memory capacity pressure is to store the model weights using lower numerical precision (ex. `int8` instead of `fp32`). This is called Weight / Activation memory quantization.

Model weights are just large arrays of floating-point numbers. By reducing how many bits we use to represent each number, we can shrink the total memory footprint dramatically - often with surprisingly small impact on output quality when done carefully.

The most common formats are W8A16, W4A16, W8A8, FP8, and newer hardware-specific formats like NVFP4.

To explain each:
- **W4A16**: 4-bit weights, 16-bit activations (most common for aggressive weight quantization)
- **W8A8**: 8-bit weights and 8-bit activations (FP8 or INT8)
- **W8A16**: 8-bit weights, 16-bit activations (lighter compression)

Check different types of precisions in Appendix A.

**Then how do we quantize in that format?**

The most widely used low-bit post-training methods are GPTQ(https://arxiv.org/abs/2210.17323) and AWQ(https://arxiv.org/abs/2306.00978).

![Pasted image 20260714162448](../assets/notes/llm-inference-optimization-from-first-principles/llm-inference-optimization-from-first-principles-1.png)

**GPTQ** quantizes layer-by-layer and uses second-order information (approximate Hessian) to compensate for quantization error as it goes. It tends to be very strong on base models and has broad ecosystem support.

**AWQ** observes that a small fraction of _salient_(important) weight channels matter disproportionately. It uses a tiny calibration set to identify them, scales those channels up before quantization (giving them finer effective precision), then folds the scaling back in at inference time (zero overhead). It often edges out on instruction-tuned/chat models and is faster to quantize.

The practical difference is whether you are reducing only storage or also speeding kernels. W4A16 weight-only quantization can fit bigger models and reduce weight bandwidth, but it depends heavily on how performant the dequantization and GEMM kernels are.

W8A8/FP8 can be faster on hardware that has native support. On Hopper and Blackwell-class systems, FP8/FP4 can be a good option since the hardware naturally supports low-precision tensor cores.

**When do we use it?**
- Memory-bound workloads (most decode-heavy traffic, high batch sizes, longer contexts).
- When you are currently GPU-memory limited and cannot increase batch size.
- When you want to serve a larger model on existing hardware without buying more GPUs.

**How to use it?**

In vLLM today AWQ, GPTQ, FP8 all work excellently. Many high-quality AWQ and GPTQ checkpoints already exist on Hugging Face. For your own fine-tunes, use [llm-compressor](https://github.com/vllm-project/llm-compressor/tree/main). 

Many teams default to **AWQ 4-bit** for new deployments on modern NVIDIA GPUs because the kernels (especially Marlin) are highly optimized and quality is consistently strong. Use GPTQ when you already have high-quality pre-quantized checkpoints or need maximum compatibility with older setups.

### Experiment Result

For Qwen3-14B this looks like:


```bash
# AWQ 4-bit example
vllm serve Qwen/Qwen3-14B-Instruct-AWQ \
  --quantization awq \
  --gpu-memory-utilization 0.9
```


Starting from here, we will look at methods on how to reduce KV Cache.

## PagedAttention

PagedAttention, first introduced from the paper https://arxiv.org/abs/2309.06180, introduces a method where we can efficiently use KV Cache memory.

Instead of keeping a contiguous memory and reserving the maximum length from memory, PagedAttention allocates block-sized KV Cache (e.g. size of 16 tokens) when more blocks are needed. This helps to utilize the memory for KV Cache from x% to up to 96% (todo: edit).

In vLLM, PagedAttention is applied by default. You can try running the same model with different `max_model_len`, `gpu_memory_utilization`, and `max_num_seqs`, then track preemption count, average running sequences, GPU cache usage, TTFT, TPOT, and request throughput.

### Prefix Caching and RadixAttention

Prefix caching keeps KV blocks from an earlier request and reuses them (as blocks) when a new request (prefill) begins with the exact same tokens. Highly repeated blocks such as system prompts, agentic tool schemas, and long multi-turn histories can leverage this and generate much less KV memory.

What happens if cache hit happens? It is similar to decode - The Q matrix side reduces into tokens that were not included in the Prefix Cache but still need to load all the previous K and V matrix.

SGLang's RadixAttention (or Radix Cache) is a typical prefix caching implementation which uses a radix tree-like data structure. Prompt and generation prefixes live in a radix tree, where common prefixes are shared and branches split only when context diverges. The runtime can find the longest reusable path, evict cold branches, and schedule work considering cache locality ([SGLang paper](https://arxiv.org/html/2312.07104v1), [LMSYS RadixAttention blog](https://www.lmsys.org/blog/2024-01-17-sglang/)). Check this source(https://sgl-project-sglang-93.mintlify.app/concepts/radix-attention) for more. 

**What are the pros and cons of using vLLM's automatic prefix caching vs SGLang's RadixAttention?**

vLLM’s hash approach is simpler, gives direct block-hash lookup, fits naturally with fixed PagedAttention blocks, and makes content-addressed sharing convenient, but loses up to $B-1$ reusable tokens at the unmatched final block and pays hash-computation/storage overhead.

RadixAttention captures finer and branching prefix structure and lets the scheduler reason about longest-prefix matches, but has overhead of maintaining the data structure - tree traversal, node splitting, reference counts, and more complicated eviction/tree-maintenance logic.

However these are theoretical comparisons and it is pretty hard to measure the exact performance gap at this point since two engines are rapidly changing.

**When do we use it?**

It's almost always good to use prefix caching unless each requests cannot share KV cache due to privacy or the workload is very personal that there are no context to be shared (prompts are _unique_). Prefix caching is likely to gain the most upside when repeated prefixes are common and stable. (e.g. RAG with a common system prompt, batch evaluation with shared few-shot examples, and agent loops etc.)

It specifically helps TTFT because it skips prefill for cached tokens. 

**How to use**

In vLLM, prefix cache is set by default. You can also use `--enable-prefix-caching` explicitly.  Cache hit rates are dependent on the workload you have and customers you are serving to so measure prefix-cache hit rate, TTFT distribution, CPU overhead, and memory pressure and decide whether to imply or not.

## Attention Compression: MQA, GQA, MLA(DeepSeek)

Standard multi-head attention(MHA)(https://arxiv.org/abs/1706.03762) has separate K/V heads for every query head. Multi-Query attention and Grouped-Query Attention(GQA https://arxiv.org/abs/2305.13245) reduce KV-cache size by reducing the number of KV heads. Specifically, MQA shares one K/V head across total query heads; GQA shares K/V heads across groups of query heads.

GQA is now common in production models (e.g. Qwen) because it is easy to implement and directly shrinks the $H_{kv}$ in the total KV-cache equation while retaining much of the quality of full MHA. For example, group size of 4 will lead to 1/4 of memory needed for KV than before.

DeepSeek's Multi-head Latent Attention(MLA)(https://arxiv.org/abs/2405.04434) goes even further. DeepSeek-V2 introduced MLA as a low-rank latent representation for K/V cache where the paper reports a 93.3% KV-cache reduction relative to DeepSeek 67B, along with much higher generation throughput.

**How does MLA work?**

Instead of keeping KV cache for each KV heads for each token(`num_kv_heads * head_dim`), MLA stores a shared compressed vector of size `d_latent` used by all attention heads. The size of `d_latent` may be bigger than `head_dim` but is much smaller than vanilla MHA. For example if number of head is 8, each head has dimension size of 128, and latent vector is 256, using MHA requires us to store 2048(2 x 8 x 128) elements per token but MLA lets you store 256 elements only (x8 reduction).

It is hard to compress RoPE$^*$, since it refers positional embedding of each tokens. While RoPE is implied to KV cache in GQA, in MLA, we keep a separate "RoPE key" per token alongside the latent KV vector instead of fully compressing the rotated component. So the total cache element ends up in $d_c + d_h^R$ where $d_h^R= 64$ in DeepSeek V2.

>[!NOTE]
>
>**Quick note on RoPE**
>What is RoPE? RoPE or Rotary Positional Embedding is a Positional embedding method which uses rotations to express the relative distance of each tokens.
>After Q and K matrices are created by QKV projection, for each attention heads in a token, it groups dimensions into two pairs like (q0, q1), (q2, q3), ... and (k0, k1), (k2, k3), ... For example, head size of 8 will lead to 4 pairs of RoPE groups for Q and K each. It rotates each pair by an angle determined by the token position:
> 
> For token position $p$, RoPE pair $i$ uses:
> $$\theta_{p,i}=p\cdot 10000^{-2i/d}$$
> where $d=\text{head\_dim}$.
>
>When a query at position 8 is dot-producted with a key at position 3, the shared rotations cancel in a way that makes the score depend mainly on the relative distance `8 - 3 = 5`.
> Additionally I found this article(https://medium.com/@hugmanskj/mastering-llama-understanding-rotary-positional-embedding-rope-91d1e707e95a) to be helpful to understand RoPE in depth.

This is usually determined by model researchers at training time, so it cannot be changed afterward through training-independent optimizations. However, keep in mind that most recent frontier models already use GQA or even more aggressive techniques, reflecting a broader architectural shift toward reducing KV-cache memory.

## KV Cache Compression/Quantization

KV Cache compression/quantization is also gaining attention.

In the paper KIVI, KV-cache distributions and proposes asymmetric 2-bit quantization with per-channel key quantization and per-token value quantization. It reports 2.6x lower peak memory including model weights, up to 4x larger batch size, and 2.35x to 3.47x throughput improvements on real inference workloads ([KIVI](https://arxiv.org/abs/2402.02750)). KVQuant and later work push similar long-context goals by compressing KV activations dynamically ([KVQuant PDF](https://www.stat.berkeley.edu/~mmahoney/pubs/neurips-2024-kvquant.pdf)). Most recently, TurboQuant was viral, ...

Also check further projects on KV Quantization that pushed further - .


KV quantization changes two bottlenecks at once. It reduces memory capacity pressure because each cached token is smaller, and it reduces memory bandwidth pressure because decode reads fewer bytes per token. That makes it especially attractive for long-context decode and high-concurrency serving where KV cache, not weights, dominates memory behavior.

**When do we use it?**

Since this is only reducing the KV Cache, it doesn't directly help memory capacity for hardware. 
Apply KV quantization when long prompts, long generations, or high concurrency push the KV cache to the front of the profile.
It can backfire on models or tasks sensitive to attention precision, especially long-context reasoning where small attention errors accumulate. Low-bit KV methods are also more implementation-sensitive than weight quantization because the cache is written and read dynamically.

In vLLM, the stable practical path is FP8 KV cache where supported, for example by setting `kv_cache_dtype="fp8"` or the equivalent server argument. Treat research-grade 4-bit or 2-bit KV cache as something to benchmark carefully before trusting. Measure perplexity or task quality, long-context retrieval accuracy, TPOT, GPU cache capacity, and cache-hit interactions with prefix caching.


## II. Compute bottleneck

### Overview

Compute bound means a situation where data operation takes longer than data movement. This is also called high arithmetic intensity. Usually prefill requests with enough long context reach high arithmetic intensity and leads to compute-bound, while data movement is the bottleneck for decode requests. Check out this writing for more details on this.

For a concrete example, think of a RAG request with a 32K-token prompt. This is a lot of amount of token to process before generating the next token, and may spend most of its user-visible waiting time before the first token appears. In order to fix this problem, you need faster prefill compute, prefix reuse, chunked scheduling, or separate prefill resources.

Now let's see inference optimization techniques that target this specific bottleneck.

### MoE sparsity and activated-parameter efficiency

Mixture-of-Experts models is ... It reduces per-token compute by activating only a subset of experts.

Consider using MoE models when the model quality per activated FLOP is worth the system complexity. It is especially attractive at frontier scale, where dense models of equivalent quality may be too expensive to serve.

In vLLM, use the MoE and expert-parallel deployment docs. vLLM supports expert parallelism and notes that EP is often combined with data parallelism for MoE deployments ([vLLM expert parallel docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/), [vLLM data parallel docs](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)). Benchmark dense and MoE candidates at the same quality target, not the same parameter count.

### Hardware acceleration paths: FP8, FP4, Tensor Cores, and Blackwell

Hardware matters because the useful optimization is the one the chip can execute quickly. Hopper made FP8 much more relevant. FlashAttention-3 explicitly uses Hopper features such as Tensor Memory Accelerator and FP8 support ([FlashAttention-3](https://arxiv.org/abs/2407.08608)). Blackwell pushes lower precision further with FP4-oriented paths and rack-scale NVLink systems. NVIDIA describes GB200 NVL72 as 72 Blackwell GPUs plus 36 Grace CPUs in a liquid-cooled rack-scale system, with a 72-GPU NVLink domain and claims of much faster trillion-parameter LLM inference and stronger MoE performance ([NVIDIA GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)).

This does not mean every workload should chase the newest format. Low precision requires model support, calibration, kernels, and accuracy validation. A format that is fast on paper can be slow if the runtime falls back or if the model shape misses the optimized path. Interconnect-heavy workloads may benefit more from NVLink/NVSwitch topology than from another quantization format.

Apply hardware-specific acceleration when you can align model, runtime, and GPU generation. H100/H200/B200 choices should affect FP8/FP4 format choices, attention backend, tensor parallel degree, and whether prefill/decode disaggregation makes sense. It can backfire when portability matters or when a hardware-specific checkpoint locks you into a narrow serving stack.

In vLLM, use hardware-specific quantization and attention backends only after verifying they are active. Compare logs, kernel traces, and benchmark output. A simple practical rule: if the model is not clearly faster and quality-equivalent under your trace, the hardware feature is only a feature, not an optimization.




Apply compute-side optimization when TTFT grows roughly with prompt length and GPU compute utilization is high during prefill. However, also note that TTFT isn't just about prefill duration but also queueing delay. So when profiling, always separate model execution time from time spent waiting in the queue.

In vLLM, use benchmark traces with controlled input/output lengths. Compare short-input/long-output and long-input/short-output traces. If long-input traces dominate TTFT while decode TPOT is stable, you are looking at prefill compute or prefill scheduling.


## Acknowledgements

Writing a long form overview on all the LLM Inference techniques that has emerged was my long dream since I've found Alex Wa's [frontier model training methadologies](https://djdumpling.github.io/2026/01/31/frontier_training.html). Thanks for the inspiration and motivation for writing this article. 


# Appendix

## Appendix A.
**FP16 (float16)**
This is “full precision” formats most models are trained and initially served in. FP16 uses 16 bits per value (1 sign bit, 5 exponent bits, 10 mantissa bits).

**BF16 (bfloat16)**
BF16 also uses 16 bits but gives more bits to the exponent (8 exponent bits) and fewer to the mantissa. This makes BF16 more stable for training but slightly less precise for some inference calculations. This blog(https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus?hl=en) from Google Cloud is helpful to understand bf16

**INT8 (8-bit integer)**

Maps the original floating-point weights to 256 possible integer values (-128 to 127 or 0 to 255). A scaling factor (and sometimes a zero-point) is stored so we can convert back to approximate floats during computation.

This cuts weight memory roughly in half compared to FP16. The quality loss is usually very small. Many kernels support INT8 efficiently, so you often see throughput improvements without major accuracy regression. It is a safe, conservative choice when you want memory savings but are nervous about going lower.

**INT4 (4-bit integer)**

This is currently the most popular aggressive option where it further reduces the representation to only 16 possible values. This is almost always done with weight-only quantization (`W4A16`): weights are stored in 4 bits while activations stay in FP16/BF16 during computation.

**FP8 (8-bit floating point)**

A newer format (E4M3 or E5M2) that is natively supported on Hopper and Blackwell GPUs. It keeps the benefits of floating-point representation (better dynamic range than pure integers) while using only 8 bits.

When both weights **and** activations can use FP8 (`W8A8`), you get memory savings similar to INT8 plus native hardware acceleration on modern NVIDIA GPUs. This is increasingly attractive for balanced prefill + decode workloads.
## References


