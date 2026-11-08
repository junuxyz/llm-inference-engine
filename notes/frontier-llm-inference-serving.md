# frontier llm inference methodologies

_This is Part 2 of the LLM inference intro. Part 1 built the roofline intuition: prefill is usually compute-favored, decode is usually memory-bandwidth-bound, and the serving engine is trying to turn a fixed GPU budget into as many useful SLO-satisfying tokens as possible._

## Executive Summary

LLM inference has acquired the vocabulary of a mature field and the temperament of a street market. PagedAttention, continuous batching, FP8, MLA, MTP, expert parallelism, chunked prefill, disaggregated serving: every technique arrives with a benchmark and a claim on your attention. The awkward part is that they do not all optimize the same thing. Some create memory headroom. Some spend spare compute to save bandwidth. Some improve the median while quietly injuring the tail. Some are brilliant only after the workload, model, kernel, and network line up just so.

The cleanest way through is to treat serving as a goodput problem. The goal is not the largest tokens/sec number a benchmark can print. It is the largest number of useful tokens that meet TTFT, TPOT, and end-to-end latency targets on the hardware you actually own. If the server cannot admit enough sequences, work on capacity. If TTFT grows with prompt length, separate prefill compute from prefill queueing. If the stream crawls, inspect decode batch size and bytes moved per token. If the averages look healthy while users complain, the scheduler is probably spending your SLO budget badly. Once the model spans GPUs, communication stops being plumbing and becomes part of the model.

This post follows that chain from Orca and PagedAttention to mid-2026 serving: tiered KV memory, sparse attention, decode context parallelism, wide expert parallelism, agent-shaped request lifecycles, modern speculative decoding, and the early bet on diffusion language models. It is deliberately a field guide, not a textbook. For each method, the useful questions are the same: what bottleneck moved, what did we pay for it, when does it win, and what should change in a vLLM trace if it is working?

## Introduction: The chaotic state of LLM inference

Most introductions to inference begin by dividing the world into prefill and decode. That is correct, useful, and nowhere near enough.

A slow first token can come from a long prompt, a prefill queue, a bad chunk size, an overloaded prefill pool, a cache miss, a CPU-side scheduler bottleneck, or a model architecture that simply asks too much of the hardware. A slow stream can come from HBM bandwidth, KV-cache reads, small-batch decode, all-to-all expert traffic, sampling overhead, an unlucky speculative-decoding acceptance rate, or a scheduler that keeps letting new prefills cut the line. The metrics are shared. The causes are not. That is the source of most inference confusion.

That is why I like starting from a single sentence:

> The practical objective of LLM serving is to maximize goodput on the hardware you actually have.

Goodput is the part of throughput that survives contact with the service objective. Raw tokens/sec is not enough if users see an eight-second first token or a stream that hiccups every time somebody submits a long PDF. Low latency is not enough if the GPU sits half empty and every answer costs twice what it should. We are operating a token factory, but tokens that miss the SLO are defective units.

I will classify techniques by the bottleneck they primarily attack. This is knowingly impolite to techniques that want to live in three sections at once. Quantization creates capacity, saves bandwidth, and sometimes unlocks faster compute. Speculative decoding spends compute to reduce sequential memory-bound steps. Prefill/decode disaggregation begins as a scheduling idea and wakes up as a network problem. Still, forcing each technique to name its primary bottleneck gives us something more useful than a bag of tricks: a decision procedure.

There is also a boundary to this article. I am not going to explain every paper until the post becomes a small, badly indexed book. A method belongs here when it changes a practical serving decision. By the end, you should be able to look at a trace, ignore most of the fashionable options, and know which family of methods deserves the next experiment.

## Let's start from first principles

Strip away the acronyms and an inference server does three things: move data in, compute, move state out. The weights mostly sit there. The KV cache does not. It grows one request, one layer, and one generated token at a time, which is why a server can look comfortable at the beginning of a run and start preempting requests later. Activations matter, but weights and KV state usually write the capacity story.

On modern NVIDIA GPUs, compute has grown faster than HBM bandwidth. The H100 SXM has enormous BF16 Tensor Core throughput and roughly 3.35 TB/s of HBM bandwidth, which means many inference kernels become limited by the rate at which bytes can be supplied rather than the rate at which FLOPs can be executed. FlashAttention was influential because it explicitly attacked this memory-traffic problem for attention by tiling and avoiding avoidable reads and writes to global memory ([FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608)).

The first large consequence is the prefill/decode split. Prefill gives the GPU a thick slab of prompt tokens and enough arithmetic intensity to make the tensor cores useful. Decode asks for one new token per sequence, then drags weights and an ever-growing history past the compute units again. Prefill tends to spend FLOPs and determine TTFT. Decode tends to spend bandwidth and determine TPOT. Sarathi-Serve, DistServe, Splitwise, and modern vLLM scheduling all exploit this asymmetry ([Sarathi-Serve](https://arxiv.org/abs/2403.02310), [DistServe](https://arxiv.org/html/2401.09670v1), [Splitwise](https://arxiv.org/abs/2311.18677), [vLLM chunked prefill docs](https://docs.vllm.ai/en/v0.9.1/configuration/optimization.html)).

The second consequence is that workload shape matters. A short-chat workload with 200 input tokens and 200 output tokens wants a different system than a RAG workload with 20K input tokens and 200 output tokens. A coding agent with a moderate prompt and 8K output tokens wants yet another system. Long-context reasoning, where both prompt and output can be long, is the hard quadrant because it stresses prefill, decode, memory capacity, and scheduling at the same time.

## Main Analysis: The bottleneck map

I use five bottleneck families:

1. **Memory capacity**: can the model weights, KV cache, and temporary state fit, and can enough concurrent sequences fit to make batching effective?
2. **Compute**: can the GPU perform the required matmuls and attention operations fast enough, especially during prefill?
3. **Memory bandwidth**: can the GPU feed decode fast enough, especially when each step rereads weights and long KV cache?
4. **Scheduling and queueing**: can the engine choose the right work at the right time without causing head-of-line blocking, stalls, or SLO violations?
5. **Communication**: can multiple GPUs or nodes coordinate without all-reduce, all-to-all, or KV-transfer traffic becoming the real bottleneck?

The map is intentionally physical. New method names will arrive; these bills remain. As we walk from 2022 to mid-2026, keep asking one slightly rude question of every optimization: _which bill did you actually make smaller?_

## 1. Memory capacity

### KV cache mathematics and scaling laws

The KV cache is the central memory object in autoregressive transformer inference. During prefill, the model computes and stores the key and value vectors for every prompt token at every layer. During decode, the model appends one new K/V pair per generated token and rereads the existing K/V pairs so the new query can attend to previous positions. Without KV cache, decode would repeatedly recompute the entire prefix; with KV cache, decode trades recomputation for memory capacity and memory bandwidth.

The first-order KV-cache size is:

$$
\text{KV bytes} \approx 2 \times L \times T \times H_{kv} \times D_h \times B_{\text{dtype}}
$$

where the factor 2 is for K and V, $L$ is layer count, $T$ is sequence length, $H_{kv}$ is the number of KV heads, $D_h$ is head dimension, and $B_{\text{dtype}}$ is bytes per element. This equation explains why grouped-query attention, multi-query attention, MLA, KV quantization, and KV eviction are so important: they all reduce one of the multiplicative terms or reduce how much of the cache must remain resident.

Apply this thinking whenever memory pressure appears as low concurrency, frequent preemption, inability to admit long prompts, or a tiny `max_num_seqs`. In vLLM, the first knobs to inspect are `gpu_memory_utilization`, `max_model_len`, `max_num_seqs`, and `max_num_batched_tokens`; the docs explicitly recommend increasing GPU cache space or lowering concurrent request/token limits when KV cache is insufficient ([vLLM optimization docs](https://docs.vllm.ai/en/stable/configuration/optimization/)).

### PagedAttention: OS-style paging for KV cache

Before PagedAttention, serving systems behaved like a hotel that forced every guest to reserve an unknown number of adjoining rooms for an unknown stay. The empty rooms were real GPU memory. The vLLM paper attacks that waste by splitting KV cache into fixed-size physical blocks and mapping a request's logically contiguous tokens onto whatever blocks are available ([PagedAttention paper](https://arxiv.org/abs/2309.06180)).

It is virtual memory for KV cache, with the useful parts carried through rather than the analogy merely admired. A request grows block by block. Shared prefixes can point at shared physical blocks. Beams and parallel samples use copy-on-write only after they diverge. PagedAttention does not make one token's KV state smaller. It makes far less HBM sit around waiting for a future token that may never arrive.

Use PagedAttention when your bottleneck is batch size under dynamic sequence lengths. It is especially powerful for workloads with variable output lengths, beam search, parallel sampling, long prompts, or many concurrent users. It can backfire only in narrow microbenchmarks where a simple contiguous-cache kernel would be faster and memory is not scarce; real serving usually benefits because the larger batch size dominates the block-table overhead.

In vLLM, you get PagedAttention by using vLLM at all. The practical experiment is not "turn on PagedAttention" but "measure how memory limits shape throughput." Run the same model with different `max_model_len`, `gpu_memory_utilization`, and `max_num_seqs`, then track preemption count, average running sequences, GPU cache usage, TTFT, TPOT, and request throughput.

### Prefix caching and RadixAttention

The cheapest prefill is the one you already paid for. Prefix caching keeps KV blocks from an earlier request and reuses them when a new request begins with the exact same tokens. System prompts, few-shot examples, tool schemas, agent scaffolds, and long multi-turn histories make this more than a benchmark trick ([vLLM prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/), [vLLM APC feature docs](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)).

SGLang's RadixAttention turns the idea into a data structure. Prompt and generation prefixes live in a radix tree, so the runtime can find the longest reusable path, evict cold branches, and schedule work partly around cache locality ([SGLang paper](https://arxiv.org/html/2312.07104v1), [LMSYS RadixAttention blog](https://www.lmsys.org/blog/2024-01-17-sglang/)). Agent workloads naturally produce these trees: one system prompt, many tools, repeated documents, and branches that share most of their history before taking different actions.

Apply prefix caching when repeated prefixes are common and stable. RAG with a common system prompt, batch evaluation with shared few-shot examples, agent loops, and chat sessions with long histories are good candidates. It helps TTFT more than TPOT because it skips prefill for cached tokens. It can do little or nothing when prompts are unique, user-specific, frequently reordered, or tokenized differently. It can also create privacy and side-channel concerns in multi-tenant serving, which is why salt/isolation policies matter.

In vLLM, start with `--enable-prefix-caching` if it is not already enabled in your version/config. Then measure prefix-cache hit rate, TTFT distribution, CPU overhead, and memory pressure. A good experiment is to replay two traces: one with random unique prompts, one with realistic shared system/tool prefixes. Prefix caching should be almost invisible in the first case and obvious in the second.


### KV quantization

KV quantization targets the cache rather than the weights. KIVI is a representative research result: it studies KV-cache distributions and proposes asymmetric 2-bit quantization with per-channel key quantization and per-token value quantization. The paper reports 2.6x lower peak memory including model weights, up to 4x larger batch size, and 2.35x to 3.47x throughput improvements on real inference workloads ([KIVI](https://arxiv.org/abs/2402.02750)). KVQuant and later work push similar long-context goals by compressing KV activations dynamically ([KVQuant PDF](https://www.stat.berkeley.edu/~mmahoney/pubs/neurips-2024-kvquant.pdf)).

KV quantization changes two bottlenecks at once. It reduces memory capacity pressure because each cached token is smaller, and it reduces memory bandwidth pressure because decode reads fewer bytes per token. That makes it especially attractive for long-context decode and high-concurrency serving where KV cache, not weights, dominates memory behavior.

Apply KV quantization when long prompts, long generations, or high concurrency push the KV cache to the front of the profile. It can backfire on models or tasks sensitive to attention precision, especially long-context reasoning where small attention errors accumulate. Low-bit KV methods are also more implementation-sensitive than weight quantization because the cache is written and read dynamically.

In vLLM, the stable practical path is FP8 KV cache where supported, for example by setting `kv_cache_dtype="fp8"` or the equivalent server argument. Treat research-grade 4-bit or 2-bit KV cache as something to benchmark carefully before trusting. Measure perplexity or task quality, long-context retrieval accuracy, TPOT, GPU cache capacity, and cache-hit interactions with prefix caching.

### KV eviction and sparse KV attention

KV eviction reduces memory by keeping only selected past tokens. H2O observes that a small subset of "heavy hitter" tokens contributes disproportionately to attention and proposes keeping a balance of recent tokens and high-importance tokens ([H2O](https://arxiv.org/abs/2306.14048)). StreamingLLM finds that initial tokens can act as attention sinks and keeps a small set of sink tokens plus a rolling window, enabling stable streaming beyond the model's original finite context length ([StreamingLLM](https://arxiv.org/abs/2309.17453)). SnapKV, FastKV, RocketKV, and related methods select or compress KV positions to reduce long-context memory and bandwidth ([SnapKV](https://arxiv.org/html/2404.14469v1), [RocketKV](https://arxiv.org/abs/2502.14051)).

These methods are different from quantization because they remove or skip whole token positions rather than reducing numerical precision. That makes the memory saving potentially large, but it also changes the attention computation. The hard part is deciding which tokens are safe to drop for a task where the model may need a tiny detail far back in context.

Apply KV eviction for streaming, summarization, log processing, and long-context tasks where local recency plus a small set of global anchors is enough. Be careful with legal, code, retrieval, or reasoning tasks where an arbitrary old token can matter. Many eviction schemes look good on average but fail sharply on needle-style or adversarial long-context cases.

In vLLM, mainstream sparse KV eviction is not as turnkey as PagedAttention or FP8 KV cache. The realistic vLLM experiment is to compare built-in sliding-window/hybrid attention models, model-side long-context mechanisms, and external context compression before reaching for custom KV eviction. If you implement a custom method, test it against long-context correctness, not only speed.

### Learned sparse attention: stop reading every old token

KV eviction asks which old tokens can be forgotten. Sparse attention asks a slightly different question: which old tokens need to be read _for this query_? Dense attention pays for every position whether it matters or not. That bill becomes difficult to defend at 128K tokens, especially during decode, when each new query scans a history that is mostly irrelevant to it.

DeepSeek Sparse Attention is an important sign of where this is heading. DeepSeek-V3.2 adds a learned indexer that selects a smaller set of relevant positions for the attention computation, reducing long-context cost while preserving the rest of the model architecture ([DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)). Research systems such as Kascade explore a training-free variant: compute exact top-k positions at occasional anchor layers, then reuse those indices in nearby layers where attention patterns are stable ([Kascade](https://arxiv.org/abs/2512.16391)). The shared idea is that long context should not imply dense rereading forever.

This is more consequential than another cache policy because it can change the asymptotic serving bill. It is also more dangerous. A KV cache can contain the right fact while the indexer fails to retrieve it, giving you a model that appears healthy on ordinary prompts and fails exactly when a distant detail matters. Apply sparse attention when long-context attention itself dominates, after testing retrieval, code, and reasoning behavior at the context lengths you plan to sell. In vLLM, treat this primarily as model selection: serve a checkpoint with a supported sparse-attention kernel and compare it with its dense predecessor. Watch TPOT versus context length. If that curve does not flatten, the advertised sparsity is not reaching the hot path.

### Tiered KV memory: HBM is becoming a cache, not the cache

The old mental model was simple: KV lives on the GPU until the request finishes. Long context and reusable prefixes have made that model too expensive. Newer systems treat HBM as the hottest tier in a hierarchy that can include host DRAM, local SSD, remote memory, and a cluster-wide KV store. Mooncake is the clearest production-scale example: its Kimi serving architecture uses otherwise underused CPU, DRAM, SSD, and NIC resources to form a disaggregated KV pool around separate prefill and decode clusters ([Mooncake](https://arxiv.org/abs/2407.00079)).

This turns KV state into a distributed-systems object. Blocks need identities, placement, eviction, transfer, and locality-aware routing. The scheduler now chooses not only _which request runs next_, but also _where its history already lives_ and whether moving that history costs more than recomputing it. Preble shows the same tension for shared prompts: maximizing cache reuse can overload the worker holding the popular prefix, while perfect load balance can throw away the reuse ([Preble](https://arxiv.org/abs/2407.00023)). Cache affinity and compute balance are now opposing terms in the scheduling objective.

The physics remain rude. HBM is fast and scarce; every lower tier is larger and farther away. Offload wins when a cache hit avoids enough prefill work to pay for retrieval, or when inactive state can leave HBM without delaying the critical decode path. It loses when the working set thrashes, remote reads land on the token path, or the network becomes an expensive imitation of memory bandwidth. Papers proposing ever more aggressive KV compression deserve the same skepticism: a 2025 production-oriented study found that lower KV memory did not automatically translate into higher serving throughput, and that quality changes could lengthen outputs enough to erase system gains ([Rethinking KV-cache compression](https://arxiv.org/abs/2503.24000)). Bytes saved are an intermediate metric.

vLLM's KV connectors make this frontier unusually testable. LMCache can offload KV to CPU or disk, share it across vLLM instances, and participate in disaggregated prefill; NIXL and Mooncake connectors cover other transfer paths ([vLLM LMCache examples](https://docs.vllm.ai/en/latest/examples/others/lmcache/), [vLLM KV connectors](https://docs.vllm.ai/en/latest/api/vllm/distributed/kv_transfer/kv_connector/v1/index.html)). Start with a trace containing real prefix reuse and idle gaps. Compare recomputation, local offload, and shared remote KV. Measure hit rate, bytes moved, retrieval latency, TTFT saved per hit, and HBM residency. The ratio that matters is not cache hits per request. It is prefill work avoided per byte moved.

## 2. Compute bottleneck

### FLOPs breakdown: why prefill is compute-favored

Prefill processes the whole prompt in parallel. For a prompt length $T$, each layer performs large QKV projections, attention, output projection, and MLP matmuls over many tokens. That means prefill has much higher arithmetic intensity than decode: the same model weights are reused across many token positions in one pass.

This is why long-prefill workloads often care about TTFT. A RAG request with a 32K-token prompt may spend most of its user-visible waiting time before the first token appears. Better decode kernels do not fix that. You need faster prefill compute, prefix reuse, chunked scheduling, or separate prefill resources.

Apply compute-side optimization when TTFT grows roughly with prompt length and GPU compute utilization is high during prefill. It can be misleading when the real TTFT problem is queueing rather than compute. Always separate model execution time from time spent waiting in the queue.

In vLLM, use benchmark traces with controlled input/output lengths. Compare short-input/long-output and long-input/short-output traces. If long-input traces dominate TTFT while decode TPOT is stable, you are looking at prefill compute or prefill scheduling.

### Kernel fusion and custom kernels

Kernel fusion reduces memory traffic and launch overhead by combining operations that would otherwise write intermediate tensors to HBM. FlashAttention is the famous attention example: it computes exact attention using tiling so the large attention matrix is not materialized in global memory. FlashAttention-2 improves parallelism and work partitioning, while FlashAttention-3 targets Hopper features such as Tensor Memory Accelerator, warp specialization, asynchrony, and FP8 paths; the paper reports 1.5-2.0x speedups on H100 and up to 740 TFLOP/s in FP16 attention ([FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608), [Tri Dao FlashAttention-3 blog](https://tridao.me/blog/2024/flash3/)).

LLM serving is full of small operations that become expensive if launched separately: RMSNorm, RoPE, residual adds, activation functions, sampling, logits processing, and quantize/dequantize steps. Good inference engines fuse these paths where possible and use CUDA graphs or equivalent capture mechanisms to reduce CPU overhead. The point is not just "write Triton"; the point is to reduce bytes moved, reduce synchronization, and improve occupancy for the actual shapes produced by serving.

Apply custom kernels when profiling shows kernel overhead, memory traffic, or poor occupancy in a hot path. It can backfire if the custom kernel only wins for one shape and the scheduler produces many shapes, or if a fused kernel blocks better scheduling flexibility. Kernel work is expensive engineering; do it after measuring.

In vLLM, most users benefit from existing kernels rather than writing new ones. Try enabling the best supported attention backend for your GPU/model, use versions with current FlashAttention/FlashInfer/Triton integrations, and benchmark with your actual `max_num_batched_tokens` and batch shapes. If you are hacking vLLM kernels, compare end-to-end serving traces, not only standalone kernel microbenchmarks.

### Speculative decoding and multi-token prediction

Autoregressive decoding has a deeply annoying contract: one expensive target-model pass, one token. Speculative decoding tries to renegotiate. A proposer guesses several future tokens; the target model verifies those guesses in parallel; accepted tokens advance the sequence without changing the sampled distribution. The speedup is roughly governed by a three-way trade: how many tokens are accepted, how cheap the proposer is, and how efficiently the verifier handles the wider step. “Speculation enabled” tells you almost nothing by itself.

The family has split into useful branches. Draft-model methods use a smaller LLM. EAGLE-3 drafts from target-model features and has the most mature modern tooling. Native MTP reuses prediction heads designed into models such as DeepSeek-V3 and newer Qwen families. Parallel proposers such as P-EAGLE and DFlash try to remove the draft's own autoregressive loop by predicting several candidates in one pass. At the cheap end, n-gram and suffix methods mine repetitions already present in the request, which is surprisingly effective for code editing, templated output, and document-grounded generation. Current vLLM tooling exposes EAGLE-3, MTP, draft models, parallel draft methods, n-gram, suffix, and dynamic speculation behind one configuration surface ([vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/), [Speculators decision guide](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/)).

The most interesting move is from a fixed speculative depth to an adaptive one. Easy stretches of code or prose can support long drafts; uncertain transitions, tool-call syntax, or high-temperature sampling cannot. A dynamic proposer should become more ambitious when acceptance is high and retreat when verification starts rejecting work. That turns acceptance rate from a dashboard curiosity into a control signal. It also matters for reasoning services whose output distribution can drift as the model or policy changes: an old draft model can slowly become a tax.

Apply speculation when decode is memory-bound, latency matters, and the target is not already saturated by a large batch. At low-to-medium QPS, spare tensor-core capacity can buy fewer sequential target steps. At high QPS, ordinary batching may already amortize weight reads so well that the draft only adds work. In vLLM, start with suffix or n-gram speculation when the workload repeats text, MTP when the checkpoint has native heads, and EAGLE-3 when you can afford a trained proposer. Sweep request rate as well as speculative depth. The win condition is lower TPOT or higher goodput _at the production QPS_, not a heroic batch-one speedup.

### MoE sparsity and activated-parameter efficiency

Mixture-of-Experts models reduce per-token compute by activating only a subset of experts. DeepSeek-V2 has 236B total parameters with 21B activated per token; DeepSeek-V3 has 671B total parameters with 37B activated per token ([DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3](https://arxiv.org/html/2412.19437v1)). This is not a serving-engine trick; it is architectural sparsity that changes the cost per token.

The serving challenge is that sparse compute creates routing, load balancing, and communication problems. If experts are sharded across GPUs or nodes, tokens must be routed through all-to-all communication. If routing is imbalanced, some experts become hot while others idle. If batch size is small, expert kernels become tiny and inefficient. MoE saves FLOPs but can spend the savings on communication and scheduling complexity.

Apply MoE when the model quality per activated FLOP is worth the system complexity. It is especially attractive at frontier scale, where dense models of equivalent quality may be too expensive to serve. It can backfire for small deployments, low batch sizes, weak interconnects, or runtimes without efficient expert parallelism.

In vLLM, use the MoE and expert-parallel deployment docs. vLLM supports expert parallelism and notes that EP is often combined with data parallelism for MoE deployments ([vLLM expert parallel docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/), [vLLM data parallel docs](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)). Benchmark dense and MoE candidates at the same quality target, not the same parameter count.

### Hardware acceleration paths: FP8, FP4, Tensor Cores, and Blackwell

Hardware matters because the useful optimization is the one the chip can execute quickly. Hopper made FP8 much more relevant. FlashAttention-3 explicitly uses Hopper features such as Tensor Memory Accelerator and FP8 support ([FlashAttention-3](https://arxiv.org/abs/2407.08608)). Blackwell pushes lower precision further with FP4-oriented paths and rack-scale NVLink systems. NVIDIA describes GB200 NVL72 as 72 Blackwell GPUs plus 36 Grace CPUs in a liquid-cooled rack-scale system, with a 72-GPU NVLink domain and claims of much faster trillion-parameter LLM inference and stronger MoE performance ([NVIDIA GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)).

This does not mean every workload should chase the newest format. Low precision requires model support, calibration, kernels, and accuracy validation. A format that is fast on paper can be slow if the runtime falls back or if the model shape misses the optimized path. Interconnect-heavy workloads may benefit more from NVLink/NVSwitch topology than from another quantization format.

Apply hardware-specific acceleration when you can align model, runtime, and GPU generation. H100/H200/B200 choices should affect FP8/FP4 format choices, attention backend, tensor parallel degree, and whether prefill/decode disaggregation makes sense. It can backfire when portability matters or when a hardware-specific checkpoint locks you into a narrow serving stack.

In vLLM, use hardware-specific quantization and attention backends only after verifying they are active. Compare logs, kernel traces, and benchmark output. A simple practical rule: if the model is not clearly faster and quality-equivalent under your trace, the hardware feature is only a feature, not an optimization.

## 3. Memory bandwidth bottleneck

### Why decode is memory-bound

Decode usually has low arithmetic intensity because each step processes one new token per sequence. The model still needs weights, and attention still needs previous KV cache. Even when the compute per token is small, the bytes moved are large. This is why batching helps decode so much: more sequences reuse the same loaded weights and keep the GPU busier.

The main memory-bandwidth levers are weight quantization, KV quantization, reducing KV reads, better attention kernels, larger decode batches, and speculative decoding. Some of these were already discussed under memory capacity or compute because the same technique often changes multiple equations.

Apply bandwidth diagnosis when GPU utilization looks low but HBM bandwidth is high, TPOT improves with larger batch size, or output length dominates total latency. It can be masked by queueing and CPU overhead, so isolate model execution.

In vLLM, vary `max_num_seqs` and load. If TPOT improves as the decode batch grows until memory saturates, you are seeing the classic decode batching effect. Then try quantization, speculative decoding, and scheduler tuning.

### Operator fusion for memory-bound decode

In decode, many operations are small and memory-dominated. Fusing RoPE, QKV projection handling, attention reads, dequantization, residuals, or sampling-related paths can save HBM round trips and launch overhead. The win is often not that FLOPs get cheaper, but that bytes stop bouncing through global memory.

This is also where paged KV layouts, prefix-cache layouts, and quantized KV layouts interact with kernels. A beautiful quantization scheme is not useful if dequantization makes every decode step slower. A clever block manager is not useful if the attention kernel spends too much time chasing metadata.

Apply decode fusion when profiling shows many small kernels, high memory traffic, or excessive CPU launch overhead. It can backfire when fusion reduces flexibility for variable shapes or makes the kernel too complex to optimize across models.

In vLLM, keep the runtime current and compare attention backends. For custom work, build a per-token decode benchmark with realistic batch sizes and context lengths, then replay full serving traces. Decode optimizations often look different at batch size 1, 16, 128, and 512.

### Speculative decoding as a bandwidth workaround

Speculative decoding is often described as compute-side acceleration, but for decode it is also a memory-bandwidth workaround. The target model verifies multiple candidate tokens in a larger parallel pass, which can amortize weight and KV reads over more accepted tokens. When acceptance is high, the effective bytes moved per accepted token falls.

The catch is that speculation adds its own work: draft model compute, tree construction, verification overhead, extra KV slots, and more complicated scheduling. At high batch size, the baseline decode path may already be efficient enough that speculation gives small or negative throughput gains.

Apply speculation for human-facing latency when the server is not saturated. Be skeptical for bulk throughput. The metric to watch is not just speedup but accepted tokens per target forward pass under your sampling policy.

In vLLM, compare baseline and speculative serving at different request rates. A good speculative setup can win at low QPS and lose at high QPS; that is not a contradiction, it is the memory-bound decode regime changing as batch size changes.

## 4. Scheduling and queueing

### Why static batching fails

Static batching chooses a batch and runs it until completion. That works for fixed-shape classification but fails for autoregressive generation because requests have different prompt lengths, output lengths, and arrival times. Early-finished requests wait for slow requests; late-arriving requests wait for the whole batch; the GPU sees poor utilization and users see avoidable latency.

Orca's key contribution was iteration-level scheduling: make scheduling decisions at each generation iteration rather than at whole-request granularity. It also introduced selective batching so compatible operations can be batched even when attention shapes differ ([Orca OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)).

Apply iteration-level scheduling basically always for online LLM serving. Static batching is still useful for offline batch jobs where all prompts are known and latency does not matter, but it is the wrong default for interactive APIs.

In vLLM, continuous batching is part of the core serving model. The experiment is to compare online serving with realistic arrival processes against offline batch inference. Do not optimize an online product using only fixed offline batches.

### Continuous batching

Continuous batching is the moment the batch stops being a box and becomes a living set. Requests enter when capacity opens, leave when they finish, and no longer force their neighbors to wait for the longest generation. Replacing finished work quickly keeps decode batches useful and the GPU occupied ([vLLM site](https://vllm.ai/), [vLLM GitHub](https://github.com/vllm-project/vllm)).

Then the scheduler discovers that “more work” is not a policy. Greedily admitting prefills can freeze active streams; protecting decode too fiercely can leave new requests aging in the queue. Continuous batching solves the obvious problem and reveals the interesting one: which tokens should the GPU produce next?

Apply continuous batching for mixed online traffic. It can backfire only if the scheduler policy is mismatched to the SLO: for example, protecting TPOT so aggressively that TTFT collapses, or admitting prefills so aggressively that streaming becomes jittery.

In vLLM, tune `max_num_batched_tokens`, `max_num_seqs`, and scheduling policy. Smaller token budgets can improve ITL by reducing prefill interruptions; larger budgets can improve TTFT and throughput by admitting more work ([vLLM performance docs](https://docs.vllm.ai/en/v0.4.2/models/performance.html)).

### Chunked prefill and stall-free scheduling

Chunked prefill splits a long prefill into smaller chunks that can be interleaved with decode work. Sarathi-Serve formalized this as chunked-prefills plus stall-free schedules: add prefill chunks to decode batches without pausing ongoing decode streams, creating more uniform iterations and reducing pipeline bubbles ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)).

The intuition is subtle but important. Decode batches are memory-bound and often have spare compute. You can piggyback some prefill compute into the slack without increasing decode latency too much, as long as the prefill chunk is sized correctly. Too large a chunk causes generation stalls; too small a chunk adds overhead and may stretch TTFT.

Apply chunked prefill when you have mixed long-prefill and active-decode workloads on the same workers. It is especially useful when long prompts create tail latency for other users. It can backfire if chunk size is wrong, if the workload is mostly pure prefill, or if the overhead of repeated chunk attention outweighs the scheduling benefit.

In vLLM V1, chunked prefill is documented as always enabled by default, with decode requests prioritized before prefill chunks. The key knobs are `max_num_batched_tokens`, `max_num_partial_prefills`, and long-prefill thresholds ([vLLM chunked prefill docs](https://docs.vllm.ai/en/v0.9.1/configuration/optimization.html), [engine args](https://docs.vllm.ai/en/v0.20.1/configuration/engine_args/)). Start with a decode-sensitive trace and sweep token budgets while watching P95/P99 TTFT and TPOT.

### Prefill/decode disaggregation

Chunked prefill asks two unlike workloads to share a GPU more politely. Disaggregation gives them separate rooms. DistServe splits prefill and decode so each phase can choose its own parallelism and capacity plan under TTFT and TPOT SLOs ([DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)). Splitwise makes the same architectural move with explicit throughput, cost, and power goals ([Splitwise](https://arxiv.org/abs/2311.18677)).

Of course, the rooms need a hallway. After prefill, the decode worker needs the entire generated KV state. That handoff can cross NVLink, PCIe, RDMA, or a KV service, and it sits directly between the user and the first streamed token. Short prompts may not save enough interference to pay the toll. Long prompts under strict decode SLOs often do.

Apply disaggregation when chunked prefill is not enough to control tail ITL, when prefill and decode resource needs differ strongly, or when you want independent scaling of prefill and decode pools. It can backfire for short prompts, weak networks, or low load where the extra architecture is not justified.

In vLLM, disaggregated prefilling is experimental and implemented as separate prefill and decode instances with a connector that transfers KV caches ([vLLM disaggregated prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/)). Benchmark three setups: colocated vLLM with chunked prefill, disaggregated prefill/decode, and simple data-parallel replicas. Measure TTFT, TPOT, KV-transfer latency, and goodput under SLO.

### Preemption, priority, and SLO-aware scheduling

Preemption is what happens when a running batch no longer has enough KV-cache space to continue all requests. Because decode grows KV cache dynamically, a batch can fit at step $t$ and fail at step $t+1$. vLLM documents preemption as a response to insufficient KV-cache space; the scheduler frees or recomputes state and handles preempted requests later ([vLLM optimization docs](https://docs.vllm.ai/en/stable/configuration/optimization/)).

Priority scheduling and SLO-aware scheduling decide whose tokens matter first. A production system may prioritize paid tiers, latency-sensitive chat, shorter jobs, cache-hit requests, or requests close to violating SLO. This is where "maximum throughput" and "maximum goodput" diverge: sometimes the right move is to reject or delay work that would poison tail latency for everything else.

Apply priority scheduling when the workload is heterogeneous and user value differs. Apply preemption awareness whenever memory pressure is real. These policies can backfire if they starve long requests, cause unfairness, or produce unpredictable latency.

In vLLM, inspect scheduling policy, preemption logs, and metrics. If preemption count is high, reduce `max_num_seqs` or `max_num_batched_tokens`, increase memory utilization, reduce `max_model_len`, use tensor/pipeline parallelism for more KV headroom, or quantize weights/KV. Do not treat preemption as a mysterious runtime glitch; it is usually a capacity signal.

### Agentic serving: requests no longer end when generation pauses

Chat traffic taught serving engines to expect a request shaped like a line: prefill, decode, finish. Agents turn the line into a stop-start workflow. The model emits a tool call, waits 20 milliseconds for a calculator or 20 seconds for a browser, resumes with the result, forks several candidates, and may return to an old branch. During the pause, its KV state is valuable but idle. Keep every paused agent in HBM and concurrency collapses. Evict every state and the same history is prefetched again and again.

INFERCEPT named this problem early and measured substantial recomputation when tool or environment interactions were treated as request termination; its core idea is to manage intercepted requests according to pause duration and context size rather than blindly keeping or discarding them ([INFERCEPT](https://arxiv.org/abs/2402.01869)). Prefix-aware distributed schedulers such as Preble add another piece: agent prompts share system instructions, tool schemas, documents, and branch histories, so placement should consider both GPU load and where reusable KV already resides ([Preble](https://arxiv.org/abs/2407.00023)). This is the serving consequence of agents: request state becomes durable enough to place, migrate, and resume.

Apply interception-aware policies when tool waits are common, multi-turn histories are long, or one logical task fans out into parallel calls. The key metric is no longer just tokens per request. Track recomputed prefix tokens, paused-KV byte-seconds, resume TTFT, branch fan-out, and the distribution of tool-wait times. In vLLM today, the practical building blocks are automatic prefix caching plus a KV offload or sharing connector. Structure resumed calls so their stable history remains an exact prefix, preserve cache-affinity metadata at the router, and compare “keep hot,” “offload,” and “recompute” policies by pause-duration bucket. The optimal policy for a calculator is almost certainly wrong for a human approval step.

## 5. Communication for multi-GPU inference

### Why single GPU is insufficient at frontier scale

A single GPU is often insufficient because the model weights do not fit, the KV cache does not fit at the desired concurrency/context length, or a single GPU cannot meet throughput/SLO targets. Multi-GPU serving introduces tensor parallelism, pipeline parallelism, data parallelism, context/sequence parallel variants, and expert parallelism for MoE.

The new bottleneck is communication. Every parallelism strategy chooses a different communication pattern: all-reduce for tensor parallelism, activation sends for pipeline parallelism, all-to-all for expert parallelism, KV transfer for disaggregation, and load-balancing traffic for distributed schedulers.

Apply multi-GPU inference only after identifying whether you need capacity, throughput, or latency. The best parallelism strategy differs by reason. A model that barely does not fit may need PP or TP; a high-QPS API may need data parallel replicas; a MoE model may need EP; a long-context workload may need KV-aware disaggregation.

In vLLM, start with the parallelism docs and choose the smallest distributed plan that fits the model and SLO ([vLLM parallelism docs](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)).

### Tensor parallelism

Tensor parallelism shards weight matrices across GPUs. Each layer is split, and GPUs synchronize partial results through collectives. TP is natural when a dense model is too large for one GPU or when a single layer's matmul needs more compute/memory bandwidth than one GPU can provide.

TP's cost is frequent communication inside every layer. On NVLink within a node, this can be acceptable. Across nodes, it becomes much harder. TP also interacts with quantization because hidden dimensions and quantization block sizes must divide cleanly across shards.

Apply TP for single-node multi-GPU serving when the model is too large or when per-layer compute benefits from sharding. It can backfire across slow interconnects or for small models where communication dominates.

In vLLM, set `--tensor-parallel-size` and keep it within a fast interconnect domain when possible. Sweep TP size and compare latency, throughput, and memory headroom. More GPUs are not automatically faster if collectives dominate.

### Pipeline parallelism

Pipeline parallelism shards layers across GPUs. GPU 0 runs early layers, sends activations to GPU 1, and so on. It reduces per-GPU weight memory and can fit models that otherwise do not fit. It communicates less frequently than TP but introduces pipeline bubbles, especially when microbatches or iteration lengths are uneven.

Inference PP is attractive because there is no backward pass, but LLM serving has variable prefill/decode step sizes. Sarathi-Serve shows that non-uniform iteration times can create significant bubbles and that chunked prefill can make batches more uniform ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)).

Apply PP when the model does not fit and TP communication would be too expensive, or when you can maintain enough microbatching to keep stages busy. It can backfire for latency-sensitive small batches because each token must traverse stages.

In vLLM, set `--pipeline-parallel-size` and use chunked prefill/token budgets to reduce variance. Watch per-stage utilization; if one stage waits frequently, the bottleneck is no longer just model size.

### Context parallelism: shard the history, not only the model

Tensor parallelism shards heads or hidden dimensions. That works until the model has very few KV heads, as MLA and aggressive GQA models often do. If DeepSeek-R1 has one logical KV head and you deploy it with TP=8, a naive layout can duplicate that KV state eight times. You added GPUs for capacity and somehow bought eight copies of the thing consuming capacity. This is the sort of outcome that keeps inference engineering honest.

Context parallelism shards along the token dimension instead. During prefill, GPUs can process different chunks of a long sequence and exchange the information needed for attention, using all-gather-style or ring-attention patterns. During decode, decode context parallelism shards the paged KV cache across the existing TP group, then combines partial attention results. vLLM's current context-parallel design separates these phases because their goals differ: prefill CP attacks TTFT, while decode CP primarily removes KV duplication and creates room for a larger batch ([vLLM context parallel deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)).

Apply it when context length, not parameter count, is forcing the deployment shape, especially for MLA or low-KV-head models at high TP. The payment is communication on every attention step. In vLLM, first increase TP only as far as the model and topology justify; then try `--decode-context-parallel-size` to remove KV duplication without adding devices. Compare resident KV tokens and decode batch size against collective time and TPOT. Context parallelism wins when the memory it frees creates enough useful batching to pay for the reduction traffic.

### Expert parallelism

Expert parallelism shards MoE experts across GPUs, then routes each token to the devices holding its selected experts. The arithmetic looks wonderfully sparse. The network sees an all-to-all. This is the central MoE serving bargain: spend far fewer FLOPs per token, then work very hard to prevent dispatch, combine, and expert imbalance from eating the savings.

“Wide EP” pushes the expert-parallel group across many GPUs so each worker holds fewer experts and more memory is available for KV and batching. At that scale, generic collectives are often not enough. DeepEP provides separate high-throughput and low-latency dispatch/combine kernels, FP8 paths, and communication-compute overlap for expert traffic ([DeepEP](https://github.com/deepseek-ai/DeepEP)). vLLM's large-scale serving work combines wide EP with data parallelism, redundant expert placement, load balancing, and different kernel modes for prefill and decode ([vLLM wide-EP serving](https://vllm.ai/blog/2025-12-17-large-scale-serving)). The model may choose the experts, but the serving system decides whether those choices become a balanced machine.

The tails are the tell. Average expert utilization can look acceptable while a few hot experts serialize the step. Redundant experts can absorb skew, but consume memory. Rebalancing can follow traffic, but moving expert weights is not free. Communication overlap can hide all-to-all, but only while there is enough independent compute to cover it. This is why an MoE deployment diagram says less than an expert-load histogram and a per-rank timeline.

Apply wide EP when a frontier MoE already requires many GPUs and a strong scale-out fabric is available. For small clusters or low batches, TP or simpler EP may be calmer and faster. In vLLM, compare TP-heavy and EP-heavy layouts at the same total GPU count; enable the supported expert load balancer and DeepEP path; then record per-expert load, dispatch/combine time, communication overlap, KV capacity, and P99 TPOT. MoE serving is healthy when the activated-parameter advantage survives the network.

### Interconnects and rack-scale systems

Interconnect determines which parallelism strategies are viable. NVLink and NVSwitch make intra-node or rack-scale GPU communication much faster than PCIe or ordinary Ethernet. NVIDIA markets GB200 NVL72 as a 72-GPU NVLink domain for trillion-parameter real-time inference and MoE workloads ([NVIDIA NVLink](https://www.nvidia.com/en-us/data-center/nvlink/), [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)).

This matters because frontier inference increasingly combines large models, MoE routing, long context, and disaggregated phases. A weak interconnect forces you toward data-parallel replicas and smaller per-replica models. A strong interconnect opens TP, EP, and disaggregated KV movement, but it also makes the scheduler's job more complex.

Apply scale-up interconnect when the model or serving objective requires tight coordination. Do not use multi-node TP or EP casually. The network is part of the model-serving system, not an implementation detail.

In vLLM, keep communication within the fastest available domain whenever possible. If you cross nodes, benchmark with production-like topology and load. A local 8-GPU result does not predict a multi-node result unless communication patterns match.

## 6. Workload-driven optimization: the 2x2 matrix

### Long prefill, short decode: RAG and summarization

This workload is TTFT-heavy. The prompt is long, the output is short, and the user mostly waits for prefill. Prefix caching helps if the long prefix repeats. Chunked prefill helps protect other users from the long prefill. Disaggregated prefill helps when long prompts interfere with active decode streams. FlashAttention and prefill kernels matter.

The usual mistake is optimizing decode first. Speculative decoding may make the short output stream a little faster, but it does not fix the main pain. The right first experiments are prompt compression, prefix caching, chunked prefill budget sweeps, and prefill/decode disaggregation.

In vLLM, benchmark with long input and short output. Track TTFT, prefill queue time, prefill execution time, and prefix-cache hit rate. Sweep `max_num_batched_tokens` and enable prefix caching.

### Short prefill, short decode: chat

This workload is scheduling-sensitive. Individual requests are small, but there may be many of them. Continuous batching, PagedAttention, prefix caching for system prompts, and stable decode latency matter. The target is not maximum single-request speed but stable P95/P99 under arrival bursts.

The usual mistake is oversizing token budgets until throughput looks good in aggregate while streaming jitter becomes bad. Goodput should be measured under TTFT and TPOT SLOs.

In vLLM, use realistic arrival traces. Tune `max_num_seqs`, `max_num_batched_tokens`, prefix caching, and quantization. Speculative decoding can help at low-to-medium load, but retest at peak load.

### Short prefill, long decode: coding agents and long generation

This workload is decode-heavy. Memory bandwidth, decode batch size, weight quantization, KV quantization, and speculative decoding matter. If generations are long, KV cache also becomes a capacity problem over time.

The usual mistake is measuring only first-token latency. Users care about stream speed and total completion time. Speculative decoding, if acceptance is high, can be very useful. Weight and KV quantization often move the cost curve more than scheduler tweaks.

In vLLM, benchmark long output lengths and track TPOT over time as context grows. Compare BF16, FP8/INT4 weights, FP8 KV cache, and speculative decoding. Watch whether TPOT degrades with sequence length.

### Long prefill, long decode: long-context reasoning

This is the hard quadrant. It stresses prefill compute, KV capacity, KV bandwidth, and scheduling. Prefix caching may help if the long context is reused; otherwise it does not. KV quantization, architectural compression, hybrid attention, disaggregation, and cache-aware scheduling become important.

The usual mistake is assuming one technique will solve it. Long-context reasoning usually needs a stack: model architecture with smaller KV state, efficient prefill kernels, chunked or disaggregated prefill, KV compression or quantization, and careful SLO design.

In vLLM, benchmark separately for TTFT, TPOT, total latency, memory usage, preemption, and correctness on long-context tasks. A setup that is fast but drops needed context is not an optimization.

## Synthesis: Goodput maximization

Throughput counts tokens. Goodput counts tokens that meet the service target. For online serving, the natural SLOs are TTFT, TPOT/ITL, end-to-end latency, and sometimes availability under overload. A system that emits many tokens after making users wait too long is not good.

Each technique changes goodput differently. PagedAttention increases the number of concurrent sequences that fit. Prefix caching reduces TTFT for repeated prefixes. Quantization reduces memory and bandwidth pressure but may affect quality. Speculation reduces TPOT under the right load. Chunked prefill trades prefill granularity against decode stalls. Disaggregation isolates phases but adds KV transfer. Parallelism fits larger models but adds communication.

The practical workflow is:

1. Define workload classes by input length, output length, arrival rate, and SLO.
2. Measure baseline TTFT, TPOT, end-to-end latency, throughput, goodput, GPU utilization, HBM usage, HBM bandwidth, preemption, and queue time.
3. Identify the dominant bottleneck per workload class.
4. Apply the smallest technique that changes that bottleneck.
5. Re-measure under the same trace, including tail latency and quality.

For vLLM, the minimal experiment harness should include `vllm bench latency`, `vllm bench throughput`, and an online replay that mimics production arrivals. Offline benchmarks are useful, but they do not expose queueing and scheduler behavior.

## 8. The frontier: changes to the machine itself

The previous sections mostly assume the same machine: an autoregressive transformer, a growing KV cache, and one token accepted at a time. The real frontier begins where one of those assumptions stops being true. These ideas deserve attention, but not premature certainty. They are bets on a different serving equation.

### Hardware and system co-design

The next wave is co-design. MLA changes the KV-cache economics before the serving engine allocates its first block. MoE removes dense FLOPs and creates a routing fabric. DeepSeek Sparse Attention adds a learned retrieval stage to attention. Blackwell changes which numerical formats and communication domains are plausible. These are not independent layers politely handing tensors to one another; they are a joint design problem with a shared bill.

This is why “just use vLLM” is good advice for starting and incomplete advice for finishing. A strong engine cannot manufacture an efficient kernel for an unsupported architecture, make Ethernet behave like NVLink, or recover quality lost to a bad compression choice. The frontier increasingly belongs to teams that can change the model, kernel, scheduler, and cluster together, then resist taking credit four times for the same speedup.

### Hybrid architectures

Hybrid Transformer-Mamba and sliding-window/full-attention models reduce the fraction of layers whose state grows like ordinary global attention. That sounds like a clean memory win until the allocator meets a model in which different layers want different block sizes, state shapes, and retention rules. vLLM's hybrid KV-cache manager exists because recent models combine full attention, sliding-window attention, local chunked attention, and recurrent layers in one checkpoint ([vLLM hybrid KV cache manager](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)). The cache is no longer one homogeneous rectangle.

Recurrent state creates a particularly interesting cache boundary. A transformer prefix needs dense per-token KV blocks to resume exactly; a recurrent layer can resume from a single saved state. Sparse prefix caching for hybrid models proposes storing recurrent checkpoints only at selected prefix positions, then recomputing the short suffix after the nearest checkpoint ([Sparse Prefix Caching](https://arxiv.org/abs/2605.05219)). This is a small idea with a large implication: prefix-cache policy should follow the state structure of each layer, not assume the transformer won forever.

Apply hybrid architectures when long context is central and model quality is already acceptable. Then verify that the runtime allocates and computes each layer according to its real structure. In vLLM, compare GPU cache capacity, cache waste, TTFT on repeated prefixes, and TPOT growth with context against a transformer baseline. A theoretically linear architecture served through fallback kernels can still lose to a well-optimized transformer.

### Diffusion language models: attack sequentiality directly

Speculative decoding keeps autoregression and tries to accept several lucky guesses. Diffusion language models make a more radical bet: generate or refine many token positions in parallel through iterative denoising. If that works at frontier quality, the fundamental unit of serving changes from “one next token” to “one refinement round over a block.” Continuous batching, KV-cache semantics, streaming, and even TPOT would need to be rethought.

The catch is that parallel in the algorithm does not automatically mean fast on the GPU. Early open diffusion LMs often required many refinement rounds, repeatedly touched a large token block, and could not use ordinary causal KV caching. Fast-dLLM shows the kind of systems work needed to close that gap: an approximate block-wise KV cache plus confidence-aware parallel decoding, reporting large throughput gains on LLaDA and Dream in its experiments ([Fast-dLLM](https://arxiv.org/abs/2505.22618)). The exact multipliers are less important than the lesson. A new decoding algorithm needs a new memory story before it becomes a serving win.

Treat diffusion LMs as a model-selection experiment, not a flag for an existing autoregressive deployment. Compare rounds per output, tokens finalized per round, total bytes moved, quality, and time until the first stable text can be streamed. vLLM's mainstream serving path remains autoregressive; support for diffusion-style generation is an ecosystem boundary to watch rather than a production default. This may become a new chapter of inference, or it may teach autoregressive systems better block-parallel tricks. Either outcome is useful.

### Power, thermals, and sustainability

At scale, cost per token is not only GPU count. It is power delivery, cooling, utilization, and what the system does when demand exceeds all three. Splitwise explicitly frames phase splitting around throughput, cost, and power objectives ([Splitwise](https://arxiv.org/abs/2311.18677)). Mooncake includes overload control and early rejection ([Mooncake](https://arxiv.org/abs/2407.00079)). A request rejected before wasting prefill compute can improve goodput more than a glamorous kernel that arrives after the SLO is already lost.

Good inference engineering eventually becomes capacity planning with a profiler open. The final question is not “what is the fastest method?” It is “what combination produces the most SLO-satisfying, quality-preserving tokens per dollar, watt, and engineer-hour?” The last denominator is easy to omit and expensive to discover.

## Recommendations: Practical playbooks

### If memory capacity is the bottleneck

First reduce waste: use PagedAttention, right-size `max_model_len`, and avoid oversized `max_num_seqs`. Then reduce weights with quantization. Then reduce KV cache with GQA/MLA model choice, FP8 KV cache, or shorter effective context. If long context is the product, evaluate hybrid architectures and KV compression. Watch preemption count and resident tokens.

### If prefill compute is the bottleneck

Use prefix caching if prefixes repeat. Use FlashAttention/current kernels. Tune chunked prefill so long prompts do not stall decode. If TTFT tails remain bad, split prefill and decode. For RAG, consider prompt compression and context ordering before adding complex infrastructure.

### If decode bandwidth is the bottleneck

Increase useful decode batch size. Quantize weights. Try FP8 KV cache. Try speculative decoding at the actual QPS where you need latency. If outputs are long, measure TPOT as context grows. If batch size is already high and speculation does not help, focus on kernels and memory formats.

### If scheduling is the bottleneck

Separate queue time from execution time. Sweep `max_num_batched_tokens`, `max_num_seqs`, and chunked-prefill settings. Protect decode streams if TPOT tails matter. Use priority only when you can define fairness and starvation behavior. Measure goodput, not only throughput.

### If communication is the bottleneck

Reduce parallelism degree if possible. Keep TP inside NVLink domains. Prefer DP replicas when traffic is independent. For MoE, measure expert imbalance and all-to-all time. For disaggregation, measure KV-transfer latency directly. Do not debug distributed inference with aggregate tokens/sec alone.

## 10. How to experiment in vLLM

Start with a plain baseline:

```bash
vllm serve Qwen/Qwen3-14B \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9
```

For memory capacity, sweep:

```bash
vllm serve Qwen/Qwen3-14B \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 32768 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192
```

For prefix reuse:

```bash
vllm serve Qwen/Qwen3-14B \
  --enable-prefix-caching \
  --max-model-len 32768
```

For KV-cache quantization:

```bash
vllm serve Qwen/Qwen3-14B \
  --kv-cache-dtype fp8 \
  --max-model-len 32768
```

For weight quantization, use a trusted quantized checkpoint and the matching vLLM quantization path:

```bash
vllm serve <awq-or-gptq-checkpoint> \
  --quantization awq \
  --max-model-len 32768
```

For speculative decoding:

```bash
vllm serve <target-model> \
  --speculative-config \
  '{"method":"draft_model","model":"<draft-model>","num_speculative_tokens":4}'
```

For a repeated-text workload, first try a proposer that adds no second model:

```bash
vllm serve <target-model> \
  --speculative-config \
  '{"method":"suffix","num_speculative_tokens":5}'
```

For tensor parallelism:

```bash
vllm serve Qwen/Qwen3-32B \
  --tensor-parallel-size 4 \
  --max-model-len 32768
```

For an MLA or low-KV-head model whose KV cache is duplicated across the TP group, try decode context parallelism without adding GPUs:

```bash
vllm serve <mla-or-gqa-model> \
  --tensor-parallel-size 8 \
  --decode-context-parallel-size 8
```

For a first local tiered-KV experiment with LMCache:

```bash
vllm serve <model> \
  --kv-offloading-backend lmcache \
  --kv-offloading-size 64
```

Do not compare these only at one concurrency. Run a small load sweep. Speculation, context parallelism, and offload all have regimes where the same configuration changes from a win into a tax.

For disaggregated prefill, follow the current vLLM docs because the connector and deployment details are moving quickly ([vLLM disaggregated prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/)). Treat it as a cluster experiment, not a one-line local optimization.

The measurements I would collect for every run:

- Request throughput and output tokens/sec
- Goodput under TTFT and TPOT SLO
- P50/P95/P99 TTFT
- P50/P95/P99 TPOT or ITL
- End-to-end latency
- GPU utilization and HBM bandwidth
- GPU cache usage and preemption count
- Prefix-cache hit rate
- Speculative acceptance rate, if enabled
- KV-transfer time, if disaggregated
- Task quality, especially under quantization or KV compression

## Limitations and caveats

This is a source-backed practical survey, not a benchmark reproduction. The reported speedups from papers are useful directional evidence, but they are not portable constants. A speculative decoding result depends on draft quality, sampling settings, batch size, and request rate. A quantization result depends on calibration, kernels, tensor layouts, and task sensitivity. A disaggregation result depends heavily on KV-transfer path and cluster topology. Treat every number as a reason to run a workload-specific experiment, not as a guaranteed production multiplier.

The vLLM commands are intentionally minimal. Real deployments need version-specific checks, model compatibility checks, metrics export, admission control, rollback plans, and quality evaluation. The vLLM API and defaults also move quickly; for current deployments, use the linked docs as the source of truth.

## Conclusion

The useful skill in LLM inference is not remembering the longest list of techniques. It is looking at an ugly trace and asking the question that removes half the list: what physical or queueing bottleneck is preventing this machine from producing more SLO-satisfying tokens?

PagedAttention and prefix caching are memory-management answers. Quantization and MLA make state smaller. FlashAttention makes memory traffic less foolish. Speculative decoding converts spare compute into fewer sequential decode steps. Chunked prefill and disaggregation keep prompt work from bullying active streams. Context parallelism shards the history; expert parallelism shards sparse computation; both send the bill to the network. Agent serving asks what to do with state while the model is waiting on the world.

That is the shape of the field in mid-2026. The best systems do not contain every optimization. They contain a small set whose assumptions happen to be true at the same time: for this model, this traffic, this SLO, this topology. When the assumptions change, the winning set changes too.

So keep the compass simple. Find the bill. Change one term. Measure the user-visible result. Then do it again.

## Bibliography

[1] Woosuk Kwon et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention". arXiv. https://arxiv.org/abs/2309.06180
[2] Gyeong-In Yu et al. (2022). "Orca: A Distributed Serving System for Transformer-Based Generative Models". OSDI. https://www.usenix.org/conference/osdi22/presentation/yu
[3] Amey Agrawal et al. (2024). "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve". arXiv. https://arxiv.org/abs/2403.02310
[4] Lianmin Zheng et al. (2023). "SGLang: Efficient Execution of Structured Language Model Programs". arXiv. https://arxiv.org/html/2312.07104v1
[5] LMSYS. (2024). "Fast and Expressive LLM Inference with RadixAttention and SGLang". LMSYS Blog. https://www.lmsys.org/blog/2024-01-17-sglang/
[6] DeepSeek-AI. (2024). "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model". arXiv. https://arxiv.org/abs/2405.04434
[7] DeepSeek-AI. (2024). "DeepSeek-V3 Technical Report". arXiv. https://arxiv.org/html/2412.19437v1
[8] Zirui Liu et al. (2024). "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache". arXiv. https://arxiv.org/abs/2402.02750
[9] Tri Dao. (2023). "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning". arXiv. https://arxiv.org/abs/2307.08691
[10] Jay Shah et al. (2024). "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision". arXiv. https://arxiv.org/abs/2407.08608
[11] Yinmin Zhong et al. (2024). "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving". OSDI. https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin
[12] Pratyush Patel et al. (2023). "Splitwise: Efficient Generative LLM Inference Using Phase Splitting". arXiv. https://arxiv.org/abs/2311.18677
[13] Ruoyu Qin et al. (2024). "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving". arXiv. https://arxiv.org/abs/2407.00079
[14] Zhenyu Zhang et al. (2023). "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models". arXiv. https://arxiv.org/abs/2306.14048
[15] Guangxuan Xiao et al. (2023). "Efficient Streaming Language Models with Attention Sinks". arXiv. https://arxiv.org/abs/2309.17453
[16] Yuhui Li et al. (2025). "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test". arXiv. https://arxiv.org/abs/2503.01840
[17] vLLM Project. (2026). "Quantization". vLLM Documentation. https://docs.vllm.ai/en/latest/features/quantization/
[18] vLLM Project. (2026). "Speculative Decoding". vLLM Documentation. https://docs.vllm.ai/en/latest/features/speculative_decoding/
[19] vLLM Project. (2026). "Automatic Prefix Caching". vLLM Documentation. https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/
[20] vLLM Project. (2026). "Optimization and Tuning". vLLM Documentation. https://docs.vllm.ai/en/stable/configuration/optimization/
[21] vLLM Project. (2026). "Disaggregated Prefilling". vLLM Documentation. https://docs.vllm.ai/en/latest/features/disagg_prefill/
[22] vLLM Project. (2026). "Parallelism and Scaling". vLLM Documentation. https://docs.vllm.ai/en/stable/serving/parallelism_scaling/
[23] vLLM Project. (2026). "Expert Parallel Deployment". vLLM Documentation. https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/
[24] NVIDIA. (2026). "GB200 NVL72". NVIDIA. https://www.nvidia.com/en-us/data-center/gb200-nvl72/
[25] NVIDIA. (2026). "NVLink and NVLink Switch". NVIDIA. https://www.nvidia.com/en-us/data-center/nvlink/
[26] DeepSeek-AI et al. (2025). "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models". arXiv. https://arxiv.org/abs/2512.02556
[27] Dhruv Deshmukh et al. (2025). "Kascade: A Practical Sparse Attention Method for Long-Context LLM Inference". arXiv. https://arxiv.org/abs/2512.16391
[28] Vikranth Srivatsa et al. (2024). "Preble: Efficient Distributed Prompt Scheduling for LLM Serving". arXiv. https://arxiv.org/abs/2407.00023
[29] Wei Gao et al. (2025). "Rethinking Key-Value Cache Compression Techniques for Large Language Model Serving". MLSys. https://arxiv.org/abs/2503.24000
[30] vLLM Project. (2026). "LMCache KV Offloading, Sharing, and Disaggregated Prefill". vLLM Documentation. https://docs.vllm.ai/en/latest/examples/others/lmcache/
[31] Reyna Abhyankar et al. (2024). "InferCept: Efficient Intercept Support for Augmented Large Language Model Inference". ICML. https://arxiv.org/abs/2402.01869
[32] vLLM Project. (2026). "Context Parallel Deployment". vLLM Documentation. https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/
[33] DeepSeek-AI. (2025). "DeepEP: An Efficient Expert-Parallel Communication Library". GitHub. https://github.com/deepseek-ai/DeepEP
[34] vLLM Project. (2025). "Large Scale Serving: DeepSeek at 2.2k tok/s/H200 with Wide-EP". vLLM Blog. https://vllm.ai/blog/2025-12-17-large-scale-serving
[35] vLLM Project. (2026). "Speculative Decoding Algorithm Decision Guide". Speculators Documentation. https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/
[36] Mikhail Shirokikh and Sergey Nikolenko. (2026). "Sparse Prefix Caching for Hybrid and Recurrent LLM Serving". arXiv. https://arxiv.org/abs/2605.05219
[37] Chengyue Wu et al. (2025). "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding". arXiv. https://arxiv.org/abs/2505.22618
[38] vLLM Project. (2026). "KV Transfer Connectors". vLLM Documentation. https://docs.vllm.ai/en/latest/api/vllm/distributed/kv_transfer/kv_connector/v1/index.html

## Methodology Appendix

I treated this as a deep technical survey rather than a single-paper summary. The source set mixes systems papers, architecture reports, vLLM documentation, and vendor hardware documentation. I prioritized primary sources where possible: arXiv/USENIX/OSDI/MLSys papers for methods, vLLM docs for current knobs, and vendor docs only for hardware or first-party implementation claims.

The synthesis groups methods by the bottleneck they primarily attack: memory capacity, compute, memory bandwidth, scheduling/queueing, and communication. When a method affects several bottlenecks, I placed it where it most directly changes the serving equation and called out secondary effects in prose. For the frontier pass, I added a topic only when it changed a practical decision boundary: where KV lives, how long context is sharded, how MoE communication is organized, how paused agent state is managed, how many tokens can be accepted per step, or whether decoding remains autoregressive at all. I also cross-checked the article against the local notes in this repository, especially the existing notes on PagedAttention, Orca, Sarathi-Serve, vLLM scheduling, and multi-token prediction.
