# Omni Models: From Any-to-Any Multimodal Architectures to Production Inference Engines (vLLM-Omni Deep Dive)

## Introduction: Why Omni Matters in the 2026 Multimodal Inference Bottleneck

By April 2026, the serving problem at the frontier no longer looks like “run one decoder loop as fast as possible.” The most interesting open models now mix modalities on both sides of the API boundary. Qwen2.5-Omni can take text, image, audio, and video input and stream back text plus natural speech; Qwen3-Omni extends that idea with a Thinker–Talker MoE design and real-time speech generation; Qwen-Image turns the same ecosystem into a 20B MMDiT image generator and editor; Fish Audio S2 pushes streaming TTS with a Dual-AR codec pipeline and sub-100 ms first-audio. On the systems side, vLLM-Omni argues that these models must be served as _stage graphs_, not as a single autoregressive loop, and reports up to a 91.4% job-completion-time reduction on Qwen3-Omni relative to its baselines. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))

“Any-to-any” is a useful phrase because it forces the right systems abstraction. A request may ingest text plus image and emit text plus audio. Another may ingest text and emit an image. A third may ingest video plus audio and return speech. Cornserve and vLLM-Omni both frame the challenge around three forms of heterogeneity: variable request types, variable computation paths, and variable scaling characteristics across components such as encoders, autoregressive language stages, diffusion transformers, and modality decoders. ([arXiv](https://arxiv.org/abs/2512.14098 "https://arxiv.org/abs/2512.14098"))

The reason this matters is first-principles simple. A text-only LLM server optimizes a _line_: one prefill phase, then many decode iterations of the same model. An omni server optimizes a _graph_: multiple stages, different kernels, different state objects, different batching semantics, and multiple user-visible outputs whose critical paths may differ. The optimization target is no longer “maximize tokens/s for one decoder.” It is “minimize critical-path completion time under graph heterogeneity while preserving throughput and output quality.”

> **Figure idea 1 — From a decoder loop to a stage graph.** Render a clean two-panel technical diagram on a white background. Left panel: a classic text LLM serving pipeline with a user prompt entering a “Prefill” box, followed by a horizontal sequence of identical “Decode step 1…N” transformer boxes, with a stack of KV-cache pages below and a label “continuous batching.” Right panel: a DAG with colored nodes labeled “vision encoder,” “audio encoder,” “Thinker LLM,” “Talker AR codec model,” “Diffusion / vocoder,” and output nodes “text,” “audio waveform,” “image/video.” Annotate edges with payload names: “embeddings,” “hidden states,” “codec codes,” “latents.” Use subtle grid lines, vector-paper style, and distinct colors for AR, non-AR, and transport edges.  
> _Caption:_ The bottleneck moved from optimizing one repeated forward pass to optimizing a heterogeneous graph with typed dataflow and multiple critical paths. ([arXiv](https://arxiv.org/abs/2309.06180 "https://arxiv.org/abs/2309.06180"))

For a text-only autoregressive server, a useful latency model is

# $$  
T_{\text{LLM}}

T_{\text{prefill}}(L_{\text{in}})  
+  
\sum_{t=1}^{L_{\text{out}}}  
\Bigl(  
T_{\text{decode}}(t)+T_{\text{sched}}(t)  
\Bigr),  
$$

where (L_{\text{in}}) and (L_{\text{out}}) are input and output token lengths. This is the regime where iteration-level scheduling, continuous batching, PagedAttention, and prefix reuse deliver enormous wins. ORCA showed the power of iteration-level scheduling and selective batching; vLLM attacked KV-cache fragmentation with PagedAttention; SGLang extended the space with RadixAttention for KV reuse across structured LM programs. ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu "https://www.usenix.org/conference/osdi22/presentation/yu"))

For an omni request (r), the natural object is an activated stage graph (G_r=(V_r,E_r)). If each stage (s) has queueing time (W_s), compute time (C_s), and each edge (e) has transfer time (X_e), then a better end-to-end model is

$$  
T_{\text{omni}}(r)

## \max_{p \in \mathcal{P}(G_r)}  
\left[  
\sum_{s \in p}\bigl(W_s(r)+C_s(r)\bigr)  
+  
\sum_{e \in p} X_e(r)  
\right]

O(r),  
$$

where (\mathcal{P}(G_r)) is the set of source-to-sink paths and (O(r)) is useful overlap between stages. That one equation explains most of the 2026 serving redesign. It says the system bottleneck is the _critical path through a heterogeneous graph_, not the average speed of any one component.

The steady-state throughput limit is equally blunt:

$$  
\lambda_{\text{sys}} \le \min_{s \in V} \lambda_s.  
$$

But in an omni system, the identity of the bottleneck stage can shift with workload mix. A speech-heavy batch stresses Talker or vocoder stages. A text-only batch stresses Thinker. An image-generation batch stresses DiT denoising and VAE decode. The system becomes a routing-and-scheduling problem as much as a kernel problem. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

A final twist is that user-visible latency itself is modality-dependent. For a joint text+audio API, the relevant metric may be first text token, first audio packet, or full completion:

# $$  
T_{\text{UX}}

\begin{cases}  
T_{\text{first-text}}, & \text{text-first interaction} \[4pt]  
T_{\text{first-audio}}, & \text{speech-first interaction} \[4pt]  
\max(T_{\text{text-final}},T_{\text{audio-final}},T_{\text{image-final}}), & \text{joint completion}.  
\end{cases}  
$$

This is why Qwen3-Omni’s theoretical 234 ms first-packet target and Fish Audio S2’s sub-100 ms time-to-first-audio matter so much: they are not just model metrics, but _interactive systems_ metrics. ([arXiv](https://arxiv.org/abs/2509.17765 "https://arxiv.org/abs/2509.17765"))

## Background: From Single-Stage Text LLMs to Omni-Modality Fundamentals

### Core limitations of classical vLLM

The last two years of LLM serving innovation were shaped by a text-centric abstraction. ORCA’s central insight was that the unit of scheduling should be an iteration rather than a whole request. vLLM’s central insight was that the KV cache should be managed like virtual memory, with page-like blocks that nearly eliminate fragmentation and enable flexible sharing. SGLang’s central insight was that many complex LM applications repeatedly traverse shared prefixes and that a radix-tree view of KV reuse can make those workloads dramatically cheaper. These ideas were decisive for text generation because the model’s dynamic state was still “one growing token sequence plus one KV cache.” ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu "https://www.usenix.org/conference/osdi22/presentation/yu"))

vLLM itself has become a broad serving platform: optimized attention kernels, chunked prefill, prefix caching, quantization, speculative decoding, disaggregated prefill/decode/encode, expert parallelism, multimodal input support, OpenAI-compatible serving, and more. But vLLM-Omni’s paper makes a very specific point: representative engines like vLLM and SGLang are still designed around a _step-centric_ or _single-forward_ paradigm, which is a mismatch for multi-stage any-to-any models that chain AR, non-AR, diffusion, and modality-specific components. Under that mismatch, the framework cannot natively express the full pipeline, and classic optimizations cannot be applied coherently across the graph. ([vLLM](https://docs.vllm.ai/en/latest/ "https://docs.vllm.ai/en/latest/"))

That is the deeper limitation behind “PagedAttention assumptions” or “RadixAttention assumptions.” PagedAttention assumes the dominant persistent state is a token-indexed KV cache attached to one causal transformer stage. RadixAttention assumes cache reuse lives in a prefix tree over token prefixes. Both remain extremely valuable inside omni graphs. But omni systems also need to move _hidden-state slabs_, _prompt embeddings_, _multimodal tensors_, _RVQ codec codes_, _image latents_, and occasionally _waveform chunks_ between different executors. A token cache is no longer the only state object that matters. ([arXiv](https://arxiv.org/abs/2309.06180 "https://arxiv.org/abs/2309.06180"))

> **Figure idea 2 — The classical vLLM mental model.** Render a paper-style exploded diagram of a text-only vLLM engine. Show a tokenizer and prompt processor feeding a “Prefill” region, then a repeated decode loop with a single transformer block stack, a PagedAttention KV-cache memory pool illustrated as rectangular pages, and an admission scheduler inserting new requests between decode steps. Overlay small callouts for “chunked prefill,” “continuous batching,” “prefix caching,” and “speculative decoding.” Keep the entire figure linear and monolithic to emphasize the single-stage worldview.  
> _Caption:_ Classical LLM engines are brilliant at managing one recurrent causal stage; omni serving breaks that assumption by turning the line into a typed graph. ([vLLM](https://docs.vllm.ai/en/latest/ "https://docs.vllm.ai/en/latest/"))

### Omni model anatomy: inputs, outputs, and staged computation

A practical omni model usually has four conceptual layers. First come modality-specific front ends: image encoders, video tokenizers, audio encoders, or text tokenizers. Then comes a “reasoning” or “planning” core, often an LLM-like stage that integrates the modalities and decides what to say or generate. Then come output generators, which may be another AR stage, a non-AR generator, or a diffusion model. Finally come modality decoders such as a vocoder, VAE decoder, or waveform synthesizer. The precise boundaries differ, but the systems signature is the same: the model is a graph of typed stages rather than one homogeneous decoder. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

Qwen2.5-Omni is a clean early example. Its technical report describes an end-to-end model that accepts text, images, audio, and video, streams text and natural speech, uses block-wise audio/visual encoders, introduces TMRoPE for audio-video temporal alignment, and uses a Thinker–Talker architecture in which the Thinker acts as the text-generation LLM and the Talker directly consumes Thinker hidden states to generate audio tokens. For streaming speech decode, it uses a sliding-window DiT to reduce initial packet delay. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))

Qwen3-Omni shifts that design again. Its technical report describes a Thinker–Talker MoE architecture that unifies text, image, audio, and video perception and generation; the Talker autoregressively predicts discrete speech codecs with a multi-codebook scheme; and the older block-wise diffusion stage is replaced with a lightweight causal ConvNet for first-frame streaming, yielding a theoretical 234 ms cold-start first-packet latency. The released 30B-A3B model family includes an Instruct version with Thinker and Talker and a Thinking variant that keeps only the Thinker side. The Qwen team explicitly recommends vLLM or DashScope for low-latency or large-scale inference because plain Transformers can be slow on the MoE path. ([arXiv](https://arxiv.org/abs/2509.17765 "https://arxiv.org/abs/2509.17765"))

Qwen-Image represents a different branch of the tree. It is a 20B MMDiT image foundation model designed for complex text rendering and precise image editing. The technical report describes a data and curriculum pipeline for text rendering, while the editing side aligns Qwen2.5-VL and MMDiT latent spaces and uses dual encoding from Qwen2.5-VL plus the VAE encoder. In serving terms, that means a request path whose dominant stage is a diffusion transformer rather than an AR talker. ([arXiv](https://arxiv.org/abs/2508.02324 "https://arxiv.org/abs/2508.02324"))

Fish Audio S2 Pro is yet another branch. Its Dual-AR TTS architecture uses a 4B Slow AR model to predict the primary semantic codebook and a 400M Fast AR model to predict the remaining nine residual codebooks of a 10-codebook RVQ codec at roughly 21 Hz, and its production-ready SGLang-based inference engine reports RTF 0.195 and time-to-first-audio below 100 ms. Architecturally, it is not “an LLM with TTS attached”; it is a staged codec-generation pipeline. ([GitHub](https://github.com/fishaudio/fish-speech "https://github.com/fishaudio/fish-speech"))

A useful abstraction is therefore

$$  
(x_{\text{text}},x_{\text{image}},x_{\text{audio}},x_{\text{video}})  
;\xrightarrow{\text{encoders}};  
h_0  
;\xrightarrow{\text{Thinker / planner}};  
{y_{\text{text}}, z_{\text{latent}}}  
;\xrightarrow{\text{Talker / DiT / generator}};  
z_{\text{out}}  
;\xrightarrow{\text{decoder}};  
y_{\text{audio/image/video}}.  
$$

That equation is simple, but it already contains the serving pain: (h_0), (z_{\text{latent}}), and (z_{\text{out}}) are often large tensors that must be cached, transferred, or streamed between heterogenous executors.

### First-principles comparison: AR token-by-token vs. parallel diffusion vs. Dual-AR / codec-RVQ flows

Autoregressive generation pays for sequential dependence depth. In the simplest approximation,

$$  
T_{\text{AR}} \approx L_{\text{out}} \cdot \bar t_{\text{decode}},  
$$

where (\bar t_{\text{decode}}) is the amortized time per decode iteration after KV reuse. This is why continuous batching and good KV management matter so much: they attack the repeated per-step cost.

Diffusion is different. Within a denoising step, the model is highly parallel over spatial or spatiotemporal latents, but the steps themselves remain iterative:

$$  
T_{\text{DiT}}  
\approx  
N_{\text{steps}} \cdot \bar t_{\text{denoise}}(H,W,F,B),  
$$

where (H,W,F,B) are resolution, frames, and batch-dependent factors. If AR suffers from sequence dependence depth over tokens, DiT suffers from dependence depth over denoising steps. The compute profile is different, the memory profile is different, and the optimal batching policy is different. That is exactly why vLLM-Omni ships a separate diffusion module with its own scheduler/executor/worker decomposition, attention backends, sequence parallelism, and diffusion caches. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/"))

Codec-based audio generation introduces a third profile. If an audio stream of duration (\tau) seconds is quantized into (C) codebooks at frame rate (f_c), then the number of generated codes is roughly

$$  
N_{\text{codes}} \approx C f_c \tau.  
$$

A naive flat AR model over all codes would inherit a dependence depth proportional to (C f_c \tau). A Dual-AR design shortens the expensive dependence chain by letting a slower model predict a primary semantic stream and a faster side model predict residual codebooks. Fish Audio S2 Pro makes this explicit with Slow AR + Fast AR over a 10-codebook RVQ codec. Qwen3-Omni similarly uses a multi-codebook speech codec path and replaces the heavier diffusion tail with a lightweight causal ConvNet for first-frame streaming. ([GitHub](https://github.com/fishaudio/fish-speech "https://github.com/fishaudio/fish-speech"))

The general end-to-end latency model is therefore not “one formula for all multimodal models,” but a sum over dissimilar stage families:

## $$  
T_{\text{e2e}}  
\approx  
\sum_{s \in \mathcal{S}_{\text{enc}}} T_s  
+  
\sum_{s \in \mathcal{S}_{\text{AR}}} T_s  
+  
\sum_{s \in \mathcal{S}_{\text{DiT}}} T_s  
+  
\sum_{s \in \mathcal{S}_{\text{dec}}} T_s  
+  
\sum_{e \in E} X_e

O.  
$$

What changed in 2026 is that this equation stopped being an academic diagram and became the real production latency budget.

### Memory and scheduling challenges

The memory problem is equally fundamental. For an AR stage (s), a standard KV estimate is

$$  
M_{\text{KV}}^{(s)}  
\approx  
2 , n_\ell^{(s)} n_{\text{kvh}}^{(s)} d_h^{(s)} L_s b,  
$$

where (n_\ell) is the number of layers, (n_{\text{kvh}}) the number of KV heads, (d_h) the head dimension, (L_s) the effective sequence length, and (b) the bytes per element. Even if the exact constants vary by architecture, the punchline is stable: KV grows linearly with context length and exists separately for every AR stage. ([arXiv](https://arxiv.org/abs/2309.06180 "https://arxiv.org/abs/2309.06180"))

In omni serving, total memory looks more like

$$  
M_{\text{total}}

\sum_{s \in \mathcal{S}_{\text{AR}}} M_{\text{KV}}^{(s)}  
+  
M_{\text{MM-cache}}  
+  
M_{\text{diff-cache}}  
+  
M_{\text{handoff}}  
+  
M_{\text{weights}}.  
$$

The first term is “all AR KVs.” The second term is multimodal encoder cache or prompt-embedding state. The third is diffusion-side cache state such as TeaCache or Cache-DiT. The fourth is in-flight tensors at stage boundaries. The fifth is obvious but not trivial, because different stages may want different placement or parallelism strategies. vLLM-Omni’s connector and runner designs exist precisely because these terms are not reducible to one monolithic KV pool. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

Scheduling becomes harder for the same reason. In a text server, request length heterogeneity is already painful. In an omni server, _path heterogeneity_ makes it worse. A text-only request may terminate after Thinker. A text+audio request continues into Talker and then vocoder. An image request enters a diffusion pipeline with entirely different batch geometry. Queueing delay can therefore dominate even if kernels are individually fast. A useful back-of-the-envelope approximation for one stage queue is

$$  
W_s  
\approx  
\frac{\rho_s}{1-\rho_s}  
\cdot  
\frac{c_{a,s}^2 + c_{v,s}^2}{2}  
\cdot  
\mathbb{E}[S_s],  
$$

where (\rho_s) is utilization, (c_a^2) arrival variance, and (c_v^2) service-time variance. Omni systems drive (c_v^2) up because “one request” no longer means “one kind of work.” The entire logic of stage disaggregation is to lower interference and let queues specialize.

> **Figure idea 3 — Anatomy of an omni model family.** Render a vertical layered architecture poster. Top row: input modalities as small icons and tensors (“text tokens,” “image patches,” “audio frames,” “video chunks”). Middle row: three variants side by side. Left: “Qwen2.5-Omni” with block-wise encoders, Thinker, Talker, sliding-window DiT. Middle: “Qwen3-Omni” with Thinker MoE, Talker MoE, multi-codebook speech codec, causal ConvNet code2wav. Right: “Fish Audio S2 Pro” with Slow AR, Fast AR, RVQ codebooks, codec decoder. Use arrows and tensor labels, and include tiny clock icons showing first-packet / TTFA emphasis.  
> _Caption:_ The frontier is not converging to one architecture. It is converging to staged graphs with different dependence depths, cache objects, and output semantics. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))

## Variants of Omni Architectures (Literature & Model Review)

### Early multimodal: vision-language with text-only output

The easiest multimodal systems to serve are still multimodal-input, text-output models. Cornserve’s motivation section explicitly separates that regime from output-multimodal and full any-to-any models, citing systems such as Qwen 2.5 VL and InternVL 3 as examples of models that accept image/video input but keep a text-generation tail. From a serving perspective, these are still close to “encoder + LLM.” The multimodal front end is heavier, but the output side remains a familiar causal decoder loop. ([arXiv](https://arxiv.org/abs/2512.14098 "https://arxiv.org/abs/2512.14098"))

This matters because it explains why classical LLM engines stretched so far before they broke. If the model ends in text, you can often absorb the front-end multimodal processing into input preprocessing, prompt embedding, or encoder-side plumbing, then return to the standard LLM serving playbook. vLLM’s own design surface expanded significantly in this direction with multimodal inputs, encoder disaggregation, prompt-embedding inputs, and multimodal data processing support. ([vLLM](https://docs.vllm.ai/en/latest/ "https://docs.vllm.ai/en/latest/"))

### Full omni models: Qwen2.5-Omni and Qwen3-Omni

Full omni models add output heterogeneity and immediately break the comfortable abstraction. Qwen2.5-Omni’s report is the milestone where the architecture becomes explicitly end-to-end multimodal on both input and output, with text and natural speech streamed jointly. Qwen3-Omni then hardens the idea into a Thinker–Talker MoE design with stronger speech generation, multi-codebook codecs, and real-time first-packet targets. These are not text models with an auxiliary speech head; they are production-minded interactive systems that expose multiple output streams. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))

In the Qwen3-Omni public serving examples, the distinction shows up operationally. The same API request can ask for `modalities=["text"]`, `["audio"]`, or `["text","audio"]`; if you request only text, the system can skip the audio generation stages entirely. That sounds like a small product feature, but systems-wise it is profound: the _requested modalities rewrite the active stage graph_. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))

### Dual-AR and Thinker–Talker designs

Qwen2.5-Omni and Qwen3-Omni both make hidden-state handoff central. In Qwen2.5-Omni, the Talker directly uses Thinker hidden representations to produce audio tokens, with a sliding-window DiT downstream. In Qwen3-Omni, the Talker autoregressively predicts multi-codebook speech codecs and hands them to a lightweight causal ConvNet code2wav path. The core pattern is the same: a high-level reasoning stage produces hidden states or plans, and a downstream generator materializes another modality. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))

Fish Audio S2 Pro takes a related but not identical route. Its Slow AR / Fast AR split is structurally closer to a staged codec generator than to a Thinker–Talker pair, but the systems consequence is similar: one component carries the semantic dependence chain, another component fills in residual or acoustically detailed structure. Fish’s own documentation explicitly notes that this Dual-AR architecture is structurally close enough to standard LLMs that SGLang’s acceleration features such as continuous batching, paged KV cache, CUDA Graph, and RadixAttention can be reused directly. That is a useful reminder that architecture and serving fit are co-designed, even when papers present them separately. ([GitHub](https://github.com/fishaudio/fish-speech "https://github.com/fishaudio/fish-speech"))

### Non-autoregressive extensions: diffusion transformers and parallel generation

Not all omni paths are AR. Qwen-Image is the clearest counterexample in this article: a 20B MMDiT image model whose dominant stage is a denoising loop. vLLM-Omni’s paper and repository both emphasize support for non-AR architectures such as diffusion transformers and parallel generation. The diffusion stack adds its own execution engine, request-state scheduler, worker management, attention backends, sequence parallel strategies such as Ulysses and Ring, and cache backends like TeaCache and Cache-DiT. ([arXiv](https://arxiv.org/abs/2508.02324 "https://arxiv.org/abs/2508.02324"))

The architecture space is already broader than the Qwen family. The vLLM-Omni paper cites hybrids such as GLM-Image, LongCat-Flash-Omni, and Step-Audio, illustrating that the frontier is mixing AR backbones, DiTs, LSTM/CNN decoders, and other specialized components. The serving implication is not just “support more models.” It is “support more _execution semantics_.” ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

### Training-vs-inference alignment gaps

A recurring pattern in 2025–2026 multimodal papers is that the training-time elegance of an end-to-end model hides a serving-time mismatch. Training collapses the graph into one differentiable objective. Production explodes it back into queues, critical paths, memory budgets, kernel backends, and output SLAs. This is why serving frameworks had to be rebuilt rather than merely extended with another input adapter. The public Qwen3-Omni guidance recommending vLLM or DashScope for latency-sensitive deployment is one symptom; the much larger symptom is that vLLM-Omni introduced stage graphs, per-stage schedulers, typed connectors, and dedicated non-AR runners. ([GitHub](https://github.com/QwenLM/Qwen3-Omni "https://github.com/QwenLM/Qwen3-Omni"))

## Core Inference Challenges & Why Traditional Engines Fail

### Multi-stage orchestration and inter-stage data routing

The hard part of any-to-any serving is not merely that there are multiple stages. It is that stages exchange _different kinds of objects_. Traditional text engines mostly move token IDs, logits, and KV state. Omni systems need prompt embeddings, multimodal tensors, per-request metadata, hidden-state slices, RVQ codes, image latents, and final outputs. vLLM-Omni’s AR module therefore extends vLLM to support direct embedding transfer, serialized `additional_information`, multimodal input/output routing, and per-request hidden-state exposure through `pooler_output`. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

That is a deeper change than it sounds. Once hidden states become a first-class product of inference rather than an internal temporary, the engine’s notion of output changes. In vLLM-Omni’s two-phase AR execution, `execute_model()` runs the forward pass and stores hidden states, logits, and multimodal outputs; `sample_tokens()` then samples tokens and constructs an output object that may include per-request hidden representations for downstream stages. That is a very different contract from “return next-token logits.” ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

### Disaggregation needs: independent scaling, per-stage batching, flexible GPU allocation

The public Qwen3-Omni stage config makes the asymmetry concrete. The example is a three-stage architecture verified on 2×H100-80G GPUs: Thinker on device 0 with 90% GPU memory utilization; Talker on device 1 with 60%; Code2Wav also on device 1 with 10%, a distinct generation scheduler, and a vastly larger `max_num_batched_tokens`. The vLLM-Omni paper explains why: the Thinker is the largest model and therefore memory heavy, while the Talker is smaller but more compute intensive and benefits from a different parallelism/batching regime. ([GitHub](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml "https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml"))

This is where traditional single-engine serving fails. One global batch size is wrong. One global memory policy is wrong. One global scheduler is wrong. The system needs per-stage batching, per-stage admission control, per-stage placement, and sometimes even different worker types. vLLM-Omni’s back end explicitly instantiates each stage as an independent execution engine with its own scheduler, KV manager, and model runner. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

### KV/cache and attention across heterogeneous stages

Classical LLM serving already discovered that _where_ KV lives and _how_ it moves are major systems questions. vLLM’s disaggregated prefill documentation is explicit that prefill/decode splitting exists to tune TTFT and inter-token latency separately and control tail latency, but it also notes that disaggregated prefill by itself does **not** improve throughput. In other words, two-phase disaggregation is a targeted optimization for a very specific interference pattern. ([vLLM](https://docs.vllm.ai/en/latest/features/disagg_prefill/ "https://docs.vllm.ai/en/latest/features/disagg_prefill/"))

Omni serving generalizes that idea from two phases to an arbitrary stage graph. Now there may be multiple AR KV caches, multimodal caches between encoder and prefill, diffusion-side caches, and connector buffers between stages. vLLM-Omni’s unified connector explicitly generalizes KV transfer to embeddings, hidden states, audio/image tensors, and intra-stage transfers such as prefill↔decode KV and encoder↔prefill multimodal cache movement. Single-node transport uses inline control queues for tiny payloads and shared memory for larger ones; multi-node transport uses Ray, and Mooncake-based connectors can use TCP or RDMA paths. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

Diffusion adds a parallel cache universe. vLLM-Omni’s diffusion module supports attention backends such as FlashAttention or SDPA, sequence-parallel strategies such as Ulysses and Ring, and diffusion caches such as TeaCache and Cache-DiT. This is not just an implementation detail. It means “cache orchestration” in an omni engine spans qualitatively different state objects, not a single universal KV abstraction. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/"))

> **Figure idea 4 — Memory and state explosion across modalities.** Render a horizontal memory timeline with stacked colored bars per stage. Show “Thinker KV pages,” “Talker KV pages,” “encoder cache,” “diffusion cache,” “connector shared-memory buffers,” and “final output chunks.” Add arrows showing when data is reused, transferred, or evicted. Include small labels like “FP8 KV,” “TeaCache,” “Cache-DiT,” and “shared memory / RDMA.” Make it look like a profiler-memory hybrid view.  
> _Caption:_ In omni serving, the key state object is no longer only the decoder KV cache; it is a federation of stage-specific caches and in-flight tensors. ([vLLM](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/ "https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/"))

### Batching, quantization compatibility, and streaming heterogeneous outputs

Batching semantics diverge sharply across stage types. AR stages want iteration-level batching. Diffusion stages want request-state scheduling across denoising iterations. Code2Wav-style generators may be one-step non-AR stages that do not compute logits at all. vLLM-Omni reflects this in the runner split: AR runners keep the execute/sample logic and expose hidden states; generation runners bypass token sampling and directly return tensors. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

Kernel and quantization choices also become stage-local rather than engine-global. Upstream vLLM exposes multiple MoE and GEMM backends—Triton, DeepGEMM, CUTLASS, FlashInfer variants, Marlin—and multiple optimized attention paths. The diffusion side has its own backend stack and sequence-parallel logic. In production, that means one stage may be using a fused MoE kernel, another may be using FlashAttention-based ring attention, and a third may be bound mostly by transport or post-processing. “Use one precision and one kernel backend for the whole model” stops being a sensible sentence. ([vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/kernel/ "https://docs.vllm.ai/en/stable/api/vllm/config/kernel/"))

Streaming adds one more mismatch. vLLM-Omni’s Qwen3-Omni examples show that text and audio outputs can be streamed as soon as the corresponding stage produces them, and output modalities can be controlled explicitly. In other words, the engine must support early release from partial graph completion. A traditional text streamer assumes one monotonically growing text response. An omni streamer must multiplex text, audio, and occasionally other outputs with different cadences. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))

### Production pitfalls: JCT explosion, fault tolerance, real-time APIs

The metric that best captures the pain is job completion time (JCT), because JCT sees _all_ queueing, transport, and tail effects. Real-time factor (RTF) is equally important for speech:

$$  
\mathrm{RTF} = \frac{T_{\text{generation}}}{T_{\text{audio duration}}}.  
$$

RTF below 1 means the system generates faster than real-time audio. That is the metric where both Fish Audio S2 and vLLM-Omni’s Qwen benchmarks become meaningful as interactive systems, not just model evaluations. ([arXiv](https://arxiv.org/abs/2603.08823 "https://arxiv.org/abs/2603.08823"))

Cross-stage serving also introduces new cleanup paths. For example, Mooncake’s connector configuration includes an abort-request timeout used to release prefiller-side KV if the downstream side never completes cleanly. That detail is tiny, but it is the kind of production detail that appears only when the inference state spans processes or machines. Fault tolerance is no longer “one engine dropped a request.” It becomes “one graph path leaked a stage-local resource.” ([vLLM](https://docs.vllm.ai/en/stable/features/mooncake_connector_usage/ "https://docs.vllm.ai/en/stable/features/mooncake_connector_usage/"))

Real-time APIs sharpen everything. vLLM-Omni ships OpenAI-style `/v1/chat/completions`, `/v1/images/generations`, and realtime websocket examples; Qwen3-Omni includes examples for text, image, audio, video, speaker control, and streaming; Fish Audio S2 reports TTFA below 100 ms; and Qwen3-Omni’s report emphasizes first-packet latency. Once the API is interactive, every extraneous graph boundary shows up in the product. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/"))

## vLLM-Omni: Fully Disaggregated Stage Abstraction & Execution Backend

### The stage-graph abstraction

vLLM-Omni’s central abstraction is simple enough to sound inevitable in hindsight: represent an any-to-any model as a graph of interconnected stages. Each stage can be an AR LLM-like stage, a diffusion stage, or a more general generation stage; edges carry typed payloads and stage transition functions. The paper presents this as the key abstraction that allows native support for multi-stage pipelines, and the public “Adding an Omni Model” documentation turns it into an implementation recipe: separate stage model classes, stage input processors, and a stage configuration YAML. ([arXiv](https://arxiv.org/abs/2602.02204 "https://arxiv.org/abs/2602.02204"))

The Qwen3-Omni example is the canonical instance. The docs describe three stages: Thinker for multimodal understanding and text generation, Talker for converting text embeddings to RVQ codec codes, and Code2Wav for turning RVQ codes into an audio waveform. The model registry then exposes a unified model class that orchestrates these stages, while stage transition processors such as `thinker2talker` and `talker2code2wav` define the actual boundary transformations. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/"))

A schematic version looks like this:

```python
# Schematic pseudocode, simplified from the public vLLM-Omni design.
graph = StageGraph()

thinker = graph.add_stage(
    name="thinker",
    kind="ar",
    outputs=["text_tokens", "hidden_states"],
)

talker = graph.add_stage(
    name="talker",
    kind="ar",
    inputs=["hidden_states"],
    outputs=["rvq_codec_codes"],
)

code2wav = graph.add_stage(
    name="code2wav",
    kind="generation",
    inputs=["rvq_codec_codes"],
    outputs=["audio_waveform"],
)

graph.add_edge("request.multimodal_inputs", thinker, transfer="encode_and_pack")
graph.add_edge(thinker, talker, transfer="thinker2talker")
graph.add_edge(talker, code2wav, transfer="talker2code2wav")

graph.mark_final_output(thinker, "text_tokens")
graph.mark_final_output(code2wav, "audio_waveform")
```

This is not verbatim library code; it is the mental model implemented by the Qwen3-Omni reference integration and stage config. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/"))

> **Figure idea 5 — vLLM-Omni stage graph.** Render a polished DAG figure for Qwen3-Omni. Three large boxes: “Stage 0 Thinker (AR, multimodal understanding → text),” “Stage 1 Talker (AR, hidden states → RVQ codes),” “Stage 2 Code2Wav (generation, RVQ → waveform).” Show a small orchestration layer above that tracks ready queues and stage IDs. Label final outputs on Stage 0 (text) and Stage 2 (audio). Include small GPU tags “GPU0,” “GPU1,” “GPU1.”  
> _Caption:_ A stage graph makes the model’s systems structure explicit: each node can batch, schedule, and scale independently. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/contributing/model/adding_omni_model/"))

### The disaggregated serving engine

The second half of the design is the execution back end. In the paper, each stage is independently served by an LLM or diffusion engine with per-stage batching, flexible GPU allocation, and unified connectors for routing. The orchestrator manages execution across the graph, while each stage retains its own scheduler, model runner, and memory management. That is the systems move that turns “support the model” into “optimize the model.” ([arXiv](https://arxiv.org/abs/2602.02204 "https://arxiv.org/abs/2602.02204"))

A minimal orchestrator loop captures the idea:

```python
# Schematic orchestrator loop.
while True:
    for stage in frontier.ready_stages():
        scheduler[stage].admit(waiting_queue[stage])

        batch = scheduler[stage].schedule()
        if batch is None:
            continue

        outputs = runner[stage].execute(batch)

        for req_id, payload in outputs:
            streamer.emit_if_final(stage, req_id, payload)

            for edge in graph.out_edges(stage):
                routed = edge.transform(payload)
                connector[edge].send(req_id, routed)
                frontier.mark_ready(req_id, edge.dst)
```

The important detail is not the loop itself; it is that `schedule`, `execute`, `send`, and `emit_if_final` are all stage-specific. A Talker batch should not be built the same way as a DiT batch, and an audio finalizer should not wait for an image branch that the request never activated.

### Integration with vLLM primitives

vLLM-Omni does not throw away upstream vLLM. The AR module documentation is explicit that it extends vLLM through _strategic inheritance_ and _minimal API modifications_. The scheduler, worker, GPU model runner, input processor, and output processor all inherit from vLLM components and preserve compatibility with scheduling, batching, KV cache management, and execution mechanisms. What changes is the payload model: multimodal I/O, direct prompt-embedding transfer, serialized metadata, hidden-state exposure, and multimodal output routing. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

That design choice matters enormously. It means vLLM-Omni inherits the hard-won vLLM machinery—continuous batching, chunked prefill, KV management, quantization infrastructure, optimized attention kernels, and the rest—_where those abstractions still fit_. It does not force omni stages into a completely foreign runtime. Instead it extends the contract. The AR runner keeps the two-phase execute/sample separation; the generation runner keeps the upstream preparation path but removes logits and sampling; the output processor can accumulate and concatenate multimodal tensors for downstream stages or clients. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

One implementation detail is especially elegant: hidden states are surfaced as a proper stage output. In the AR docs, `GPUARModelRunner` extracts per-request hidden slices and places them into `pooler_output`, optionally alongside multimodal outputs, so that downstream stages can consume them without awkward model-specific side channels. This is precisely the interface a Thinker–Talker pipeline needs. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/ar_module/"))

### Unified connectors: the missing transport layer

A stage graph is only as good as its transport layer. vLLM-Omni’s unified connector generalizes inter-stage movement beyond KV caches. On a single node, small payloads can ride inline control queues while larger tensors use shared memory. Across nodes, Ray-based transport is available; Mooncake-based transfer adds TCP/RDMA paths and GPUDirect RDMA-style zero-copy transfer. The paper’s benchmark table quantifies the tax: shared-memory handoff was measured at 5.49 ms from Thinker to Talker and 0.53 ms from Talker to vocoder; Mooncake measured 8.28 ms and 3.34 ms for those links. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

This is a beautiful example of systems reality. Connector overhead is small enough that disaggregation can pay off dramatically, but large enough that stage boundaries are not free. It is why the winning design is usually _coarse-grained disaggregation_: split at genuine resource-class boundaries, not every layer boundary.

> **Figure idea 6 — Connector control plane and data plane.** Render a systems architecture figure with two layers. Top layer: “Orchestrator / control plane” with ready queues and request metadata. Bottom layer: two transport modes. Left subpanel: single-node with “inline queue” arrows for metadata and “shared memory segment” blocks for large tensors between stages on the same machine. Right subpanel: multi-node with Ray coordination and a Mooncake RDMA/TCP data path between GPU hosts. Label payload types: hidden states, embeddings, codec codes, audio/image tensors, KV blocks.  
> _Caption:_ Omni connectors must move more than KV: they carry the typed outputs of one stage into the typed inputs of the next. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

### The diffusion module: non-AR execution as a first-class citizen

The diffusion module is the clearest sign that vLLM-Omni is not “just vLLM plus adapters.” Its docs describe a high-performance inference engine for non-AR generation in which the scheduler manages request state and scheduling policy, the executor handles runtime execution, and worker management launches one process per GPU. For long image/video sequences, the stack supports sequence parallelism through Ulysses and Ring, with attention backends such as FlashAttention or SDPA, and diffusion caches via TeaCache and Cache-DiT. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/design/module/dit_module/"))

That separation is exactly right. A diffusion request is not a list of next-token samples. It is a denoising state machine. The scheduler must understand that state; the executor must manage denoise iterations and parallel attention; and the cache system must understand diffusion reuse rather than causal KV. Serving Qwen-Image through the same CLI as Qwen3-Omni does not mean the runtime is the same. It means the _frontend contract_ is unified while the _backend semantics_ remain stage-aware. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/"))

### Custom kernels, roofline intuition, and where the speed actually comes from

The speed story in vLLM-Omni is not “one miracle kernel.” It is systems composition. Upstream vLLM already exposes optimized attention kernels, graph-level transformations, and a diverse MoE/GEMM backend stack including Triton, DeepGEMM, CUTLASS, FlashInfer variants, and Marlin. The diffusion side has its own optimized attention backends and sequence-parallel paths. vLLM-Omni’s contribution is to preserve those stage-local fast paths while adding graph-aware orchestration and low-overhead handoff around them. ([vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/kernel/ "https://docs.vllm.ai/en/stable/api/vllm/config/kernel/"))

A roofline view helps. Decode attention often sits near the bandwidth ceiling because it repeatedly reads long KV histories with modest arithmetic intensity. Large batched MoE or dense GEMMs can approach the compute roof. Inter-stage copies and connector handoffs live on the bandwidth axis. That means the optimal systems move depends on the stage: reducing attention traffic helps Thinker/Talker decode; better fused expert kernels help MoE stages; lower-copy transport helps stage boundaries; sequence parallelism helps diffusion memory pressure.

A schematic fused expert kernel looks like this:

```python
# Schematic Triton-style pseudocode for an MoE hot path.
@triton.jit
def fused_dequant_grouped_gemm(
    x_ptr,                 # grouped expert activations
    wq_ptr, scale_ptr,     # quantized expert weights + scales
    out_ptr,
    routing_ptr,           # token -> expert mapping
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert_id = tl.load(routing_ptr + pid_m)
    x = load_grouped_tokens(x_ptr, pid_m, BLOCK_M, BLOCK_K)
    wq = load_quantized_expert_tile(wq_ptr, expert_id, pid_n, BLOCK_K, BLOCK_N)
    scales = tl.load(scale_ptr + expert_scale_offset(expert_id, pid_n))

    # On-the-fly dequantization.
    w = dequantize(wq, scales)

    # Compute-heavy core.
    acc = tl.dot(x, w)

    # Write back.
    store_tile(out_ptr, pid_m, pid_n, acc)
```

That is schematic, not copied from the repo, but it captures the kind of fused MoE path that the vLLM backend stack makes selectable and hardware-sensitive. ([vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/kernel/ "https://docs.vllm.ai/en/stable/api/vllm/config/kernel/"))

### Production-grade implementation details

The public Qwen3-Omni stage config is unusually revealing. It encodes the systems intent directly: Thinker and Talker are `worker_type: ar`; Code2Wav is `worker_type: generation`; the first two use `OmniARScheduler`; the last uses `OmniGenerationScheduler`; Talker consumes engine input from stage 0 through the `thinker2talker` processor; Code2Wav consumes stage 1 through `talker2code2wav`; and final outputs are registered separately for text and audio. ([GitHub](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml "https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml"))

```yaml
# Adapted directly from the public qwen3_omni_moe.yaml example.
async_chunk: false
stage_args:
  - stage_id: 0
    stage_type: llm
    runtime:
      devices: "0"
    engine_args:
      model_stage: thinker
      worker_type: ar
      scheduler_cls: vllm_omni.core.sched.omni_ar_scheduler.OmniARScheduler
      gpu_memory_utilization: 0.9
      engine_output_type: latent
      max_num_batched_tokens: 32768
      final_output: true
      final_output_type: text

  - stage_id: 1
    stage_type: llm
    runtime:
      devices: "1"
    engine_args:
      model_stage: talker
      worker_type: ar
      scheduler_cls: vllm_omni.core.sched.omni_ar_scheduler.OmniARScheduler
      gpu_memory_utilization: 0.6
      engine_output_type: latent
      engine_input_source: [0]
      custom_process_input_func: vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker
      max_num_batched_tokens: 32768

  - stage_id: 2
    stage_type: llm
    runtime:
      devices: "1"
    engine_args:
      model_stage: code2wav
      worker_type: generation
      scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
      engine_input_source: [1]
      custom_process_input_func: vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav
      gpu_memory_utilization: 0.1
      engine_output_type: audio
      final_output: true
      final_output_type: audio
      max_num_batched_tokens: 1000000
```

This one YAML is a compact systems paper. It says: stage types differ, schedulers differ, memory budgets differ, boundaries are explicit, and final outputs are per-stage, not monolithic. ([GitHub](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml "https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml"))

At the API layer, vLLM-Omni is intentionally boring in the best possible way. The same `vllm serve <model> --omni` interface handles multi-stage LLM-style models such as Qwen2.5-Omni and diffusion models such as Qwen-Image. The server auto-routes LLM-style requests to `/v1/chat/completions` and diffusion requests to `/v1/images/generations`. That single frontend is important for production adoption: users do not want one serving stack for speech and another for images if the underlying stage runtimes can already share deployment infrastructure. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/ "https://docs.vllm.ai/projects/vllm-omni/en/stable/api/vllm_omni/entrypoints/cli/serve/"))

```bash
# Multi-stage omni LLM.
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

# Diffusion image generation.
vllm serve Qwen/Qwen-Image --omni --port 8000
```

```python
from openai import OpenAI
import base64

# Qwen3-Omni via chat completions.
client = OpenAI(base_url="http://localhost:8091/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    messages=[{"role": "user", "content": "Describe this image and answer aloud."}],
    modalities=["text", "audio"],
    extra_body={"speaker": "chelsie"},
)

# Qwen-Image via images API.
img_client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
img = img_client.images.generate(
    model="Qwen/Qwen-Image",
    prompt="a technical cutaway diagram of a data center GPU node",
    n=1,
    size="1024x1024",
    response_format="b64_json",
)
png_bytes = base64.b64decode(img.data[0].b64_json)
```

Those exact usage patterns are documented in the public Qwen3-Omni and image-generation examples, including modality control and speaker selection. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))

Profiling is equally production-minded. vLLM-Omni documents `nsys profile` workflows, CUDA profiler integration via `profiler_config={"profiler":"cuda"}`, and online serving endpoints such as `/start_profile` and `/stop_profile`. That matters because stage overlap is not something to guess about; it is something to measure. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/contributing/profiling/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/contributing/profiling/"))

> **Figure idea 7 — Nsight Systems before and after disaggregation.** Render a dark-theme Nsight Systems-style timeline screenshot. Top half labeled “baseline”: CPU orchestration row, then GPU stream rows with large serialized bars for Thinker, Talker, and vocoder, with obvious idle gaps. Bottom half labeled “vLLM-Omni”: overlapping stage bars, thin shared-memory copy slivers, smaller CPU orchestration gaps, and labels like “chunked prefill,” “stage handoff,” “CUDA graph,” “ring attention.” Use realistic profiler colors and NVTX-style annotations.  
> _Caption:_ The visible speedup is not one shorter kernel; it is less idle time, better overlap, and lower transport tax on the critical path. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/contributing/profiling/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/contributing/profiling/"))

On deployment, the design scales from a single local server to multi-node graphs. Single-node transport uses inline queues and shared memory. Cross-node disaggregation uses Ray and can use Mooncake connectors with RDMA/TCP paths. The docs also expose a Helm chart in the online serving surface, which is a subtle but important sign that the project expects Kubernetes-style deployment rather than only research-script usage. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

## Rigorous Benchmarks & Trade-off Analysis

### Hardware, models, and workloads

The published vLLM-Omni evaluation uses a server with two 80 GB accelerator devices, 24 CPU cores, 192 GB system RAM, and vLLM 0.12.0. The benchmarked models span Qwen3-Omni, Qwen2.5-Omni, BAGEL, MiMo-Audio, and diffusion/image-video models including Qwen-Image, Qwen-Image-Edit, and Wan2.2. The public Qwen3-Omni stage config is additionally documented as verified on 2×H100-80G GPUs. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

That mix is important because it avoids the trap of benchmarking only one architecture. Qwen3-Omni is a multi-stage AR-heavy omni model. Qwen2.5-Omni is an earlier Thinker–Talker design with a diffusion-style speech tail. BAGEL exercises multimodal generation. Qwen-Image and Wan2.2 exercise diffusion/video. MiMo-Audio stresses audio generation with graph compilation. The evaluation is therefore about the _serving abstraction_, not one lucky model. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

### Main results

The headline number is the one that deserved the attention it got: on Qwen3-Omni, vLLM-Omni reports up to 90.7% RTF reduction and 91.4% JCT reduction relative to its baseline. Thinker throughput rises by 12.97× and Talker throughput by 7.98×. On Qwen2.5-Omni, the reported improvements are 61.4% RTF reduction and 61.6% JCT reduction. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

The supporting numbers explain why. For the Qwen3-Omni workload shown in the paper, average input length was 841.6 tokens including video inputs, average output text length was 150.9 tokens, and average output audio length was 545.4 audio tokens. That immediately hints at the critical path: the audio branch is both longer and more specialized, so Talker dominates latency unless the system can batch and overlap it properly. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

The gains are not confined to speech. On BAGEL, the paper reports text-to-image JCT dropping from 23.12 s to 9.64 s and image-to-image from 41.39 s to 11.12 s. On MiMo-Audio, enabling graph compilation reduces RTF from 1.39 to 0.12. On diffusion tasks, the dedicated diffusion engine reports a 1.26× overall speedup over Diffusers. These are very different workloads, which is exactly why the common denominator—stage-aware execution—is the interesting result. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

### What the numbers mean

The Qwen3-Omni result is not “Talker became 8× faster and therefore JCT became 91% lower.” The larger story is that the system shrank queueing and idle time across the entire graph. Stage-local batching increased service rates; stage-local placement reduced interference; connector overhead stayed small enough to preserve overlap; and text/audio outputs were allowed to complete on their own timelines. That is why JCT improves so dramatically even when some transport overhead is added. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

The result also shows why PD-style intuition from text-only serving is too narrow. Upstream vLLM documents that disaggregated prefill helps TTFT and tail ITL but does not improve throughput by itself. vLLM-Omni’s stage disaggregation is a different phenomenon because the underlying stages have distinct scaling properties. Separating memory-heavy Thinker work from compute-heavy Talker work and one-shot generation work can improve both queue behavior and steady-state service. ([vLLM](https://docs.vllm.ai/en/latest/features/disagg_prefill/ "https://docs.vllm.ai/en/latest/features/disagg_prefill/"))

### Trade-off curves: what is likely being optimized

The public numbers and configs imply a familiar but important shape: disaggregate too little and stages interfere; disaggregate too much and connector overhead plus queue fragmentation start to dominate. The public connector measurements prove boundaries are not free, and the Qwen3 public config stops at three stages rather than splitting every subcomponent into its own service. So the right granularity is not maximal decomposition; it is _resource-aware decomposition_. This is an inference from the published latency numbers and stage configs, not a direct quoted claim, but it fits both the data and the design. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

The same principle applies to batch size. Bigger batches usually help compute-bound GEMM-heavy stages until they hurt latency or memory. But the optimal batch for Talker is not necessarily the optimal batch for Code2Wav, and neither is the optimal batch for a diffusion stage. A graph runtime that forces one global batch policy inevitably leaves throughput on the table.

### Head-to-head baselines

The baselines in the vLLM-Omni paper are not straw men. For Qwen-Omni-style models, the paper compares against Hugging Face Transformers-based serving. For diffusion models, it compares against Diffusers-based serving. The entire point is that best-in-class point solutions still fall short when the model requires heterogeneous graph execution. That is the central empirical argument for rebuilding the serving framework rather than patching a text engine. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

> **Figure idea 8 — Benchmark summary panel.** Render a publication-quality composite chart with three clean subfigures in one canvas: left, grouped bar chart for Qwen2.5-Omni and Qwen3-Omni showing JCT and RTF reductions; middle, a horizontal stacked latency breakdown where Talker dominates baseline and shrinks under stage disaggregation; right, a connector microbenchmark comparing shared memory vs Mooncake latency for two edges. Use neutral scientific styling and annotate exact numbers from the paper.  
> _Caption:_ The large JCT win is a graph-level effect: stage specialization, overlap, and low-cost handoff shift both queueing and compute on the critical path. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

## Lessons Learned & Fundamental Limitations

The most important lesson is that the winning abstraction in production is _not_ “multimodal model” and not even “LLM plus tools.” It is “typed execution graph.” Once that clicks, a lot of engineering choices become obvious. Hidden states should be legitimate outputs. Connectors should move arbitrary tensors, not only KV. Schedulers should be stage-local. GPU placement should follow stage bottlenecks. User-visible streaming should be keyed to stage completion, not whole-request completion. vLLM-Omni’s implementation repeatedly reflects this worldview. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

What actually works in production is surprisingly conservative. Coarse stage boundaries work. Shared-memory handoff on one node works. Explicit modality control works because it prunes the graph. API unification works because it hides backend heterogeneity from clients. Per-stage inheritance from an optimized text runtime works because it preserves performance where the semantics still match. None of this requires magical model-specific hacks; it requires refusing to pretend that all stages are the same. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))

What does _not_ work well is pretending one scheduling doctrine is universally right. TaiChi shows that even ordinary text-only prefill/decode serving needs a hybrid aggregation/disaggregation view depending on TTFT and TPOT SLOs. Cornserve goes further for any-to-any models by introducing a planner that can decide whether and how to disaggregate based on model and workload characteristics. The broader lesson is that “always split” and “always fuse” are both wrong. The real objective is SLO-aware graph placement. ([arXiv](https://arxiv.org/abs/2508.01989 "https://arxiv.org/abs/2508.01989"))

Can omni serving combine with speculative decoding, MTP, MoE, or million-token contexts? In principle, yes. Upstream vLLM already supports speculative decoding (including MTP), expert parallelism, FP8 KV cache, and FlexKV for distributed KV storage and multi-level cache management. But integrating those with an omni stage graph is not free: speculative branches need correctness across stage boundaries, expert parallel traffic compounds with connector traffic, and long-context multimodal inputs inflate both AR KV and encoder-side state. The promising direction is obvious; the systems debt is equally obvious. ([vLLM](https://docs.vllm.ai/en/latest/features/speculative_decoding/ "https://docs.vllm.ai/en/latest/features/speculative_decoding/"))

The hardest scalability wall remains heterogeneity itself. Long audio/video inputs explode effective context length. Multiple AR stages multiply KV memory. Diffusion stages add separate cache and sequence-parallel concerns. Cross-node transport adds cleanup, orchestration, and bandwidth costs. A text-only 1M-token story is already difficult; a _truly omni_ 1M-token story is a multi-cache, multi-stage, multi-SLO problem.

> **Figure idea 9 — Trade-off curve for disaggregation granularity.** Render a clean scientific line chart with x-axis “disaggregation granularity” from “monolithic” to “over-split,” and three y-axis curves on separate small panels: “JCT,” “throughput,” and “transport overhead.” Show a sweet spot in the middle. Overlay small icons marking where “shared memory” is fine and where “cross-node RDMA” becomes necessary. Include annotations like “interference-dominated” on the left and “connector-dominated” on the right.  
> _Caption:_ The optimum is usually not full monolith and not maximal decomposition, but a workload- and SLO-aware middle ground. This curve is conceptual, derived from the published design and microbenchmarks rather than directly copied from one paper figure. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

## Future Directions

The next frontier is not just “support more models.” It is _support more adaptive graph behavior_. Today’s systems largely rely on static stage boundaries chosen by human experts. The obvious next step is dynamic stage fusion: when load is light or transport is expensive, collapse boundaries; when queueing or interference dominates, split them. TaiChi already showed that even in the simpler prefill/decode case, hybrid aggregation-disaggregation beats rigid ideology. Cornserve adds planner-driven disaggregation for generic any-to-any graphs. vLLM-Omni feels like the runtime substrate on which an online planner could eventually sit. ([arXiv](https://arxiv.org/abs/2508.01989 "https://arxiv.org/abs/2508.01989"))

The second frontier is unified any-to-any kernels and memory layouts. Today, the system wins by composing strong per-stage kernels. Tomorrow, it may win by reducing the semantic impedance between stages: hidden-state layouts that are handoff-friendly, multimodal tensor contracts that avoid repacking, and graph-level compilation that spans stage boundaries instead of only accelerating individual runners. The MiMo-Audio result from vLLM-Omni—RTF falling from 1.39 to 0.12 with graph compilation—suggests the upside is real. ([arXiv](https://arxiv.org/html/2602.02204v1 "https://arxiv.org/html/2602.02204v1"))

The third frontier is scheduler intelligence. A learned or model-based scheduler could predict stage service times, transport costs, and likely activated paths from request metadata, then decide whether to batch, stream, defer, or re-place stages. In effect, omni serving wants the moral equivalent of a traffic control system for heterogeneous inference graphs.

The fourth frontier is ecosystem standardization. Right now, stage boundaries are still project-specific: custom input processors, payload conventions, and output routing rules. The open ecosystem would benefit from a common graph IR for any-to-any serving: stage types, payload schemas, cacheability annotations, output semantics, and SLO hints. That would let runtimes specialize _without_ each project inventing its own model-integration surface.

Finally, the models themselves are continuing to diversify. Official Qwen material from late March 2026 positions Qwen3.5-Omni as the latest fully omnimodal generation, with both Thinker and Talker adopting Hybrid-Attention MoE. The architectural message is clear: serving heterogeneity is not going away. The runtime must become more graph-native, not less. ([Qwen](https://qwen.ai/blog?id=qwen3.5-omni "https://qwen.ai/blog?id=qwen3.5-omni"))

> **Figure idea 10 — The next-generation omni serving stack.** Render a futuristic but technically grounded architecture diagram. Bottom layer: heterogeneous GPUs and interconnects. Middle layer: adaptive runtime with “dynamic stage fusion,” “AI scheduler,” “typed connector,” “unified cache manager,” and “graph compiler.” Top layer: mixed workloads—voice assistant, image generation, video understanding, TTS, agentic multimodal interaction. Use a clean research-poster aesthetic, not sci-fi art.  
> _Caption:_ The likely end state is a graph-native serving stack where planning, transport, caching, and kernel selection are all conditioned on activated modality paths and SLOs. ([arXiv](https://arxiv.org/abs/2508.01989 "https://arxiv.org/abs/2508.01989"))

## Appendix

### Pseudocode for stage graph execution and inter-stage connector

A more explicit connector-centric sketch is below.

```python
class Connector:
    def __init__(self, mode: str):
        self.mode = mode  # "inline", "shm", "ray", "mooncake"

    def put(self, key, tensor_dict):
        meta = serialize_metadata(tensor_dict)
        if small_payload(meta):
            send_inline(key, meta)
            return
        if self.mode == "shm":
            write_shared_memory(key, tensor_dict)
        elif self.mode == "ray":
            ray_object_put(key, tensor_dict)
        elif self.mode == "mooncake":
            rdma_put(key, tensor_dict)
        else:
            raise ValueError(self.mode)

    def get(self, key):
        if exists_inline(key):
            return recv_inline(key)
        if self.mode == "shm":
            return read_shared_memory(key)
        elif self.mode == "ray":
            return ray_object_get(key)
        elif self.mode == "mooncake":
            return rdma_get(key)
        else:
            raise ValueError(self.mode)


def execute_stage_graph(graph, request):
    ready = ["thinker"]
    state = {"request": request}

    while ready:
        stage = ready.pop(0)

        stage_input = build_stage_input(graph, stage, state)
        batch = schedulers[stage].schedule(stage_input)
        output = runners[stage].execute(batch)

        state[stage] = output

        if graph.is_final_output(stage):
            stream_to_client(stage, output)

        for edge in graph.out_edges(stage):
            routed = edge.transform(output)
            connectors[edge.name].put((request.id, edge.dst), routed)
            ready.append(edge.dst)

    return collect_final_outputs(state)
```

This pseudocode matches the public design principles: per-stage schedulers, typed transforms at graph boundaries, and stage-local final-output emission rather than one monolithic “done” event. ([arXiv](https://arxiv.org/abs/2602.02204 "https://arxiv.org/abs/2602.02204"))

### Reproducibility notes

A minimal reproduction that teaches the right lessons is surprisingly small. Serve one Qwen3-Omni model with `--omni`, run one text-only request and one text+audio request, and compare stage activity. Then serve Qwen-Image through the same CLI and observe that the API surface stays stable while the backend shifts to the diffusion engine. Finally, profile with `nsys` or the built-in profiler endpoints and inspect where overlap appears or disappears. The public docs include exact examples for Qwen3-Omni online serving, image generation, modality control, speaker selection, and profiling. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))

### Full reference list

1. **vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models** (arXiv:2602.02204) and the official `vllm-project/vllm-omni` repository. This is the central systems paper and codebase for stage-graph any-to-any serving. ([arXiv](https://arxiv.org/abs/2602.02204 "https://arxiv.org/abs/2602.02204"))
    
2. **Efficient Memory Management for Large Language Model Serving with PagedAttention**. The original vLLM memory-management idea and still the clearest text-only baseline abstraction. ([arXiv](https://arxiv.org/abs/2309.06180 "https://arxiv.org/abs/2309.06180"))
    
3. **ORCA**. Iteration-level scheduling and selective batching for text generation, the historical precursor to continuous batching. ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu "https://www.usenix.org/conference/osdi22/presentation/yu"))
    
4. **SGLang: Efficient Execution of Structured Language Model Programs**. RadixAttention and structured-program execution for LLMs and multimodal models. ([arXiv](https://arxiv.org/abs/2312.07104 "https://arxiv.org/abs/2312.07104"))
    
5. **Qwen2.5-Omni Technical Report** (arXiv:2503.20215). Thinker–Talker, block-wise multimodal streaming, TMRoPE, sliding-window DiT. ([arXiv](https://arxiv.org/abs/2503.20215 "https://arxiv.org/abs/2503.20215"))
    
6. **Qwen3-Omni Technical Report** (arXiv:2509.17765) and the official `QwenLM/Qwen3-Omni` repository. Thinker–Talker MoE, multi-codebook speech codecs, causal ConvNet code2wav. ([arXiv](https://arxiv.org/abs/2509.17765 "https://arxiv.org/abs/2509.17765"))
    
7. **Qwen-Image Technical Report** (arXiv:2508.02324) and official model resources. 20B MMDiT, complex text rendering, precise editing. ([arXiv](https://arxiv.org/abs/2508.02324 "https://arxiv.org/abs/2508.02324"))
    
8. **Fish Audio S2 Technical Report** (arXiv:2603.08823) and the official `fishaudio/fish-speech` ecosystem. Dual-AR TTS, streaming inference, low TTFA. ([arXiv](https://arxiv.org/abs/2603.08823 "https://arxiv.org/abs/2603.08823"))
    
9. **Cornserve** (arXiv:2512.14098 / 2603.12118). Planner-driven any-to-any serving with component disaggregation and Kubernetes-native runtime. ([arXiv](https://arxiv.org/abs/2512.14098 "https://arxiv.org/abs/2512.14098"))
    
10. **TaiChi** (arXiv:2508.01989). A key result on aggregation vs disaggregation under different SLOs; highly relevant as the two-stage precursor to omni graph scheduling. ([arXiv](https://arxiv.org/abs/2508.01989 "https://arxiv.org/abs/2508.01989"))
    
11. **vLLM stable/latest docs** for speculative decoding, expert parallelism, FP8 KV cache, FlexKV, disaggregated prefill, Mooncake connector, and kernel backends. ([vLLM](https://docs.vllm.ai/en/latest/features/speculative_decoding/ "https://docs.vllm.ai/en/latest/features/speculative_decoding/"))
    
12. **vLLM-Omni docs** for Qwen3-Omni serving, image generation API, AR/generation modules, profiling, and supported model integrations. ([vLLM](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/ "https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/"))
    

## Final Artifact

The most educational artifact bundle would pair `vllm-project/vllm-omni` with upstream `vllm-project/vllm`, plus model repos such as `QwenLM/Qwen3-Omni`, `QwenLM/Qwen-Image`, and `fishaudio/fish-speech`. The accompanying notebook should do only three things: run one Qwen3-Omni request in text-only mode, run the same request in text+audio mode, run one Qwen-Image generation, then visualize stage times, queue time, and connector overhead. That combination is simple enough to go viral and deep enough to teach the real idea: omni inference is not one more decoder trick; it is a graph-systems problem with real production consequences. ([GitHub](https://github.com/vllm-project/vllm-omni "https://github.com/vllm-project/vllm-omni"))