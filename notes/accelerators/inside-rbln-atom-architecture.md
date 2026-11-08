# Inside Rebellions ATOM™ NPU Architecture

## What are NPUs?

First of all, what are NPUs?

NPUs, or Neural Processing Units are microprocessors engineered to accelerate deep learning. 

Note that there is no one architecture of NPUs -- It is very blurry because of the different architectures, the first target consumers (datacenters, consumer device, edge device etc), and marketing terms (Groq LPUs or Google TPUs can be seen as NPU in general term but we usually separate them due to different architecture and because the company marketed that name). The biggest reason is because there is no well-established standard for NPUs unlike GPUs. NPUs are still an actively researching hardware branch with various architectures and system tradeoffs.

While NPUs vary a lot among companies and chips, we will first review some fundamental philosophies and design choices shared among NPUs.



### GPUs vs NPUs

Ultimately, every architecture comes with tradeoff. While GPUs are the most demanded (and will be the most demanding) hardware for AI workloads, even they come with tradeoff. While GPUs are great at all workloads: training/fine-tuning, inference, non-AI computer graphics, etc., due to its support for general tasks, there exists inefficiencies.

For example, TODO: add example

Rebellion's ATOM NPUs (and other NPUs) tries to beat this inefficiency in certain scenarios of AI workloads by making it more narrow but better at that. ATOM NPU is specifically designed as a Hierarchical Memory Subsystem specialized for AI inference workload. The core objective is to maximize the utilization of on-chip SRAM to minimize off-chip GDDR6 access, simultaneously achieving high bandwidth, low latency, and high parallelism.


Will GPUs die? That is probably not true. While no one knows how it will play out in the future, I think NVIDIA moat will not end easily, and NVIDIA seems to be the company that will get the largest pie of AI for upcoming years. 

Then why do we 

## Rebellions ATOM™ NPU Memory Architecture

### Architecture Overview

The ATOM™ chip is the first generation datacenter chip from Rebellions which works well on small ~ medium size language and vision models. ATOM chip is a multi-core NPU configured as a single SoC(System-on-Chip):

- **Neural Engines:** 8 engines in total
- **Cluster Configuration:** 2 clusters (4 Neural Engines per cluster)
    - Each cluster features a local Network-on-Chip (NoC) and an L1 Cache.

- **Command Processor:** Responsible for overall job orchestration and global synchronization.
- **Total On-Chip SRAM:** 64 MB
- **Off-Chip Memory:** 16 GB GDDR6 (256 GB/s bandwidth at the card level)
- **NoC:** Connects all on-SoC components (Neural Engines, SRAM hierarchy, Command Processor, and GDDR6 controllers) with high bandwidth and low latency.
- **Form Factor:** Operates as a single chip on platforms like the RBLN-CA12 card (the ATOM-Max card consists of 4 chips + a PCIe controller).
    

Through **Rebellions Scalable Design (RSD)**, this structure seamlessly scales to multi-chip, multi-card, and rack-scale deployments.

### 2. Hierarchical Memory Subsystem

The ATOM memory hierarchy is structured as **L0 → L1 → L2 → Off-chip GDDR6**, with each layer serving a distinct role and bandwidth profile.

#### L0: Local Scratch Pad SRAM (Dedicated per Neural Engine)

- **Capacity:** 4 MB per Neural Engine (8 Engines × 4 MB = 32 MB total)
    
- **Bandwidth:** Up to 8 TB/s (during interim data access)
    
- **Location:** Tightly coupled inside each Neural Engine.
    
- **Key Features:**
    
    - The fastest and most energy-efficient memory tier.
        
    - Stores interim data, activations, partial weights, and tile-unit computation data.
        
    - Dramatically reduces off-chip accesses to minimize power consumption and latency.
        
    - Directly connected to the Compute Units (heterogeneous SIMD/MIMD) to achieve high utilization.
        
    - Includes a built-in **Task Manager** to resolve local dependencies at the hardware level.
        

#### L1: Neural Cache (Cluster Level)

- A local L1 Cache resides within each cluster (comprising 4 Neural Engines).
    
- Positioned in close proximity to the Neural Engines to facilitate rapid data sharing and reuse.
    
- While the exact capacity is not explicitly specified in public documentation, it manages intra-cluster parallelism and acts as a bridge between L0 and L2.
    
- Works in tandem with the local NoC to optimize intra-cluster communication.
    

#### L2: Global/Shared SRAM (Shared Across All Engines)

- **Capacity:** 32 MB (shared by all Neural Engines)
    
- **Key Features:**
    
    - Implements **multi-level interleaving** to maximize parallelism, optimize bandwidth, and minimize latency.
        
    - Stores data shared across multiple engines, such as input tensors, intermediate tensors, shared weights, and KV cache blocks.
        
    - Connects clusters (the 4-engine groups) to the Task DMA (TDMA) via the **L2 Sync Bus**.
        
    - Combines with the L0 Scratch Pad to constitute the total **64 MB of on-chip SRAM**.
        

#### Off-chip: GDDR6 DRAM

- **Capacity:** 16 GB (per single chip)
    
- **Bandwidth:** 256 GB/s
    
- **Role:** Stores data that does not fit on-chip, including full model weights, large activations, long-sequence KV caches, and PagedAttention blocks.
    
- **Design Choice:** GDDR6 was selected over HBM for its lower power consumption and sufficient bandwidth, making it highly suitable for inference workloads.
    
- **Access Paths:**
    
    - _Neural DMA:_ GDDR6 ↔ Individual Neural Engine L0 Scratch Pad
        
    - _Task DMA:_ GDDR6 ↔ L2 Shared Memory
        

### 3. Data Movement and Synchronization Mechanisms

#### DMA Engines

- **Neural DMA:** Transfers program binaries, input tensors, kernel weights, etc., between the device GDDR6 DRAM and the Neural Engine Scratch Pad (L0).
    
- **Task DMA (TDMA):** Transfers input/intermediate tensors and shared data between the device DRAM and the L2 Shared Memory.
    
- **External HDMA:** Manages data transfers between Host DRAM and Device DRAM.
    
- **Device HDMA (under RSD environments):** Synchronizes DRAM/Shared Memory across multiple devices.
    

#### Multi-level Synchronization

- **Task Manager (Built into each Neural Engine):** Handles local synchronization at the hardware level, significantly offloading the Command Processor and maximizing parallel execution.
    
- **Sync Bus:**
    
    - _L1 Sync Bus:_ For communication between Neural Engines.
        
    - _L2 Sync Bus:_ Connects clusters (4-engine groups) to the TDMA.
        
    - _Higher-level Sync Buses (L3/L4):_ Connects TDMA/HDMA to the Command Processor.
        
- **Command Processor:** Manages global job scheduling, dependency tracking, and supports multi-instance execution (up to 16 instances).
    

#### Network-on-Chip (NoC)

A high-bandwidth fabric spanning the entire SoC that streamlines data movement between all memory layers and compute units.

### 4. Memory Optimization in LLM Serving

Rebellions has redesigned core kernels to perfectly align with this hierarchical structure:

- **FlashAttention:** A tile-based kernel optimized specifically for the 4 MB L0 Scratch Pad size.
    
- **PagedAttention:** Manages the KV cache in logical blocks, ensuring efficient data movement between L2 Shared Memory and GDDR6.
    
- **Sliding Window Attention:** Integrated to fit the NPU's memory hierarchy and compute model.
    
- These mechanisms are delivered as a unified runtime via the **vLLM RBLN plugin**.
    
- For massive models (70B parameters and larger), the model is partitioned and executed across multiple ATOM chips/cards using **RSD**.
    

### 5. Specifications Summary (Per Single ATOM Chip)

|Memory Tier|Capacity|Bandwidth|Notes|
|---|---|---|---|
|**L0 Scratch Pad**|4 MB × 8|Up to 8 TB/s|Dedicated per Neural Engine|
|**L1 Neural Cache**|-|-|Local cache per cluster|
|**L2 Shared SRAM**|32 MB|High Bandwidth (Interleaved)|Shared across all engines|
|**Total On-Chip SRAM**|**64 MB**|-|Sum of L0 + L2|
|**GDDR6 (Off-chip)**|16 GB|256 GB/s|Connected to Host via PCIe Gen5 x16 (64 GB/s)|


### Future Works

I am looking forward to REBEL, which is the second generation Rebellion is preparing -- which aims to have the same ability of NVIDIA Hopper H200 but more energy and cost efficient in inference workloads.

While I mostly covered about the memory architecture and data reuse in this note, I am also am looking forward to dive deeper into the compiler optimizations, since NPUs are much more compiler-driven than compiler.

While writing this note, I watched many technical keynotes and interviews from the core people. It was very inspiring and 고무적 to see what the team has done in just 6 years since established. I hope to and hopefully get access to NPUs for 
  

# Rebellions ATOM Memory Hierarchy and Data Reuse

## Executive summary

The highest-confidence public picture of Rebellions’ ATOM is a scratchpad-centric inference SoC with **eight Neural Engines**, **4 MB of local L0 scratchpad per engine**, an **L1 Neural Cache** whose public capacity is not disclosed, a **32 MB interleaved L2 shared SRAM**, and **16 GB of off-chip GDDR6** on the RBLN-CA12 card. The public white paper and SDK docs also show a **System NoC**, **Task DMA / Host DMA**, **Task Managers**, and a **Command Processor**, which together strongly suggest an architecture built around explicit compiler/runtime control of locality, DMA overlap, and dependency management rather than relying mainly on opaque hardware caching. 

What is especially useful for data-reuse analysis is that Rebellions’ own software documents are unusually explicit about the stack above the silicon. Public RBLN materials say the compiler performs **op fusion, splitting, grouping, tiling, bufferization, lifetime-based SRAM allocation, dependency analysis, and command scheduling**; the serving stack adds **tile-based FlashAttention in shared memory**, **KV-blocked PagedAttention with dynamic DMA/runtime address resolution**, **sliding-window KV rotation in place**, **automatic prefix caching**, **bucketing**, and **profiling with Perfetto traces**. That combination points to a design philosophy of **making reuse explicit in software and runtime scheduling**, with SRAM/SHM used as the primary lever for lowering DRAM energy and latency. 

Across the broader literature, ATOM’s public story lines up closely with the main patterns seen in efficient NPUs and accelerators: **software-managed on-chip memories**, **stationary or blocked dataflows**, **DMA/compute overlap**, **compressed or sparse-domain execution where metadata overhead is worth it**, and, for LLM serving, **IO-aware attention kernels plus explicit KV-cache management**. The main public gaps are at the low level: there is still no public register manual, no published L1 size/bandwidth, no public microbenchmark suite for ATOM memory paths, and no public low-level vendor slide deck focused specifically on ATOM’s memory system. 

## What the public record supports about ATOM

Public Rebellions material supports the memory stack below. The only parts that are numerically disclosed are **4 MB L0 scratchpad per Neural Engine**, **32 MB L2 shared SRAM**, **16 GB GDDR6**, and **256 GB/s GDDR6 bandwidth** on the RBLN-CA12 card. The docs and white paper clearly name an **L1 Neural Cache**, but I did **not** find a public capacity figure for it in the sources reviewed. 

코드 표시

The public ATOM white paper also shows why reuse matters so much on this chip. It explicitly says the 4 MB scratchpad inside each Neural Engine can access interim data at **up to 8 TB/s**, and it frames the design goal as minimizing reliance on off-chip memory to improve both **latency** and **energy efficiency**. The same white paper says the L2 shared SRAM uses **multiple levels of interleaving** to support bandwidth and parallelism, while the synchronization scheme uses Task Managers and multi-level sync buses so DMA and compute tasks can execute in parallel when dependencies allow. 

The software stack strengthens that interpretation. Rebellions says compile-time passes decide **tiling**, **required SRAM size**, **bufferization**, **SRAM allocation based on buffer lifetimes**, and **command scheduling** so compute and memory operations can be parallelized. In practice, later release notes show this is still an active optimization frontier: Rebellions has publicly documented ongoing work on **shared-memory grouping**, **scratchpad allocation**, **DMA scheduling**, **reduced redundant DRAM copies**, **reduced DRAM traffic for view-like ops**, and **reduced device DRAM usage** for bucketing and large models. 

## Official Rebellions resources

The table below prioritizes **Rebellions-authored primary material** and direct public documentation because those are the most trustworthy sources for ATOM-specific reuse behavior. Where a resource is public but not fully accessible, I note that explicitly. 

|Title|Type|Source|Date|Authors|Key findings|URL|
|---|---|---|---|---|---|---|
|ATOM Architecture: Finding the Sweet Spot for GenAI|White paper / architecture brief|Rebellions white paper.|Jul 2024|Rebellions|• Publicly disclosed ATOM hierarchy: 8 Neural Engines, 4 MB L0 scratchpad per engine, L1 Neural Cache, 32 MB interleaved L2 shared SRAM, 16 GB GDDR6, 256 GB/s on RBLN-CA12.<br>• Explicitly frames local scratchpad reuse as a latency and energy win by minimizing off-chip traffic; describes multi-level synchronization, Task Managers, TDMA/HDMA, and dense parallel execution.<br>Annotation: This is the single best public source for ATOM’s memory hierarchy and execution model. It is marketing-oriented, but the memory and synchronization diagrams are unusually useful.|[PDF](https://rebellions.ai/wp-content/uploads/2024/07/ATOMgenAI_white-paper.pdf)|
|RBLN NPU Architecture|Official documentation|RBLN SDK docs search result with architecture excerpt.|Undated public docs|Rebellions|• Concise ATOM summary: local scratchpad memory inside each Neural Engine, global shared scratchpad/shared memory, NoC, PCIe 5.0, and GDDR6.<br>• Confirms the disclosed sizes seen elsewhere: 4 MB local SRAM per engine, 32 MB global shared SRAM, 16 GB off-chip GDDR6.<br>Annotation: Useful as a compact documentation landing page. It is shorter than the white paper, but it cleanly corroborates the hierarchy.|[Doc](https://docs.rbln.ai/v0.8.3/software/profiler/architecture.html)|
|Understanding RBLN Compiler|White paper|Rebellions white paper.|Sep 2024|Rebellions|• Compiler passes directly target reuse and memory efficiency: graph optimization, op fusion, op splitting and grouping, op tiling, op scheduling, bufferization, lifetime-based memory allocation, dependency analysis, and command scheduling.<br>• Explicitly says AI inference memory allocation, SRAM use, and dependency management are handled at compile time, not left to dynamic runtime behavior.<br>Annotation: This is the key ATOM-adjacent source for understanding how reuse is actually extracted. If you want to reason about locality on ATOM, read this right after the architecture white paper.|[PDF](https://rebellions.ai/wp-content/uploads/2024/09/WhitePaper_Issue3_UnderstandingRBLNCompiler-3.pdf)|
|Rebellions’ Software Stack: Silent Support|White paper|Rebellions white paper.|Aug 2024|Rebellions|• Backend compiler techniques include partitioning, fusion, splitting, tiling, command-stream generation, program binaries, and serialized weights; runtime manages transfer between memory and Neural Engines.<br>• Also documents dynamic configuration and DVFS, plus multi-device partitioning intended to minimize inter-device communication overhead.<br>Annotation: Good for understanding where memory optimization responsibilities sit across compiler, runtime, driver, and firmware. It is also one of the few places tying dataflow/software choices to energy efficiency in public language.|[PDF](https://rebellions.ai/wp-content/uploads/2024/08/WhitePaper_Issue2_ATOM_SoftwareStack.pdf)|
|LLM Serving with NPU: Re-engineered, Built for Scale and Efficiency|White paper|Rebellions white paper.|Aug 24, 2025|Rebellions|• FlashAttention is described as a **tile-based kernel optimized for local SRAM**, with blockwise softmax and matrix multiplication executed entirely within shared memory; fused primitives cut DRAM↔SHM traffic.<br>• PagedAttention uses KV blocks, kernel-level memory management, dynamic DMA, runtime address resolution, and block-table compatibility; Sliding Window Attention stores only the active window and rotates KV entries in place; runtime adds dynamic batching, cache-aware scheduling, and memory compaction.<br>Annotation: This is the strongest official source on modern serving-time reuse in Rebellions’ stack. It connects ATOM-style memory hierarchy directly to LLM kernels instead of speaking only in generic architecture terms.|[PDF](https://rebellions.ai/wp-content/uploads/2026/03/Rebellions_Whitepaper_EN_v.08.pdf)|
|RBLN Release Notes|Rolling release notes|RBLN SDK docs.|2024–2026 rolling|Rebellions|• Repeatedly documents memory-focused optimizations: improved shared-memory grouping, shared-memory tiling, group caching, SHM flush logic that prevents redundant DRAM copies, reduced DRAM traffic for view-like ops, command-level DMA scheduling, scratchpad allocation, and reduced device DRAM usage for bucketing and graph breaks.<br>• Also records support for Flash Attention and Paged Attention and mentions improved Neural Engine Cluster utilization via improved tiling algorithms.<br>Annotation: This is the most concrete source for what Rebellions is actively tuning in shipped software. It is more operational than the white papers and therefore especially valuable.|[Doc](https://docs.rbln.ai/latest/supports/release_note.html)|
|Bucketing|Tutorial / implementation guide|RBLN SDK docs.|Undated public docs|Rebellions|• Compiles multiple input shapes into a unified model and runtime, allowing dynamic-shape support without reloading models.<br>• Explicitly warns that too many buckets increase compilation time and model size, making the flexibility/locality trade-off visible to users.<br>Annotation: This is not a memory paper, but it matters for real deployments because bucket design changes code size, memory pressure, and scheduling behavior.|[Doc](https://docs.rbln.ai/latest/software/api/python/tutorial/advanced/bucketing.html)|
|Attention Modes|Feature documentation|RBLN SDK docs.|Undated public docs|Rebellions|• Distinguishes naive attention from Flash Attention and says Flash Attention improves memory efficiency and throughput for long contexts.<br>• Exposes the controlling knobs: `rbln_attn_impl` and `rbln_kvcache_partition_len` at compile time.<br>Annotation: Useful as the public API-level bridge between hardware-aware attention design and deployment configuration. It shows what parts of attention behavior are meant to be compiler-decided rather than runtime-discovered.|[Doc](https://docs.rbln.ai/latest/software/model_serving/vllm_support/features/attention-modes.html)|
|Automatic Prefix Caching|Feature documentation|RBLN SDK docs.|Undated public docs|Rebellions|• Reuses KV cache from prior requests when the prefix overlaps, skipping redundant prefill work.<br>• Exposes `prefix_block_size` and ties cache-hit granularity to the compile-time `prefill_chunk_size`.<br>Annotation: This is the clearest official evidence for **temporal reuse across requests**, not just within a single kernel. It is important for production-serving efficiency, especially in RAG and repeated-prompt workloads.|[Doc](https://docs.rbln.ai/latest/software/model_serving/vllm_support/features/prefix-caching.html)|
|RBLN Profiler and Perfetto Analysis|Tooling documentation|RBLN SDK docs.|Undated public docs|Rebellions|• Profiler status reports include **memory allocation status** and compiler/tracing passes; output can be rendered in Perfetto.<br>• Perfetto analysis shows fused commands, command generation, and even pitfalls when reused layer names obscure trace interpretation.<br>Annotation: Best public tool path for studying where ATOM time is going once a model is compiled. It is indispensable if you want to validate reuse assumptions against real executions.|[Profiling](https://docs.rbln.ai/latest/software/profiler/profiling.html) · [Perfetto](https://docs.rbln.ai/latest/software/profiler/perfetto/analysis.html)|
|[ISSCC] ATOMUS: A 5nm 32 TFLOPS / 128 TOPS ML SoC for Latency Critical Applications|Publication page / conference paper|Rebellions publication landing page, IEEE Xplore metadata, and secondary public metadata for authors.|Nov 2023 landing page / Feb 2024 conference|Chang-Hyo Yu et al.|• Official provenance for the ISSCC paper behind ATOM/ATOMUS; public metadata confirms the title, conference venue, and DOI.<br>• Full technical text was not publicly accessible in the reviewed sources; use it mainly as the canonical citation trail rather than as a complete public technical reference.<br>Annotation: Important bibliographically, but less informative than Rebellions’ white papers unless you have IEEE access.|[Rebellions page](https://rebellions.ai/2024-ieee-international-solid-statecircuits-conferenceisscc/) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10454509)|

In the public materials reviewed, I **did not find** a public register-level ATOM programming manual, a standalone low-level hardware datasheet more detailed than the white-paper spec table, or a public memory-hierarchy slide deck comparable to a Hot Chips tutorial. The ISSCC paper is publicly indexed, but the full text appears to require IEEE access. 

## Academic and original technical papers

This section focuses on original papers that explain the design space ATOM appears to inhabit: scratchpad-heavy accelerators, explicit dataflows, compressed/sparse execution, and IO-aware LLM kernels. These are the most relevant references if you want to infer what Rebellions’ compiler and runtime are likely doing under the hood. 

|Title|Type|Source|Date|Authors|Key findings|URL|
|---|---|---|---|---|---|---|
|Efficient Processing of Deep Neural Networks: A Tutorial and Survey|Survey paper|arXiv metadata/abstract.|2017|Vivienne Sze, Yu-Hsin Chen, Tien-Ju Yang, Joel Emer|• Comprehensive taxonomy of hardware, dataflows, memory costs, benchmarking, and hardware/algorithm co-design for efficient DNN processing.<br>• Good conceptual frame for weight-stationary, activation reuse, partial-sum handling, and why memory movement usually dominates energy.<br>Annotation: This is still the best single survey to read before reading any vendor paper. It gives you the vocabulary needed to interpret ATOM’s scratchpad/compiler-centric choices.|[Abs](https://arxiv.org/abs/1703.09039)|
|Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks|Conference paper|MIT metadata plus abstract snippets from ACM search.|2016|Yu-Hsin Chen, Joel Emer, Vivienne Sze|• Introduces **row-stationary (RS)** dataflow, explicitly designed to exploit reuse of weights, activations, and partial sums while minimizing movement energy.<br>• One of the clearest original demonstrations that the “best” reuse policy is not purely weight-, input-, or output-stationary, but workload dependent.<br>Annotation: Foundational for understanding spatial accelerator reuse. If you want a conceptual baseline for ATOM-style local SRAM use, start here.|[MIT entry](https://dspace.mit.edu/entities/publication/f6342515-2b7d-411c-a8ad-a9edb23dd394)|
|Eyeriss v2: A Flexible Accelerator for Emerging Deep Neural Networks on Mobile Devices|Journal paper|arXiv metadata/abstract and MIT-hosted PDF.|2018|Yu-Hsin Chen, Tien-Ju Yang, Joel Emer, Vivienne Sze|• Adds a **hierarchical mesh** NoC to adapt to differing reuse and bandwidth needs across tensor types and layer shapes; supports **compressed-domain sparsity** for both weights and activations.<br>• Reports substantial gains on sparse MobileNet and introduces **Eyexam**, a method for analyzing the performance limiters of DNN processors.<br>Annotation: Particularly relevant to ATOM because it connects flexible on-chip transport to reuse efficiency instead of treating memory hierarchy as static.|[PDF](https://eems.mit.edu/wp-content/uploads/2019/04/2019_jetcas_eyerissv2.pdf)|
|Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows: A Data-Centric Approach Using MAESTRO|Academic paper / analysis tool|arXiv metadata/abstract.|2018|Hyoukjun Kwon, Prasanth Chatarasi, Michael Pellauer, Angshuman Parashar, Vivek Sarkar, Tushar Krishna|• Formalizes dataflows with a compact directive language and analytically infers forms of spatio-temporal reuse and their cost.<br>• Demonstrates DSE over 480M designs, showing why mapping choice and memory hierarchy interact strongly with energy and performance.<br>Annotation: Extremely useful if you want to reason rigorously about what “reuse” means in a compiler or accelerator. It is one of the best bridges between architecture papers and practical analysis.|[Abs](https://arxiv.org/abs/1805.02566)|
|Timeloop: A Systematic Approach to DNN Accelerator Evaluation|Tool / methodology paper|NVIDIA Research publication page.|2019|Angshuman Parashar, Priyanka Raina, Yakun Sophia Shao, Yu-Hsin Chen, Victor A. Ying, Anurag Mukkara, Rangharajan Venkatesan, Brucek Khailany, Steve Keckler, Joel Emer|• Evaluates accelerator topologies and mappings together, not architecture alone.<br>• Explicitly concludes that **dataflow and memory hierarchy co-design** are critical to energy efficiency, and that no single accelerator mapping is best for all workloads.<br>Annotation: Timeloop is a practical way to test whether your intuition about ATOM-like reuse is actually plausible. It is one of the standard tools for modern accelerator design-space exploration.|[PDF](https://accelergy.mit.edu/timeloop.pdf)|
|FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness|Academic paper|arXiv metadata/abstract.|2022|Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré|• Recasts attention as an **IO problem** and uses tiling to cut HBM↔SRAM reads/writes, with complexity that is optimal for a range of SRAM sizes.<br>• The key lesson is not just “attention fusion,” but “keep softmax and matmul within on-chip memory as long as possible.”<br>Annotation: This paper is directly relevant to Rebellions’ public LLM-serving white paper, which describes its FlashAttention in almost exactly this memory-locality language.|[Abs](https://arxiv.org/abs/2205.14135)|
|Efficient Memory Management for Large Language Model Serving with PagedAttention|Academic paper|arXiv metadata/abstract and PDF snippet.|2023|Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica|• Uses block-level KV-cache management inspired by virtual memory to achieve near-zero waste and flexible sharing of prefixes/KV blocks.<br>• Reports 2–4× throughput gains versus prior serving systems at similar latency, especially as sequence length and model size grow.<br>Annotation: This is the core paper behind vLLM’s memory model, and it maps very closely to Rebellions’ public PagedAttention description.|[Abs](https://arxiv.org/abs/2309.06180)|
|EIE: Efficient Inference Engine on Compressed Deep Neural Network|Academic paper|arXiv metadata/abstract and ar5iv text.|2016|Song Han, Xingyu Liu, Huizi Mao, Jing Pu, Ardavan Pedram, Mark A. Horowitz, William J. Dally|• Shows how **model compression can convert a DRAM problem into an SRAM problem**, letting large FC layers fit on-chip and cutting energy radically.<br>• Quantifies why this matters: moving from DRAM to SRAM dominates energy savings, while sparsity and weight sharing multiply the benefit.<br>Annotation: Still one of the clearest demonstrations that compression is valuable not only for storage but also for reuse and power.|[Abs](https://arxiv.org/abs/1602.01528)|
|SCNN: An Accelerator for Compressed-sparse Convolutional Neural Networks|Academic paper|arXiv metadata/abstract.|2017|Angshuman Parashar, Minsoo Rhu, Anurag Mukkara, Antonio Puglielli, Rangharajan Venkatesan, Brucek Khailany, Joel Emer, Stephen W. Keckler, William J. Dally|• Keeps sparse weights and activations compressed through much of the computation and reuses them efficiently in the multiplier array.<br>• Reports both performance and energy improvements over a comparable dense accelerator, emphasizing that bandwidth and storage pressure are first-class optimization targets.<br>Annotation: A strong original reference for sparsity-aware reuse. It is especially useful when evaluating whether ATOM-style serving could benefit from compressed-domain kernels.|[Abs](https://arxiv.org/abs/1708.04485)|
|ShiDianNao: Shifting Vision Processing Closer to the Sensor|Conference paper|EPFL-hosted PDF and search snippet.|2015|Zhe Du, Robert Fasthuber, Tianshi Chen, Paolo Ienne, Ling Li, Tao Luo, Xiao Feng, Yunji Chen, Olivier Temam|• Pushes SRAM and compute physically close to the sensor to avoid costly memory traffic to DRAM/host entirely for many vision tasks.<br>• Serves as an extreme but illuminating example of memory-near-compute design for energy reduction.<br>Annotation: Even though it is a vision accelerator, the paper is highly relevant because it makes the energy cost of data movement impossible to ignore.|[PDF](https://www.epfl.ch/labs/lap/wp-content/uploads/2018/05/DuJun15_ShiDianNaoShiftingVisionProcessingCloserToTheSensor_ISCA15.pdf)|
|AI and Memory Wall|Systems perspective paper|arXiv metadata/abstract.|2024|Amir Gholami, Zhewei Yao, Sehoon Kim, Coleman Hooper, Michael W. Mahoney, Kurt Keutzer|• Argues that for modern LLM serving, **memory bandwidth is increasingly the dominant bottleneck**, often more than peak FLOPS.<br>• Strong recent motivation for on-chip reuse, KV management, quantization/compression, and model/deployment redesign.<br>Annotation: Read this after the architectural papers. It explains why so many recent serving optimizations are really memory-system optimizations in disguise.|[Abs](https://arxiv.org/abs/2403.14123)|

## Comparative industry sources, tools, and patents

These sources are useful for placing ATOM next to other accelerator families. I prioritized **official vendor docs and original patents** where possible, because they best expose how different architectures think about SRAM, DMA, communication, and locality. 

|Title|Type|Source|Date|Authors|Key findings|URL|
|---|---|---|---|---|---|---|
|In-Datacenter Performance Analysis of a Tensor Processing Unit|Original architecture paper|arXiv full paper.|2017|Norman P. Jouppi et al.|• TPU v1 centers around a large matrix unit plus **28 MiB software-managed on-chip memory** and a deterministic execution model that avoids cache/OOO variability.<br>• The paper explicitly notes weight reuse across batched examples and shows why guaranteed latency plus on-chip memory can beat general-purpose architectures on inference efficiency.<br>Annotation: This is the canonical comparison point for “software-managed local memory versus cache-heavy general-purpose execution.”|[PDF](https://arxiv.org/pdf/1704.04760)|
|TPU architecture|Official documentation|Google Cloud docs.|Updated Jun 2026|Google Cloud|• Explains TPU matrix processing, HBM staging, MXU/vector/scalar split, and says no memory access is required during the actual systolic matrix multiplication once operands are loaded.<br>• Also documents newer TPU system concepts such as slices, pods, and SparseCore.<br>Annotation: Best current official high-level TPU architecture reference. Good for comparing ATOM’s scratchpad hierarchy with Google’s systolic/HBM framing.|[Doc](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)|
|NVIDIA Hopper Architecture In-Depth|Official architecture blog|NVIDIA technical blog.|Mar 2022|NVIDIA|• Introduces **Tensor Memory Accelerator (TMA)** for large multidimensional transfers between global memory and shared memory, plus asynchronous transaction barriers and distributed shared memory across clusters of SMs.<br>• The main reuse lesson is aggressive overlap of data movement with compute and lower address-generation overhead for tiled kernels.<br>Annotation: This is the clearest official NVIDIA source on modern DMA/streaming optimization for AI kernels. It is especially relevant when comparing FlashAttention-style kernels across vendors.|[Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)|
|IPU hardware overview|Official documentation|Graphcore docs.|Undated public docs|Graphcore|• Each Graphcore tile has local SRAM (“In-Processor Memory”); for GC200, Graphcore documents **624 KB per tile** and just under **900 MB total** across 1,472 tiles.<br>• Memory is tightly distributed with compute and communication happens through the exchange fabric rather than a large central cache hierarchy.<br>Annotation: Graphcore is one of the strongest public examples of a distributed-local-memory accelerator. It is useful as a conceptual foil to ATOM’s engine-plus-shared-SRAM design.|[Doc](https://docs.graphcore.ai/projects/ipu-programmers-guide/en/latest/about_ipu.html)|
|Memory and Performance Optimisation on the IPU|Official optimization guide|Graphcore docs.|Undated public docs|Graphcore|• Gives concrete actions for improving locality and throughput: prefetching, **overlapping I/O with compute using I/O tiles**, reducing transfer precision, and managing variable offloading.<br>• Excellent example of a vendor acknowledging that memory liveness and stream-copy overhead dominate real performance.<br>Annotation: A very practical comparative document. It shows what a mature scratchpad/distributed-memory software stack exposes to users.|[Doc](https://docs.graphcore.ai/projects/memory-performance-optimisation/en/latest/optimising-performance.html)|
|Gaudi Architecture|Official documentation|Intel Gaudi docs.|2026 docs|Habana Labs / Intel|• Documents a heterogeneous accelerator with Matrix Multiplication Engines and programmable Tensor Processor Cores; for Gaudi 2, Intel documents **96 GB HBM2e** plus **48 MB local SRAM** with enough bandwidth for MME, TPC, DMA, and RDMA NICs to run in parallel.<br>• Also highlights integrated on-chip RoCE/RDMA NICs, emphasizing communication and data movement as architectural features, not afterthoughts.<br>Annotation: A good comparison for ATOM because it combines local SRAM with large off-chip memory and strong DMA/network integration.|[Doc](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)|
|Neural inference at the frontier of energy, space, and time|Original research paper|Science abstract plus IBM blog summary.|2023|Dharmendra S. Modha et al.|• NorthPole’s headline idea is radical SRAM locality: public summaries emphasize that all memory is on-chip, not centralized and not off-chip, to avoid the von Neumann bottleneck.<br>• It is an extreme design point showing what happens when memory movement is treated as the primary enemy from the outset.<br>Annotation: Useful not because ATOM is identical to NorthPole, but because it bounds one end of the design spectrum: maximize on-chip memory and minimize external movement as much as possible.|[DOI](https://www.science.org/doi/10.1126/science.adh1174)|
|Neural network accelerator with parameters resident on chip|Patent|Google Patents metadata + abstract.|2020 publication|Olivier Temam, Harshit Khaitan, Ravi Narayanaswami, Dong Hyuk Woo|• Google patent on keeping a sufficient amount of parameters resident on-chip to hit latency/throughput targets, with separate memory banks for activations and parameters.<br>• Encapsulates a central accelerator principle: spend silicon on local parameter storage to avoid repeated parameter fetches from slower memory.<br>Annotation: One of the cleanest patent references for “SRAM-maximize to reduce movement” thinking.|[Patent](https://patents.google.com/patent/US20200005128A1/en)|
|Sparse convolutional neural network accelerator|Patent|Google Patents metadata + abstract.|2018 publication|William J. Dally, Angshuman Parashar, Joel Springer Emer, Stephen William Keckler, Larry Robert Dennison|• NVIDIA patent on sparse CNN acceleration using compressed weights/activations and skipping zero-operand multiplies.<br>• Closely mirrors the SCNN paper and is useful for following the industrialization of sparse-domain reuse strategies.<br>Annotation: Read this alongside SCNN if you care about how sparsity moves from paper idea to productizable architecture.|[Patent](https://patents.google.com/patent/US20180046900A1/en)|
|Efficient neural network accelerator dataflows|Patent|Google Patents metadata + abstract.|2022 publication|Yakun Shao, Rangharajan Venkatesan, Miaorong Wang, Daniel Smith, William James Dally, Joel Emer, Stephen W. Keckler, Brucek Khailany|• NVIDIA patent describing configurable weight, activation, and accumulation buffers, address generators, collectors, and buffer managers that support different stationary dataflows and temporal reuse patterns.<br>• Particularly valuable because it makes buffer-management logic and configurable reuse policy explicit.<br>Annotation: Strong patent reference if you want a hardware-centric view of how stationary dataflows are operationalized.|[Patent](https://patents.google.com/patent/US11270197B2/en)|
|System and method for memory compression for deep learning networks|Patent|Google Patents metadata + abstract.|2021 publication|Isak Edo Vivancos, Andreas Moshovos, Sayeh Sharifymoghaddam, Alberto Delmas Lascorz|• Frames compression as a **memory-hierarchy optimization** that can increase effective capacity and bandwidth while reducing latency and energy.<br>• Helps connect model/data compression to memory-system design rather than treating compression as purely an ML concern.<br>Annotation: Useful conceptual companion to EIE and sparse serving work. It is directly about compression inside the hierarchy, not only model size on disk.|[Patent](https://patents.google.com/patent/WO2021226720A1/en)|

## Synthesis and reading priorities

The common pattern across ATOM, TPU, Graphcore IPU, Gaudi, Hopper-era GPUs, Eyeriss, SCNN, EIE, and NorthPole is straightforward: **keep hot tensors on-chip as long as possible, move them in tiles or blocks, overlap memory movement with compute, and make reuse visible to the compiler/runtime**. The concrete means differ—systolic arrays with managed buffers, distributed tile SRAM, shared memory plus TMA, interleaved shared SRAM, or compressed sparse-domain formats—but the underlying objective is the same: reduce expensive off-chip accesses because those dominate both energy and latency. 

A useful way to summarize reuse strategies is the diagram below. The older CNN literature speaks in **stationary dataflows**; the newer LLM literature often speaks in **IO-aware tiling and KV-cache management**. Architecturally, they are closely related: both try to make the expensive memory level less visible by doing more useful work per byte moved. 

코드 표시

The trade-offs are also consistent across sources. More explicit SRAM management usually improves energy, but it shifts complexity into the compiler and runtime, and it can make dynamic shapes or irregular models harder to support cleanly. Sparsity and compression can reduce traffic dramatically, but only if the metadata, scheduling, and load-balancing overheads do not erase the gain. Scale-out techniques such as disaggregated prefill or integrated RDMA reduce per-device pressure, but they replace local-memory pressure with interconnect sensitivity. 

For ATOM specifically, the strongest public inference is that Rebellions is betting on a **compiler-managed, scratchpad-heavy hierarchy** and then layering modern serving features on top of it: FlashAttention tiling in SHM, dynamic DMA for PagedAttention, prefix caching, bucketed static compilation, and end-to-end traceability via RBLN Profiler. What remains unclear publicly is equally important: exact **L1 capacity/policy**, **NoC and DMA bandwidth figures**, how kernels are mapped across **L0/L1/L2** for different operator classes, and what the real bandwidth/latency ceilings are under microbenchmarking. 

The main limitations of this report are therefore not conceptual but evidentiary. Rebellions exposes enough to reconstruct the broad hierarchy and software strategy, but not enough to produce a cycle-level or bank-conflict-level model of ATOM’s memory system from public sources alone. The missing pieces are exactly the kinds of details normally found in public hardware tuning guides, Hot Chips decks, or low-level programming manuals, none of which I found publicly for ATOM in this search. 

Further reading priorities:

- **ATOM Architecture: Finding the Sweet Spot for GenAI** for the hardware picture.
- **Understanding RBLN Compiler** plus **RBLN Release Notes** for actual memory-allocation and tiling behavior.
- **LLM Serving with NPU** for the most ATOM-relevant modern reuse mechanisms.
- **Eyeriss** and **Eyeriss v2** for the best conceptual grounding in stationary reuse and flexible on-chip transport.
- **MAESTRO** and **Timeloop** if you want to model or reverse-engineer likely ATOM mappings.
- **FlashAttention**, **PagedAttention**, and **AI and Memory Wall** for the LLM-serving memory side.
- **TPU / Hopper / Graphcore IPU / Gaudi / NorthPole** references for comparative mental models of how different vendors trade area, programmability, and memory movement.

## Reference

https://rebellions.ai/atom-architecture-finding-the-sweet-spot-for-genai/
https://rebellions.ai/atom-max-boosted-performance-for-large-scale-inference/
https://arxiv.org/abs/1602.01528
https://rebellions.ai/understanding-rbln-compiler/
https://docs.rbln.ai/latest/software/profiler/architecture.html
