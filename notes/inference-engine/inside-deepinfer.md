# Inside DeepInfer: A Code Walkthrough of DeepSeek's Inference Engine

![[Pasted image 20261020210909.png]]

In this note, we'll dissect DeepInfer, DeepSeek's recently released opensource engine, at the code level to understand how DeepSeek's inference engine works. We will go from receiving requests and scheduling batches to executing its specialized attention, MoE, and speculative decoding pipelines.

### What is DeepInfer?

DeepInfer is a high-performance inference framework developed by DeepSeek for its large-scale production services. The open-source release provides the core **offline** inference engine, including a C++ scheduler, GPU memory manager, model runner, distributed execution, and optimized kernels. For the model, we'll focus on **DeepSeek-V4.1-Flash-1017**, the default checkpoint supported by this release.

Since we are trying to focus on the engine design itself, I assume you understand the overall design of DeepSeek V4.1 architecture. I will cover most parts of it but I won't go into the full details. If you're interested in DeepSeek-specific architecture and algorithm, you might find my notes on DeepSeek Series (including V4.1) helpful.

Rather than examining each optimization independently, we'll follow the lifecycle of an actual request and see how the components interact, just like we did in inside nano vllm and inside nano-vllm v1.

The note is divided into two parts. First, we'll examine the engine's architecture, core abstractions, and its GPU memory management. Then we'll trace the code from the entry point through scheduling, model execution, sampling, and final output processing. Also as always, we will use a minimal example throughout the way to really understand what is happening underneath the hood.

Source: [DeepInfer repository](https://github.com/deepseek-ai/DeepInfer). This walkthrough uses commit [`8b161497`](https://github.com/deepseek-ai/DeepInfer/tree/8b16149741a4935e1dec8cea27853f273b374c5b), dated October 20, 2026. 

## Part 1. Big Picture

## DeepInfer

At its core, an LLM inference engine has to solve a relatively simple problem: given a collection of prompts, execute the model efficiently and return generated tokens.

The challenge is that requests arrive with different sequence lengths, may require different amounts of generation, and compete for limited GPU memory and compute resources.

DeepInfer coordinates this work across CPUs, GPUs, and distributed processes.

The repository is organized roughly as follows:

```text
deepinfer/
├── entrypoints/
│   └── llm.py
├── engine/
│   ├── llm_engine.py
│   └── arg_utils.py
├── worker/
│   ├── worker.py
│   ├── model_runner.py
│   ├── cache_engine.py
│   └── cuda_graph_runner.py
└── model_executor/
    ├── models/
    │   ├── deepseek.py
    │   ├── decoder_layer.py
    │   ├── mtp/dflash.py
    │   └── v4_modules/
    │       ├── attn.py
    │       ├── index_attn.py
    │       ├── compress.py
    │       └── mlp.py
    └── layers/
        └── sampler.py

csrc/engine/
├── scheduler.hpp
├── sequence.hpp
├── block_manager.hpp
└── input_metadata/
    ├── prepare_tensor_input_base.cpp
    └── prepare_tensor_input_v4.cpp
```

An important thing to notice is the separation between the Python runtime and C++ scheduling code.

Python coordinates distributed execution, model loading, and GPU kernels while C++ maintains request state, schedules work, manages physical block ownership, and prepares much of the metadata used by the GPU.

## Engine Overview

The main components are:

- **LLM / LLMEngine**: The user-facing interface and main orchestrator. It accepts prompts, initializes the runtime, and coordinates inference steps.
- **Scheduler**: Decides which requests to execute, whether the next step is prefill or decode, and how many speculative tokens to verify.
- **BlockManager**: Allocates and releases physical KV blocks and per-sequence state slots.
- **Worker / ModelRunner**: Converts scheduled requests into GPU inputs and launches the model.
- **CacheEngine**: Allocates GPU memory and constructs the physical cache views used by individual attention layers.
- **Model / Sampler**: Executes DeepSeek-V4.1 and generates or verifies output tokens.

The overall execution path is:

```text
User prompts
    |
    v
LLM.generate()
    |
    v
LLMEngine.add_request()
    |
    v
C++ Scheduler
    |
    +-- Select requests
    +-- Allocate KV blocks and state slots
    +-- Decide prefill / decode
    +-- Build SequenceMetadata
    |
    v
Worker / ModelRunner
    |
    +-- Prepare InputMetadata
    +-- Execute main model
    +-- Sample / verify tokens
    |
    v
C++ Scheduler.process_outputs()
    |
    +-- Commit accepted tokens
    +-- Update sequence state
    +-- Release finished requests
    |
    v
Next step or final output
```

There is one additional complexity: DeepInfer can overlap CPU scheduling and postprocessing with GPU execution.

Consequently, the CPU's view of a sequence may temporarily lag behind the work already submitted to the GPU. We'll return to this when examining zero-overhead scheduling.

## Core Abstractions & Core Data Structures

### Config

The engine uses four major configuration objects:

```python
ModelConfig
CacheConfig
ParallelConfig
SchedulerConfig
```

These are created by `EngineArgs.create_engine_configs()`.

**`ModelConfig`** describes the model checkpoint, dtype, maximum sequence length, tokenizer, and model-specific configuration.

**`CacheConfig`** describes GPU memory utilization, logical block size, number of GPU blocks, and additional state-cache requirements.

**`ParallelConfig`** defines the distributed execution topology, including data parallelism, context parallelism, and expert parallelism.

**`SchedulerConfig`** defines batch limits, prefill scheduling, chunked prefill, and preemption behavior.

For instance, the example uses:

```python
max_num_batched_tokens = 32768
max_model_len = 32768
max_num_seqs = 4
gpu_memory_utilization = 0.85
```

The cache block size is derived from the model metadata rather than specified independently. The V4.1 path currently resolves it to **128 logical tokens per block**.

This is useful because different attention layers may have different physical cache requirements, even though the scheduler allocates logical blocks using the same token count.

Source: [`arg_utils.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/engine/arg_utils.py).

### Sequence

`Sequence` is the fundamental request-state object. Its authoritative implementation lives in C++.

A simplified version of the structure is:

```cpp
struct Sequence {
    SequenceRequest request;
    SequenceInput input;
    GenerationState generation;
    KvCacheState cache;
    MtpState mtp;
    StructuredOutputState structured_output;
    SequenceScheduleState schedule;
};
```

Each group holds a different part of the request lifecycle.

`SequenceInput` stores the prompt and generated token IDs. It can also store an additional compressed-token representation used by Engram.

`KvCacheState` stores cache ownership and progress:

```cpp
struct KvCacheState {
    int block_size;
    int previous_num_tokens;
    int num_tokens;

    std::vector<int> block_table;
    int state_id;
};
```

Here, `block_table` maps logical KV blocks to physical block IDs, while `state_id` identifies a separate per-sequence state allocation.

One subtle distinction is that **the number of committed tokens and the number of tokens processed by the model are not necessarily equal**.

During ordinary decoding, the latest sampled token may already be appended to the sequence but not yet processed into the KV cache.

With speculative decoding, the model may additionally process draft tokens that ultimately get rejected.

DeepInfer must track these different notions of progress carefully.

Another interesting structure is `MtpState`:

```cpp
struct MtpState {
    std::vector<int> accepted_tokens;
    std::vector<int> draft_tokens;
    std::vector<float> accept_rates;

    int info_slot;
    int process_cnt;
    int schedule_cnt;
};
```

This state supports speculative decoding. It stores proposed tokens, accepted tokens, estimated acceptance probabilities, and information needed to coordinate asynchronous execution.

For example:

```text
Committed sequence:
[101, 102, 103, 104, 105]

Draft proposal:
[201, 202, 203]
```

The draft tokens are not immediately appended as committed output. They remain speculative until the main model verifies them.

Source: [`sequence.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/csrc/engine/sequence.hpp).

### Scheduler Queues

The C++ scheduler maintains three main collections:

```cpp
std::deque<SequencePtr> waiting;
std::deque<std::tuple<SequencePtr, bool>> prompted;
std::vector<SequencePtr> running;
```

`waiting` contains requests that need prefill or recomputation.

`running` contains active decode requests.

`prompted` is an intermediate collection used for completed prompt handoff and certain forked-sequence paths.

In the normal engine, a request generally follows:

```text
WAITING
   |
   v
PREFILL
   |
   v
RUNNING
   |
   v
DECODE
   |
   v
FINISHED
```

If prefill is chunked, the request can return to `waiting` until its prompt has been fully processed.

Likewise, if a decode request is preempted and recomputation is allowed, its cache progress is reset and the request returns to the waiting queue.

### SequenceMetadata & InputMetadata

There are two separate levels of metadata.

**`SequenceMetadata`** describes one scheduled request.

It contains fields such as:

```cpp
int seqlen_q;
int seqlen_k;

const std::vector<int>& block_table;
int state_id;

bool is_prompt;
int last_output_token;
```

`seqlen_q` represents the number of query tokens scheduled for this request in the current forward pass.

`seqlen_k` represents the corresponding context extent, including previously processed and in-flight tokens.

These values are used to build the actual GPU batch.

**`InputMetadataV4`** describes the batch layout consumed by the model's GPU kernels.

It includes:

```python
input_ids
positions

cu_seqlens_q
cu_seqlens_k

block_tables
context_lens

slot_mapping_store_ca
slot_mapping_store_swa

kv_ca_index
kv_swa_index
```

Some fields are only used for prefill, others only for decode.

The distinction is important: `SequenceMetadata` describes the request, while `InputMetadataV4` describes how its tokens and cache addresses are represented for the upcoming GPU computation.

Unlike a standard attention model, V4.1 may have compressed KV, sparse indexer KV, and sliding-window KV. Therefore, one universal slot mapping is not sufficient.

Source: [`input_metadata.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/input_metadata/input_metadata.py).

## KV Cache in Practice

The cache architecture is worth examining separately because several abstractions are tied together.

At a high level, DeepInfer still uses paged KV allocation. But its physical storage is organized around the actual representations consumed by V4.1's attention layers.

### Step 1. Determine available GPU memory

During initialization, the engine profiles model execution to estimate its peak memory usage.

The available cache budget is approximately:

\[
M_{\mathrm{cache}}
=
M_{\mathrm{GPU}} \times u
-
M_{\mathrm{peak}}
-
M_{\mathrm{reserved\ state}}
\]

where \(u\) is `gpu_memory_utilization`.

The state reservation includes extra space for state-copy operations.

The remaining memory is divided by the calculated number of bytes per physical KV block.

### Step 2. Allocate the physical memory pools

DeepInfer allocates two major pools:

```python
gpu_blocks
gpu_states
```

The first is the paged cache pool. The second is a separate state pool used for sliding-window and compression history.

The underlying per-layer interface is:

```python
@dataclass
class KVCache:
    ica_cache: torch.Tensor | None = None
    ica_state: torch.Tensor | None = None

    ca_cache: torch.Tensor | None = None
    ca_state: torch.Tensor | None = None

    swa_cache: torch.Tensor | None = None
```

The components are:

- `ca_cache`: Main compressed attention KV.
- `ica_cache`: Indexer KV used to select sparse attention positions.
- `swa_cache`: Sliding-window attention history.
- `ca_state`: Intermediate state for producing compressed KV.
- `ica_state`: Intermediate indexer-compression state when required.

Not every layer needs all five fields.

The cache manager examines each layer's configuration and allocates only the relevant regions, accounting for cross-layer sharing.

The actual storage uses packed `uint8` buffers with tensor views for individual layers. For the supported formats, a stored main compressed-KV record occupies 528 bytes in MXFP8 or 288 bytes in the FP4 layout described by the source, including scale information.

### Step 3. Allocate blocks to requests

Suppose a request has 260 prompt tokens and the logical block size is 128.

The request needs three blocks:

```text
Logical block 0: tokens   0–127
Logical block 1: tokens 128–255
Logical block 2: tokens 256–259
```

The scheduler asks the `BlockManager` whether these blocks can be allocated.

If the free list returns physical blocks 7, 2, and 9:

```python
seq.block_table = [7, 2, 9]
```

Each entry maps a logical block index to the actual physical block.

DeepInfer reserves physical block ID 0 for dummy/padding use, so real block allocations start from ID 1.

### Step 4. Map compressed KV records into physical slots

Different layers can have different compression ratios.

For a layer with compression ratio \(r\), one logical block of 128 input tokens contains:

\[
B_c = \frac{128}{r}
\]

compressed-key positions.

The metadata preparation code calculates physical slots using:

```cpp
compressed_block_size = block_size / ratio;

slot =
    block_table[j / compressed_block_size]
    * compressed_block_size
    + j % compressed_block_size;
```

where `j` is a logical compressed-key index.

For example, consider a compression-ratio-2 layer with physical block 7.

```text
Logical block size:     128
Compression ratio:        2
Compressed block size:   64

Compressed index:         3
Physical block:           7

Physical compressed slot:
7 * 64 + 3 = 451
```

This slot refers to a compressed-key record, not an original token position.

For ratio 2, the compressor produces one completed record per group of two input tokens. A separate state buffer handles unfinished compression groups that cross forward-pass boundaries.

### Step 5. Store sliding-window state

Sliding-window attention uses a different addressing scheme.

Rather than finding an entry through the logical block table, the runtime uses the request's state slot and a ring-buffer offset:

```cpp
slot =
    state_id * swa_block_size
    + position % swa_block_size;
```

This makes sense because sliding-window attention only needs a bounded amount of recent history.

As the sequence grows, old positions in the ring can be overwritten once they are no longer needed, subject to the configured backtracking allowance.

The resulting memory-access patterns differ:

```text
Compressed attention:
logical compressed position
    → block table
    → physical KV slot

Sliding-window attention:
sequence state ID + position
    → ring-buffer slot
```

### Step 6. Free resources

When a sequence finishes, the engine releases its paged blocks and state slot.

For speculative requests, it also releases their proposal-information slot.

The physical memory remains allocated as part of the engine's global pools. It simply becomes available for other requests.

Source: [`cache_engine.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/cache_engine.py), [`block_manager.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/csrc/engine/block_manager.hpp).

## A TL;DR of the End-to-End Process

Before moving into the code, let's summarize the request lifecycle.

1. `LLM.generate()` tokenizes prompts and creates request objects.
2. The C++ scheduler selects requests and allocates their cache resources.
3. `ModelRunner` converts scheduled requests into tensors and attention metadata.
4. `DeepseekForCausalLM` executes the main model.
5. The sampler either generates a new token or verifies speculative drafts before sampling.
6. The scheduler updates the committed sequence and cache progress.
7. The engine repeats until the sequence finishes, then releases its resources.

Now let's trace this process through the actual implementation.

## Part 2. A Code Walkthrough

## Entry Point

The default entry point is [`examples/offline_inference.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/examples/offline_inference.py).

The example creates the engine, prepares prompts and sampling parameters, and calls `generate()`.

The core structure is:

```python
llm = create_llm(
    model_name,
    dp_rank,
    ep_size=ep_size,
    cp_size=cp_size,
    max_num_batched_tokens=32768,
    max_model_len=32768,
    max_num_seqs=4,
    gpu_memory_utilization=0.85,
    ...
)

prompts, multi_modal_data, sampling_params = (
    prepare_offline_prompts(dp_rank, llm)
)

outputs = llm.generate(
    prompts=prompts,
    sampling_params=sampling_params,
    multi_modal_data=multi_modal_data,
    use_tqdm=False,
)

llm.close()
```

`create_llm()` also sets the appropriate visible devices and distributed configuration before importing the runtime.

From here, we'll trace three major steps:

**Step 1.** `LLMEngine` initializes the runtime and executes `step()`.

**Step 2.** The C++ scheduler selects requests and manages memory.

**Step 3.** `ModelRunner` executes the model and sampler on the GPU.

We'll use two hypothetical requests:

```text
Request A: Write a travel plan for Seoul.
Request B: Write a travel plan for Tokyo.
```

## Step 1. LLMEngine Initializes the Engine and Executes step()

`LLMEngine` is the main orchestrator.

The user-facing `LLM` class creates it through:

```python
self.llm_engine = LLMEngine.from_engine_args(
    engine_args
)
```

Internally, initialization involves:

1. Creating the four engine configuration objects.
2. Initializing the tokenizer and distributed workers.
3. Loading model weights.
4. Profiling GPU memory requirements.
5. Allocating physical KV and state memory.
6. Creating the C++ scheduler and block managers.
7. Preparing the runtime for inference.

### Initializing Workers

In `_init_workers()`, the engine starts additional context-parallel worker processes and creates the driver worker:

```python
self.driver_worker = Worker(
    ...,
    local_rank=0,
    cp_rank=0,
    is_driver_worker=True,
    engine_callbacks=...,
)
```

Each worker initializes its device, distributed process groups, model runner, and cache engine.

The runtime uses different distributed groups for attention/data parallelism, context parallelism, and expert parallelism.

These groups allow different parts of the model to use different communication patterns.

### Loading the Model

After worker initialization:

```python
self._run_workers("load_model")
```

This eventually calls:

```python
self.model = get_model(
    self.model_config,
    skip_load,
)
```

The loader identifies the model architecture, constructs the module hierarchy, loads the checkpoint weights, and prepares the runtime model.

For our selected checkpoint, the main implementation is `DeepseekForCausalLM`.

We'll look inside its layers shortly.

### Allocating the KV Cache

After loading the model, the engine profiles memory usage:

```python
self._run_workers("profile_num_available_blocks")
```

It then initializes the cache:

```python
self._run_workers("init_cache_engine")
```

The physical GPU buffers are allocated at this stage.

The engine subsequently creates the C++ managers:

```python
self.block_manager = BlockManager(
    cache_config.num_gpu_blocks
)

self.state_manager = BlockManager(
    cache_config.num_state_seqs
)
```

The `state_manager` is conditional on the model actually requiring a nonzero per-sequence state allocation.

Finally:

```python
self.scheduler = self._create_scheduler()
```

At this point, the model is loaded, physical memory is allocated, and the scheduler can start assigning that memory to requests.

### llm.generate()

Inside [`entrypoints/llm.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/entrypoints/llm.py), `generate()` first converts each prompt into token IDs.

```python
prompt_token_ids = np.asarray(
    prompt_token_ids,
    dtype=np.int32,
)
```

It creates a unique request ID and forwards the request:

```python
self.llm_engine.add_request(
    user_id="0",
    request_id=request_id,
    sampling_params=sampling_params,
    prompt_token_ids=prompt_token_ids,
)
```

`LLMEngine.add_request()` constructs a `Sequence`, prepares any required compressed token representation, and calls:

```python
self.scheduler.add_sequence(seq)
```

Our two requests enter the waiting queue:

```text
waiting = [Request A, Request B]
running = []
```

The generation loop then repeatedly executes:

```python
while True:
    unfinished = self.llm_engine.has_unfinished_requests()

    outputs = (
        self.llm_engine.step()
        if unfinished
        else self.llm_engine.flush_inflight_reqs()
    )

    if not unfinished:
        break
```

### Inside step()

The essential control flow is:

```python
seq_metadata_list, scheduler_outputs = (
    self.scheduler.schedule(
        self.sequence_metadata_pool
    )
)

request_outputs = self._execute_model_async_step(
    seq_metadata_list,
    scheduler_outputs,
)
```

The scheduler determines what should run and produces a batch description.

The engine then delegates execution to its workers.

One important point: output processing can be asynchronous. The engine may return results from an earlier inference step while a newer GPU operation is already running.

That's why there is a separate `flush_inflight_reqs()` call at the end.

Source: [`llm_engine.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/engine/llm_engine.py).

## Step 2. Scheduling & KV Block Managing

The actual scheduler implementation lives in [`csrc/engine/scheduler.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/csrc/engine/scheduler.hpp).

Its job is to decide which requests run next while satisfying memory and batching constraints.

### schedule()

The scheduler first decides whether the next step should process prompts or decode active sequences.

In a `NORMAL` engine, one step is either prefill or decode.

The choice is coordinated across participating data-parallel ranks.

The scheduler uses two prefill-attempt intervals:

- An **ALL** attempt, where every participating rank must want prefill.
- An **ANY** attempt, which allows at least one rank needing prefill to trigger a collective prefill step.

The default intervals are 70 and 100 decode steps, respectively.

This scheduling policy tries to avoid unnecessary empty prefill work while still preventing requests from waiting indefinitely.

Once the phase is selected, the scheduler calls either `_schedule_prefill()` or `_schedule_decode()`.

### Prefill Scheduling

The prefill scheduler examines requests from the waiting queue.

The main constraints include:

- Maximum number of scheduled sequences.
- Maximum batched-token budget.
- Available KV blocks.
- Available state slots.
- Maximum prompt length.
- Chunked-prefill boundaries.

The implementation also considers context-parallel alignment and avoids splitting certain multimodal regions across chunks.

A simplified version is:

```cpp
while (!waiting.empty()) {
    auto &seq = waiting.front();

    int remaining =
        seq->get_len() - seq->cache.num_tokens;

    // Check KV and state capacity.
    auto status =
        _can_allocate_with_state(seq->get_num_blocks());

    if (status != AllocStatus::OK) {
        break;
    }

    // Determine how many prompt tokens
    // can be processed in this step.
    int seqlen_q = remaining;

    // Adjust for batch budget and chunk limits.
    ...

    if (seq->cache.block_table.empty()) {
        acquire.allocate_seq(*seq);
    }

    scheduled.push_back(seq);
    seqlens_q.push_back(seqlen_q);

    waiting.pop_front();
}
```

For example, suppose Request A has 260 prompt tokens but the available batch-token budget allows only 128 new tokens in the current step.

The scheduler might process:

```text
Step 1: tokens   0–127
Step 2: tokens 128–255
Step 3: tokens 256–259
```

The request remains unfinished between chunks.

Only after the last prompt chunk is processed can the model produce its first output token.

### Decode Scheduling

Decode scheduling follows a different policy.

The implementation prioritizes requests with shorter generated outputs so far.

The relevant sort is:

```cpp
std::sort(
    running.begin(),
    running.end(),
    [](const SequencePtr &a, const SequencePtr &b) {
        return a->get_output_len() > b->get_output_len();
    }
);
```

Requests are then selected from the back of this sorted array.

Suppose:

```text
Request A:  4 output tokens generated
Request B: 25 output tokens generated
Request C: 90 output tokens generated
```

The scheduler considers A first.

This is a heuristic based on output progress, not knowledge of the actual remaining generation length.

### Preemption

If there are insufficient physical KV blocks, the scheduler may preempt a running sequence.

Two outcomes are possible.

If recomputation is permitted, the request's cache and speculative state are reset and the sequence returns to the waiting queue.

Otherwise, the request is terminated with a preemption-related finish status.

The core operation is:

```cpp
void _preempt(SequencePtr &seq, ...) {
    if (stop_preempted_request || so_blocks_recompute) {
        seq->schedule.status =
            SequenceStatus::FINISHED_PREEMPTED;

        free_seq_nolock(*seq);
    } else {
        seq->reset_for_recompute();

        waiting.push_front(seq);

        seq->schedule.status =
            SequenceStatus::WAITING;

        free_seq_nolock(*seq);
    }
}
```

Why do we need to reset speculative state?

Because a preempted request may have draft proposals and in-flight tokens that are no longer valid once its cache history is discarded.

Recomputation must restart from a consistent sequence state.

### Scheduling Speculative Tokens

Decode scheduling also decides how many draft tokens to verify.

The relevant function is:

```cpp
_mtp_varlen.schedule(scheduled, seqlens_q);
```

Without adaptive verification scheduling, the query length is simply:

```cpp
seqlen_q = 1 + number_of_draft_tokens;
```

The first token is the latest committed token requiring a main-model forward. The remaining tokens are speculative proposals.

When confidence-based variable-length scheduling is enabled, the scheduler uses confidence estimates and measured execution costs to choose shorter or longer verification lengths.

The number of tokens scheduled for a decode batch is therefore:

\[
Q = \sum_i \left(1+d_i\right)
\]

where \(d_i\) is the number of draft tokens selected for request \(i\).

### Building SequenceMetadata

After scheduling the batch, the engine constructs one `SequenceMetadata` object for each request.

The code computes:

```cpp
int seqlen_q = scheduler_outputs.seqlens_q[i];

int seqlen_k =
    seq->cache.num_tokens
    + seq->schedule.total_inflight_tokens
    + seqlen_q;
```

The `total_inflight_tokens` field accounts for already scheduled work whose results may not yet have been committed on the CPU.

These metadata objects are then passed to the model runner.

## Step 3. Actually Running the Model on GPU(s)

Now the scheduler has selected the batch and its memory resources.

The next step is to convert the scheduled sequences into GPU tensors and execute the model.

The main entry point is:

```python
Worker.execute_model_step()
```

which invokes:

```python
self.model_runner.execute_main_model(
    seq_metadata_list,
    self.gpu_cache,
    ...
)
```

We'll examine input preparation, the model forward pass, attention, MoE, and sampling.

### Preparing Prefill

`ModelRunner._prepare_input_tensors()` converts the scheduled sequences into `InputMetadataV4`.

It delegates most of the metadata construction to C++ functions, particularly `prepare_prompt_v4()`.

Let's assume our two requests have the following toy token IDs:

```python
seq_a = [101, 102, 103, 104, 105, 106, 107]
seq_b = [201, 202, 203, 204, 205]
```

Neither request has cached prefix state.

The flattened batch becomes:

```python
input_ids = [
    101, 102, 103, 104, 105, 106, 107,
    201, 202, 203, 204, 205,
]

positions = [
    0, 1, 2, 3, 4, 5, 6,
    0, 1, 2, 3, 4,
]
```

The cumulative sequence lengths are:

```python
cu_seqlens_q = [0, 7, 12]
cu_seqlens_k = [0, 7, 12]
```

These arrays tell the attention kernels where each sequence begins and ends inside the flattened batch.

But the runtime also prepares information for compressed attention.

For example, a compression-ratio-2 layer has fewer completed compressed-key records than original query tokens.

The runtime therefore constructs additional fields such as:

```python
positions_c
cu_compressed_seqlens_q
slot_mapping_store_ca
```

It also builds descriptors for loading previously cached compressed KV and sliding-window KV:

```python
load_segments_ca
load_segments_swa
```

Finally, it prepares sparse-attention and sliding-window index metadata.

The important principle is that the **query layout and KV storage layout are different**, so they must be described separately.

### Preparing Decode

During decode, the input preparation changes.

Every request contributes its latest token, plus any speculative drafts selected for verification.

For example:

```text
Request A:
Latest token: 108
Drafts:       [109, 110, 111]

Request B:
Latest token: 206
Drafts:       [207, 208]
```

The resulting input is:

```python
input_ids = [
    108, 109, 110, 111,
    206, 207, 208,
]

positions = [
    7, 8, 9, 10,
    5, 6, 7,
]
```

The scheduled query lengths are:

```python
seqlens_q = [4, 3]
total_q = 7
```

The model will process seven query tokens even though only two requests are active.

The decode metadata also includes physical block tables, context lengths, and the indices needed to access compressed KV and SWA state.

### Executing the Forward Pass

The central function is [`ModelRunner.execute_main_model()`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/model_runner.py).

After preparing metadata, it executes:

```python
if run_cuda_graph:
    model_output = self.cuda_graph_runner.replay(
        cuda_graph_used
    )
else:
    model_output = self.model(
        kv_caches=kv_caches,
        input_metadata=input_metadata,
    )
```

The model itself is `DeepseekForCausalLM`.

### Inside DeepseekForCausalLM

The main forward path is implemented in [`models/deepseek.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/deepseek.py).

A simplified structure is:

```python
def forward(self, kv_caches, input_metadata):
    hidden_states = self.embed_tokens(
        input_metadata.input_ids
    )

    residual = None
    cross_layer_runtime = CrossLayerRuntime()

    for i in range(self.num_layers):
        hidden_states, residual = self.layers[i](
            hidden_states,
            kv_caches[i],
            input_metadata,
            residual,
            cross_layer_runtime=cross_layer_runtime,
        )

    # Update DFlash main-token cache if enabled.
    ...

    hidden_states = self.output_norm(...)
    return CausalLMForwardOutput(
        hidden_states=hidden_states
    )
```

There are a few additional mechanisms worth noting.

First, the model uses mHC for residual-state mixing rather than relying only on ordinary residual addition.

Second, Engram features can be fetched and incorporated at selected layers.

Third, `CrossLayerRuntime` carries values that may be reused by later layers, such as shared hidden states, compressed KV, sparse indices, and loaded cache buffers.

Fourth, the model can collect selected hidden-state features for the DFlash speculative prediction module.

### Inside One Decoder Layer

The decoder layer follows this basic sequence:

```text
mHC / attention normalization
    |
    v
Attention
    |
    v
mHC / FFN normalization
    |
    v
MoE
```

The code calls:

```python
hidden_states = self.self_attn(
    hidden_states=hidden_states,
    kv_cache=kv_cache,
    input_metadata=input_metadata,
    hidden_states_bf16=hidden_states_bf16,
    cross_layer_runtime=cross_layer_runtime,
)
```

Then:

```python
hidden_states = self.mlp(
    hidden_states,
    hidden_states_bf16,
    input_metadata,
)
```

Let's inspect these two components.

### Attention in DeepInfer

The main implementation is [`V4Attention`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/v4_modules/attn.py).

Its forward pass consists of several stages.

**1. Project queries and compressed KV inputs.**

The module computes low-rank query projections and the inputs needed for sliding-window KV:

```python
q_a, kv_swa = self._project_q_and_swa(
    hidden_states,
    shared_hidden_bf16,
)

q_b, index_q_b = self._project_q_b(
    q_a,
    input_metadata.positions,
)
```

The main KV representation is produced separately by a compressor when the layer owns the corresponding KV source.

**2. Compress and store KV.**

The compressor handles compression ratios 1 and 2.

For ratio 2, it uses a combination of projected score and latent information, with intermediate state preserved across forward passes.

Once a compressed record is ready, the runtime applies normalization, positional processing, quantization, and cache storage through a fused operation.

The storage destination comes from `slot_mapping_store_ca`.

**3. Compute sparse attention indices.**

For sparse layers, `MQA` computes indexer scores and selects Top-K compressed-key positions.

During decode, `_topk_decode()` performs:

```python
p_sum = self._compute_decode_p_sum(...)

topk_index = topk(
    p_sum,
    self.topk_tokens,
    sorted=False,
    end=topk_lens,
    indices_type=torch.int32,
    return_value=False,
)[1]
```

These Top-K values initially refer to logical positions.

The runtime then converts them to physical KV slots:

```python
convert_kv_index(
    topk_index.unsqueeze(1),
    compressed_block_size,
    topk_lens.unsqueeze(1),
    input_metadata.block_tables,
)
```

This is a particularly important step.

The indexer identifies which compressed tokens matter for the query. The block table translation determines where those records actually live in GPU memory.

So the complete path is:

```text
Query
  |
  v
Indexer scores
  |
  v
Top-K logical positions
  |
  v
Physical slot conversion
  |
  v
Selected compressed KV records
```

For layers without sparse indexing, the runtime instead constructs an index set covering the required compressed-key history.

**4. Execute prefill attention.**

During prefill, the runtime assembles the KV required by the current attention calculation.

This can include:

```text
Cached sliding-window KV
Current sliding-window KV
Compressed main KV
```

The implementation then calls:

```python
context, _ = prefill_attn_varlen_sparse(
    q_b,
    kv,
    kv_index,
    self.softmax_scale,
    ...
)
```

This dispatches to FlashMLA's sparse prefill implementation.

**5. Execute decode attention.**

During decode, the attention kernel reads directly from the persistent cache using the prepared indices.

For a layer using both SWA and compressed main attention:

```python
attn_kv_args = dict(
    key_cache=kv_cache.swa_cache,
    indices_in_kvcache=kv_swa_index,
    key_cache_extra=kv_cache.ca_cache,
    indices_in_kvcache_extra=kv_ca_index,
)
```

Then:

```python
context, _ = decode_mla_mqa_sparse(
    q_b,
    head_dim_v=self.qk_head_dim,
    sched_meta=...,
    softmax_scale=self.softmax_scale,
    **attn_kv_args,
)
```

The underlying wrapper uses `flash_mla_with_kvcache()` or a fused FlashMLA variant.

The sparse index arrays tell the kernel which physical KV records to load.

**6. Project the attention output.**

Finally, the attention context is passed through the value/output projection path.

The implementation uses an FP8 grouped einsum through DeepGEMM and a final output projection.

The main takeaway is that the attention layer is coordinating three related operations: constructing the cache representation, identifying which parts of that representation to read, and executing the actual attention calculation.

### Cross-Layer Reuse

`CrossLayerRuntime` deserves special attention.

It is created once per model forward and passed through the decoder layers.

It can carry:

```python
shared_hidden
pre_rope_kv
topk_indices

loaded_prefill_kv
loaded_prefill_index_kv
```

For example, a source layer may load compressed KV into a temporary buffer. Later consumer layers can reuse that loaded buffer rather than independently fetching the same data again.

Similarly, indexer Top-K positions may be shared across a configured group of layers.

This provides a way to avoid redundant work both in persistent memory allocation and within a single forward pass.

The sharing is driven by explicit layer mappings in the model configuration.

Source: [`cross_layer.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/v4_modules/cross_layer.py).

### MoE in DeepInfer

After attention, the decoder executes its mixture-of-experts layer.

The implementation is in [`v4_modules/mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/v4_modules/mlp.py).

The basic pipeline is:

```text
Gate
  |
  v
Select experts
  |
  v
Dispatch tokens
  |
  v
Grouped expert GEMMs
  |
  v
Combine expert outputs
```

First, the router chooses the experts:

```python
topk_idx, topk_weights = self.gate_forward(
    hidden_states_bf16,
    input_metadata,
)
```

Expert IDs can be mapped through EPLB's logical-to-physical expert mapping, allowing redundant expert copies to be used for load balancing.

Next, DeepEP dispatches the selected tokens to their corresponding expert devices.

The expert computation uses grouped GEMMs, followed by SwiGLU and down projections.

Finally, DeepEP combines the expert outputs and returns the resulting hidden states to the original token layout.

The runtime tries to overlap communication with computation where possible.

There is also a specialized MegaMoE execution path, selected conditionally, that consolidates more of the routing and expert computation.

## Step 4. Sampling & DSpark Speculative Decoding

After the model forward completes, the hidden states are passed to `Sampler`.

The sampler first selects the output positions and calculates logits:

```python
hidden_states = gather(
    hidden_states,
    selected_token_indices,
)

logits = get_logits(
    hidden_states,
    embedding,
    self.vocab_size,
)
```

During prefill, it samples the first generated token.

During decode, it may verify proposed draft tokens before sampling the next target token.

### Draft Generation

DeepInfer uses the `DFlash` module for speculative prediction.

It consumes selected main-model hidden-state features and runs dedicated draft layers.

The draft path prepares a fixed-stride input containing the latest sampled token and noise-token placeholders:

```python
draft_init_tokens[:, 0] = golden_tokens
```

It then executes:

```python
hidden_states = self.forward_drafts(
    golden_tokens,
    dflash_input_metadata,
    nextn_kv_caches,
)
```

The draft heads produce multiple future token predictions, their proposal distributions, and optional confidence estimates.

This information is stored in the GPU-side `MTPInfoPool`.

### Verification

On the next decode step, the main model processes the latest committed token together with the scheduled drafts.

For example:

```text
Prompt:
[101, 102, 103, 104]

Prefill samples:
105

First decode processes:
[105]

Target samples:
106

DFlash proposes:
[201, 202, 203]
```

The next model forward processes:

```python
input_ids = [106, 201, 202, 203]
```

The sampler now compares the target-model probabilities with the proposal distributions.

Suppose the result is:

```text
Draft 201: accepted
Draft 202: accepted
Draft 203: rejected

Corrected token: 210
```

The request commits:

```text
[201, 202, 210]
```

rather than accepting the entire draft sequence.

The code performs this through `process_sampling()`, `get_accept_result()`, and `finalize_verification()`.

With stochastic sampling, the verification procedure uses the appropriate acceptance/rejection and corrective distribution, rather than blindly taking the draft token.

### Confidence-Based Verification Scheduling

The number of drafts verified does not have to be fixed.

DeepInfer can use the `DEEPINFER_ENABLE_MTP_VARLEN` option to adaptively choose verification lengths.

The C++ `MTPVarlen` scheduler combines predicted acceptance probabilities with measured runtime costs.

Conceptually, it optimizes:

\[
\text{Expected throughput}
=
\frac{
\text{Expected useful output tokens}
}{
\text{Estimated execution time}
}
\]

The execution-time estimate incorporates the selected CUDA Graph size, observed forward latency, and sampling cost.

This lets the scheduler assign more verification work to requests with high-confidence proposals and less to requests where additional speculation is unlikely to pay off.

The maximum draft length is controlled by `DEEPINFER_USE_NEXTN_DECODE`, which defaults to five.

Source: [`mtp_varlen.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/csrc/engine/mtp_varlen.hpp).

## Step 5. Postprocessing and Updating Requests

After sampling, the engine needs to update the authoritative C++ `Sequence` state.

The relevant function is:

```python
self.scheduler.process_outputs(
    scheduler_outputs,
    accepted_token_ids,
    output_token_ids,
    output.so_status,
)
```

For each request, the scheduler extracts the consecutively accepted draft tokens and appends the final sampled output token.

It then checks stopping conditions:

```cpp
_check_stop(seq);
```

These include EOS, maximum generation length, and the model-length limit.

### Correcting KV Progress

The scheduler initially tracks how many query tokens were scheduled for the forward pass.

But not every speculative token is necessarily accepted.

Consequently, the cache's progress must be corrected using the actual accepted result.

The C++ implementation contains:

```cpp
void commit_processed_tokens(int token_count) {
    num_tokens =
        previous_num_tokens + token_count;
}
```

This is a subtle distinction: the sampler may have produced several output tokens in one iteration, but the KV cache only contains valid processed history up to the appropriate point. The final sampled token normally becomes the input to a later forward pass.

Rejected draft positions must not be treated as valid committed history.

### Zero-Overhead Scheduling

DeepInfer can overlap CPU postprocessing with GPU execution.

Inside `Worker.execute_model_step()`, the main flow is:

```python
# Launch current main-model forward.
main_model_output = self.model_runner.execute_main_model(...)

# Process the previous step.
request_outputs = self._post_process_step(
    self.prev_step_state
)

# Sample the current step.
sampler_output = self.model_runner.execute_sample(...)

# Defer decode postprocessing when ZOS is enabled.
if is_prompt or not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
    self._post_process_step(curr_step_state)
else:
    self.prev_step_state = curr_step_state
```

Because GPU operations are asynchronous, the CPU can submit a new forward pass before finalizing the previous step's CPU bookkeeping.

However, this introduces a correctness problem: the newly scheduled work may depend on tokens accepted by the previous speculative verification, whose results have not yet been committed to the CPU sequence.

DeepInfer handles this with GPU-side metadata correction.

`_correct_seqlens_qk()` uses the previous sampler output, including accepted-token counts, to correct the next step's sequence lengths and inputs.

This allows the engine to overlap scheduling and execution while maintaining consistent logical sequence positions.

Source: [`worker.py`](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/worker.py).

### Freeing Finished Sequences

When a request finishes, the engine eventually releases its memory resources:

```cpp
void free_seq_nolock(Sequence &seq) {
    release_mtp_info_slot(seq);

    if (seq.cache.state_id != -1) {
        state_manager->free_blocks_nolock(
            {seq.cache.state_id}
        );
    }

    block_manager->free_blocks_nolock(
        seq.cache.block_table
    );

    seq.cache.block_table.clear();
}
```

This releases the speculative-information slot, per-sequence state allocation, and paged KV blocks.

The physical GPU memory pools remain allocated and can be reused by subsequent requests.

After all requests finish, the offline interface flushes any remaining in-flight outputs, collects the generated token records in request order, and returns them.

---

## Wrapping Up

We started from `offline_inference.py` and traced the request lifecycle through the C++ scheduler, physical cache allocator, model runner, attention and MoE execution, speculative decoding, and output processing.

At a high level, the engine follows a straightforward loop:

1. Scheduler chooses the next batch and reserves memory.
2. ModelRunner prepares the input tensors and GPU metadata.
3. The model computes new hidden states and updates its attention caches.
4. The sampler generates tokens or verifies drafts.
5. The scheduler commits valid tokens and updates request state.
6. Finished requests release their memory resources.

Several design decisions stand out.

The cache manager treats memory representation as part of the attention algorithm. Compressed KV, sparse indexer KV, and sliding-window state have different addressing and lifetime requirements.

The model executor supports explicit cross-layer sharing, allowing related layers to reuse cached representations and intermediate data.

Speculative decoding is integrated with scheduling. The engine can choose verification lengths using acceptance-confidence estimates and measured execution costs instead of always verifying a fixed number of drafts.

Finally, asynchronous execution requires careful coordination of speculative progress, CPU sequence state, and the GPU's actual accepted tokens.

**The larger lesson is that an inference engine is not merely a wrapper that schedules Transformer forward passes. Its performance depends on how the model architecture, memory representation, scheduling policy, and execution runtime are designed together.**

## Appendix A. How It Differs from Other Inference Engines

DeepInfer was originally built primarily on vLLM, with additional inspiration from SGLang and TensorRT-LLM, as acknowledged in the repository.

Its distinctive choices are the model-specific cache layout, cross-layer state sharing, DeepSeek-oriented expert parallelism, confidence-aware speculative verification, and asynchronous decode bookkeeping.

Some trade-offs are also worth noting. The released normal engine executes prefill and decode in separate step types rather than using a unified mixed batch, and its block manager does not provide the same automatic hash-based prefix-cache lookup as modern vLLM. It does support explicit sequence forking and shared cache ownership.

The open-source release also does not include the full external KV-cache system, disaggregated-serving integration, or DP load-balancing infrastructure used for a complete production service.

So the repository is best understood as a specialized inference execution runtime rather than a feature-for-feature substitute for every component in a general-purpose serving platform.

## Appendix B. Suggested Reading Order

For a hands-on code study, the most useful reading order is:

1. [LLM entry point](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/entrypoints/llm.py) — request creation and generation loop.
2. [LLMEngine](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/engine/llm_engine.py) — orchestration and `step()`.
3. [C++ Scheduler](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/csrc/engine/scheduler.hpp) — request selection, admission, and preemption.
4. [CacheEngine](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/cache_engine.py) — physical cache layout and allocation.
5. [ModelRunner](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/model_runner.py) — input preparation and CUDA Graph execution.
6. [DeepSeek model](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/deepseek.py) and [V4 Attention](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/v4_modules/attn.py) — complete model forward and attention/cache interaction.
7. [Sampler](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/layers/sampler.py) and [DFlash](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/models/mtp/dflash.py) — speculative generation and verification.
8. [Worker](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/worker/worker.py) — asynchronous execution and postprocessing.

A particularly useful exercise is to trace a single request through one prefill step, one ordinary decode step, and one speculative verification step with a rejected draft. Record `seqlen_q`, `seqlen_k`, `cache.num_tokens`, `block_table`, and the accepted output tokens at every boundary. That small example connects most of the important engine abstractions without requiring the full production deployment.
