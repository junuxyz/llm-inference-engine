## DP (Data Parallelism)

**Data Parallelism** (or DP) is the simplest scaling strategy conceptually: instead of splitting one model replica, we run multiple independent replicas and route different requests to different replicas.

For dense LLM inference, DP is different from training DP. We are not averaging gradients. We are multiplying serving replicas. Each DP rank has its own model instance, scheduler state, and KV cache. The user-visible benefit is throughput: more independent engines can serve more independent request batches.

For a dense model like Qwen3-8B, DP does **not** reduce the memory required by one replica. If one Qwen3-8B replica needs one GPU, `dp_size = 4` means four copies of Qwen3-8B are loaded.

### Case Study: Qwen3 DP in vLLM

Assume we have four GPUs and run:

```python
vllm serve Qwen/Qwen3-8B --data-parallel-size 4
```

Then the logical layout is:

```text
DP rank 0 -> full Qwen3-8B replica on GPU0
DP rank 1 -> full Qwen3-8B replica on GPU1
DP rank 2 -> full Qwen3-8B replica on GPU2
DP rank 3 -> full Qwen3-8B replica on GPU3
```

Each DP rank has the full embedding table, all 36 decoder layers, the final norm, and the LM head. Each rank also owns its own KV cache and its own scheduler state. If request A is routed to DP rank 0 and request B is routed to DP rank 1, those two requests do not need model-parallel collectives with each other during normal dense inference.

This is very different from TP. With `tp_size = 4`, one request is split across four ranks and each layer needs TP communication. With `dp_size = 4`, one request normally stays inside one rank, and DP scaling happens by distributing different requests.

vLLM's serving docs describe this as a self-contained data parallel deployment with a single API endpoint. The basic form is `--data-parallel-size=4`, and vLLM also allows combining it with tensor parallelism, for example `--data-parallel-size=4 --tensor-parallel-size=2`, which would require 8 GPUs.<sup><a href="#reference-1">[1]</a></sup>

### DP + TP Layout

Now assume Qwen3-8B is served with both DP and TP:

```python
vllm serve Qwen/Qwen3-8B --data-parallel-size 2 --tensor-parallel-size 4
```

This uses 8 GPUs. The layout is:

```text
DP rank 0 replica = TP group [rank0, rank1, rank2, rank3]
DP rank 1 replica = TP group [rank4, rank5, rank6, rank7]
```

Within each DP rank, Qwen3-8B is tensor-parallel exactly like the TP case study: embeddings and LM head are vocab-parallel, QKV/gate/up are column-parallel, output/down projections are row-parallel. Across DP ranks, those two replicas are independent from the perspective of dense inference request execution.

> [!NOTE]
> vLLM's expert-parallel deployment docs discuss DP together with EP for MoE models, where expert layers can be sharded across the combined `TP x DP` expert-parallel group.<sup><a href="#reference-2">[2]</a></sup> Qwen3-8B is a dense model, so there are no routed expert layers to place with EP. In this case DP simply multiplies dense replicas.

So the hierarchy is:

```text
global GPUs = DP groups x TP ranks per replica
```

The important mental model is that DP multiplies replicas, while TP splits each replica.

Source: [`ParallelConfig`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/config/parallel.py#L108-L120)

```python
class ParallelConfig:
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    data_parallel_size_local: int = 1
```

Source: [`ParallelConfig.world_size_across_dp`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/config/parallel.py#L492-L495)

```python
def world_size_across_dp(self) -> int:
    """world_size_across_dp is TPxPPxDP..."""
    return self.world_size * self.data_parallel_size
```

Here `self.world_size` is the model-parallel world size for a single DP replica, usually `tp_size * pp_size`. `world_size_across_dp` is the total number of worker ranks when DP is included.

### How vLLM Forms DP Groups

Inside vLLM's distributed initialization, the rank layout is shaped as:

Source: [`initialize_model_parallel`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/distributed/parallel_state.py#L1572-L1589)

```python
# the layout order is: ExternalDP x DP x PP x TP
all_ranks = torch.arange(world_size).reshape(
    -1,
    data_parallel_size,
    pipeline_model_parallel_size,
    prefill_context_model_parallel_size,
    tensor_model_parallel_size,
)
```

Then vLLM builds the DP group by moving the DP dimension to the last axis and flattening the rest:

Source: [`initialize_model_parallel`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/distributed/parallel_state.py#L1667-L1673)

```python
group_ranks = all_ranks.transpose(1, 4).reshape(-1, data_parallel_size).unbind(0)
```

This is why DP and TP compose cleanly. TP groups are built inside each DP replica, while DP groups connect corresponding model-parallel positions across replicas.

For dense Qwen3-8B serving, this DP group is not used to average gradients like training DP. It is mostly an inference-time coordination and routing structure. The model weights are loaded independently per DP replica, and the serving layer decides which DP engine receives which request.

### Internal, Hybrid, and External Load Balancing

vLLM exposes three DP serving shapes:

1. **Internal load balancing**: one visible API endpoint; vLLM routes requests to DP engines internally. The docs note that routing is currently based on running and waiting queues in each engine, and could later become KV-cache aware.<sup><a href="#reference-1">[1]</a></sup>
2. **Hybrid load balancing**: each node runs API server(s) for local DP engines, and an upstream load balancer spreads traffic across nodes. This reduces cross-node routing pressure at larger DP sizes.<sup><a href="#reference-1">[1]</a></sup>
3. **External load balancing**: treat each DP rank as an independent deployment with its own endpoint, and route outside vLLM.<sup><a href="#reference-1">[1]</a></sup>

For Qwen3-8B, the practical recommendation is usually simple:

```text
If one replica fits on one GPU:
  start with DP for throughput.

If one replica does not fit:
  use TP or PP inside each replica first,
  then add DP to multiply throughput.
```

For example:

```python
# 4 independent Qwen3-8B replicas
vllm serve Qwen/Qwen3-8B --data-parallel-size 4

# 2 independent replicas, each sharded across 4 GPUs
vllm serve Qwen/Qwen3-8B --data-parallel-size 2 --tensor-parallel-size 4
```

One subtle but important point from the docs: `--max-num-seqs` applies per DP rank.<sup><a href="#reference-1">[1]</a></sup> So if `--max-num-seqs=256` and `dp_size=4`, the cluster-level upper bound is not "one global 256-request scheduler." It is closer to four local schedulers, each with its own 256-request limit, subject to routing balance and memory.

### References

<p id="reference-1">[1] vLLM Team. <a href="https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/">Data Parallel Deployment</a>.</p>
<p id="reference-2">[2] vLLM Team. <a href="https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/">Expert Parallel Deployment</a>.</p>
