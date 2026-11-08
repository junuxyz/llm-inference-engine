## CP (Context Parallelism)

In LLM inference, **Context Parallelism** (or CP) means splitting attention work across the context dimension instead of only splitting model weights. vLLM's current serving documentation focuses on **Decode Context Parallelism** (DCP), a form of context parallelism for the decode phase.<sup><a href="#reference-1">[1]</a></sup>

The motivation comes from GQA and MLA-style attention. In tensor parallelism, Q heads are split across TP ranks. KV heads may also be split, but only until the number of TP ranks exceeds the number of KV heads. After that, KV heads must be duplicated.

### Case Study: Qwen3 CP in vLLM

Qwen3-8B has:

```text
num_attention_heads = 32
num_key_value_heads = 8
head_dim = 128
```

So each KV head serves four Q heads. If we use:

```text
tp_size = 4
Q heads per TP rank  = 32 / 4 = 8
KV heads per TP rank = 8 / 4  = 2
```

There is no KV duplication yet.

If we increase to:

```text
tp_size = 8
Q heads per TP rank  = 32 / 8 = 4
KV heads per TP rank = 8 / 8  = 1
```

Still no KV duplication.

But if we use:

```text
tp_size = 16
Q heads per TP rank = 32 / 16 = 2
```

we cannot assign `8 / 16` KV heads per rank. A KV head is not split this way in the ordinary QKV TP layout. Instead, vLLM replicates KV heads across multiple TP ranks. Conceptually:

```text
16 TP ranks / 8 KV heads = 2 TP ranks per KV head
```

This is exactly the kind of duplication DCP is designed to reduce.

The vLLM context parallel deployment doc states that once TP size keeps increasing, KV cache may be duplicated by `tp_size / H`, where `H` is the number of KV heads, and DCP shards the KV cache along the sequence-length `T` dimension. It also notes that DCP does not increase the number of launched GPUs; it reuses the GPUs already in the TP group.<sup><a href="#reference-1">[1]</a></sup>

For Qwen3-8B:

```text
H = num_key_value_heads = 8
tp_size = 16
max useful dcp_size = tp_size / H = 2
```

So the natural DCP case study is:

```python
vllm serve Qwen/Qwen3-8B --tensor-parallel-size 16 --decode-context-parallel-size 2
```

or using the short flag from the docs:

```python
vllm serve Qwen/Qwen3-8B -tp 16 -dcp 2
```

This still launches 16 tensor-parallel ranks. DCP then groups those ranks so that two ranks cooperate over the context dimension for a duplicated KV head.

### What Changes With DCP

Without DCP:

```text
tp_size = 16
KV duplication factor = 2
Each duplicated TP rank stores the same KV sequence for its KV head.
```

With `dcp_size = 2`:

```text
tp_size = 16
dcp_size = 2
Each DCP group shards the KV sequence dimension across 2 ranks.
The duplication factor is reduced from 2x to 1x.
```

The model weights are still tensor-parallel. The number of GPUs is still 16. What changes is the KV-cache layout and the decode attention communication pattern.

This is why DCP is not a general "make Qwen3 faster" switch. For Qwen3-8B, if `tp_size <= 8`, there is no KV head duplication caused by TP, so DCP has little reason to exist. At `tp_size = 16`, DCP becomes meaningful because Qwen3-8B has only 8 KV heads.

vLLM enforces this in configuration. DCP must divide TP:

Source: [`ParallelConfig.__post_init__`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/config/parallel.py#L478-L486)

```python
if self.tensor_parallel_size % self.decode_context_parallel_size != 0:
    raise ValueError(...)
```

And for non-MLA models such as Qwen3-8B's GQA attention, vLLM validates the DCP size against the model's query/KV-head ratio:

Source: [`ModelConfig.verify_with_parallel_config`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/config/model.py#L1216-L1238)

```python
decode_context_parallel_size = parallel_config.decode_context_parallel_size
...
assert decode_context_parallel_size <= max_dcp_size
assert num_q_per_kv % decode_context_parallel_size == 0
```

For Qwen3-8B, `num_q_per_kv = 32 / 8 = 4`, so `dcp_size = 2` is valid. A larger value must also satisfy the TP/KV duplication limit and the model validation rules.

### How vLLM Builds DCP Groups

vLLM builds DCP groups during model-parallel initialization:

Source: [`initialize_model_parallel`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/distributed/parallel_state.py#L1606-L1625)

```python
# Build the DCP model-parallel groups.
# dcp_size must not exceed tp_size, because the world size does not
# change by DCP, it simply reuses the GPUs of TP group, and split one
# TP group into tp_size//dcp_size DCP groups.
group_ranks = all_ranks.reshape(-1, decode_context_model_parallel_size).unbind(0)
_DCP = init_model_parallel_group(..., group_name="dcp")
```

For `tp_size = 16, dcp_size = 2`, each DCP group has two ranks. The TP group is still size 16, but the KV-cache context work for duplicated KV heads is split over pairs of ranks.

### DCP Local Sequence Length

The docs emphasize that KV cache can grow during decoding, so vLLM uses an interleaving strategy to shard KV cache along the `T` dimension.<sup><a href="#reference-1">[1]</a></sup> The implementation computes each DCP rank's local sequence length:

Source: [`get_dcp_local_seq_lens`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/v1/attention/backends/utils.py#L857-L894)

```python
def get_dcp_local_seq_lens(
    seq_lens: torch.Tensor,
    dcp_world_size: int,
    dcp_rank: int,
    cp_kv_cache_interleave_size: int = 1,
):
    ...
    return dcp_local_seq_lens.squeeze(1)
```

The GPU model runner stores the DCP world size and rank:

Source: [`GPUModelRunner.__init__`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/v1/worker/gpu_model_runner.py#L462-L463)

```python
self.dcp_world_size = self.parallel_config.decode_context_parallel_size
self.dcp_rank = 0 if self.dcp_world_size <= 1 else get_dcp_group().rank_in_group
```

Then, while building attention metadata, it computes local DCP sequence lengths and attaches them to common attention metadata:

Source: [`GPUModelRunner._build_common_attn_metadata`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/v1/worker/gpu_model_runner.py#L2298-L2309)

```python
if self.dcp_world_size > 1:
    self.dcp_local_seq_lens.cpu[:num_reqs] = get_dcp_local_seq_lens(
        self.optimistic_seq_lens_cpu[:num_reqs],
        self.dcp_world_size,
        self.dcp_rank,
        self.parallel_config.cp_kv_cache_interleave_size,
    )
    cm_base.dcp_local_seq_lens = self.dcp_local_seq_lens.gpu[:num_reqs_padded]
```

This is the concrete implementation of "shard the context dimension." Each DCP rank sees the local sequence length corresponding to its shard of the KV cache.

### Attention Backend Requirements

DCP is not just a scheduler trick; attention kernels must support it. vLLM checks this:

Source: [`check_attention_cp_compatibility`](https://github.com/vllm-project/vllm/blob/8c94938cfb92cc00b244ae4a933c5f60dbc1139f/vllm/v1/worker/cp_utils.py#L16-L36)

```python
if dcp_size > 1:
    assert layer_impl.need_to_return_lse_for_decode, (
        "Decode Context Parallelism (DCP) requires attention "
        "implementations to return the softmax LSE during decode..."
    )
```

Why LSE? If different DCP ranks compute attention over different context shards, the final attention result must be combined as a numerically correct softmax over the full context, not as independent local softmaxes. Returning softmax log-sum-exp statistics is one way to merge the partitioned attention outputs correctly.

So the DCP tradeoff is:

```text
Benefit:
  less duplicated KV cache when TP size exceeds KV-head count

Cost:
  more communication in decode attention
  stricter attention backend requirements
```

For Qwen3-8B, the clean rule is:

```text
TP <= 8:
  DCP is usually unnecessary because Qwen3-8B has 8 KV heads.

TP = 16:
  DCP=2 can remove the 2x KV duplication created by TP.

Higher TP:
  consider whether the extra TP and DCP communication is worth it.
```

This matches vLLM's own high-level recommendation: increase TP first until performance is satisfactory, then add DCP to reduce KV-cache duplication.<sup><a href="#reference-1">[1]</a></sup>

### References

<p id="reference-1">[1] vLLM Team. <a href="https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/">Context Parallel Deployment</a>.</p>
<p id="reference-2">[2] Alibaba Cloud. <a href="https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json">Qwen3-8B config.json</a>.</p>
