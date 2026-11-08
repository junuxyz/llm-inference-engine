## Introduction

In this note, we will talk about what distributed serving is and how it works. This is an introductory note that covers the basics and I have a lot more content on more advanced topics on specific inference setups on multiple GPUs, MoE inference optimization, and more.

Specifically, we will start with the motivations behind scaling inference in multiple GPUs instead of using single GPU. Then we will compare how distributed training and distributed inference differs. After that we will look at popular parallelism strategies used in modern inference engines such as vLLM or SGLang. Then we will talk about single node*(intra node communication) and Multi-node (inter node communication) settings. Lastly we will look at the two seminal papers - DistServe and SplitWise and review everything we went through.

*node is a group of GPUs (usually 8) that are connected with high bandwidth network

![Pasted image 20260528143715](../../assets/notes/distributed-llm-inference-intro/distributed-llm-inference-intro-1.png)
Figure. (https://www.geeky-gadgets.com/qwen-3-ai-models-overview/)

While this note is an introductory and mostly on theoretical, I didn't want to just state the abstract concepts and finish, which leaves a huge gap from concept to actual implementation of it. So for a concrete example, we will use Alibaba's Qwen3 (dense) model and vLLM. I specifically chose this model because it is one of the most widely adopted opensource model at the moment while having a simple structure compared to recent architectural advancements such as Kimi K2.6, Gemma4 or DeepSeek V4. Checkout the "Case Studies" throughout the note!

## Scaling to Multiple GPUs

Why do we need to scale into Multiple GPUs during inference? We can list a few obvious reasons.

First, it is impossible to serve large models without using multiple GPUs. As mentioned in my previous article, in order to serve a model, we need to load the model weights on the GPU VRAM memory. If we consider model precision as FP8, just in order to load model weight on GPU VRAM, it takes up $x$ byte per $x$ parameter (e.g. 70GB for 70B). Since models (especially MoE models) these days have very large amount of parameters (e.g. Qwen having 235B) it is impossible to even load the model weight with single GPU. Therefore we need to split or shard the model weight and save parts of them on each GPU device. We will look at different ways to split this in the Distributed Strategies section.

Second, we want low latency. Latency is a critical option in many serving applications such as Chatbots or Agents. Depending on the domain, there are SLOs to meet in order to match good user experience. In order to match this, we need to process requests (macro) and tokens (micro) parallel as possible and this requires multiple GPUs.

Third, we want high throughput. This is because the more throughput, the cheaper tokens become. In inference economics, the currency used is tokens, or cost for generating a single token. In a given amount of buget or GPUs, the only way to reduce the cost for generating a token is to generate more - 규모의 경제(todo: in eng). We can enjoy throughput increase when we use multiple GPUs. These days, we try to optimize Goodput more than raw Throughput where Goodput is the amount of throughput that matches the SLO constraints. We will talk more about this later in this note.

Now that we get the motivation of it, we will compare how distributed training and inference differ.
## Distributed Training vs Distributed Inference

How does Distributed Training and Distributed Inference differ?

Overall distributed inference has less things to consider compared to distributed training. This is because there is no backward pass, no gradient synchronization, and no optimizer state. We only consider how to optimize forward pass for given sequence. However there are different things to consider that doesn't need to be considered in training.

While training parallelism considers gradients, optimizer state, activation memory, and optimizations like FSDP/ZeRO, inference parallelism worries more about KV cache, low latency, and dealing with two different workloads - prefill and decode.

## Distributed Strategies

### Fundamental Tradeoff in Distributed Systems

Before we explain each parallelism strategies, I will address the most fundamental tradeoff when it comes to distributed systems, which is communication overhead and memory reduction.

If we think about distributed inference, there is no mathematical change when using single GPU. We do the same operation for each tokens and requests. The only difference is how to split the process and memory into multiple GPUs to gain the advantages mentioned above.

If we split the model weight, we reduce the memory to store per each device. If we have less memory to save per GPU, we can either deploy larger models or batch more requests because there is more memory to save KV Cache (this explanation may help: https://github.com/junuxyz/mlsys-notes/blob/main/notes/llm-inference-intro-p1.md#how-much-memory-is-needed-to-decode). As the sequence length and number of batch gets bigger, we can also split KV Cache to each GPU device. The key insight is splitting memory in multiple GPUs gives us more memory capacity to either use bigger models or use larger batch/sequences which increases throughput.

However this comes with tradeoff. The more you split, the more you need to communicate. Unless it is data parallel (independent data processed in each GPU rank), you eventually need to communicate with other GPU devices in order to get the global result.

Now that we've went through the fundamental tradeoff, we will look at different kinds of Parallelisms used in Inference.

### Overview of 5D Parallelism

If only think about hidden state of Transformer block, there are four dimensions that can be parallelized. This is because Transformer layer has $L$ layers operated on tensor of shape $[B, S, D]$ where $B$ is batch, $S$ is sequence length, and $D$ is the hidden dimension of each token.

Different Parallelism techniques are just splitting or sharding different dimensions:
Tensor Parallelism shards hidden dimension $D$ (or head dimension $H$ in MHA)
Data Parallelism divides data (batch in the context of LLM) $B$
Pipeline Parallelism splits layers $L$
Context Parallelism splits sequence $S$

There is also a fifth dimension to split, which is architecture-specific. For MoE(Mixture-of-Experts) models, only for FFNs, we can split the FFN weights into multiple GPUs. This method is called expert parallelism.

> ![Question] Why not Sequence Parallelism?
> For people who are familiar to parallelism in training, you might wonder why sequence parallelism is not mentioned. TODO: add reason
### TP (Tensor Parallelism)

Tensor Parallelism, or TP, is one of the most widely used parallelism strategies in LLM inference, especially in single-node multi-GPU serving (we will see what _node_ means later in this post).

At a high level, TP makes multiple GPUs behave like one larger device for a single model replica. Instead of placing the entire model on every GPU (this is DP), TP shards large tensors inside the model across multiple GPUs. Each GPU, often called as _rank_, stores only a slice of the relevant weights and computes only the corresponding slice of the operation.

The number of GPUs participating in this tensor-parallel group is called `tp_size`.

For example, if `tp_size = 2`, then one model replica is split across two ranks:

```
TP group = [rank0, rank1]
```

Each rank holds different shards of the model weights. These shards are not independent models but rather they form one logical model together.

### Column Parallelism and Row Parallelism

The representative case in TP is when its used on linear layers in Transformer architecture which would be QKV projection in Self Attention and gated/up projection in FFN. Megatron-LM popularized two core sharding patterns for linear layers in Transformer blocks which is: column parallelism and row parallelism.

![Pasted image 20260529120943](../../assets/notes/tp/tp-1.png)
Figure. Column parallelism(left) and All Gather communication (right) (credit: https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/tp.html)

Let's first look at column parallelism. As an illustrative example, suppose we want to compute a matrix multiplication:

```
X [B, H] @ W [H, O] -> Y [B, O]
```

In column parallelism, the weight matrix is split along the output dimension:

```
W = [W0, W1]
```

Each rank computes a different slice of the output:
```
rank0: X @ W0 -> Y0
rank1: X @ W1 -> Y1
```

The full output is obtained by **concatenating** these independent slices (see the image above):
```
Y = concat(Y0, Y1)
```

This communication pattern is called **all-gather** ("gathering up") when every rank needs the full concatenated output.

![Pasted image 20260529121531](../../assets/notes/tp/tp-2.png)
Figure: Row Parallelism and All Reduce communication(Rigth) (credit: https://lightning.ai/docs/pytorch/stable/advanced/model_parallel/tp.html)

In row parallelism, the weight matrix is split along the input dimension:

```
X = [X0, X1]
W = [W0, W1]
```

Each rank computes a partial contribution to the same shape as output:

```
rank0: X0 @ W0 -> partial Y
rank1: X1 @ W1 -> partial Y
```

These partial results have the same shape as output so they must be summed:

```
Y = Y0 + Y1
```

This communication pattern is called all-reduce.

> ![note] Note
> For now, think of All-Reduce as summing each GPU's local results and copying it to each of them and All-Gather as concatenating local results and adding it to each of the GPUs. I am planning to write on how these communications happen internally (in NCCL) in another note.

### Column Parallel and Row Parallel in Transformer Block

So how does column parallel and row parallel actually work in the context of Transformer block?

**Self Attention Layer**

Each attention block in Transformer does QKV projection -> Attention computation -> Output Projection.

QKV Projection is usually column-parallel. Since $W_{Q,K,V} = [H, (num q heads + 2 * num_kv_heads) * head dim]$, by sharding this column-wise, each GPU rank produces a subset of attention heads.

Since Multi-Head Attention computes attention per head independently, we can do the Attention computation per rank without all-gather communication.

After Attention operation, we use row-parallel on each head's attention output with $W_O$ $[num heads * headdim, H]$. So we shard $W_O$ in terms of heads. Since each rank outputs a partial output of heads they are in charge, we need to do an All-Reduce communication among ranks to end up having the complete hidden state.

**FFN Layer**
Many modern MLP works with gated projection, up projection, and down projection, where we gate project the input and imply activation function. We also up project the input. Then we multiply both and then down project it.

The `gate_proj` and `up_proj` are usually column-parallel. This is because usually the hidden state in FFN usually expands into a larger intermediate dimension.* For example Qwen3 8B's hidden state is 4,096 while its FFN intermediate size is 12,288(x3). 

$W_{gate} [H, FFN_H]$
$W_{up} [H, FFN_H]$ where $FFN_H > H$ 

Then gate projected and activated and the up projected are multiplied rank-locally. `down_proj` is row-parallel because it reduces the FFN intermediate activation to the original hidden state. Each rank output a partial output of partial hidden dimension so we do an All-Reduce communication among ranks to end up having the complete hidden state.

$W_{down} [FFN_H, H]$

*This is not always true. For MoE architecture, the intermediate size of each expert's FFN may be smaller. But for dense models, this is usually the case.


You can generally see a pattern in both layers which uses column-wise and do independent operation, then row-wise and communicate. You can think of this as an optimization trick. By interleaving one after another, it removes unnecessary All-gather communication after column parallel, reducing the amount of communication needed.

![Pasted image 20260529122748](../../assets/notes/tp/tp-3.png)
Figure. Column-wise then row-wise

### Parallelizing Embedding and LMHead

While Transformer blocks take up most of the weights, TP isn't only used in Transformer layers. It is also frequently used to shard large vocab embeddings and LMHeads to each rank.

**Vocab Parallel Embedding**

Instead of every rank storing the full token embedding table with huge vocab size,

```
embedding weight: [vocab_size, hidden_size]
```

Each rank stores only a slice of the vocabulary (row-wise shard). For example if `vocab_size = 1000`:

```
rank0: tokens 0 ~ 499
rank1: tokens 500 ~ 999
```

> ![Note] Note
> Row wise shard is not the same as Row Parallelism. Row Parallelism and Column Parallelism are specific techniques used when sharding matrix multiplication (projection) while embedding and LMHead work as lookup table for a given input.

When a token belongs to a rank’s vocabulary range, that rank looks up the embedding. Other ranks produce zeros for that token. Then the ranks communicate All-reduce to recover the correct embedding output. This process is often called vocab parallel embedding.

**Vocab Parallel LM Head**

The LM head, which is a linear layer that is ran after the transformer block loop is finished, can also be tensor-parallelized. The LM head maps the final hidden state to vocabulary logits:

```
hidden_states [B, S, H] @ lm_head [H, V] -> logits [B, S, V]
```

Just like we saw in Vocab Parallel embedding, we shard the vocab size but since the shape is opposite ($[H, V]$) we shard column-wise.

Each rank computes logits for only part of the vocabulary. Example with `vocab_size=1000`:

```
rank0: tokens 0 ~ 499
rank1: tokens 500 ~ 999
```

So to summarize, tensor parallelism can be thought of a broad strategy of splitting one model replica across multiple ranks. Column parallelism, row parallelism, vocab-parallel embedding, and vocab-parallel LM head are all specific ways TP is applied to different layers of the model.

While Tensor Parallelism allows us to avoid duplicate model and activation weights, communication overhead is added. Especially as `tp_size` gets bigger the overhead increases. Therefore TP requires high speed of network communication to be performant and worth using. Usually TP is used in Single-node with high intra connects such as NVLink. We will talk more about what these are in single/multi-node section.

### Case Study: Qwen3 TP in vLLM

vLLM also explicitly mentions that it adpots the sharding techniques introduced in Megatron-LM as well. (https://vllm.ai/blog/2025-02-17-distributed-inference).

Let's walk through from token embedding to sampling only focusing on how TP is sharded. Assume we had 4 GPUs in one node and used the following command:
```python
vllm serve # qwen3, tp=4
```

**Vocab Parallel Embedding**

For embedding, Qwen3 inherits [VocabParallelEmbedding](https://github.com/vllm-project/vllm/blob/c08ebebf30cdc50ddf43ed8db344b4c69028d296/vllm/model_executor/layers/vocab_parallel_embedding.py#L192) from 
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/vocab_parallel_embedding.py#L192 and shards the `vocab_size` (152,064) into the size of TP world size.

https://github.com/vllm-project/vllm/blob/1521173c170f395b697bade2339c7946a68aa654/vllm/model_executor/layers/vocab_parallel_embedding.py#L246
```python
tp_rank = get_tensor_model_parallel_rank()
```
This gets the rank number of GPU Device. _rank_ is the local index of the ProcessGroup. Check Appendix A for more information.

https://github.com/vllm-project/vllm/blob/1521173c170f395b697bade2339c7946a68aa654/vllm/model_executor/layers/vocab_parallel_embedding.py#L247
```python
self.tp_size = get_tensor_model_parallel_world_size()
```

This gets the tp size config (e.g. if TP=4, tp_size=4)

https://github.com/vllm-project/vllm/blob/1521173c170f395b697bade2339c7946a68aa654/vllm/model_executor/layers/vocab_parallel_embedding.py#L260-L267
```python
        self.shard_indices = self._get_indices(
            self.num_embeddings_padded,
            self.org_vocab_size_padded,
            self.num_embeddings,
            self.org_vocab_size,
            tp_rank,
            self.tp_size,
        )
```

Internally this shards(`divide(self.num_embeddings_padded, self.tp_size)`) the vocab dimension into `tp_size`.

Since vocab is a giant matrix of $[V, H]$ where $V$ is vocab size and $H$ is the hidden dimension, we shard this row-wise.

For example if TP=4 then each rank divides row-wise - $[V/4, H]$ each. Since it used row parallelism, for each token, the GPU that held the vocab of that token id will output $[1,H]$ and other GPUs will output nothing (0). After this process, we need all GPUs to have the same information($[1,H]$) to proceed the next layer so we use all-reduce (0 + 0 + 0 + H) to spread $[1, H]$.

**QKV Parallel Linear**

In the decoder layers (or for each single transformer block) we first shard the Attention heads. For Q, we divide the head row-wise (Attention Head TP).

```python
class QKVParallelLinear(ColumnParallelLinear):
		# ...
		tp_size = get_tensor_model_parallel_world_size() if not disable_tp else 1
		self.num_heads = divide(self.total_num_heads, tp_size)
```

For K,V we use a seperate variable `total_num_kv_heads` and check whether TP size exceeds or not.

```python
		# ...
        if tp_size >= self.total_num_kv_heads:
	        # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
	        # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        # output (q_proj, k_proj, v_proj)
        self.output_sizes = [
            self.num_heads * self.head_size * tp_size,  # q_proj
            self.num_kv_heads * self.head_size * tp_size,  # k_proj
            self.num_kv_heads * self.v_head_size * tp_size,  # v_proj
        ]
```

Since Qwen3 uses GQA(Grouped-Query Attention), it uses the same KV for multiple Q(e.g. 1 KV shared among 8 Q). So for KV, we may split or sometimes duplicate number of KV heads.

If KV heads are greater or equal to the TP rank size, it does shard row-wise like Q head but since Qwen3 uses GQA(Grouped-Query Attention), KV heads may be smaller than TP rank size and in that case we duplicate the KV heads to ranks.

For example, if `tp_size` is 4, Q was $[B, 4, H]$, and KV was $[B,2,H]$ each GPU gets $[B,1,H]$ with two GPUs copying $[B,1,H]$.(TODO: 이걸 어케 설명해야되냐)

Note that on the replicating case, we are not sharding the heads, which saves the KV heads in duplicate so we don't utilize the 이점 of TP in this part. This will be addressed again later.

So each rank gets partial hidden dimension of Q heads and partial or duplicate KV heads.

We skip all-gather because we will conduct a same size row parallel on it.


**RowParallelLinear**

```python
class RowParallelLinear(LinearBase)::
		# ...
		# input_size is the first dimension (row) of the weight matrix
		self.input_size_per_partition = divide(input_size, self.tp_size)
	# ...
	def forward(
	# ... (e.g. matrix multiply)
	if self.reduce_results and self.tp_size > 1:
		# All-Reduce
		output = tensor_model_parallel_all_reduce(output_parallel)
	else:
		output = output_parallel
```

As you can see, we only shard the weight matrix $W_O$ since the input tensors are already sharded from qkv projection. After we matmul the attention score with output matrix, we do an all-reduce communication, summing the result of each local rank.

**MergedColumnParallelLinear and RowParallelLinear**

```python
class Qwen2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
```

Again we can see a similar pattern in the FFN layer (Qwen3MLP inherits Qwen2MLP directly) where up and gate projection uses column parallel and down projection uses row parallel.

> [!note] MergedColumnParallel vs QKVParallelLinear
> Why use `QKVParallelLinear` for QKV projection, but
> `MergedColumnParallelLinear` for the MLP layer?
>
> `MergedColumnParallelLinear` is a generic fused column-parallel linear layer.
> It concatenates multiple projection weights along the output dimension and
> shards each projection independently when loading weights. This works well for
> MLP projections such as `gate_proj` and `up_proj`, because they have the same
> intermediate size and can be sharded by output features (hidden dimension).
>
> QKV projection also concatenates multiple projections, but attention has extra
> structure - Q, K, and V are organized by heads, Q and KV may have different
> numbers of heads in GQA/MQA/MLA-style models, and KV heads may need to be
> replicated when the tensor-parallel size is larger than the number of KV heads.
> 
> Therefore vLLM uses the specialized `QKVParallelLinear`, which reuses the
> column-parallel forward path but implements attention-specific sharding and
> weight-loading logic.

**ParallelLMHead**

```python
if get_pp_group().is_last_rank:
    if config.tie_word_embeddings:
        self.lm_head = self.model.embed_tokens
    else:
        self.lm_head = ParallelLMHead(...)
```

```python
class ParallelLMHead(VocabParallelEmbedding):
# ...
```

After all decode layers are passed through, we shard LMHead (it inherits VocabParallelEmbedding) as well in the similar manner of embedding parallel.

### DP (Data Parallelism)

DP is another widely used method in Inference as well as TP. In fact these two are usually the most frequently used (either TP only, DP only, or both) option.

### PP (Pipeline Parallelism)


### CP (Context Parallelism)


### EP (Expert Parallelism)


## Single-Node Strategies vs Multi-node Strategies


### Scaling to Multi-node GPU Settings


## Case Study: Qwen3 in vLLM





## Appendix A. Distributed System Glossary

There are some lingos used in the distributed field, mostly inspired from MPI library. I will write only the vocabs that may feel unfamiliar.

### World Size

`world_size` = total processes in the job = total GPUs (or other devices) working in parallel.

In distributed training and parallelism _world size_ is the total number of processes (usually one per GPU/accelerator) that are participating in the job. This number directly represents the degree of parallelism.

The name comes straight from MPI (Message Passing Interface) which is the long standing standard for high performance distributed computing.

### Rank

Rank is a unique identification number each process gets from `0` to `world_size - 1`. Since each GPUs need to work on different parts of data (in a SPMD manner) we use rank number to make each GPU work on different parts.

### Sharding vs Splitting

### GroupCoordinator

GroupCoordinator is a fundamental class which manages the GPU ranks in the world.

```python
class GroupCoordinator:
    """
    PyTorch ProcessGroup wrapper for a group of processes.
    PyTorch ProcessGroup is bound to one specific communication backend,
        e.g. NCCL, Gloo, MPI, etc.
    GroupCoordinator takes charge of all the communication operations among
        the processes in the group. It manages both CPU and device
        communication.
    """

    # available attributes:
    rank: int  # global rank
    ranks: list[int]  # global ranks in the group
    world_size: int  # size of the group
    # difference between `local_rank` and `rank_in_group`:
    # if we have a group of size 4 across two nodes:
    # Process | Node | Rank | Local Rank | Rank in Group
    #   0     |   0  |  0   |     0      |       0
    #   1     |   0  |  1   |     1      |       1
    #   2     |   1  |  2   |     0      |       2
    #   3     |   1  |  3   |     1      |       3
    local_rank: int  # local rank used to assign devices
    rank_in_group: int  # rank inside the group
    cpu_group: ProcessGroup  # group for CPU communication
    device_group: ProcessGroup  # group for device communication
    # device communicator (if use_device_communicator=True)
    device_communicator: DeviceCommunicatorBase | None
    mq_broadcaster: Any | None  # shared memory broadcaster
```




## Reference


