# DFlash, DSpark, and DFlash2: How Diffusion Models Are Reshaping Speculative Decoding

Diffusion-based drafting has become an increasingly prominent direction in speculative decoding. DFlash and related methods such as DSpark and DFlash2 predict several future positions together, using information from a larger target model. For anyone following how we make language models faster, this raises an interesting question: what makes parallel drafting effective, and how does it differ from autoregressive draft models such as EAGLE-3?

In this note, we'll begin with how DFlash uses target hidden states to predict a block of tokens. We'll follow its inputs, attention layers, sampling, and verification through one decoding round before looking at the problems DSpark and DFlash2 address. After that, I'll share observations from DFlash2 inference traces and explain what those measurements tell us about candidates, selection, and rejected proposals.

The article has five main parts:

1. [DFlash](#how-dflash-works): follow one round from context inputs to verified output.
2. [DSpark](#how-dspark-works): add predecessor-dependent proposals and choose a verification prefix.
3. [DFlash2](#how-dflash2-works): mix neighboring representations and select a path through candidates.
4. [Comparison](#comparing-dflash-dspark-and-dflash2): put the changes and reported results side by side.
5. [Experiments](#inspecting-dflash2s-traces): use traces to separate candidate quality, selection, and prefix survival.

## Brief review of speculative decoding

Speculative decoding is covered in a lot of literature, but let's briefly go over the idea we need for this walkthrough.

A large language model normally produces a distribution for one next token per decoding pass. A smaller draft model can cheaply propose several future tokens, which the larger model processes together. We call the larger model the *target*, since its output distribution is what we want generation to follow.

The target checks proposals in order and retains an accepted prefix. At the first rejection, later proposals are discarded and a replacement is selected. If every proposal is accepted, the target supplies an additional continuation token. This arrangement is commonly called *draft-then-verify*.

For greedy decoding, verification compares proposals with the target's highest-scoring predictions. For sampling, an acceptance rule and a replacement distribution account for probabilities from both models. We will work through those calculations after examining how DFlash produces proposals.

Why can doing extra draft work make generation faster? A target pass can confirm several new tokens instead of only one. The useful accounting is:

$$
\text{average time per new token}
\approx
\frac{\text{draft time}+\text{verification time}+\text{other round costs}}
     {\text{average new tokens committed per round}}.
$$

Here, committed output includes accepted proposals and a target-generated continuation, but excludes a known token already present at round entry. A better drafter can increase output per round, while a cheaper drafter or a smaller verification workload can reduce round time. We need both sides of this expression when interpreting a speedup.

For a broader introduction, I found these explanations useful: [Leonie Monigatti's speculative decoding overview](https://leoniemonigatti.com/blog/speculative-decoding.html) and [JW Labs' first-principles walkthrough](https://jwlabs.vercel.app/post/speculative-decoding-first-principles).

## How DFlash works

DFlash is a speculative decoding method that uses target hidden states as context, as EAGLE-style drafters do, but predicts several token positions in one parallel forward pass. In the configuration we follow, a known token starts a block and every remaining position is filled with a special mask token marking an unknown token to predict. This is the block-diffusion-style input used by the drafter. [DFlash paper](https://arxiv.org/abs/2602.06036)

A known token at the beginning of a block is called its *anchor*. With block length $T$, the anchor occupies one position and $T-1$ masks occupy the rest. The anchor participates in computation, while mask positions produce proposals.

Let's use an example where the target has processed 100 tokens. These include prompt tokens and generated tokens already passed through the target. Their attention keys and values, which we will explain in the projection section, are stored for reuse in its *KV cache*.

The target's output at position 99 supplies a distribution for position 100. Selecting a token from that distribution gives us a confirmed token ID, but the target has not processed that ID as input yet. It becomes our anchor:

```text
Position:       0 ........................ 99 | 100
Confirmed:     [      processed tokens       ]| [anchor]
Target cache:  [      saved K/V              ]|
```

With $T=8$, DFlash predicts seven positions after the anchor. Suppose verification accepts two proposals and rejects the third:

```text
Draft input:    anchor  MASK       MASK       MASK       ...
Proposal:       anchor  proposal₁  proposal₂  proposal₃  ...
Verification:             accept     accept     reject
New sequence:   anchor  proposal₁  proposal₂  continuation
```

The target has processed the old anchor and accepted proposals. The newly selected continuation has not been processed, so it becomes the next anchor. The following round constructs another anchor-and-mask block from that position.

This is the overall process. So what happens inside a draft forward pass, and how does it produce seven proposals together?

We will use the following symbols. Shapes follow the Qwen3-style implementation with matching target and draft hidden width; checkpoint configuration determines layer and head counts.

| Symbol | Meaning |
|---|---|
| $B$ | Number of sequences; our worked example uses one |
| $L$ | Total processed context length, initially 100 |
| $L_{\text{new}}$ | Context positions newly supplied to a draft call |
| $T$ | DFlash block length including its anchor, here 8 |
| $D$ | Number of proposals, $T-1=7$ in this DFlash example |
| $H$ | Hidden-vector width |
| $N_h$ | Number of query heads |
| $N_{kv}$ | Number of key/value heads |
| $d_h$ | Width of one attention head |
| $N_s$ | Number of selected target layers |

The [interactive decoding example](../../viz/dflash/dflash.html) can be read alongside this walkthrough if it is available in your local checkout.

### 1. Prepare context and block inputs

There are two inputs passed to the draft model: target features describing processed context, and embeddings for its current anchor-and-mask block.

#### Input 1. Target features and projected context

Before decoding begins, the target processes prompt tokens, a step called *prefill*. We also ask it to return hidden states, meaning intermediate vectors produced by its layers:

```python
target_output = target(
    input_ids,
    past_key_values=target_cache,
    use_cache=True,
    output_hidden_states=True,
    logits_to_keep=1,
)

anchor_token = sample(
    target_output.logits[:, -1],
    temperature,
    top_p,
    top_k,
)
```

Here, output logits are vocabulary scores used to select the first generated token. `logits_to_keep=1` requests scores only for the final prompt position. Earlier prompt positions still pass through the target and contribute hidden states and K/V.

DFlash selects hidden outputs from several target layers and concatenates their features for each token. For example, selecting five layers gives:

```python
selected_states = [
    target_output.hidden_states[layer_id + 1]
    for layer_id in target_layer_ids
]

target_features = torch.cat(selected_states, dim=-1)
# [B, L_new, N_s * H]
```

The offset of one accounts for the embedding output included in the returned hidden-state tuple. During the first round, $L_{\text{new}}=L$ because no target context has been added to the draft cache yet.

Intuitively, these vectors let the drafter read context representations already computed by the larger model. We combine selected layers through a learned matrix multiplication, called a *linear projection*, and normalize the result:

```python
target_hidden = self.hidden_norm(self.fc(target_features))
# [B, L_new, H]
```

The raw concatenated features and the projected context have different widths. The draft model receives concatenated features, and its forward pass prepares `target_hidden` before entering decoder layers.

Each layer receives these same projected context vectors, with its own key and value projections. For later rounds, we supply only features newly produced by target verification. Previously projected context K/V remains in the draft cache. We will follow that cache update after sampling and verification.

#### Input 2. The known token and masked positions `[B, T, H]`

At the start of each round, we have one confirmed token that the target has not processed yet. We place this token at the beginning of our draft block and call it the *anchor token*.

With block size $T=8$, our input contains one anchor and seven unknown positions:

```text
Position:     100       101       102       ...       107
Input:      [anchor]  [MASK]    [MASK]      ...      [MASK]
```

Here, positions 0 through 99 contain the prompt and any generated tokens already processed by the target. Their keys and values are saved in the target cache. The anchor at position 100 has been selected from the last processed position's output, but it has not passed through the target as input yet.

Each `[MASK]` marks a position we want to predict. The anchor participates in the forward pass, but we already know its token ID, so we only sample predictions for the remaining $T-1$ positions.

To turn these IDs into vectors, DFlash looks up their entries in the target model's embedding table:

```python
noise_embedding = F.embedding(
    block_token_ids,
    target.get_input_embeddings().weight,
)
# [B, T, H]
```

An embedding table stores one learned vector per token ID. Looking up eight IDs gives us eight vectors of width $H$.

The reference implementation calls this input `noise_embedding`. Here, unknown positions contain mask embeddings rather than Gaussian noise. This follows the block-diffusion formulation, where a model learns to predict tokens at corrupted positions.

![Anchor and masked positions in a DFlash block](../assets/notes/dflash2/dflash2-2.png)

All seven masks initially have identical embeddings. So how can DFlash predict different tokens for them? Their positions differ, and position information enters attention through rotations applied to queries and keys. We will follow that operation below.

We now have two inputs:

```text
target_hidden:    features describing processed context
hidden_states:   embeddings for the anchor and masked positions
```

Let's look at how an attention layer uses them. Code excerpts below simplify the full-attention DFlash path for one sequence, without sliding-window attention. Shared context and draft hidden width are assumed, as in the Qwen3-style implementation used here.

### 2. Run the draft model

Both inputs are ready. We can now follow one draft layer from its query, key, and value projections through attention and its output update. Later layers repeat this computation using updated block representations.

#### QKV projection and transpose

Attention updates each block position by letting it read information from processed context and other positions inside its block.

To do this, DFlash transforms input vectors into queries, keys, and values. Queries determine what information a position looks for. Keys are compared with those queries to calculate attention scores, while values contain information combined into each output.

These transformations are learned linear projections, implemented as matrix multiplications.

##### Query projection

We first normalize block representations using RMSNorm, which adjusts their scale using the root mean square of their elements and learned scaling weights.

The query projection produces a vector for each attention head:

```python
hidden_states = self.input_layernorm(hidden_states)

q = self.q_proj(hidden_states)
# [B, T, N_h * d_h]

q = q.view(B, T, N_h, d_h)
q = self.q_norm(q).transpose(1, 2)
# [B, N_h, T, d_h]
```

Here, $N_h$ is the number of query heads, and $d_h$ is the width of each head. Multiple heads allow a position to calculate separate attention patterns.

The reshape separates heads from their features. Transposing gives us `[batch, heads, positions, head_dim]`, the layout used by attention.

Notice that queries contain only $T$ positions. We are updating representations for the current block. Processed context provides information those positions can read.

##### Key and value projection

For keys and values, we project both inputs:

```python
k_context = self.k_proj(target_hidden)
v_context = self.v_proj(target_hidden)

k_block = self.k_proj(hidden_states)
v_block = self.v_proj(hidden_states)
```

Within this layer, context and block use the same key projection and the same value projection. Their inputs differ: context projections receive target features, while block projections receive current block representations.

This also explains where draft context K/V comes from. The target supplies hidden-state vectors. Each draft layer applies its own projection weights to those vectors and stores the resulting keys and values for reuse.

We concatenate newly computed context and block entries along the position dimension:

```python
k = torch.cat([k_context, k_block], dim=1)
v = torch.cat([v_context, v_block], dim=1)

k = k.view(B, new_context_length + T, N_kv, d_h)
v = v.view(B, new_context_length + T, N_kv, d_h)

k = self.k_norm(k).transpose(1, 2)
v = v.transpose(1, 2)
```

Here, $N_{kv}$ is the number of key/value heads.

During our first draft call, all 100 processed positions arrive as new context:

```text
Query:  [B, N_h,    8, d_h]
Key:    [B, N_kv, 108, d_h]
Value:  [B, N_kv, 108, d_h]
```

For later rounds, previously computed context K/V remains in a cache, meaning we save those tensors and reuse them. Only newly processed context needs projection.

After combining cached and new entries, attention reads:

```text
Previously cached context
    + newly supplied context
    + current draft block
```

If $L$ is total processed context length, attention has $L+T$ key/value positions available, even when this call receives only a few new context positions.

##### Sharing keys and values across query heads

Query heads can share key/value heads. This arrangement is called *grouped-query attention*, or GQA.

For example, with 32 query heads and eight KV heads, each group of four query heads reads one shared K/V head. Each query head still produces its own attention scores because its query vectors differ.

Conceptually, we could repeat KV heads to make this mapping explicit:

```python
groups = N_h // N_kv

k_for_queries = k.repeat_interleave(groups, dim=1)
v_for_queries = v.repeat_interleave(groups, dim=1)
```

An attention backend can handle this sharing without explicitly creating repeated tensors.

#### Applying position information

Our context occupies positions 0 through 99, while the draft block occupies positions 100 through 107:

```text
Context keys:   0, 1, 2, ... , 99
Block keys:     100, 101, ... , 107
Block queries:  100, 101, ... , 107
```

DFlash rotates queries and keys according to their positions before comparing them. These position-dependent rotations are called *Rotary Position Embeddings*, or RoPE.

This gives attention a way to distinguish positions and account for their relative distance. Two masks can begin with identical embeddings but produce different rotated queries and keys because they occupy different positions.

In code:

```python
cos, sin = position_embeddings
q, k = apply_rotary_pos_emb(q, k, cos, sin)
```

Queries receive rotations for block positions. Newly computed keys receive rotations for supplied context and block positions.

Cached context keys already have their positional transformations. We combine them with newly computed entries through the cache update:

```python
k, v = past_key_values.update(
    k,
    v,
    self.layer_idx,
    cache_kwargs,
)
```

We now have queries for eight block positions and keys and values covering all available context plus those eight positions.

#### Bidirectional attention inside the block

An ordinary autoregressive model restricts a position to reading itself and preceding positions. This restriction is called *causal attention*.

DFlash allows block positions to read representations on either side of them. This is *bidirectional attention*.

For our example:

```text
                              KEY / VALUE POSITIONS

                    Processed context             Draft block
                      0 ... 99          anchor   mask₁   mask₂  ...  mask₇

Query at anchor          ✓                ✓       ✓       ✓          ✓
Query at mask₁           ✓                ✓       ✓       ✓          ✓
Query at mask₂           ✓                ✓       ✓       ✓          ✓
...
Query at mask₇           ✓                ✓       ✓       ✓          ✓
```

Later block positions still contain mask-based representations. Actual future token IDs have not been supplied.

##### Query-key computation

For each query head, we compare queries with keys using a matrix multiplication:

$$
S=\frac{QK^\top}{\sqrt{d_h}}.
$$

Dividing by $\sqrt{d_h}$ controls score scale as head width changes.

With eight query positions and 108 key positions, scores have shape:

```text
[B, N_h, 8, 108]
```

Each row contains scores for one block position against all available keys.

For example, the first masked position scores 100 context positions, the anchor, and seven masked positions.

##### Attention weights and the value sum

We convert each score row into nonnegative weights that sum to one. This operation is called *softmax*:

$$
W_{t,j}
=
\frac{\exp(S_{t,j})}
{\sum_m \exp(S_{t,m})}.
$$

Weights retain shape `[B, N_h, T, L+T]`.

For each block position, we use its weights to calculate a weighted sum of value vectors:

$$
O_t=\sum_{j=0}^{L+T-1}W_{t,j}V_j.
$$

The tensor shapes make this easier to follow:

```text
Attention weights:  [B, N_h, T,     L + T]
Values:             [B, N_h, L + T, d_h]
Output:             [B, N_h, T,     d_h]
```

For grouped-query attention, the values shown here use the query-to-KV head mapping explained above.

Although context can contain thousands of positions, we still obtain only $T$ output positions because we supplied $T$ queries.

The combination of score scaling, softmax, and weighted value summation is called *scaled-dot product attention*, or SDPA. The reference implementation delegates it to an attention function:

```python
attn_output, attn_weights = ALL_ATTENTION_FUNCTIONS["sdpa"](
    self,
    q,
    k,
    v,
    attention_mask,
    dropout=0.0,
    scaling=self.scaling,
    **kwargs,
)
```

These equations describe the computation. Optimized kernels can perform it without storing a complete score or weight matrix.

#### Merge heads and finish the layer

We join outputs from all query heads and project them back to hidden width. The SDPA wrapper used here returns positions before heads, so its output can be reshaped directly:

```python
attn_output = attn_output.reshape(B, T, N_h * d_h)
attn_output = self.o_proj(attn_output)
# [B, T, H]
```

The layer adds this update to its saved input. Adding a computed update to an earlier representation is called a *residual connection*.

A second normalized transformation uses a feed-forward network, also called an MLP, which transforms each position independently:

```python
hidden_states = residual + attn_output

residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)

hidden_states = residual + hidden_states
```

Nothing unusual happens in this part of vanilla DFlash. It follows the familiar attention, residual, normalization, and MLP structure.

#### What changes as layers go deeper?

Each layer returns updated block representations of shape `[B, T, H]`. These become input to the next layer.

Projected target features are supplied unchanged across layers:

```python
target_hidden = self.hidden_norm(self.fc(target_features))

for layer in self.layers:
    hidden_states = layer(
        hidden_states=hidden_states,
        target_hidden=target_hidden,
        past_key_value=draft_cache,
        position_embeddings=position_embeddings,
    )
```

However, each layer has its own projection weights. The same target features produce different context K/V in different draft layers.

We can follow both inputs separately:

```text
Block:
    embeddings → layer 1 output → layer 2 output → ...

Target features:
    supplied to every layer
    projected with that layer's own K/V weights
```

After the final layer and output RMSNorm, DFlash returns `[B, T, H]`.

### 3. Produce draft tokens

We already know the anchor token, so we exclude its output:

```python
draft_hidden = draft_hidden[:, 1:, :]
# [B, T - 1, H]
```

For each remaining position, we need a score for every vocabulary token. DFlash obtains those scores, called *logits*, using the target model's output projection:

```python
draft_logits = model.compute_logits(
    draft_hidden,
    target.lm_head,
)
# [B, T - 1, vocab_size]
```

The helper also applies any configured logit transformations.

#### Greedy decoding

One option is to choose the highest-scoring token at every position. This is called *greedy decoding*:

```python
draft_tokens = draft_logits.argmax(dim=-1)
# [B, T - 1]
```

All seven proposals come from one draft forward pass.

#### Sampling

We can also draw tokens from probability distributions instead of always choosing the largest score.

For temperature $\tau>0$, logits become probabilities through:

$$
q_i(v)
=
\frac{\exp(z_{i,v}/\tau)}
{\sum_u\exp(z_{i,u}/\tau)}.
$$

Temperature changes how concentrated each distribution is. Smaller positive values favor high-scoring tokens more strongly.

The implementation also supports restricting candidates to the highest-scoring $k$ tokens, called *top-k sampling*, or retaining high-probability tokens until their cumulative probability reaches a chosen threshold, called *top-p sampling*.

```python
draft_probs = _sampling_probs(
    draft_logits,
    temperature,
    top_p,
    top_k,
)

draft_tokens = _sample_probs(draft_probs)
```

We retain `draft_probs` because verification needs to know how much probability the drafter assigned to its proposals.

In vanilla DFlash, token draws at different positions are independent given these distributions. Block representations have already interacted through attention, but sampling the first proposal does not trigger another draft forward pass to revise the second.

We replace masks with sampled token IDs:

```python
block_token_ids[:, 1:] = draft_tokens
```

Our block now contains an anchor and seven actual proposals.

#### Remove temporary draft K/V

During drafting, each layer's cache contains context entries followed by temporary entries for the current block:

```text
Context positions 0 ... 99 | block positions 100 ... 107
```

The implementation crops this cache back to the beginning of the block:

```python
_crop_to(draft_cache, start)
```

With `start = 100`, context positions 0 through 99 remain.

Why remove block K/V? Those entries came from the anchor and mask-based representations used to produce this proposal. Verification will give us target features for confirmed tokens, which supply reusable context in the next round.

Returned draft representations remain available for output projection and sampling. In the reference implementation, cropping happens immediately after the draft forward pass, before computing proposal logits.

### 4. Verify proposals and begin the next round

The target processes the anchor and proposed token IDs together:

```python
output = target(
    block_token_ids,
    position_ids=block_position_ids,
    past_key_values=target_cache,
    use_cache=True,
    output_hidden_states=True,
)
```

Cached context covers positions 0 through 99. New inputs occupy positions 100 through 107.

Target attention remains causal, so each position reads preceding context and earlier positions within the block.

#### Which output verifies which proposal?

An output at one position predicts the next token:

| Target input | Its output predicts |
|---|---|
| Anchor | First proposal |
| First proposal | Second proposal |
| Second proposal | Third proposal |
| … | … |
| Seventh proposal | An additional token after the block |

We use the first seven output distributions to verify proposals. The final distribution supplies an additional token when all proposals are accepted.

```python
proposal_logits = output.logits[:, :-1, :]
bonus_logits = output.logits[:, -1, :]
```

#### Greedy verification

For greedy decoding, we compare proposals with the target's highest-scoring predictions:

```python
target_tokens = output.logits.argmax(dim=-1)

matches = (
    block_token_ids[:, 1:]
    == target_tokens[:, :-1]
)

accepted = (
    matches.to(torch.int32)
    .cumprod(dim=-1)
    .sum(dim=-1)
    .item()
)

continuation_token = target_tokens[:, accepted]
```

The cumulative product counts only consecutive matches from the beginning:

```text
Proposal position:        first  second  third  fourth  ...
Matches target:             1      1      0       1     ...
Accepted prefix:            1      1      0       0     ...
```

After a mismatch, later target predictions depend on a proposal we will discard. We continue generation from the first disagreement.

If two proposals match, the output at the second proposal supplies our continuation token. If all seven match, the final output supplies it.

#### Verification with rejection sampling

For sampled proposals, verification must account for probabilities from both models.

Let $q_i$ be the distribution used to sample proposal $i$. Let $p_i$ be the target distribution at that position, conditioned on preceding accepted tokens.

A proposed token is accepted with probability:

$$
\alpha_i
=
\min\left(
1,
\frac{p_i(\text{proposed token})}
     {q_i(\text{proposed token})}
\right).
$$

This procedure is called *rejection sampling*.

If the target assigns at least as much probability to a token as the drafter does, we always accept that proposal. When draft probability is higher, we accept only a fraction of those proposals.

For example, a token with draft probability 0.5 and target probability 0.2 has acceptance probability:

$$
\alpha=\frac{0.2}{0.5}=0.4.
$$

The implementation first gathers probabilities for proposed token IDs:

```python
p = target_probs[:, :num_proposals].gather(
    -1,
    draft_tokens[..., None],
)[..., 0]

q = draft_probs.gather(
    -1,
    draft_tokens[..., None],
)[..., 0]
```

Both tensors have shape `[B, T-1]`.

We draw uniform random values and test acceptance:

```python
accepted_positions = torch.rand_like(q) * q < p

accepted = (
    accepted_positions.to(torch.int32)
    .cumprod(dim=-1)
    .sum(dim=-1)
    .item()
)
```

The comparison implements acceptance with probability $\min(1,p/q)$. As in greedy verification, we retain only an accepted prefix.

##### Sampling a replacement

At the first rejected position, we select a replacement using the positive difference between target and draft probabilities:

$$
r(v)
=
\frac{\max(p(v)-q(v),0)}
{\sum_u\max(p(u)-q(u),0)}.
$$

Let's use a small vocabulary:

| Token | Draft $q$ | Target $p$ |
|---|---:|---:|
| `cat` | 0.5 | 0.2 |
| `dog` | 0.3 | 0.6 |
| `bird` | 0.2 | 0.2 |

Accepted proposals contribute probability mass $\min(p(v),q(v))$. Subtracting that contribution from target probability leaves:

```text
                       cat    dog    bird
Positive difference:   0.0    0.3     0.0
```

For this example, a rejected proposal is replaced with `dog`.

The core calculation is:

```python
residual = (
    target_probs[0, accepted]
    - draft_probs[0, accepted]
).clamp_min(0)

residual = residual / residual.sum()
continuation_token = _sample_probs(residual[None])
```

The reference implementation includes handling for numerical edge cases.

Both `draft_probs` and `target_probs` must describe the actual sampling policies, including temperature and filtering. If every proposal is accepted, we sample an additional token directly from the target's final distribution.

#### Roll back target K/V and choose the next anchor

Suppose verification accepts two proposals and rejects the third:

```text
Position:     0 ... 99 | 100       101        102        103
Confirmed:   [prefix] | anchor   proposal₁  proposal₂  continuation
```

Target verification computed K/V for every input in the block. We remove entries for the rejected suffix, an operation called *cache rollback*:

```text
Before rollback:
    prefix | anchor proposal₁ proposal₂ proposal₃ ... proposal₇

After rollback:
    prefix | anchor proposal₁ proposal₂
```

The continuation token at position 103 has been selected but has not passed through the target. It becomes our next anchor.

```python
next_start = start + accepted + 1
# 100 + 2 + 1 = 103

_crop_to(target_cache, next_start)
```

A cache length of 103 retains positions 0 through 102.

This round adds three new tokens beyond the previously confirmed anchor: two accepted proposals and one continuation. If all seven proposals are accepted, it adds eight new tokens. These counts assume generation continues without reaching a stop token or output-length limit.

##### Prepare new context for the drafter

Verification also returns target hidden states for its input tokens. We keep features for the old anchor and accepted proposals:

```python
target_features = extract_context_feature(
    output.hidden_states,
    model.target_layer_ids,
)

target_features = target_features[:, :accepted + 1, :]
```

Why include the old anchor? This round was the first time it passed through the target. Its target features have not yet been incorporated into draft context.

With two accepted proposals, we retain three positions:

```text
old anchor + first accepted proposal + second accepted proposal
```

During the next draft call, each layer projects those features into context K/V and appends them to its existing cache.

The next block starts with our newly selected continuation token:

```text
Reusable context:
    processed prefix + old anchor + proposal₁ + proposal₂

New block:
    anchor + seven masks
```

Context now covers positions 0 through 102. The block occupies positions 103 through 110.

We can follow cache contents across the round:

| Point in the round | Target cache | Draft context cache |
|---|---|---|
| Before first draft call | Positions 0–99 | Empty |
| After drafting and temporary-block removal | Positions 0–99 | Positions 0–99 |
| After verification, before rollback | Positions 0–107 | Positions 0–99 |
| After accepting two proposals and rollback | Positions 0–102 | Positions 0–99 |
| Next draft call incorporates fresh target features | Positions 0–102 | Context extended through position 102 |

At every round, verification produces fresh target features for the old anchor and accepted proposals. The next draft call converts those features into reusable context K/V, while the newest confirmed token begins another block as its anchor.

### Training the drafter

We have followed how DFlash uses target features and an anchor-and-mask block to propose tokens. So how does training prepare these inputs? Unlike inference, where we extend a sequence round by round, training starts with a complete prompt and a response generated by the target model. We pass this sequence through the target to extract hidden states, using the same feature selection and projection described above. Target weights remain fixed during training, which is called *freezing* the target model.

We randomly choose anchor positions inside the response and construct a block from each one. The anchor keeps its actual token ID, while the remaining positions become masks. With a block size of eight, each block learns to predict seven response tokens. In simplified code:

```python
offsets = torch.arange(T, device=training_ids.device)
block_positions = anchor_positions[:, None] + offsets[None, :]

block_ids = torch.full_like(block_positions, mask_token_id)
block_ids[:, 0] = training_ids[0, anchor_positions]

labels = training_ids[0, block_positions[:, 1:]]
# Each masked position predicts the response token at that position.
```

Several blocks can share one forward pass, but each must read only context available at its own starting point. We enforce this with an attention mask, which specifies which positions a query can read. A block beginning at position 100 can read target features through position 99 and all positions inside its own block. It cannot read later target features or other draft blocks:

```text
Target context available to this block:  positions 0 ... 99
Draft input:                            anchor₁₀₀ MASK₁₀₁ ... MASK₁₀₇
Prediction targets:                     skipped   token₁₀₁ ... token₁₀₇
```

The draft layers compute outputs as in our inference walkthrough. Instead of sampling proposals for verification, training measures how much probability each masked position assigns to its correct response token. The negative log of that probability is called *cross-entropy loss*. DFlash gives earlier predictions greater weight because an early rejection prevents later proposals from being used. The anchor is excluded from this loss. [DFlash training procedure, §4.2](https://arxiv.org/html/2602.06036#S4.SS2)

Training updates draft-side weights, including context projection and decoder layers, while target weights and shared embedding and output-head weights remain frozen. There is no verification or cache-rollback loop in this training pass. During inference, the learned drafter produces proposals from confirmed context, and target verification decides how much of each block becomes output.

### Why extend DFlash?

We now know how DFlash drafts a block, how the target checks it, and how training constructs similar inputs. Before moving to newer methods, let's look at the decisions that remain after its parallel forward pass.

First, all vocabulary distributions are produced before any proposal is sampled. A position can read neighboring hidden representations through attention, but it cannot adapt its distribution to a neighboring token ID selected afterward. When several continuations are plausible, independent draws can combine choices that do not fit together. This motivates giving token selection access to the preceding actual choice.

Second, we always compute a whole block in the walkthrough, even though an early rejection makes later proposals unusable for output. Improving the final position helps only in rounds that reach it. Improving an early position can make several later proposals useful. This prefix structure connects prediction quality to accepted length.

Third, computing a proposal and verifying it are separate costs. A serving system can have many requests competing for target-model capacity. A long verification prefix may help one request while spending rows that could serve another. Whether an additional proposal is worth checking depends on its probability of contributing and the engine's cost of processing it.

These observations give us concrete questions for the next methods. Can a small module condition selection on earlier choices without repeating expensive draft layers? Can we estimate how much of a block deserves verification? And can we improve neighboring representations so useful candidates remain available later in the block?

DSpark starts with the first two questions. DFlash2 focuses on local representations and candidate selection.

## How DSpark works

DFlash has already done most of the expensive work before it samples a block. Target features have supplied context, draft layers have updated every block position, and the output head has produced vocabulary scores. But each position still samples without knowing which token was actually chosen immediately before it.

Why does this matter? A context might allow both “of course” and “no problem.” A parallel drafter can assign substantial probability to both alternatives at each position. Independent choices can produce “of problem,” even though each word was plausible when considered across all possible continuations. Attention lets hidden representations communicate, but a representation cannot condition on a token ID that has not been sampled yet.

DSpark keeps this parallel computation and adds a small sequential operation after it. The expensive draft layers run once. A lightweight output module adjusts each position's scores using the preceding selected token. DSpark also predicts how likely proposals are to survive verification, allowing a serving system to choose how much of a block is worth checking. These changes address different parts of our latency expression: better proposals increase useful output per round, while shorter verification can reduce target work. [DSpark paper, §3](https://arxiv.org/abs/2607.05147)

```text
Target context + anchor-and-mask input
                  |
         parallel draft layers
                  |
       hidden states + base logits
                  |
    choose first proposal using anchor
                  |
    choose next proposal using previous choice
                  |
       confidence-based prefix selection
                  |
        target verifies selected prefix
```

Let's follow those operations in order.

### 1. Generate proposals with predecessor information

We begin with the part that changes token generation. DSpark first prepares every position in parallel and uses a lightweight sequential head to turn those outputs into dependent token choices.

#### Align input positions and predictions

DSpark uses the context extraction, attention projections, and draft-layer structure we just walked through. It changes which outputs produce proposals.

In our DFlash example, eight input positions contain an anchor and seven masks. We discard the anchor output and use seven masked-position outputs. DSpark also uses the output at the anchor position, training that output to predict the following token. Each later output predicts one position ahead of its own input position.

To compare seven proposals against seven proposals, the layouts are:

| Method | Input positions | Outputs used | Proposed positions |
|---|---|---|---|
| DFlash | Anchor at 100, masks at 101–107 | Outputs at 101–107 | Tokens at 101–107 |
| DSpark | Anchor at 100, masks at 101–106 | Outputs at 100–106 | Tokens at 101–107 |

The confirmed anchor stays at position 100 in both cases. Using its output does not replace the anchor token; it produces a prediction for position 101.

This is why a `block_size` value alone can be misleading when comparing implementations. In the DFlash convention used above, it includes an anchor slot excluded from sampling. With DSpark's shifted prediction convention, every input slot supplies a proposal. We will use $D$ for proposal count below, so our example has $D=7$ for either method.

After one parallel pass, DSpark has:

```text
hidden:       [B, D, H]
base_logits:  [B, D, vocab_size]
```

Base logits are the vocabulary scores before conditioning on sampled predecessors. All positions' base scores are available together. We can now adjust them without rerunning attention or the MLP.

#### Correct vocabulary scores using the previous token

The simplest DSpark output module looks only at the immediately preceding token. This one-step dependency is called a *first-order Markov* dependency, and the module is called a *Markov head*.

For the first proposal, its predecessor is the anchor. For every later proposal, its predecessor is the token selected at the preceding draft position.

How can one token ID change vocabulary scores? We could store a vector of adjustments for every possible predecessor. For a vocabulary of size $V$, that would require a $V\times V$ table: one row per previous token and one column per possible next token.

DSpark represents that table using two smaller matrices:

$$
W_1\in\mathbb{R}^{V\times r},\qquad
W_2\in\mathbb{R}^{r\times V}.
$$

Their product approximates the large transition table. Using a small intermediate width $r$ is called a *low-rank factorization*. The paper uses $r=256$ by default.

The first matrix acts as an embedding table for predecessors. Looking up a previous token gives $r$ values. Multiplying those values by the second matrix produces one adjustment per vocabulary token:

$$
\operatorname{bias}(\text{previous token})
=W_1[\text{previous token}]W_2.
$$

In simplified code:

```python
previous_features = predecessor_embedding(previous_token)
# [B, r]

transition_bias = transition_projection(previous_features)
# [B, vocab_size]

scores = base_logits[:, position] + transition_bias
# [B, vocab_size]
```

An adjustment can raise or lower a candidate's score. Once the preceding position selects “of,” the head can favor continuations compatible with “of,” rather than continuing to average over possible predecessors such as “no.”

The base logits still carry information from the complete processed context and draft layers. The Markov correction supplies a dependency on one actual sampled token. It does not need to reconstruct context by itself.

#### Walk through the sequential head

We select proposals from left to right:

```python
previous_token = anchor_token
proposal_ids = []
proposal_probs = []

for position in range(D):
    previous_features = predecessor_embedding(previous_token)
    bias = transition_projection(previous_features)
    scores = base_logits[:, position] + bias

    if temperature > 0:
        q = sampling_probs(scores, temperature)
        chosen_token = sample_probs(q)
        proposal_probs.append(q)
    else:
        chosen_token = scores.argmax(dim=-1)

    proposal_ids.append(chosen_token)
    previous_token = chosen_token
```

This loop is a simplified explanation of the paper's Markov variant. The [Speculators implementation](https://github.com/vllm-project/speculators/blob/7a58fc56217632d8d179b665734fa2269e8d9ffa/src/speculators/models/dspark/model_definitions.py) expresses the correction as an embedding lookup followed by a linear projection.

What remains sequential? Each position needs the previous selected token before it can construct its corrected distribution. What remains parallel? Context processing, all draft Transformer layers, and the base output-head computation have already finished for every position.

That split is why DSpark describes its generation as *semi-autoregressive*. Some computation follows sampled tokens one at a time, while the larger draft network runs once over the block. Its remaining cost includes a vocabulary-wide correction and selection at each position; how much that costs depends on vocabulary size, hardware, and implementation.

The paper also describes a variant that carries a small state across positions, allowing more than one preceding token to affect the correction. This is a *recurrent neural network*, or RNN, head. It combines its previous state, previous-token embedding, and current parallel hidden state to produce an updated state and output bias. We focus on the simpler Markov head because it is the default variant in the paper's main offline comparisons.

### 2. Choose how much of the block to verify

We now have a way to produce proposals that depend on preceding choices. The next decision concerns target work: should a request send every proposal for verification? To answer that, DSpark combines a learned acceptance estimate with measured engine cost.

#### Predict conditional acceptance

Better proposals are only part of DSpark. Suppose a serving system has many active requests. Verifying seven proposals for every request can spend substantial target computation on later tokens whose preceding proposals are unlikely to survive.

We need an estimate of acceptance before spending that verification work. DSpark obtains one from a small learned projection of the draft hidden state and predecessor embedding:

```python
confidence_features = torch.cat(
    [hidden[:, position], previous_features], dim=-1
)
confidence_logit = confidence_projection(confidence_features)
confidence = confidence_logit.sigmoid()
```

The sigmoid maps a real-valued output into a number between zero and one. This module is called a *confidence head*. Its intended meaning is specific: the probability that this proposal is accepted, assuming all preceding proposals have been accepted.

It predicts the average acceptance probability over possible token draws, rather than the acceptance ratio of one token already sampled. For distributions $p$ and $q$ at a fixed prefix, this average is:

$$
c^*=\sum_v q(v)\min\left(1,\frac{p(v)}{q(v)}\right)
=\sum_v\min(p(v),q(v)).
$$

This is the amount of probability mass shared by target and draft. If both distributions agree completely, their overlap is one. If they concentrate probability on different tokens, overlap is smaller.

The paper trains confidence toward this overlap. At inference time, the head estimates it from features already available before drawing the current proposal. Running the target to measure it exactly would defeat the purpose of predicting it cheaply. [DSpark confidence head, §3.2.1](https://arxiv.org/abs/2607.05147)

#### Estimate prefix survival and useful output

A later proposal contributes only when every preceding proposal survives. We combine conditional acceptance confidence across positions to estimate prefix survival.

For confidences $c_1,c_2,\ldots,c_D$, DSpark estimates the probability of accepting a prefix through position $j$ as:

$$
a_j=\prod_{i=1}^{j}c_i.
$$

For an illustrative block:

| Proposal | Conditional confidence $c_j$ | Estimated prefix survival $a_j$ |
|---|---:|---:|
| First | 0.90 | 0.900 |
| Second | 0.80 | 0.720 |
| Third | 0.50 | 0.360 |
| Fourth | 0.25 | 0.090 |

The fourth proposal has conditional confidence 0.25, but its chance of contributing to output from the beginning of the block is only 0.09.

If we verify a prefix of length $\ell$, expected committed output is estimated by:

$$
\mathbb{E}[\text{new tokens}]
\approx 1+\sum_{j=1}^{\ell}a_j.
$$

The extra one accounts for the target-generated continuation token. We count newly committed output, excluding the anchor that was already confirmed at round entry.

Because confidence values are multiplied, small systematic errors can accumulate. DSpark adjusts their numerical scale using held-out examples, a process called *calibration*. The paper fits a separate temperature for each position from left to right so estimated prefix-survival probabilities better match observations.

#### Allocate verification work using engine cost

A confidence threshold alone cannot tell us whether another proposal is worth checking. We also need to know what checking it costs on this engine under the current load.

DSpark profiles an engine capacity curve giving steps per second for different numbers of token rows processed in a verification step. With $R$ active requests and a selected proposal-prefix length $\ell_r$ per request, the target processes:

$$
N_{\text{rows}}=\sum_{r=1}^{R}(1+\ell_r).
$$

Each request contributes its anchor row even if no proposal is admitted. Here, token rows are distinct from request count: one request can contribute several rows.

The corresponding estimate of useful output is:

$$
\widehat{\tau}
=\sum_{r=1}^{R}\left(1+\sum_{j=1}^{\ell_r}a_{r,j}\right).
$$

Multiplying $\widehat{\tau}$ by the profiled steps per second gives an estimated output-token rate. The scheduler compares the additional expected output from an extension with its effect on step cost.

For a single request, the earlier confidence example might produce the following illustrative measurements:

| Proposals verified | Expected new tokens | Round time | Estimated output rate |
|---|---:|---:|---:|
| 0 | 1.00 | 10.0 ms | 100 tokens/s |
| 1 | 1.90 | 10.4 ms | 183 tokens/s |
| 2 | 2.62 | 11.0 ms | 238 tokens/s |
| 3 | 2.98 | 12.0 ms | 248 tokens/s |
| 4 | 3.07 | 14.5 ms | 212 tokens/s |

These numbers demonstrate the decision rather than report a DSpark benchmark. The fourth proposal adds little expected output, while its verification cost reduces output rate. Under another load or hardware configuration, the preferred length can change.

Across requests, the paper allocates extensions using prefix-survival estimates, favoring extensions with higher expected return. Its engine cost model assumes verification-row count captures the dominant cost variation in the described deployment; a different engine may need context length and other inputs in its profile. [DSpark scheduler, §3.2.2](https://arxiv.org/abs/2607.05147)

There is also a correctness detail in when this decision happens. Admission of a proposal must use information available before drawing that proposal. Otherwise, deciding to verify a token can itself favor particular token values and change the output distribution.

The paper's synchronous scheduler stops extending when its estimated throughput no longer improves, rather than searching backward over a fully sampled block to choose an earlier cutoff. Its production system uses additional adaptations for asynchronous execution and irregular hardware cost curves.

We can express the single-request decision order as:

```text
Compute next-position confidence from hidden state and previous token
    → decide whether to extend verification
    → if admitted, sample that proposal
    → use its token ID when considering the following position
```

This ordering explains why scheduling is part of the decoding algorithm, rather than an arbitrary slice applied after every proposal has been sampled.

### 3. Verify the selected prefix and prepare the next round

Once a prefix has been admitted, the target verifies the anchor plus those proposals. Rejection sampling uses probabilities from the Markov-corrected distributions that actually generated them. Using uncorrected base probabilities would describe a different proposal process.

If two admitted proposals are accepted, target K/V is retained through the second proposal, its output supplies a continuation, and that continuation becomes the next anchor. Fresh target features for the old anchor and accepted proposals extend draft context in the next round, as in our DFlash walkthrough. Unverified suffix proposals contribute no confirmed output.

### Training the added heads

During training, correct preceding response tokens can be supplied to the Markov head at all positions. Supplying known predecessors during training is called *teacher forcing*. It lets the basic Markov corrections be computed together even though inference must follow actual sampled predecessors. With shifted DSpark outputs, the anchor-position output is trained to predict the next response token.

The paper combines three objectives: predicting correct response tokens, bringing corrected draft probabilities closer to target probabilities, and training confidence toward distributional overlap. It weights earlier positions more strongly. Target weights and shared embeddings and output head remain frozen; draft layers and added heads learn. [DSpark training, §3.3](https://arxiv.org/abs/2607.05147)

DSpark has now changed two decisions in our original round: how proposals depend on preceding choices, and how much verification work a request receives. DFlash2 approaches proposal quality from a different starting point: many useful tokens are already near the top of DFlash's vocabulary scores.

## How DFlash2 works

DSpark adjusts a full vocabulary distribution after each selected token. DFlash2 begins by asking how much of that vocabulary work is needed. If DFlash has already placed a useful token among its strongest candidates, perhaps we can choose a better sequence by comparing those candidates directly.

Inco's DFlash2 report examines this on a five-layer Qwen3-4B drafter on GSM8K. It measures how often the reference token appears in a candidate list, a quantity called *candidate recall*, conditioned on preceding positions being correct:

| Proposed position | Reference token is top choice | Reference token appears in top 16 |
|---|---:|---:|
| First | 85.4% | 99.5% |
| Final | 72.9% | 87.8% |

At the first position, a useful token is almost always among 16 candidates, even when the drafter's favorite is wrong. By the final position, more candidate lists miss the reference token entirely. This gives us two opportunities: choose more useful tokens from existing lists, and improve representations so later lists contain useful tokens more often. [DFlash2 candidate analysis](https://inco.ai/blog/dflash2/#the-right-tokens-are-already-there)

DFlash2 adds one module for each problem. Local mixing inside draft layers changes the representations used to generate candidate lists. A small selector chooses among candidates using the preceding selected token.

```text
Target features + anchor and masks
                 |
      draft layers with local mixing
                 |
       vocabulary logits at each position
                 |
       keep top-K candidates per position
                 |
     score candidates using predecessor token
                 |
        walk one path through candidates
                 |
       target verification and cache update
```

Let's follow execution order. We will look at local mixing first, because it changes the hidden states from which the selector's candidates are produced.

### 1. Mix neighboring representations inside draft layers

DFlash attention can read both a long processed context and a short draft block. A masked position can already attend to its neighbor, but that connection competes with every other available key.

Inco reports that attention assigned to the block falls from roughly 30% in the first layer to 8% in the fifth in its analyzed model. Increasing depth helps later-position predictions, but adds entire attention and MLP layers. DFlash2 instead adds a small operation dedicated to neighboring block positions. [DFlash2 local-mixing motivation](https://inco.ai/blog/dflash2/#suffix-decay-is-a-local-problem)

For each position, it combines the current vector with the vector immediately before it:

$$
\operatorname{Conv}(x)_t
=k_{t,0}\odot x_t+k_{t,1}\odot x_{t-1}.
$$

The symbol $\odot$ means element-by-element multiplication. Each output channel receives a weighted contribution from the same channel at the current and previous positions. This is called a *depthwise convolution*. The two source offsets are its two *taps*.

For one channel, if the current value is 2, the previous value is 5, and their coefficients are 0.8 and 0.2, the result is $0.8\times2+0.2\times5=2.6$. Real coefficients are learned, can vary by channel and position, and are not constrained to sum to one.

The operation reads vectors already available across the block. It does not wait for a predecessor token to be sampled. Every position can compute its two contributions in parallel.

#### Generate coefficients from the current representation

A fixed convolution would apply the same coefficients at every position. DFlash2 adds a position-dependent correction computed from current hidden states, giving a *dynamic convolution*.

For tap $o$ and channel $c$, the effective coefficient is:

$$
k_{t,o,c}=b_{o,c}+\delta_{t,o,g(c)}.
$$

Here, $b$ is a learned base coefficient. The correction $\delta$ comes from a linear projection of the current vector. The function $g(c)$ assigns a channel to its group; in the reported configuration, each group of 16 channels shares one correction. Base coefficients still have separate values per channel.

Why share corrections? A vector of width $H$ needs only $H/16$ dynamic corrections per tap, rather than $H$. This keeps the projection producing those corrections smaller.

The [public implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) uses one projection to produce two sets of corrections: one for a sublayer's input and one for its output. With two taps and group size 16, its shapes are:

```text
Normalized input:       [B, T, H]
Projected corrections:  [B, T, 2 * 2 * (H / 16)]
Reshaped corrections:   [B, T, 2, 2, H / 16]
                                  |  |
                              input/ taps
                              output
```

Both correction sets come from the normalized input to that sublayer. The output-side convolution reuses its prepared correction rather than generating another one from the sublayer output.

For clarity, the numerical core of a two-tap convolution can be written as:

```python
previous = torch.zeros_like(x)
previous[:, 1:] = x[:, :-1]

mixed = current_coefficients * x
mixed = mixed + previous_coefficients * previous
```

This assumes `x` contains one block per batch item. An implementation that flattens several training blocks into one dimension must reset the previous-position read at every block boundary.

#### Handle the anchor and block boundary

Where does the previous vector come from at the beginning of a block?

The public reference implementation includes an anchor row in the draft tensor and pads the predecessor of that row with zeros:

```text
Input rows:             anchor    first mask    second mask   ...
Previous-row source:    zeros     anchor        first mask    ...
```

The first proposed position is the first mask, so it can read the anchor representation. This is how the first prediction receives a neighboring confirmed token in the convolution. No convolution state needs to be carried from the previous decoding round.

Later positions read neighboring mask representations, which have evolved through draft layers. The overall block still has bidirectional attention; the convolution itself reads only its current and preceding positions.

#### Follow a complete decoder layer

DFlash2 applies local mixing before and after attention, and before and after the MLP:

```text
Block hidden states
      |
    RMSNorm
      |
  input convolution
      |
   attention  ← target context features
      |
 output convolution
      |
  add saved input
      |
    RMSNorm
      |
  input convolution
      |
      MLP
      |
 output convolution
      |
  add saved input
```

There are two convolution modules per layer. Each module applies an input-side and output-side convolution, giving four applications in total.

The wrapper around attention looks like this:

```python
residual = hidden_states
normalized = self.input_layernorm(hidden_states)

attention_input, output_kernel = self.attention_conv.prepare(normalized)
attention_output = self.self_attn(
    hidden_states=attention_input,
    target_hidden=target_hidden,
    position_embeddings=position_embeddings,
    past_key_values=draft_cache,
    attention_mask=attention_mask,
)[0]
attention_output = self.attention_conv.finish(
    attention_output, output_kernel
)

hidden_states = residual + attention_output
```

The MLP has the same input/output wrapper, using a separate module and its own coefficients.

This placement changes representations before queries and block K/V are projected, and changes the attention update before it returns to the residual stream. Context features still follow their existing projection path. After all layers, the drafter produces block hidden states and vocabulary logits as before.

### 2. Select tokens from short candidate lists

Local mixing has changed the representations used to predict tokens. We can now follow their outputs through candidate selection. This stage gives each token choice access to its selected predecessor without repeating the draft layers.

#### Build candidate lists from vocabulary scores

We discard the known anchor output and apply the shared output head to the remaining positions. These base vocabulary scores are called *unary scores* in the selector description: they score a candidate at one position before considering a particular predecessor.

DFlash2 retains the top $K$ candidates per proposed position, with $K=16$ in the reported configuration:

```python
unary_scores, candidate_ids = torch.topk(
    draft_logits,
    k=selector_top_k,
    dim=-1,
    sorted=False,
)
# Both tensors: [B, D, K]
```

Top-K candidate selection here defines what the selector can choose. It is a separate operation from optional top-k sampling settings used elsewhere in a decoding system.

The vocabulary projection still happens. Savings come from applying the predecessor-dependent correction to $K$ candidates instead of producing another vocabulary-wide correction at every sequential step.

#### Score candidates using predecessor and context

For a current candidate token and a preceding selected token, DFlash2 combines the unary score with a compatibility score:

$$
s_i(\text{previous},\text{candidate})
=\ell_i(\text{candidate})+
\left\langle
 e_{\text{prev}}(\text{previous})\odot g(h_i),
 e_{\text{next}}(\text{candidate})
\right\rangle.
$$

Let's look at each input before putting them together.

- $\ell_i$ is the candidate's base logit from the draft output head.
- $e_{\text{prev}}$ looks up a compact vector for a token in its role as predecessor.
- $e_{\text{next}}$ looks up a vector for a token in its role as successor.
- $g(h_i)$ projects the current draft hidden state into that same compact space.

The reported compact width is 256. A token-embedding table used for these lookups is called a *codebook* in the implementation. Predecessor and successor codebooks are separate because appearing before another token and appearing after it are different roles.

Elementwise multiplication with $g(h_i)$ makes predecessor compatibility depend on the current context. The inner product sums the resulting elementwise products into one adjustment per candidate.

In code:

```python
context_features = selector.hidden_projection(draft_hidden)
# [B, D, r]

previous_features = selector.predecessor_codebook(previous_token)
# [B, r]

candidate_features = selector.successor_codebook(candidate_ids[:, position])
# [B, K, r]

query = previous_features * context_features[:, position]
correction = torch.einsum("br,bkr->bk", query, candidate_features)

scores = unary_scores[:, position] + correction
# [B, K]
```

The predecessor is the anchor for the first proposed position. At later positions, it is the token selected immediately before the current one.

#### Walk through the candidate path

At every position, the selector chooses among candidates using the predecessor-conditioned scores:

```python
previous_token = anchor_token
path = []
q_rows = []

for position in range(D):
    previous_features = selector.predecessor_codebook(previous_token)
    candidates = candidate_ids[:, position]
    candidate_features = selector.successor_codebook(candidates)

    query = previous_features * context_features[:, position]
    scores = unary_scores[:, position] + torch.einsum(
        "br,bkr->bk", query, candidate_features
    )

    if temperature > 0:
        q = (scores.float() / temperature).softmax(dim=-1)
        chosen_index = sample_probs(q)
        q_rows.append(q)
    else:
        chosen_index = scores.argmax(dim=-1)

    previous_token = candidates.gather(
        -1, chosen_index[:, None]
    ).squeeze(-1)
    path.append(previous_token)

proposal_ids = torch.stack(path, dim=1)
```

This is a simplified version of the [reference selector](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py). Its sampled path stores a distribution over $K$ candidates at each position.

The blog describes scoring all adjacent candidate pairs in parallel. For positions after the first, those scores can be arranged as $K\times K$ tables: a row for each preceding candidate and a column for each current candidate. The first position needs only the anchor's row.

```text
Anchor
  |
first-position candidates
  |
second-position candidates
  |
third-position candidates
  ...
```

With pair tables available, selecting a predecessor determines which row to read next. The small path walk remains sequential, while pair-score construction can be parallel. The public Python reference instead evaluates the row for the chosen predecessor inside its loop; it expresses the same local scoring rule without materializing every pair.

For greedy selection, each step chooses the best successor from its current row. It does not search all complete paths to maximize their summed scores. This distinction matters when we later ask whether more elaborate candidate search actually improves accepted output.

### 3. Verify proposals using selector probabilities

The target receives an anchor plus selected proposals, just as in DFlash. For sampled proposals, rejection sampling needs their selector probabilities, including predecessor conditioning and candidate restriction.

At a particular position, the proposal distribution has nonzero mass only on its candidate set:

$$
q_i(v)=
\begin{cases}
\operatorname{softmax}(s_i/\tau)_v,&v\text{ is in the candidate set},\\
0,&\text{otherwise}.
\end{cases}
$$

We can store this compactly as candidate token IDs and their probabilities instead of a vocabulary-wide tensor:

```text
candidate_ids:    [B, D, K]
candidate_probs:  [B, D, K]
```

The reference selector applies temperature to its candidate scores. Target sampling settings may include other transformations; verification must use each side's actual distribution rather than assume both were produced by the same filtering call.

For a rejected position, start with target probabilities and subtract candidate probabilities at their vocabulary IDs:

```python
residual = target_probs[0, rejected_position].clone()
residual.scatter_add_(
    0,
    candidate_ids[0, rejected_position],
    -candidate_probs[0, rejected_position],
)
residual = residual.clamp_min(0)
residual = residual / residual.sum()
```

This implements the same positive-difference replacement distribution from our DFlash walkthrough. Tokens outside the candidate set have draft probability zero, so their target probability remains in the residual.

After verification, target-cache rollback and fresh target-feature extraction follow the existing round structure. Local convolutions are block-local and add no persistent state to roll back. Temporary draft K/V is removed, confirmed target features extend context, and the continuation becomes the next anchor.

### Training: what the public sources specify

Candidate lists and convolution modules tell us how a released DFlash2 checkpoint runs. The public blog and inference source do not specify a complete original training objective for its selector. We can inspect released inference weights and their use without claiming that a later reproduction trained them identically.

The [Speculators implementation](https://github.com/vllm-project/speculators/blob/7a58fc56217632d8d179b665734fa2269e8d9ffa/docs/user_guide/algorithms/dflash2.md) provides explicit experimental training choices. They include training base predictions and training candidate selection with known predecessor tokens, but differ in how candidate misses are handled. Those are reproduction choices. For this walkthrough, the supported connection is that DFlash2 keeps the target-feature and masked-block setup, adds local mixing to draft layers, and uses a predecessor-conditioned selector at inference.

This leaves a useful question for our own traces. If the correct continuation was available among candidates, how often did selection help? And when it was absent, was it missing from a small top-16 list or ranked far below every plausible alternative?

## Comparing DFlash, DSpark, and DFlash2

We have now followed three versions of the same round. DFlash uses a parallel network to predict a block. DSpark adds predecessor-conditioned vocabulary corrections and a confidence-based verification policy. DFlash2 adds local mixing inside draft layers and predecessor-conditioned selection over short candidate lists.

| Part of decoding | DFlash | DSpark | DFlash2 |
|---|---|---|---|
| Context input | Selected target hidden features | Same context-feature approach | Same context-feature approach |
| Expensive draft computation | One parallel pass | One parallel pass | One parallel pass with local convolutions |
| Token selection | Independent draws from block-position distributions | Small sequential head corrects full-vocabulary scores | Small sequential walk chooses from top-K candidates |
| Neighbor information | Block attention before token selection | Previous selected token in the output correction | Local representation mixing and previous selected token in selection |
| Verification length | Fixed proposal budget in our walkthrough | Confidence and engine cost can select prefixes | Fixed proposal budget in our walkthrough |
| Target verification | Greedy comparison or rejection sampling | Uses corrected proposal probabilities | Uses selector candidate probabilities |

The table describes the methods discussed here, rather than every policy supported by a serving engine. An engine can apply its own verification-budget control to several model families.

How much do these changes help? Inco's matched-training Qwen3.5-4B comparison reports mean acceptance lengths of 4.92 for DFlash, 5.49 for DSpark, and 5.97 for DFlash2 across five tasks. Its setup uses thinking mode, temperature 1, top-p 0.95, top-k 20, and presence penalty 1.5. Those lengths include the target-generated continuation. [Author comparison](https://inco.ai/blog/dflash2/#putting-it-together)

That is evidence about the reported checkpoints and training setup. Acceptance length measures output per verification round; elapsed time also depends on draft computation, selection, and verification. The DSpark paper separately evaluates confidence scheduling in its serving system, so its production scheduling gains answer a different question from Inco's matched drafter comparison. We need both quality and time measurements to choose a serving configuration.

## Inspecting DFlash2's traces

I wanted to understand more about how DFlash2 works and where its proposals fail, so I looked at inference traces from a public checkpoint. Retraining a strong drafter for every idea would require substantial compute. Inspecting an existing checkpoint gives us a way to ask more focused questions about its candidates and probability distributions first.

The measurements below come from the seven-proposal runs summarized in my original experiment notes. Ranges show variation across the summarized workloads. These observations concern a fixed checkpoint's behavior; they do not isolate what would happen after retraining a modified architecture. The saved summary also does not provide a paired ordinary-decoding baseline or a draft-versus-verification timing breakdown, so throughput conclusions remain separate from the proposal-quality analysis.

The measurements are organized around five questions: what candidates cover, what selection adds, how early rejections affect accepted length, what local mixing contributes, and how these observations relate to elapsed time. We will define each measurement where it becomes useful.

Before looking at the results, let's define what we can measure at one verified position. We have a target distribution $p$, a proposal distribution $q$, a sampled proposal, and the candidate list used to construct it. These give us different views of the same decision.

### 1. Separate candidate coverage from probability mismatch

A top-16 selector has two ways to lose acceptance. It can omit tokens that carry substantial target probability, or it can distribute probability poorly among tokens it retained.

First, measure how much target probability sits inside the candidate set $C$:

$$
\operatorname{coverage}(C)=\sum_{v\in C}p(v).
$$

Coverage tells us what target mass the selector has access to. It does not tell us how well it assigns proposal probability within that set.

For that, measure overlap:

$$
\operatorname{overlap}(p,q)=\sum_v\min(p(v),q(v)).
$$

We met this quantity in DSpark's confidence target. At a fixed prefix, it is expected acceptance probability for a token drawn from $q$ under rejection sampling.

For a small example, suppose the target assigns probabilities 0.2 to `cat`, 0.6 to `dog`, and 0.2 to `bird`. Our candidate set contains only `cat` and `dog`, and the selector gives each probability 0.5:

| Token | Target $p$ | Proposal $q$ | Shared mass |
|---|---:|---:|---:|
| `cat` | 0.2 | 0.5 | 0.2 |
| `dog` | 0.6 | 0.5 | 0.5 |
| `bird` | 0.2 | 0.0 | 0.0 |

Coverage is 0.8, while overlap is 0.7. Missing `bird` accounts for 0.2 of lost acceptance. Another 0.1 comes from assigning too little probability to `dog` despite keeping it as a candidate.

For a proposal supported on $C$, this decomposition is exact:

$$
1-\operatorname{overlap}(p,q)
=
\underbrace{\sum_{v\notin C}p(v)}_{\text{target mass outside candidates}}
+
\underbrace{\sum_{v\in C}\left[p(v)-\min(p(v),q(v))\right]}_{\text{unmatched target mass inside candidates}}.
$$

A compact calculation for one position is:

```python
coverage = target_probs[candidate_ids].sum()
overlap = torch.minimum(target_probs, proposal_probs).sum()

outside_loss = 1.0 - coverage
inside_loss = coverage - overlap
```

Here, `proposal_probs` is expressed over the full vocabulary, with zeros outside candidates. A diagnostic can also compute the same quantities using compact candidate arrays.

Across the summarized workloads, target mass outside the candidate set accounts for 3.6–7.2 percentage points of expected acceptance loss. Probability mismatch within candidates accounts for 12.9–18.3 points, or 72–79% of the observed loss.

This gives us a concrete reason to study selection even when top-16 recall looks strong. At the first proposed position, candidates contain 97–99% of target probability mass, while measured acceptance is 78–87%. Candidate inclusion alone leaves a substantial part of the behavior unexplained.

The inside-candidate term measures a gap. Recovering it would require a selector that can infer better probabilities from its available features; the decomposition does not establish how much a trainable replacement would recover.

#### Check whether a wider candidate list helps coverage

Missing from top 16 does not necessarily mean a token has fallen far down the vocabulary ranking. We can check larger candidate sets using the same recorded logits.

The saved diagnostics report last-position reference-token recall of 93.2–96.6% at 16 candidates and 98.8–99.7% at 128 candidates. Recall asks whether the diagnostic's reference target token is present. Coverage instead sums target probability across all included tokens, so the two measurements answer different questions.

Increasing the set from 16 to 128 includes an additional 3.0–5.7 percentage points of target probability mass across recorded verification positions. That suggests useful alternatives often remain accessible in a wider shortlist.

But a wider list changes selection cost and the normalized proposal distribution. A serving experiment would have to rebuild that distribution, run correct rejection sampling, and measure total time. Candidate coverage from fixed traces is a useful first measurement; it does not by itself predict a throughput gain.

### 2. Measure the selector's contribution

We can compare the recorded selector distribution with the base distribution at the same observed prefix. This holds the target distribution fixed while asking how the selector changes probability overlap.

The summarized overlap difference is around −0.3 percentage points at the first proposed position, but +12.8–14.1 points at the last. The selector's effect varies substantially with position.

Why might the first position differ? It already has a confirmed anchor immediately before it and no earlier uncertain proposal in the block. Later positions must select a useful continuation after a draft predecessor. This is a reason to inspect the positional pattern, rather than assume the selector contributes equally everywhere.

The traces also challenge a simple shortcut: skip selection whenever the base model looks confident. At the final position, there are cases where the base distribution gives its top token probability at least 0.9, yet the selector chooses another token. Within that subset, selector overlap with the target exceeds base overlap by 62.8–71.5 percentage points.

A confident base distribution can still disagree strongly with the target. Confidence in its own top choice is different from agreement with target probabilities.

Those dramatic overrides explain only part of the overall gain. Their contribution averaged over all final-position observations is 1.2–1.8 points, compared with the selector's total 12.8–14.1-point overlap advantage. Smaller changes and probability redistribution in other cases also matter.

These are fixed-prefix comparisons. Removing the selector in an actual generation run would change earlier sampled tokens, later contexts, and future rounds, so a full removal experiment asks a broader question.

#### Inspect acceptance probabilities at rejected positions

The acceptance ratio for an individual sampled proposal is also informative. Among rejections in these runs, 51–57% have acceptance probability below 0.1, while only 1.1–1.6% have probability at least 0.9. Most observed rejections occur for proposals with low target-to-draft probability ratios, rather than high-probability proposals rejected by an unlucky uniform draw.

### 3. Explain accepted length through prefix survival

A seven-proposal block gives us seven positions to inspect, but verification does not give each position an equal opportunity to contribute. An early rejection stops the accepted prefix.

We should separate two measurements:

| Measurement | Question |
|---|---|
| Reach rate | How often does verification arrive at this position after accepting earlier proposals? |
| Conditional acceptance | Once reached, how often is this proposal accepted? |

In the saved summary, the final position is reached in 16–33% of rounds. Conditional on being reached, its acceptance rate is 76–83%, comparable to or higher than the second position in these runs.

That pattern shows why a low final-position contribution is not enough to conclude its distribution has collapsed. Many rounds stop before reaching it. At the same time, reached positions belong to prefixes that already survived, so their acceptance does not characterize every possible block context.

The overall accepted draft count is 2.56–3.66 out of seven proposals per round. All seven are accepted in 12–27% of rounds. Dividing accepted drafts by seven gives the reported overall acceptance fraction of 36.5–52.3%, which includes unused proposals after early rejection in its denominator.

A worked round makes the difference easier to see:

```text
Seven proposals computed
    → first accepted
    → second accepted
    → third rejected
    → four later proposals unused for committed output
```

This round accepts two of seven proposals. It does not establish that each of the four unused later proposals was independently wrong.

#### Calculate the effect of early-position improvements

The first two positions account for rejection in 28–43% of rounds in the summarized runs. Improving those positions can let verification reach more of the block.

Let $c_i$ denote acceptance probability at proposed position $i$, conditional on all earlier proposals being accepted. Expected accepted draft count can be written as:

$$
\mathbb{E}[\text{accepted drafts}]
=\sum_{j=1}^{D}\prod_{i=1}^{j}c_i.
$$

This follows the same prefix-survival calculation used by DSpark's scheduler. An improvement at the first position affects every product. An improvement at the last affects only the final product.

Holding other conditional probabilities fixed, the saved sensitivity calculation estimates that a one-percentage-point improvement at the first position changes expected accepted count about 13–20 times as much as the same improvement at the last position.

This is a local calculation that helps prioritize ideas. An actual model change can affect several positions and computation cost at once, so its throughput effect still needs measurement.

### 4. Inspect local convolution contributions

We have examined candidates, token choices, and prefix survival. We can also inspect the local mixing operation inside draft layers. The question here is different. Does a larger neighbor contribution correspond to worse proposals? The P1 diagnostic summarized in the notes compares convolution contributions with acceptance probability at different layers, application points, and block positions.

The sign of that association varies. Some final-layer MLP measurements are negatively associated with acceptance probability, but a stronger negative association also appears at the first proposal position. That result does not identify a suffix-specific defect or establish that reducing neighbor mixing would improve generation.

To answer the intervention question, we would need to alter the mixing operation and compare matched runs. The trace association helps choose what to inspect; it does not replace that experiment.

### 5. Connect proposal quality to generation time

The saved results include a useful reminder: GSM8K has a larger mean accepted draft count than MATH500, while measured tokens per second is higher on MATH500. Useful output per round is only one part of elapsed time. Prompt lengths, generated lengths, and the cost of each round also matter.

A complete timing comparison would record draft-layer execution, output projection and selection, target verification, cache handling, and end-to-end generation under matched settings. The trace summary does not contain that phase breakdown, so I cannot attribute its throughput ordering to a particular module.

What these observations do give us is a more specific next experiment. Candidate coverage suggests testing whether a wider shortlist adds enough useful probability mass to offset selection cost. The selector comparisons suggest examining early-position behavior separately from later positions. Prefix-survival measurements suggest checking whether improving early overlap produces more useful output per round. Each proposal has a measurable reason behind it and a timing question to resolve.

## From decoding behavior to the next experiment

DFlash makes it possible to spend one draft forward pass on several future positions. DSpark makes selected predecessor tokens available to a small output head and uses confidence to budget verification. DFlash2 adds local representation mixing and chooses continuations from candidate lists. The target still determines which proposed prefix becomes output.

Following that round through code gives the measurements a concrete meaning. We can ask whether a token was unavailable, assigned unsuitable probability, rejected despite reasonable overlap, or never reached because an earlier proposal failed. We can also ask how much time the extra computation took. Those questions are what I would carry into the next experiment.
