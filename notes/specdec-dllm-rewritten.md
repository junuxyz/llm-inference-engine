# DFlash, DSpark, and DFlash2: How Diffusion Models Are Reshaping Speculative Decoding

Diffusion-based drafting has become an increasingly prominent direction in speculative decoding. DFlash and related methods such as DSpark and DFlash2 predict several future positions together, using hidden states from a larger target model as context. Compared with generating proposals one token at a time, this gives us an appealing way to make drafting cheaper. But predicting a whole block also changes how those proposals depend on one another, and how much of their computation becomes useful output.

The main sections follow that progression:

1. [DFlash](#dflash-follow-one-decoding-round): establish the complete computation.
2. [DSpark](#dspark-condition-proposals-and-budget-verification): condition token choices on their predecessors and decide how much to verify.
3. [DFlash2](#dflash2-improve-representations-and-candidate-selection): add local mixing and choose among short candidate lists.
4. [Experiments](#experiments-understand-where-proposals-fail): connect the implementation to candidate quality, selection, and accepted output.

## Speculative decoding: why a block can save time

A language model normally runs a decoding pass to produce scores for one next token. After selecting that token, another pass processes it to predict the following one. We call this larger model the *target*, since its predictions determine the output we want to preserve.

A cheaper model can propose several future tokens before we run the target. Processing those proposals together lets the target check several possible next tokens in one pass. It retains an accepted prefix and supplies a continuation token at the first rejection. If every proposal is accepted, its final output supplies an additional token after the block.

This process is often called *draft-then-verify*. With greedy decoding, proposals must match the target's highest-scoring predictions. With sampling, verification uses probabilities from both models to decide acceptance and select a replacement.

Why can extra computation make generation faster? Because one target pass can produce several confirmed tokens. What matters is how much useful output that pass and its associated draft work produce:

$$
\text{average time per new token}
\approx
\frac{\text{draft time}+\text{verification time}+\text{other round costs}}
     {\text{average new tokens committed per round}}.
$$

Here, committed tokens are accepted proposals plus the target-generated continuation. A token already confirmed when a round begins is excluded from that round's new output.

Improving proposal quality can increase the denominator, but an expensive drafter also increases the numerator. A long verification block has a similar tradeoff: it can confirm more tokens while asking the target to process more positions. So accepted length alone cannot tell us which configuration generates faster.

For a broader introduction, I found these two explanations useful: [Leonie Monigatti's overview](https://leoniemonigatti.com/blog/speculative-decoding.html) and [JW Labs' first-principles walkthrough](https://jwlabs.vercel.app/post/speculative-decoding-first-principles).

## DFlash: follow one decoding round

In a nutshell, DFlash takes a known token followed by several unknown positions and predicts those positions together. A special mask token marks each unknown position. The known token connects this block to confirmed output and is called its *anchor token*. Target hidden states provide context from tokens before the anchor. [DFlash paper](https://arxiv.org/abs/2602.06036)

Let's use a block of eight positions: one anchor and seven masks. Suppose the target has processed 100 tokens, including the prompt and any generated tokens already passed through it. It has saved attention vectors for those positions so they can be reused. These saved keys and values form its *KV cache*.

The output at position 99 gives scores for position 100. Selecting a token gives us a confirmed token ID, but the target has not taken that ID as input yet. It has no K/V or hidden states for that new token. This becomes our anchor:

```text
Position:       0 ........................ 99 | 100
Confirmed:     [ prompt + processed decode   ]| [anchor]
Target cache:  [ saved attention K/V         ]|
```

DFlash constructs an eight-position block beginning at 100 and proposes tokens at 101 through 107. Suppose verification accepts two proposals and rejects the third:

```text
Draft input:    anchor  MASK       MASK       MASK       ...
Proposals:      anchor  proposal₁  proposal₂  proposal₃  ...
Verification:             accept     accept     reject
Confirmed:      anchor  proposal₁  proposal₂  continuation
```

The target has processed the old anchor and accepted proposals. The newly selected continuation has not been processed yet, so it starts the next draft block as an anchor.

For tensor shapes, we use the Qwen3-style implementation with matching target and draft hidden width. Actual layer counts and head dimensions come from checkpoint configuration. Code excerpts are simplified from the [reference implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py). Sampling helpers and cache helpers refer to that implementation.

| Symbol | Meaning |
|---|---|
| $B$ | Number of sequences; our position example uses one |
| $L$ | Total processed context length, initially 100 |
| $L_{\text{new}}$ | Context positions newly supplied to a draft call |
| $T$ | DFlash block length including its anchor, here 8 |
| $D$ | Number of proposals, $T-1=7$ for this DFlash example |
| $H$ | Hidden-vector width |
| $N_h$ | Number of query heads |
| $N_{kv}$ | Number of key/value heads |
| $d_h$ | Width of one attention head |
| $N_s$ | Number of selected target layers |

The [interactive example](../../viz/dflash/dflash.html) shows these rounds visually.

### 1. Prepare context and the anchor-and-mask block

#### Context from selected target layers

Before decoding begins, the target processes the prompt, a step called *prefill*. Along with vocabulary scores, we ask it to return intermediate vectors from its layers, which are called *hidden states*:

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

Vocabulary scores are also called *logits*. The final prompt position supplies logits for the first generated token, which becomes our first anchor. `logits_to_keep=1` requests scores only for that final position; earlier prompt positions still pass through target layers and contribute hidden states and K/V.

DFlash uses outputs from several target layers to describe each processed token. If we select five layers, each gives a vector of width $H$ at every position. Joining those features gives a vector of width $5H$:

```python
selected_states = [
    target_output.hidden_states[layer_id + 1]
    for layer_id in target_layer_ids
]

target_features = torch.cat(selected_states, dim=-1)
# [B, L_new, N_s * H]
```

The extra index of one accounts for the embedding output included in the returned hidden-state tuple. During our first draft call, all processed context is new to the drafter, so $L_{\text{new}}=L=100$.

Intuitively, these features let a small draft model read representations the larger target has already computed. To combine them, DFlash applies a learned matrix multiplication, or *linear projection*, followed by normalization:

```python
target_hidden = self.hidden_norm(self.fc(target_features))
# [B, L_new, H]
```

`fc` maps the concatenated width $N_sH$ back to $H$. `hidden_norm` adjusts vector scale using the root mean square of its elements and learned scaling weights, an operation called *RMSNorm*.

Concatenated `target_features` enters the draft model with shape `[B, L_new, N_s * H]`. Projected `target_hidden` has shape `[B, L_new, H]` and is supplied to every draft layer. Each layer will use its own weights to turn those vectors into attention keys and values.

#### Embeddings for the current block

Our other input contains the anchor and masked positions:

```text
Position:     100       101       102       ...       107
Input:      [anchor]  [MASK]    [MASK]      ...      [MASK]
```

We already know the anchor's token ID. Mask IDs stand in for tokens we want to predict. Looking up those IDs in an embedding table gives one learned vector per position:

```python
noise_embedding = F.embedding(
    block_token_ids,
    target.get_input_embeddings().weight,
)
# [B, T, H]
```

DFlash shares these embedding weights with the target. The returned tensor has shape `[B, T, H]`, which becomes the block's initial `hidden_states`.

The implementation calls it `noise_embedding`. Here, corrupted positions contain mask embeddings rather than Gaussian noise. Training teaches the drafter to predict their original tokens from the known anchor and permitted context, giving us the block-diffusion-style input used during inference.

![Anchor and masked positions in a DFlash block](../assets/notes/dflash2/dflash2-2.png)

All masks initially have the same token embedding. Their positions differ, however, and attention receives that position information before it compares queries and keys. This lets identical starting embeddings develop different representations as they pass through layers.

### 2. Update the block through draft layers

We have context vectors for processed tokens and block vectors for positions we want to update. Attention connects those inputs: every block position asks for information from context and other positions inside the block.

The reference path considered here uses full attention without a sliding window. Later layers repeat the calculation with updated block representations.

#### Project queries, keys, and values

Attention uses a query to score available keys, and uses those scores to combine corresponding values. Learned projections create the query, key, and value vectors from our two inputs.

Queries come only from block positions because those are the positions whose outputs we need. After normalizing block representations, the layer projects and divides their features into separate attention heads:

```python
hidden_states = self.input_layernorm(hidden_states)

q = self.q_proj(hidden_states)
# [B, T, N_h * d_h]

q = q.view(B, T, N_h, d_h)
q = self.q_norm(q).transpose(1, 2)
# [B, N_h, T, d_h]
```

Each head computes its own attention pattern. With $N_h$ heads of width $d_h$, query projection produces $N_hd_h$ features per block position. The reshape separates heads and features; transposing arranges the tensor as `[batch, heads, positions, head_dim]`.

For keys and values, we need both context and block information:

```python
k_context = self.k_proj(target_hidden)
v_context = self.v_proj(target_hidden)

k_block = self.k_proj(hidden_states)
v_block = self.v_proj(hidden_states)
```

Within one layer, context and block use the same key projection and the same value projection. The inputs differ. Context projections receive `target_hidden`, while block projections receive current block representations.

The target supplies hidden-state vectors. A draft layer multiplies those vectors by its own `k_proj` and `v_proj` weights, obtaining keys and values for its attention. It does not copy K/V from the target's attention layers.

We join newly computed context and block entries along the position dimension:

```python
k = torch.cat([k_context, k_block], dim=1)
v = torch.cat([v_context, v_block], dim=1)

k = k.view(B, new_context_length + T, N_kv, d_h)
v = v.view(B, new_context_length + T, N_kv, d_h)

k = self.k_norm(k).transpose(1, 2)
v = v.transpose(1, 2)
```

The result has $L_{\text{new}}+T$ new key/value positions. In the first round, no draft context is cached, so our shapes are:

```text
Q: [B, N_h,    8, d_h]
K: [B, N_kv, 108, d_h]
V: [B, N_kv, 108, d_h]
```

We have eight queries and 108 keys and values. Every query can read 100 processed context positions plus eight positions in its current block.

Later rounds can reuse context K/V retained from earlier calls. Only fresh target features need projection. After combining existing and new entries, attention still has $L+T$ available positions:

```text
cached context + newly processed context + current draft block
```

#### Share K/V across query heads

Query heads do not need separate key/value heads in every configuration. Several query heads can read one shared K/V head, an arrangement called *grouped-query attention*, or GQA.

For an illustrative configuration with 32 query heads and eight KV heads, each group of four queries shares one K/V head. Query vectors still differ, so the four heads produce different scores and outputs even though they read shared keys and values.

One way to express the mapping is to repeat each KV head:

```python
groups = N_h // N_kv

k_for_queries = k.repeat_interleave(groups, dim=1)
v_for_queries = v.repeat_interleave(groups, dim=1)
```

An optimized attention backend can perform the mapping without constructing repeated tensors, retaining the smaller K/V representation.

#### Apply positions before comparing vectors

Now consider a mask at position 101 and a mask at 107. Their initial embeddings match, but they should represent different future positions. DFlash accounts for this by rotating queries and keys according to their positions. These rotations are called *Rotary Position Embeddings*, or RoPE.

For the first round, positions align as follows:

```text
Context keys:   0, 1, 2, ... , 99
Block keys:     100, 101, ... , 107
Block queries:  100, 101, ... , 107
```

The rotated query-key comparison can depend on relative position, giving attention a way to distinguish where information comes from:

```python
cos, sin = position_embeddings
q, k = apply_rotary_pos_emb(q, k, cos, sin)
```

New context keys and block keys receive their corresponding rotations. Cached context keys have already gone through this operation, so the cache update can reuse them directly:

```python
k, v = past_key_values.update(
    k,
    v,
    self.layer_idx,
    cache_kwargs,
)
```

After this update, queries cover only the current block, while keys and values cover all processed context plus the block.

#### Read context and neighboring block positions

A usual autoregressive model lets each position attend only to itself and earlier positions. This restriction is called *causal attention*. In DFlash's draft block, a position can also read representations after it, giving *bidirectional attention* inside that block.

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

These later positions contain draft representations evolving from masks. Actual future token IDs are unknown. Attention lets the representations exchange information before their vocabulary predictions are sampled.

For one query head, we first calculate scores against every available key:

$$
S=\frac{QK^\top}{\sqrt{d_h}}.
$$

Dividing by $\sqrt{d_h}$ controls how score scale changes with head width. With eight query positions and 108 keys, scores have shape `[B, N_h, 8, 108]`. A row describes one block position's comparisons with all context and block positions.

We convert each row into nonnegative weights that sum to one, using an operation called *softmax*:

$$
W_{t,j}=\frac{\exp(S_{t,j})}{\sum_m\exp(S_{t,m})}.
$$

Those weights determine how much each value vector contributes to a query's output:

$$
O_t=\sum_{j=0}^{L+T-1}W_{t,j}V_j.
$$

The weighted value sum has these shapes:

```text
Weights:  [B, N_h, T,     L + T]
Values:   [B, N_h, L + T, d_h]
Output:   [B, N_h, T,     d_h]
```

Values in this expression use the query-to-KV head mapping described above. Although context might contain thousands of tokens, the output still contains only $T$ positions: we computed one result per query, and queries came from the block.

Score scaling, softmax, and the weighted value sum together are called *scaled-dot product attention*, or SDPA. The reference code delegates those operations to an attention function:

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

The equations describe the computation. An optimized kernel can execute it without saving a complete score or weight matrix in memory.

#### Return attention outputs to the block

Each head has produced a vector for every block position. We join head outputs and project them back to hidden width:

```python
attn_output = attn_output.reshape(B, T, N_h * d_h)
attn_output = self.o_proj(attn_output)
# [B, T, H]
```

The SDPA wrapper used here returns positions before heads, allowing this reshape directly. A function returning `[B, N_h, T, d_h]` would need to transpose those dimensions before merging heads.

Before attention, the layer saved its input. Adding the computed update to that input is called a *residual connection*. A second update comes from a feed-forward network, or MLP, which transforms each position independently:

```python
hidden_states = residual + attn_output

residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)

hidden_states = residual + hidden_states
```

`residual` in the first line is the block representation saved before input normalization. Attention exchanges information across positions; the normalized MLP transforms features within each resulting position. Both updates return to a block tensor of shape `[B, T, H]`.

That tensor enters the next layer. Projected target context remains available at every layer, but each layer has its own K/V weights:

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

So two things evolve differently. Block vectors change after every layer. Target features are supplied unchanged, while each layer reads them through its own learned projections. After the final layer and output RMSNorm, we have one final vector per block position.

### 3. Turn block representations into proposals

We know the anchor's token ID, so its output is excluded from proposal generation:

```python
draft_hidden = draft_hidden[:, 1:, :]
# [B, T - 1, H]
```

The remaining vectors need one score per vocabulary token. DFlash uses the target's output head to compute them:

```python
draft_logits = model.compute_logits(
    draft_hidden,
    target.lm_head,
)
# [B, T - 1, vocab_size]
```

`compute_logits` applies that projection and any configured output-logit transformations. Its result contains seven vocabulary-score vectors, one for each proposed position.

With greedy decoding, every position selects its largest score:

```python
draft_tokens = draft_logits.argmax(dim=-1)
# [B, T - 1]
```

For sampling, scores become probabilities. Let $z_{i,v}$ be the score of vocabulary token $v$ at proposed position $i$, and let $\tau>0$ be temperature:

$$
q_i(v)=\frac{\exp(z_{i,v}/\tau)}{\sum_u\exp(z_{i,u}/\tau)}.
$$

Smaller positive temperatures make distributions more concentrated around high scores. The implementation can also retain only the highest-scoring $k$ tokens, called *top-k sampling*, or retain high-probability tokens until their cumulative probability reaches a threshold, called *top-p sampling*. Remaining probabilities are normalized before drawing a token:

```python
draft_probs = _sampling_probs(
    draft_logits,
    temperature,
    top_p,
    top_k,
)

draft_tokens = _sample_probs(draft_probs)
```

Keep `draft_probs`: verification will need the distribution that actually generated each proposal. We also place sampled IDs into the block:

```python
block_token_ids[:, 1:] = draft_tokens
```

In vanilla DFlash, these draws are independent given the distributions produced by the forward pass. Attention has allowed block representations to interact, but choosing the first proposal does not change the second position's logits.

Draft attention temporarily saved K/V for its anchor and mask representations after reusable context. We remove those temporary entries:

```python
_crop_to(draft_cache, start)
```

With `start=100`, the draft cache retains positions 0 through 99. In the reference implementation, this crop happens immediately after the draft forward pass, before output projection and sampling. Returned block vectors remain available, so removing temporary cache entries does not remove our predictions.

Why discard them? These entries describe representations used to propose a block. Once verification processes actual proposed IDs, fresh target features will describe whichever tokens become confirmed context. Those features provide the context K/V reused in the next round.

### 4. Verify proposals and prepare the next round

Our block now contains an anchor and seven actual proposed token IDs. The target processes all eight together, reusing its cache for the earlier 100 tokens:

```python
output = target(
    block_token_ids,
    position_ids=block_position_ids,
    past_key_values=target_cache,
    use_cache=True,
    output_hidden_states=True,
)
```

Attention inside the target remains causal. Every position reads processed context and earlier positions in this verification block. This lets one pass calculate the same next-token distributions associated with those candidate prefixes.

#### Align target outputs with proposals

The output at an input position predicts its successor. We need to account for this shift when comparing target outputs with draft proposals:

| Target input position | Input token | Its output predicts |
|---|---|---|
| 100 | Anchor | First proposal at 101 |
| 101 | First proposal | Second proposal at 102 |
| 102 | Second proposal | Third proposal at 103 |
| … | … | … |
| 107 | Seventh proposal | Additional token at 108 |

We use the first seven outputs for proposal verification. The final output supplies an additional continuation if all seven survive:

```python
proposal_logits = output.logits[:, :-1, :]
bonus_logits = output.logits[:, -1, :]
```

For greedy decoding, compare proposed IDs with target argmax IDs and count consecutive matches:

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

The cumulative product keeps ones only until the first mismatch:

```text
Proposal:             first  second  third  fourth  ...
Matches target:         1      1      0       1     ...
Accepted prefix:        1      1      0       0     ...
```

Even if the fourth comparison matches, it was calculated using the rejected third proposal as context. Our confirmed sequence continues from the first disagreement. With two accepted proposals, the target's output at the second supplies a continuation; with seven accepted proposals, its final output supplies one.

#### Accept sampled proposals using both distributions

For sampling, checking whether independently drawn IDs match would discard many useful proposals. Instead, we compare the probability assigned to a proposed token by the draft and target.

Let $q_i$ be the distribution used to draw proposal $i$, and $p_i$ the target distribution at that position. Once preceding proposals have been accepted, both refer to the same confirmed prefix. A sampled proposal is accepted with probability:

$$
\alpha_i=\min\left(1,\frac{p_i(\text{proposed token})}{q_i(\text{proposed token})}\right).
$$

This is the acceptance step of *rejection sampling*. If target probability is at least draft probability, the proposal always survives. If draft probability is higher, we accept only a fraction of proposals for that token. A token proposed with probability 0.5 but assigned target probability 0.2 survives with probability $0.2/0.5=0.4$.

The code gathers probabilities of the token IDs actually proposed. Here, `num_proposals` is our proposal count $D=7$:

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

Both arrays have shape `[B, T-1]`. Drawing uniform random values implements the acceptance test, and another cumulative product selects an accepted prefix:

```python
accepted_positions = torch.rand_like(q) * q < p

accepted = (
    accepted_positions.to(torch.int32)
    .cumprod(dim=-1)
    .sum(dim=-1)
    .item()
)
```

#### Select a replacement after rejection

Acceptance accounts for part of the target distribution. The remaining probability determines how we replace a rejected proposal.

For one token $v$, accepted proposals contribute probability $q(v)\min(1,p(v)/q(v))=\min(p(v),q(v))$. Where target probability exceeds that contribution, we still need to supply its missing mass. We obtain a replacement distribution by normalizing the positive difference:

$$
r(v)=\frac{\max(p(v)-q(v),0)}{\sum_u\max(p(u)-q(u),0)}.
$$

Let's use a small vocabulary:

| Token | Draft $q$ | Target $p$ | Accepted probability mass |
|---|---:|---:|---:|
| `cat` | 0.5 | 0.2 | 0.2 |
| `dog` | 0.3 | 0.6 | 0.3 |
| `bird` | 0.2 | 0.2 | 0.2 |

Accepted proposals supply total probability 0.7. The missing 0.3 belongs to `dog`. For this example, every rejected proposal is replaced with `dog`, recovering the target's remaining mass.

In code, the core replacement calculation is:

```python
residual = (
    target_probs[0, accepted]
    - draft_probs[0, accepted]
).clamp_min(0)

residual = residual / residual.sum()
continuation_token = _sample_probs(residual[None])
```

The reference includes handling for numerical edge cases. If every proposal survives, there is no rejected position to correct; we sample the additional token directly from the target's final distribution. In either case, draft and target probabilities must include their actual temperature and filtering settings.

#### Retain only K/V belonging to confirmed tokens

With two accepted proposals, confirmed output ends with:

```text
Position:     0 ... 99 | 100       101        102        103
Confirmed:   [prefix] | anchor   proposal₁  proposal₂  continuation
```

Verification computed target K/V for positions 100 through 107, including proposals after the first rejection. Entries for positions 103 through 107 belong to discarded tokens, so we remove them. Removing the unused end of a cache is called *cache rollback*:

```python
next_start = start + accepted + 1
# 100 + 2 + 1 = 103

_crop_to(target_cache, next_start)
```

A length of 103 retains positions 0 through 102. The new continuation at 103 was selected from output logits, so it has no target K/V yet and becomes the next anchor.

This round has added three new tokens beyond the previously confirmed anchor: two accepted proposals plus one continuation. An all-accepted round adds eight. A stop token or output-length limit can end generation before all that output is used.

The target also returned hidden states for the verification inputs. Which ones should the next draft call receive? The old anchor and accepted proposals are newly processed confirmed context:

```python
target_features = extract_context_feature(
    output.hidden_states,
    model.target_layer_ids,
)

target_features = target_features[:, :accepted + 1, :]
```

The slice includes `accepted + 1` positions because it includes the old anchor. With two accepted proposals, it retains target features for positions 100, 101, and 102. Features for the new continuation cannot be included because the target has not processed that token.

At the next draft call, every draft layer projects these three new context vectors into K/V and appends them after its cached positions 0 through 99:

```text
Reusable draft context:  positions 0 ... 99 + old anchor + two accepted proposals
Next draft block:        new anchor at 103 + masks at 104 ... 110
```

| Point in the round | Target cache | Draft context cache |
|---|---|---|
| Before the first draft call | Positions 0–99 | Empty |
| After drafting and removing temporary block K/V | Positions 0–99 | Positions 0–99 |
| After verification, before rollback | Positions 0–107 | Positions 0–99 |
| After accepting two proposals and rollback | Positions 0–102 | Positions 0–99 |
| Next draft call incorporates fresh target features | Positions 0–102 | Context extended through 102 |

Draft context catches up by projecting fresh target features when the next call begins. The newly confirmed token remains one position ahead of that processed context and supplies another anchor.

### How training prepares the same inputs

We have followed how a drafter uses context and masked positions. Training constructs those inputs from a complete prompt and a response generated by the target, so correct predictions are already available. The target's weights remain fixed during this process, which is called *freezing* the model.

After extracting target features, we choose valid anchor positions inside the response. Each anchor keeps its token ID, while its following positions become masks. For a block of eight, the drafter learns to predict seven response tokens:

```python
offsets = torch.arange(T, device=training_ids.device)
block_positions = anchor_positions[:, None] + offsets[None, :]

block_ids = torch.full_like(block_positions, mask_token_id)
block_ids[:, 0] = training_ids[0, anchor_positions]

labels = training_ids[0, block_positions[:, 1:]]
# Each masked position predicts the response token at that position.
```

Several blocks can share one forward pass. We restrict which query-key pairs are allowed, using an *attention mask*, so a block beginning at 100 reads target features only through 99 and representations inside its own block. Later target features and other draft blocks remain inaccessible:

```text
Available context:   target features at positions 0 ... 99
Draft input:         anchor₁₀₀  MASK₁₀₁   ... MASK₁₀₇
Training targets:    excluded   token₁₀₁  ... token₁₀₇
```

Instead of sampling and verifying, training measures the negative log probability assigned to each correct response token, called *cross-entropy loss*. Earlier predictions receive greater weight because an early rejection makes later proposals unusable. Anchor outputs are excluded. [DFlash training, §4.2](https://arxiv.org/html/2602.06036#S4.SS2)

Draft-side weights, including context projection and decoder layers, are updated. Target weights and shared embeddings and output head remain frozen. There is no incremental verification or rollback loop in this training pass; those operations decide confirmed output during inference.

All seven distributions are computed before the first proposal is sampled. A later position has access to neighboring representations, but its distribution cannot respond to the actual token selected at an earlier position. DSpark starts by changing that final selection step.

## DSpark: condition proposals and budget verification

Suppose our context admits both "of course" and "no problem." Before sampling, a parallel drafter must allow for both continuations. Independent choices can select "of" at one position and "problem" at the next, even if neither complete phrase would have been unlikely on its own.

The issue appears after the draft forward pass. Hidden representations can communicate through attention, but no position knows which token ID its neighbor will eventually select. Repeating a whole Transformer pass after every choice would restore that dependency at substantial cost.

DSpark keeps the expensive computation parallel and adds a small sequential output module. Once a token is selected, that module adjusts scores for the following position using its token ID. A separate confidence module estimates whether proposals will survive, allowing verification length to reflect both expected output and engine cost. [DSpark architecture, §3](https://arxiv.org/abs/2607.05147)

### 1. Produce proposals that depend on preceding choices

#### Align input positions with predictions

DSpark reuses DFlash's context features and parallel draft layers, but changes which outputs produce proposals.

DFlash takes eight input positions and uses seven outputs after excluding its anchor. DSpark trains the output at the anchor position to predict the next token, and every later output predicts one position ahead. Seven input positions can supply seven proposals:

| Method | Input positions | Outputs used | Proposed positions |
|---|---|---|---|
| DFlash | Anchor at 100; masks at 101–107 | 101–107 | 101–107 |
| DSpark | Anchor at 100; masks at 101–106 | 100–106 | 101–107 |

In both cases, the anchor remains a confirmed token at 100. Using its output makes a prediction for 101; it does not resample the anchor.

$D=7$ denotes seven proposals for either method. This avoids relying on a `block_size` setting whose interpretation differs between implementations. After one parallel pass, DSpark has:

```text
hidden:       [B, D, H]
base_logits:  [B, D, vocab_size]
```

Base logits are the vocabulary scores before predecessor-dependent correction. Every position's scores are already available, so the next module can work without repeating attention or the MLP.

#### Convert a predecessor token into a vocabulary adjustment

For its simplest output module, DSpark uses only the immediately preceding token. Depending on one preceding step is called a *first-order Markov* dependency, so this module is called a *Markov head*.

At the first proposed position, its predecessor is the confirmed anchor. At later positions, it is the preceding sampled proposal. The module converts that ID into an adjustment for every vocabulary score.

One way to implement such a correction would be a $V\times V$ table, where $V$ is vocabulary size. A predecessor selects one row, and that row contains adjustments for all possible successors. For a large vocabulary, storing the complete table is expensive.

DSpark instead uses two matrices with a small intermediate width $r$:

$$
W_1\in\mathbb{R}^{V\times r},\qquad
W_2\in\mathbb{R}^{r\times V}.
$$

Their product represents the transition table through a *low-rank factorization*. The paper uses $r=256$ by default. Looking up one row of $W_1$ gives a predecessor vector; multiplying it by $W_2$ produces the vocabulary adjustment:

$$
\operatorname{bias}(\text{previous token})
=W_1[\text{previous token}]W_2.
$$

The implementation can express this as an embedding lookup followed by a linear projection:

```python
previous_features = predecessor_embedding(previous_token)
# [B, r]

transition_bias = transition_projection(previous_features)
# [B, vocab_size]

scores = base_logits[:, position] + transition_bias
# [B, vocab_size]
```

For a predecessor such as "of," the correction can favor "course" over "problem." Context still matters through `base_logits`, which already came from target features and draft layers. The added bias tells this position which predecessor was actually chosen.

For the vanilla Markov head, a particular predecessor has the same bias vector wherever it appears. The combined scores still depend on position and context because base logits differ. More elaborate variants can make the correction itself depend on hidden state or earlier history.

#### Sample through the sequential head

The simplest complete proposal loop is:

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

This is simplified code for the paper's Markov variant. The [Speculators head implementation](https://github.com/vllm-project/speculators/blob/7a58fc56217632d8d179b665734fa2269e8d9ffa/src/speculators/models/dspark/model_definitions.py) uses the same embedding-and-projection construction.

After choosing a proposal, we use its ID for the next correction. That part must run sequentially. However, all draft layers and the base vocabulary projection ran once for every position together. DSpark calls this split *semi-autoregressive generation*: a parallel network does most of the computation, while a smaller output module follows sampled tokens in order.

Each position constructs and selects from vocabulary-wide corrected scores. Its cost depends on vocabulary size, rank, hardware, and how those operations are implemented.

The paper also evaluates an output module carrying a compact state across positions, a *recurrent neural network*, or RNN, head. It combines previous state, predecessor embedding, and current parallel hidden state to compute a new state and correction. This gives later choices access to more than one preceding token. The paper's main offline comparisons use the basic Markov head by default.

### 2. Decide which proposals deserve verification

A better sequence can increase accepted output, but verifying every computed proposal can still waste target work. Under heavy load, rows spent checking a low-probability suffix could have served other requests.

To make this decision, we need two pieces of information: how likely each prefix is to survive, and what processing it costs. DSpark learns the first estimate and measures an engine capacity curve for the second.

#### Predict acceptance before drawing a token

At a proposed position, both its parallel hidden state and predecessor embedding are already available. A learned projection combines them and produces a scalar score:

```python
confidence_features = torch.cat(
    [hidden[:, position], previous_features], dim=-1
)
confidence_logit = confidence_projection(confidence_features)
confidence = confidence_logit.sigmoid()
```

The sigmoid maps that score to a value between zero and one. This *confidence head* estimates acceptance probability at the current position, conditional on all preceding proposals surviving.

Its target is an average over possible token draws. At a fixed prefix, let $p$ be the target distribution and $q$ the corrected proposal distribution. Averaging our rejection-sampling acceptance rule gives:

$$
c^*=\sum_v q(v)\min\left(1,\frac{p(v)}{q(v)}\right)
=\sum_v\min(p(v),q(v)).
$$

The right side sums probability mass shared by the two distributions, called *probability overlap*. Identical distributions have overlap one; distributions concentrating on different tokens have less overlap.

During training, target outputs allow that value to be calculated. During inference, running the target just to obtain it would spend the verification work we were trying to budget. The confidence head predicts it cheaply from draft features instead. [Confidence prediction, §3.2.1](https://arxiv.org/abs/2607.05147)

The estimate is available before sampling because it averages acceptance over the current token's possible values. It does not require the acceptance ratio of a token already drawn.

#### Account for preceding rejections

Suppose the fourth proposal has estimated acceptance probability 0.25 conditional on reaching it. We cannot count a quarter of a new token per round unless earlier proposals always survive. To reach that fourth position, all three preceding proposals must have been accepted.

Let $c_i$ be predicted conditional acceptance at position $i$. Estimated survival through position $j$ is:

$$
a_j=\prod_{i=1}^{j}c_i.
$$

An illustrative block gives:

| Proposal | Conditional confidence $c_j$ | Estimated prefix survival $a_j$ |
|---|---:|---:|
| First | 0.90 | 0.900 |
| Second | 0.80 | 0.720 |
| Third | 0.50 | 0.360 |
| Fourth | 0.25 | 0.090 |

The fourth proposal contributes only if the entire prefix survives, with estimated probability 0.09. Summing these survival probabilities gives expected accepted draft count. Add the target-generated continuation to estimate all new committed tokens for a verification prefix of length $\ell$:

$$
\mathbb{E}[\text{new tokens}]
\approx 1+\sum_{j=1}^{\ell}a_j.
$$

For the first two proposals, this is $1+0.9+0.72=2.62$ tokens. For all four, it becomes 3.07. Extending verification from two to four proposals buys only 0.45 additional expected tokens in this example.

Because estimates are multiplied, consistently overconfident predictions can distort prefix survival. DSpark adjusts their scale on held-out examples, a process called *calibration*. The paper fits a temperature for each position from left to right, matching cumulative survival estimates more closely to observations.

#### Compare useful output with measured step cost

The additional 0.45 tokens might still be worth verifying if extra rows are cheap. Under another load, they might reduce aggregate output rate. A fixed confidence cutoff cannot express both situations.

DSpark profiles how many engine steps can run per second at different verification-row counts. With $R$ requests and $\ell_r$ admitted proposals for request $r$, the target processes:

$$
N_{\text{rows}}=\sum_{r=1}^{R}(1+\ell_r).
$$

Every request includes an anchor row, even when zero proposals are admitted. Here, rows count tokens processed in a target step, while $R$ counts independent requests.

Using prefix-survival estimates, useful output across those requests is:

$$
\widehat{n}_{\text{out}}
=\sum_{r=1}^{R}\left(1+\sum_{j=1}^{\ell_r}a_{r,j}\right).
$$

Multiplying estimated output per step by profiled steps per second gives an estimated token rate. The scheduler can compare the benefit of admitting another proposal with its effect on step cost.

For our single-request example, suppose round costs follow this illustrative table:

| Proposals verified | Expected new tokens | Illustrative round time | Estimated output rate |
|---|---:|---:|---:|
| 0 | 1.00 | 10.0 ms | 100 tokens/s |
| 1 | 1.90 | 10.4 ms | 183 tokens/s |
| 2 | 2.62 | 11.0 ms | 238 tokens/s |
| 3 | 2.98 | 12.0 ms | 248 tokens/s |
| 4 | 3.07 | 14.5 ms | 212 tokens/s |

These are example costs, not measured DSpark benchmark results. The fourth proposal adds only 0.09 expected tokens and makes the round sufficiently slower to reduce output rate. Different engine costs can favor a different prefix length.

Across requests, the paper favors extensions with greater prefix-survival estimates and uses its profiled step curve to choose verification work. The cost model treats row count as the main source of step-time variation in its deployment. Another system may need context length and other variables in its cost table. [Hardware-aware scheduling, §3.2.2](https://arxiv.org/abs/2607.05147)

#### Make admission decisions in the right order

There is a subtle dependency here. Confidence for the next position uses the previous sampled token. If we sample a whole block and search backward for its most favorable cutoff, later confidence can reveal token values that influence whether earlier tokens are admitted. That selection can change the distribution of output.

The paper's synchronous scheduler commits extensions in order and stops when estimated throughput no longer improves. For one request, the relevant order is:

```text
Use hidden state and preceding token to estimate next-position acceptance
    → decide whether to admit that position
    → sample its token if admitted
    → use that token when considering the following position
```

An admission decision uses information available before drawing its own token. The production system adds adaptations for asynchronous execution and irregular hardware capacity curves. Those implementation choices matter when carrying this scheduling idea into an actual serving engine.

### 3. Verify and continue generation

After scheduling, the target receives an anchor plus the admitted prefix. Verification uses the corrected distributions that generated those proposals. Base logits alone would give different proposal probabilities and incorrect acceptance accounting.

If two proposals survive, cache handling follows the same positions as our DFlash example. Retain target K/V through the second accepted proposal, extract target features for the old anchor and accepted proposals, and use the new continuation as the next anchor. Computed but unverified suffixes contribute no confirmed output.

### How training prepares the added heads

During training, known preceding response tokens can be supplied to the correction head at all positions. This is called *teacher forcing*. Basic Markov corrections can be calculated together from those known predecessors, even though inference must follow sampled choices. Shifted output alignment also means the anchor-position output is trained to predict its successor.

The paper combines losses for predicting correct tokens, matching target probability distributions, and estimating probability overlap. Earlier positions receive greater weight. Target weights and shared embeddings and output head remain frozen; draft layers, correction head, and confidence head learn. [DSpark training, §3.3](https://arxiv.org/abs/2607.05147)

## DFlash2: improve representations and candidate selection

After a draft pass, vocabulary scores often contain several plausible next tokens. DSpark adjusts all of those scores using the selected predecessor. DFlash2 starts with a narrower question: if a useful continuation is already near the top, can we choose it from a short list instead?

Inco examines this on a five-layer Qwen3-4B drafter on GSM8K. It measures whether a reference token appears among the highest-scoring candidates, called *candidate recall*, conditioned on earlier predictions being correct:

| Proposed position | Reference token is top choice | Reference token is in top 16 |
|---|---:|---:|
| First | 85.4% | 99.5% |
| Final | 72.9% | 87.8% |

At the first position, the reference token is almost always among 16 candidates, even when the top choice is wrong. At the final position, more shortlists miss it entirely. Those observations suggest two related problems: selecting a useful token from an existing list, and producing better lists for later positions. [DFlash2 candidate analysis](https://inco.ai/blog/dflash2/#the-right-tokens-are-already-there)

DFlash2 adds a module for each. Inside draft layers, neighboring positions exchange information through a small local operation. After the output head, a selector chooses candidates using the preceding selected token.

### 1. Mix neighboring representations inside draft layers

#### Give local dependencies their own operation

DFlash attention reads a long processed context and a short draft block. A masked position can already attend to its neighbor, but that neighbor shares attention with many context positions. Inco's analysis reports that attention assigned to block positions decreases from about 30% in the first layer to 8% in the fifth.

Adding layers can improve later predictions, but also repeats whole attention and MLP computations. DFlash2 keeps attention and adds a smaller operation dedicated to nearby positions. [Local-mixing motivation](https://inco.ai/blog/dflash2/#suffix-decay-is-a-local-problem)

Consider one feature channel at a masked position. We can combine its current value with the value at the preceding position. If those values are 2 and 5, coefficients 0.8 and 0.2 give $0.8\times2+0.2\times5=2.6$. Apply that calculation to every channel and position, and each vector receives local information without waiting for a token to be sampled.

This channel-by-channel operation is called a *depthwise convolution*. It reads two offsets, also called *taps*: the current position and one position back. Writing vector multiplication element by element with $\odot$, we have:

$$
\operatorname{Conv}(x)_t
=k_{t,0}\odot x_t+k_{t,1}\odot x_{t-1}.
$$

Here, $x_t$ is the current representation, $x_{t-1}$ its predecessor, and $k_{t,0}$ and $k_{t,1}$ their coefficients. Learned coefficients can be negative and need not sum to one.

All source vectors exist before convolution begins, so positions can compute these updates in parallel. There is no token-selection loop inside it.

#### Make coefficients depend on current features

Using fixed coefficients would apply the same local filter at every position. DFlash2 also computes a correction from the current representation, producing a *dynamic convolution* whose coefficients change with content.

Its coefficient combines a learned base value for each channel with a dynamic correction shared by a small channel group. For tap $o$ and channel $c$:

$$
k_{t,o,c}=b_{o,c}+\delta_{t,o,g(c)}.
$$

The base $b$ is shared across positions. A linear projection produces $\delta$ from the current hidden state, and $g(c)$ identifies the group containing channel $c$. In the reported configuration, 16 channels share one correction per tap. Their base coefficients can still differ.

For width $H$, grouping reduces the required dynamic outputs per tap from $H$ to $H/16$. The [reference implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) generates two correction sets in one projection: one for a sublayer's input and one for its output. With two taps, shapes become:

```text
Normalized input:       [B, T, H]
Projected corrections:  [B, T, 2 * 2 * (H / 16)]
Reshaped corrections:   [B, T, 2, 2, H / 16]
                               |  |
                          input/  tap
                          output
```

Both sets are computed from normalized sublayer input. The output-side operation uses its prepared set after attention or the MLP has finished; it does not generate another set from that output.

Once effective coefficients have been formed, the two-tap calculation can be expressed as:

```python
previous = torch.zeros_like(x)
previous[:, 1:] = x[:, :-1]

mixed = current_coefficients * x
mixed = mixed + previous_coefficients * previous
```

This excerpt assumes one block per batch item. Flattening several training blocks into one sequence requires the predecessor read to reset at each boundary, so one block cannot receive another block's anchor or mask representation.

#### Start local mixing from the anchor

Our draft tensor begins with a known anchor and seven masks. The public reference pads the predecessor of the anchor row with zeros:

```text
Current row:       anchor    first mask    second mask    ...
Previous source:   zeros     anchor        first mask     ...
```

For the first proposed position, the previous vector is the anchor representation. Later masks read representations from preceding masks. Those representations can become informative as draft layers update them.

Convolution needs no state from the previous decoding round: the current block already contains its anchor. Attention retains the earlier context relationship, while convolution provides a local path through current block vectors.

#### Follow the full decoder layer

DFlash2 applies convolution before and after attention, and before and after the MLP:

```text
Block representations
    |
  RMSNorm
    |
  input convolution
    |
  attention ← target context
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

Two modules provide these four applications. One prepares input-side and output-side kernels around attention; the other does the same around the MLP.

If we look at the attention part, the saved residual stays outside those operations:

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

Input convolution changes block vectors before queries and block K/V are projected. Output convolution changes the attention update before it is added back to the saved block input. Target context still enters through its existing feature projection and K/V path.

The MLP has a corresponding wrapper with separate weights. After all layers and output normalization, DFlash2 returns the same `[B, T, H]` block shape we saw in DFlash. We can exclude the anchor output and use the shared vocabulary head as before.

### 2. Choose a sequence from short candidate lists

#### Keep the strongest candidates at each position

The output head has now produced scores from locally mixed representations. Before considering any particular predecessor, each position's score is called its *unary score*. DFlash2 keeps the top $K$ candidates at each proposed position, with $K=16$ in the reported configuration:

```python
unary_scores, candidate_ids = torch.topk(
    draft_logits,
    k=selector_top_k,
    dim=-1,
    sorted=False,
)
# Both tensors: [B, D, K]
```

Both arrays have shape `[B, D, K]`: one stores vocabulary token IDs, and the other stores their base scores. The selector can choose only among those IDs.

This still requires the base vocabulary projection. The saving concerns the extra predecessor-dependent work: it adjusts $K$ candidate scores instead of producing a new correction for every vocabulary token at each sequential step. Keeping top-K candidates for selection is also separate from optional top-k sampling settings elsewhere in a serving system.

#### Compare a predecessor with each candidate

We need a compatibility score for a possible predecessor and current candidate. DFlash2 assigns each vocabulary token two compact vectors: one for its role as a predecessor and one for its role as a successor. An embedding table containing these vectors is called a *codebook* in the implementation.

Separate tables let the two roles have different representations. The current draft hidden state is projected into the same compact width, reported as 256, so context can influence which parts of a predecessor-successor match matter.

Using $e_{\text{prev}}$ and $e_{\text{next}}$ for the two lookups and $g(h_i)$ for projected hidden state, the score is:

$$
s_i(\text{previous},\text{candidate})
=\ell_i(\text{candidate})+
\left\langle
 e_{\text{prev}}(\text{previous})\odot g(h_i),
 e_{\text{next}}(\text{candidate})
\right\rangle.
$$

The first term is the candidate's unary logit. The second multiplies predecessor features by current context features and compares the result with successor features through an inner product. That product sums to one adjustment per candidate.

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

At the first proposed position, `previous_token` is the anchor. At later positions, it is the preceding selected proposal. A candidate's final score depends on its own base prediction, that actual predecessor, and current draft context.

These equations describe inference with released codebook tensors. Their presence does not by itself tell us whether the original training learned every table entry independently or used another parameterization before exporting them.

#### Walk through the candidate path

With candidate scores defined, we can follow a complete selection loop:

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

For greedy selection, each position takes its best candidate given the chosen predecessor. With sampling, it normalizes the $K$ scores using temperature, draws an index, and records that distribution in `q_rows`. The selected token becomes the predecessor for the next position.

Where does the parallel scoring described in the blog fit? Adjacent positions each have candidate lists. We can score every predecessor-candidate pair before selecting a path, producing a $K\times K$ table per later position. The first position needs only a row for the known anchor:

```text
Anchor row → first candidate choice
                 |
          row for that choice → second candidate choice
                                    |
                             row for that choice → ...
```

Once pair tables exist, the sequential work is choosing a column and using its token ID to identify the next row. The [public Python selector](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) computes only the chosen predecessor's row inside its loop, rather than materializing all pairs. Both express the same local score.

Greedy path selection chooses the best immediate successor. It does not search all complete paths to maximize summed scores. A more expensive search would be a separate decoding change whose accepted output and time need measurement.

### 3. Verify with the selector's proposal distribution

Target verification processes the anchor and selected proposals. Rejection sampling uses the selector's proposal distribution for $q$.

At one position, selector probabilities are nonzero only on its candidate set:

$$
q_i(v)=
\begin{cases}
\operatorname{softmax}(s_i/\tau)_v,&v\text{ is a candidate},\\
0,&\text{otherwise}.
\end{cases}
$$

Instead of storing vocabulary-wide probabilities, the reference keeps candidate IDs and probabilities with shape `[B, D, K]`. The selector shown here uses temperature on candidate scores. Target sampling can apply its own configured transformations; verification needs each side's actual distribution.

For a rejected position, we begin with target probabilities and subtract selector probabilities at their vocabulary IDs:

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

This is the positive-difference replacement calculation from our earlier example. Outside the candidate set, draft probability is zero, so target mass remains available for replacement sampling. Candidate restriction can reduce expected acceptance, while correct rejection sampling still accounts for the full target distribution.

After verification, cache handling returns to the existing round. Remove temporary draft-block K/V, retain target K/V for the confirmed prefix, and pass fresh target features for the old anchor and accepted proposals to the next draft call. Local convolution adds no cross-round state to roll back.

### What training information is available?

The public blog and reference source explain how released DFlash2 weights run, but do not specify its complete original selector-training objective.

The [Speculators reproduction](https://github.com/vllm-project/speculators/blob/7a58fc56217632d8d179b665734fa2269e8d9ffa/docs/user_guide/algorithms/dflash2.md) provides explicit experimental objectives for base predictions and teacher-forced candidate selection, with different choices for handling candidate misses. They do not establish the original authors' exact objective or parameterization.

## Comparing the three decoding rounds

DFlash produces independent token draws after one parallel draft pass. DSpark corrects vocabulary scores using preceding choices and estimates which prefixes deserve verification. DFlash2 changes representations inside the draft model and conditions selection on a short candidate list.

| Part of the round | DFlash | DSpark | DFlash2 |
|---|---|---|---|
| Context input | Selected target hidden features | Same context-feature approach | Same context-feature approach |
| Expensive draft pass | Parallel block computation | Parallel block computation | Parallel computation with local convolutions |
| Output selection | Independent per-position choices | Sequential vocabulary-score correction | Sequential choice among top-K candidates |
| Predecessor information | Neighbor representations in attention | Actual preceding token in correction | Neighbor mixing and actual preceding token in selection |
| Verification budget in this walkthrough | Fixed proposal count | Confidence and profiled engine cost | Fixed proposal count |
| Probabilities used for rejection sampling | Draft distributions | Corrected distributions | Candidate-selector distributions |

A serving engine can add verification-budget control to multiple model families, so confidence scheduling is not the only possible way to vary verification work.

Inco reports a matched-training Qwen3.5-4B comparison with mean acceptance lengths of 4.92 for DFlash, 5.49 for DSpark, and 5.97 for DFlash2 across five tasks. The setup uses thinking mode, temperature 1, top-p 0.95, top-k 20, and presence penalty 1.5. Reported lengths include the target-generated continuation. [Author comparison](https://inco.ai/blog/dflash2/#putting-it-together)

Those results compare useful output per round for the reported checkpoints and setup. Serving time also includes the cost of producing and checking those tokens. DSpark's production evaluation measures confidence scheduling under deployment load, while Inco's table compares draft quality in its reported setup.

For my own study, I wanted to look inside the distributions behind accepted length. How often was a useful token unavailable? How much did selection change its probability? And how often did verification stop before later proposals could contribute?

## Experiments: understand where proposals fail

Training a strong drafter for every architectural idea would require substantial compute. Inspecting a public DFlash2 checkpoint gives us a cheaper way to narrow the questions first. I looked at inference traces containing candidate lists, proposal probabilities, and verification results.

The results below come from the existing seven-proposal trace summary. Ranges describe variation across its summarized workloads, rather than confidence intervals. These are observations of checkpoint behavior and fixed-prefix comparisons; we have not retrained an alternative architecture or measured a new serving configuration here.

### 1. Separate missing candidates from probability mismatch

#### Define what the selector has available

A selector can only choose tokens its candidate list contains. At one verified position, let $C$ be that set and $p$ the target distribution. We measure how much target probability sits inside the list:

$$
\operatorname{coverage}(C)=\sum_{v\in C}p(v).
$$

Coverage describes available target mass. It says nothing yet about how the selector allocates its own probability among those candidates.

Let $q$ be the selector's distribution at the same prefix. The shared probability mass is:

$$
\operatorname{overlap}(p,q)=\sum_v\min(p(v),q(v)).
$$

This overlap is the target used to train DSpark's confidence head. At a fixed prefix, it equals expected acceptance probability for a token drawn from $q$ under rejection sampling. So coverage tells us what the candidate set makes available, while overlap tells us how much the actual proposal distribution shares with the target.

For example, suppose the target assigns 0.2 to `cat`, 0.6 to `dog`, and 0.2 to `bird`. The selector retains only `cat` and `dog` and gives each probability 0.5:

| Token | Target $p$ | Proposal $q$ | Shared mass |
|---|---:|---:|---:|
| `cat` | 0.2 | 0.5 | 0.2 |
| `dog` | 0.6 | 0.5 | 0.5 |
| `bird` | 0.2 | 0.0 | 0.0 |

Candidate coverage is 0.8. Overlap is only 0.7, because the proposal assigns too little probability to `dog` despite retaining it. Of the missing 0.3 acceptance mass, 0.2 sits outside candidates and 0.1 is unmatched inside them.

For distributions supported on $C$, we can write that split exactly:

$$
1-\operatorname{overlap}(p,q)
=
\underbrace{\sum_{v\notin C}p(v)}_{\text{target mass outside candidates}}
+
\underbrace{\sum_{v\in C}\left[p(v)-\min(p(v),q(v))\right]}_{\text{unmatched target mass inside candidates}}.
$$

A diagnostic for one position can calculate both terms directly:

```python
coverage = target_probs[candidate_ids].sum()
overlap = torch.minimum(target_probs, proposal_probs).sum()

outside_loss = 1.0 - coverage
inside_loss = coverage - overlap
```

This example expresses `proposal_probs` over the full vocabulary, with zeros outside candidates. Compact candidate arrays can calculate the same quantities without expanding every row.

#### Read the measured split

Across the summarized workloads, missing candidate support accounts for 3.6–7.2 percentage points of expected acceptance loss. Probability mismatch within the candidate set accounts for 12.9–18.3 points, or 72–79% of observed loss.

The first proposed position makes this especially visible. Its top-16 list covers 97–99% of target probability, while measured acceptance is 78–87%. Even with nearly all useful target mass present, choosing probabilities that agree with the target remains a substantial problem.

The decomposition identifies where mass is lost; recovering it still requires a model that can infer more suitable probabilities from available features.

#### Check a wider list before changing the model

A token missing from top 16 might be ranked seventeenth or far below every plausible candidate. Those cases suggest different next steps. We can inspect larger lists from recorded logits before deciding whether to change representations or widen selection.

At the final proposed position, reference-token recall is 93.2–96.6% for top 16 and 98.8–99.7% for top 128 in the saved diagnostics. Here, recall asks whether the diagnostic's reference token appears, while coverage sums target probability across every included token.

Expanding from 16 to 128 candidates also includes 3.0–5.7 percentage points more target mass across recorded verification positions. Useful alternatives often remain in a wider shortlist.

A wider selector must still score, normalize, and sample a different set of candidates. Its probabilities and execution time will change. To turn this observation into a serving result, we would need correct rejection sampling with that new distribution and matched timing measurements.

### 2. Locate the selector's contribution

We can hold an observed prefix and its target distribution fixed, and compare overlap for the recorded base and selector distributions. This asks what selection changes at that particular context before dealing with its effect on future generated contexts.

The difference varies strongly by position. At the first proposal, selector overlap is around 0.3 percentage points below the base distribution. At the final proposal, it is 12.8–14.1 points higher.

The first position follows a confirmed anchor. Later positions must respond to a selected draft predecessor, so treating the selector as equally useful at every position would hide an important pattern. The measurements suggest evaluating early and late behavior separately.

They also give us a reason to question a seemingly reasonable shortcut: skip selection when the base distribution is confident. At the final position, some cases give the base top token probability at least 0.9, but the selector chooses another token. Within that subset, selector overlap exceeds base overlap by 62.8–71.5 percentage points.

A distribution can concentrate almost all its probability on a token the target dislikes. High base confidence does not guarantee agreement with target probabilities. In these cases, overriding a confident base choice can help substantially.

Those large overrides are only part of the result. Averaged over all final-position observations, that subset contributes 1.2–1.8 points of overlap gain. The total measured selector advantage is 12.8–14.1 points, so other confidence ranges and less dramatic probability changes also contribute.

The rejection ratios offer another view. Among rejected proposals, 51–57% have acceptance probability below 0.1, while only 1.1–1.6% have probability at least 0.9. Most rejections occur for tokens with low target-to-draft probability ratios, rather than highly acceptable tokens rejected by an unlucky uniform draw.

These comparisons keep prefixes fixed. Removing a selector during generation would change earlier choices and later contexts, so a complete removal experiment would test more than the local overlap difference measured here.

### 3. Explain accepted length through prefix survival

#### Separate reaching a position from accepting it

A seven-proposal block computes seven predictions, but verification does not give each an equal opportunity to contribute. If the third proposal is rejected, the following four cannot extend that round's accepted prefix.

*Reach rate* measures how often preceding proposals survive so verification arrives at a position. *Conditional acceptance* measures how often a proposal is accepted once reached:

| Measurement | What its denominator includes |
|---|---|
| Reach rate at a position | All rounds |
| Conditional acceptance at a position | Rounds that reached that position |
| Accepted drafts divided by proposed drafts | All proposals, including unused suffixes |

The final position is reached in only 16–33% of rounds in these traces. Once reached, its acceptance rate is 76–83%, comparable to or higher than the second position in the summarized workloads.

Low final-position contribution is not enough to conclude that its prediction distribution has collapsed. Many rounds stop earlier. At the same time, reached positions belong to prefixes already selected by successful earlier verification, so they do not represent every possible block context.

Average accepted draft count is 2.56–3.66 out of seven proposals. All seven survive in 12–27% of rounds. Dividing accepted count by seven gives the reported overall acceptance fraction of 36.5–52.3%, but that fraction includes proposals made unusable by earlier rejection.

For one round:

```text
Seven proposals computed
    → first accepted
    → second accepted
    → third rejected
    → four later proposals unused for committed output
```

This round accepts two proposals. It does not independently test whether every unused later proposal would have been correct under some other prefix.

#### Calculate why early changes can affect more output

In the saved summary, rejection occurs within the first two positions in 28–43% of rounds. Improving an early proposal can allow several later proposals to contribute.

Let $c_i$ denote actual acceptance probability at position $i$ conditional on all earlier proposals being accepted. Expected accepted draft count is:

$$
\mathbb{E}[\text{accepted drafts}]
=\sum_{j=1}^{D}\prod_{i=1}^{j}c_i.
$$

This has the same prefix structure as DSpark's scheduling estimate. The first probability appears in every product. The last appears only in the final product.

Holding other conditional probabilities fixed, the saved local calculation estimates that increasing first-position acceptance by one percentage point affects expected accepted count about 13–20 times as much as the same increase at the last position.

A real model intervention may change multiple positions and its own computation cost, so the local sensitivity is not a throughput prediction.

### 4. Inspect local convolution contributions

The original notes include a diagnostic, labeled P1, that measures whether larger convolution contributions are associated with lower acceptance probability. It compares layers, application points, and proposed positions.

The sign varies. Some final-layer MLP measurements have a negative association, but a stronger negative association also appears at the first proposal. This does not identify a problem specific to later block positions, nor does it show that reducing neighbor mixing would improve predictions.

An intervention would need to alter the operation and compare matched generation runs.

### 5. Connect proposal quality to generation time

GSM8K has a larger mean accepted draft count than MATH500 in the saved runs, while MATH500 has higher measured tokens per second. More useful output per round does not guarantee more output per second.

Prompt and output lengths affect the work performed, and different workloads can incur different round costs. The trace summary does not include a draft-versus-verification timing breakdown or a paired ordinary-decoding baseline, so it cannot establish which module explains that ordering or a new end-to-end speedup.

A next experiment should connect a specific quality change to its execution cost. For a wider candidate list, measure selection time and correct rejection sampling alongside accepted output. For an early-position change, measure how often verification reaches later positions. For a verification-budget policy, measure aggregate throughput and per-request latency at matched load.

