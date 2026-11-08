# Inside Diffusion-based Speculators: DFlash, DSpark, and DFlash 2


<blockquote class="intro-quote">
  <span class="intro-quote-mark opening" aria-hidden="true">“</span>
  <p>Diffusion LLMs are rising. Well.. at least Diffusion-based "draft models" are rising.</p>
  <span class="intro-quote-mark closing" aria-hidden="true">”</span>
</blockquote>

Speculative Decoding is arguably one of the most crucial optimization used in current LLM inference stack. Using the same hardware, same model, just by pure power of software, we can gain 3 ~ 6x improvement, lossless!

Speculative Decoding is a method where we generate cheaper draft tokens and verify it with a large model, also called as _target model_. Usually we would introduce a lightweight draft model, which proposes a few tokens, and the large target model verifies them together and we retain the accepted prefix. The more tokens we accept per verification, the fewer target forward pass we would need, leading to reduced decode latency.

However, there's a catch. Many strong speculative decoding methods, including EAGLE-3, still generate their draft tokens in an autoregressive manner. Even though the target verifies multiple tokens at once, the drafter proposes tokens one at a time, limiting the full tokens it can propose - since the more token it proposes, the bigger the draft latency becomes. This brings us a fundamental question to: _what if we could parallelize the drafting stage, too?_

This is the main idea behind DFlash.  Instead of producing each proposal sequentially, DFlash uses a lightweight block-diffusion-style model to predict an entire block in a single forward pass. By conditioning this model on hidden states extracted from the target, it can generate useful proposals without having to be a strong standalone language model.

More recently, **DSpark** and **DFlash 2** have extended this design. Both preserve much of the parallel drafting advantage while introducing inexpensive mechanisms to improve how proposed tokens align together. DSpark also considers a systems-level question on which draft tokens are actually worth spending target verification compute on?

![[Pasted image 20261108135130.png]]
https://vllm.ai/blog/2026-11-04-kimi-k31-pro
![[Pasted image 20261108135216.png]]
https://vllm.ai/blog/2026-10-15-muse-spark-open

We can see a similar trend in recent model releases in inference engines like vLLM, where it used to support EAGLE-3 or EAGLE-based methods until the start of this year. But now recently released models seems to be moving to DFlash-based methods such as DSpark.

In this article, we'll work through these systems from the inside.

We'll begin with a complete speculative decoding iteration, then progressively open up DFlash's architecture: target hidden-state extraction, KV injection, block attention, sampling, verification, and cache management. Once we establish the baseline, we'll see exactly what DSpark and DFlash 2 changes and why. Finally, we will connect their architectural decisions to execution cost, acceptance length, and some measurements from my own experiments with a public DFlash 2 checkpoint, while being GPU poor 🥲

By the end of this, hopefully we can build a reusable mental model of diffusion-based speculative drafting that you can use when reading recent speculative decoding implementations or reasoning about future designs!

# I. Building the Mental Model
## Brief Review of Speculative Decoding

Before diving into diffusion-based drafting, let's quickly revisit speculative decoding and the few concepts we'll need throughout this article. Don't worry, this section won't be long!

The basic idea is pretty straight forward: instead of generating every token using an expensive target model, we use a lightweight draft model to propose several future tokens, then verify them together in a single target forward pass.

The target processes these proposed tokens under causal attention, temporarily treating each positions as the actual continuation. Using rejection-sampling method, it keeps the longest accepted prefix. If a proposal is rejected, we sample a corrected continuation. If all proposals are accepted, we can sample an additional bonus token from the target's final distribution. 

So what determines whether speculation is useful? Or in other words, what is the main objective in speculative decoding? I think DSpark's equation here shows a helpful way to think about this.

![[Pasted image 20261108155606.png]]

$$[  
T_{\text{token}}  
\approx  
\frac{  
T_{\text{draft}}+T_{\text{verify}}+T_{\text{overhead}}  
}{  
\mathbb{E}[N_{\text{new}}]  
}  
]$$
This gives us three ways to improve speculative decoding:

1. Make the draft cheaper / faster.
2. Increase the number of accepted proposals.
3. Make verification and its surrounding execution more efficient.

So a good speculator either needs to push boundaries in these three areas to get the better end-to-end performance. We will come back to this equation throughout the article so keep in mind!

I think this is all we need for now, at least for this article. For a more detailed introduction, I recommend reading my notes on rejection sampling or these [two helpful](https://leoniemonigatti.com/blog/speculative-decoding.html) [blogs](https://jwlabs.vercel.app/post/speculative-decoding-first-principles) I found helpful.

## From Sequential to Parallel Drafting

Speculative decoding (before DFlash) has an interesting asymmetry where **verification is parallel, but drafting doesn't necessarily have to be.**

For example in EAGLE-3, which is still arguably one of the most widely used speculative decoding methods, draft tokens autoregressively. To propose seven tokens, the drafter performs seven sequential prediction steps, with each step depending on previously generated tokens.

Meanwhile, the target model can verify all seven proposals in a single forward pass.

![Sequential vs parallel drafting: EAGLE-style drafting runs seven draft steps one after another, while DFlash feeds target hidden states plus the anchor and 7 masks into one draft transformer pass that outputs all seven tokens](../assets/notes/inside-diffusion-based-speculators/seq-vs-parallel.svg)

DFlash, which was first introduced earlier this year, takes advantage of this opportunity. Instead of proposing tokens one by one, it uses a block-diffusion style draft model that predicts several future positions **together**, in a single forward pass.

Simple as it sounds, drafting tokens in parallel raises two kinds of questions.

> **First, how can DFlash predict the seventh token without knowing what it sampled for the first six?**

If we think of an autoregressive model, it  explicitly conditions on previously generated tokens. DFlash must somehow model relationships between unknown positions without having their actual token IDs.

> **Second, how does a small draft model predict multiple future tokens accurately enough to be useful?**

Predicting an entire block from scratch would be difficult, especially with a lightweight model. DFlash needs a way to reuse the contextual information (previous tokens) already computed by the target.

These two questions lead us directly to DFlash's architecture. We will also come back to these questions why later methods such as DSpark and DFlash 2 introduce additional mechanisms for modeling token dependencies.

## Big Picture on How DFlash Works

Before diving into decoder layers, let's understand the complete system in a TLDR version.

At a high level, DFlash still follows the familiar draft–verify loop. The target model processes the input prompt in parallel, a lightweight drafter proposes several future tokens, and the target verifies those proposals. The accepted tokens become part of the confirmed context, and the process repeats.

The part we should focus on is **what the drafter receives and how it produces its proposals.**

Instead of relying entirely on its own token representations, the drafter receives hidden features extracted from the target model. It uses these features as context while processing an entire block of future positions in parallel.

For a concrete understanding, let's use a running example. Suppose the target model has processed 100 tokens, at positions 0 through 99, and sampled the next token at position 100.

![Example: 100 tokens so far, drafting the next 8; L = 100 context tokens and a T = 8 draft block made of one anchor and seven masked positions](../assets/notes/inside-diffusion-based-speculators/running-example.png)

The token at position 100 is called the **anchor**. Anchor token is the token position where it has already been sampled by the target, but hasn't yet been processed through the target's Transformer layers.

So one DFlash forward pass processes eight positions but produces seven proposed tokens. Here is one full iteration on this example:

![One draft–verify iteration, token by token, in five steps: target prefill samples the anchor x100; draft preparation adds 7 masks; parallel drafting turns them into d1 to d7 in one pass; target verification accepts d1 and d2 and rejects d3; update and repeat keeps d1 and d2 and makes the target's x103 the next anchor](../assets/notes/inside-diffusion-based-speculators/round-tokens.svg)

The drafter uses the target's hidden features and the current block to generate seven proposals in one forward pass. Then the target verifies them, keeps an accepted prefix, and supplies the continuation needed for the next iteration.

In implementation terms, one iteration takes five steps:

**Step 1. Target prefill**

The target processes the original context, fills its own KV cache, and samples the first generated token. It also returns the selected hidden states that DFlash will use as context.

**Step 2. Draft preparation**

DFlash combines the selected target features and constructs a block containing the sampled anchor followed by seven masked positions.

**Step 3. Parallel drafting**

The draft decoder layer processes the entire block in one forward pass. Each layer reads the target hidden states and conduct attention among the block positions. After that, the output head produces seven token proposals.

**Step 4. Target verification**

The target processes the anchor and seven proposed tokens together. It accepts a consecutive prefix of the proposals using the configured verification rule.

**Step 5. Update and repeat**

Rejected speculative KV entries are discarded. The target's newly computed hidden states for confirmed tokens become additional draft context, while the target-derived continuation becomes the next anchor.

Great, now we've just completed one decoding iteration for DFlash.


# II. Inside DFlash

Now that we have the big picture set, let's see how DFlash actually performs a draft–verify iteration, focusing on the operations that distinguish it from an ordinary autoregressive drafter.

> **Note:** The explanation below is based on [DFlash implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py) (commit `07ebd93`) by the [original authors](https://z-lab.ai/). We'll focus on the key computations and state transitions rather than every PyTorch operation. Production inference engines may fuse kernels, capture CUDA graphs, or manage caches differently, which I'll leave as another future topic.

## Target KV Cache and Draft KV Cache

![Two KV caches: the target caches K, V from each of its own layers; every draft layer projects K, V from the same fused target features, keeping the context entries 0 to 99 across iterations while the K, V for the draft block 100 to 107 are dropped after the forward pass](../assets/notes/inside-diffusion-based-speculators/kv-caches.png)

Before we move on, it is important to understand the different KV Caches used here. I first didn't acknowledge this and later was confused so I think it's worth to mention clearly. DFlash maintains **two separate KV caches**.

The target KV cache is the ordinary cache maintained by the target's Transformer layers. It stores K/V representations for tokens the target has processed.

The draft KV cache is again divided into two parts.

Persistent part is KV cache draft layer stores, based on the K/V projections of the fused target hidden states, allowing the drafter to reuse previously processed context without rebuilding it on every iteration. This is not the _ordinary sense of KV Cache_ since it's not derived from QKV projection of the token's hidden states, but rather a pseudo-KV Cache that is derived from the target's selected hidden states fused and projected through draft model's projection layer.

During a draft forward pass, the model also computes K/V representations for the current speculative block. These are **temporary** cache only used for the current forward pass and are removed right after the forward pass is done. Only after the target verifies a prefix do the corresponding new target hidden states become available for the persistent draft context.

We'll see how this cache is updated after verification.

## Draft Preparation

DFlash's draft model receives two distinct kinds of information.

**1. Target hidden states: information about the previous context**

When the target processes the prompt or verifies previously drafted tokens, it produces hidden representations at its Decoder layers. In DFlash, we extract hidden states from several selected target layers, combine them through a learned projection, and make them available to the drafter. This is similar in spirit to EAGLE-3 - rather than requiring a small draft model to reconstruct everything about the context from token IDs, we reuse representations the target has already computed.

![[Pasted image 20261108121232.png]]
Figure. KV Injection

The architectural detail in DFlash is that it supplies these target-derived features to **every draft decoder layer** through their key/value projections. The paper calls this mechanism _KV injection_. In our example each tensor has shape `[B, 100, H]`, where `B` is batch size and `H` is the hidden dimension.

![Target prefill: one forward pass over the 100-token prompt samples the anchor token and collects hidden states from 5 layers, concatenated on the last dimension](../assets/notes/inside-diffusion-based-speculators/prefill.png)

The five tensors are concatenated along the hidden dimension, producing `[B, 100, 5H]`, then passed through a learned linear projection and RMSNorm which reduces them back to `[B, 100, H]`. These fused features become the drafter's contextual input, called `target_hidden` in the implementation.

As mentioned earlier, these are not the KV cache we know by definition, but still used as a pseudo-KV cache for previous context for the draft model.

Also note that each draft layer applies its **own independent K/V projection weights** to those features and uses the results as contextual keys and values. This means each layer's input use the same source but project it differently. When we use `target_hidden` below without any additional mention, it means projected per-layer hidden state.

**2. A draft block: the positions we want to predict**

The second input consists of the anchor token followed by masked positions. For a draft block of length eight, the input looks like this:

![One draft block: the anchor token ID x100 goes through the embedding table to give e(x100), positions 101 to 107 take the MASK embedding from a buffer built once and reused, together forming noise_embedding shape B, 8, H; one draft forward pass predicts x1 to x7, while position 100 is already known](../assets/notes/inside-diffusion-based-speculators/draft-block.png)

The anchor token is already "known" at the moment, so we obtain its embedding by looking up its token ID in the embedding table. The remaining seven positions start with the embedding of a special `<MASK>` token (For example, `mask_token_id` for Qwen3.6-27B-DFlash is [248070](https://huggingface.co/z-lab/Qwen3.6-27B-DFlash/blob/main/config.json#L13)). Following the approach used in [block diffusion LLMs](https://arxiv.org/abs/2503.09573), these mask tokens represent unknown tokens. The draft model's goal is to denoise their values in a single forward pass. Here, _denoising_ means predicting masked tokens rather than removing Gaussian noise, which is the traditional meaning of it in Diffusion.

In the code, these input embeddings are called `noise_embedding`. The tensor has shape `[B, 8, H]`, where `B` is the batch size, `8` is the block length in our example, and `H` is the embedding dimension.

To avoid recreating the mask embeddings at every decoding step, the implementation initializes the buffer once and reuses it. At each step, it places the current anchor token’s embedding in the first position, leaving the remaining positions as mask embeddings.


> [!NOTE]
> **Tip:** Although its cache comes from the target’s hidden states and its block processes eight positions at once bidirectionally, it helps to think of a draft layer as an ordinary decode step: The target context plays the role of the **KV cache**, supplying only keys and values, while the draft block plays the role of the **tokens being decoded**, supplying the queries along with its own keys and values. Note that the block’s K/V are discarded after the forward pass, unlike in a real decode step.

## Parallel Drafting

We now have fused target context `[B, 100, H]` and the current block embeddings `[B, 8, H]`.

How are these two inputs used in the decoder layer?
![Draft Q, K, V projection: the draft block (anchor 100 and 7 masks) is projected by W_q, W_k, W_v, while target_hidden for 0 to 99 is projected only by W_k, W_v; so Q has 8 rows from the block only, and K and V have 100 + 8 = 108 rows](../assets/notes/inside-diffusion-based-speculators/draft-attention.png)

**Queries** only come from the current draft block, since those are the positions we want to decode (sample) in this step.

On the other hand, **keys and values** come from two sources: the target-derived context features and the current draft-block representations. DFlash projects both into K/V and concatenates them along the sequence dimension. 

This is why I've mentioned the "tip" beforehand!

Assuming Grouped-Query Attention, each shapes become:

```
Q: [B, N_h,    8, d_h]
K: [B, N_kv, 108, d_h]
V: [B, N_kv, 108, d_h]
```

This means DFlash computes outputs for just eight positions while letting them read the entire processed context and the current block. The [Q/K/V construction](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py#L381-L391) is fairly straightforward once we understand this separation.

### Bidirectional Attention Does Not Have Causal Mask

Unlike ordinary causal attention, the standard DFlash block allows its positions to attend bidirectionally.

For our example, the attention pattern looks like this:

![Bidirectional block attention: every query in the draft block attends to the whole target context and to every block position, with no causal mask inside the block](../assets/notes/inside-diffusion-based-speculators/block-attention.png)

For instance, the masked position at 103 can attend to the hidden representation at position 105, even though 105 is a future position.

But how can these masked positions produce different predictions when they initially share the same mask embedding?

DFlash uses rotary position embeddings (RoPE) on queries and keys. Although the mask-token embeddings are identical at initialization, their positions differ, giving them different positional information during attention. Their hidden representations then evolve differently as they interact with the context and neighboring positions.

There's an important subtlety here.

Although position 103 can attend to position 105, **it doesn't know the actual token that will eventually be sampled at position 105**. It only sees the representation constructed from that masked position.

In other words, the block can exchange information through hidden representations, but its predictions aren't explicitly conditioned on previously sampled draft-token IDs.

This is how DFlash avoids autoregressive backbone execution. It also explains a limitation we'll return to when examining DSpark and DFlash 2.

After attention, the layer performs the usual residual connections, normalization, and MLP operations. These update the block representations while preserving their shape `[B, 8, H]`.

The updated block is passed through the next draft layer, while the same fused target features are independently supplied to that layer through KV injection.

After all five decoder layers and the final normalization, the output is still `[B, 8, H]`.

Here, `N_h` and `N_kv` are the numbers of query and KV heads, while `d_h` is the head dimension. An attention backend can handle the sharing of KV heads across query heads without explicitly repeating the tensors.

## Parallel Drafting

Since the anchor is already known, we discard its output position and keep the remaining seven representations.

These are passed through the LM head, producing seven vocabulary distributions:

![From hidden states to proposals: drop the anchor from shape B, 8, H, apply the LM head to shape B, 7, H, get shape B, 7, vocab distributions and 7 proposals](../assets/notes/inside-diffusion-based-speculators/lm-head.png)

For greedy decoding, we select the highest-scoring token at each position. For stochastic sampling, we sample from the corresponding probability distributions and retain the proposal probabilities for verification.

Notice that the Transformer doesn't need to run again after choosing a token. All seven distributions were already produced in parallel.

This completes the draft forward pass.

One final implementation detail: the K/V entries produced for the current eight-position block are **temporary**. After drafting, DFlash removes them from the draft cache while retaining the K/V derived from target context features.

Why? Because the masked-block representations are speculative. Keeping them as persistent context would be incorrect when some proposals are rejected.

Instead, the drafter will obtain new context features from the target after verification.

## Verification and the Next Iteration

Now we have seven proposals. The target needs to decide how many can be accepted.

It processes the anchor and all seven proposals together, using its existing KV cache for positions 0–99.

Since the target is autoregressive, each output position predicts the _next_ token:

![Verification, compute then compare: (1) one target pass over x100 and d1 to d7, reading the KV cache for 0 to 99, gives 8 distributions predicting 101 to 108; (2) for each proposal the target probability p(d) is compared with the draft probability q(d): d1 and d2 pass, d3 fails, checking stops, d4 to d7 and the bonus distribution go unused, and x103 is sampled from the residual p minus q](../assets/notes/inside-diffusion-based-speculators/verify-shift.svg)

So a single verification forward pass produces seven distributions for checking our proposals, plus an additional distribution for the token after the block.

For greedy decoding, verification compares the proposals against the target's argmax predictions and retains the longest matching prefix.

For stochastic decoding, each proposed token (x_i) is accepted with probability:

[  
\alpha_i=\min\left(1,\frac{p_i(x_i)}{q_i(x_i)}\right)  
]

where (p_i) is the target distribution and (q_i) is the draft distribution.

At the first rejection, the continuation token is sampled from the normalized positive residual ([p_i-q_i]_+). If every proposal is accepted, we instead sample the bonus token from the target's final distribution.

This is the rejection-sampling procedure we briefly introduced earlier. The important point here is that **verification retains a consecutive prefix**, not arbitrary individually correct proposals.

You can find the exact probability gathering and acceptance operations in the [reference implementation](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py#L76-L121).

### What happens after verification?

This is where the two KV caches become particularly interesting.

Suppose the target accepts the first two proposals and rejects the third.

Our retained sequence becomes:

![After verification: positions 0 to 102 are processed by the target (anchor plus two accepted proposals), and the continuation at 103 becomes the next anchor](../assets/notes/inside-diffusion-based-speculators/after-verify.png)

The continuation token at position 103 has been selected, but **hasn't passed through the target Transformer yet**. It will become the anchor for the next iteration.

However, during verification, the target has already computed K/V for all eight positions, including rejected proposals.

We therefore need to roll back its cache:

![Target KV cache rollback: d1 and d2 are accepted, d3 is rejected, so the cache is cropped to length 103](../assets/notes/inside-diffusion-based-speculators/target-rollback.png)

The target cache is cropped to length 103, retaining positions 0–102.

But what about the draft KV cache?

Remember that the drafter discarded its temporary block K/V after drafting. Its persistent cache still contains the target-derived context K/V for positions 0–99.

To extend that cache, DFlash uses the hidden states produced by the target during verification.

Specifically, it retains the features corresponding to:

![Extending the draft KV cache: target hidden states for the old anchor and the two accepted proposals at 100 to 102 are projected to K and V and appended, while 103 to 107 are not used](../assets/notes/inside-diffusion-based-speculators/draft-cache-extend.png)

Why include the old anchor?

Because this verification pass was the first time it actually went through the target model. Its target hidden features were not available during the previous draft pass.

On the next draft call, each draft layer projects these three newly available target feature vectors into context K/V and appends them to its existing cache.

So the two caches evolve as follows:

|Stage|Target KV cache|Persistent draft KV cache|
|---|---|---|
|After prefill|0–99|Not yet populated|
|After first drafting|0–99|0–99|
|After verification and rollback|0–102|0–99|
|During next drafting|0–102|Extended through 102|

At that point, the drafter has reusable context K/V for all processed target positions, and the new block begins with the continuation token at position 103:

![The next iteration: processed context 0 to 102, then a new block with the anchor at 103 and masks at 104 to 110](../assets/notes/inside-diffusion-based-speculators/next-block.png)

The process repeats.

This cache lifecycle explains how DFlash can reuse target-derived context without repeatedly recomputing the entire history—and why the anchor is always one step ahead of the processed target context.

### What makes this architecture different?

We can now answer the two questions from the beginning.

> how can DFlash predict the seventh token without knowing what it sampled for the first six?

The answer for this question is, DFlash allows unknown positions to interact through their representations without requiring them to know one another's sampled token IDs.


> how does a small draft model predict multiple future tokens accurately enough to be useful?

Because it uses conditioning on rich hidden representations extracted from the target model per every layer via KV injection, rather than relying entirely on a small standalone language model.

We've now seen the three mechanisms that make DFlash's implementation distinctive: **KV injection for reusing target features, block attention for parallel drafting, and cache management for correctly advancing between speculative rounds**.

Together, they explain how DFlash produces multiple proposals in one backbone pass while preserving the target model's output distribution through verification.

But making drafting parallel introduces an important tradeoff. The model can exchange information among masked positions, yet it doesn't directly condition each proposal on previously sampled tokens. And because verification stops at the first rejection, later proposals can become wasted computation.

Let's examine how these limitations affect actual inference performance, before seeing how DSpark and DFlash 2 address them.

## Why Parallel Drafting Works

Now that we've gone through how the decoder layer works in detail, let's review why parallel drafting works and why it's more favorable than autoregressive decoding.

As the paper mentions, this changes an important design tradeoff.

![[Pasted image 20261108140145.png]]


An autoregressive drafter needs to be extremely cheap per step, since its execution cost scales with the number of sequential predictions. If we think about the equation above, the better quality we want to make (e.g. by adding more decoder layers to the draft model) can directly conflict with making draft model cheap. EAGLE-3 therefore uses a shallow draft backbone.

However, DFlash can afford for better quality, while gaining some latency. Since it drafts every position within the block in parallel, the cost for additional layers can be amortized by the size of each tokens generated. So in terms of full token, the increase is much slower compared to autoregressive draft models.

![[Pasted image 20261108140838.png]]

There seems to be a fundamental tradeoff between the depth of layer (quality) and the speedup. The deeper, you usually get larger acceptance rate, but since it passes through additional layers, it may reduce the end-to-end latency.

## Limitations of DFlash

It is important to understand the limitations that comes from DFlash, since DSpark and DFlash 2 both stems from it.

Even though DFlash model proposes many tokens (8-16) at a time, most of the suffix tokens (tokens on the latter positions) are usually not accepted. This is later addressed as _suffix decay_ problem.

This is because we sample tokens in the block in parallel, where each tokens are not aware of the previous token's sampled token.

Here is an illustrative example, given from the DSpark paper:

Addition to this, we also process tokens that are highly unlikely to be accepted, reducing the batch capacity that can be used in a more meaningful way.

# 4. Inside DSpark

DSpark, introduced from DeepSeek, is an attempt to mitigate the suffix decay problem. It introduces two additional modules on top of DFlash which are Marcov head, 


While algorithmically, these two are the major changes, they also

# 5. Inside DFlash 2

Inco AI recently released [DFlash2](https://inco.ai/blog/dflash2/), reporting a higher acceptance length than DSpark in its  benchmark results. Before looking at the architecture, let's consider the two problems it tries to solve. Below is the gist of the blog but I do recommend reading the full blog post!

### Insight 1. The right token is often already in the candidate list

DFlash predicts the tokens in a draft block in parallel, but verification stops at the first rejected token. Inco found that the target token is often among a position's top candidates even when DFlash's first choice is wrong. The problem is then choosing a sequence of candidates that fits together.

DFlash2 keeps the top 16 candidates at each position and adds a *path selector*. For a candidate $b$ at position $t$ and the previously selected token $a$, it computes:

$$S_t(a,b)=U_t(b)+\left\langle A(a)\odot H(h_t),\,B(b)\right\rangle.$$

$U_t(b)$ is the draft logit, while the inner product scores how well current token $b$ follows previous token $a$ given the current draft hidden state $h_t$. These pair scores are computed in parallel. After scoring, there is additional selection path based on the score. This adds information about the previous token without running the draft backbone again. According to the blog, only adding this already increased the acceptance rate compared to vanilla DFlash model.

### Insight 2. Later positions need better draft representations

While path selection gives the chance to choose the right token from given candidates, it cannot help when the right token is missing from the candidate list at the first place. This situation (right token missing from candidate) becomes more common toward the end of a draft block, which is also called as *suffix decay*. Adding more Transformer layers (e.g. 5 to 15) helps, but also makes each draft pass more expensive.

DFlash attention reads both the target context and other positions in the draft block. Inco observed that deeper layers spend less attention on the block itself, so DFlash2 adds a two-tap dynamic convolution for local, within-block information. Each position mixes its own representation with the preceding position's. For the first draft position, it reads the last verified token's representation. The convolution runs before and after both attention and MLP in each decoder layer (total four).

That gives us two modules to look for in the implementation: the convolution changes the draft representations, and the selector chooses among the resulting token candidates. The decoder-layer flow below shows where the convolutions sit.

## DFlash2 decoder layer


## Inspecting DFlash2's traces

Since I wanted to understand more on how DFlash2 works and where the algorithms break, I decided to do some small ablation on DFlash2 myself. Unfortunately, while training a speculative drafter is cheaper than training its target LLM, reproducing a strong drafter from scratch still required substantial compute.

So, instead of retraining a full drafter for each idea, I explored additional insights we could gain  from a public DFlash2 checkpoint and running inference on it.

I've used the monthly  Modal during the experiment.

- **후보 탐색보다 후보 내 확률 배분에 더 큰 손실이 있다.**  
    후보 밖의 target 확률질량은 **3.6~7.2%p**, 후보 안에서 \(p\)와 \(q\)가 달라 생기는 손실은 **12.9~18.3%p**입니다. 관측된 기대 수용률 손실의 **72~79%**가 후자입니다. 이 차이는 개선 여지이며, 전부 회수 가능한 성능 이득은 아닙니다.
    
- **초반 rejection도 후보 누락만으로 설명되지 않는다.**  
    위치 0의 top-16 후보는 target 확률질량의 **97~99%**를 포함하지만, 수용률은 **78~87%**입니다. 초반에도 후보를 찾는 능력과 수용 가능한 분포를 만드는 능력 사이에 차이가 있습니다.
    
- **top-16에서 빠진 target 토큰 상당수는 넓은 후보 집합에 남아 있다.**  
    마지막 위치의 R@16은 **93.2~96.6%**, R@128은 **98.8~99.7%**입니다. top-16 누락을 곧바로 정보 소실로 해석할 수 없습니다. 후보 순위가 밀리는 현상도 고려해야 합니다.
    
- **후보 수 확대의 가능성과 한계가 보인다.**  
    top-16→128로 늘리면 전체 검증 위치에서 target 확률질량을 **3.0~5.7%p** 더 포함합니다. coverage 개선은 계산되지만, selector 비용과 새 \(q\)까지 고려한 수용률·TPS 개선은 미확인입니다.
    
- **selector의 가치는 위치에 따라 크게 다르다.**  
    같은 관측 prefix에서 unary 분포와 비교하면 위치 0에서는 약 **−0.3%p**, 마지막 위치에서는 **+12.8~14.1%p**의 확률 겹침 차이가 납니다. selector를 모든 위치에서 같은 방식으로 평가하거나 일괄 제거할 근거는 없습니다.
    
- **unary가 자신 있어 보여도 selector의 override가 유효할 수 있다.**  
    마지막 위치에서 unary confidence ≥0.9인데 selector가 top-1을 바꾼 사례는, 해당 사례 안에서 unary보다 target과의 겹침이 **62.8~71.5%p** 높았습니다. “confidence가 높으면 selector를 끈다”는 규칙은 위험합니다.
    
- **selector의 전체 이득을 소수의 극적인 override만으로 설명할 수 없다.**  
    위 고신뢰 override가 마지막 위치 전체에 기여하는 이득은 **1.2~1.8%p**입니다. 전체 selector 이득 **12.8~14.1%p**의 일부이므로, 다른 confidence 구간과 확률 재배분도 함께 봐야 합니다.
    
- **낮은 suffix 도달률과 낮은 suffix 품질은 다른 지표다.**  
    마지막 위치 도달률은 **16~33%**지만, 도달한 경우의 수용률은 **76~83%**로 두 번째 위치와 비슷하거나 높습니다. 이 결과만으로 suffix collapse를 주장할 수 없습니다. 반대로 살아남은 경로만 관측하므로 suffix 품질이 충분하다고 단정할 수도 없습니다.
    
- **초반 수용률 개선은 뒤 위치 개선보다 블록 전체에 큰 영향을 줄 수 있다.**  
    첫 두 위치에서 전체 라운드의 **28~43%**가 거절됩니다. 후속 조건부 수용률을 고정한 국소 계산에서는 위치 0 수용률 **+1%p**의 효과가 마지막 위치 **+1%p**의 약 **13~20배**입니다. 이는 설계 우선순위 계산이며 실제 TPS 예측은 아닙니다.
    
- **낮은 전체 draft acceptance를 위치별 예측 정확도처럼 읽으면 안 된다.**  
    매 step 7개를 draft하지만 평균 수용은 **2.56~3.66개**, 7개 모두 수용되는 라운드는 **12~27%**입니다. 전체 acceptance **36.5~52.3%**에는 초반 거절 때문에 사용하지 못한 뒤 draft도 분모에 포함됩니다.
    
- **대부분의 rejection을 확률적 불운으로 설명하기 어렵다.**  
    rejection 중 \(\alpha<0.1\)인 사례가 **51~57%**, \(\alpha≥0.9\)인 사례는 **1.1~1.6%**입니다. 높은 수용 확률인데 우연히 거절되는 경우보다, 선택한 토큰의 \(p/q\) 비율이 낮은 경우가 훨씬 많습니다.
    
- **P1은 ‘neighbor mixing이 많으면 나쁘다’는 단순한 가설을 지지하지 않는다.**  
    convolution 기여량과 수용 확률의 관계는 층·적용 지점·위치에 따라 부호가 달랐습니다. 마지막 층 FFN의 일부 변화량은 음의 상관을 보였지만, 위치 0에서도 더 강하게 나타났습니다. 이를 suffix 전용 문제나 causal한 수정 근거로 삼기 어렵습니다.
    
- **수용률만으로 실제 throughput을 설명할 수 없다.**  
    GSM8K의 평균 수용 토큰 수가 MATH500보다 높지만, 측정 TPS는 MATH500이 더 높았습니다. workload의 입력·출력 길이와 실행 비용을 함께 봐야 하며, 현재 자료에는 draft와 target 검증의 시간 분해가 없습니다.