# Solar Pro Speculative Decoding

## Speculative Decoding

**Speculative Decoding** is one of the most successful and widely adopted inference optimization technique in the past few years. First introduced in 1 and 2(todo:add papers), the Speculative Decoding branch

So what is Speculative Decoding?

Speculative decoding is a method to reduce latency while preserving the correctness of the model, by introducing a draft-verify-accept/reject framework.

The two most important observations that motivates us to use this method is:

1. **Generally LLM generation is memory-bound.**
Due to the long decodes step, which produces tokens one step at a time, 

2. **Not all token generation cost the same amount of effort.**
 For example, it is much easier to generate grammatical (which usually have more obvious patterns) than generating the next word on very complex topic with many contents.

So the idea we can derive from here is to leverage other ways to use the large model minimally and use cheaper methods more aggressively (Large model does need to verify all the drafted tokens but they can be done in parallel which takes additional compute but similar memory cost than generating one token).

This is has somewhat similar philosophy to CPU's branch prediction, which "assumes" to branch / not branch with no cost, rolls back if wrong (so guarantees correctness) but still gain massive performance despite of that wasted work.

Likewise, small/fast model guesses next K tokens, large model verifies all K in parallel, accept correct prefix, resample from where it diverges. Usually, there is no tradeoff in terms of correctness - the result is same as if it was generated from large model.

Note that Speculative Decoding is usually preferred when the batch is small (not huge concurrent workloads, optimal for single or small pool of users).

## EAGLE3 Overview

While the very first paper used a seperate small model as a draft model, EAGLE series is 


We are specifically going to train EAGLE3 head for Solar Pro Preview 22B (more explained below) and compare the difference of just running the target model.

## Overview of Solar Pro Preview

The target model we will use for this project is `upstage/solar-pro-preview-instruct`, a
22B-parameter instruction-tuned causal language model released by Upstage.<sup><a href="#reference-1">[1]</a></sup> 

![Pasted image 20260602144753](../assets/notes/solar-pro-speculative-decoding/solar-pro-speculative-decoding-1.png)

Solar Pro Preview is a pre-release version of Solar Pro model which is specifically designed to fit on a single 80GB GPU and also supported by vLLM and SGLang.<sup><a
href="#reference-1">[1]</a></sup>

The specific model architecture is as follows:

```json
{
  "architectures": [
    "SolarForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_solar.SolarConfig",
    "AutoModelForCausalLM": "modeling_solar.SolarForCausalLM"
  },
  "bos_token_id": 1,
  "bskcn_1": [
    12,
    20,
    32,
    44
  ],
  "bskcn_2": [
    20,
    32
  ],
  "bskcn_3": [
    16,
    24,
    36,
    48
  ],
  "bskcn_4": [
    28,
    40
  ],
  "bskcn_tv": [
    0.9,
    0.8
  ],
  "eos_token_id": 32007,
  "hidden_act": "silu",
  "hidden_size": 5120,
  "initializer_range": 0.02,
  "intermediate_size": 17920,
  "max_position_embeddings": 4096,
  "mlp_bias": false,
  "model_type": "solar",
  "num_attention_heads": 40,
  "num_hidden_layers": 64,
  "num_key_value_heads": 10,
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_scaling": null,
  "rope_theta": 10000.0,
  "sliding_window": 2047,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.44.2",
  "use_cache": true,
  "vocab_size": 32128
}

```


Upstage reports strong instruction-following and knowledge benchmark results
for the 22B preview model, including MMLU-Pro and IFEval gains over its
Phi-3-medium source model.<sup><a href="#reference-1">[1]</a></sup> 

## Prepare Data

### Dataset Distribution

In order to train the draft EAGLE head, we first need to prepare appropriate dataset. The distribution of dataset is very important and has significant influence to the draft model's acceptance rate. However there is no single answer on the recipes. This is because acceptance rate differs by domains and use cases. If we look at prior draft models from companies like RedHat AI, we can see a trend on using general chat data such as ultrachat and ShareGPT. Since we assume to use this model in general purpose, everyday chat as well, we will also train the dataset according to this.

Another dataset branch added is Korean-specific data. While Solar-Pro is a multilingual model, it also is strong in Korean and also one of the strongest open source model in Korea.(link to 국가대표ai). Thus I wanted the draft head to also be good at Korean as well.

The overall ratio of dataset used is as follows:
UltraChat
ShareGPT-style conversations
Magicoder/code prompts
Korean instruction datasets
Korean domain-ish prompts

### Data Normalizing and Preprocessing

After collecting data, I made sure to preprocess some data that are not optimal to be trained on. This includes:
- empty
- too short too long for 4K context
	- prompt tokens <= 3072
	- expected response tokens <= 1024
- malformed chat roles
- image/file/web-dependent
- PII-looking (what does this mean)
- toxic or unsafe if you do not want that workload
- duplicates non-target language for a slice`

For preprocessing, I removed duplicate prompts to make the dataset higher quality

lowercase
strip whitespace
collapse spaces
hash user prompt

(TODO: anything more to do?)

You can see the script used for preprocessing the collected datasets here: (TODO: add link)


### Generating Target Response


with Solar Pro’s expected ChatML format. Avoid system prompts if the model card says system prompts are unsupported.

prompt -> Solar Pro generates assistant response

temperature: 0 or 0.2
max_new_tokens: 512 or 1024
top_p: 1.0


### Hidden State Cache



## Training EAGLE-3 for Solar Pro 22B
## Introduction to Speculators

Due to the popularity of Speculative Decoding, modern inference engines now support tools (e.g. Speculators in vLLM and SpecForge in SGLang) that makes generating speculative models easier. In this project, we will use Speculators.


## EAGLE-3.1



## Future Works

I first wanted to build a Speculative Model for 100B MoE model after reading Cohere's blog post on implementing Speculative Decoding on their MoE model. However, due to the limited budget I have(~~GPU poor~~) I first built a speculative model targetting 22B dense model. If I do get GPUs, I am willing to explore and tinker on bigger MoE models.

Thank you for reading.

## References

<a id="reference-1"></a>[1] Upstage,
[`upstage/solar-pro-preview-instruct` model card](https://huggingface.co/upstage/solar-pro-preview-instruct).
