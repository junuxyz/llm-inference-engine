# Mastering Benchmarking LLM Inference From `vllm serve` to GuideLLM

While I’ve used `vllm serve` a lot and `vllm bench` a few times, I realized the more complete workflow in the current vLLM ecosystem had shifted toward GuideLLM, so I spent some time learning benchmarking in general and benchmarking vLLM specifically. In this note, we will cover the general principles and fundamentals of benchmarking modern inference engines and actually learn how to use `vllm serve` and GuideLLM to benchmark performance properly.

I’ll mostly talk about vLLM but the same mental models can apply to engines like SGLang, TensorRT-LLM, and so on. Benchmarking may not be the most “fun” part of MLSys, but it is probably the most important thing MLSys developers do, so it is worth mastering. Hopefully by the end of this post you’ll have a good feel for how to benchmark and evaluate properly when you need to.

Also, I made a `guidellm-engine` agent skill based on what I learned, so check that out as well.





## Getting started with GuideLLM

The current quickstart is refreshingly straightforward. Install GuideLLM, run a vLLM server, then point GuideLLM at the OpenAI-compatible endpoint. GuideLLM’s docs say the common path is targeting a running OpenAI-compatible LLM server, though it also supports the in-process vLLM Python backend. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

```bash
pip install guidellm[recommended]

vllm serve "neuralmagic/Meta-Llama-3.1-8B-Instruct-quantized.w4a16"

guidellm benchmark \
  --target "http://localhost:8000" \
  --data "prompt_tokens=256,output_tokens=128" \
  --max-seconds 60
```


Once I know the rough landscape, I usually switch to more targeted profiles.

A fixed-rate test:

```bash
guidellm benchmark \
  --target "http://localhost:8000" \
  --profile constant \
  --rate 10 \
  --max-seconds 20 \
  --data "prompt_tokens=128,output_tokens=256"
```

GuideLLM documents `constant` as asynchronous requests sent at a fixed rate per second. This is the cleanest way to ask, “Can my deployment sustain exactly this target arrival rate?” ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

A Hugging Face dataset test:

```bash
guidellm benchmark run \
  --target "http://localhost:8000" \
  --data "abisee/cnn_dailymail" \
  --data-args '{"name": "3.0.0"}' \
  --data-column-mapper '{"text_column":"article"}'
```

GuideLLM supports HF datasets, local files, and synthetic data. It also lets you map columns such as `text_column`, `prompt_tokens_count_column`, and `output_tokens_count_column`, which is extremely useful when you want real text with precomputed token counts instead of recomputing everything locally. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

And if I want to isolate engine behavior from HTTP/network overhead entirely, I can use the vLLM Python backend:

```bash
guidellm benchmark run \
  --backend vllm_python \
  --model "Qwen/Qwen3-0.6B" \
  --data "prompt_tokens=256,output_tokens=128" \
  --max-seconds 20 \
  --rate 3
```

GuideLLM’s `vllm_python` backend runs inference in the same process using vLLM’s `AsyncLLMEngine`, with no HTTP server involved. That is valuable when you want to separate transport overhead from engine/scheduler behavior. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/vllm-python-backend.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/vllm-python-backend.md"))

One more practical command I like:

```bash
guidellm benchmark \
  --target http://localhost:8000 \
  --profile concurrent \
  --rate 16 \
  --warmup 0.1 \
  --cooldown 0.1 \
  --max-errors 5 \
  --data "prompt_tokens=256,output_tokens=128" \
  --detect-saturation
```

GuideLLM explicitly supports warmup, cooldown, maximum error limits, and automatic oversaturation detection. That is exactly the sort of thing that separates a benchmark harness from a benchmark toy. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

## Traffic profiles: which one should you use?

This section is where a lot of intuition clicks into place.

### `synchronous`

One request at a time. This is your clean baseline. It tells you the low-contention latency floor and is useful for understanding the best-case shape of TTFT and request latency. GuideLLM defines it as sequential execution. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

### `throughput`

Try to discover the maximum throughput by continually issuing requests in parallel. I use this when I want to see the ceiling, not because I expect production to live there. Think of it as a redline test, not a cruising speed. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

### `concurrent`

Maintain a fixed number of in-flight request streams. This is the best fit when you want to mimic “N active users/sessions” or an upstream system that naturally limits concurrency. GuideLLM documents `--rate` here as the number of concurrent requests to maintain. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

### `constant`

Send requests at a fixed arrival rate. This is the profile I trust most when I already know my target service rate and want a yes/no answer about sustainability. If your product team expects 6 RPS sustained on one replica, this is where you validate it. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

### `poisson`

Requests arrive randomly around a target rate. This is the more realistic sibling of `constant`, because users do not arrive in perfectly even spacing. Cheng’s methodology article makes this point directly, and GuideLLM’s own docs present Poisson as the realistic traffic option. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

### `sweep`

My default starting point. It explores the space automatically and helps you find the knee of the curve without guessing the right load values by hand. Nirjhar’s OpenShift article calls it the most informative starting point for exactly that reason. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))

If you are not sure where to begin, my rule of thumb is simple:

1. Run a `sweep`.
    
2. Pick one or two promising regions.
    
3. Validate them with `constant` and `poisson`.

4. Use `concurrent` if your upstream architecture is really concurrency-limited.    
5. Use `throughput` to understand the absolute edge, not the production target.


## Tokenization accuracy is not optional

This sounds trivial until it burns you.

GuideLLM repeatedly emphasizes the role of the processor/tokenizer. The dataset docs explain when `--processor` is required, and the OpenShift/Kubernetes articles describe the processor as the tokenizer used to calculate token counts for statistics and synthetic data generation. The air-gapped article goes even further: using the model’s native tokenizer ensures prompt and output token counts reflect the true workload. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/datasets.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/datasets.md"))

Why do I care so much? Because token counts are the denominator for half your reasoning. If your “256-token prompt” is actually 301 tokens according to the server-side tokenizer, then your output-tokens/sec and total-tokens/sec analysis is already drifting. That error compounds when you compare models, quantizations, or engines. A benchmark with wrong token accounting is like a speed test with the wrong distance marker. It looks precise while being fundamentally off.

## Production-grade setups: Kubernetes, OpenShift, RunPod, and multi-GPU reality

A lot of benchmarking advice dies the moment you leave localhost. So let’s talk about actual deployment environments.

### Kubernetes / OpenShift

Running GuideLLM as a Kubernetes Job inside the cluster is a very sensible pattern. Red Hat’s Kubernetes/OpenShift walkthrough creates a separate results PVC because the benchmark job pod is ephemeral, targets the vLLM service inside the cluster, writes JSON/HTML results to persistent storage, and then copies those files out afterward for inspection. ([Red Hat Developer](https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes "https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes"))

That pattern is good for two reasons. First, it removes a lot of WAN/network noise by benchmarking close to the service. Second, it makes the benchmark itself repeatable and automatable. You can schedule it, archive outputs, compare runs, and integrate it into cluster workflows rather than launching ad hoc tests from a laptop. ([Red Hat Developer](https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes "https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes"))

OpenShift/Kubernetes examples also mount `/dev/shm` via `emptyDir: { medium: Memory }` for the vLLM pod. That matters because shared memory is not some optional performance garnish in high-performance inference stacks; it can be a real dependency for PyTorch/vLLM communication paths. ([Red Hat Developer](https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes "https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes"))

### Air-gapped OpenShift

The air-gapped Red Hat article is especially practical. In disconnected clusters, you need mirrored images for GuideLLM and the inference server, plus persistent storage for model weights, tokenizer files, and results. The example uses `oc-mirror`, and the walkthrough explicitly provisions PVCs for 50Gi of model weights, 1Gi for tokenizer files, and 5Gi for results. ([Red Hat Developer](https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters "https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters"))

That tokenizer PVC is not a random detail. It is there because accurate token counting depends on the model’s native tokenizer. If your environment is disconnected, you cannot rely on opportunistic downloads to get that right. ([Red Hat Developer](https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters "https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters"))

### RunPod and cloud GPU economics

RunPod’s GuideLLM post frames the problem in the right way: performance evaluation, resource optimization, cost estimation, and scalability testing. It explicitly suggests using the results to decide whether to move to a stronger GPU instance, scale horizontally, or fine-tune configuration parameters. That is exactly how benchmarking becomes a business tool rather than a vanity chart. ([Runpod](https://www.runpod.io/blog/optimize-vllm-deployments-runpod-guidellm "https://www.runpod.io/blog/optimize-vllm-deployments-runpod-guidellm"))

### Multi-GPU, tensor parallelism, and shared memory

Once you go multi-GPU, a bunch of “non-model” bottlenecks suddenly matter. vLLM’s scaling docs recommend fast inter-node communication for tensor parallelism, and for containerized deployments they call out `IPC_LOCK`, `/dev/shm`, `--ipc=host`, and explicit shared-memory sizing. Docker examples use `--shm-size=16G`, and the Kubernetes example mounts `/dev/shm` using an in-memory `emptyDir`. ([vLLM](https://docs.vllm.ai/en/v0.11.2/serving/parallelism_scaling/ "https://docs.vllm.ai/en/v0.11.2/serving/parallelism_scaling/"))

Also, CPU starvation is a real benchmark killer. vLLM’s optimization docs state bluntly that underprovisioning CPU cores is a common source of performance degradation, with a minimum recommendation of `2 + N` physical cores for `N` GPUs, and more in practice because the API server, engine core, GPU workers, OS, and background threads all need cycles. If you forget this, you can end up “benchmarking your bad VM shape” instead of benchmarking vLLM. ([vLLM](https://docs.vllm.ai/en/stable/configuration/optimization/ "https://docs.vllm.ai/en/stable/configuration/optimization/"))

And if you are doing data-parallel online serving, load balancing is not just an ingress problem. vLLM’s data-parallel deployment docs note that requests should be balanced with awareness of queue state and KV cache state, because each DP engine has its own KV cache and intelligent routing can maximize prefix-caching benefit. That becomes crucial when you benchmark horizontally scaled deployments. ([vLLM](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/ "https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/"))

## Tips and tricks I wish more people followed

Here are the habits that make benchmarks much more trustworthy.

1. **Start with a sweep, not a guess.** A sweep gives you the floor, the ceiling, and the knee. Most hand-picked single-rate tests are blindfolded darts. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md "https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md"))
    
2. **Use the right dataset for the question.** Synthetic for control, HF/public for reproducibility, logs/traces for realism. Do not confuse those goals. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/datasets.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/datasets.md"))
    
3. **Use the model’s tokenizer.** Wrong token counts corrupt token/sec metrics and can mislead latency-per-token reasoning. ([Red Hat Developer](https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters "https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters"))
    
4. **Always warm up and cool down.** GuideLLM explicitly supports both, and they help exclude init/shutdown artifacts from steady-state analysis. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))
    
5. **Track p99, not just mean.** The OpenShift write-up is a nice demonstration of why p99 beats averages for real capacity planning. ([Medium](https://medium.com/%40jajodia.nirjhar/exploring-guidellm-benchmarking-a-live-llm-on-openshift-ccc2d0841794 "https://medium.com/%40jajodia.nirjhar/exploring-guidellm-benchmarking-a-live-llm-on-openshift-ccc2d0841794"))
    
6. **Benchmark near the service.** Running inside the cluster or same region removes a lot of external noise and makes regressions easier to trust. This is exactly why the Kubernetes Job pattern is so useful. ([Red Hat Developer](https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes "https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes"))
    
7. **Separate engine benchmarking from autoscaling experiments.** First learn the single-replica curve. Then study scaling. Mixing both at once makes attribution messy. This is a reasoning tip, but it aligns with Red Hat’s separate framing of hardware evaluation and capacity planning. ([Red Hat Developer](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference "https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference"))
    
8. **Do not operate at peak throughput.** Peak is for finding the redline. Production should sit before the knee, with margin. ([Medium](https://medium.com/%40jajodia.nirjhar/exploring-guidellm-benchmarking-a-live-llm-on-openshift-ccc2d0841794 "https://medium.com/%40jajodia.nirjhar/exploring-guidellm-benchmarking-a-live-llm-on-openshift-ccc2d0841794"))
    
9. **Use Poisson when realism matters.** Constant load is tidy; Poisson is closer to user arrivals. Cheng makes this point explicitly. ([Rudeigerc](https://rudeigerc.dev/posts/en/llm-inference-benchmarking/ "https://rudeigerc.dev/posts/en/llm-inference-benchmarking/"))
    
10. **Capture metadata with every run.** GuideLLM supports `--output-extras`, and the JSON report already stores metadata about environment/versioning. Use that to track hardware, driver, commit SHA, model revision, and config flags. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md"))
    
11. **Save all three output types.** JSON for truth and automation, CSV for comparisons, HTML for human exploration and sharing. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))
    
12. **Limit sample requests if needed.** Large JSONs get unwieldy; `--sample-requests` is there for a reason. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md"))
    
13. **Watch CPU and shared memory before blaming the GPU.** Multi-process vLLM plus weak CPU allocation or bad `/dev/shm` setup can absolutely fake a “GPU limit.” ([vLLM](https://docs.vllm.ai/en/v0.11.2/serving/parallelism_scaling/ "https://docs.vllm.ai/en/v0.11.2/serving/parallelism_scaling/"))
    
14. **If you benchmark distributed inference, include routing/cache realism.** The KubeCon tutorial’s Mooncake/prefix-aware-routing discussion is the cleanest demonstration of why this matters. ([static.sched.com](https://static.sched.com/hosted_files/kccncna2025/d9/%5BKubeCon%20NA%202025%5D%20A%20Cross-Industry%20Benchmarking%20Tutorial%20for%20Distributed%20LLM%20Inference%20on%20Kubernetes.pdf "https://static.sched.com/hosted_files/kccncna2025/d9/%5BKubeCon%20NA%202025%5D%20A%20Cross-Industry%20Benchmarking%20Tutorial%20for%20Distributed%20LLM%20Inference%20on%20Kubernetes.pdf"))
    

## Reading the reports like an engineer, not a tourist

GuideLLM’s outputs are one of its best features.

- `benchmarks.json` is the authoritative record: configuration, metadata, per-benchmark statistics, and sample request timings.
    
- `benchmarks.csv` is the compact, comparison-friendly view.
    
- `benchmarks.html` is the interactive visual summary with latency distributions, throughput behavior, and generation patterns.
    

That is the structure the project itself documents. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

My workflow is simple.

For a quick human pass, I open the HTML. For a before/after summary across commits, I diff or spreadsheet the CSV. For anything serious, especially regression analysis, I keep the JSON as the source of truth. GuideLLM’s docs also show how to reload JSON with `GenerativeBenchmarksReport`. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md"))

```python
from guidellm.benchmark import GenerativeBenchmarksReport

report = GenerativeBenchmarksReport.load_file(path="benchmarks.json")
for benchmark in report.benchmarks:
    print(benchmark.id_)
```

That reload flow is documented directly in GuideLLM’s outputs guide. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/outputs.md"))

For before/after comparisons, the key mistake is comparing only one point. Do not say “after is 8% faster” because one benchmark at one load point looked better. Compare the **whole curve**. Ask:

- Did the knee move right?
    
- Did p99 TTFT improve at the same offered rate?
    
- Did error or incomplete rates change?
    
- Did output tokens/sec improve without hurting tails?
    
- Did the system become more consistent, meaning smaller p50–p99 spread?
    

A real optimization often changes the curve shape more than the top-line number.

## Advanced topics: cross-engine use, multimodal, regression testing, capacity planning

GuideLLM is designed around OpenAI-compatible HTTP backends and explicitly supports vLLM and TGI, plus the in-process vLLM Python backend. That means the harness is not tied to one engine architecture. Even when another engine is not a first-class GuideLLM backend, the **methodology** transfers directly: define realistic data, choose the right traffic pattern, measure TTFT/ITL/tails, find the knee, and reason in SLO space rather than raw peak numbers. ([GitHub](https://github.com/vllm-project/guidellm/blob/main/docs/guides/backends.md "https://github.com/vllm-project/guidellm/blob/main/docs/guides/backends.md"))

The same logic extends naturally to SGLang and TensorRT-LLM deployments when they expose comparable APIs or are benchmarked with an equivalent harness. The engine changes. The queueing truths do not.

GuideLLM also goes beyond plain text benchmarking. The repo highlights multimodal support across text, image, audio, and video inputs, and recent releases added features including multi-turn support and the vLLM Python backend. That matters because production inference is increasingly not just “one text prompt in, one text response out.” ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

For regression testing, I like to treat benchmark results as artifacts, not ephemeral console output. Save JSON/CSV/HTML, tag them with metadata, and compare against a known-good baseline whenever you change model version, quantization, engine flags, CUDA stack, scheduler logic, or hardware shape. Red Hat explicitly calls regression testing out as a GuideLLM use case. ([Red Hat Developer](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference "https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference"))

For capacity planning, the playbook is also pretty clean:

1. define the SLOs,
    
2. benchmark a single replica with realistic data,
    
3. find sustainable rate before the knee and within the p99 targets,
    
4. convert that into replicas for projected traffic with headroom.
    

That is much closer to how SREs think, and much more useful than bragging about maximum throughput in isolation. Red Hat’s GuideLLM write-up frames capacity planning exactly this way. ([Red Hat Developer](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference "https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference"))

One more nice cross-source insight: the vLLM Office Hours session dedicated to GuideLLM framed the tool around “evaluating LLM deployments for real-world inference,” and the KubeCon distributed-inference tutorial broadens that same idea to request routing, disaggregated serving, KV-cache management, SLOs, and cost. That is the right progression. First benchmark the engine. Then benchmark the actual system. ([YouTube](https://www.youtube.com/watch?v=crwoAti-mOI "https://www.youtube.com/watch?v=crwoAti-mOI"))

And the other video you linked, “Strategies for LLM Evals,” is a useful reminder of something teams often blur together: **inference benchmarking is not the whole eval story**. Endpoint performance tells you whether the system is fast and stable; task-quality evals tell you whether it is useful and correct. In production, you usually need both layers. ([YouTube](https://www.youtube.com/watch?v=89NuzmKokIk "https://www.youtube.com/watch?v=89NuzmKokIk"))

## Closing thoughts

Benchmarking is where systems engineering stops being opinion and becomes evidence.

The old workflow was often: run a benchmark, get one number, feel good, ship. The modern workflow should be: pick realistic data, pick the right arrival model, collect token-aware and tail-aware metrics, find the knee, compare against SLOs, and only then decide whether the system is good enough. GuideLLM is a very good fit for that style of work because it combines the right profiles, the right metrics, and the right output formats for actual engineering loops. `vllm bench` still absolutely has a place, especially for engine-adjacent experiments, but GuideLLM is a stronger default when the question is production-style endpoint benchmarking. ([GitHub](https://github.com/vllm-project/guidellm "https://github.com/vllm-project/guidellm"))

If you take nothing else away from this post, take these four ideas:

1. Benchmark curves, not single points.
    
2. Benchmark tails, not averages.
    
3. Benchmark realistic workloads, not toy prompts.
    
4. Optimize for SLO-satisfying goodput, not vanity throughput.
    

That is how you catch regressions before users do. That is how you tell whether a clever scheduler change actually helped. That is how you decide whether one H100 is enough, or whether you need two replicas and a better router. And honestly, that is also where MLSys gets fun again—because now you are not just timing code, you are learning how a real system breathes under pressure. ([Rudeigerc](https://rudeigerc.dev/posts/en/llm-inference-benchmarking/ "https://rudeigerc.dev/posts/en/llm-inference-benchmarking/"))

And yes, if you end up going down this rabbit hole the way I did, check out the `guidellm-engine` agent skill too. Once you start benchmarking rigorously, you will want those workflows on tap.




### Reference
https://developers.redhat.com/articles/2025/09/15/benchmarking-guidellm-air-gapped-openshift-clusters#persistent_volume_setup
https://medium.com/@jajodia.nirjhar/exploring-guidellm-benchmarking-a-live-llm-on-openshift-ccc2d0841794
https://github.com/vllm-project/guidellm
https://deepwiki.com/vllm-project/guidellm
https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference#getting_started_with_guidellm
https://github.com/vllm-project/guidellm/blob/main/docs/guides/metrics.md
https://www.runpod.io/blog/optimize-vllm-deployments-runpod-guidellm
https://rudeigerc.dev/posts/en/llm-inference-benchmarking/
https://www.youtube.com/watch?v=RVQwP-apF-A
https://www.youtube.com/watch?v=89NuzmKokIk&t=1s
