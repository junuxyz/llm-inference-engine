# Concrete GuideLLM Benchmark Scenarios

These scenarios answer different deployment questions. Do not treat one maximum-throughput number as a complete benchmark: first measure the latency floor, then locate the capacity knee, and finally validate the intended production traffic shape.

The commands use the GuideLLM v0.7.x typed CLI (`guidellm run`, `kind=...`). Older examples using `guidellm benchmark --target ... --rate ...` no longer match the current interface.

## Common setup

Install GuideLLM and start an OpenAI-compatible server. The example model is deliberately small enough for a single modern GPU; replace it with the deployment under test.

```bash
pip install 'guidellm[recommended]==0.7.3'

vllm serve Qwen/Qwen3-8B \
  --host 0.0.0.0 \
  --port 8000

mkdir -p results/guidellm
```

Verify the server before benchmarking:

```bash
curl -s http://localhost:8000/v1/models
```

For every comparison, keep the model revision, tokenizer, vLLM version and arguments, GPU type/count, power state, and client location fixed. Run GuideLLM close to the server so WAN latency does not dominate TTFT.

## Scenario 1: single-user latency floor

**Question:** How responsive is the deployment when there is no queueing or contention?

Run 100 requests sequentially with a short-chat shape: 256 input tokens and 128 generated tokens.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=synchronous \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_requests,count=100 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/01-latency-floor.json \
  --output kind=html,path=results/guidellm/01-latency-floor.html
```

Read p50/p95/p99 TTFT, inter-token latency (ITL), and end-to-end request latency. This is the best-case floor, not a capacity result. A large gap between p50 and p99 at concurrency 1 usually points to cold paths, host jitter, compilation, or another source of variance rather than scheduler queueing.

## Scenario 2: find the capacity knee

**Question:** At what load does additional traffic begin to create a rapidly growing queue?

The sweep first measures synchronous behavior, then maximum throughput, and then interpolates fixed-rate points between them. Over-saturation detection stops a strategy if both concurrency and TTFT trend upward.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=sweep,sweep_size=8,strategy_type=poisson,max_concurrency=256,rampup_duration=10 \
  --data kind=synthetic_text,prompt_tokens=512,output_tokens=128 \
  --constraint kind=max_duration,seconds=90 \
  --constraint kind=over_saturation,mode=enforce,min_seconds=30,minimum_ttft=1.0 \
  --constraint kind=max_error_rate,rate=0.01 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/02-capacity-sweep.json \
  --output kind=csv,path=results/guidellm/02-capacity-sweep.csv \
  --output kind=html,path=results/guidellm/02-capacity-sweep.html \
  --output kind=plot,path=results/guidellm/02-capacity-sweep.png
```

Plot offered request rate against achieved request rate and p99 TTFT. The **knee** is the first region where achieved rate starts falling behind offered rate while TTFT rises sharply. Peak throughput is the redline; a production target should be an earlier point with latency and failure headroom.

## Scenario 3: validate an interactive-chat SLO

**Question:** Can one replica sustain the expected bursty arrival rates while keeping the chat experience responsive?

Suppose forecast traffic is 4-12 requests/s and the tentative SLO is p99 TTFT below 500 ms, p99 ITL below 50 ms, and error rate below 1%. Test several ascending Poisson rates with realistic variation in input and output lengths.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=poisson,max_concurrency=128 \
  --override profile.rate 4,6,8,10,12 \
  --data kind=synthetic_text,prompt_tokens=512,prompt_tokens_stdev=160,prompt_tokens_min=64,prompt_tokens_max=1024,output_tokens=160,output_tokens_stdev=48,output_tokens_min=32,output_tokens_max=320 \
  --constraint kind=max_duration,seconds=180 \
  --constraint kind=max_error_rate,rate=0.01,stopping_scope=all \
  --constraint kind=over_saturation,mode=enforce,min_seconds=45,minimum_ttft=0.5,stopping_scope=all \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/03-chat-slo.json \
  --output kind=csv,path=results/guidellm/03-chat-slo.csv \
  --output kind=html,path=results/guidellm/03-chat-slo.html
```

Choose the highest rate that satisfies all of the following:

- achieved request rate is close to the offered rate;
- p99 TTFT and p99 ITL meet the product SLO;
- errors and incomplete requests remain within budget;
- concurrency is stable rather than growing through the run.

If 8 RPS passes and 10 RPS fails, capacity is not “10 RPS with bad latency”; the safe single-replica operating point is at most 8 RPS, and usually lower after reserving failure and traffic headroom.

## Scenario 4: long-context RAG prefill stress

**Question:** How does long-context prefill affect TTFT as the number of simultaneous requests grows?

Use an 8K-token context with a short answer and sweep fixed concurrency. This workload is prefill-heavy, so TTFT and total input tokens/s matter more than output tokens/s.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=concurrent,max_concurrency=16,rampup_duration=10 \
  --override profile.streams 1,2,4,8,16 \
  --data kind=synthetic_text,prompt_tokens=8192,output_tokens=128 \
  --constraint kind=max_requests,count=100 \
  --constraint kind=max_errors,count=1,stopping_scope=all \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/04-rag-prefill.json \
  --output kind=csv,path=results/guidellm/04-rag-prefill.csv \
  --output kind=html,path=results/guidellm/04-rag-prefill.html
```

Check p99 TTFT at each stream count, total tokens/s, and whether requests become incomplete or fail because the configured model context or KV-cache capacity is too small. Do not compare this test directly with Scenario 3: their token workloads are intentionally different.

## Scenario 5: offline generation throughput

**Question:** What is the maximum batch-style generation throughput when user-facing latency is not the priority?

Use short prompts and long outputs, then keep many requests available to the scheduler.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=throughput,max_concurrency=256,rampup_duration=15 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=1024 \
  --constraint kind=max_duration,seconds=180 \
  --constraint kind=max_errors,count=1 \
  --seed kind=static,value=42 \
  --metrics kind=generative,sample_size=100 \
  --output kind=json,path=results/guidellm/05-offline-throughput.json \
  --output kind=csv,path=results/guidellm/05-offline-throughput.csv \
  --output kind=html,path=results/guidellm/05-offline-throughput.html
```

Use successful output tokens/s as the primary result, but also record total tokens/s, achieved requests/s, error count, and GPU utilization from a separate system monitor. The `sample_size` setting retains full text for only a sample of requests while preserving lightweight timing statistics for all requests.

## Scenario 6: automatic-prefix-caching A/B test

**Question:** Does automatic prefix caching improve a workload with a large shared system/RAG prefix?

Run two otherwise identical vLLM configurations, one with prefix caching enabled and one disabled. On a single GPU, run them **sequentially** so the servers do not contend for the same compute and memory; the two ports below are simply labels for the captured configurations.

```bash
# Configuration A
vllm serve Qwen/Qwen3-8B --port 8000 --enable-prefix-caching

# Stop A before starting configuration B on the same GPU.
vllm serve Qwen/Qwen3-8B --port 8001 --no-enable-prefix-caching
```

Use the exact same GuideLLM seed and a single shared 4K-token prefix for both benchmark runs.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=poisson,rate=8,max_concurrency=64,warmup=0.1 \
  --data kind=synthetic_text,prefix_tokens=4096,prefix_count=1,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=180 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/06-prefix-cache-on.json \
  --output kind=html,path=results/guidellm/06-prefix-cache-on.html

guidellm run \
  --backend kind=openai_http,target=http://localhost:8001,request_format=/v1/chat/completions \
  --profile kind=poisson,rate=8,max_concurrency=64,warmup=0.1 \
  --data kind=synthetic_text,prefix_tokens=4096,prefix_count=1,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=180 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/06-prefix-cache-off.json \
  --output kind=html,path=results/guidellm/06-prefix-cache-off.html
```

The 10% warmup excludes cold first requests from the summarized metrics. Compare steady-state TTFT, input/total tokens per second, and achieved request rate. Keep routing sticky when testing multiple data-parallel replicas; otherwise identical prefixes may land on different KV caches and hide the benefit.

## Scenario 7: replay a production trace

**Question:** Does the deployment survive the timing and token-length distribution observed in production?

Create a JSONL trace with one request per row:

```json
{"timestamp": 0.0, "input_length": 256, "output_length": 128}
{"timestamp": 0.4, "input_length": 2048, "output_length": 64}
{"timestamp": 0.45, "input_length": 512, "output_length": 256}
```

Replay its original timing with `time_scale=1.0`:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=replay,time_scale=1.0 \
  --data kind=trace_synthetic,path=production-trace.jsonl \
  --data-loader kind=pytorch,samples=10000 \
  --constraint kind=max_error_rate,rate=0.01 \
  --seed kind=static,value=42 \
  --output kind=json,path=results/guidellm/07-trace-replay.json \
  --output kind=html,path=results/guidellm/07-trace-replay.html
```

Use `time_scale=0.5` to compress inter-arrival gaps by half and create a 2x traffic stress test; use `2.0` to replay at half speed. Remove or hash production text before exporting a trace—`trace_synthetic` only needs timestamps and token lengths.

## Recommended sequence

1. Run Scenario 1 to establish the uncontended latency floor.
2. Run Scenario 2 to locate the broad capacity knee.
3. Run Scenario 3 or 4 at the workload shape that matches the product.
4. Use Scenario 5 for offline economics, Scenario 6 for cache-sensitive optimization, or Scenario 7 for final production realism.
5. Repeat important runs at least three times and report the median run plus the run-to-run spread.

## Sources

- [GuideLLM: Run a Benchmark](https://github.com/vllm-project/guidellm/blob/main/docs/getting-started/benchmark.md)
- [GuideLLM: Datasets](https://github.com/vllm-project/guidellm/blob/main/docs/guides/datasets.md)
- [GuideLLM: Metrics](https://github.com/vllm-project/guidellm/blob/main/docs/guides/metrics.md)
- [GuideLLM: Over-Saturation Stopping](https://github.com/vllm-project/guidellm/blob/main/docs/guides/over_saturation_stopping.md)
- [GuideLLM: Trace Replay](https://github.com/vllm-project/guidellm/blob/main/docs/guides/trace_replay.md)
- [GuideLLM v0.7 migration guide](https://github.com/vllm-project/guidellm/blob/main/docs/guides/v0.7.0_migration_guide.md)
- [GuideLLM v0.7.3 release](https://github.com/vllm-project/guidellm/releases/tag/v0.7.3)
