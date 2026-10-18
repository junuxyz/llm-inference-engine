# DeepSeek-V4.1 on RTX PRO 6000 — an explorable guide

A scroll-driven story, an interactive three.js model and a reference manual for one goal: understand
**DeepSeek-V4.1-Flash sparse attention** on **one RTX PRO 6000 Blackwell** (GB202, `sm_120`) well
enough to read the kernels vLLM runs for it today, predict where decode time goes from first
principles, and know which changes close the gap to the model's design — down to the PTX.

Built on the physical-3d engine with the electronics kit.

```bash
npm install && npm run dev          # npm run build -> static dist/
node scripts/verify-model.mjs       # 72 numeric checks behind every derived number
```

## Three modes

- **Story** (default): a narrative column of 13 lenses, each with one interactive figure driven by
  the real model (roofline, cost of choosing, per-layer ledger, hierarchical pool, CED prefill,
  Little's law, L2 reuse, three-role pipeline, MMA lanes, FP4→FP8 requant, transpose, waves, radix
  top-k, design lab). Each section drives the 3-D stage beside it: view, framing, toggles, focus.
- **Explore 3-D**: the free model. Views: **V4.1 layers** (40-layer stack, four caches, candidate
  pool, CED; toggle "As served on sm_120 today"), **SM** (native vs shipped decode CTA, byte-exact
  shared-memory carves, pipeline simulation), **MMA** (FP8 `mma.sync m16n8k32` fragments by lane),
  **GB202 die** (a decode grid on 188 SMs), **Card**. Each view has a guided tour.
- **Reference**: field manual — the machine, V4.1 attention exactly, cost model with calculators,
  the shipped sm_120 path, PTX/SASS, closing the gap, CuTe DSL sketch, measurement protocol, drills,
  glossary. "Show in the model" buttons jump into a tour step.

`?mode=explore` or `?view=<name>` opens Explore directly.

## Key findings (sourced or derived; none measured on the card)

- V4.1 stores **890 B per cached token** (720 B main KV in FP4 + 170 B MXFP4 index keys, four source
  layers via CSA2) — reproduced exactly from the config and record formats.
- On sm_120, vLLM `371745e` stores **1,790 B**: 584-B FP8 V4 records (the FP4 record is gated to
  SM100), 132-B FP8 index keys (MXFP4 rejected on sm_120), and Reindex layers score all N positions
  (`indexer_sparse_logits` off / SM100-only).
- At N = 1M one decode token moves **212 MB as designed vs 969 MB as served** (118 vs 540 µs ideal
  floors, 4.6×). 86% of the design bytes are index scans; attention gathers are 8.3 MB at any N.
- SM120 kernels that would close most of the gap already exist (FlashInfer DSV4_1 mixed-cache decode,
  DeepGEMM-fork FP4 and candidate-only index-logit kernels) but are not dispatched.
- The native mixed-cache CTA fits in 65,872 B of shared memory and 49,152 registers; the shipped DSV4
  CTA uses 92,832 B. Converting FP4 (E4M3 per 16) to block-scaled FP8 (UE8M0 per 32) re-rounds values.

## File map

- `src/model/hw.js` — RTX PRO 6000 figures and derivations; SM120 ISA table
- `src/model/v41.js` — V4.1 layer plan, record formats, decode/prefill cost model, SMEM plans, design-lab moves
- `src/model/{sched,lab}.js` — pipelines, list scheduling, Little's law, reuse, radix top-k, FP8/FP4 numerics
- `src/model/dsa.js` — V3.2/GLM-5 DSA model (legacy comparison, formatting helpers)
- `src/story/` — story shell, acts (narrative + stage specs), figures `figs1–5.js`, kit, CSS
- `src/assemblies/` — geometry per view; `src/sim/` — simulations; `src/tour/` — guided tours
- `src/manual/chapters.js`, `src/ui/manual.js` — reference manual and calculators
- `src/sources.js` — every cited source, code pinned to the commits read
- `scripts/verify-model.mjs` — numeric verification

## Sources and accuracy

Hardware: NVIDIA RTX PRO Blackwell whitepaper, Workstation Edition datasheet, Blackwell tuning guide,
PTX ISA 9.4, CUTLASS. Model: DeepSeek-V4.1-Flash tech report, HF config and reference
`inference/model.py`. Kernels: vLLM `371745e`, FlashInfer `5b0f0ca`, vLLM's DeepGEMM fork `a7a9277`,
FlashMLA README, CUTLASS CuTe DSL `098de2a`.

Times are ideal byte floors, **never measurements of this card**. Physical layout, die floorplan and
SM geometry are illustrative. See `ACCURACY_AUDIT.md` and `EXPERT_REVIEW.md`.
