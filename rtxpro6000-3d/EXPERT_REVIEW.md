# Expert review pass

Reviewer stance: a GPU kernel engineer who knows SM90/SM100 attention kernels, reading this as a guide
to serving DeepSeek-V4.1 on SM120.

## V4.1 pass (2026-10-18)

| # | Finding | Location | Status |
| --- | --- | --- | --- |
| 1 | The headline 4.6× must be decomposed, or it reads as a hardware limit | Story lens 6, manual ch. 4 | Three causes named with the gating code (records, index format, dense Reindex) |
| 2 | "Kernels exist" is not "kernels work": SM120 FP4 index numerics are unvalidated upstream | design lab, ch. 6 | Integration moves labelled as needing numerics validation; test = top-512 recall |
| 3 | FP4→FP8 requant re-rounds; must not be described as lossless | figScale, ch. 4.2 | Exact E4M3 rounding shown on a sample block; verified in script |
| 4 | The pool figure uses synthetic scores; it shows a mechanism, not V4.1's recall | figHier | Assumption line under the figure |
| 5 | Little's-law latency is unpublished | figLittle, lens 7 | Marked as an assumption; slider shows the conclusion holds across plausible values |
| 6 | Design-lab floors exclude weights/MoE; at B = 1 weights can dominate end to end | figLab, calculators | Stated under every floor |
| 7 | Scoring function details (f, head weights) must come from V4.1's reference code, not V3.2's | ch. 7 sketch | Sketch defers to `inference/model.py`; no V3.2 formula presented as V4.1 |

## Recommended next steps (in order)

1. Measure the shipped path on a real RTX PRO 6000 (`ncu dram__bytes_read.sum` per kernel) at
   N ∈ {32K, 256K, 1M} and compare with the 969 MB/token floor.
2. Validate the integration moves one at a time: native records (output error), MXFP4 index keys and
   candidate-only Reindex (top-512 recall per layer), then re-measure.
3. Only then prototype the fused scan + top-512 in CuTe DSL (ch. 7) and the 64-heads-per-CTA decode.

## Earlier V3.2 pass (kept for reference)

| # | Finding | Location | Status |
| --- | --- | --- | --- |
| 1 | The prefill indexer/attention crossover was first estimated without causal halving | `src/model/dsa.js`, manual ch. 3 | Fixed; asserted in the script against the closed form |
| 2 | Barrier count per chunk understated | manual ch. 4.3, ch. 6 O3 | Fixed (~11, counted in source) |
| 3 | "Tensor Cores ~10% busy" depends on the source bandwidth assumption | SM view, ch. 1 | Kept, with the assumption shown on screen; L2 case left to the reader's input |
| 4 | Simulation panels hidden during tours while step text said "turn the dials" | tours (path 7, sm 5, mma 3, die 3) | Text rewritten to describe what the animation shows + how to get the controls |
| 5 | Index-key MXFP4 presented as an option must not read as a supported V3.2 path | path sim, ch. 6 O1 | Labelled "what-if, needs accuracy proof"; vLLM rejects it on sm_120 (sourced) |
| 6 | Multi-group decode budget (64 heads) needs register and SMEM arithmetic, not just a claim | ch. 6 O2 | Budget shown: ~84 kB SMEM, 128 regs/thread of accumulators over 8 warps |
| 7 | `ldmatrix.m16n16.trans.b8` as a replacement for the LDS+PRMT transpose may not match the QMMA B fragment | ch. 6 O3 | Stated as a hypothesis with a register-level unit test |
| 8 | Hadamard omission framed carefully: exact in real arithmetic, affects only FP8 rounding / top-k membership | ch. 2, path writer hover | As written; test = top-k recall vs reference |
| 9 | Byte meters and slab lengths are linear in bytes; logits slab exaggerated ×6 for visibility | path view | Disclosed in the hover text |
| 10 | Times shown with µs precision could read as measurements | path sim, manual calculators | Every table carries "ideal floor, not measured" |

