# DeepSeek-V4.1 on RTX PRO 6000: source verification

Checked 2026-10-18. Scope: story text and figures, hover copy, tours, the reference manual, calculators and simulations. Verifies
claims against published documents and pinned source code; it does not validate unpublished physical
design and contains **no measurements on an RTX PRO 6000**.

## Published facts used by the app

| Information | Result and exact source |
| --- | --- |
| 188 SMs / 94 TPCs / 12 GPCs enabled; full GB202 192 SMs, 92.2 B transistors, ~750 mm², TSMC 4N | Whitepaper Appendix A, Table 4 and GB202 description |
| 24,064 CUDA cores, 752 Tensor Cores (5th gen), boost 2,617 MHz (Workstation) | Whitepaper Table 4 |
| Dense tensor peaks (FP32 accumulate): BF16 503.8, FP8 1,007.6, FP4 2,015.2, TF32 251.9 TFLOPS; sparse ×2 | Whitepaper Table 4 (FP16 accumulate rows are identical on this SKU) |
| FP32 126.0 TFLOPS; FP32/INT32 lanes unified (one type per clock) | Whitepaper |
| 96 GB GDDR7 ECC, 512-bit, 28 Gbps, 1,792 GB/s; 128 MB L2 (131,072 KB) | Datasheet Jun26 + whitepaper Table 4 |
| PCIe 5.0 x16; 4× DP 2.1b; 1× CEM5 16-pin; 600 W; 5.4" × 12" dual slot; double flow-through | Datasheet Jun26 |
| Per SM: 128 lanes, 4 TCs, 256 KB RF, 128 KB L1/shared, 4 texture units, 1 RT core, 2 FP64 | Whitepaper SM section |
| CC 12.0: 48 warps/SM, 64K regs/SM, 255 regs/thread, 32 blocks/SM, 128 KB shared capacity/SM, 99 KB/block | Blackwell tuning guide §1.4.1.1 |
| SM120 shared memory per CTA = (100 − 1)·1024 = 101,376 B | CUTLASS `SMEM_CAPACITY_MAP['sm_120']` (CuTe DSL) |
| mma block-scale kinds, scale_vec sizes, m16n8k32 / m16n8k64 shapes; `mxf4nvf4`/`mxf4` sm_120a only | PTX ISA 9.4 §9.7.16.3 and mma target notes |
| m16n8k32 8-bit fragment ownership (A, B, C) | PTX ISA 9.4 §9.7.16.5.10 — also checked numerically |
| `wgmma` sm_90a only; `tcgen05.mma` not on SM120; `setmaxnreg` on sm_120a/f (24–256, ×8, warpgroup) | PTX ISA 9.4 target notes |
| `cp.async.bulk.tensor` requires sm_90+; multicast advised only for sm_90a/sm_100*/sm_103*/sm_110*; sm_120a cluster-dst restrictions | PTX ISA 9.4 tensor-copy notes |
| `ldmatrix .m16n16/.m8n16` (8-bit, b6/b4 unpack) on sm_120a | PTX ISA 9.4 ldmatrix target notes |
| SM120 GEMMs: TN only, cluster 1×1×1 (no multicast on GeForce), pingpong/cooperative, tile tables | CUTLASS blackwell_functionality.md |
| V3.2 config: 61 layers, 128 heads, kv_lora 512, rope 64, index 64 × 128, top-k 2,048, ue8m0 | DeepSeek-V3.2-Exp `config_671B_v3.2.json` |
| Indexer math: LayerNorm(k), non-interleaved RoPE, Hadamard (`rotate_activation`), act_quant block 128, weights · 64^-½ · q_scale · 128^-½, ReLU-weighted sum, topk | V3.2-Exp `inference/model.py` Indexer |
| GLM-5: 78 layers, 64 heads, q_lora 2,048, qk_nope 192, v_head 256, index 32 × 128, top-k 2,048 | zai-org/GLM-5 config.json |
| V4.1-Flash: 40 layers (20 causal encoder + 20 decoder), 64 heads × 512 (rope 64), q_lora 1,280, SWA 128, index 32 × 128, index_topk 512, candidates 2,048 × 8, compress_ratios, kv_source_layers [2, 8, 14, 20], index_source_layers [2, 8, 14, 20, 24, 28, 32, 36] | HF `config.json` (2026-09-10; `-1017` revision identical) |
| CSA2 modes (Full / Reindex / Reuse), 2-token pooling in the encoder, FP4 main KV 288 B, MXFP4 index keys 68 B, 890 B/token, CED with SWA bounded replay | Tech report §2.2–2.4, §4.2.1; reference `inference/model.py` |
| Shipped sm_120 formats: 584-B `fp8_ds_mla` V4 record; `nvfp4_ds_mla` gated (kv_mxfp8 = family 100); FP8 132-B index cache (`dsa_indexer_uses_fp4` rejects sm_120); `indexer_sparse_logits` default False, requires MXFP4 + SM100 | vLLM `371745e` `models/deepseek_v41/attention.py`, `config/attention.py` |
| FlashInfer `fp8_decode` DSV4: 9 warps, BI 64, 92,832 B; DSV4_1 mixed cache: math 240 / convert 112 / gather 32 regs, 384 threads, BI 32, raw FP4 ring 18,432 B, 65,872 B; requant E2M1·E4M3(g16) → E4M3·UE8M0(g32) | FlashInfer `5b0f0ca` `sparse_mla_sm120/kernels/{fp8_decode,dsv41_fp8}/` |
| DeepGEMM fork SM120 index kernels: `sm120_fp8_paged_mqa_logits` (used), `sm120_fp4_paged_mqa_logits`, `sm120_fp8_fp4_sparse_mqa_logits` (gated) | vLLM DeepGEMM fork `a7a9277` |
| FlashMLA 2026-09-30: SM100/103 + Ascend 950, V4.1 only, 528-B / 288-B interleaved caches | FlashMLA README |
| fp8_ds_mla row 656 B = 512 e4m3 + 4 × FP32 + 64 × BF16; DSv3.2 power-of-two scales, GLM arbitrary | FlashInfer `dsv32_fp8/decode.cuh` header; vLLM `fused_norm_rope` |
| FlashInfer decode: HPB 16, 1 IO + 8 math warps, BI 64, 2 KV buffers, cp.async.bulk 528 + 128 B per row, block-scaled QK, FP8 P·V with LDS+PRMT transpose, split + merge, launch bytes | FlashInfer `kernels/dsv32_fp8/{decode,resources}.cuh`, `common/d2_load_b.cuh`, `csrc/.../dsv32_decode_dispatch.cu` |
| cpb: C++ fallback `resolve_wave_cpb`; calibrated list-scheduling model when constants exist | FlashInfer `attention_resolve.cu`, `mla/_sparse_mla_sm120/_calibration.py`, `_policy.py` |
| DeepGEMM SM120 indexer: 8 math warps @232 regs + 4 TMA warps @40; page 64; QMMA.16832; weighted ReLU in registers; FP32 logits store | vLLM DeepGEMM fork `sm120_fp8_paged_mqa_logits.cuh`, design doc |
| vLLM SM120: page size 64 only; cooperative top-k disabled on SM120; DeepSelect SM100 only; MXFP4 indexer cache rejected on sm_120 | vLLM `utils/deep_gemm.py`, `indexer_topk.py`, `v1/attention/backends/mla/indexer.py` |
| CUDA fused indexer writers omit Hadamard | vLLM `deepseek_v32` (no rotation anywhere), SGLang `dsa_indexer.py::_maybe_rotate` comment |
| CuTe DSL SM120 examples and op names (MmaFP8Op, MmaMXF8Op, LdMatrix8x16x8bOp, PipelineTmaAsync, setmaxregister_*) | CUTLASS `examples/python/CuTeDSL/cute/blackwell_geforce` @098de2a; `cute/nvgpu/warp/{mma,copy}.py` |

## Derived figures (checked by `scripts/verify-model.mjs`, 72 checks)

V4.1: layer plan; 890 B (design) and 1,790 B (shipped) per cached token; 212 MB vs 969 MB per decode
token at N = 1M; scan bytes per cached token 170 vs 858; Reindex scans 16,384 vs N; attention gathers
8.31 MB independent of N; CED keeps 48% of prefill attention + indexer FLOPs at 256K; SMEM plans
92,832 / 65,872 B; mixed-CTA registers 49,152; design-lab baseline = shipped and integration moves =
design floor; FP4→FP8 requant (exact E4M3 rounding). Hardware and legacy V3.2 checks:

FP32 = 24,064·2·2.617 GHz = 125.95 TFLOPS; 512·28/8 = 1,792 GB/s; dense FLOP/clk/SM BF16 1,024, FP8 2,048,
FP4 4,096; 16 cycles per warp MMA at peak; ridges 281 (BF16) and 562 (FP8) FLOP/B; DRAM 3.64 B/clk/SM
at 188 SMs; dsv32 decode SMEM 100,656 B (720 B spare); 8·32·232 + 4·32·40 = 64,512 regs; indexer bytes
and FLOPs at 131K; byte crossover N ≈ 10,178; next_n = 4 intensity ≈ 442; prefill indexer vs sparse-MLA
FLOPs and crossover S ≈ 68.6K (V3.2 TP 1); MXFP4 key ratio 68/132; chunk MMA cycles 512 + 128 + 512;
pipeline invariants (gather- and math-bound totals, no buffer overwrite); list-scheduling makespans
(cpb 31 → 62, cpb 16 → 48 chunk-times); fragment ownership (each element exactly once) and a numeric
D = A·B round trip through the fragment layout.

## Source discrepancies

- **Shared memory per SM.** Tuning guide: "shared memory capacity per SM is 128 KB" for CC 12.0;
  whitepaper: 128 KB *combined* L1/shared; CUTLASS uses (100 − 1)·1024 B per CTA for sm_120, and the
  PTX ISA lists 100 KB maximum static shared memory for sm_120a. The app shows 128 KB as the combined
  slab and 99 KB (101,376 B) as the per-CTA limit, and tells readers to query
  `cudaDevAttrMaxSharedMemoryPerBlockOptin`.
- **SM count text vs table.** A whitepaper sentence says RTX PRO 6000 uses "the full GB202"; its tables
  say 188 SMs. The app follows the tables.
- **Server Edition bandwidth** (1,597 GB/s on the live product page) differs from the Workstation
  datasheet (1,792 GB/s). The app models the Workstation Edition only.

## Corrections made during the build

- Prefill crossover: an early estimate (~30–40K) ignored causal halving; the script showed 68.6K. Fixed.
- Drill answer for S = 32K sparse-MLA prefill corrected from 17.9 to 18.1 TFLOP.
- Barrier count per decode chunk corrected from ~7 to ~11 after counting `bar_sync_t` calls.
- L2 fit for gathered rows corrected from ≈ 95 to ≈ 100 sequences (128 MiB ÷ 1.34 MB).
- Removed an unsourced claim that bulk copies bypass L1; softened "CTAs cannot share a load" to the
  sourced multicast restriction; moved softmax exp2 to the SFU.
- Path-tour ratio corrected from "~10×" to "~13×" (bytes at 131K).
- Instanced parts were wired with flat lists; rewired per instance (MMA cells link to their C row/column).

## Remaining verification limits

- V4.1 kernel numerics on SM120 (FP4→FP8 requant, MXFP4 index keys, candidate-only Reindex) are
  unvalidated upstream; the design-lab moves are hypotheses until top-512 recall and output error
  are measured. The hierarchical-pool figure uses synthetic score rows.

- No figure in the app was measured on an RTX PRO 6000. Ideal floors assume boost clocks and peak
  MMA rates; `mma.sync` code rarely reaches peak, and sustained clocks under 600 W may be lower.
- L2 bandwidth for GB202 is unpublished; the SM simulation's L2 rate is the reader's assumption.
- Equal per-chunk cost in the launch simulation is an assumption (L2 hits, tails and merges vary).
- Board layout, cooler, die floorplan, SM geometry, disabled-TPC positions and the warp→SMSP mapping
  are illustrative. The 32-device clamshell count is derived from the assumption of 3 GB devices.
- Whether the Hadamard omission changes top-k membership, whether DSMEM/cluster top-k is correct and
  fast on SM120, and the benefit of each "going beyond" item are hypotheses with stated tests.
- Code moves fast: every kernel claim is pinned to the commit above and may be stale on `main`.
