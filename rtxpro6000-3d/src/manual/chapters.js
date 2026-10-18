// Field manual (Reference mode): DeepSeek-V4.1-Flash sparse attention on RTX PRO 6000 (sm_120).
// Each chapter: { id, title, html }. `show(view, step)` buttons jump into a 3-D view's guided tour.
// Provenance markers in the text: [S] sourced, [D] derived (formula given), [H] hypothesis to test.
import { HW, DERIVED, ISA } from '../model/hw.js';
import { V41, REC_PARTS, globalKV, decodeToken, smemPlans } from '../model/v41.js';

const show = (view, step, label = 'Show in the model') => `<button class="m-show" data-view="${view}" data-step="${step}">${label} →</button>`;
const src = (href, t) => `<a href="${href}" target="_blank" rel="noopener">${t}</a>`;
const FI = 'https://github.com/flashinfer-ai/flashinfer/blob/5b0f0ca978ef28d05d71ee78637c3e445f32ddca/include/flashinfer/attention/sparse_mla_sm120';
const VL = 'https://github.com/vllm-project/vllm/blob/371745ebd6c12f314402c6c319de2e7ef82c2981';
const DG = 'https://github.com/vllm-project/DeepGEMM/blob/a7a927731b109fdfec770df7c2a5be5d7e2216b5';
const HF = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main';
const PTX = 'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html';

const isaRows = ISA.map((r) => `<tr><td>${r.feature}</td><td>${r.sm120}</td><td>${r.sm100}</td><td>${r.sm90}</td><td>${r.note}</td></tr>`).join('');
const parts = (p) => p.map(([k, b]) => `${k} = ${b} B`).join(' · ');
const MB = (b) => `${(b / 1e6).toFixed(1)} MB`;
const us = (b) => `${((b / (HW.dramGBps * 1e9)) * 1e6).toFixed(1)} µs`;
const D1M = decodeToken({ N: 1048576, fmt: 'design' }), S1M = decodeToken({ N: 1048576, fmt: 'shipped' });
const GD = globalKV('design'), GS = globalKV('shipped');
const SP = smemPlans();

export const CHAPTERS = [
  {
    id: 'start', title: '0 · How to use this',
    html: `
<p class="lede">Goal: understand DeepSeek-V4.1-Flash's sparse attention well enough on <b>one RTX PRO 6000</b> to read every kernel vLLM runs for it
on sm_120, predict where decode time goes from first principles, and know which changes would close the gap to the model's design — down to the PTX.</p>
<p>The Story tab teaches the mental model; this reference holds the details, in this order:</p>
<ol>
<li><b>The machine</b> (ch. 1): what sm_120 is, what it is <i>not</i>, ten numbers to know by heart.</li>
<li><b>V4.1 attention, exactly</b> (ch. 2): CSA2 layer modes, record formats, the hierarchical indexer, CED.</li>
<li><b>The cost model</b> (ch. 3): bytes per decode token, layer by layer, with a calculator.</li>
<li><b>The shipped sm_120 path</b> (ch. 4): what vLLM 371745e actually stores and launches, and what it leaves unused.</li>
<li><b>PTX and SASS</b> (ch. 5), <b>closing the gap</b> (ch. 6), <b>building it in CuTe DSL</b> (ch. 7), <b>measuring</b> (ch. 8), <b>drills</b> (ch. 9).</li>
</ol>
<p>3-D views: <b>V4.1 layers</b> (the 40-layer stack and its four caches), <b>SM</b> (one decode CTA inside one SM), <b>MMA</b> (one tensor-core instruction,
lane by lane), <b>GB202 die</b> (a grid landing on 188 SMs), <b>Card</b> (the board). Buttons marked → open a view's guided tour at the right step.</p>
<p class="note"><b>Evidence tiers.</b> [S] sourced: NVIDIA documents, the PTX ISA, the V4.1 report/config/reference code, or code at a pinned commit.
[D] derived from [S] with the formula shown (checked by <code>scripts/verify-model.mjs</code>). [H] hypothesis you must measure.
Nothing here is a benchmark of this card; all times are ideal byte floors.</p>`,
  },
  {
    id: 'machine', title: '1 · The machine: sm_120 in ten numbers',
    html: `
<h3>Identity</h3>
<p>RTX PRO 6000 Blackwell is GB202, compute capability <b>12.0 = sm_120</b> [S]. "Blackwell" also names B200/GB200 (sm_100) and B300 (sm_103):
<b>different programming contracts</b>. A higher number is not a superset. The most common mistake when porting kernels to this card is importing SM100
assumptions: Tensor Memory, <code>tcgen05</code>, 2-CTA MMA, 228 KB shared memory, NVLink.</p>
<table class="m-t"><tr><th>#</th><th>Number</th><th>Value</th><th>Why it matters for V4.1 decode</th></tr>
<tr><td>1</td><td>SMs</td><td>${HW.sms} (of 192) [S]</td><td>Grid sizing, waves, split choice. Not a power of two.</td></tr>
<tr><td>2</td><td>Boost clock</td><td>${HW.boostGHz} GHz [S]</td><td>Per-clock rates → peaks. Sustained clocks at 600 W may be lower: measure.</td></tr>
<tr><td>3</td><td>DRAM bandwidth</td><td>${HW.dramGBps} GB/s [S] = 512 pins × 28 Gb/s ÷ 8 [D]</td><td>The decode stopwatch. <b>${DERIVED.dramBytesPerClkPerSM.toFixed(2)} B/clk per SM</b> when all SMs stream.</td></tr>
<tr><td>4</td><td>L2</td><td>${HW.l2MiB} MiB [S]</td><td>Where the 4 head-block CTAs of one token share gathered rows. Bandwidth unpublished.</td></tr>
<tr><td>5</td><td>FP8 dense</td><td>${HW.tc.fp8} TFLOPS [S] → ${DERIVED.flopPerClkSM.fp8} FLOP/clk/SM [D]</td><td>Attention QK/PV; FP8 index scoring.</td></tr>
<tr><td>6</td><td>BF16 dense</td><td>${HW.tc.bf16} TFLOPS [S]</td><td>RoPE part of the shipped record's QK.</td></tr>
<tr><td>7</td><td>FP4 dense</td><td>${HW.tc.fp4} TFLOPS [S]</td><td>MXFP4 index scoring with <code>OMMA</code> (sm_120a).</td></tr>
<tr><td>8</td><td>FP8 ridge</td><td>${DERIVED.ridge.fp8.toFixed(0)} FLOP/B [D]</td><td>Decode index scans sit near 100 FLOP/B: bandwidth-bound.</td></tr>
<tr><td>9</td><td>Shared memory per CTA</td><td>99 KB = 101,376 B [S]</td><td>Ring slots × row bytes × heads per CTA must fit. 128 KB L1+shared per SM in total.</td></tr>
<tr><td>10</td><td>Registers</td><td>65,536 × 32-bit per SM, 255/thread, 48 warps [S]</td><td>16 heads × 512 dims of FP32 accumulators = 8,192 floats per CTA.</td></tr></table>
<p>Two derived facts that drive kernel design: each sub-partition's tensor core completes one <b>FP8 m16n8k32</b> every
<b>${DERIVED.mmaCycles['fp8 m16n8k32'].toFixed(0)} cycles</b> at peak [D]; and one SM receives ~${DERIVED.dramBytesPerClkPerSM.toFixed(1)} B/clk of DRAM when every SM streams.
One 288-B FP4 row therefore takes ~79 cycles to arrive and ~16 cycles of MMA work for 16 heads (QK + PV) [D]: tensor cores sit mostly idle,
which is why the convert stage in the native kernel is affordable. ${show('sm', 5, 'See the pipeline')}</p>
<h3>What sm_120 has and does not have</h3>
<table class="m-t"><tr><th>Feature</th><th>sm_120</th><th>sm_100</th><th>sm_90</th><th>Note</th></tr>${isaRows}</table>
<p>Consequence: every tensor-core instruction is a warp-level <code>mma.sync</code> fed from registers; data reaches shared memory by TMA / bulk copies or
<code>cp.async</code>; pipelines use mbarriers; <code>setmaxnreg</code> rebalances registers between warpgroups (sm_120a/f). DeepSeek's FlashMLA targets SM100/SM103
(+ Ascend) only ${src('https://github.com/deepseek-ai/FlashMLA', '[S]')}, so sm_120 relies on FlashInfer's and the vLLM DeepGEMM fork's SM120 kernels.
${show('mma', 0, 'Open the MMA view')}</p>`,
  },
  {
    id: 'model', title: '2 · V4.1 attention, exactly',
    html: `
<p>Sources: tech report §2.2–2.4, §3.2, §4.2.1; ${src(`${HF}/config.json`, 'config.json')}; ${src(`${HF}/inference/model.py`, 'inference/model.py')} [S].
${V41.name}: ${V41.layers} layers = ${V41.encoder} causal-encoder + ${V41.decoder} decoder layers, ${V41.heads} query heads of ${V41.headDim} dims (${V41.ropeDim} RoPE),
q_lora ${V41.qLora}, a ${V41.window}-token sliding window in every layer, ${V41.idxHeads} index heads × ${V41.idxDim}, <b>index top-k ${V41.topk}</b>, and an attention sink per head.</p>
<h3>2.1 CSA2: four layer modes</h3>
<table class="m-t"><tr><th>Mode</th><th>Layers</th><th>Builds caches?</th><th>Runs an indexer?</th><th>Attends to</th></tr>
<tr><td>SWA-only</td><td>0, 1</td><td>window only</td><td>no</td><td>last 128 tokens</td></tr>
<tr><td>Full</td><td>2, 8, 14, 20</td><td>main KV + index keys</td><td>yes, over all cached positions</td><td>window + own top-512</td></tr>
<tr><td>Reindex</td><td>24, 28, 32, 36</td><td>no (reads layer 20's)</td><td>yes, over layer 20's candidate pool</td><td>window + own top-512</td></tr>
<tr><td>Reuse</td><td>the other 30</td><td>no</td><td>no</td><td>window + its source's top-512</td></tr></table>
<p>Compression: encoder caches (sources 2, 8, 14) pool <b>m = 2</b> tokens into one 512-d entry with a learned gate; the decoder cache (source 20) keeps <b>m = 1</b>.
${show('stack', 1, 'See the modes')}</p>
<h3>2.2 Record formats</h3>
<table class="m-t"><tr><th>Cache</th><th>Design (trained for)</th><th>Layout</th></tr>
<tr><td>Sliding window</td><td>528 B / token / layer</td><td>${parts(REC_PARTS.swaDesign)}</td></tr>
<tr><td>Main (compressed) KV</td><td>288 B / entry</td><td>${parts(REC_PARTS.mainDesign)} (NVFP4-like)</td></tr>
<tr><td>Index keys</td><td>68 B / entry</td><td>${parts(REC_PARTS.idxDesign)} (MXFP4)</td></tr></table>
<p>Global KV per cached token [D]: main 3 × 288/2 + 288 = <b>${GD.main} B</b>; index 3 × 68/2 + 68 = <b>${GD.idx} B</b>; total <b>${GD.total} B</b>, matching the report.
The window adds a fixed ${(GD.swaPerSeq / 1e6).toFixed(2)} MB per sequence (40 × 128 × 528 B). ${show('stack', 2, 'See the caches')}</p>
<h3>2.3 The hierarchical indexer</h3>
<p>Layer 20 scores every cached position with its index heads and keeps (a) its own top-512 and (b) the <b>${V41.candBlocks.toLocaleString()} blocks of ${V41.candBlockSize}</b> with the highest
block-max score: a <b>${(V41.candBlocks * V41.candBlockSize).toLocaleString()}-position candidate pool</b>. Reindex layers score only the pool, so their cost is independent of context length.
Reuse layers skip indexing and reuse their source's 512 positions. ${show('stack', 3, 'See the pool')}</p>
<h3>2.4 CED: causal encoder–decoder</h3>
<p>Layer 20 projects its KV from the <b>final encoder hidden state</b> (the input to layer 20). Prefill therefore runs the full prompt through layers 0–19 only;
the decoder replays the last 128 tokens to fill its windows ("SWA bounded replay"). At S = 256K this leaves ~48% of the attention + indexer FLOPs [D].
${show('stack', 4, 'See CED')}</p>`,
  },
  {
    id: 'cost', title: '3 · The cost model',
    html: `
<p>For one decode query token at context N (per layer ℓ with ratio m, record sizes r) [D]:</p>
<table class="m-t"><tr><th>Term</th><th>Bytes</th><th>Layers</th></tr>
<tr><td>Index scan</td><td>(N/m) · r<sub>idx</sub> (Full); min(16,384, N) · r<sub>idx</sub> (Reindex, sparse) or N · r<sub>idx</sub> (dense)</td><td>Full, Reindex</td></tr>
<tr><td>Logits round trip</td><td>scanned · 4 B · 2 (write + read; BF16 for candidate-only scoring); 0 if top-k is fused</td><td>Full, Reindex</td></tr>
<tr><td>Window rows</td><td>min(128, N) · r<sub>swa</sub></td><td>all 40</td></tr>
<tr><td>Selected rows</td><td>min(512, N/m) · r<sub>main</sub></td><td>all but 0, 1</td></tr></table>
<p>Floor = total bytes ÷ ${HW.dramGBps} GB/s. Ideal: excludes weights, MoE, launch gaps, and L2→SM traffic for repeated head-block reads.</p>
<h3>Conclusions to remember (all [D], checked by script)</h3>
<ol>
<li><b>At 1M context the indexer is the problem.</b> Design: ${MB(D1M.idxBytes)} of ${MB(D1M.bytes)} is index scans; attention gathers are ${MB(D1M.attnBytes)} and do not grow with N.</li>
<li><b>Shipped vs design: ${MB(S1M.bytes)} vs ${MB(D1M.bytes)}</b> per token (${us(S1M.bytes)} vs ${us(D1M.bytes)}): ${(S1M.bytes / D1M.bytes).toFixed(1)}×.
Scan bytes per cached token: ${S1M.scanPerCachedToken} vs ${D1M.scanPerCachedToken}.</li>
<li><b>Dense Reindex is the largest single term</b> in the shipped path at long context: four extra full scans of 132-B keys.</li>
<li><b>Short contexts look fine.</b> At N = 8,192 the floors are 6.8 vs 12.2 µs per token; the gap opens with N.</li></ol>
<div id="calc-decode" class="m-calc"></div>
<div id="calc-prefill" class="m-calc"></div>`,
  },
  {
    id: 'shipped', title: '4 · The shipped sm_120 path',
    html: `
<p>vLLM ${src(VL, '371745e')} serving V4.1 on sm_120, with FlashInfer ${src(FI, '5b0f0ca')} and vLLM's DeepGEMM fork ${src(DG, 'a7a9277')} [S].</p>
<table class="m-t"><tr><th>Piece</th><th>Design</th><th>Shipped on sm_120</th><th>Why</th></tr>
<tr><td>Window + main KV record</td><td>528 B FP8 / 288 B FP4</td><td><b>584 B</b> <code>fp8_ds_mla</code> V4 record: ${parts(REC_PARTS.v4Record)}</td><td><code>nvfp4_ds_mla</code> is gated to SM100 (<code>kv_mxfp8</code> requires family 100)</td></tr>
<tr><td>Index keys</td><td>68 B MXFP4</td><td><b>132 B</b> FP8: ${parts(REC_PARTS.idxFp8)}</td><td><code>dsa_indexer_uses_fp4</code> rejects MXFP4 on sm_120</td></tr>
<tr><td>Reindex scoring</td><td>candidate pool (16,384)</td><td><b>all N positions</b>, then mask</td><td><code>indexer_sparse_logits</code> defaults False and requires MXFP4 + SM100</td></tr>
<tr><td>Attention decode</td><td>—</td><td>FlashInfer <code>fp8_decode</code> (DSV4 record)</td><td>native DSV4_1 mixed-cache kernel exists but is not dispatched</td></tr></table>
<p>Result: <b>${GS.total.toLocaleString()} B per cached token</b> (${GS.main} main + ${GS.idx} index) instead of ${GD.total}. ${show('stack', 5, 'Flip to shipped')}</p>
<h3>4.1 Attention: FlashInfer <code>fp8_decode</code> with the DSV4 record</h3>
<ul>
<li><b>CTA</b>: 9 warps = 8 math + 1 IO (288 threads), <b>16 heads per CTA</b> (MMA M = 16), so 4 CTAs per token for 64 heads.</li>
<li><b>BI = 64 rows per stage</b>, 2 buffers. Shared memory ${SP.dsv4.total.toLocaleString()} B of ${SP.limit.toLocaleString()} [D]: one CTA per SM. ${show('sm', 4, 'See the carve')}</li>
<li><b>QK</b>: FP8 NoPE dims through block-scaled <code>mma.sync … kind::mxf8f6f4 … scale_vec::1X</code>; RoPE dims in BF16 <code>m16n8k16</code>. PV in FP8.</li></ul>
<h3>4.2 Attention: FlashInfer DSV4_1 mixed cache (exists, unused on sm_120)</h3>
<ul>
<li><b>CTA</b>: 384 threads = math warpgroup (240 regs) + convert warpgroup (112) + gather warp(group) (32): 128 × (240 + 112 + 32) = ${SP.mixed.regs.toLocaleString()} registers [D].</li>
<li><b>BI = 32</b>, a 2-slot raw FP4 ring (2 × 32 × 288 = 18,432 B) feeding converted FP8 slots. Total ${SP.mixed.total.toLocaleString()} B [D].</li>
<li><b>Convert</b> (<code>requantize_e2m1_e4m3_g16_to_e4m3_ue8m0_g32</code>): v = e2m1 × E4M3 scale; one UE8M0 exponent per 32, e = ⌈log₂(max(amax/448, 1e-4))⌉;
store E4M3(v · 2<sup>−e</sup>). This can round: the Story's figure shows values that change [S][D].</li></ul>
<h3>4.3 Indexer kernels</h3>
<table class="m-t"><tr><th>Kernel (DeepGEMM fork)</th><th>Status on sm_120</th></tr>
<tr><td><code>sm120_fp8_paged_mqa_logits</code>: 8 math warps @232 regs + 4 TMA warps @40, KV page 64, <code>QMMA.16832</code></td><td><b>used</b> (Full and dense Reindex scans)</td></tr>
<tr><td><code>sm120_fp4_paged_mqa_logits</code>: same shape with <code>OMMA</code></td><td>present, gated off</td></tr>
<tr><td><code>sm120_fp8_fp4_sparse_mqa_logits</code>: candidate-only scoring, 32 heads, BF16 logits</td><td>present, gated off</td></tr></table>
<p>Top-k: vLLM's <code>persistent_topk</code> radix select over the logits row. ${show('die', 2, 'Watch a grid land')}</p>`,
  },
  {
    id: 'ptx', title: '5 · PTX & SASS field guide',
    html: `
<p>From the PTX ISA ${src(PTX, '[S]')} and the cited kernels. Read the SASS (<code>cuobjdump -sass</code>) and match it.</p>
<h3>Tensor-core instructions on this path</h3>
<table class="m-t"><tr><th>PTX</th><th>SASS</th><th>Used for</th></tr>
<tr><td><code>mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32</code></td><td>QMMA.16832</td><td>FP8 index scoring; PV</td></tr>
<tr><td><code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32…ue8m0</code></td><td>QMMA.SF.16832</td><td>QK with per-32 UE8M0 scales applied in the MMA</td></tr>
<tr><td><code>mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32</code></td><td>HMMA.16816</td><td>BF16 RoPE dims of the shipped record</td></tr>
<tr><td><code>mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::{2X,4X}.m16n8k64…</code></td><td>OMMA.SF.16864</td><td>MXFP4 index scoring (sm_120a only)</td></tr></table>
<p>Fragments for m16n8k32 8-bit: lane L, g = L≫2, t = L&3. A: rows g, g+8; bytes 4t…4t+3 and 4t+16…4t+19. B: column g; k-bytes 4t… and 4t+16…. C: (g, 2t), (g, 2t+1), (g+8, …).
Block scales arrive in <code>scale-a-data</code>/<code>scale-b-data</code> registers with <code>{byte-id, thread-id}</code> selectors. ${show('mma', 2, 'Follow one lane')}</p>
<h3>Moving data</h3>
<ul>
<li><code>cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes</code>: any 16-B-multiple size, no tensor map. The natural <b>row gather</b> for top-k selected rows.</li>
<li><code>cp.async.bulk.tensor</code> (TMA): tiles from a tensor map with swizzle; used for contiguous index-key pages. Multicast is not advised on SM120 (cluster 1×1×1).</li>
<li><code>ldmatrix … .m16n16.x{1,2}.trans.b8</code> (sm_120a): transposes 8-bit tiles in the load, for the PV B operand.</li>
<li><code>prmt.b32</code>: byte permute, the fallback for building transposed FP8 fragments.</li></ul>
<h3>Synchronising</h3>
<ul>
<li><code>mbarrier.arrive.expect_tx / try_wait.parity</code>: producer arms with a byte count, bulk copies complete it, consumers wait on the phase bit.</li>
<li><code>bar.sync id, n</code>: named barriers for role subsets so the gather warp never waits on math barriers.</li>
<li><code>fence.proxy.async.shared::cta</code>: order generic writes (the convert stage) before async-proxy reuse of a slot.</li>
<li><code>setmaxnreg.{inc,dec}</code>: per-warpgroup register counts (24–256, ×8); the mixed-cache kernel's 240/112/32 split relies on it.</li>
<li><code>griddepcontrol</code> (PDL): overlap a kernel's prologue with the previous kernel's tail — scan → top-k → attention → merge.</li></ul>
<h3>Compile targets</h3>
<p><code>sm_120</code> baseline; <code>sm_120a</code> architecture-specific (block-scaled MMA, mxf4nvf4, setmaxnreg, 8-bit ldmatrix); <code>sm_120f</code> family-portable subset
(<code>mxf4nvf4</code> not included). sm_100a cubins do not load here.</p>`,
  },
  {
    id: 'beyond', title: '6 · Closing the gap (and going past it)',
    html: `
<p>Ranked by expected effect on long-context decode on one card. Each is [H] until measured. The Story's design lab lets you combine them.</p>
<h3>Integration moves (kernels exist)</h3>
<ol>
<li><b>Native V4.1 records</b>: dispatch FlashInfer's DSV4_1 mixed-cache decode and store 288-B FP4 main KV + 528-B window rows. Requires lifting the SM100 gate on
<code>nvfp4_ds_mla</code> and validating the FP4→FP8 requant numerics on SM120. Test: output error vs a BF16 reference; long-context eval parity.</li>
<li><b>MXFP4 index keys</b> (68 B): enable <code>sm120_fp4_paged_mqa_logits</code>. Test: top-512 recall vs the FP8 path; the fork notes SM120 numerics were not validated.</li>
<li><b>Candidate-only Reindex</b>: enable <code>indexer_sparse_logits</code> with <code>sm120_fp8_fp4_sparse_mqa_logits</code> on sm_120. Removes 4 × N-position scans.
Test: identical top-512 sets vs the reference pool semantics.</li></ol>
<p>Together these reach the design floor (${MB(D1M.bytes)} at 1M) [D].</p>
<h3>Kernel moves (new work)</h3>
<ol>
<li><b>Fuse top-k into the scan</b>: keep a running per-row threshold and a shared candidate buffer; never write logits. Saves the logits round trip and a launch.</li>
<li><b>64 heads per attention CTA</b>: read each selected row once from L2 instead of four times. Budget: Q 64 × 528 B = 33.8 kB + ring; accumulators 64 × 512 FP32
over 8 math warps = 128 regs/thread [D]. Pays off when L2→SM bandwidth or L2 capacity binds (large B).</li>
<li><b>Balanced splits</b>: calibrate FlashInfer's cpb model or pick splits by list scheduling; the fallback can take 9 chunk-times where 7 suffice (B = 32, 4 head blocks, 10 chunks) [D].</li>
<li><b>PDL + CUDA graphs</b> across scan → select → attention → merge.</li></ol>`,
  },
  {
    id: 'cute', title: '7 · Building it in CuTe DSL (SM120)',
    html: `
<p>CuTe DSL ships SM120 examples (<code>examples/python/CuTeDSL/cute/blackwell_geforce/</code>) ${src('https://github.com/NVIDIA/cutlass/tree/098de2a652cf8f00fd70b2df54051c7eccbb855a/examples/python/CuTeDSL/cute/blackwell_geforce', '[S]')}:
8 MMA warps + one DMA warpgroup, <code>setmaxregister_increase(232)/decrease(40)</code>, <code>PipelineTmaAsync</code>, <code>LdMatrix</code> atoms, a persistent tile scheduler.
Stage counts come from smem_capacity = (100 − 1)·1024 B, so large BF16 tiles get only 2 stages on this card [D].</p>
<pre># API names as in CuTe DSL @098de2a — a sketch, not compiled
import cutlass, cutlass.cute as cute
from cutlass.cute.nvgpu import warp, cpasync
mma  = warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, (16, 8, 32))              # QMMA.16832
mmaS = warp.MmaMXF8Op(cutlass.Float8E4M3FN, cutlass.Float32, cutlass.Float8E8M0FNU)   # block-scaled, scale per 32
ld8  = warp.LdMatrix16x16x8bOp(True, 2)                                              # 8-bit transposing ldmatrix</pre>
<h3>Sketch: V4.1 Reindex scan with fused top-512 (design, not compiled)</h3>
<pre># one CTA per (sequence, slice of the 16,384-position pool); 8 math warps + 4 DMA warps
# DMA: setmaxregister_decrease(40); TMA the query's 32 index heads × 128 + head weights once,
#      then gather candidate blocks (8 positions × 68-B MXFP4 keys) into a 4-stage ring.
# math: setmaxregister_increase(232); per stage:
#   warp owns 16 positions (M = 16); 32 heads = 4 N-tiles; K = 128 → 2 × OMMA m16n8k64
#   score = Σ_h w_h · f(acc_h) · scale        # reduce across the quad with shfl.xor 1, 2
#   if score &gt; thr: append (score, pos) to a shared candidate buffer
#   buffer full → radix-select to 512, raise thr
# end: merge slice winners → 512 indices; no logits written to DRAM.</pre>
<p>Correctness traps: ties and NaNs vs the reference top-k, masked positions, blocks straddling slice boundaries, MTP/DSpark draft tokens, CUDA-graph capture with uninitialised caches.
The scoring function f and weighting must follow the V4.1 reference code exactly (${src(`${HF}/inference/model.py`, 'inference/model.py')}).</p>`,
  },
  {
    id: 'measure', title: '8 · Measure: the protocol',
    html: `
<ol><li><b>Identity record</b>: GPU UUID, clocks and power (<code>nvidia-smi -q -d CLOCK,POWER</code>), driver, CUDA, commits of vLLM / FlashInfer / DeepGEMM, SM count, max opt-in shared memory.</li>
<li><b>Correctness first</b>: index scores vs an FP32 reference with the same quantisation; <b>top-512 recall</b> and Jaccard per layer (FP8 vs MXFP4 keys; dense vs candidate-only Reindex);
attention output error vs BF16; edge cases: N &lt; 512, N &lt; 16,384, −1 indices, draft tokens.</li>
<li><b>Nsight Compute</b>, one kernel at a time, clocks locked: <code>dram__bytes_read.sum</code> vs the cost model (the first number to check), <code>lts__t_bytes.sum</code> and L2 hit rate
(head-block reuse), tensor pipe utilisation, stall reasons (<code>long_scoreboard</code>, <code>barrier</code>), bank conflicts, achieved occupancy.</li>
<li><b>Nsight Systems</b> for the chain: gaps between scan, top-k, attention and merge; graph replay; PDL overlap.</li>
<li><b>End to end</b>: inter-token latency p50/p99 at fixed N and B; tokens/s; memory high-water; long-context quality.</li>
<li><b>Accept</b> a change only if quality holds and the target workload improves under identical conditions.</li></ol>`,
  },
  {
    id: 'drills', title: '9 · Drills',
    html: `
<p>Work each on paper, then open the answer.</p>
${[
  ['How many bytes per cached token does V4.1 store, and where does each byte come from?', `Main KV: layers 2, 8, 14 at m = 2 → 3 × 288/2 = 432 B; layer 20 at m = 1 → 288 B; 720 B. Index keys: 3 × 68/2 + 68 = 170 B. Total 890 B. Shipped on sm_120: 3 × 584/2 + 584 = 1,460 + 3 × 132/2 + 132 = 330 → 1,790 B.`],
  ['At N = 1,048,576, how many bytes does layer 20 scan per decode token, design vs shipped?', '1,048,576 × 68 = 71.3 MB vs 1,048,576 × 132 = 138.4 MB, plus logits.'],
  ['And a Reindex layer (24)?', 'Design: 16,384 × 68 = 1.11 MB, independent of N. Shipped (dense): 1,048,576 × 132 = 138.4 MB. This is why dense Reindex dominates the shipped path.'],
  ['Why do attention gathers not grow with N?', 'Each layer reads at most 128 window rows + 512 selected rows. Design: 38 × (128 × 528 + 512 × 288) + 2 × 128 × 528 = 8.31 MB per token at any N ≥ 1,024.'],
  ['How many bytes must each SM keep in flight to reach 1,792 GB/s at 800 ns latency?', '1.792e12 × 800e-9 / 188 ≈ 7,626 B. One 288-B row is far too little; a ring slot of 32 rows (9,216 B) is enough.'],
  ['Can two native DSV4_1 CTAs share one SM?', `No. Shared memory: 2 × ${SP.mixed.total.toLocaleString()} B > 101,376 B (and the SM has ~100 KB usable). Registers: 2 × 49,152 > 65,536.`],
  ['Why does each attention CTA hold 16 heads?', 'm16n8k32: M = 16 rows. Heads share the same KV rows (the B operand), so 16 heads fill one MMA\'s M. More heads per CTA means more MMAs over the same B fragment, more Q shared memory and more accumulator registers.'],
  ['Why does the convert stage re-round FP4 values?', 'The design record has one E4M3 scale per 16 values; the block-scaled FP8 MMA takes one power-of-two (UE8M0) scale per 32. Two different scales must be expressed under one shared power of two, and the products are rounded back to E4M3.'],
  ['1,280 CTAs on 188 SMs, equal work each: how full is the last wave?', '1,280 = 6 × 188 + 152. The seventh wave runs 152 SMs; 36 idle. Step time = 7 waves.'],
  ['Prefill S = 262,144 with CED: what fraction of attention + indexer FLOPs remains?', 'About 48% [D]: decoder layers process only the last 128 replayed tokens instead of all S.'],
].map(([q, a], i) => `<details class="m-drill"><summary>${i + 1}. ${q}</summary><p>${a}</p></details>`).join('')}`,
  },
  {
    id: 'glossary', title: '10 · Glossary',
    html: `<dl class="m-gl">
<dt>CSA2</dt><dd>V4.1's cross-layer sharing of compressed KV and index caches (Full / Reindex / Reuse layers).</dd>
<dt>Full / Reindex / Reuse</dt><dd>Builds and indexes its own cache / re-scores a source's cache with its own queries / reuses the source's selection.</dd>
<dt>Candidate pool</dt><dd>Layer 20's 2,048 best blocks of 8 positions, searched by Reindex layers.</dd>
<dt>CED</dt><dd>Causal encoder–decoder: decoder KV comes from the final encoder state; prefill skips most decoder work.</dd>
<dt>CTA</dt><dd>Cooperative thread array = thread block; runs on one SM.</dd>
<dt>SMSP</dt><dd>SM sub-partition: one scheduler, 32 lanes, 64 KB registers, one tensor core.</dd>
<dt>BI</dt><dd>Rows processed per pipeline stage (64 shipped, 32 native).</dd>
<dt>cpb</dt><dd>Chunks per block: how many chunks one split CTA processes.</dd>
<dt>E2M1 / E4M3 / UE8M0</dt><dd>FP4 values / FP8 values or scales / exponent-only 8-bit scale 2^(e−127).</dd>
<dt>QMMA / OMMA / HMMA</dt><dd>SASS names of FP8 / FP4 / BF16 warp MMAs.</dd>
<dt>TMA</dt><dd>Tensor Memory Accelerator: async global→shared copies.</dd>
<dt>mbarrier</dt><dd>Shared-memory barrier with phase and transaction-byte counting.</dd>
<dt>PDL</dt><dd>Programmatic dependent launch.</dd>
<dt>Ridge point</dt><dd>Peak FLOPs ÷ bandwidth: above it a kernel can be math-bound.</dd></dl>`,
  },
];
