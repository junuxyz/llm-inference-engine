// Checks every derived number the app displays against independent arithmetic.
//   node scripts/verify-model.mjs
import { HW, DERIVED } from '../src/model/hw.js';
import { chunkPipeline, chunkMmaCycles, gridWaves, dramBytesPerClk, listMakespan, decodeGridWork, v41Pipeline } from '../src/model/sched.js';
import { fragA, fragB, fragC } from '../src/assemblies/mma-frag.js';
import { V41, LAYERS, globalKV, decodeToken, prefill, smemPlans, lab41 } from '../src/model/v41.js';
import { littles, INFLIGHT, reuse, radixTopK, syntheticScores, lab, e4m3, requant32 } from '../src/model/lab.js';
import { decodeLayer, prefillLayer, smemPlanDsv32, resolveWaveCpb, regBudget, FORMATS, fmtBytes, fmtTime } from '../src/model/dsa.js';

let fails = 0;
const ok = (cond, msg) => { console.log(`${cond ? 'ok  ' : 'FAIL'}  ${msg}`); if (!cond) fails++; };
const near = (a, b, tol = 0.005) => Math.abs(a - b) <= tol * Math.max(Math.abs(a), Math.abs(b));

// ---------- hardware ----------
ok(near(DERIVED.fp32TF, 126.0, 0.002), `FP32 = 24064·2·2.617 GHz = ${DERIVED.fp32TF.toFixed(2)} TFLOPS ≈ 126.0 (whitepaper)`);
ok(DERIVED.dramFromPins === 1792, `512 pins × 28 Gb/s / 8 = ${DERIVED.dramFromPins} GB/s = datasheet 1792`);
ok(HW.tensorCores === HW.sms * 4 && HW.cudaCores === HW.sms * 128, '752 TCs = 188×4; 24064 cores = 188×128');
ok(DERIVED.flopPerClkSM.bf16 === 1024 && DERIVED.flopPerClkSM.fp8 === 2048 && DERIVED.flopPerClkSM.fp4 === 4096,
  `dense FLOP/clk/SM: bf16 ${DERIVED.flopPerClkSM.bf16}, fp8 ${DERIVED.flopPerClkSM.fp8}, fp4 ${DERIVED.flopPerClkSM.fp4}`);
for (const [k, v] of Object.entries(DERIVED.mmaCycles)) ok(Math.abs(v - 16) < 0.05, `${k}: ${v.toFixed(2)} cycles/instr/SMSP at peak`);
ok(near(DERIVED.ridge.fp8, 562.3, 0.002), `FP8 ridge = 1007.6e12/1792e9 = ${DERIVED.ridge.fp8.toFixed(1)} FLOP/B`);
ok(near(DERIVED.ridge.bf16, 281.1, 0.002), `BF16 ridge = ${DERIVED.ridge.bf16.toFixed(1)} FLOP/B`);
ok(DERIVED.smemPerBlockBytes === 101376, `CUTLASS sm_120 SMEM cap = (100-1)·1024 = ${DERIVED.smemPerBlockBytes} B = 99 KiB`);

// ---------- formats ----------
ok(FORMATS.mla.parts.reduce((a, p) => a + p[1], 0) === 656, 'MLA row parts sum to 656 B');
ok(FORMATS.idx.parts.reduce((a, p) => a + p[1], 0) === 132, 'indexer row parts sum to 132 B');

// ---------- FlashInfer dsv32 decode SMEM (must match decode.cuh LAUNCH_BYTES + static P) ----------
const sp = smemPlanDsv32();
// LAUNCH_BYTES = OFF_MBAR_FULL_UNALIGNED + 16 + 2*16 + reduce + w_head_sc + 2*w_fp8
const offMbar = 2048 + 8448 + 256 + 2 * 33792 + 2 * 8192;
const launch = offMbar + 16 + 32 + 1024 + 256 + 2560;
ok(sp.total === launch + 2048, `dsv32 decode CTA SMEM = ${launch} dyn + 2048 static = ${sp.total} B`);
ok(sp.fits && sp.limit - sp.total === 720, `fits under 101,376 B with ${sp.limit - sp.total} B spare → 1 CTA/SM`);

// ---------- register budgets quoted in the lessons ----------
ok(regBudget([{ warps: 8, regs: 232 }, { warps: 4, regs: 40 }]).used === 64512, 'DeepGEMM/CuTe DSL 8×232 + 4×40 warps = 64,512 regs ≤ 65,536');
ok(!regBudget([{ warps: 8, regs: 232 }, { warps: 4, regs: 64 }]).fits, 'TMA warpgroup at 64 regs overflows (67,584) — matches the DeepGEMM comment');

// ---------- decode cost model ----------
const d = decodeLayer({ model: 'dsv32', N: 131072, B: 1 });
const s = Object.fromEntries(d.stages.map((x) => [x.id, x]));
ok(s.indexer.detail.keyBytes === 131072 * 132, `indexer key bytes @131K = ${fmtBytes(s.indexer.detail.keyBytes)} (131072×132)`);
ok(s.indexer.flops === 131072 * 64 * 128 * 2, `indexer FLOPs @131K = ${(s.indexer.flops / 1e9).toFixed(3)} GFLOP`);
ok(s.smla.detail.uniqueGather === 2048 * 656, `sparse MLA unique gather = ${fmtBytes(s.smla.detail.uniqueGather)} per token`);
ok(s.smla.detail.headBlocks === 8 && s.smla.detail.l2Gather === 8 * 2048 * 656, 'TP1 V3.2: 8 head blocks of 16 → 8× gather traffic into L2');
ok(s.indexer.bound === 'memory', `indexer @B=1 is memory-bound: ${fmtTime(s.indexer.tMem)} mem vs ${fmtTime(s.indexer.tMath)} math`);
const intensity = s.indexer.flops / s.indexer.bytes;
ok(intensity > 115 && intensity < 125, `indexer intensity ≈ ${intensity.toFixed(1)} FLOP/B (16384 FLOP per 132+8 B key)`);
// MTP: next_n=4 quadruples FLOPs, keys read once → intensity ×~4 approaches the FP8 ridge
const d4 = decodeLayer({ model: 'dsv32', N: 131072, B: 1, nextN: 4 });
const i4 = d4.stages[0].flops / d4.stages[0].bytes;
ok(i4 > 3 * intensity, `next_n=4 indexer intensity ${i4.toFixed(0)} FLOP/B (ridge ${DERIVED.ridge.fp8.toFixed(0)})`);
// indexer dominates sparse MLA at long context
ok(s.indexer.t > 5 * s.smla.t, `@131K the indexer floor (${fmtTime(s.indexer.t)}) > 5× sparse MLA (${fmtTime(s.smla.t)})`);
// crossover N where indexer key bytes == sparse MLA unique bytes: N*132 = 2048*656 -> N ≈ 10178
const cross = (2048 * 656) / 132;
ok(Math.round(cross) === 10178, `byte crossover N ≈ ${Math.round(cross)} tokens (indexer scan = sparse gather)`);
// FP4 index keys halve the scan
const df4 = decodeLayer({ model: 'dsv32', N: 131072, B: 1, idxFmt: 'idxFp4' });
ok(near(df4.stages[0].detail.keyBytes / s.indexer.detail.keyBytes, 68 / 132), 'MXFP4 index keys: 68/132 = 0.515× scan bytes');

// ---------- prefill ----------
const p = prefillLayer({ model: 'dsv32', S: 131072 });
const S0 = 131072, k0 = 2048;
ok(p.indexer.flops === (S0 * (S0 + 1)) / 2 * 64 * 128 * 2, `prefill indexer @128K = S(S+1)/2·64·128·2 = ${(p.indexer.flops / 1e12).toFixed(1)} TFLOP per layer`);
ok(p.smla.flops === ((k0 * (k0 + 1)) / 2 + (S0 - k0) * k0) * 128 * 1088 * 2, `prefill sparse MLA @128K = Σmin(k,p)·128·1088·2 = ${(p.smla.flops / 1e12).toFixed(1)} TFLOP per layer`);
ok(near(p.indexer.t, p.indexer.flops / 1007.6e12), `prefill indexer floor @128K = ${fmtTime(p.indexer.t)} per layer at FP8 dense peak`);
const crossS = (() => { for (let S = 1024; S < 1e6; S += 256) { const q = prefillLayer({ model: 'dsv32', S }); if (q.indexer.flops > q.smla.flops) return S; } })();
// analytic: S²/2·16384 ≈ S·k·128·1088·2  →  S ≈ 4·k·128·1088/16384 ≈ 69,632 (minus the k(k-1)/2 head)
ok(crossS > 66000 && crossS < 70000, `prefill: indexer FLOPs overtake sparse MLA (V3.2, TP1) at S ≈ ${crossS}`);
const pg = prefillLayer({ model: 'glm5', S: S0 });
ok(pg.indexer.flops < p.indexer.flops, `GLM-5 (32 index heads) prefill indexer @128K = ${(pg.indexer.flops / 1e12).toFixed(1)} TFLOP, half of V3.2`);

// ---------- FlashInfer split heuristic ----------
const w = resolveWaveCpb(32, 8, 2048 / 64);
ok(w.waves <= 3, `B=32, 8 head blocks, 32 chunks → cpb ${w.cpb}, splits ${w.splits}, ${w.ctas} CTAs, ${w.waves} waves, util ${(w.util * 100).toFixed(0)}%`);
const w1 = resolveWaveCpb(1, 8, 32);
ok(w1.ctas <= 3 * 188, `B=1 → cpb ${w1.cpb}, splits ${w1.splits}, ${w1.ctas} CTAs (${(w1.util * 100).toFixed(0)}% of last wave)`);

// ---------- simulation schedules ----------
const mc = chunkMmaCycles();
ok(mc.qkNope === 512 && mc.qkRope === 128 && mc.pv === 512, `chunk MMA cycles at peak: QK ${mc.qkNope}+${mc.qkRope}, PV ${mc.pv} = ${mc.total}`);
const cpD = chunkPipeline({ chunks: 16, srcBytesPerClk: dramBytesPerClk(188) });
ok(cpD.bound === 'gather' && cpD.tcUtil < 0.12, `DRAM fair share (${dramBytesPerClk(188).toFixed(2)} B/clk/SM): gather ${cpD.gatherC.toFixed(0)} clk vs math ${cpD.mathC} clk per chunk → TC busy ${(cpD.tcUtil * 100).toFixed(1)}%`);
// steady state with 2 buffers and gather-bound: total ≈ chunks × gather + last math
ok(Math.abs(cpD.total - (16 * cpD.gatherC + cpD.mathC)) < 1e-6, 'gather-bound pipeline total = chunks·gather + one math tail');
const cpM = chunkPipeline({ chunks: 16, srcBytesPerClk: 1e9 });
ok(Math.abs(cpM.total - (16 * cpM.mathC + cpM.gatherC)) < 1e-3, 'math-bound pipeline total = one gather head + chunks·math');
const cp1 = chunkPipeline({ chunks: 16, bufs: 1, srcBytesPerClk: 37 });
const cp2 = chunkPipeline({ chunks: 16, bufs: 2, srcBytesPerClk: 37 });
ok(cp1.total > cp2.total * 1.3, `single buffer serialises: ${cp1.total.toFixed(0)} vs double ${cp2.total.toFixed(0)} cycles at 37 B/clk`);
// buffer reuse invariant: gather c never starts before math c-bufs ends
const okReuse = cp2.items.filter((x) => x.kind === 'gather').every((g) => g.chunk < 2 || g.t0 >= Math.max(...cp2.items.filter((m) => m.row === 'math' && m.chunk === g.chunk - 2).map((m) => m.t1)) - 1e-9);
ok(okReuse, 'no gather overwrites a buffer the math warps still read');
const gw = gridWaves(512);
ok(gw.waves === 3 && gw.lastWaveSMs === 136, `512 CTAs on 188 SMs: ${gw.waves} waves, last wave ${gw.lastWaveSMs} SMs, util ${(gw.util * 100).toFixed(1)}%`);

// uncalibrated FlashInfer fallback at B=32 picks cpb=31 (31+1 split) vs a balanced 16+16
{
  const a = listMakespan(decodeGridWork(32, 8, 32, 31).work), b = listMakespan(decodeGridWork(32, 8, 32, 16).work);
  ok(a.makespan === 62 && b.makespan === 48, `B=32 decode grid: cpb 31 → makespan ${a.makespan} chunk-times vs cpb 16 → ${b.makespan} (${(a.makespan / b.makespan).toFixed(2)}×)`);
  const one = listMakespan(decodeGridWork(1, 8, 32, 2).work);
  ok(one.makespan === 2, `B=1: 128 CTAs of 2 chunks finish in 2 chunk-times on 188 SMs (busy ${(one.busy * 100).toFixed(0)}%)`);
}

// ---------- MMA fragment ownership (PTX m16n8k32, 8-bit) ----------
const own = (list, R, C) => { const seen = new Map(); for (const e of list) { const k = `${e.row},${e.col}`; seen.set(k, (seen.get(k) || 0) + 1); } return seen.size === R * C && [...seen.values()].every((v) => v === 1); };
ok(own(fragA(), 16, 32), 'A fragment: each of 16×32 elements owned by exactly one (lane, a_i)');
ok(own(fragB(), 32, 8), 'B fragment: each of 32×8 elements owned exactly once');
ok(own(fragC(), 16, 8), 'C fragment: each of 16×8 elements owned exactly once');
ok(fragA().filter((e) => e.lane === 5).every((e) => e.row === 1 || e.row === 9), 'lane 5 (g=1) holds A rows 1 and 9 only');
// small numeric check: D = A·B computed through fragments equals a direct product
{
  const Am = [...Array(16)].map((_, i) => [...Array(32)].map((_, j) => ((i * 7 + j * 3) % 11) - 5));
  const Bm = [...Array(32)].map((_, i) => [...Array(8)].map((_, j) => ((i * 5 + j) % 7) - 3));
  const regsA = {}, regsB = {};
  for (const e of fragA()) (regsA[e.lane] ||= [])[e.i] = Am[e.row][e.col];
  for (const e of fragB()) (regsB[e.lane] ||= [])[e.i] = Bm[e.row][e.col];
  // reconstruct from registers and multiply
  const A2 = [...Array(16)].map(() => Array(32).fill(0)), B2 = [...Array(32)].map(() => Array(8).fill(0));
  for (const e of fragA()) A2[e.row][e.col] = regsA[e.lane][e.i];
  for (const e of fragB()) B2[e.row][e.col] = regsB[e.lane][e.i];
  let good = true;
  for (const e of fragC()) { let s = 0, s2 = 0; for (let k = 0; k < 32; k++) { s += A2[e.row][k] * B2[k][e.col]; s2 += Am[e.row][k] * Bm[k][e.col]; } if (s !== s2) good = false; }
  ok(good, 'fragment round trip: D computed per C fragment equals the direct product');
}

// ---------- story models ----------
{
  const L = littles({ inflightPerSM: INFLIGHT.nativeSlot, latencyNs: 800 });
  ok(Math.round(L.neededPerSM) === 7626 && L.bound === 'bandwidth', `Little: 1,792 GB/s × 800 ns ÷ 188 = ${L.neededPerSM.toFixed(0)} B per SM in flight; one native 32-row FP4 slot (${INFLIGHT.nativeSlot} B) saturates`);
  const one = littles({ inflightPerSM: INFLIGHT.oneRow, latencyNs: 800 });
  ok(Math.abs(one.achieved - 288 * 188 / 800e-9) < 1 && one.frac < 0.05, `one 288-B row in flight per SM: ${(one.achieved / 1e9).toFixed(0)} GB/s (${(one.frac * 100).toFixed(1)}% of peak)`);
  const r1 = reuse({ B: 1 }), r2k = reuse({ B: 2048 });
  ok(r1.amplification === 1 && r1.l2ToSM === 4 * r1.unique && Math.round(r1.unique) === 215040, `V4.1 reuse B=1: ${r1.unique} B unique per layer-token, L2→SM 4× (64 heads / 16)`);
  ok(r2k.amplification > 1.2, `reuse B=2048: working set ${(r2k.unique / 1e6).toFixed(0)} MB > L2 share → DRAM ${r2k.amplification.toFixed(2)}× unique`);
  ok(e4m3(5.625) === 5.5 && e4m3(448) === 448 && e4m3(1000) === 448 && e4m3(0.001953125) === 0.001953125, 'E4M3 rounding: 5.625 → 5.5 (RNE), saturate 448, subnormal 2^-9 exact');
  const rq = requant32(Array.from({ length: 32 }, (_, i) => (i % 8) * (i % 3 ? 1 : -1)), 1.875, 0.4375);
  ok(rq.changed > 0 && rq.maxErr < 0.07, `FP4→FP8 requant of a 32-group (scales 1.875, 0.4375): ${rq.changed}/32 values re-rounded, max rel err ${(rq.maxErr * 100).toFixed(1)}%`);
  const sc = syntheticScores(20000), k = 2048;
  const sel = new Set(radixTopK(sc, k).selected);
  const ref = Array.from(sc, (v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, k);
  const thr = ref[k - 1][0];
  ok(sel.size === k && ref.every(([v, i]) => sel.has(i) || v === thr), `radix select = sort-based top-${k} on 20,000 synthetic scores (${radixTopK(sc, k).passes.length} passes)`);
  const base = lab({ N: 131072, B: 32 }), fused = lab({ N: 131072, B: 32, moves: { fuseTopk: true } });
  const bb = base.stages.reduce((a, s) => a + s.bytes, 0), fb = fused.stages.reduce((a, s) => a + s.bytes, 0);
  ok(Math.abs(bb - fb - 32 * 131072 * 8) < 1, `fused top-k removes T·N·8 B = ${(32 * 131072 * 8 / 1e6).toFixed(1)} MB per layer at B=32`);
  const pf = lab({ N: 131072, B: 32, moves: { prefilter: true } });
  ok(pf.stages[0].bytes < base.stages[0].bytes / 3, `block pre-filter: indexer ${(pf.stages[0].bytes / 1e6).toFixed(0)} MB vs ${(base.stages[0].bytes / 1e6).toFixed(0)} MB`);
}

// ---------- DeepSeek-V4.1 ----------
{
  const modes = LAYERS.reduce((a, L) => ((a[L.mode] = (a[L.mode] || 0) + 1), a), {});
  ok(modes.swa === 2 && modes.full === 4 && modes.reindex === 4 && modes.reuse === 30, `layer plan: ${JSON.stringify(modes)} (report §4.2.1: 2 SWA-only, 3+1 Full, 4 Reindex, rest Reuse)`);
  ok(LAYERS.filter((L) => L.mode === 'full').map((L) => L.l).join() === '2,8,14,20', 'Full layers = kv_source_layers [2, 8, 14, 20] (config)');
  ok(LAYERS.filter((L) => L.mode === 'full' || L.mode === 'reindex').map((L) => L.l).join() === '2,8,14,20,24,28,32,36', 'index-producing layers = index_source_layers (config)');
  const g = globalKV('design');
  ok(g.total === 890, `design global KV = ${g.main} main + ${g.idx} index = ${g.total} B/token — tech report: 890 B`);
  const gs = globalKV('shipped');
  ok(gs.total === 1790, `as served on sm_120 (vLLM 371745e): ${gs.main} + ${gs.idx} = ${gs.total} B/token (${(gs.total / g.total).toFixed(2)}×)`);
  const N = 1048576;
  const d = decodeToken({ N, fmt: 'design' }), sh = decodeToken({ N, fmt: 'shipped' });
  ok(d.scanPerCachedToken === 170 && sh.scanPerCachedToken === 858, `index scan per cached token per step: design 170 B, shipped 858 B (V3.2: 61 × 132 = 8,052 B)`);
  ok(Math.abs(d.attnBytes - (40 * 128 * 528 + 38 * 512 * 288)) < 1, `design attention gathers/token = ${(d.attnBytes / 1e6).toFixed(2)} MB, independent of N`);
  ok(d.bytes > 2.0e8 && d.bytes < 2.2e8 && sh.bytes > 9.0e8 && sh.bytes < 1.0e9, `N=1M per token: design ${(d.bytes / 1e6).toFixed(0)} MB (${(d.floor * 1e6).toFixed(0)} µs) vs shipped ${(sh.bytes / 1e6).toFixed(0)} MB (${(sh.floor * 1e6).toFixed(0)} µs) → ${(sh.bytes / d.bytes).toFixed(1)}×`);
  const reidx = sh.rows.filter((r) => r.mode === 'reindex')[0], reidxD = d.rows.filter((r) => r.mode === 'reindex')[0];
  ok(reidxD.scanned === 16384 && reidx.scanned === N, `Reindex layer scores ${reidxD.scanned} candidates (design) vs all ${N.toLocaleString()} (sm_120 today)`);
  const p0 = prefill({ S: 262144, ced: false }), p1 = prefill({ S: 262144, ced: true });
  ok(p1.attn < 0.6 * p0.attn, `CED prefill attention FLOPs @256K: ${(p1.attn / p0.attn * 100).toFixed(0)}% of no-CED (report: "nearly halves")`);
  const sp = smemPlans();
  ok(sp.dsv4.total === 92832 && sp.mixed.total === 65872 && sp.dsv4.total <= sp.limit && 2 * sp.mixed.total > 102400, `decode CTA SMEM: DSV4 ${sp.dsv4.total} B, V4.1 mixed ${sp.mixed.total} B — both 1 CTA/SM`);
  const L0 = lab41({ N, B: 1 }), Lall = lab41({ N, B: 1, moves: { native: 1, mxfp4: 1, sparse: 1 } });
  ok(Math.abs(L0.total - sh.floor) < 1e-9 && Math.abs(Lall.total - d.floor) < 1e-9, `lab: baseline = shipped (${(L0.total * 1e6).toFixed(0)} µs), three integration moves = design (${(Lall.total * 1e6).toFixed(0)} µs)`);
  ok(Lall.kv === 890 && L0.kv === 1790, 'lab KV/token tracks the record choice (1,790 → 890 B)');
  const pS = v41Pipeline({ kind: 'shipped' }), pN = v41Pipeline({ kind: 'native' });
  ok(pS.bytes === 640 * 584 && pN.bytes === 128 * 528 + 512 * 288, `one CTA-layer gathers ${pS.bytes.toLocaleString()} B shipped vs ${pN.bytes.toLocaleString()} B native (${(pS.bytes / pN.bytes).toFixed(2)}×)`);
  ok(pN.total < pS.total, `gather-bound at DRAM share: native ${pN.total.toFixed(0)} vs shipped ${pS.total.toFixed(0)} cycles per CTA`);
  ok(sp.mixed.regs === 49152, `V4.1 mixed CTA registers: 128 × (240 + 112 + 32) = ${sp.mixed.regs} ≤ 65,536`);
}

console.log(fails ? `\n${fails} check(s) FAILED` : '\nall checks passed');
process.exit(fails ? 1 : 0);
