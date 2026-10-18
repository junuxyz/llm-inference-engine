// DeepSeek Sparse Attention (DSA) on one RTX PRO 6000: model configs, byte formats, and an ideal
// per-stage cost model. Pure functions (no three.js) shared by the UI and scripts/verify-model.mjs.
//
// CONVENTIONS
//   - One decoder layer, one "step". Decode: B sequences, each with N cached tokens and next_n new
//     query tokens (next_n > 1 with MTP / speculative decoding). Prefill: one sequence of S tokens.
//   - "Per GPU" = this card's share under tensor parallelism `tp`. In vLLM the MLA query heads are
//     split across ranks, the latent KV cache is replicated on every rank (the KV has one shared
//     latent head), and the DSA indexer runs replicated (ReplicatedLinear wq_b) with the full
//     indexer cache on every rank. Decode context parallelism (DCP) is out of scope here.
//   - Bytes are decimal (1 MB = 1e6 B) to match GB/s. Times are IDEAL FLOORS:
//       t = max(bytes / 1792 GB/s, flops / dense peak)
//     Not measured. Excludes launch latency, synchronisation, L2-vs-DRAM effects (except where an
//     explicit "redundant gather" line says so), and achieved-vs-peak MMA efficiency.
import { HW } from './hw.js';

// ---- KV-cache row formats (bytes per token per layer) ----
export const FORMATS = {
  // fp8_ds_mla: FlashMLA/vLLM/FlashInfer "656-B" latent row. 512 FP8 e4m3 NoPE values in 4 tiles of
  // 128, 4 FP32 scales (power-of-2 for DeepSeek-V3.2, arbitrary for GLM), 64 BF16 RoPE values.
  mla: { bytes: 656, parts: [['NoPE latent e4m3 (4×128)', 512], ['4 × FP32 tile scales', 16], ['RoPE bf16 (64)', 128]] },
  // indexer key: 128 FP8 e4m3 + one FP32 scale (block 128 → one scale per key vector)
  idx: { bytes: 132, parts: [['index key e4m3 (128)', 128], ['FP32 scale', 4]] },
  // hypothetical MXFP4 index key (V4.1 has an mxfp4 indexer cache; vLLM allows it only on SM10x)
  idxFp4: { bytes: 68, parts: [['index key e2m1 (128, 2 per byte)', 64], ['4 × UE8M0 scale (per 32)', 4]] },
};

// ---- models (sourced from the HF configs; see sources.js) ----
export const MODELS = {
  dsv32: {
    label: 'DeepSeek-V3.2', layers: 61, heads: 128, idxHeads: 64, idxDim: 128, topk: 2048,
    kvLora: 512, rope: 64, qkNope: 128, vHead: 128, scaleFmt: 'pow2 FP32 (== UE8M0)',
  },
  glm5: {
    label: 'GLM-5', layers: 78, heads: 64, idxHeads: 32, idxDim: 128, topk: 2048,
    kvLora: 512, rope: 64, qkNope: 192, vHead: 256, scaleFmt: 'arbitrary FP32',
  },
};

const BW = HW.dramGBps * 1e9;
const PEAK = { bf16: HW.tc.bf16 * 1e12, fp8: HW.tc.fp8 * 1e12, fp4: HW.tc.fp4 * 1e12 };
const floor = (bytes, flops, dtype = 'fp8') => {
  const tm = bytes / BW, tc = flops / PEAK[dtype];
  return { tMem: tm, tMath: tc, t: Math.max(tm, tc), bound: tm >= tc ? 'memory' : 'math' };
};

/**
 * Ideal per-layer decode cost, one GPU.
 * @param {object} o { model:'dsv32'|'glm5', N, B, tp=1, nextN=1, idxFmt:'idx'|'idxFp4', l2Dedup=true }
 * Returns stages[] with bytes, flops, and the floor; plus totals.
 */
export function decodeLayer(o) {
  const m = MODELS[o.model || 'dsv32'];
  const { N, B } = o;
  const tp = o.tp ?? 1, nextN = o.nextN ?? 1;
  const T = B * nextN;                         // query tokens this step
  const H = m.heads / tp;                      // MLA heads on this GPU
  const K = Math.min(m.topk, N);               // selected tokens per query token
  const idxRow = FORMATS[o.idxFmt || 'idx'].bytes;
  const idxDtype = o.idxFmt === 'idxFp4' ? 'fp4' : 'fp8';
  const hpb = 16;                              // FlashInfer SM120 HPB (heads per CTA)
  const headBlocks = Math.ceil(H / hpb);
  const dQK = m.kvLora + m.rope, dV = m.kvLora;

  const stages = [];
  // 1) indexer logits: every query token scores all N keys of its sequence with idxHeads heads.
  //    Keys are read once per sequence per step (the DeepGEMM kernel batches next_n into atoms).
  {
    const bytes = B * N * idxRow + T * (m.idxHeads * m.idxDim + m.idxHeads * 4) + T * N * 4;
    const flops = T * N * m.idxHeads * m.idxDim * 2;
    stages.push({ id: 'indexer', label: 'Indexer logits', kernel: 'DeepGEMM(vLLM fork) sm120_fp8_paged_mqa_logits',
      bytes, flops, detail: { keyBytes: B * N * idxRow, logitWrite: T * N * 4 }, ...floor(bytes, flops, idxDtype) });
  }
  // 2) top-k over each logits row (radix select; reads the row once in the common path)
  {
    const bytes = T * N * 4 + T * K * 4;
    stages.push({ id: 'topk', label: 'Top-k select', kernel: 'vLLM persistent_topk', bytes, flops: 0, ...floor(bytes, 0) });
  }
  // 3) W_UK absorption (q_nope @ W_UK -> 512-d latent query): bf16 weights read once per step
  {
    const wBytes = H * m.qkNope * m.kvLora * 2;
    const flops = T * H * m.qkNope * m.kvLora * 2;
    stages.push({ id: 'absorb', label: 'q·W_UK absorb (bmm)', kernel: 'torch.bmm (bf16)', bytes: wBytes + T * H * (m.qkNope + m.kvLora) * 2, flops, ...floor(wBytes, flops, 'bf16') });
  }
  // 4) sparse MLA decode (MQA mode, d_qk 576 / d_v 512): gathers K latent rows per query token.
  {
    const uniq = T * K * FORMATS.mla.bytes;           // each query token's K rows (MTP rows may overlap; not deduped here)
    const l2 = uniq * headBlocks;                      // every 16-head CTA gathers the same rows
    const flops = T * H * K * (dQK + dV) * 2;
    const bytes = (o.l2Dedup === false ? l2 : uniq) + T * H * dQK * 2 + T * H * dV * 2;
    stages.push({ id: 'smla', label: 'Sparse MLA (QK, softmax, PV)', kernel: 'FlashInfer sparse_mla_sm120 dsv32_fp8', bytes, flops,
      detail: { uniqueGather: uniq, l2Gather: l2, headBlocks }, ...floor(bytes, flops, 'fp8') });
  }
  // 5) W_UV (latent output -> v_head per head)
  {
    const wBytes = H * m.kvLora * m.vHead * 2;
    const flops = T * H * m.kvLora * m.vHead * 2;
    stages.push({ id: 'unabsorb', label: 'o·W_UV (bmm)', kernel: 'torch.bmm (bf16)', bytes: wBytes, flops, ...floor(wBytes, flops, 'bf16') });
  }
  const tot = stages.reduce((a, s) => ({ bytes: a.bytes + s.bytes, flops: a.flops + s.flops, t: a.t + s.t }), { bytes: 0, flops: 0, t: 0 });
  return { model: m, N, B, tp, nextN, H, K, headBlocks, stages, total: tot, perStepAllLayers: tot.t * m.layers };
}

/**
 * Ideal prefill cost for one sequence of S tokens (causal), one layer, one GPU.
 * The indexer is O(S^2); sparse MLA is O(S * k).
 */
export function prefillLayer(o) {
  const m = MODELS[o.model || 'dsv32'];
  const S = o.S, tp = o.tp ?? 1, H = m.heads / tp;
  const pairs = (S * (S + 1)) / 2;
  const idxFlops = pairs * m.idxHeads * m.idxDim * 2;
  // sum over positions p of min(k, p+1)
  const k = m.topk;
  const sel = S <= k ? pairs : (k * (k + 1)) / 2 + (S - k) * k;
  const mlaFlops = sel * H * (m.kvLora + m.rope + m.kvLora) * 2;
  const idxDtype = o.idxFmt === 'idxFp4' ? 'fp4' : 'fp8';
  return {
    S, pairs, sel,
    indexer: { flops: idxFlops, t: idxFlops / PEAK[idxDtype], logitsBytesIfMaterialised: pairs * 4 },
    smla: { flops: mlaFlops, t: mlaFlops / PEAK.fp8 },
    // dense MLA for comparison (MQA mode over all causal pairs)
    denseMla: { flops: pairs * H * (m.kvLora + m.rope + m.kvLora) * 2 },
  };
}

/** FlashInfer dsv32_fp8 decode CTA shared-memory layout (bytes), parameterised for what-ifs. */
export function smemPlanDsv32({ HPB = 16, BI = 64, bufs = 2, nWarps = 8, dRope = 64, qNopeStride = 528, kvStride = 528, nVChunks = 4 } = {}) {
  const rows = [
    ['Q RoPE (bf16)', HPB * dRope * 2],
    ['Q NoPE fp8 + scales', HPB * qNopeStride],
    ['Q scales (fp32)', HPB * 4 * 4],
    [`KV NoPE+scales × ${bufs}`, bufs * BI * kvStride],
    [`KV RoPE × ${bufs}`, bufs * BI * dRope * 2],
    ['mbarriers (+pad)', 16 + 2 * 16],
    ['softmax reduce', 2 * nWarps * HPB * 4],
    ['W head scales', nVChunks * HPB * 4],
    ['W fp8 × 2', 2 * HPB * (BI + 16)],
    ['P (bf16, static)', HPB * BI * 2],
  ];
  const total = rows.reduce((a, r) => a + r[1], 0);
  return { rows, total, limit: (100 - 1) * 1024, fits: total <= (100 - 1) * 1024 };
}

/** Wave model for a grid of independent CTAs at 1 CTA/SM. */
export function waves(ctas, sms = HW.sms) {
  const w = ctas / sms;
  return { ctas, waves: Math.ceil(w), util: w / Math.ceil(w) };
}

/** FlashInfer's split heuristic (resolve_wave_cpb): pick chunks-per-block minimising the wave gap, ≤3 waves. */
export function resolveWaveCpb(tokens, headBlocks, chunks, sms = HW.sms) {
  let cpb = 1, best = 2;
  for (let c = 1; c <= chunks; c++) {
    const eff = Math.ceil(chunks / c), active = tokens * headBlocks * eff;
    const ceilW = Math.ceil(active / sms);
    if (ceilW > 3) continue;
    const gap = ceilW - active / sms;
    if (gap < best - 1e-6 || (gap < best + 1e-6 && c > cpb)) { best = gap; cpb = c; }
  }
  const splits = Math.ceil(chunks / cpb);
  return { cpb, splits, ctas: tokens * headBlocks * splits, ...waves(tokens * headBlocks * splits, sms) };
}

/** Register budget: warps × 32 × regs ≤ 65,536. */
export function regBudget(groups) {
  const used = groups.reduce((a, g) => a + g.warps * 32 * g.regs, 0);
  return { used, limit: HW.perSM.regs, fits: used <= HW.perSM.regs };
}

export const fmtBytes = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(2)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(1)} kB` : `${b} B`);
export const fmtTime = (s) => (s >= 1 ? `${s.toFixed(2)} s` : s >= 1e-3 ? `${(s * 1e3).toFixed(2)} ms` : s >= 1e-6 ? `${(s * 1e6).toFixed(2)} µs` : `${(s * 1e9).toFixed(0)} ns`);
export const fmtFlops = (f) => (f >= 1e12 ? `${(f / 1e12).toFixed(2)} TFLOP` : f >= 1e9 ? `${(f / 1e9).toFixed(2)} GFLOP` : f >= 1e6 ? `${(f / 1e6).toFixed(1)} MFLOP` : `${f.toFixed(0)} FLOP`);
