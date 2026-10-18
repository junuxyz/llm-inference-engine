// Story figures specific to DeepSeek-V4.1: per-layer ledger, hierarchical indexer, CED prefill.
import { figShell, seg, C, text, plateText, line, bar, rrect, hover, linScale, fmtB, fmtN, clamp } from './kit.js';
import { LAYERS, decodeToken, prefill, V41 } from '../model/v41.js';
import { syntheticScores, radixTopK } from '../model/lab.js';

const MODE_COL = (c) => ({ full: c.idx, reindex: '#e8925f', reuse: c.att, swa: c.neu });

// ---------------------------------------------------------------------------------------------
// Where 40 layers spend a token's bytes. MODEL: v41.decodeToken per-layer rows.
// ---------------------------------------------------------------------------------------------
export function figStackLedger(el) {
  const f = figShell(el, {
    title: 'Forty layers, one token', sub: 'bytes each layer moves for one decode token', aspect: 0.52,
    controls: `<div class="k">records</div><div class="seg" data-k="r"><button data-v="design">as designed</button><button data-v="shipped">sm_120 today</button></div>
      <label><span class="k">Context N</span><input type="range" min="0" max="3" step="1" value="3"><output></output></label>`,
    caption: 'One bar per layer, coloured by mode: <b>Full</b>, <b>Reindex</b>, <b>Reuse</b>, SWA-only. Each bar stacks the index scan (solid) over the attention gather (lighter). Hover a bar. Then switch to "sm_120 today" and watch layers 24, 28, 32 and 36.',
    assume: 'Ideal byte counts per layer: index-key scan + logits round trip + attention gather (128 window rows + up to 512 compressed rows). One sequence; weights excluded.',
  });
  const { s } = f;
  const Ns = [16384, 131072, 262144, 1048576];
  const sl = el.querySelector('input'), out = el.querySelector('output');
  const st = { r: 'design', hov: null };
  const L = 56, R = 668, T = 22, Bt = s.h - 34;
  function draw() {
    const c = C(), { ctx } = s, N = Ns[+sl.value], col = MODE_COL(c);
    out.textContent = fmtN(N);
    const d = decodeToken({ N, fmt: st.r }), dMax = decodeToken({ N, fmt: 'shipped' });
    const max = Math.max(...dMax.rows.map((r) => r.bytes));
    const Y = linScale(0, max, Bt, T), bw = (R - L) / 40;
    ctx.clearRect(0, 0, s.w, s.h);
    for (const fr of [0.25, 0.5, 0.75, 1]) { line(ctx, [[L, Y(max * fr)], [R, Y(max * fr)]], c.grid2, 1); text(ctx, fmtB(max * fr), L - 6, Y(max * fr), { align: 'right', size: 10 }); }
    d.rows.forEach((r, i) => {
      const x = L + i * bw + 1.5, w = bw - 3, scan = r.idxBytes + r.logitBytes;
      const ha = Bt - Y(r.attnBytes), hs = Bt - Y(scan);
      rrect(ctx, x, Bt - ha, w, ha, 2, col[r.mode] + '88');
      if (hs > 0.5) bar(ctx, x, Bt - ha - hs, w, hs, col[r.mode], 'up');
      if (st.hov === i) rrect(ctx, x - 1, T, w + 2, Bt - T, 3, null, 'rgba(255,255,255,0.5)');
    });
    for (const i of [0, 2, 8, 14, 20, 24, 28, 32, 36, 39]) text(ctx, `${i}`, L + i * bw + bw / 2, Bt + 12, { align: 'center', size: 10 });
    line(ctx, [[L + 20 * bw, T - 6], [L + 20 * bw, Bt + 4]], c.muted, 1, [3, 3]);
    text(ctx, 'encoder', L + 10 * bw, T - 8, { align: 'center', size: 11 }); text(ctx, 'decoder', L + 30 * bw, T - 8, { align: 'center', size: 11 });
    if (st.hov != null) {
      const r = d.rows[st.hov];
      plateText(ctx, `L${r.l} ${r.mode}: scan ${fmtB(r.idxBytes + r.logitBytes)} (${r.scanned.toLocaleString()} pos.) + gather ${fmtB(r.attnBytes)}`, clamp(L + st.hov * bw, L, R - 330), T + 10, { size: 11.5, color: c.fg });
    }
    const re = d.rows.filter((r) => r.mode === 'reindex').reduce((a, r) => a + r.bytes, 0);
    f.readout.innerHTML = `Token total <b>${fmtB(d.bytes)}</b> ≈ <b>${(d.floor * 1e6).toFixed(0)} µs</b> at 1,792 GB/s. The four Reindex layers carry <b>${Math.round((100 * re) / d.bytes)}%</b> of it${st.r === 'shipped' ? ' — on sm_120 today they scan the whole context.' : '; they only search the 16,384-position pool.'}`;
  }
  s.draw = draw;
  sl.oninput = draw;
  hover(s, (x) => { st.hov = x == null || x < L || x > R ? null : Math.min(39, Math.floor((x - L) / ((R - L) / 40))); draw(); });
  seg(el, 'r', 'design', (v) => { st.r = v; draw(); });
}

// ---------------------------------------------------------------------------------------------
// Hierarchical sparse indexer. MODEL: the reference select_candidate_blocks — block score = max of
// its positions, the newest (partial) block pinned, top blocks kept; a Reindex layer then picks its
// own top-k inside the pool. Drawn small: 4,096 positions, 32 blocks of 8 (pool 256, 16× fewer),
// top-32. The real model pools 2,048 blocks × 8 = 16,384 of up to 1,048,576 positions (64× fewer), top-512.
// ---------------------------------------------------------------------------------------------
export function figHier(el) {
  const f = figShell(el, {
    title: 'Search a pool, not the context', sub: 'layer 20 builds the pool; layers 24/28/32/36 search inside it', aspect: 0.6,
    controls: `<div class="k">show</div><div class="seg" data-k="v"><button data-v="l20">layer 20 picks blocks</button><button data-v="re">a Reindex layer scores</button></div>
      <label><span class="k">Correlation</span><input type="range" min="0" max="1" step="0.05" value="0.7"><output></output></label>`,
    caption: 'Top row: layer 20\'s scores; the green blocks are the pool (best block-max, newest block always kept). Bottom row: a later layer\'s own scores — it may only pick inside the pool. Lower the correlation between the two layers\' scores and count the picks the pool would have hidden.',
    assume: 'Scores are synthetic (illustrative), and the second layer\'s scores are a mix of layer 20\'s and independent noise set by "correlation". The selection rule is the reference implementation\'s. Drawn at 4,096 positions with a 256-position pool; the real pool is 16,384 positions.',
  });
  const { s } = f;
  const N = 4096, BS = 8, NB = 32, K = 32;
  const corr = el.querySelector('input'), out = el.querySelector('output');
  const st = { v: 'l20' };
  const a = syntheticScores(N, 11), noise = syntheticScores(N, 97);
  function model() {
    const cr = +corr.value;
    const b = a.map((x, i) => cr * x + (1 - cr) * noise[(i * 7919) % N]);
    const blocks = Array.from({ length: N / BS }, (_, j) => Math.max(...a.slice(j * BS, j * BS + BS)));
    blocks[blocks.length - 1] = Infinity;                              // newest (partial) block pinned
    const topBlocks = new Set(blocks.map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]).slice(0, NB).map((x) => x[1]));
    const inPool = (i) => topBlocks.has(Math.floor(i / BS));
    const bPool = b.map((x, i) => (inPool(i) ? x : -Infinity));
    const pick = new Set(radixTopK(Float32Array.from(bPool.map((x) => (x === -Infinity ? -1e30 : x))), K).selected);
    const ideal = new Set(radixTopK(Float32Array.from(b), K).selected);
    const kept = [...ideal].filter((i) => pick.has(i)).length;
    return { b, topBlocks, inPool, pick, ideal, recall: kept / K };
  }
  function draw() {
    const c = C(), { ctx } = s, m = model();
    out.textContent = (+corr.value).toFixed(2);
    ctx.clearRect(0, 0, s.w, s.h);
    const L = 20, R = 660, cols = 512, per = N / cols, colW = (R - L) / cols;
    const row = (vals, y, H, hiFn) => {
      let mx = 0; for (const v of vals) mx = Math.max(mx, v);
      for (let i = 0; i < cols; i++) {
        let v = 0, pool = false, hit = false;
        for (let j = i * per; j < (i + 1) * per; j++) { v = Math.max(v, vals[j]); if (m.inPool(j)) pool = true; if (hiFn(j)) hit = true; }
        if (pool) rrect(ctx, L + i * colW, y - H - 4, colW, H + 8, 0, 'rgba(25,158,112,0.16)');
        rrect(ctx, L + i * colW, y - (v / mx) * H, Math.max(0.8, colW - 0.2), (v / mx) * H, 0, hit ? c.sel : 'rgba(255,255,255,0.28)');
      }
    };
    text(ctx, `layer 20 · scores all ${N.toLocaleString()} positions → keeps ${NB} blocks × ${BS} = ${NB * BS} (shaded)`, L, 16, { size: 12, weight: 600, color: c.fg });
    row(a, 130, 100, (j) => st.v === 'l20' && m.inPool(j));
    text(ctx, `a Reindex layer · scores only the ${NB * BS} pooled positions → its own top-${K}`, L, 170, { size: 12, weight: 600, color: c.fg });
    row(m.b, 290, 100, (j) => (st.v === 're' ? m.pick.has(j) : false));
    if (st.v === 're') {
      const missed = [...m.ideal].filter((i) => !m.pick.has(i));
      for (const i of missed) rrect(ctx, L + Math.floor(i / per) * colW - 1, 296, 3, 8, 1, c.bad);
      text(ctx, 'red ticks: picks a full scan would have made outside the pool', L, 318, { size: 11, color: c.muted });
    }
    f.readout.innerHTML = st.v === 'l20'
      ? `Scoring cost for later layers: <b>${NB * BS}</b> positions instead of ${N.toLocaleString()} (<b>${(N / (NB * BS)).toFixed(0)}×</b> fewer). At the real scale: 16,384 instead of the whole context — 64× fewer at 1M tokens.`
      : `The Reindex layer recovers <b>${Math.round(m.recall * 100)}%</b> of the top-${K} a full scan would pick. V4.1 trains its deeper indexers <i>inside</i> this restriction (report §2.3.2), so in the real model the pool is part of the function, not an approximation of it.`;
  }
  s.draw = draw;
  corr.oninput = draw;
  seg(el, 'v', 'l20', (v) => { st.v = v; draw(); });
}

// ---------------------------------------------------------------------------------------------
// CED prefill. MODEL: v41.prefill — encoder layers process all S tokens; with CED the decoder
// processes only the replayed last 128 tokens (SWA bounded replay) plus layer 20's KV projection.
// ---------------------------------------------------------------------------------------------
export function figCED(el) {
  const f = figShell(el, {
    title: 'Prefill half the model', sub: 'causal encoder–decoder (CED) + SWA bounded replay', aspect: 0.46,
    controls: '<label><span class="k">Prompt S</span><input type="range" min="0" max="5" step="1" value="3"><output></output></label><div class="seg" data-k="c"><button data-v="1">with CED</button><button data-v="0">without</button></div>',
    caption: 'Each row of cells is a layer, each column a slice of the prompt; lit cells are work prefill must do. Without CED every layer processes every token. With CED the decoder only needs its last 128 tokens replayed, because its global KV comes from the encoder\'s output.',
    assume: 'Attention + indexer FLOPs only (MoE excluded: CED also skips decoder MoE work, which is where most of the "8B vs 16B active" saving comes from). Attention per query approximated at full window/top-k; ideal counts, not measured.',
  });
  const { s } = f;
  const Ss = [4096, 16384, 65536, 262144, 524288, 1048576];
  const sl = el.querySelector('input'), out = el.querySelector('output');
  const st = { c: 1 };
  function draw() {
    const c = C(), { ctx } = s, S = Ss[+sl.value];
    out.textContent = fmtN(S);
    const on = prefill({ S, ced: true }), off = prefill({ S, ced: false }), p = st.c ? on : off;
    ctx.clearRect(0, 0, s.w, s.h);
    const L = 64, R = 520, T = 14, cellH = 5.2, cols = 40, cw = (R - L) / cols;
    for (let l = 0; l < 40; l++) {
      const y = T + (39 - l) * cellH, dec = l >= 20, Lr = LAYERS[l];
      for (let j = 0; j < cols; j++) {
        const lit = !st.c || !dec || j === cols - 1;
        rrect(ctx, L + j * cw + 0.4, y + 0.4, cw - 0.8, cellH - 0.8, 1, lit ? (Lr.mode === 'full' || Lr.mode === 'reindex' ? c.idx : c.att) : 'rgba(255,255,255,0.05)');
      }
    }
    text(ctx, 'decoder', L - 8, T + 10 * cellH, { align: 'right', size: 11 }); text(ctx, 'encoder', L - 8, T + 30 * cellH, { align: 'right', size: 11 });
    text(ctx, `prompt → (${fmtN(S)} tokens; last column = last 128)`, L, T + 40 * cellH + 12, { size: 10.5 });
    const bx = 560, maxT = off.total;
    [['without CED', off.total, c.neu], ['with CED', on.total, c.sel]].forEach(([n, v, col], i) => {
      const h = (v / maxT) * 150;
      bar(ctx, bx + i * 50, T + 170 - h, 34, h, col, 'up');
      text(ctx, n.split(' ')[0], bx + i * 50 + 17, T + 184, { align: 'center', size: 10.5 });
    });
    text(ctx, 'attention + indexer FLOPs', bx - 6, T + 4, { size: 10.5 });
    f.readout.innerHTML = `Prompt of ${S.toLocaleString()} tokens: <b>${(p.total / 1e15).toFixed(2)} PFLOP</b> of attention + indexer work ${st.c ? 'with' : 'without'} CED; CED keeps <b>${Math.round((100 * on.total) / off.total)}%</b> of it. On this card at the FP8 dense peak that is ${((p.total / 1007.6e12)).toFixed(2)} s of tensor-core time per sequence (ideal).`;
  }
  s.draw = draw;
  sl.oninput = draw;
  seg(el, 'c', 1, (v) => { st.c = +v; draw(); });
}
void V41;
