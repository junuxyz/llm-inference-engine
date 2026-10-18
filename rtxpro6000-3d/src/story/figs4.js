// Story figures: radix top-k, and the V4.1-on-sm_120 design lab (challenge).
import { figShell, seg, C, text, plateText, line, bar, rrect, fmtB, fmtT } from './kit.js';
import { radixTopK, syntheticScores } from '../model/lab.js';
import { lab41, MOVES41, decodeToken } from '../model/v41.js';

// ---------------------------------------------------------------------------------------------
// Choosing without sorting. MODEL: lab.radixTopK — the radix select persistent_topk runs.
// ---------------------------------------------------------------------------------------------
export function figTopk(el) {
  const f = figShell(el, {
    title: 'Choosing without sorting', sub: 'radix select of the top 512 of 32,768 index scores', aspect: 0.6,
    controls: `<div class="k">pass</div><div class="seg" data-k="p"><button data-v="0">1 · top 8 bits</button><button data-v="1">2 · next 8</button><button data-v="2">3</button></div>
      <button class="btn" data-role="new">New score row</button>`,
    caption: 'Top: one query\'s index scores over the cached context (recent tokens score high, plus a few far-back spikes); selected positions in aqua. Bottom: a 256-bin histogram of 8 bits of each score. Bins right of the boundary are taken whole; only the boundary bin is refined in the next pass.',
    assume: 'The score row is synthetic (illustrative shape, not model output). The algorithm is real and matches a full sort on this row. FP32 keys are made order-preserving by flipping sign bits.',
  });
  const { s } = f;
  const N = 32768, K = 512;
  const st = { p: 0, seed: 7 };
  let scores, res, sel;
  const rebuild = () => { scores = syntheticScores(N, st.seed); res = radixTopK(scores, K); sel = new Set(res.selected); };
  rebuild();
  function draw() {
    const c = C(), { ctx } = s;
    ctx.clearRect(0, 0, s.w, s.h);
    const L = 20, R = 660, T = 18, H = 110, cols = 320, per = N / cols;
    let max = 0; for (const v of scores) max = Math.max(max, v);
    for (let i = 0; i < cols; i++) {
      let m = 0, any = false;
      for (let j = i * per; j < (i + 1) * per; j++) { m = Math.max(m, scores[j]); if (sel.has(j)) any = true; }
      const h = (m / max) * H;
      rrect(ctx, L + i * 2, T + H - h, 1.6, h, 0, any ? c.sel : 'rgba(255,255,255,0.22)');
    }
    text(ctx, 'oldest cached position', L, T + H + 12, { size: 10.5 });
    text(ctx, 'newest →', R, T + H + 12, { align: 'right', size: 10.5 });
    const p = res.passes[Math.min(st.p, res.passes.length - 1)];
    const hy0 = 170, hh = 150, hx = L, hw = R - L;
    const nz = p.hist.map((v, i) => [i, v]).filter(([, v]) => v > 0);
    const lo = Math.max(0, nz[0][0] - 2), hi = Math.min(255, nz[nz.length - 1][0] + 2);
    const bwid = hw / (hi - lo + 1), hmax = Math.max(...p.hist);
    for (let b = lo; b <= hi; b++) {
      const v = p.hist[b]; if (!v) continue;
      const h = (Math.log10(v + 1) / Math.log10(hmax + 1)) * hh;
      bar(ctx, hx + (b - lo) * bwid + 1, hy0 + hh - h, Math.max(1, bwid - 2), h, b > p.bin ? c.sel : b === p.bin ? c.hot : 'rgba(255,255,255,0.25)', 'up');
    }
    line(ctx, [[hx, hy0 + hh], [hx + hw, hy0 + hh]], c.grid, 1);
    const bx = hx + (p.bin - lo + 0.5) * bwid;
    plateText(ctx, `boundary bin ${p.bin}: ${p.hist[p.bin].toLocaleString()} candidates`, Math.min(Math.max(bx, 150), R - 150), hy0 - 10, { align: 'center', size: 11.5, color: c.fg });
    text(ctx, 'histogram of 8 key bits (log count)', hx, hy0 + hh + 14, { size: 10.5 });
    const already = res.passes.slice(0, st.p + 1).reduce((a, q) => a + q.above, 0);
    f.readout.innerHTML = `Pass ${st.p + 1} of ${res.passes.length}: <b>${p.cand.toLocaleString()}</b> candidates scanned; <b>${p.above.toLocaleString()}</b> taken from bins above the boundary (so far ${already.toLocaleString()} of ${K}). Each pass is one read of the candidates — never a sort.`;
    el.querySelectorAll('.seg[data-k=p] button').forEach((b) => { b.disabled = +b.dataset.v >= res.passes.length; b.style.opacity = b.disabled ? 0.35 : 1; });
  }
  s.draw = draw;
  el.querySelector('[data-role=new]').onclick = () => { st.seed = (st.seed * 7 + 3) % 1000; rebuild(); draw(); };
  seg(el, 'p', 0, (v) => { st.p = Math.min(+v, res.passes.length - 1); draw(); });
}

// ---------------------------------------------------------------------------------------------
// Design lab. MODEL: v41.lab41 — byte floors per decode step, starting from what ships on sm_120.
// ---------------------------------------------------------------------------------------------
export function figLab(el) {
  const f = figShell(el, {
    title: 'Design lab: claim V4.1 back on sm_120', sub: 'one decode step, all 40 layers · N = 1,048,576', aspect: 0.48,
    controls: `<div class="chips">${MOVES41.map((m) => `<button class="chip" data-kind="${m.kind === 'integration' ? 'kernel' : 'format'}" data-id="${m.id}" title="${m.why}">${m.label}</button>`).join('')}</div>
      <div style="flex-basis:100%"></div><div class="k">Batch B</div><div class="seg" data-k="B"><button data-v="1">1</button><button data-v="8">8</button></div>
      <button class="btn" data-role="reset">Reset</button>`,
    caption: '<b>Challenge:</b> start from what vLLM serves on this card today and reach the floor V4.1 was designed for — then go below it. Moves with an aqua dot wire up SM120 kernels that already exist (FlashInfer, the DeepGEMM fork); moves with an amber dot are new kernel work. Hover a move to see what it changes.',
    assume: 'Ideal byte floors (cache traffic only; weights, MoE and launch gaps excluded). Every move is a hypothesis until measured; integration moves also need numerics validation on SM120 (the DeepGEMM port notes its SM120 numerics were not validated).',
  });
  const { s } = f;
  const st = { moves: {}, B: 1 };
  function draw() {
    const c = C(), { ctx } = s;
    const base = lab41({ N: 1048576, B: st.B }), now = lab41({ N: 1048576, B: st.B, moves: st.moves });
    const goal = decodeToken({ N: 1048576, fmt: 'design' }).floor * st.B;
    ctx.clearRect(0, 0, s.w, s.h);
    const cols = { idx: c.idx, logits: c.sel, attn: c.att };
    const max = Math.max(...base.stages.map((x) => x.t));
    const L = 130, R = 560, y0 = 16, bh = 22, gap = 16;
    base.stages.forEach((b, i) => {
      const n = now.stages[i], y = y0 + i * (bh + gap);
      text(ctx, b.label, L - 10, y + bh / 2, { align: 'right', size: 12, color: c.fg2 });
      rrect(ctx, L, y, (b.t / max) * (R - L), bh, 4, 'rgba(255,255,255,0.06)');
      bar(ctx, L, y, Math.max(2, (n.t / max) * (R - L)), bh, cols[b.id]);
      text(ctx, fmtT(n.t), L + Math.max(2, (n.t / max) * (R - L)) + 8, y + bh / 2, { size: 12, weight: 600, color: c.fg });
    });
    const ty = y0 + 3 * (bh + gap) + 6, TX = (v) => L + Math.min(1, v / base.total) * (R - L);
    rrect(ctx, L, ty, R - L, 14, 7, 'rgba(255,255,255,0.06)');
    bar(ctx, L, ty, TX(now.total) - L, 14, now.total <= goal * 1.0001 ? c.good : c.fg2);
    line(ctx, [[TX(goal), ty - 6], [TX(goal), ty + 20]], c.hot, 2);
    plateText(ctx, `as designed: ${fmtT(goal)}`, TX(goal), ty + 32, { align: 'center', size: 11, color: c.fg });
    text(ctx, 'step total', L - 10, ty + 7, { align: 'right', size: 12, weight: 700, color: c.fg });
    text(ctx, fmtT(now.total), R + 10, ty + 7, { size: 14, weight: 700, color: c.fg });
    text(ctx, `KV per cached token: ${now.kv.toLocaleString()} B · L2→SM gather traffic: ${fmtB(now.l2)} (${now.hb} CTA${now.hb > 1 ? 's' : ''} per token)`, L, ty + 58, { size: 11.5, color: c.muted });
    const used = Object.keys(st.moves).filter((k) => st.moves[k]);
    let msg = `Step floor <b>${fmtT(now.total)}</b> (shipped ${fmtT(base.total)}, ${(base.total / now.total).toFixed(1)}× faster). `;
    if (now.total <= goal * 1.0001 && now.total > goal * 0.999) msg += '<span class="goal-ok">At the design floor.</span> Every byte is now the model\'s own — next, beat it with a new kernel.';
    else if (now.total < goal) msg += '<span class="goal-ok">Below the design floor</span> — by deleting traffic the deployment never needed.';
    else if (used.length) msg += 'Keep going: which stage is still above its design size?';
    f.readout.innerHTML = msg;
  }
  s.draw = draw;
  el.querySelectorAll('.chip').forEach((ch) => ch.addEventListener('click', () => { st.moves[ch.dataset.id] = !st.moves[ch.dataset.id]; ch.classList.toggle('on', !!st.moves[ch.dataset.id]); draw(); }));
  el.querySelector('[data-role=reset]').onclick = () => { st.moves = {}; el.querySelectorAll('.chip').forEach((ch) => ch.classList.remove('on')); draw(); };
  seg(el, 'B', 1, (v) => { st.B = +v; draw(); });
}
