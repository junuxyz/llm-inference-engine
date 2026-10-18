// Story figures: reuse through L2, the pipeline inside one SM, waves on 188 SMs (DeepSeek-V4.1).
import { figShell, seg, C, text, plateText, line, bar, rrect, animate, fmtB, linScale } from './kit.js';
import { HW } from '../model/hw.js';
import { reuse } from '../model/lab.js';
import { v41Pipeline, dramBytesPerClk, listMakespan, decodeGridWork } from '../model/sched.js';
import { resolveWaveCpb } from '../model/dsa.js';
import { smemPlans } from '../model/v41.js';
import { smSlots } from '../assemblies/die.js';

// ---------------------------------------------------------------------------------------------
// Reuse. MODEL: lab.reuse with V4.1 defaults — 640 rows per token-layer, 64 heads in 16-head CTAs.
// ---------------------------------------------------------------------------------------------
export function figReuse(el) {
  const f = figShell(el, {
    title: 'One row, read four times', sub: 'a token\'s 640 selected rows: GDDR7 → L2 → attention CTAs', aspect: 0.56,
    controls: `<div class="k">heads / CTA</div><div class="seg" data-k="h"><button data-v="16">16 (shipped)</button><button data-v="32">32</button><button data-v="64">64</button></div>
      <label><span class="k">Batch B</span><input type="range" min="0" max="11" step="1" value="0"><output></output></label>`,
    caption: 'V4.1 has 64 query heads; each attention CTA serves 16, so 4 CTAs gather the same 640 rows for every token. Grow the batch until one layer\'s rows no longer fit in L2, then give each CTA more heads.',
    assume: 'Native V4.1 records (128 × 528 B + 512 × 288 B per token-layer). Simplified: these rows get 50% of the 128 MiB L2 (an assumption — weights and index scans stream through too); overflow re-fetched by later head blocks; no LRU detail. One layer.',
  });
  const { s } = f;
  const Bs = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
  const sl = el.querySelector('input'), out = el.querySelector('output');
  const st = { h: 16, t: 0 };
  function draw() {
    const c = C(), { ctx } = s, B = Bs[+sl.value];
    out.textContent = B;
    const r = reuse({ B, hpb: st.h });
    ctx.clearRect(0, 0, s.w, s.h);
    rrect(ctx, 16, 70, 120, 180, 10, '#20262b'); text(ctx, 'GDDR7', 76, 92, { align: 'center', weight: 700, size: 13, color: c.fg });
    text(ctx, 'rows read', 76, 210, { align: 'center', size: 11 }); text(ctx, fmtB(r.dram), 76, 228, { align: 'center', size: 15, weight: 700, color: c.fg });
    for (let i = 0; i < 9; i++) for (let j = 0; j < 4; j++) rrect(ctx, 34 + j * 22, 108 + i * 10, 18, 6, 2, (i * 4 + j) % 5 === 0 ? c.att : 'rgba(57,135,229,0.25)');
    rrect(ctx, 220, 70, 160, 180, 12, 'rgba(216,162,74,0.08)', 'rgba(216,162,74,0.45)');
    text(ctx, 'L2 · 128 MiB', 300, 92, { align: 'center', weight: 700, size: 13, color: c.fg });
    const fill = Math.min(1, r.unique / (HW.l2MiB * 1048576 * 0.5));
    rrect(ctx, 240, 112, 120, 14, 7, 'rgba(255,255,255,0.08)');
    bar(ctx, 240, 112, 120 * fill, 14, r.fit < 1 ? c.bad : c.att);
    text(ctx, `working set ${fmtB(r.unique)}`, 300, 142, { align: 'center', size: 11.5, color: c.fg2 });
    text(ctx, r.fit < 1 ? `overflows its share (${Math.round(r.fit * 100)}% fits)` : 'fits in its share', 300, 160, { align: 'center', size: 11.5, color: r.fit < 1 ? '#f08a8a' : c.muted });
    const n = r.hb, ch = Math.min(30, 200 / n), gap = 6, y0 = 160 - (n * (ch + gap)) / 2;
    for (let i = 0; i < n; i++) {
      const y = y0 + i * (ch + gap);
      rrect(ctx, 480, y, 128, ch, 6, '#1f3b5e');
      text(ctx, `CTA ${i} · heads ${i * st.h}–${i * st.h + st.h - 1}`, 544, y + ch / 2, { align: 'center', size: 11, color: c.fg });
      const u = (st.t * 0.8 + i * 0.17) % 1;
      line(ctx, [[380, 160], [480, y + ch / 2]], 'rgba(57,135,229,0.35)', 1.5);
      rrect(ctx, 380 + u * 100 - 4, 160 + u * (y + ch / 2 - 160) - 3, 8, 6, 2, c.att);
    }
    const u = (st.t * 0.8) % 1;
    line(ctx, [[136, 160], [220, 160]], 'rgba(57,135,229,0.5)', 2 + (4 * (r.amplification - 1)) / 3);
    rrect(ctx, 136 + u * 84 - 4, 157, 8, 6, 2, c.att);
    text(ctx, 'L2 → SMs', 430, 252, { align: 'center', size: 11 }); text(ctx, fmtB(r.l2ToSM), 430, 270, { align: 'center', size: 15, weight: 700, color: c.fg });
    f.readout.innerHTML = `B = ${B}: DRAM reads <b>${fmtB(r.dram)}</b> (${r.amplification.toFixed(2)}× the unique rows), L2 hands the SMs <b>${fmtB(r.l2ToSM)}</b> (${r.hb}×) for one layer. ${st.h < 64 ? 'More heads per CTA cut the L2 traffic.' : 'One gather per token: the 64 heads share the row in shared memory instead.'}`;
  }
  s.draw = draw;
  sl.oninput = draw;
  seg(el, 'h', 16, (v) => { st.h = +v; draw(); });
  animate(el, (_, dt) => { st.t += dt; draw(); });
  draw();
}

// ---------------------------------------------------------------------------------------------
// The pipeline in one SM. MODEL: sched.v41Pipeline (verified) + v41.smemPlans (FlashInfer layouts).
// ---------------------------------------------------------------------------------------------
export function figPipeline(el) {
  const f = figShell(el, {
    title: 'Three roles, two rings', sub: 'one V4.1 decode CTA: 16 heads × one layer\'s 640 rows', aspect: 0.5,
    controls: `<div class="k">kernel</div><div class="seg" data-k="k"><button data-v="native">native V4.1 (FP4 + convert)</button><button data-v="shipped">shipped (584-B records)</button></div>
      <div class="k">rows from</div><div class="seg" data-k="src"><button data-v="dram">GDDR7, all SMs busy</button><button data-v="l2">L2 (assumed 32 B/clk)</button></div>`,
    caption: 'Native: a gather warpgroup lands raw rows in a two-slot ring, a convert warpgroup turns FP4 into FP8 in a second ring, one math warpgroup computes. Shipped: one IO warp feeds eight math warps with bigger rows. Compare total time and the shared-memory bar.',
    assume: 'Ideal schedule from published peaks: gather at 3.64 B/clk/SM (1,792 GB/s ÷ 188 ÷ 2.617 GHz) or an assumed L2 rate (unpublished); MMA at the per-SM FP8 peak; conversion cost set to 0 here (unpublished — the SM view lets you add it); softmax and barriers not modelled.',
  });
  const { s } = f;
  const st = { k: 'native', src: 'dram', t: 0 };
  let sched;
  const COL = () => { const c = C(); return { gather: c.att, convert: c.sel, math: c.idx }; };
  const rebuild = () => { sched = v41Pipeline({ kind: st.k, srcBytesPerClk: st.src === 'dram' ? dramBytesPerClk(188) : 32 }); st.t = 0; };
  function draw() {
    const c = C(), { ctx } = s, col = COL();
    ctx.clearRect(0, 0, s.w, s.h);
    const L = 104, R = 664, X = linScale(0, sched.total, L, R);
    const lanes = st.k === 'native' ? [['gather WG', 'gather'], ['convert WG', 'convert'], ['math WG', 'math']] : [['IO warp', 'gather'], ['8 math warps', 'math']];
    lanes.forEach(([name, row], i) => {
      const y = 22 + i * 40;
      text(ctx, name, L - 10, y + 15, { align: 'right', size: 12, color: c.fg2 });
      rrect(ctx, L, y, R - L, 30, 6, 'rgba(255,255,255,0.04)');
      for (const it of sched.items.filter((x) => x.row === row)) {
        ctx.globalAlpha = it.t1 <= st.t ? 1 : 0.32;
        rrect(ctx, X(it.t0), y + 4, Math.max(1.5, X(it.t1) - X(it.t0) - 1.5), 22, 3, col[row]);
        ctx.globalAlpha = 1;
      }
    });
    const ly = 22 + lanes.length * 40;
    line(ctx, [[X(Math.min(st.t, sched.total)), 16], [X(Math.min(st.t, sched.total)), ly - 6]], '#fff', 1.5);
    text(ctx, `${Math.round(sched.total).toLocaleString()} cycles = ${(sched.total / (HW.boostGHz * 1e3)).toFixed(1)} µs · ${fmtB(sched.bytes)} gathered`, R, ly + 4, { align: 'right', size: 11 });
    const plan = smemPlans()[st.k === 'native' ? 'mixed' : 'dsv4'], max = 130000, by = ly + 26, bw = R - L;
    text(ctx, 'shared memory', L - 10, by + 9, { align: 'right', size: 12, color: c.fg2 });
    rrect(ctx, L, by, bw, 18, 5, 'rgba(255,255,255,0.05)');
    let x = L;
    plan.rows.forEach(([name, bytes]) => { const w = (bytes / max) * bw; rrect(ctx, x, by, Math.max(0, w - 2), 18, 3, name.startsWith('raw') ? c.sel : name.startsWith('KV') ? c.att : '#5a646d'); x += w; });
    const lim = L + (101376 / max) * bw;
    line(ctx, [[lim, by - 6], [lim, by + 24]], c.fg, 2);
    plateText(ctx, '99 KiB per CTA', lim, by + 36, { align: 'center', size: 11, color: c.fg });
    text(ctx, `${(plan.total / 1024).toFixed(1)} KiB · ${plan.threads} threads`, Math.min(x + 8, R - 150), by + 9, { size: 12, weight: 700, color: c.fg });
    f.readout.innerHTML = `${st.k === 'native' ? 'Native' : 'Shipped'}: <b>${fmtB(sched.bytes)}</b> per CTA-layer, <b>${(sched.total / (HW.boostGHz * 1e3)).toFixed(1)} µs</b>, Tensor Cores busy <b>${Math.round(sched.tcUtil * 100)}%</b>. ${st.src === 'dram' ? 'From GDDR7 the gather lane sets the pace in both — fewer bytes per row is the win.' : 'From L2 the bytes stop dominating — now the math (and the conversion you did not pay for here) decide.'}`;
  }
  s.draw = () => draw();
  seg(el, 'k', 'native', (v) => { st.k = v; rebuild(); draw(); });
  seg(el, 'src', 'dram', (v) => { st.src = v; rebuild(); draw(); });
  animate(el, (_, dt) => { st.t += (dt * sched.total) / 6; if (st.t > sched.total * 1.15) st.t = 0; draw(); });
}

// ---------------------------------------------------------------------------------------------
// Waves. MODEL: listMakespan on the attention grid (tokens × 4 head blocks × splits of 10 chunks).
// ---------------------------------------------------------------------------------------------
export function figWaves(el) {
  const f = figShell(el, {
    title: '188 is not a power of two', sub: 'a V4.1 attention grid landing on every SM', aspect: 0.58,
    controls: `<div class="k">Batch B</div><div class="seg" data-k="B"><button data-v="1">1</button><button data-v="8">8</button><button data-v="32">32</button><button data-v="64">64</button></div>
      <div class="k">splits</div><div class="seg" data-k="m"><button data-v="fallback">fallback heuristic</button><button data-v="balanced">balanced</button></div>`,
    caption: 'Each tile is an SM (4 dark tiles: fused off). Colour = which split of a token\'s 640 candidates the CTA works on; the fill grows with progress. Watch for SMs that go dark while others still work.',
    assume: 'V4.1 at TP 1: 64 heads → 4 head blocks; 640 candidates = 10 chunks of 64 (V4-record kernel). Equal cost per chunk is an assumption, and extra splits\' merge cost is not counted. Greedy list scheduling in launch order.',
  });
  const { s } = f;
  const slots = smSlots();
  const st = { B: 32, m: 'fallback', t: 0 };
  let run;
  const best = (B) => { let b = null; for (let cpb = 1; cpb <= 10; cpb++) { const r = listMakespan(decodeGridWork(B, 4, 10, cpb).work); if (!b || r.makespan < b.r.makespan) b = { cpb, r }; } return b.cpb; };
  const rebuild = () => {
    const cpb = st.m === 'fallback' ? resolveWaveCpb(st.B, 4, 10).cpb : best(st.B);
    const g = decodeGridWork(st.B, 4, 10, cpb), r = listMakespan(g.work);
    const per = g.work.length / g.splits;
    run = { ...r, cpb, splits: g.splits, sizes: g.work.filter((_, i) => i % per === 0), split: (i) => Math.floor(i / per) };
    st.t = 0;
  };
  function draw() {
    const c = C(), { ctx } = s, SPLIT = [c.att, c.idx, c.sel, '#c9a227', '#b06bd8', '#7d8a94', '#e0e0e0', '#5fd38a', '#f08a8a', '#8fd0ff'];
    ctx.clearRect(0, 0, s.w, s.h);
    const tw = 37, th = 15, gx = 40, gy = 10;
    let k = 0;
    slots.forEach((sl, i) => {
      const x = gx + (i % 16) * (tw + 3), y = gy + Math.floor(i / 16) * (th + 4);
      rrect(ctx, x, y, tw, th, 3, sl.enabled ? '#232a30' : '#121517');
      if (!sl.enabled) return;
      const p = run.placed.find((q) => q.sm === k && q.t0 <= st.t && st.t < q.t1);
      if (p) rrect(ctx, x, y, (tw * (st.t - p.t0)) / (p.t1 - p.t0), th, 3, SPLIT[run.split(p.cta) % SPLIT.length]);
      k++;
    });
    for (let g = 0; g < 12; g++) text(ctx, `GPC ${g}`, gx - 6, gy + g * (th + 4) + th / 2, { align: 'right', size: 9.5 });
    const L = 40, R = 670, T = 248, Bt = s.h - 20, X = linScale(0, run.makespan, L, R), Y = linScale(0, 188, Bt, T);
    rrect(ctx, L, T, R - L, Bt - T, 4, 'rgba(255,255,255,0.03)');
    const pts = [];
    for (let i = 0; i <= 200; i++) { const tt = (run.makespan * i) / 200; pts.push([X(tt), Y(run.placed.filter((p) => p.t0 <= tt && tt < p.t1).length)]); }
    line(ctx, pts, c.sel, 2);
    line(ctx, [[X(Math.min(st.t, run.makespan)), T], [X(Math.min(st.t, run.makespan)), Bt]], '#fff', 1.5);
    text(ctx, 'busy SMs', L + 6, T + 10, { size: 10.5 });
    text(ctx, `${run.makespan} chunk-times`, R - 4, T + 10, { align: 'right', size: 11, color: c.fg2 });
    f.readout.innerHTML = `${st.B} tokens × 4 head blocks × <b>${run.splits}</b> splits (${run.sizes.join(' + ')} chunks) = ${run.placed.length} CTAs → <b>${run.makespan}</b> chunk-times, SMs ${Math.round(run.busy * 100)}% busy.`;
  }
  s.draw = draw;
  seg(el, 'B', 32, (v) => { st.B = +v; rebuild(); draw(); });
  seg(el, 'm', 'fallback', (v) => { st.m = v; rebuild(); draw(); });
  animate(el, (_, dt) => { st.t += (dt * run.makespan) / 7; if (st.t > run.makespan * 1.15) st.t = 0; draw(); });
}
