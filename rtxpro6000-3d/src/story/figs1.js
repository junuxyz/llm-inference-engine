// Story figures: the budget (roofline), the cost of choosing (ledger), bytes in flight (Little).
import { figShell, seg, C, text, plateText, line, dot, bar, rrect, logScale, drag, hover, animate, fmtB, fmtN, clamp } from './kit.js';
import { HW, DERIVED } from '../model/hw.js';
import { decodeToken, REC, V41 } from '../model/v41.js';
import { littles, INFLIGHT } from '../model/lab.js';

// ---------------------------------------------------------------------------------------------
// The budget: roofline with V4.1's decode stages. MODEL: attainable = min(peak, I × bandwidth).
// Indexer intensity = indexer FLOPs / (index-key + logit bytes); with next_n query tokens the keys
// are read once (FLOPs × next_n). Attention = 64 heads × (512 + 512) × 2 FLOP per gathered row.
// ---------------------------------------------------------------------------------------------
export function figRoofline(el) {
  const f = figShell(el, {
    title: 'The card as a budget', sub: 'roofline · RTX PRO 6000 · DeepSeek-V4.1 decode at N = 1M', aspect: 0.62,
    controls: `<div class="k">records</div><div class="seg" data-k="r"><button data-v="design">as designed</button><button data-v="shipped">sm_120 today</button></div>
      <div class="k">draft tokens</div><div class="seg" data-k="n"><button data-v="1">1</button><button data-v="2">2</button><button data-v="5">5</button></div>`,
    caption: 'Two dots: the <b>indexer</b> (scoring keys) and <b>attention</b> (reading the 640 selected rows). Switch the records and watch both slide left; add speculative draft tokens and the indexer climbs, because one read of the keys now serves several queries. Hover anywhere to read a ceiling.',
    assume: 'Peaks at boost clock (whitepaper), dense. FP4 indexer math uses the FP4 roof when keys are MXFP4, FP8 otherwise. Draft tokens assume the keys are scored once for all of them (DeepGEMM\'s next_n atoms do this). Ideal bound, not a measurement.',
  });
  const st = { r: 'design', n: 1, hx: null };
  const { s } = f;
  const L = 64, R = 650, T = 16, Bt = s.h - 34;
  const X = logScale(10, 20000, L, R), Y = logScale(10, 4000, Bt, T);
  const bw = HW.dramGBps / 1000;
  const roofs = [['FP4', HW.tc.fp4], ['FP8', HW.tc.fp8], ['BF16', HW.tc.bf16]];
  function draw() {
    const c = C(), { ctx } = s;
    ctx.clearRect(0, 0, s.w, s.h);
    for (const v of [10, 100, 1000, 10000]) { line(ctx, [[X(v), T], [X(v), Bt]], c.grid2, 1); text(ctx, v >= 1000 ? `${v / 1000}K` : `${v}`, X(v), Bt + 14, { align: 'center', size: 11 }); }
    for (const v of [10, 100, 1000]) { line(ctx, [[L, Y(v)], [R, Y(v)]], c.grid2, 1); text(ctx, v >= 1000 ? `${v / 1000}K` : `${v}`, L - 8, Y(v), { align: 'right', size: 11 }); }
    text(ctx, 'arithmetic intensity (FLOP per DRAM byte) →', R, Bt + 28, { align: 'right', size: 11 });
    text(ctx, 'attainable TFLOPS', L, T - 2, { size: 11, base: 'top' });
    for (const [name, peak] of roofs) {
      const ridge = peak / bw;
      line(ctx, [[X(10), Y(10 * bw)], [X(ridge), Y(peak)], [R, Y(peak)]], name === 'FP8' ? c.fg : c.muted, name === 'FP8' ? 2 : 1, name === 'FP8' ? null : [4, 4]);
      text(ctx, `${name} ${peak.toLocaleString()} · ridge ${Math.round(ridge)}`, R - 4, Y(peak) - 9, { align: 'right', size: 11, color: name === 'FP8' ? c.fg : c.muted });
    }
    const d = decodeToken({ N: 1048576, fmt: st.r });
    const idxI = (d.idxFlops * st.n) / (d.idxBytes + d.logitBytes * st.n);
    const attI = d.attnFlops / d.attnBytes;
    const idxPeak = st.r === 'design' ? HW.tc.fp4 : HW.tc.fp8;
    const pts = [
      { name: `indexer (${st.r === 'design' ? 'MXFP4' : 'FP8'} keys)`, I: idxI, att: Math.min(idxPeak, idxI * bw), color: c.idx },
      { name: `attention (${st.r === 'design' ? '288-B FP4 rows' : '584-B rows'})`, I: attI, att: Math.min(HW.tc.fp8, attI * bw), color: c.att },
    ];
    for (const p of pts) { line(ctx, [[X(p.I), Y(p.att)], [X(p.I), Bt]], p.color, 1, [2, 3]); dot(ctx, X(p.I), Y(p.att), 6, p.color, c.card); }
    pts.forEach((p, i) => plateText(ctx, `${p.name} · ${Math.round(p.I)} FLOP/B`, clamp(X(p.I) + 10, L, R - 260), Y(p.att) + (i ? 18 : -14), { size: 11.5, color: c.fg }));
    if (st.hx != null) {
      const I = X.inv(clamp(st.hx, L, R)), a8 = Math.min(HW.tc.fp8, I * bw);
      line(ctx, [[X(I), T], [X(I), Bt]], 'rgba(255,255,255,0.25)', 1);
      plateText(ctx, `${Math.round(I)} FLOP/B → ≤ ${Math.round(a8)} TFLOPS FP8 (${Math.round((100 * a8) / HW.tc.fp8)}%)`, clamp(X(I) + 8, L, R - 240), T + 16, { size: 11.5, color: c.fg });
    }
    f.readout.innerHTML = `Indexer <b>${Math.round(idxI)} FLOP/B</b>, attention <b>${Math.round(attI)} FLOP/B</b> — the FP8 ridge is ${Math.round(DERIVED.ridge.fp8)}. ${attI > 0.6 * DERIVED.ridge.fp8 ? 'With 64 heads sharing every 288-B row, attention is close to the ridge: here the math has to be good too.' : 'Both sit well left of the ridge: these are bandwidth kernels.'}`;
  }
  s.draw = draw;
  hover(s, (x) => { st.hx = x; draw(); });
  seg(el, 'r', 'design', (v) => { st.r = v; draw(); });
  seg(el, 'n', 1, (v) => { st.n = +v; draw(); });
}

// ---------------------------------------------------------------------------------------------
// The cost of choosing. MODEL: bytes the selector scans per decode token (all layers) vs bytes the
// attention reads, as cached context N grows: DeepSeek-V3.2, V4.1 as designed, V4.1 on sm_120 today.
// V3.2: 61 layers × (N × 132 B keys + N × 4 B logits); attention 61 × 2,048 × 656 B.
// ---------------------------------------------------------------------------------------------
export function figLedger(el) {
  const f = figShell(el, {
    title: 'The cost of choosing', sub: 'bytes per decode token, all layers, vs cached context', aspect: 0.68,
    controls: '<label><span class="k">Context N</span><input type="range" min="0" max="1" step="0.001" value="0.86"><output></output></label>',
    caption: 'Solid lines: bytes spent <b>choosing</b> which tokens to read (index scans + logits). Dashed: bytes spent <b>reading</b> them (attention). Drag across the chart. V4.1 bends the choosing line down by more than an order of magnitude — and on sm_120 today gives a large part of that back.',
    assume: 'Ideal byte counts, one sequence, cache traffic only (weights excluded). V3.2: 61 layers, 64 × 128 FP8 index heads, 132-B keys, top-2048 of 656-B rows. V4.1: CSA2 layer plan, records as labelled.',
  });
  const { s } = f;
  const L = 64, R = 650, T = 16, Bt = s.h * 0.6;
  const X = logScale(4096, 1048576, L, R), Y = logScale(1e6, 3e10, Bt, T);
  const slider = el.querySelector('input'), out = el.querySelector('output');
  const N = () => Math.round(X.inv(L + (+slider.value) * (R - L)));
  const v32 = (n) => ({ choose: 61 * (n * 132 + n * 8), read: 61 * Math.min(2048, n) * 656 });
  const v41 = (n, fmt) => { const d = decodeToken({ N: n, fmt }); return { choose: d.idxBytes + d.logitBytes, read: d.attnBytes }; };
  function draw() {
    const c = C(), { ctx } = s, n = N();
    out.textContent = fmtN(n);
    ctx.clearRect(0, 0, s.w, s.h);
    for (const v of [1e6, 1e7, 1e8, 1e9, 1e10]) { line(ctx, [[L, Y(v)], [R, Y(v)]], c.grid2, 1); text(ctx, fmtB(v), L - 8, Y(v), { align: 'right', size: 10.5 }); }
    for (const v of [8192, 65536, 262144, 1048576]) text(ctx, fmtN(v), X(v), Bt + 13, { align: 'center', size: 10.5 });
    const curve = (fn) => { const p = []; for (let v = 4096; v <= 1048576 * 1.001; v *= 1.08) p.push([X(v), Y(fn(Math.min(v, 1048576)))]); return p; };
    line(ctx, curve((v) => v32(v).choose), c.muted, 2);
    line(ctx, curve((v) => v32(v).read), c.muted, 1.5, [5, 4]);
    line(ctx, curve((v) => v41(v, 'shipped').choose), c.idx, 2, [2, 3]);
    line(ctx, curve((v) => v41(v, 'design').choose), c.idx, 2.5);
    line(ctx, curve((v) => v41(v, 'design').read), c.att, 2, [5, 4]);
    const lab = [['V3.2 choosing', v32(1048576).choose, c.muted], ['V4.1 choosing, sm_120 today', v41(1048576, 'shipped').choose, c.fg], ['V4.1 choosing, as designed', v41(1048576, 'design').choose, c.fg], ['V4.1 reading', v41(1048576, 'design').read, c.fg]];
    lab.forEach(([t, v, col]) => plateText(ctx, t, R - 4, Y(v) + 13, { align: 'right', size: 11, color: col }));
    line(ctx, [[X(n), T], [X(n), Bt]], 'rgba(255,255,255,0.35)', 1);
    // bars at cursor
    const a = v32(n), sh = v41(n, 'shipped'), dz = v41(n, 'design');
    const items = [['V3.2 · choose', a.choose, c.neu], ['V4.1 sm_120 today · choose', sh.choose, c.idx], ['V4.1 designed · choose', dz.choose, c.idx], ['V4.1 designed · read', dz.read, c.att]];
    const max = Math.max(...items.map((i) => i[1]));
    const y0 = Bt + 32, bh = 16, gap = 9, bx = 230, bw = R - bx - 80;
    items.forEach(([name, v, col], i) => {
      const y = y0 + i * (bh + gap);
      text(ctx, name, bx - 10, y + bh / 2, { align: 'right', size: 12, color: c.fg2 });
      bar(ctx, bx, y, Math.max(2, (v / max) * bw), bh, col);
      text(ctx, fmtB(v), bx + Math.max(2, (v / max) * bw) + 8, y + bh / 2, { size: 12, color: c.fg, weight: 600 });
    });
    f.readout.innerHTML = `At N = <b>${n.toLocaleString()}</b>: V4.1 as designed spends <b>${fmtB(dz.choose)}</b> choosing per token — ${(a.choose / dz.choose).toFixed(0)}× less than V3.2 — and <b>${fmtB(dz.read)}</b> reading. On sm_120 today choosing costs <b>${fmtB(sh.choose)}</b> (${(sh.choose / dz.choose).toFixed(1)}×).`;
  }
  s.draw = draw;
  slider.oninput = draw;
  drag(s, { down: (x, y) => (y < Bt + 6 ? (slider.value = clamp((x - L) / (R - L), 0, 1), draw()) : false), move: (x) => { slider.value = clamp((x - L) / (R - L), 0, 1); draw(); } });
  draw();
}

// ---------------------------------------------------------------------------------------------
// Bytes in flight. MODEL: Little's law, achieved = min(peak, in-flight × SMs / latency).
// ---------------------------------------------------------------------------------------------
export function figLittle(el) {
  const f = figShell(el, {
    title: 'Bandwidth is bytes in flight', sub: "Little's law, per SM", aspect: 0.5,
    controls: `<div class="seg" data-k="q"><button data-v="oneRow">1 row (288 B)</button><button data-v="oneWarpLoads">1 warp of 16-B loads</button><button data-v="nativeSlot">32-row raw slot (V4.1)</button><button data-v="shippedChunk">64-row chunk (shipped)</button></div>
      <label><span class="k">Latency*</span><input type="range" min="300" max="1500" step="10" value="800"><output></output></label>`,
    caption: 'Each SM keeps some bytes "in the air": requested, not yet arrived. Pick how a kernel asks for its rows and watch the pipe fill. Push the latency up and see when one 32-row slot stops being enough — that is why the native kernel has two.',
    assume: '*Latency is an assumption you set: GB202 DRAM latency is not published. Achieved = min(1,792 GB/s, in-flight × 188 SMs ÷ latency). One SM\'s pipe is drawn; packets are not to scale.',
  });
  const { s } = f;
  const lat = el.querySelector('input'), out = el.querySelector('output');
  const st = { q: 'nativeSlot', phase: 0 };
  const model = () => littles({ inflightPerSM: INFLIGHT[st.q], latencyNs: +lat.value });
  function draw() {
    const c = C(), { ctx } = s, m = model();
    out.textContent = `${lat.value} ns`;
    ctx.clearRect(0, 0, s.w, s.h);
    const py = 120, px0 = 150, px1 = 520;
    rrect(ctx, 20, 60, 110, 120, 10, '#20262b'); text(ctx, 'GDDR7', 75, 110, { align: 'center', size: 13, weight: 700, color: c.fg }); text(ctx, '1,792 GB/s total', 75, 130, { align: 'center', size: 11 });
    rrect(ctx, 540, 60, 120, 120, 10, '#20262b'); text(ctx, 'one SM', 600, 104, { align: 'center', size: 13, weight: 700, color: c.fg }); text(ctx, `in flight: ${fmtB(INFLIGHT[st.q])}`, 600, 126, { align: 'center', size: 11 });
    rrect(ctx, px0, py - 26, px1 - px0, 52, 26, 'rgba(255,255,255,0.04)', 'rgba(255,255,255,0.12)');
    text(ctx, `latency ${lat.value} ns →`, (px0 + px1) / 2, py - 40, { align: 'center', size: 11 });
    const n = Math.max(1, Math.min(48, Math.round((INFLIGHT[st.q] / m.neededPerSM) * 12)));
    for (let i = 0; i < n; i++) { const u = (st.phase + i / n) % 1; rrect(ctx, px1 - 14 - u * (px1 - px0 - 28) - 7, py - 9, 14, 18, 3, c.att); }
    const gx = 150, gy = 205, gw = 370, full = m.bound === 'bandwidth';
    rrect(ctx, gx, gy, gw, 12, 6, 'rgba(255,255,255,0.08)');
    bar(ctx, gx, gy, gw * m.frac, 12, full ? c.sel : c.idx);
    text(ctx, `${Math.round(m.achieved / 1e9).toLocaleString()} GB/s achieved (${Math.round(m.frac * 100)}%)`, gx, gy + 30, { size: 12.5, weight: 600, color: c.fg });
    text(ctx, `needed per SM: ${fmtB(m.neededPerSM)}`, gx + gw, gy + 30, { align: 'right', size: 12, color: c.fg2 });
    f.readout.innerHTML = full
      ? `<b>${fmtB(INFLIGHT[st.q])}</b> in flight per SM keeps the pipe full: <b>bandwidth-bound</b> (${fmtB(m.neededPerSM)} would do at ${lat.value} ns).`
      : `Only <b>${fmtB(INFLIGHT[st.q])}</b> in flight per SM → <b>${Math.round(m.achieved / 1e9)} GB/s</b>. Latency-bound: the SMs wait, the memory idles.`;
  }
  s.draw = draw;
  lat.oninput = draw;
  seg(el, 'q', 'nativeSlot', (v) => { st.q = v; draw(); });
  animate(el, (_, dt) => { const m = model(); st.phase = (st.phase + dt * (0.9e3 / +lat.value) * (m.bound === 'bandwidth' ? 1 : 0.7)) % 1; draw(); });
  draw();
}
void V41; void REC;
