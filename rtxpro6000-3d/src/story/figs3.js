// Story figures 7–9: one MMA lane by lane, the power-of-two scale trick, the cost of a transpose.
import { figShell, seg, C, text, plateText, line, rrect, drag, hover, clamp } from './kit.js';
import { fragA, fragB, fragC } from '../assemblies/mma-frag.js';
import { requant32, E2M1 } from '../model/lab.js';

const laneCol = (lane, a = 1) => `hsla(${((lane >> 2) / 8) * 330}, 70%, ${42 + (lane & 3) * 7}%, ${a})`;

// ---------------------------------------------------------------------------------------------
// F7 · One FP8 mma.sync m16n8k32. MODEL: PTX ISA 9.4 §9.7.16.5.10 fragment ownership.
// ---------------------------------------------------------------------------------------------
export function figLanes(el) {
  const f = figShell(el, {
    title: 'One instruction, 32 threads', sub: 'mma.sync.aligned.m16n8k32 · FP8 e4m3 → FP32', aspect: 0.74,
    controls: `<label><span class="k">lane</span><input type="range" min="0" max="31" step="1" value="5"><output></output></label>
      <div class="seg" data-k="r"><button data-v="att">as attention QK</button><button data-v="idx">as indexer</button></div>`,
    caption: 'Every cell is one value; its colour is the thread (lane) that holds it in registers. Pick a lane, or hover any cell. Notice that a row of C lives in just four lanes.',
    assume: 'Layout exactly as the PTX ISA specifies (checked numerically in the project\'s verify script).',
  });
  const { s } = f;
  const sl = el.querySelector('input'), out = el.querySelector('output');
  const st = { lane: 5, role: 'att', hov: null };
  const cs = 8.6, A0 = { x: 58, y: 330 }, B0 = { x: 58 + 32 * cs + 40, y: 30 }, C0 = { x: B0.x, y: A0.y };
  const FA = fragA(), FB = fragB(), FC = fragC();
  function cellAt(x, y) {
    const hit = (o, R, Cn, list) => { const c = Math.floor((x - o.x) / cs), r = Math.floor((y - o.y) / cs); return c >= 0 && c < Cn && r >= 0 && r < R ? list.find((e) => e.row === r && e.col === c) : null; };
    return hit(A0, 16, 32, FA) || hit(B0, 32, 8, FB) || hit(C0, 16, 8, FC);
  }
  function grid(ctx, o, list, R, Cn) {
    for (const e of list) {
      const on = e.lane === st.lane;
      rrect(ctx, o.x + e.col * cs + 0.6, o.y + e.row * cs + 0.6, cs - 1.2, cs - 1.2, 1.5, laneCol(e.lane, on ? 1 : 0.22));
      if (on) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.strokeRect(o.x + e.col * cs + 0.6, o.y + e.row * cs + 0.6, cs - 1.2, cs - 1.2); }
    }
  }
  function draw() {
    const c = C(), { ctx } = s, L = st.lane, g = L >> 2, t = L & 3;
    out.textContent = `${L}  (g ${g}, t ${t})`;
    ctx.clearRect(0, 0, s.w, s.h);
    grid(ctx, A0, FA, 16, 32); grid(ctx, B0, FB, 32, 8); grid(ctx, C0, FC, 16, 8);
    const names = st.role === 'att'
      ? { A: 'A · query: 16 heads × 32 of 512 dims', B: 'B · 8 gathered KV rows × 32 dims', C: 'C · scores: 16 heads × 8 rows', m: 'heads', n: 'rows' }
      : { A: 'A · 16 index keys × 32 dims', B: 'B · 8 of 32 index heads × 32 dims', C: 'C · q·k for 16 keys × 8 heads', m: 'keys', n: 'heads' };
    text(ctx, names.A, A0.x, A0.y - 10, { size: 12, weight: 600, color: c.fg });
    text(ctx, names.B, B0.x + 8 * cs + 12, B0.y + 8, { size: 12, weight: 600, color: c.fg });
    text(ctx, 'k: 32 ↓', B0.x + 8 * cs + 12, B0.y + 26, { size: 11 });
    text(ctx, names.C, C0.x + 8 * cs + 12, C0.y + 8, { size: 12, weight: 600, color: c.fg });
    text(ctx, `16 ${names.m} ↓`, A0.x - 8, A0.y + 8 * cs, { align: 'right', size: 10.5 });
    text(ctx, 'k: 32 latent dims →', A0.x, A0.y + 16 * cs + 14, { size: 10.5 });
    // the lane's registers
    const ry = 30, rx = 58;
    text(ctx, `lane ${L} holds`, rx, ry, { size: 12, weight: 700, color: c.fg });
    const regs = [['a0..a3', 16, 'A: 16 × FP8 in 4 registers'], ['b0..b1', 8, 'B: 8 × FP8 in 2 registers'], ['c0..c3', 4, 'C: 4 × FP32 in 4 registers']];
    regs.forEach(([n, k, d], i) => {
      const y = ry + 22 + i * 30;
      for (let j = 0; j < k; j++) rrect(ctx, rx + j * 13, y, 11, 16, 2, laneCol(L));
      text(ctx, d, rx + 16 * 13 + 10, y + 8, { size: 11.5, color: c.fg2 });
    });
    text(ctx, `rows ${g} and ${g + 8} of A and C; column ${g} of B`, rx, ry + 122, { size: 12, color: c.fg2 });
    text(ctx, `k = ${4 * t}…${4 * t + 3} and ${4 * t + 16}…${4 * t + 19}`, rx, ry + 142, { size: 12, color: c.fg2 });
    if (st.hov) plateText(ctx, `${st.hov.k}[${st.hov.e.row}][${st.hov.e.col}] → lane ${st.hov.e.lane}`, st.hov.x + 10, st.hov.y - 10, { size: 11.5, color: c.fg });
    f.readout.innerHTML = `Lane ${L}'s row of C is shared with lanes <b>${[0, 1, 2, 3].map((q) => g * 4 + q).join(', ')}</b> — so a softmax max over 8 candidates is two <code>shfl.xor</code> (1, then 2). A warp issues this every 16 cycles to keep its Tensor Core busy.`;
  }
  s.draw = draw;
  sl.oninput = () => { st.lane = +sl.value; draw(); };
  hover(s, (x, y) => {
    if (x == null) { st.hov = null; draw(); return; }
    const e = cellAt(x, y);
    st.hov = e ? { e, x, y, k: FA.includes(e) ? 'A' : FB.includes(e) ? 'B' : 'C' } : null;
    if (e) { st.lane = e.lane; sl.value = e.lane; }
    draw();
  });
  seg(el, 'r', 'att', (v) => { st.role = v; draw(); });
}

// ---------------------------------------------------------------------------------------------
// Scales. MODEL: V4.1's FP8 record = 512 × E4M3 + one UE8M0 per 32 → feeds the block-scaled MMA as
// is. Its FP4 record = 512 × E2M1 + one E4M3 per 16 → FlashInfer re-quantises each 32-group:
// v = e2m1 × s(16), e = ceil(log2(max(amax/448, 1e-4))), out = E4M3(v · 2^-e) (lab.requant32).
// ---------------------------------------------------------------------------------------------
export function figScale(el) {
  const f = figShell(el, {
    title: 'Two record formats, one instruction', sub: 'what the block-scaled FP8 MMA can take', aspect: 0.56,
    controls: `<div class="seg" data-k="m"><button data-v="fp8">FP8 record (SWA, 528 B)</button><button data-v="fp4">FP4 record (main KV, 288 B)</button></div>
      <button class="btn" data-role="new">New group</button>`,
    caption: 'One 32-value group of a cached row. The MMA multiplies each 32 values of K by a single power-of-two exponent (UE8M0). The FP8 record stores exactly that. The FP4 record stores two E4M3 scales, one per 16 — so a convert stage must find one exponent for all 32 and re-round every value to FP8. Count the cells that change.',
    assume: 'FP4 values and E4M3 scales are random but valid codes (illustrative). The conversion is FlashInfer 5b0f0ca\'s requantize_e2m1_e4m3_g16_to_e4m3_ue8m0_g32, reproduced exactly (round-to-nearest-even E4M3).',
  });
  const { s } = f;
  const E4 = [0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5, 1.75, 2, 2.5, 3];
  let seed = 3;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
  const st = { m: 'fp4', codes: [], s0: 1.875, s1: 0.4375 };
  const newGroup = () => { st.codes = Array.from({ length: 32 }, () => { const c = Math.floor(rnd() * 8); return rnd() < 0.5 ? -c : c; }); st.s0 = E4[Math.floor(rnd() * E4.length)]; st.s1 = E4[Math.floor(rnd() * E4.length)]; };
  newGroup();
  function draw() {
    const c = C(), { ctx } = s;
    ctx.clearRect(0, 0, s.w, s.h);
    const x0 = 30, cw = 19.4, y0 = 40;
    if (st.m === 'fp8') {
      text(ctx, '32 × FP8 e4m3 values', x0, y0 - 14, { size: 12, weight: 600, color: c.fg });
      for (let i = 0; i < 32; i++) rrect(ctx, x0 + i * cw, y0, cw - 3, 28, 4, c.att);
      rrect(ctx, x0 + 13 * cw, y0 + 54, cw * 6, 30, 6, c.sel);
      text(ctx, 'one UE8M0 byte', x0 + 16 * cw, y0 + 69, { align: 'center', size: 12, weight: 700, color: '#08130f' });
      line(ctx, [[x0 + 16 * cw, y0 + 32], [x0 + 16 * cw, y0 + 52]], c.muted, 1.5);
      plateText(ctx, 'mma.sync.kind::mxf8f6f4.block_scale.scale_vec::1X · m16n8k32', x0, y0 + 122, { size: 12, color: c.fg });
      text(ctx, '→ K = 32 values per instruction, one scale per row: the record IS the operand format.', x0, y0 + 150, { size: 12, color: c.fg2 });
      f.readout.innerHTML = 'No conversion: 32 values + 1 exponent byte map one-to-one onto one block-scaled MMA\'s A or B row. The scale is applied inside the tensor core.';
      return;
    }
    const r = requant32(st.codes, st.s0, st.s1);
    text(ctx, `32 × FP4 e2m1 (cached)`, x0, y0 - 14, { size: 12, weight: 600, color: c.fg });
    st.codes.forEach((code, i) => {
      rrect(ctx, x0 + i * cw, y0, cw - 3, 24, 4, i < 16 ? 'rgba(25,158,112,0.55)' : 'rgba(25,158,112,0.3)');
      text(ctx, `${code < 0 ? '−' : ''}${E2M1[Math.abs(code)]}`, x0 + i * cw + (cw - 3) / 2, y0 + 12, { align: 'center', size: 9.5, color: c.fg });
    });
    plateText(ctx, `E4M3 scale ${st.s0}`, x0 + 8 * cw, y0 + 40, { align: 'center', size: 11, color: c.fg });
    plateText(ctx, `E4M3 scale ${st.s1}`, x0 + 24 * cw, y0 + 40, { align: 'center', size: 11, color: c.fg });
    const y1 = y0 + 78;
    text(ctx, `→ convert: one UE8M0 for all 32 = 2^${r.e}, then each value re-rounded to FP8`, x0, y1 - 12, { size: 12, weight: 600, color: c.fg });
    r.out.forEach((o, i) => {
      const changed = r.v[i] !== 0 && Math.abs(o - r.v[i]) / Math.abs(r.v[i]) > 1e-9;
      rrect(ctx, x0 + i * cw, y1, cw - 3, 24, 4, changed ? c.idx : c.att);
    });
    text(ctx, 'blue = exact · orange = re-rounded', x0, y1 + 40, { size: 11, color: c.muted });
    const worst = r.v.map((v, i) => [v, r.out[i]]).filter(([v]) => v !== 0).sort((a, b) => Math.abs(b[1] - b[0]) / Math.abs(b[0]) - Math.abs(a[1] - a[0]) / Math.abs(a[0]))[0];
    if (worst) text(ctx, `worst: ${worst[0].toPrecision(4)} → ${worst[1].toPrecision(4)}`, x0, y1 + 60, { size: 11.5, color: c.fg2 });
    f.readout.innerHTML = `<b>${r.changed} of 32</b> values change in the conversion (max relative error <b>${(r.maxErr * 100).toFixed(1)}%</b>). FP4 × E4M3 can need more significant bits than FP8 holds — the model was trained on the FP4 values, so this extra rounding is a quality question to measure, not assume away.`;
  }
  s.draw = draw;
  el.querySelector('[data-role=new]').onclick = () => { newGroup(); draw(); };
  seg(el, 'm', 'fp4', (v) => { st.m = v; draw(); });
}

// ---------------------------------------------------------------------------------------------
// F9 · Layout decides instructions. QK's B operand is K-contiguous per row (ldmatrix); P·V's
// B operand needs one value from each of 4 rows → 4 × LDS.32 + 3 PRMT per register (FlashInfer d2_load_b_fp8).
// ---------------------------------------------------------------------------------------------
export function figTranspose(el) {
  const f = figShell(el, {
    title: 'Same bytes, different instruction', sub: 'shared memory rows [candidate][dim] → B fragment', aspect: 0.5,
    controls: `<div class="seg" data-k="op"><button data-v="qk">QK: B = K rows</button><button data-v="pv">P·V: B = V (needs transpose)</button></div>
      <label><span class="k">lane</span><input type="range" min="0" max="31" step="1" value="9"><output></output></label>`,
    caption: 'Shared memory holds each gathered row contiguously. For QK the operand runs along a row, so one ldmatrix fetches it. For P·V the operand runs down a column: every byte lives in a different row. Switch modes and pick a lane.',
    assume: 'Register b0 shown. QK: the lane\'s bytes are dims 4t…4t+3 of row g. P·V: dim g of rows 4t…4t+3 (FlashInfer d2_load_b_fp8: 8 LDS.32 + 6 PRMT per b0/b1 pair). A 16 × 16 corner of the 64 × 528-B buffer is drawn.',
  });
  const { s } = f;
  const sl = el.querySelector('input'), out = el.querySelector('output');
  const st = { op: 'pv' };
  function draw() {
    const c = C(), { ctx } = s, L = +sl.value, g = L >> 2, t = L & 3;
    out.textContent = `${L} (g ${g}, t ${t})`;
    ctx.clearRect(0, 0, s.w, s.h);
    const x0 = 120, y0 = 34, cw = 22, ch = 15;
    text(ctx, 'dims →', x0, y0 - 14, { size: 11 });
    for (let r = 0; r < 16; r++) {
      text(ctx, `row ${r}`, x0 - 10, y0 + r * ch + ch / 2, { align: 'right', size: 10 });
      for (let d = 0; d < 16; d++) {
        let col = 'rgba(57,135,229,0.16)', strong = false, word = false;
        if (st.op === 'qk') {
          // QK: lane holds candidate g (row g), dims 4t..4t+3 of this k-slice: contiguous in one row
          if (r === g && d >= 4 * t && d < 4 * t + 4) strong = true;
        } else {
          // P·V: lane holds dim g, candidates 4t..4t+3 → one byte in each of 4 rows; loads are 4-byte words
          if (r >= 4 * t && r < 4 * t + 4) { if (d === g) strong = true; else if ((d >> 2) === (g >> 2)) word = true; }
        }
        if (word) col = 'rgba(217,89,38,0.35)';
        if (strong) col = c.att;
        rrect(ctx, x0 + d * cw + 1, y0 + r * ch + 1, cw - 2, ch - 2, 2, col);
      }
    }
    // register on the right
    const rx = 520, ry = 90;
    text(ctx, `lane ${L} · register b0`, rx, ry - 16, { size: 12, weight: 700, color: c.fg });
    for (let i = 0; i < 4; i++) rrect(ctx, rx + i * 34, ry, 30, 30, 4, c.att);
    if (st.op === 'qk') {
      text(ctx, '1 × ldmatrix (whole warp)', rx, ry + 56, { size: 12.5, weight: 600, color: '#5fd38a' });
      text(ctx, 'bytes are adjacent in one row', rx, ry + 76, { size: 11.5, color: c.fg2 });
    } else {
      text(ctx, '4 × LDS.32 + 3 × PRMT', rx, ry + 56, { size: 12.5, weight: 600, color: '#f08a5d' });
      text(ctx, 'per register; 8 + 6 per pair', rx, ry + 76, { size: 11.5, color: c.fg2 });
      text(ctx, 'orange = loaded but discarded', rx, ry + 96, { size: 11.5, color: c.fg2 });
    }
    f.readout.innerHTML = st.op === 'qk'
      ? 'The QK operand is <b>K-contiguous</b> in the gathered row, which is what "row.col" (TN) MMA wants: one cooperative <code>ldmatrix</code> per fragment.'
      : 'For P·V the reduction runs over candidates, i.e. <b>down a column</b>. Each lane loads four 4-byte words (one per row), keeps one byte of each and packs them with <code>prmt</code>. sm_120a\'s <code>ldmatrix.m16n16.trans.b8</code> might do this in one instruction — whether its lane mapping fits the QMMA B fragment is untested.';
  }
  s.draw = draw;
  sl.oninput = draw;
  seg(el, 'op', 'pv', (v) => { st.op = v; draw(); });
}
