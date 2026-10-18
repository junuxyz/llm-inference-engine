// Die view simulation: one sparse-MLA decode grid (tokens × head blocks × splits) scheduled onto
// the 188 SMs. Exact greedy list scheduling in grid order (src/model/sched.js listMakespan), unit =
// one 64-candidate chunk of work per CTA. Equal per-chunk time is the assumption; real chunks vary
// with L2 hits and splits pay a merge.
import * as THREE from 'three';
import { panel, anchored, glow, sel, row } from './hud.js';
import { listMakespan, decodeGridWork } from '../model/sched.js';
import { resolveWaveCpb } from '../model/dsa.js';
import { ENABLED_SMS, SM_TILE, DIE } from '../assemblies/die.js';

const SPLIT_COLORS = ['#ffd166', '#ff6f61', '#b18cff', '#3fb7d6', '#ef7cff', '#9be564'];

export function createLaunchSim(ctx) {
  const P = panel('Simulation · grid → 188 SMs', 'Sparse-MLA decode grid on GB202');
  const A = anchored(ctx, 'die');
  const sms = ENABLED_SMS();
  const quads = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), glow('#ffffff', 0.9), sms.length);
  quads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(sms.length * 3), 3);
  A.g.add(quads);
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), S = new THREE.Vector3(), C = new THREE.Color();
  const st = { B: 32, heads: 64, cpbMode: 'fallback', t: 0, last: 0, on: false, run: null };
  const CHUNKS = 640 / 64;   // V4.1: 128 window + 512 compressed candidates per token per layer, 64-row chunks (V4-record kernel)

  P.body.append(
    row(
      sel([[1, 'B = 1'], [8, 'B = 8'], [32, 'B = 32'], [64, 'B = 64']], st.B, (v) => { st.B = +v; rebuild(); }, 'sp-size'),
      sel([[64, 'V4.1 TP1 · 64 heads → 4 blocks'], [32, 'V4.1 TP2 · 32 heads → 2'], [16, 'V4.1 TP4 · 16 heads → 1']], st.heads, (v) => { st.heads = +v; rebuild(); }, 'sp-size'),
    ),
    row(sel([['fallback', 'FlashInfer C++ fallback heuristic (no calibration)'], ['balanced', 'Balanced splits (makespan-optimal)']], st.cpbMode, (v) => { st.cpbMode = v; rebuild(); })),
  );

  function bestBalanced(tokens, hb, chunks) {
    let best = null;
    for (let cpb = 1; cpb <= chunks; cpb++) {
      const r = listMakespan(decodeGridWork(tokens, hb, chunks, cpb).work);
      if (!best || r.makespan < best.r.makespan - 1e-9) best = { cpb, r };
    }
    return best.cpb;
  }
  function rebuild() {
    const hb = Math.ceil(st.heads / 16), chunks = CHUNKS;
    const cpb = st.cpbMode === 'fallback' ? resolveWaveCpb(st.B, hb, chunks).cpb : bestBalanced(st.B, hb, chunks);
    const g = decodeGridWork(st.B, hb, chunks, cpb);
    const r = listMakespan(g.work);
    const perSplit = g.work.length / g.splits;
    st.run = { ...r, cpb, splits: g.splits, hb, split: (cta) => Math.floor(cta / perSplit), ctas: g.work.length };
    st.t = 0;
    const sizes = [...new Set(g.work)].join(' + ');
    P.rates.innerHTML = `Grid = ${st.B} tokens × ${hb} head blocks × ${g.splits} splits = ${g.work.length} CTAs (1 per SM: 98 KiB shared each). Chunks per split: ${cpb} (split sizes ${sizes}). Work unit = one 64-candidate chunk (V4.1: 640 candidates per token-layer); equal chunk cost is an assumption. FlashInfer replaces the fallback with a measured list-scheduling model once calibration constants exist for your device.`;
  }
  rebuild();

  function drawBusy(t) {
    const c = P.canvas.getContext('2d'), W = P.canvas.width, H = P.canvas.height, r = st.run;
    c.clearRect(0, 0, W, H);
    const L = 60, top = 10, bot = H - 30, x = (v) => L + (W - L - 10) * v / r.makespan, y = (n) => bot - (bot - top) * n / 188;
    c.strokeStyle = 'rgba(255,255,255,0.12)'; c.strokeRect(L, top, W - L - 10, bot - top);
    const steps = 240;
    c.beginPath();
    for (let i = 0; i <= steps; i++) {
      const tt = (r.makespan * i) / steps;
      const n = r.placed.filter((p) => p.t0 <= tt && tt < p.t1).length;
      i ? c.lineTo(x(tt), y(n)) : c.moveTo(x(tt), y(n));
    }
    c.strokeStyle = '#4fc3a1'; c.lineWidth = 3; c.stroke();
    c.fillStyle = '#fff'; c.fillRect(x(Math.min(t, r.makespan)), top, 2, bot - top);
    c.fillStyle = '#9aa09a'; c.font = '600 18px Saira, system-ui';
    c.fillText('188', 8, y(188) + 6); c.fillText('busy SMs', 8, bot - 4);
    c.fillText(`${r.makespan} chunk-times`, W - 190, H - 8);
  }

  return {
    get active() { return st.on && ctx.current() === 'die'; },
    setEnabled(display, view) { st.on = !!display.sim && view === 'die'; P.show(st.on); A.g.visible = st.on; st.last = performance.now(); },
    frame(now) {
      if (!st.on || !A.sync()) return;
      const r = st.run;
      const dt = Math.min(0.05, (now - st.last) / 1000); st.last = now;
      st.t += dt * (r.makespan / 8);
      if (st.t > r.makespan * 1.12) st.t = 0;
      const t = st.t;
      sms.forEach((s, i) => {
        const p = r.placed.find((q) => q.sm === i && q.t0 <= t && t < q.t1);
        const h = p ? 0.3 + 1.2 * (t - p.t0) / (p.t1 - p.t0) : 0;
        V.set(s.x, DIE.h + SM_TILE.h + h / 2, s.z); S.set(p ? SM_TILE.w * 0.9 : 1e-4, Math.max(h, 1e-4), p ? SM_TILE.d * 0.85 : 1e-4);
        quads.setMatrixAt(i, M.compose(V, Q, S));
        C.set(p ? SPLIT_COLORS[r.split(p.cta) % SPLIT_COLORS.length] : '#20262b');
        quads.setColorAt(i, C);
      });
      quads.instanceMatrix.needsUpdate = true; quads.instanceColor.needsUpdate = true;
      drawBusy(t);
      const busy = r.placed.filter((p) => p.t0 <= t && t < p.t1).length;
      P.status.textContent = `t = ${t.toFixed(1)} / ${r.makespan} chunk-times · ${busy} SMs busy · whole grid ${(r.busy * 100).toFixed(0)}% SM-time used · colour = split index`;
    },
  };
}
