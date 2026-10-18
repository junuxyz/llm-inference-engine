// Stack view simulation: one decode token climbing V4.1's 40 layers. Time spent on each layer is
// proportional to its ideal byte floor (src/model/v41.js decodeToken), design vs sm_120 today.
import * as THREE from 'three';
import { panel, anchored, glow, sel, row } from './hud.js';
import { decodeToken, fmtB } from '../model/v41.js';
import { layerY, STK } from '../assemblies/stack.js';

const MODE = { full: '#d95926', reindex: '#e8925f', reuse: '#3987e5', swa: '#6c7680' };

export function createStackSim(ctx) {
  const P = panel('Simulation · one decode token', 'Bytes each layer moves, bottom to top');
  const A = anchored(ctx, 'stack');
  const st = { N: 1048576, t: 0, last: 0, on: false, shipped: false, d: null, cum: [] };
  const pulse = new THREE.Mesh(new THREE.SphereGeometry(4.5, 20, 14), glow('#ffffff', 0.95)); A.g.add(pulse);
  const scan = new THREE.Mesh(new THREE.BoxGeometry(10, 3, 4), glow('#d95926', 0.85)); A.g.add(scan);
  const halo = new THREE.Mesh(new THREE.BoxGeometry(STK.w + 6, 1.2, STK.d + 6), glow('#ffffff', 0.25)); A.g.add(halo);
  P.body.append(row(sel([[131072, 'N = 131K cached tokens'], [262144, 'N = 256K'], [1048576, 'N = 1M']], st.N, (v) => { st.N = +v; rebuild(); }, 'sp-size')));

  function rebuild() {
    st.d = decodeToken({ N: st.N, fmt: st.shipped ? 'shipped' : 'design' });
    let acc = 0;
    st.cum = st.d.rows.map((r) => { const a = acc; acc += r.bytes; return [a, acc]; });
    st.t = 0;
  }
  function drawBars(cur) {
    const c = P.canvas.getContext('2d'), W = P.canvas.width, H = P.canvas.height;
    c.clearRect(0, 0, W, H);
    const rows = st.d.rows, max = Math.max(...rows.map((r) => r.bytes)), bw = (W - 20) / rows.length;
    rows.forEach((r, i) => {
      const h = Math.max(2, (r.bytes / max) * (H - 40));
      c.fillStyle = MODE[r.mode]; c.globalAlpha = i === cur ? 1 : 0.55;
      c.fillRect(10 + i * bw + 1, H - 24 - h, bw - 2, h);
    });
    c.globalAlpha = 1; c.fillStyle = '#9aa09a'; c.font = '600 18px Saira, system-ui';
    c.fillText('L0', 10, H - 4); c.fillText('L39', W - 46, H - 4);
  }

  return {
    get active() { return st.on && ctx.current() === 'stack'; },
    setEnabled(display, view) {
      const was = st.shipped; st.shipped = !!display.shipped;
      st.on = !!display.sim && view === 'stack';
      if (!st.d || was !== st.shipped) rebuild();
      P.show(st.on); A.g.visible = st.on; st.last = performance.now();
    },
    frame(now) {
      if (!st.on || !A.sync()) return;
      const dt = Math.min(0.05, (now - st.last) / 1000); st.last = now;
      const total = st.d.bytes;
      st.t += dt * total / 8;
      if (st.t > total * 1.05) st.t = 0;
      const i = Math.max(0, st.cum.findIndex(([a, b]) => st.t >= a && st.t < b));
      const r = st.d.rows[i], [a, b] = st.cum[i], u = (st.t - a) / Math.max(1, b - a);
      const y = layerY(i) + STK.h + 4;
      pulse.position.set(-STK.w / 2 - 10, y, 0);
      halo.position.set(0, layerY(i) + STK.h / 2, 0); halo.material.color.set(MODE[r.mode]);
      scan.visible = r.scanned > 0;
      if (scan.visible) scan.position.set(STK.idxX, layerY(r.idxSrc === 20 || r.l >= 20 ? 20 : r.idxSrc) + u * (layerY(39) - layerY(20)) * (r.l >= 20 ? 1 : 0.35), 0);
      drawBars(i);
      P.status.textContent = `L${i} (${r.mode}): ${fmtB(r.bytes)} — token total ${fmtB(total)} ≈ ${(st.d.floor * 1e6).toFixed(0)} µs floor (${st.shipped ? 'as served on sm_120' : 'as designed'})`;
      P.rates.textContent = 'Ideal byte floors per layer (index scan + logits + attention gathers). Not measured.';
    },
  };
}
