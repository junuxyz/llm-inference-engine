// SM view simulation: one DeepSeek-V4.1 decode CTA (16 heads, one token, one layer's 640 rows).
// Schedule: src/model/sched.js v41Pipeline (pure, verified). Native = gather → convert → math;
// shipped = IO warp → math. This file only renders it.
import * as THREE from 'three';
import { panel, anchored, glow, gantt, sel, slider, row } from './hud.js';
import { v41Pipeline, dramBytesPerClk } from '../model/sched.js';
import { SMV } from '../assemblies/sm.js';
import { HW } from '../model/hw.js';

const COLORS = { gather: '#3fb7d6', convert: '#199e70', math: '#d95926' };

export function createSmSim(ctx) {
  const P = panel('Simulation · one CTA, one SM', 'Gather → convert → math for one V4.1 layer');
  const A = anchored(ctx, 'sm');
  const st = { src: 'dram188', l2Rate: 32, conv: 0, t: 0, last: 0, sched: null, on: false, shipped: false };

  const tma = new THREE.Vector3(-38, 5, 42), smem = new THREE.Vector3(-20, 4, SMV.smem.z);
  const tcs = SMV.smsp.map(([cx, cz]) => { const m = new THREE.Mesh(new THREE.BoxGeometry(15, 7, 11), glow(COLORS.math, 0)); m.position.set(cx + 13, 3.6, cz + 7); A.g.add(m); return m; });
  const lanes = SMV.smsp.map(([cx, cz]) => { const m = new THREE.Mesh(new THREE.BoxGeometry(32, 3.6, 7), glow(COLORS.convert, 0)); m.position.set(cx - 4.5, 2.2, cz + 4.2); A.g.add(m); return m; });
  // warps: native = 3 roles × 4 warps (role r on every SMSP, slot r); shipped = IO warp on SMSP0 + 8 math warps
  const warpPos = (q, slot) => { const [cx, cz] = SMV.smsp[q]; return [cx - 17.6 + slot * 3.2, 5.6, cz - SMV.sp.d / 2 + 3]; };
  const pegs = [];
  for (let i = 0; i < 12; i++) { const m = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.1, 2.2, 14), glow('#fff', 0.9)); A.g.add(m); pegs.push(m); }
  const parts = Array.from({ length: 14 }, () => { const m = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.4, 1.4), glow(COLORS.gather, 0.9)); A.g.add(m); return m; });

  const srcRate = () => (st.src === 'dram188' ? dramBytesPerClk(188) : st.src === 'dram64' ? dramBytesPerClk(64) : st.l2Rate);
  const l2Row = slider('assumed L2→SM B/clk', 8, 128, 4, st.l2Rate, (v) => { st.l2Rate = v; rebuild(); });
  P.body.append(
    row(sel([['dram188', 'Rows from GDDR7, all 188 SMs streaming'], ['dram64', 'Rows from GDDR7, 64 SMs busy'], ['l2', 'Rows already in L2']], st.src, (v) => { st.src = v; l2Row.hidden = v !== 'l2'; rebuild(); })),
    row(slider('convert cycles per FP4 row (assumed)', 0, 200, 5, st.conv, (v) => { st.conv = v; rebuild(); })),
    l2Row,
  );
  l2Row.hidden = true;

  function rebuild() {
    st.sched = v41Pipeline({ kind: st.shipped ? 'shipped' : 'native', srcBytesPerClk: srcRate(), convertCyclesPerRow: st.conv });
    st.t = 0;
    P.rates.innerHTML = `${st.shipped ? 'Shipped on sm_120: 584-B V4 records, 64-row chunks, IO warp + 8 math warps.' : 'Native V4.1: 288-B FP4 compressed rows + 528-B FP8 window rows, 32-row chunks, gather / convert / math warpgroups.'} Gather at ${srcRate().toFixed(2)} B/clk/SM (${st.src === 'l2' ? 'your assumption — L2 bandwidth unpublished' : '1,792 GB/s ÷ busy SMs ÷ 2.617 GHz'}); MMA at the dense per-SM FP8 peak; conversion cost is your input. Ideal schedule, not measured.`;
  }

  return {
    get active() { return st.on && ctx.current() === 'sm'; },
    setEnabled(display, view) {
      const was = st.shipped;
      st.shipped = !!display.shipped;
      st.on = !!display.sim && view === 'sm';
      if (!st.sched || was !== st.shipped) rebuild();
      P.show(st.on);
      A.g.visible = st.on;
      st.last = performance.now();
    },
    frame(now) {
      if (!st.on || !A.sync()) return;
      const s = st.sched;
      const dt = Math.min(0.05, (now - st.last) / 1000); st.last = now;
      st.t += dt * (s.total / 9);
      if (st.t > s.total * 1.08) st.t = 0;
      const t = st.t, at = (row) => s.items.find((x) => x.row === row && t >= x.t0 && t < x.t1);
      const g = at('gather'), c = at('convert'), m = at('math');
      tcs.forEach((x) => { x.material.opacity = m ? 0.55 : 0; });
      lanes.forEach((x) => { x.material.opacity = c ? 0.5 : 0; });
      pegs.forEach((p, i) => {
        if (st.shipped) {
          if (i > 8) { p.visible = false; return; }
          p.visible = true;
          const io = i === 8, q = io ? 0 : i % 4, slot = io ? 2 : Math.floor(i / 4);
          p.position.set(...warpPos(q, slot));
          p.material.color.set(io ? COLORS.gather : COLORS.math);
          p.material.opacity = io ? (g ? 0.95 : 0.25) : (m ? 0.95 : 0.25);
        } else {
          p.visible = true;
          const role = Math.floor(i / 4), q = i % 4;   // 0 math, 1 convert, 2 gather
          p.position.set(...warpPos(q, role));
          p.material.color.set([COLORS.math, COLORS.convert, COLORS.gather][role]);
          p.material.opacity = [m, c, g][role] ? 0.95 : 0.25;
        }
      });
      parts.forEach((p, i) => {
        p.visible = !!g;
        if (g) p.position.lerpVectors(tma, smem, (((t - g.t0) / (g.t1 - g.t0)) * 3 + i / parts.length) % 1);
      });
      const rows = [{ name: st.shipped ? 'IO warp' : 'gather WG', items: s.items.filter((x) => x.row === 'gather').map((x) => ({ ...x, color: COLORS.gather })) }];
      if (!st.shipped) rows.push({ name: 'convert WG', items: s.items.filter((x) => x.row === 'convert').map((x) => ({ ...x, color: COLORS.convert })) });
      rows.push({ name: st.shipped ? '8 math warps' : 'math WG', items: s.items.filter((x) => x.row === 'math').map((x) => ({ ...x, color: COLORS.math })) });
      gantt(P.canvas, rows, s.total, t, { unit: 'cycles' });
      P.status.textContent = `${(s.bytes / 1e3).toFixed(0)} kB gathered for this CTA-layer · ${s.total.toFixed(0)} cycles (${(s.total / (HW.boostGHz * 1e3)).toFixed(1)} µs) · Tensor Cores busy ${(s.tcUtil * 100).toFixed(0)}%`;
    },
  };
}
