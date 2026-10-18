// MMA view: pick a lane and see exactly which A, B and C elements its registers hold
// (PTX m16n8k32, 8-bit). Overlay outlines are drawn over the chosen lane's cells.
import * as THREE from 'three';
import { panel, anchored, glow, slider, row, sel } from './hud.js';
import { fragA, fragB, fragC, CELL, P as PITCH } from '../assemblies/mma.js';

const zOf = (m) => (m - 7.5) * PITCH, xOf = (n) => (n + 1.5) * PITCH, yOf = (k) => 3 + k * PITCH * 0.5;
const A_X = -2 * PITCH, B_Z = -9.5 * PITCH;

export function createLaneSim(ctx) {
  const P = panel('Interactive · one lane', 'What one thread of the warp holds');
  P.canvas.hidden = true;
  const A = anchored(ctx, 'mma');
  const st = { lane: 5, role: 'smla', on: false };
  const mk = (n, color) => { const m = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), glow(color, 0.55), n); A.g.add(m); return m; };
  const hA = mk(16, '#ffffff'), hB = mk(8, '#ffffff'), hC = mk(4, '#ffd166');
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion();
  const roles = {
    smla: { a: 'query: 16 heads × 32 latent dims', b: 'gathered KV rows: 32 dims × 8 candidates', c: 'scores: 16 heads × 8 candidates' },
    idx: { a: 'index keys: 16 cached tokens × 32 dims', b: 'index queries: 32 dims × 8 heads', c: 'q·k per (token, head) → ReLU × w(head), summed over heads' },
  };
  const info = document.createElement('div');
  info.className = 'sp-rates';
  info.style.color = '#e6e9e3';
  P.body.append(row(slider('lane', 0, 31, 1, st.lane, (v) => { st.lane = v; place(); })),
    row(sel([['smla', 'Role: sparse-MLA QK (FlashInfer)'], ['idx', 'Role: indexer logits (DeepGEMM SM120)']], st.role, (v) => { st.role = v; place(); })), info);

  function place() {
    const L = st.lane, g = L >> 2, t = L & 3;
    fragA().filter((e) => e.lane === L).forEach((e, i) => hA.setMatrixAt(i, M.compose(new THREE.Vector3(A_X, yOf(e.col), zOf(e.row)), Q, new THREE.Vector3(CELL * 0.5 + 0.5, PITCH * 0.5, CELL + 0.5))));
    fragB().filter((e) => e.lane === L).forEach((e, i) => hB.setMatrixAt(i, M.compose(new THREE.Vector3(xOf(e.col), yOf(e.row), B_Z), Q, new THREE.Vector3(CELL + 0.5, PITCH * 0.5, CELL * 0.5 + 0.5))));
    fragC().filter((e) => e.lane === L).forEach((e, i) => hC.setMatrixAt(i, M.compose(new THREE.Vector3(xOf(e.col), 0.6, zOf(e.row)), Q, new THREE.Vector3(CELL + 0.5, 1.8, CELL + 0.5))));
    [hA, hB, hC].forEach((m) => { m.instanceMatrix.needsUpdate = true; });
    const r = roles[st.role];
    info.innerHTML = `lane ${L}: g = lane>>2 = <b>${g}</b>, t = lane&3 = <b>${t}</b><br>
      <b>A</b> (${r.a}): rows ${g} and ${g + 8}, cols ${4 * t}–${4 * t + 3} and ${4 * t + 16}–${4 * t + 19} → 16 bytes in a0..a3<br>
      <b>B</b> (${r.b}): column ${g}, k rows ${4 * t}–${4 * t + 3} and ${4 * t + 16}–${4 * t + 19} → 8 bytes in b0..b1<br>
      <b>C</b> (${r.c}): (${g}, ${2 * t}), (${g}, ${2 * t + 1}), (${g + 8}, ${2 * t}), (${g + 8}, ${2 * t + 1}) → 4 FP32 in c0..c3<br>
      <span style="color:#9aa09a">Why the softmax needs only <code>shfl.xor</code> 1 and 2: a C row is spread over the 4 lanes with the same g. Block scales: thread-id-a picks which lane pair of each quad supplies SF_A; thread-id-b which lane supplies SF_B.</span>`;
  }
  place();

  return {
    get active() { return st.on && ctx.current() === 'mma'; },
    setEnabled(display, view) { st.on = !!display.sim && view === 'mma'; P.show(st.on); A.g.visible = st.on; },
    frame() { if (st.on) A.sync(); },
  };
}
