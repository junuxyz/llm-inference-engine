// Board-level components: connectors, port cages, heatsinks, fans, DIMMs, inductors, standoffs, and
// an instancing helper used for the thousands of passives that populate the boards.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { materials } from './materials.js';
import { box, dramPackage } from './chips.js';
import { makeCanvas, canvasTexture, tagPart, explode } from '../lib/util.js';
import { markedTop } from '../textures/surfaces.js';

// ----------------------------------------------------------------------------------------------
// Instancing
// ----------------------------------------------------------------------------------------------
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);

export class InstancedSet {
  /** geometry must be a unit-sized shape with its base on y=0. */
  constructor(geometry, material, { id, label, info } = {}) {
    this.geometry = geometry;
    this.material = material;
    this.items = [];
    this.meta = { id, label, info };
  }
  add(x, y, z, w, h, d, rot = 0) {
    this.items.push([x, y, z, w, h, d, rot]);
  }
  build() {
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, this.items.length);
    this.items.forEach(([x, y, z, w, h, d, rot], i) => {
      _q.setFromAxisAngle(_up, rot);
      _m.compose(_p.set(x, y, z), _q, _s.set(w, h, d));
      mesh.setMatrixAt(i, _m);
    });
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.computeBoundingBox();
    if (this.meta.id) tagPart(mesh, this.meta.id, this.meta.label, this.meta.info, { prov: this.meta.prov || 'illustrative', src: this.meta.src });
    return mesh;
  }
}

export const unitBox = () => box(1, 1, 1);
export const unitRounded = (r = 0.12) => {
  const g = new RoundedBoxGeometry(1, 1, 1, 2, r);
  g.translate(0, 0.5, 0);
  return g;
};

// ----------------------------------------------------------------------------------------------
// Connector textures
// ----------------------------------------------------------------------------------------------
function contactRowsTexture(rows = 4, pins = 90) {
  const w = 1024, h = 256;
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#121212';
  ctx.fillRect(0, 0, w, h);
  const rowH = h / rows;
  for (let r = 0; r < rows; r++) {
    ctx.fillStyle = '#050505';
    ctx.fillRect(8, r * rowH + rowH * 0.18, w - 16, rowH * 0.64);
    for (let p = 0; p < pins; p++) {
      const x = 12 + p * ((w - 24) / pins);
      ctx.fillStyle = '#e8c070';
      ctx.fillRect(x, r * rowH + rowH * 0.25, (w - 24) / pins * 0.45, rowH * 0.5);
    }
  }
  return canvasTexture(c);
}
function contactRowsRM(rows = 4, pins = 90) {
  const w = 1024, h = 256;
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgb(0,140,0)';
  ctx.fillRect(0, 0, w, h);
  const rowH = h / rows;
  for (let r = 0; r < rows; r++)
    for (let p = 0; p < pins; p++) {
      const x = 12 + p * ((w - 24) / pins);
      ctx.fillStyle = 'rgb(0,60,255)';
      ctx.fillRect(x, r * rowH + rowH * 0.25, (w - 24) / pins * 0.45, rowH * 0.5);
    }
  return canvasTexture(c, { srgb: false });
}

let connMats = null;
function connectorMats() {
  if (connMats) return connMats;
  const M = materials();
  connMats = {
    edgeTop: new THREE.MeshStandardMaterial({ map: contactRowsTexture(3, 80), roughnessMap: contactRowsRM(3, 80), metalnessMap: contactRowsRM(3, 80), metalness: 1, roughness: 1 }),
    arrow: new THREE.MeshStandardMaterial({ map: arrowTexture(), roughness: 0.6, transparent: true }),
    body: M.lcpBlack,
  };
  return connMats;
}
function arrowTexture() {
  const c = makeCanvas(64, 128);
  const x = c.getContext('2d');
  x.fillStyle = '#e8e6df';
  x.beginPath(); x.moveTo(32, 6); x.lineTo(54, 40); x.lineTo(40, 40); x.lineTo(40, 122); x.lineTo(24, 122); x.lineTo(24, 40); x.lineTo(10, 40); x.closePath(); x.fill();
  return canvasTexture(c);
}

/** Low-profile high-density connector (cabled PCIe to the host, board-to-board). */
export function edgeConnector(width = 60, { id = 'connector', label = 'Board connector', info = 'High-density board-to-board or cable connector.', lift = [0, 18, -20] } = {}) {
  const C = connectorMats();
  const M = materials();
  const g = new THREE.Group();
  const D = 22, H = 5.5;
  const sides = C.body;
  const body = new THREE.Mesh(box(width, H, D), [sides, sides, C.edgeTop, sides, sides, sides]);
  g.add(body);
  // alignment blocks at both ends
  for (const sx of [-1, 1]) {
    const b = new THREE.Mesh(box(3.2, H + 1.6, 8), C.body);
    b.position.set(sx * (width / 2 + 1.4), 0, -D / 2 + 5);
    g.add(b);
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 3, 12), M.nickel);
    pin.position.set(sx * (width / 2 + 1.4), H + 2.6, -D / 2 + 5);
    g.add(pin);
  }
  if (id) tagPart(g, id, label, info, { prov: 'illustrative' });
  if (lift) explode(g, ...lift);
  return g;
}

// ----------------------------------------------------------------------------------------------
// Port cage (pluggable network / interconnect cable, QSFP/OSFP/SFP-style)
// ----------------------------------------------------------------------------------------------
/** Metal cage with a dark port mouth facing +z. Base on y=0, mouth at z = +depth/2. */
/** Cage connector (QSFP/OSFP/SFP-style network or interconnect port). Alias: iciPort. */
export function cagePort({ w = 15, h = 10, depth = 34, label = 'Port cage', info = 'Cage connector for a pluggable cable or transceiver.' } = {}) {
  const M = materials();
  const C = connectorMats();
  const g = new THREE.Group();
  // cage: 4 walls + back so the mouth reads as a hole
  const t = 0.5;
  for (const [ww, hh, dd, x, y, z] of [
    [w, t, depth, 0, h - t, 0], [w, t, depth, 0, 0, 0], [t, h, depth, -w / 2 + t / 2, 0, 0], [t, h, depth, w / 2 - t / 2, 0, 0], [w, h, t, 0, 0, -depth / 2],
  ]) {
    const m = new THREE.Mesh(box(ww, hh, dd), M.nickelMatte);
    m.position.set(x, y, z);
    g.add(m);
  }
  const mouth = new THREE.Mesh(box(w - 1.2, h - 1.2, depth - 2), M.portDark);
  mouth.position.set(0, 0.6, -1);
  g.add(mouth);
  // paddle-card tongue with contacts
  const tongue = new THREE.Mesh(box(w * 0.6, 0.8, 8), [C.body, C.body, C.edgeTop, C.body, C.body, C.body]);
  tongue.position.set(0, h / 2 - 0.4, depth / 2 - 10);
  g.add(tongue);
  // EMI fingers along the mouth
  for (let i = 0; i < 7; i++) {
    const f = new THREE.Mesh(box(1.2, 0.4, 2.4), M.nickel);
    f.position.set(-w / 2 + 1.6 + i * ((w - 3.2) / 6), h, depth / 2 - 1.5);
    g.add(f);
  }
  tagPart(g, 'cage-port', label, info, { prov: 'illustrative' });
  return g;
}

export const iciPort = cagePort;

// ----------------------------------------------------------------------------------------------
// Air cooling: finned heatsinks and fans
// ----------------------------------------------------------------------------------------------
/**
 * Finned heatsink, fins running along z (front-to-back airflow). Copper base with heat pipes,
 * aluminium fin stack. Base on y=0.
 */
export function heatsink(w = 84, d = 72, h = 55, { fins = 30, base = 4, label = 'Heatsink', info = '', id = 'heatsink' } = {}) {
  const M = materials();
  const g = new THREE.Group();
  const plate = new THREE.Mesh(new RoundedBoxGeometry(w, base, d, 2, 0.6), M.copper);
  plate.position.y = base / 2;
  g.add(plate);
  const t = 0.45, pitch = (w - 2) / fins;
  for (let i = 0; i < fins; i++) {
    const f = new THREE.Mesh(box(t, h - base - 3, d), M.fin);
    f.position.set(-w / 2 + 1 + pitch * (i + 0.5), base, 0);
    g.add(f);
  }
  // heat pipes crossing the fin stack; end plates hold the fins together
  for (const sx of [-1, 1]) {
    const ep = new THREE.Mesh(box(1.2, h - base - 3, d), M.fin);
    ep.position.set(sx * (w / 2 - 0.6), base, 0);
    g.add(ep);
  }
  for (const z of [-d / 3, 0, d / 3]) {
    const hp = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.6, w + 2, 18), M.copper);
    hp.rotation.z = Math.PI / 2;
    hp.position.set(0, base + (h - base) * 0.55, z);
    g.add(hp);
  }
  // spring screws at the corners
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const sc = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 5, 16), M.screw);
    sc.position.set(sx * (w / 2 - 3), base + 2.5, sz * (d / 2 + 2.6));
    g.add(sc);
    const ear = new THREE.Mesh(box(8, 1.6, 6), M.copperDark);
    ear.position.set(sx * (w / 2 - 3), 0, sz * (d / 2 + 2));
    g.add(ear);
  }
  if (id) tagPart(g, id, label, info, { prov: 'illustrative' });
  return g;
}

/** Twisted, tapered blade along +z (length), chord across x. */
function bladeGeo(len, chord, thick, twist) {
  const geo = new THREE.BoxGeometry(chord, thick, len, 1, 1, 8);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const z = pos.getZ(i), t = z / len + 0.5, a = twist * (t - 0.5);
    const x = pos.getX(i) * (1 - 0.35 * t), y = pos.getY(i);
    pos.setXYZ(i, x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a), z + len / 2);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Axial fan. axis 'z' (default): stands upright blowing along z, square frame, base on y = 0.
 * axis 'y': lies flat facing up (GPU-style cooler on a heatsink), base on y = 0.
 * frame false drops the square frame (open GPU fans keep a thin tip ring).
 */
export function fan(size = 80, depth = 38, { frame = true, blades = 7, axis = 'z', material = null } = {}) {
  const M = materials();
  const m = material || M.fanBlack;
  const R = size / 2, D = depth;
  const g = new THREE.Group(); // centred on the origin, axis z
  if (frame) {
    const s = new THREE.Shape();
    const r0 = R * 0.12, x0 = -R, y0 = -R;
    s.moveTo(x0 + r0, y0); s.lineTo(R - r0, y0); s.quadraticCurveTo(R, y0, R, y0 + r0); s.lineTo(R, R - r0);
    s.quadraticCurveTo(R, R, R - r0, R); s.lineTo(x0 + r0, R); s.quadraticCurveTo(x0, R, x0, R - r0); s.lineTo(x0, y0 + r0); s.quadraticCurveTo(x0, y0, x0 + r0, y0);
    const hole = new THREE.Path(); hole.absarc(0, 0, R * 0.94, 0, Math.PI * 2, true); s.holes.push(hole);
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) { const h = new THREE.Path(); h.absarc(sx * R * 0.82, sy * R * 0.82, R * 0.07, 0, Math.PI * 2, true); s.holes.push(h); }
    const geo = new THREE.ExtrudeGeometry(s, { depth: D, bevelEnabled: true, bevelThickness: Math.min(0.6, D * 0.04), bevelSize: Math.min(0.6, D * 0.04), bevelSegments: 2, curveSegments: 32 });
    geo.translate(0, 0, -D / 2);
    g.add(new THREE.Mesh(geo, m));
    for (let i = 0; i < 4; i++) {
      const st = new THREE.Mesh(new THREE.BoxGeometry(Math.max(1, R * 0.06), R * 0.62, Math.max(1, D * 0.12)), m);
      st.geometry.translate(0, R * 0.31 + R * 0.26, 0);
      st.position.z = -D * 0.44;
      st.rotation.z = (i / 4) * Math.PI * 2 + Math.PI / 4;
      g.add(st);
    }
  } else g.add(new THREE.Mesh(new THREE.TorusGeometry(R * 0.97, Math.max(0.5, R * 0.02), 8, 64), m));
  const hubR = R * 0.32;
  g.add(new THREE.Mesh(new THREE.CylinderGeometry(hubR, hubR, D * 0.7, 40).rotateX(Math.PI / 2), m));
  const cap = new THREE.Mesh(new THREE.CircleGeometry(hubR * 0.9, 40), M.screwBlack);
  cap.position.z = D * 0.35 + 0.05;
  g.add(cap);
  const bg = bladeGeo(R * 0.6, Math.min(R * 0.55, (2 * Math.PI * R * 0.6) / blades * 1.1), Math.max(0.5, R * 0.02), 0.9);
  for (let i = 0; i < blades; i++) {
    const arm = new THREE.Group();
    const blade = new THREE.Mesh(bg, m);
    blade.rotation.x = -Math.PI / 2;
    blade.rotation.y = 0.55;
    blade.position.y = hubR * 0.9;
    arm.add(blade);
    arm.rotation.z = (i / blades) * Math.PI * 2;
    g.add(arm);
  }
  const out = new THREE.Group();
  if (axis === 'y') { g.rotation.x = -Math.PI / 2; g.position.y = D / 2; } else g.position.y = R;
  out.add(g);
  return out;
}

// ----------------------------------------------------------------------------------------------
// DDR DIMM (standing in its slot, long axis along z)
// ----------------------------------------------------------------------------------------------
let dimmMats = null;
export function dimm() {
  const M = materials();
  if (!dimmMats) dimmMats = {
    chip: new THREE.MeshStandardMaterial({ map: markedTop({ w: 256, h: 200, lines: ['DRAM', 'MODEL'], size: 34, ink: 'rgba(170,170,170,0.45)' }), roughness: 0.62 }),
    pcb: new THREE.MeshPhysicalMaterial({ color: '#1f4a35', roughness: 0.5, clearcoat: 0.3 }),
  };
  const g = new THREE.Group();
  const L = 133, H = 31, T = 1.2;
  // slot
  g.add(new THREE.Mesh(box(6, 6, L + 10), M.lcpBlack));
  for (const sz of [-1, 1]) {
    const latch = new THREE.Mesh(box(6.4, 12, 4), M.nylonWhite);
    latch.position.set(0, 0, sz * (L / 2 + 5));
    g.add(latch);
  }
  const pcb = new THREE.Mesh(box(T, H, L), [M.pcbEdge, M.pcbEdge, M.pcbEdge, M.pcbEdge, dimmMats.pcb, dimmMats.pcb]);
  pcb.material = dimmMats.pcb;
  pcb.position.y = 3;
  g.add(pcb);
  for (const sx of [-1, 1])
    for (let i = 0; i < 5; i++) {
      const c = dramPackage(9, 11);
      c.material = dimmMats.chip;
      c.rotation.z = sx * Math.PI / 2;
      c.position.set(sx * T / 2, 3 + H * 0.55, -L / 2 + 14 + i * 26);
      g.add(c);
    }
  // gold fingers line
  const gf = new THREE.Mesh(box(T + 0.1, 3, L - 4), M.goldPad);
  gf.position.y = 3;
  g.add(gf);
  tagPart(g, 'dimm', 'Memory module', 'Illustrative DIMM in its slot.', { prov: 'illustrative' });
  explode(g, 0, 40, 0);
  return g;
}

// ----------------------------------------------------------------------------------------------
// Inductors, standoffs, small ICs
// ----------------------------------------------------------------------------------------------
const inductorTopCache = new Map();
export function inductor(w = 15, h = 8, d = 15, label = 'R15') {
  const M = materials();
  if (!inductorTopCache.has(label))
    inductorTopCache.set(label, new THREE.MeshStandardMaterial({
      map: markedTop({ w: 256, h: 256, bg: '#56585a', lines: [label, '2531'], size: 44, ink: 'rgba(30,30,30,0.6)', dot: false }),
      roughness: 0.75, metalness: 0.1,
    }));
  const g = new THREE.Group();
  const body = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.7), M.ferrite);
  body.position.y = h / 2 + 0.15;
  g.add(body);
  const top = new THREE.Mesh(new THREE.PlaneGeometry(w - 1.4, d - 1.4), inductorTopCache.get(label));
  top.rotation.x = -Math.PI / 2;
  top.position.y = h + 0.16;
  g.add(top);
  // copper terminations visible at the base
  for (const sx of [-1, 1]) {
    const t = new THREE.Mesh(box(1.2, 2, d * 0.7), M.copperDark);
    t.position.set(sx * (w / 2 + 0.2), 0, 0);
    g.add(t);
  }
  return g;
}

export function standoff() {
  const M = materials();
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.CylinderGeometry(3.4, 3.4, 0.6, 28), M.screwBlack);
  base.position.y = 0.3;
  g.add(base);
  const head = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.8, 2.4, 28), M.screwBlack);
  head.position.y = 1.8;
  g.add(head);
  const rec = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 0.2, 6), M.rubberBlack);
  rec.position.y = 3.05;
  g.add(rec);
  return g;
}

const icMatCache = new Map();
export function ic(w, h, d, lines = [], { bga = false } = {}) {
  const M = materials();
  const key = lines.join('|') + w + 'x' + d;
  if (!icMatCache.has(key))
    icMatCache.set(key, new THREE.MeshStandardMaterial({
      map: markedTop({ w: 256, h: Math.round(256 * (d / w)), lines, size: 30, seed: lines.length + w }),
      roughness: 0.6,
    }));
  const s = M.moldBlack;
  const m = new THREE.Mesh(box(w, h, d), [s, s, icMatCache.get(key), s, s, s]);
  if (bga) m.position.y = 0.4;
  return m;
}

export function whiteConnector() {
  const M = materials();
  const g = new THREE.Group();
  const b = new THREE.Mesh(box(6, 5.5, 4.5), M.nylonWhite);
  g.add(b);
  const hole = new THREE.Mesh(box(4.4, 0.3, 2.6), M.portDark);
  hole.position.y = 5.4;
  g.add(hole);
  return g;
}
