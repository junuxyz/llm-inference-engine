// Chip packages (electronics kit). All dimensions in millimetres; packages sit on y=0 (board
// surface), centred on x/z. Every dimension here is a modelling default: replace with measured or
// published values, and mark parts prov: 'illustrative' when you cannot.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { materials } from './materials.js';
import { floorplanTexture, markedDie, smallDie, lidTexture, substrateTexture, hbmTexture } from '../textures/silicon.js';
import { tagPart, explode } from '../lib/util.js';

const box = (w, h, d) => {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(0, h / 2, 0);
  return g;
};

/** A rectangular frame (ring) of given outer/inner size made of 4 bars. */
function frame(outerW, outerD, bar, height, mat, y = 0) {
  const g = new THREE.Group();
  const add = (w, d, x, z) => {
    const m = new THREE.Mesh(box(w, height, d), mat);
    m.position.set(x, y, z);
    g.add(m);
  };
  add(outerW, bar, 0, -outerD / 2 + bar / 2);
  add(outerW, bar, 0, outerD / 2 - bar / 2);
  add(bar, outerD - bar * 2, -outerW / 2 + bar / 2, 0);
  add(bar, outerD - bar * 2, outerW / 2 - bar / 2, 0);
  return g;
}

function dieMaterial(tex, { iridescence = 0.55, rough = 0.16 } = {}) {
  return new THREE.MeshPhysicalMaterial({
    map: tex,
    color: '#ffffff',
    metalness: 0.35,
    roughness: rough,
    iridescence,
    iridescenceIOR: 1.7,
    iridescenceThicknessRange: [180, 520],
    clearcoat: 0.6,
    clearcoatRoughness: 0.08,
    specularIntensity: 1,
  });
}

/** Box where only the top face gets `topMat`, sides get `sideMat`. */
function topMesh(w, h, d, topMat, sideMat) {
  const mats = [sideMat, sideMat, topMat, sideMat, sideMat, sideMat];
  return new THREE.Mesh(box(w, h, d), mats);
}

/**
 * 2.5D package: one compute die plus memory stacks on an interposer, stiffener ring, optional lid,
 * and optional hoverable floorplan blocks over the die. All sizes in mm; base on y = 0.
 *
 *   o.sub      { w, d, t }               organic substrate
 *   o.die      { w, d, id, label, info, prov, src }
 *   o.stacks   [{ x, z, w, d, id, label, info, prov, src }]  memory stacks (die-relative x/z)
 *   o.regions  [{ id, label, info, u, v, w, h, style, hue }] floorplan blocks in normalised die
 *              coordinates (see textures/silicon.js floorplanTexture); omit for a plain die
 *   o.lid      { w, d, h, text } | null
 *   o.key      cache key for the die textures (one per distinct floorplan)
 *
 * Returns the group plus heights: { group, LID_TOP, DIE_TOP }. Names the die '<key>-die', the
 * lid '<key>-lid' and the region group '<key>-regions' (all userData.keep) so toggles can find them.
 */
export function chipletPackage(o) {
  const M = materials();
  const { sub = { w: 48, d: 48, t: 1.4 }, die = { w: 20, d: 20 }, stacks = [], regions = null, lid = { w: 42, d: 42, h: 2.2 }, key = 'pkg' } = o;
  const ST = sub.t, STIFF_H = 1.5, dieH = 0.78;
  const g = new THREE.Group();
  const subMat = new THREE.MeshPhysicalMaterial({ map: substrateTexture({ w: 640, h: 640, seed: 6 }), roughness: 0.45, metalness: 0.1, clearcoat: 0.35, clearcoatRoughness: 0.3 });
  g.add(topMesh(sub.w, ST, sub.d, subMat, M.pcbEdge));
  g.add(frame(sub.w - 0.6, sub.d - 0.6, Math.min(sub.w, sub.d) * 0.09, STIFF_H, M.stiffenerGold, ST));

  // interposer spans the die and stacks
  let x0 = -die.w / 2, x1 = die.w / 2, z0 = -die.d / 2, z1 = die.d / 2;
  for (const s of stacks) { x0 = Math.min(x0, s.x - s.w / 2); x1 = Math.max(x1, s.x + s.w / 2); z0 = Math.min(z0, s.z - s.d / 2); z1 = Math.max(z1, s.z + s.d / 2); }
  const ip = new THREE.Mesh(box(x1 - x0 + 2, 0.6, z1 - z0 + 2), M.interposer);
  ip.position.set((x0 + x1) / 2, ST, (z0 + z1) / 2);
  if (stacks.length) tagPart(ip, 'interposer', 'Interposer', 'Silicon wiring layer between the die and its memory stacks.', { prov: o.interposerProv || 'illustrative' });
  g.add(ip);

  const top = ST + 0.6;
  const mats = dieMaterials(key, regions);
  const d = new THREE.Mesh(box(die.w, dieH, die.d), mats.marked);
  d.name = `${key}-die`;
  d.userData.keep = true;
  d.position.y = top;
  tagPart(d, die.id || 'die', die.label || 'Die', die.info || '', { prov: die.prov, src: die.src });
  if (regions) {
    const rg = new THREE.Group();
    rg.name = `${key}-regions`;
    rg.userData.keep = true;
    rg.visible = false;
    for (const r of regions) {
      const m = new THREE.Mesh(box(r.w * die.w, 0.05, r.h * die.d), REGION_MAT);
      m.position.set((r.u + r.w / 2 - 0.5) * die.w, dieH, (r.v + r.h / 2 - 0.5) * die.d);
      tagPart(m, r.id, r.label, r.info || '', { prov: r.prov || 'illustrative', src: r.src });
      rg.add(m);
    }
    d.add(rg);
  }
  g.add(d);

  if (stacks.length) {
    const sm = new THREE.MeshPhysicalMaterial({ map: hbmTexture(), roughness: 0.3, metalness: 0.15, clearcoat: 0.3, clearcoatRoughness: 0.2 });
    const sg = new THREE.Group();
    for (const s of stacks) {
      const h = new THREE.Mesh(box(s.w, dieH, s.d), sm);
      h.position.set(s.x, top, s.z);
      tagPart(h, s.id || 'memory-stack', s.label || 'Memory stack', s.info || '', { prov: s.prov || 'illustrative', src: s.src });
      sg.add(h);
    }
    explode(sg, 0, 11, 0);
    g.add(sg);
  }

  let LID_TOP = top + dieH;
  if (lid) {
    const L = new THREE.Group();
    L.name = `${key}-lid`;
    L.userData.keep = true;
    const lm = new THREE.Mesh(new RoundedBoxGeometry(lid.w, lid.h, lid.d, 3, 0.9), M.nickel);
    lm.position.y = ST + STIFF_H + lid.h / 2;
    L.add(lm);
    const mark = new THREE.Mesh(new THREE.PlaneGeometry(lid.w - 3, lid.d - 3), new THREE.MeshPhysicalMaterial({ map: lidTexture(3, lid.text || ''), metalness: 1, roughness: 0.32, roughnessMap: M.nickel.roughnessMap }));
    mark.rotation.x = -Math.PI / 2;
    mark.position.y = ST + STIFF_H + lid.h + 0.01;
    L.add(mark);
    tagPart(L, 'lid', 'Package lid', 'Heat spreader over the die. Toggle it off to see the silicon.', { prov: o.lidProv || 'illustrative' });
    explode(L, 0, 26, 0);
    g.add(L);
    LID_TOP = ST + STIFF_H + lid.h;
  }
  explode(d, 0, 7, 0);
  return { group: g, LID_TOP, DIE_TOP: top + dieH };
}

// Hover targets for floorplan blocks: never drawn (material.visible = false) but still raycast.
const REGION_MAT = new THREE.MeshBasicMaterial({ visible: false });

const dieMatCache = new Map();
/** Two looks per die: polished backside (as fitted) or the floorplan diagram. Swap .material on '<key>-die'. */
export function dieMaterials(key, regions = null) {
  if (!dieMatCache.has(key)) {
    const plan = regions ? floorplanTexture(key, regions) : smallDie(key.length * 7, 190, 280);
    dieMatCache.set(key, {
      marked: dieMaterial(markedDie(key, plan), { iridescence: 0.08, rough: 0.1 }),
      floorplan: dieMaterial(plan, { iridescence: 0.35 }),
    });
  }
  return dieMatCache.get(key);
}

/** Host server CPU: large lidded package in a socket with a retention frame. */
export function hostCPU() {
  const M = materials();
  const g = new THREE.Group();
  const subMat = new THREE.MeshPhysicalMaterial({
    map: substrateTexture({ w: 640, h: 720, color: '#1d5f4a', capColor: '#d6c38a', ring: 0.06, seed: 12 }),
    roughness: 0.4, metalness: 0.05, clearcoat: 0.4,
  });
  // socket + load frame
  g.add(new THREE.Mesh(box(82, 3, 98), M.lcpBlack));
  const lf = frame(90, 104, 6, 2.2, M.steelDark, 3);
  g.add(lf);
  const sub = topMesh(72, 1.6, 76, subMat, M.pcbEdge);
  sub.position.y = 3;
  g.add(sub);
  const lid = new THREE.Mesh(new RoundedBoxGeometry(62, 3.4, 66, 2, 1), M.nickel);
  lid.position.y = 4.6 + 1.7;
  g.add(lid);
  return g;
}

/** Generic smaller package (NIC, BMC, switch) with stiffener and exposed die. */
export function smallPackage({ size = 40, die = 18, dieD = null, stiffener = true, seed = 5, hue = [190, 280], subColor = '#1b1d1c', id = 'pkg', label = 'Package', info = '' } = {}) {
  const M = materials();
  const g = new THREE.Group();
  const subMat = new THREE.MeshPhysicalMaterial({
    map: substrateTexture({ w: 512, h: 512, color: subColor, ring: 0.12, seed }),
    roughness: 0.45, metalness: 0.1, clearcoat: 0.3,
  });
  g.add(topMesh(size, 1.2, size, subMat, M.pcbEdge));
  if (stiffener) g.add(frame(size - 0.6, size - 0.6, size * 0.09, 1.0, M.stiffenerGold, 1.2));
  const d = new THREE.Mesh(box(die, 0.75, dieD ?? die), dieMaterial(smallDie(seed, hue[0], hue[1])));
  d.position.y = 1.2;
  g.add(d);
  tagPart(g, id, label, info);
  return g;
}

/** DRAM package (DIMMs, BMC memory). */
export function dramPackage(w = 10, d = 12) {
  const M = materials();
  return new THREE.Mesh(box(w, 1.1, d), M.moldBlack);
}

export { box, frame, topMesh, dieMaterial };
