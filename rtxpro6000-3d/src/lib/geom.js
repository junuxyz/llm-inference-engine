// Small geometry helpers shared by the tray-level assemblies.
import * as THREE from 'three';
import { materials } from '../parts/materials.js';
import { makeCanvas, canvasTexture } from './util.js';

/** Box geometry with its base on y = 0 (most parts are built sitting on a surface). */
export function box(w, h, d) {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(0, h / 2, 0);
  return g;
}

export function mesh(geo, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(x, y, z);
  return m;
}
export function at(obj, x, y, z) {
  obj.position.set(x, y, z);
  return obj;
}
export function scaleUV(geo, s) {
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * s, uv.getY(i) * s);
  return geo;
}
export function rectPath(path, x, y, w, h) {
  path.moveTo(x - w / 2, y - h / 2);
  path.lineTo(x + w / 2, y - h / 2);
  path.lineTo(x + w / 2, y + h / 2);
  path.lineTo(x - w / 2, y + h / 2);
  path.lineTo(x - w / 2, y - h / 2);
  return path;
}
export function roundRectPath(path, x, y, w, h, r) {
  const x0 = x - w / 2, y0 = y - h / 2;
  path.moveTo(x0 + r, y0);
  path.lineTo(x0 + w - r, y0);
  path.quadraticCurveTo(x0 + w, y0, x0 + w, y0 + r);
  path.lineTo(x0 + w, y0 + h - r);
  path.quadraticCurveTo(x0 + w, y0 + h, x0 + w - r, y0 + h);
  path.lineTo(x0 + r, y0 + h);
  path.quadraticCurveTo(x0, y0 + h, x0, y0 + h - r);
  path.lineTo(x0, y0 + r);
  path.quadraticCurveTo(x0, y0, x0 + r, y0);
  return path;
}
/** Tube along a polyline with rounded bends. */
export function pipe(points, radius, mat, bend = 10) {
  const path = new THREE.CurvePath();
  const P = points.map((p) => new THREE.Vector3(...p));
  let prev = P[0].clone();
  for (let i = 1; i < P.length - 1; i++) {
    const a = P[i - 1], b = P[i], c = P[i + 1];
    const r = Math.min(bend, a.distanceTo(b) / 2, b.distanceTo(c) / 2);
    const p1 = b.clone().add(a.clone().sub(b).normalize().multiplyScalar(r));
    const p2 = b.clone().add(c.clone().sub(b).normalize().multiplyScalar(r));
    path.add(new THREE.LineCurve3(prev, p1));
    path.add(new THREE.QuadraticBezierCurve3(p1, b, p2));
    prev = p2;
  }
  path.add(new THREE.LineCurve3(prev, P[P.length - 1]));
  const segs = Math.max(24, Math.round(path.getLength() / 3));
  return new THREE.Mesh(new THREE.TubeGeometry(path, segs, radius, 14, false), mat);
}
export function screwHead(mat, r = 2.2, h = 1.2) {
  const g = new THREE.Group();
  g.add(mesh(new THREE.CylinderGeometry(r, r * 1.05, h, 20), mat, 0, h / 2, 0));
  const slot = mesh(box(r * 1.1, 0.3, r * 0.35), materials().screwBlack, 0, h - 0.15, 0);
  slot.rotation.y = 0.6;
  g.add(slot);
  const slot2 = slot.clone();
  slot2.rotation.y = 0.6 + Math.PI / 2;
  g.add(slot2);
  return g;
}
export function labelTexture(lines, { w = 512, h = 160, bg = '#e9e7e1', ink = '#1b1b1b', size = 36 } = {}) {
  const c = makeCanvas(w, h);
  const x = c.getContext('2d');
  x.fillStyle = bg; x.fillRect(0, 0, w, h);
  x.fillStyle = ink;
  x.textBaseline = 'top';
  lines.forEach((l, i) => {
    x.font = `${i === 0 ? 700 : 500} ${i === 0 ? size : size * 0.62}px Helvetica, Arial, sans-serif`;
    x.fillText(l, 18, 14 + i * size * 0.95);
  });
  // fake barcode
  for (let i = 0; i < 70; i++) {
    const bw = 1 + ((i * 7919) % 4);
    x.fillRect(w - 200 + i * 2.6, h - 50, bw, 36);
  }
  return canvasTexture(c);
}

