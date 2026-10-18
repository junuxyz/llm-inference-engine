// App shell: views, toggles, exploded view, hover/pin annotations, guided tours, render loop.
// Everything subject-specific lives in src/views.js (and the builders / tours it points to).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { createStudio } from './scene/studio.js';
import { APP, VIEWS, TOGGLES, createOverlays } from './views.js';
import { easeInOut } from './lib/util.js';
import { createAnnotator, partOf, isShown } from './annotations/annotator.js';
import { createFocus } from './annotations/focus.js';
import { createTour } from './tour/tour.js';
import { audit } from './lib/audit.js';
import { createManual } from './ui/manual.js';
import { createStory } from './story/shell.js';

const container = document.getElementById('viewport');
const studio = createStudio(container);
const { renderer, scene, camera, composer } = studio;
// clicking a part dims everything else in the view (see src/annotations/focus.js)
const focus = createFocus({ invalidate: () => { overlayDirty = true; invalidate(); } });
const annotator = createAnnotator({ renderer, camera, onPin: (t, root) => focus.set(t, root) });

// The post-processed frame is kept in a render target so the animated overlay (pathways, tours,
// simulations) can be redrawn every frame without re-rendering the expensive scene.
composer.renderToScreen = false;
const blit = new FullScreenQuad(new THREE.ShaderMaterial({
  uniforms: { tDiffuse: { value: null } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: `uniform sampler2D tDiffuse; varying vec2 vUv;
    void main(){ gl_FragColor = vec4(texture2D(tDiffuse, vUv).rgb, 1.0); }`,
  depthTest: false, depthWrite: false,
}));

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI; // the model floats, so viewing from below is allowed
controls.minDistance = 0.5;
controls.maxDistance = 600;

const $ = (id) => document.getElementById(id);
const VIEW_KEYS = Object.keys(VIEWS);

// ---- UI built from the config ----
document.title = APP.title;
$('loading-text').textContent = APP.loading || 'Assembling…';
$('views').replaceChildren(...VIEW_KEYS.map((k) => {
  const b = document.createElement('button');
  b.dataset.view = k;
  b.textContent = VIEWS[k].label || k;
  return b;
}));
for (const [k, t] of Object.entries(TOGGLES)) {
  const row = document.createElement('label');
  row.className = 'row toggle';
  row.dataset.toggle = k;
  row.innerHTML = `<input id="t-${k}" type="checkbox" ${t.default ? 'checked' : ''}/><span></span>`;
  row.querySelector('span').textContent = t.label;
  $('toggles').append(row);
}
function fillSourceNote(v) {
  const note = $('source-note');
  const n = v.note || APP.note;
  note.hidden = !n;
  if (!n) return;
  note.querySelector('summary').textContent = n.summary;
  note.querySelector('.sn-body').innerHTML = n.html; // authored in views.js, not user input
}

// ---- views ----
const roots = {};
let current = null;
let explodeT = 0;
const explodables = new Map(); // object -> {base: Vector3, off: Vector3}

function registerExplodables(root) {
  root.traverse((o) => {
    const e = o.userData.explode;
    if (e && !explodables.has(o)) explodables.set(o, { base: o.position.clone(), off: new THREE.Vector3(...e) });
  });
}
function applyExplode() {
  const t = easeInOut(explodeT);
  for (const [o, { base, off }] of explodables) o.position.copy(base).addScaledVector(off, t);
}

function build(name) {
  if (roots[name]) return roots[name];
  const g = new THREE.Group();
  // models are authored in model units (default mm); scene is cm. Views may override (µm, m...)
  g.scale.setScalar(VIEWS[name].unit ?? APP.unit ?? 0.1);
  g.add(VIEWS[name].build());
  registerExplodables(g);
  scene.add(g);
  roots[name] = g;
  return g;
}

// Presets are authored for a ~4:3 landscape screen. On narrower (portrait) screens, pull the camera
// back along the same direction so the model still fits horizontally.
// The story column covers part of the canvas; the camera's view offset re-centres the stage in
// the visible part, and presets pull back for the visible aspect, not the window's.
const inset = { left: 0, bottom: 0, top: 0 };
function applyInset() {
  const W = innerWidth, H = innerHeight;
  if (inset.left || inset.bottom) camera.setViewOffset(W, H, -inset.left / 2, (inset.bottom - inset.top) / 2, W, H);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  invalidate();
}
function preset(p) {
  const vis = Math.max(0.3, (innerWidth - inset.left) / Math.max(1, innerHeight - inset.bottom));
  const k = Math.max(1, (1.33 / vis) * 0.8) * (inset.bottom ? 1.15 : 1);
  const target = new THREE.Vector3(...p.target);
  const pos = new THREE.Vector3(...p.pos).sub(target).multiplyScalar(k).add(target);
  return { pos: pos.toArray(), target: p.target };
}

let tween = null;
function flyTo(p, dur = 1.2) {
  const from = { pos: camera.position.clone(), target: controls.target.clone() };
  const to = { pos: new THREE.Vector3(...p.pos), target: new THREE.Vector3(...p.target) };
  tween = { from, to, t0: performance.now(), dur: dur * 1000 };
}
function stepTween(now) {
  if (!tween) return;
  const k = Math.min(1, (now - tween.t0) / tween.dur);
  const e = easeInOut(k);
  camera.position.lerpVectors(tween.from.pos, tween.to.pos, e);
  controls.target.lerpVectors(tween.from.target, tween.to.target, e);
  if (k >= 1) tween = null;
}

function setView(name, { instant = false } = {}) {
  annotator.unpin();
  annotator.reindex();
  current = name;
  const v = VIEWS[name];
  for (const [k, r] of Object.entries(roots)) r.visible = k === name;
  build(name).visible = true;
  $('view-title').textContent = v.title;
  fillSourceNote(v);
  document.querySelectorAll('[data-toggle]').forEach((el) => { el.hidden = !(v.toggles || []).includes(el.dataset.toggle); });
  camera.near = v.near ?? 0.3;
  camera.far = v.far ?? 2000;
  camera.updateProjectionMatrix();
  studio.floor.position.y = v.floor ?? -10;
  document.querySelectorAll('[data-view]').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  applyToggles();
  applyExplode();
  invalidate({ shadows: true });
  // keep the shadow frustum tight around the visible model for crisp shadows
  const s = v.shadow ?? 40;
  const sc = studio.key.shadow.camera;
  sc.left = -s; sc.right = s; sc.top = s; sc.bottom = -s;
  sc.updateProjectionMatrix();
  if (instant) {
    const h = preset(v.cams.hero);
    camera.position.set(...h.pos);
    controls.target.set(...h.target);
  } else flyTo(preset(v.cams.hero));
}

// ---- toggles ----
const smallScreen = matchMedia('(max-width: 720px), (max-height: 500px)');
$('controls').open = !smallScreen.matches;
const display = Object.fromEntries(Object.entries(TOGGLES).map(([k, t]) => [k, !!t.default]));
const ctx = { roots, scene, display, current: () => current, flyTo: (p) => flyTo(preset(p)), overlay: annotator.overlay };
const overlays = createOverlays ? createOverlays(ctx) : [];
for (const k of Object.keys(display)) $(`t-${k}`).addEventListener('change', (e) => {
  display[k] = e.target.checked;
  TOGGLES[k].onChange?.(display, current); // e.g. a simulation that needs a cover removed
  syncCheckboxes();
  applyToggles();
});
function syncCheckboxes() { for (const k of Object.keys(display)) $(`t-${k}`).checked = display[k]; }
function applyToggles() {
  for (const [k, t] of Object.entries(TOGGLES)) for (const r of Object.values(roots)) t.apply?.(r, display[k], display);
  for (const o of overlays) o.setEnabled?.(display, current);
  annotator.refresh();
  focus.refresh();
  invalidate({ shadows: true });
}
$('explode').addEventListener('input', (e) => { explodeT = +e.target.value; applyExplode(); annotator.refresh(); tour.refresh(); invalidate({ shadows: true }); });
document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => {
  if (b.dataset.view !== current) setView(b.dataset.view);
}));

// ---- guided tour (see src/tour) ----
const tour = createTour({
  camera,
  overlay: annotator.overlay,
  getRoot: () => roots[current],
  getView: () => current,
  setView: (name) => { if (name !== current) setView(name, { instant: true }); },
  getDisplay: () => ({ ...display }),
  setDisplay: (d) => { Object.assign(display, d); syncCheckboxes(); applyToggles(); },
  flyTo,
  invalidate: () => { overlayDirty = true; invalidate({ shadows: true }); },
  onStep: () => setTourFocus(null),
  onTagClick: (targets) => setTourFocus(targets, { fromTag: true }),
  onModeChange: (guided) => {
    annotator.enabled = !guided; // right away, so a jump out of the tour can pin in the same tick
    setTourFocus(null);
    document.querySelectorAll('[data-mode]').forEach((b) => {
      const on = (b.dataset.mode === 'guided') === guided;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
  },
});
document.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => {
  if (b.dataset.mode === 'guided') { annotator.unpin(); tour.start(); }
  else tour.stop();
}));

// ---- hover / pin: connection pathways + callout (see src/annotations) ----
const ray = new THREE.Raycaster();
const mouse = new THREE.Vector2();
let mouseDirty = false, buttons = 0, downAt = null;
let overlayDirty = false;
const el = renderer.domElement;
el.addEventListener('pointermove', (e) => {
  mouse.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  buttons = e.buttons;
  mouseDirty = true;
});
el.addEventListener('pointerleave', () => { if (annotator.hover(null)) overlayDirty = true; });
el.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
el.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
  mouse.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  if (tour.active) setTourFocus(pick());
  else annotator.pin(pick(), roots[current]);
  overlayDirty = true;
});
/** In guided mode a click focuses a part (or a tag's parts) and names it, without leaving the tour. */
function setTourFocus(t, opts) {
  tour.setFocus(t, opts);
  focus.set(t, roots[current]);
  overlayDirty = true;
}
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && annotator.unpin()) overlayDirty = true; });

const faint = (o) => o.material?.transparent && o.material.opacity < 0.3;
function pick() {
  ray.setFromCamera(mouse, camera);
  const hits = ray.intersectObject(roots[current], true).filter((h) => isShown(h.object) && partOf(h.object));
  let h = hits[0];
  if (!h) return null;
  // A faint see-through shell (a glass case, a translucent layer) shouldn't swallow clicks meant
  // for the solid thing visible inside it.
  if (faint(h.object)) {
    const shells = [];
    for (const x of hits) {
      if (faint(x.object)) { shells.push(new THREE.Box3().setFromObject(partOf(x.object)).expandByScalar(-1e-3)); continue; }
      if (shells.some((b) => b.containsPoint(x.point))) h = x;
      break;
    }
  }
  const p = partOf(h.object);
  return p.isInstancedMesh && h.instanceId != null ? { obj: p, instanceId: h.instanceId } : { obj: p };
}
function updateHover() {
  annotator.enabled = !tour.active;
  if (!mouseDirty || !current || buttons) return;
  mouseDirty = false;
  if (annotator.hover(pick(), roots[current])) overlayDirty = true;
}

document.fonts?.ready.then(() => { overlayDirty = true; });

// ---- boot ----
setTimeout(() => {
  const params = new URLSearchParams(location.search);
  setView(VIEWS[params.get('view')] ? params.get('view') : (APP.defaultView || VIEW_KEYS[0]), { instant: true });
  if (params.get('explode')) { explodeT = +params.get('explode'); $('explode').value = explodeT; applyExplode(); }
  for (const k of Object.keys(display)) if (params.has(k)) display[k] = params.get(k) !== '0';
  syncCheckboxes();
  applyToggles();
  if (params.get('cam')) { const c = preset(VIEWS[current].cams[params.get('cam')]); camera.position.set(...c.pos); controls.target.set(...c.target); }
  if (params.has('tour')) tour.start(Math.max(0, (+params.get('tour') || 1) - 1));
  invalidate({ shadows: true });
  createStory({ manual: createManual() });
  $('loading').classList.add('done');
  setTimeout(() => $('loading').remove(), 800);
  renderer.setAnimationLoop(loop);
}, 0);

// ---- render on demand, with full-quality AO only once the view settles ----
let needsRender = true, lastMotion = 0, settledFrameDone = false;
function invalidate({ shadows = false } = {}) {
  needsRender = true;
  settledFrameDone = false;
  lastMotion = performance.now();
  if (shadows) renderer.shadowMap.needsUpdate = true;
}
controls.addEventListener('change', () => invalidate());
window.addEventListener('resize', () => { annotator.resize(); tour.resize(); setTimeout(applyInset, 0); invalidate(); });

function loop(now) {
  if (!Number.isFinite(camera.position.x + camera.position.y + camera.position.z + controls.target.x + controls.target.y + controls.target.z)) {
    tween = null;
    const h = preset(VIEWS[current].cams.hero);
    camera.position.set(...h.pos);
    controls.target.set(...h.target);
    invalidate();
  }
  const moving = !!tween;
  stepTween(now);
  controls.update();
  updateHover();
  if (moving) invalidate();
  if (overlays.some((o) => o.active)) overlayDirty = true;
  const settled = now - lastMotion > 180;
  let composed = false;
  if (needsRender || (settled && !settledFrameDone)) {
    studio.gtao.enabled = settled;
    composer.render();
    needsRender = false;
    if (settled) settledFrameDone = true;
    composed = true;
  }
  if (composed || overlayDirty) {
    blit.material.uniforms.tDiffuse.value = composer.readBuffer.texture;
    renderer.setRenderTarget(null);
    blit.render(renderer);
    annotator.frame();
    tour.frame();
    for (const o of overlays) o.frame?.(now);
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(annotator.overlay, camera);
    renderer.autoClear = true;
    overlayDirty = false;
  }
}

/**
 * Render one full-quality frame (AO on, no UI overlay) at an exact size and return it as a canvas.
 * e.g. `__app.capture(1200, 630)` for an Open Graph card.
 */
function capture(width, height, supersample = 2) {
  const prevSize = renderer.getSize(new THREE.Vector2());
  const prevPR = renderer.getPixelRatio();
  const prevAspect = camera.aspect;
  const prevView = camera.view ? { ...camera.view } : null;
  camera.clearViewOffset();
  renderer.setPixelRatio(supersample);
  renderer.setSize(width, height, false);
  composer.setPixelRatio(supersample);
  composer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.shadowMap.needsUpdate = true;
  studio.gtao.enabled = true;
  composer.render();
  blit.material.uniforms.tDiffuse.value = composer.readBuffer.texture;
  renderer.setRenderTarget(null);
  blit.render(renderer);
  const out = document.createElement('canvas');
  out.width = width;
  out.height = height;
  const c2 = out.getContext('2d');
  c2.imageSmoothingQuality = 'high';
  c2.drawImage(renderer.domElement, 0, 0, width, height);
  renderer.setPixelRatio(prevPR);
  composer.setPixelRatio(prevPR);
  renderer.setSize(prevSize.x, prevSize.y);
  composer.setSize(prevSize.x, prevSize.y);
  camera.aspect = prevAspect;
  if (prevView?.enabled) camera.setViewOffset(prevView.fullWidth, prevView.fullHeight, prevView.offsetX, prevView.offsetY, prevView.width, prevView.height);
  camera.updateProjectionMatrix();
  invalidate({ shadows: true });
  return out;
}

window.__app = {
  scene, camera, controls, renderer, setView, flyTo, invalidate, annotator, tour, display, capture,
  roots: () => roots[current],
  views: () => VIEW_KEYS,
  /** Story-mode hooks: the narrative drives the stage through these. */
  stage: {
    setInset(left, bottom = 0, top = 0) { inset.left = left; inset.bottom = bottom; inset.top = top; applyInset(); },
    fly(p, dur = 1.4) { flyTo(preset(p), dur); },
    preset: (name) => VIEWS[current].cams[name],
    display(d) { Object.assign(display, d); syncCheckboxes(); applyToggles(); },
    focus(targets) { focus.set(targets && targets.length ? targets : null, roots[current]); overlayDirty = true; invalidate(); },
    current: () => current,
    /** Fit the visible meshes of `objs` (default: the whole view) into the part of the canvas the story leaves free. */
    frame(objs, { dir = [-0.6, 0.45, 0.65], zoom = 1 } = {}) {
      const box = new THREE.Box3(), tmp = new THREE.Box3();
      const shown = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
      roots[current].updateMatrixWorld(true);
      for (const r of objs && objs.length ? objs : [roots[current]]) r.traverse((o) => { if (o.isMesh && o.geometry && shown(o)) { if (o.isInstancedMesh) { o.computeBoundingBox(); tmp.copy(o.boundingBox); } else { o.geometry.boundingBox || o.geometry.computeBoundingBox(); tmp.copy(o.geometry.boundingBox); } box.union(tmp.applyMatrix4(o.matrixWorld)); } });
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3()), radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 1);
      const uW = Math.max(0.3, (innerWidth - inset.left) / innerWidth), uH = Math.max(0.3, (innerHeight - inset.bottom - inset.top) / innerHeight);
      const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
      const fov = Math.min(2 * Math.atan(t * uH), 2 * Math.atan(t * camera.aspect * uW));
      const d = (radius / Math.sin(fov / 2)) * zoom * 0.9;
      const v = new THREE.Vector3(...dir).normalize();
      flyTo({ pos: center.clone().addScaledVector(v, d).toArray(), target: center.toArray() }, 1.4);
    },
  },
  /** Structural self-check of every view: see src/lib/audit.js. */
  audit: () => audit({ setView, roots, views: VIEW_KEYS, annotator, tour }),
};
