// Shared helpers for the simulation overlays: a DOM panel, a world-anchored overlay group, and a
// tiny Gantt renderer. Overlay objects are drawn after post-processing (on top), so they never
// trigger a re-render of the expensive scene.
import * as THREE from 'three';

export function panel(kicker, title) {
  const el = document.createElement('section');
  el.className = 'sim-panel';
  el.hidden = true;
  el.innerHTML = `<div class="sp-kicker"></div><h3 class="sp-title"></h3><div class="sp-body"></div>
    <canvas class="sp-gantt" width="800" height="216"></canvas><div class="sp-status"></div><div class="sp-rates"></div>`;
  el.querySelector('.sp-kicker').textContent = kicker;
  el.querySelector('.sp-title').textContent = title;
  document.body.appendChild(el);
  const $ = (s) => el.querySelector(s);
  return { el, body: $('.sp-body'), canvas: $('.sp-gantt'), status: $('.sp-status'), rates: $('.sp-rates'), show(on) { el.hidden = !on; } };
}

/** A group in the overlay scene that follows a view root's world matrix (author in model units). */
export function anchored(ctx, view) {
  const g = new THREE.Group();
  g.matrixAutoUpdate = false;
  g.visible = false;
  ctx.overlay.add(g);
  return {
    g,
    sync() {
      const r = ctx.roots[view];
      if (!r) return false;
      r.updateMatrixWorld();
      const inner = r.children[0];
      g.matrix.copy((inner || r).matrixWorld);
      g.matrixWorldNeedsUpdate = true;
      return true;
    },
  };
}

export const glow = (color, opacity = 0.85) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false, toneMapped: false });

/** Draw rows of [t0,t1] blocks with a playhead. rows: [{ name, items:[{t0,t1,color,label}] }] */
export function gantt(canvas, rows, total, now, { unit = '', marks = [] } = {}) {
  const c = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height, L = 96, R = 10, top = 8, rowH = (H - top - 26) / rows.length;
  c.clearRect(0, 0, W, H);
  c.font = '600 20px Saira, system-ui';
  c.textBaseline = 'middle';
  const x = (t) => L + ((W - L - R) * t) / Math.max(total, 1e-9);
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    c.fillStyle = '#9aa09a'; c.fillText(r.name, 4, y + rowH / 2);
    c.fillStyle = 'rgba(255,255,255,0.05)'; c.fillRect(L, y + 3, W - L - R, rowH - 6);
    for (const it of r.items) {
      c.fillStyle = it.color;
      c.globalAlpha = it.t1 <= now ? 0.95 : 0.35;
      c.fillRect(x(it.t0), y + 5, Math.max(1.5, x(it.t1) - x(it.t0) - 1), rowH - 10);
      c.globalAlpha = 1;
      if (it.label && x(it.t1) - x(it.t0) > 34) { c.fillStyle = '#081014'; c.font = '700 16px Saira, system-ui'; c.fillText(it.label, x(it.t0) + 4, y + rowH / 2); c.font = '600 20px Saira, system-ui'; }
    }
  });
  for (const m of marks) { c.fillStyle = '#ffd166'; c.fillRect(x(m.t), top, 2, H - top - 22); }
  c.fillStyle = '#fff'; c.fillRect(x(Math.min(now, total)), top, 2, H - top - 22);
  c.fillStyle = '#9aa09a'; c.font = '500 17px Saira, system-ui';
  c.fillText(`0`, L, H - 10);
  const tl = `${fmt(total)} ${unit}`; c.fillText(tl, W - R - c.measureText(tl).width, H - 10);
}
const fmt = (v) => (v >= 1e4 ? `${(v / 1e3).toFixed(1)}k` : v >= 100 ? v.toFixed(0) : v.toFixed(2));

export function sel(options, value, onChange, cls = 'sp-work') {
  const s = document.createElement('select');
  s.className = cls;
  for (const [v, t] of options) { const o = document.createElement('option'); o.value = v; o.textContent = t; if (String(v) === String(value)) o.selected = true; s.appendChild(o); }
  s.addEventListener('change', () => onChange(s.value));
  return s;
}
export function slider(label, min, max, step, value, onInput) {
  const w = document.createElement('label');
  w.className = 'sp-speed';
  w.style.marginLeft = '0';
  w.innerHTML = `<span></span><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><b></b>`;
  w.querySelector('span').textContent = label;
  const i = w.querySelector('input'), b = w.querySelector('b');
  b.textContent = value;
  i.addEventListener('input', () => { b.textContent = i.value; onInput(+i.value); });
  return w;
}
export function row(...els) {
  const d = document.createElement('div');
  d.className = 'sp-mode';
  d.style.flexWrap = 'wrap';
  els.forEach((e) => d.appendChild(e));
  return d;
}
export function button(text, onClick) {
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = text;
  b.addEventListener('click', onClick);
  return b;
}
