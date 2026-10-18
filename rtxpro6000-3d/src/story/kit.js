// Figure kit for the story: crisp canvases in logical units, visible-only animation, dragging,
// labels and axes. Adapted from the explorable skill's template helpers.
export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const C = () => ({
  idx: css('--idx'), att: css('--att'), sel: css('--sel'), neu: css('--neu'), hot: css('--hot'), good: css('--good'), bad: css('--bad'),
  fg: css('--s-fg'), fg2: css('--s-fg-2'), muted: css('--s-muted'), grid: 'rgba(255,255,255,0.08)', grid2: 'rgba(255,255,255,0.045)', card: css('--s-card'), card2: css('--s-card-2'),
});
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

/** Canvas drawn in logical units (`width` across, height = width × aspect). Redraws on resize. */
export function surface(canvas, width = 680, aspect = 0.5) {
  const ctx = canvas.getContext('2d');
  const s = { canvas, ctx, w: width, h: width * aspect, k: 1, draw: null };
  const fit = () => {
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || width, cssH = Math.round(cssW * aspect);
    canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
    canvas.style.height = cssH + 'px';
    s.k = cssW / width;
    ctx.setTransform(dpr * s.k, 0, 0, dpr * s.k, 0, 0);
  };
  fit();
  new ResizeObserver(() => { fit(); s.draw && s.draw(); }).observe(canvas);
  s.at = (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / s.k, (e.clientY - r.top) / s.k]; };
  return s;
}

// visible-only animation (root = the scrolling story panel)
const animated = new Set();
let lastT = performance.now();
requestAnimationFrame(function frame(now) {
  const dt = Math.min(0.05, (now - lastT) / 1000); lastT = now;
  for (const e of animated) if (e.visible) e.step(now / 1000, dt);
  requestAnimationFrame(frame);
});
export function animate(el, step) {
  const entry = { step, visible: false };
  new IntersectionObserver(([e]) => { entry.visible = e.isIntersecting; }).observe(el);
  animated.add(entry);
  return entry;
}

export function drag(s, { down, move, up }) {
  let id = null;
  s.canvas.addEventListener('pointerdown', (e) => {
    if (id !== null || down(...s.at(e)) === false) return;
    id = e.pointerId;
    try { s.canvas.setPointerCapture(id); } catch { /* best effort */ }
    e.preventDefault();
  });
  s.canvas.addEventListener('pointermove', (e) => { if (e.pointerId === id) move(...s.at(e)); });
  const end = (e) => { if (e.pointerId !== id) return; id = null; try { s.canvas.releasePointerCapture(e.pointerId); } catch { /* released */ } up && up(); };
  s.canvas.addEventListener('pointerup', end);
  s.canvas.addEventListener('pointercancel', end);
}
export function hover(s, fn) {
  s.canvas.addEventListener('pointermove', (e) => fn(...s.at(e)));
  s.canvas.addEventListener('pointerleave', () => fn(null, null));
}

export function text(ctx, str, x, y, { color, align = 'left', size = 12, weight = 500, base = 'middle', font = 'Inter, system-ui, sans-serif' } = {}) {
  ctx.font = `${weight} ${size}px ${font}`;
  ctx.fillStyle = color || C().muted; ctx.textAlign = align; ctx.textBaseline = base;
  ctx.fillText(str, x, y);
  return ctx.measureText(str).width;
}
/** label on a soft plate so it never sits unreadably on a mark */
export function plateText(ctx, str, x, y, { color, align = 'left', size = 12, weight = 600, pad = 5, bg = 'rgba(12,14,15,0.85)' } = {}) {
  ctx.font = `${weight} ${size}px Inter, system-ui, sans-serif`;
  const w = ctx.measureText(str).width;
  const x0 = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
  rrect(ctx, x0 - pad, y - size * 0.75 - 2, w + pad * 2, size * 1.5 + 4, 5, bg);
  text(ctx, str, x0, y, { color, size, weight });
}
export function rrect(ctx, x, y, w, h, r, fill, stroke) {
  ctx.beginPath(); ctx.roundRect(x, y, Math.max(0, w), Math.max(0, h), Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2));
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}
/** bar with 4px rounded data-end, square at the baseline (dataviz mark spec). dir: 'right' | 'up' */
export function bar(ctx, x, y, w, h, color, dir = 'right') {
  if (w <= 0 || h <= 0) return;
  const r = Math.min(4, (dir === 'right' ? w : h) / 2, (dir === 'right' ? h : w) / 2);
  ctx.beginPath();
  if (dir === 'right') ctx.roundRect(x, y, w, h, [0, r, r, 0]); else ctx.roundRect(x, y, w, h, [r, r, 0, 0]);
  ctx.fillStyle = color; ctx.fill();
}
export function line(ctx, pts, color, width = 2, dash = null) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
}
export function dot(ctx, x, y, r, color, ring = C().card) {
  ctx.beginPath(); ctx.arc(x, y, r + 2, 0, Math.PI * 2); ctx.fillStyle = ring; ctx.fill();
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
}
/** log10 scale helper */
export const logScale = (d0, d1, r0, r1) => {
  const a = Math.log10(d0), b = Math.log10(d1);
  const f = (v) => r0 + ((Math.log10(v) - a) / (b - a)) * (r1 - r0);
  f.inv = (p) => 10 ** (a + ((p - r0) / (r1 - r0)) * (b - a));
  return f;
};
export const linScale = (d0, d1, r0, r1) => { const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0); f.inv = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0); return f; };

/** spread labels so none overlap (items: [{y}] → adds .ly) */
export function spread(items, gap = 16, min = -Infinity, max = Infinity) {
  items.sort((a, b) => a.y - b.y);
  let prev = min - gap;
  for (const it of items) { it.ly = Math.max(it.y, prev + gap); prev = it.ly; }
  const over = prev - max;
  if (over > 0) for (const it of items) it.ly -= over;
  return items;
}

export const fmtB = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(b >= 1e8 ? 0 : 1)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(b >= 1e5 ? 0 : 1)} kB` : `${Math.round(b)} B`);
export const fmtT = (s) => (s >= 1e-3 ? `${(s * 1e3).toFixed(s >= 1e-2 ? 1 : 2)} ms` : s >= 1e-6 ? `${(s * 1e6).toFixed(s >= 1e-5 ? 1 : 2)} µs` : `${(s * 1e9).toFixed(0)} ns`);
export const fmtN = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}K` : `${n}`);

/** build a figure's DOM from a spec: title, canvas aspect, controls html, caption, assumption */
export function figShell(el, { title, sub = '', aspect = 0.5, controls = '', caption = '', assume = '' }) {
  el.classList.add('fig');
  el.innerHTML = `<div class="fig-title">${title}${sub ? ` <span>${sub}</span>` : ''}</div>
    <canvas></canvas><div class="controls">${controls}</div><div class="readout"></div>
    ${caption ? `<figcaption>${caption}</figcaption>` : ''}${assume ? `<div class="assume">${assume}</div>` : ''}`;
  const s = surface(el.querySelector('canvas'), 680, aspect);
  const $ = (q) => el.querySelector(q);
  return { s, $, $$: (q) => el.querySelectorAll(q), readout: $('.readout') };
}
/** wire a segmented control: <div class="seg" data-k="x"><button data-v="..."> */
export function seg(root, key, initial, on) {
  const g = root.querySelector(`.seg[data-k="${key}"]`);
  const set = (v) => { g.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === String(v))); on(v); };
  g.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => set(b.dataset.v)));
  set(initial);
  return set;
}
