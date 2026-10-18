// Story mode: a narrative column whose sections drive the 3-D stage (view, camera, toggles, focus),
// with interactive figures mounted lazily as they approach the viewport. Explore mode = the free
// 3-D app; Reference = the field manual drawer.
import './story.css';
import { ACTS, STAGES, LENSES } from './acts.js';
import * as F1 from './figs1.js';
import * as F2 from './figs2.js';
import * as F3 from './figs3.js';
import * as F4 from './figs4.js';
import * as F5 from './figs5.js';

const FIGS = { ...F1, ...F2, ...F3, ...F4, ...F5 };

export function createStory({ manual }) {
  const app = window.__app;
  document.body.classList.add('mode-story');

  // ---- top bar ----
  const bar = document.createElement('header');
  bar.className = 'topbar';
  bar.innerHTML = `<div class="brand">DeepSeek-V4.1 <b>×</b> RTX PRO 6000</div>
    <div class="modes" role="tablist"><button data-m="story" class="on">Story</button><button data-m="explore">Explore 3-D</button><button data-m="ref">Reference</button></div>
    <div class="progress"><span class="ptxt"></span><span class="bar"><i></i></span></div>`;
  document.body.appendChild(bar);

  // ---- column ----
  const col = document.createElement('main');
  col.className = 'story';
  col.innerHTML = `<div class="story-in">${ACTS.map((a) => a.html).join('')}</div>`;
  document.body.appendChild(col);
  const chip = document.createElement('div');
  chip.className = 'stage-chip';
  document.body.appendChild(chip);

  // figures: mount on approach
  const figObs = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting || e.target.dataset.mounted) return;
    e.target.dataset.mounted = '1';
    const fn = FIGS[e.target.dataset.fig];
    try { fn ? fn(e.target) : (e.target.textContent = `missing figure ${e.target.dataset.fig}`); } catch (err) { console.error(err); e.target.textContent = `Figure failed: ${err.message}`; }
  }), { root: col, rootMargin: '900px 0px' });
  col.querySelectorAll('[data-fig]').forEach((el) => figObs.observe(el));

  // ---- stage control ----
  const steps = [...col.querySelectorAll('[data-stage]')];
  let active = null;
  const find = (sel) => {
    const out = [];
    app.roots().traverse((o) => {
      const p = o.userData.part;
      if (!p || p.id !== sel.id) return;
      if (sel.key && o.userData.key !== sel.key && !(Array.isArray(sel.key) && sel.key.includes(o.userData.key))) return;
      out.push({ obj: o });
    });
    return out;
  };
  function apply(step) {
    const S = STAGES[step.dataset.stage];
    if (!S) return;
    if (app.stage.current() !== S.view) app.setView(S.view, { instant: false });
    app.stage.display({ sim: false, shipped: false, carve: true, cooling: true, floorplan: false, ...(S.display || {}) });
    setTimeout(() => {
      const targets = (S.focus || []).flatMap(find);
      if (S.cam) app.stage.fly(app.stage.preset(S.cam));
      else app.stage.frame(S.frame === 'focus' ? targets.map((t) => t.obj) : null, { dir: S.dir, zoom: (S.zoom ?? 1.12) * (narrow.matches ? 1.2 : 1) });
      app.stage.focus(targets);
    }, 60);
    chip.innerHTML = S.chip || '';
  }
  function onScroll() {
    const line = col.getBoundingClientRect().top + col.clientHeight * 0.38;
    let cur = steps[0];
    for (const s of steps) if (s.getBoundingClientRect().top <= line) cur = s;
    if (cur !== active) { active?.classList.remove('is-active'); active = cur; cur.classList.add('is-active'); apply(cur); }
    const p = col.scrollTop / Math.max(1, col.scrollHeight - col.clientHeight);
    bar.querySelector('.bar i').style.width = `${Math.round(p * 100)}%`;
    const act = cur.closest('.act');
    bar.querySelector('.ptxt').textContent = act ? act.dataset.title : '';
  }
  let raf = 0;
  col.addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; onScroll(); }); });
  col.addEventListener('click', (e) => {
    const b = e.target.closest('[data-goto]');
    if (b) { e.preventDefault(); col.querySelector(`#${b.dataset.goto}`)?.scrollIntoView({ behavior: 'smooth' }); }
    const x = e.target.closest('[data-explore]');
    if (x) { setMode('explore'); app.setView(x.dataset.explore); }
  });

  // ---- modes ----
  const narrow = matchMedia('(max-width: 860px)');
  const inset = () => (narrow.matches ? [0, Math.round(innerHeight * 0.56), 56] : [Math.min(620, innerWidth * 0.46), 0, 56]);
  let mode = 'story';
  function setMode(m) {
    if (m === 'ref') { manual.open(0); return; }
    mode = m;
    document.body.classList.toggle('mode-story', m === 'story');
    document.body.classList.toggle('mode-explore', m === 'explore');
    bar.querySelectorAll('[data-m]').forEach((b) => b.classList.toggle('on', b.dataset.m === m));
    if (m === 'story') { app.stage.setInset(...inset()); active = null; onScroll(); }
    else { app.stage.setInset(0, 0); app.stage.focus(null); }
  }
  bar.querySelectorAll('[data-m]').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.m)));
  addEventListener('resize', () => { if (mode === 'story') app.stage.setInset(...inset()); });
  const params = new URLSearchParams(location.search);
  setMode(params.has('view') || params.get('mode') === 'explore' ? 'explore' : 'story');
  void LENSES;
  window.__story = { setMode };
  return window.__story;
}
