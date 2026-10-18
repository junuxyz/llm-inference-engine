// Field manual drawer: chapter navigation, embedded calculators, and "Show in the model" jumps that
// switch view and start that view's guided tour at a step (with a way back to the chapter).
import { CHAPTERS } from '../manual/chapters.js';
import { decodeToken, prefill } from '../model/v41.js';
import { fmtBytes, fmtTime, fmtFlops } from '../model/dsa.js';

export function createManual() {
  const btn = document.createElement('button');
  btn.className = 'manual-btn';
  btn.type = 'button';
  btn.textContent = 'Field manual';
  document.body.appendChild(btn);

  const back = document.createElement('button');
  back.className = 'manual-back';
  back.type = 'button';
  back.hidden = true;
  document.body.appendChild(back);

  const el = document.createElement('aside');
  el.className = 'manual';
  el.hidden = true;
  el.setAttribute('aria-label', 'Field manual');
  el.innerHTML = `<header class="m-head"><div><div class="m-kicker">Field manual</div><h2>DeepSeek-V4.1 sparse attention on RTX PRO 6000</h2></div>
    <button class="m-close" type="button" aria-label="Close">✕</button></header>
    <nav class="m-nav"></nav><article class="m-body"></article>`;
  document.body.appendChild(el);
  const nav = el.querySelector('.m-nav'), body = el.querySelector('.m-body');
  let current = 0;

  CHAPTERS.forEach((c, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = c.title;
    b.addEventListener('click', () => open(i));
    nav.appendChild(b);
  });

  function open(i, scroll = 0) {
    current = i;
    el.hidden = false;
    nav.querySelectorAll('button').forEach((b, j) => b.classList.toggle('active', j === i));
    body.innerHTML = `<h2>${CHAPTERS[i].title}</h2>${CHAPTERS[i].html}
      <div class="m-pager">${i > 0 ? `<button class="m-prev" type="button">← ${CHAPTERS[i - 1].title}</button>` : '<span></span>'}
      ${i < CHAPTERS.length - 1 ? `<button class="m-next" type="button">${CHAPTERS[i + 1].title} →</button>` : ''}</div>`;
    body.querySelector('.m-prev')?.addEventListener('click', () => open(i - 1));
    body.querySelector('.m-next')?.addEventListener('click', () => open(i + 1));
    body.querySelectorAll('.m-show').forEach((b) => b.addEventListener('click', () => jump(b.dataset.view, +b.dataset.step)));
    mountCalculators(body);
    body.scrollTop = scroll;
    try { localStorage.setItem('dsa-manual-ch', String(i)); } catch { /* storage unavailable */ }
  }
  function close() { el.hidden = true; }

  function jump(view, step) {
    const app = window.__app;
    const where = { ch: current, scroll: body.scrollTop };
    close();
    window.__story?.setMode('explore');
    app.tour.stop();
    app.setView(view);
    setTimeout(() => app.tour.start(step), 50);
    back.textContent = `← Back to manual · ${CHAPTERS[where.ch].title}`;
    back.hidden = false;
    back.onclick = () => { back.hidden = true; open(where.ch, where.scroll); };
  }

  btn.addEventListener('click', () => {
    if (!el.hidden) return close();
    let i = 0;
    try { i = +(localStorage.getItem('dsa-manual-ch') || 0); } catch { /* storage unavailable */ }
    open(Math.min(Math.max(0, i), CHAPTERS.length - 1));
  });
  el.querySelector('.m-close').addEventListener('click', close);
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !el.hidden) close(); });
  return { open, close };
}

// ---------------- calculators (chapter 3) ----------------
const opt = (vals, cur, fmt = (v) => v) => vals.map((v) => `<option value="${v}" ${String(v) === String(cur) ? 'selected' : ''}>${fmt(v)}</option>`).join('');
function mountCalculators(root) {
  const dec = root.querySelector('#calc-decode');
  if (dec) {
    const st = { N: 1048576, rec: 'design', reindex: 'sparse', topk: 'separate' };
    dec.innerHTML = `<h4>Decode calculator (one query token, all 40 layers)</h4>
      <div class="m-ctl">
        <select data-k="N">${opt([8192, 32768, 131072, 262144, 524288, 1048576], st.N, (v) => `N ${v.toLocaleString()}`)}</select>
        <select data-k="rec">${opt(['design', 'shipped'], st.rec, (v) => (v === 'design' ? 'records: design (288 / 68 B)' : 'records: shipped sm_120 (584 / 132 B)'))}</select>
        <select data-k="reindex">${opt(['sparse', 'dense'], st.reindex, (v) => (v === 'sparse' ? 'Reindex: candidate pool' : 'Reindex: all N (shipped)'))}</select>
        <select data-k="topk">${opt(['separate', 'fused'], st.topk, (v) => (v === 'separate' ? 'top-k: separate kernel' : 'top-k: fused into scan'))}</select>
      </div><div class="m-out"></div>`;
    const draw = () => {
      const d = decodeToken({ N: st.N, fmt: st.rec, sparseReindex: st.reindex === 'sparse', fusedTopk: st.topk === 'fused' });
      const groups = [['SWA-only (0–1)', (r) => r.mode === 'swa'], ['Full (2, 8, 14, 20)', (r) => r.mode === 'full'], ['Reindex (24, 28, 32, 36)', (r) => r.mode === 'reindex'], ['Reuse (30 layers)', (r) => r.mode === 'reuse']];
      const rows = groups.map(([label, f]) => { const g = d.rows.filter(f); const s = (k) => g.reduce((a, x) => a + x[k], 0); return { label, idx: s('idxBytes'), lg: s('logitBytes'), att: s('attnBytes'), b: s('bytes') }; });
      const max = Math.max(...rows.map((r) => r.b));
      dec.querySelector('.m-out').innerHTML = `<table class="m-t"><tr><th>layers</th><th>index scan</th><th>logits</th><th>attention</th><th>total</th><th></th></tr>
        ${rows.map((r) => `<tr><td>${r.label}</td><td>${fmtBytes(r.idx)}</td><td>${fmtBytes(r.lg)}</td><td>${fmtBytes(r.att)}</td><td>${fmtBytes(r.b)}</td>
        <td style="width:26%"><div class="m-bar" style="width:${(100 * r.b) / max}%"></div></td></tr>`).join('')}
        <tr><td><b>token</b></td><td>${fmtBytes(d.idxBytes)}</td><td>${fmtBytes(d.logitBytes)}</td><td>${fmtBytes(d.attnBytes)}</td><td><b>${fmtBytes(d.bytes)}</b></td><td><b>${fmtTime(d.floor)}</b></td></tr></table>
        <p class="m-small">Ideal byte floor at 1,792 GB/s for one decode token (cache traffic only; weights, MoE and launch gaps excluded). Index FLOPs ${fmtFlops(d.idxFlops)}, attention FLOPs ${fmtFlops(d.attnFlops)}.</p>`;
    };
    dec.querySelectorAll('select').forEach((s) => s.addEventListener('change', () => { const k = s.dataset.k; st[k] = k === 'N' ? +s.value : s.value; draw(); }));
    draw();
  }
  const pre = root.querySelector('#calc-prefill');
  if (pre) {
    const st = { S: 262144 };
    pre.innerHTML = `<h4>Prefill calculator (one sequence, all layers)</h4>
      <div class="m-ctl"><select data-k="S">${opt([8192, 32768, 131072, 262144, 1048576], st.S, (v) => `S ${v.toLocaleString()}`)}</select></div><div class="m-out"></div>`;
    const draw = () => {
      const a = prefill({ S: st.S, ced: true }), b = prefill({ S: st.S, ced: false });
      pre.querySelector('.m-out').innerHTML = `<table class="m-t"><tr><th></th><th>indexer</th><th>attention</th><th>total</th></tr>
        <tr><td>with CED + SWA replay</td><td>${fmtFlops(a.idx)}</td><td>${fmtFlops(a.attn)}</td><td><b>${fmtFlops(a.total)}</b></td></tr>
        <tr><td>without CED</td><td>${fmtFlops(b.idx)}</td><td>${fmtFlops(b.attn)}</td><td>${fmtFlops(b.total)}</td></tr></table>
        <p class="m-small">CED keeps ${((100 * a.total) / b.total).toFixed(0)}% of the attention + indexer FLOPs. Projections, MoE and weights excluded.</p>`;
    };
    pre.querySelector('select').addEventListener('change', (e) => { st.S = +e.target.value; draw(); });
    draw();
  }
}
