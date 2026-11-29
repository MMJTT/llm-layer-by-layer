/* VZ: tiny keyed SVG scene renderer + step player shared by every page */
const VZ = (() => {
  const NS = 'http://www.w3.org/2000/svg', BASE = 40;
  const PAL = {
    light: {bg:'#ffffff',base:'#eef0f5',ink:'#14110f',ink2:'#5d5a66',line:'#d9dbe3',accent:'#1d2bd8',
      q:'#1d2bd8',k:'#d9480f',v:'#0b8a64',s:'#b5257f',p:'#b5257f',o:'#b7791f',x:'#3b4a6b',neg:'#8f877d',negx:'#c08a3e',
      dk:'#14110f',lt:'#ffffff'},
    dark: {bg:'#0d0e18',base:'#1c1f31',ink:'#ecebf3',ink2:'#a3a2b6',line:'#2b2e45',accent:'#8b96ff',
      q:'#8b96ff',k:'#ff8157',v:'#3fd3a0',s:'#f07cc4',p:'#f07cc4',o:'#f2b84b',x:'#b8c4e0',neg:'#8d8374',negx:'#d9a85c',
      dk:'#0d0e18',lt:'#ecebf3'}
  };
  const isDark = () => {
    const a = document.documentElement.dataset.theme;
    if (a === 'dark') return true; if (a === 'light') return false;
    return !!(window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches);
  };
  const pal = () => PAL[isDark() ? 'dark' : 'light'];
  const hx = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mixA = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
  const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  function heat(kind, v, vmax) {
    const P = pal(), base = hx(P.base);
    if (v == null || Number.isNaN(v)) return {f: P.base, tc: P.ink2};
    let col = hx(P[kind] || P.x), a = Math.min(1, Math.abs(v) / (vmax || 1));
    if (kind === 'p') a = Math.pow(Math.max(0, v), 0.75);
    else if (v < 0) col = hx(kind === 'x' ? P.negx : P.neg);
    a = 0.08 + 0.92 * a;
    const c = mixA(base, col, a);
    return {f: rgb(c), tc: lum(c) > 0.55 ? P.dk : P.lt};
  }
  const color = k => pal()[k] || k;
  const fmt = (v, d = 2) => v == null ? '' : (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);

  function E(tag, attrs, par) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (par) par.appendChild(e);
    return e;
  }
  function setT(e, x, y, s) {
    const v = `translate(${(+x).toFixed(1)}px,${(+y).toFixed(1)}px)` + (s != null && Math.abs(s - 1) > 1e-3 ? ` scale(${s.toFixed(4)})` : '');
    if (e._tr !== v) { e._tr = v; e.style.transform = v; }
  }
  function setA(e, k, v) { if (e['_a' + k] !== v) { e['_a' + k] = v; e.setAttribute(k, v); } }
  function setO(e, o) { const v = String(+o.toFixed(3)); if (e._op !== v) { e._op = v; e.style.opacity = v; } }
  function rich(e, s) {
    s = s == null ? '' : String(s);
    if (e._rs === s) return; e._rs = s; e.textContent = '';
    const re = /([_^])\{([^}]*)\}/g; let last = 0, m, shift = 0;
    const add = (txt, dy, small) => {
      const t = E('tspan', null, e); t.textContent = txt;
      if (dy) t.setAttribute('dy', dy + 'em');
      if (small) t.setAttribute('font-size', '0.72em');
    };
    while ((m = re.exec(s))) {
      if (m.index > last) { add(s.slice(last, m.index), shift ? -shift : 0); shift = 0; }
      const d = m[1] === '_' ? 0.32 : -0.42; add(m[2], d - shift, true); shift = d; last = re.lastIndex;
    }
    if (last < s.length) add(s.slice(last), shift ? -shift : 0);
  }

  let svg, root, tipEl, figEl;
  const map = new Map();
  function mount(s, tip) {
    svg = s; tipEl = tip; figEl = s.parentNode;
    svg.innerHTML = '';
    const defs = E('defs', null, svg);
    defs.innerHTML = `<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" class="hatchbg"/><line x1="0" y1="0" x2="0" y2="7" class="hatchln" stroke-width="3"/></pattern>`
      + ['ink2', 'accent', 'q', 'k', 'v', 's', 'o'].map(c => `<marker id="mk-${c}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="mkf-${c}"/></marker>`).join('');
    root = E('g', null, svg);
    map.clear();
  }
  function paintDefs() {
    const P = pal();
    svg.querySelectorAll('.hatchbg').forEach(e => e.setAttribute('fill', P.base));
    svg.querySelectorAll('.hatchln').forEach(e => e.setAttribute('stroke', isDark() ? '#3a3e58' : '#cfd2dc'));
    ['ink2', 'accent', 'q', 'k', 'v', 's', 'o'].forEach(c => svg.querySelectorAll('.mkf-' + c).forEach(e => e.setAttribute('fill', P[c])));
  }
  function tip(txt, x, y) {
    if (!tipEl) return;
    if (!txt) { tipEl.style.opacity = 0; return; }
    tipEl.textContent = txt; tipEl.style.opacity = 1;
    const W = figEl.clientWidth, w = tipEl.offsetWidth || 120;
    tipEl.style.left = Math.max(4, Math.min(W - w - 4, x - w / 2)) + 'px';
    tipEl.style.top = Math.max(0, y - 34) + 'px';
  }

  const R = {};
  R.mat = (g, n) => {
    const data = n.data, rows = data.length, cols = data[0].length;
    const sig = `${rows}x${cols}|${n.rl ? n.rl.length : 0}|${n.cl ? n.cl.length : 0}|${(n.boxes || []).length}`;
    if (g._sig !== sig) {
      g._sig = sig; g.textContent = '';
      g._cells = []; g._rl = []; g._cl = []; g._bx = [];
      const cg = E('g', null, g);
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
        const c = E('g', {class: 'cell'}, cg);
        c._r = E('rect', {x: 1.5, y: 1.5, width: BASE - 3, height: BASE - 3, rx: 5}, c);
        c._t = E('text', {x: BASE / 2, y: BASE / 2 + 4.6}, c);
        const show = ev => { if (!c._info) return; const b = figEl.getBoundingClientRect(), r = c.getBoundingClientRect(); tip(c._info, r.left - b.left + r.width / 2, r.top - b.top); };
        c.addEventListener('pointerenter', show); c.addEventListener('click', show);
        c.addEventListener('pointerleave', () => tip(''));
        g._cells.push(c);
      }
      (n.rl || []).forEach(() => g._rl.push(E('text', {class: 'rl'}, g)));
      (n.cl || []).forEach(() => g._cl.push(E('text', {class: 'cl'}, g)));
      g._lab = E('text', {class: 'ml'}, g); g._shp = E('text', {class: 'ms'}, g);
      (n.boxes || []).forEach(() => g._bx.push(E('rect', {class: 'hb', rx: 6}, g)));
    }
    const cs = n.cs, s = cs / BASE, dec = n.dec == null ? 2 : n.dec;
    const num = n.num != null ? n.num : cs >= 37;
    const vmax = n.vmax || Math.max(1e-6, ...data.flat().filter(v => v != null).map(Math.abs));
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const c = g._cells[i * cols + j];
      const p = n.pos ? n.pos(i, j) : [j, i];
      const op = n.op ? n.op(i, j) : 1;
      if (c._live !== !!n.live) { c._live = !!n.live; c.style.transition = n.live ? 'opacity .35s' : ''; }
      setT(c, p[0] * cs, p[1] * cs, s); setO(c, op);
      if (op > 0.05) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0] + 1); y1 = Math.max(y1, p[1] + 1); }
      const shown = n.vis ? n.vis(i, j) : (n.reveal == null || i * cols + j < n.reveal);
      const masked = n.mask && n.mask(i, j);
      const v = data[i][j];
      let f, tc, txt = '';
      if (masked) { f = 'url(#hatch)'; tc = pal().ink2; txt = '−∞'; }
      else if (!shown || v == null) { f = pal().base; tc = pal().ink2; txt = ''; }
      else { const h = heat(n.kind || 'x', v, vmax); f = h.f; tc = h.tc; txt = fmt(v, dec); }
      setA(c._r, 'fill', f);
      setA(c._r, 'stroke', !shown && !masked ? pal().line : 'none');
      setA(c._r, 'stroke-dasharray', !shown && !masked ? '3 3' : 'none');
      c._t.textContent !== txt && (c._t.textContent = txt);
      setA(c._t, 'fill', tc); setO(c._t, num || masked ? 1 : 0);
      c._info = masked ? `${n.name || ''}[${i},${j}] = −∞（被遮住）` : (shown && v != null ? `${n.name || ''}[${i},${j}] = ${fmt(v, 3)}` : '');
    }
    if (x0 > x1) { x0 = 0; y0 = 0; x1 = cols; y1 = rows; }
    const cx = (x0 + x1) / 2 * cs;
    rich(g._lab, n.label || ''); rich(g._shp, n.shape || '');
    const lb = n.lpos === 'bottom';
    setT(g._lab, n.lx != null ? n.lx : cx, lb ? y1 * cs + 22 : y0 * cs - (n.cl ? 30 : 12));
    setT(g._shp, n.lx != null ? n.lx : cx, lb ? y1 * cs + 42 : y1 * cs + 20);
    (n.rl || []).forEach((t, i) => { const e = g._rl[i]; rich(e, t); setT(e, x0 * cs - 10, (y0 + i + 0.5) * cs + 5); setO(e, n.rlop ? n.rlop(i) : 1); });
    (n.cl || []).forEach((t, j) => { const e = g._cl[j]; rich(e, t); setT(e, (x0 + j + 0.5) * cs, y0 * cs - 9); });
    (n.boxes || []).forEach((b, k) => {
      const e = g._bx[k]; if (!b) { setO(e, 0); return; }
      setO(e, b.op == null ? 1 : b.op); setT(e, b.c * cs - 1, b.r * cs - 1);
      setA(e, 'width', b.w * cs + 2); setA(e, 'height', b.h * cs + 2);
      setA(e, 'class', 'hb' + (b.a ? ' a' : ''));
    });
  };
  R.text = (g, n) => {
    if (!g._e) { g.textContent = ''; g._e = E('text', null, g); }
    setA(g._e, 'class', n.cls || 't-mid'); rich(g._e, n.s);
    if (n.fill) setA(g._e, 'style', 'fill:' + color(n.fill)); else setA(g._e, 'style', '');
  };
  R.box = (g, n) => {
    if (!g._r) {
      g.textContent = ''; g._r = E('rect', null, g); g._l = E('text', null, g); g._s = E('text', null, g);
    }
    setA(g, 'class', 'nd bx' + (n.click ? ' clk' : ''));
    setA(g._r, 'width', n.w); setA(g._r, 'height', n.h); setA(g._r, 'rx', n.rx == null ? 10 : n.rx);
    const P = pal(), fc = n.fill ? color(n.fill) : P.bg;
    const fill = n.tint != null ? rgb(mixA(hx(P.bg), hx(fc), n.tint)) : fc;
    setA(g._r, 'fill', fill);
    setA(g._r, 'stroke', n.stroke ? color(n.stroke) : P.line); setA(g._r, 'stroke-width', n.sw || 1.5);
    setA(g._r, 'stroke-dasharray', n.dash ? '5 4' : 'none');
    const tc = n.tc ? color(n.tc) : (n.tint == null && n.fill ? (lum(hx(fc)) > 0.55 ? P.dk : P.lt) : P.ink);
    setA(g._l, 'class', n.lcls || 't-mid'); rich(g._l, n.label || '');
    setA(g._l, 'x', n.w / 2); setA(g._l, 'y', n.sub ? n.h / 2 - 3 : n.h / 2 + 5); setA(g._l, 'style', 'fill:' + tc);
    setA(g._s, 'class', 't-sm'); rich(g._s, n.sub || '');
    setA(g._s, 'x', n.w / 2); setA(g._s, 'y', n.h / 2 + 15);
    setA(g._s, 'style', 'fill:' + (n.tint == null && n.fill ? tc : P.ink2));
  };
  R.path = (g, n) => {
    if (!g._p) { g.textContent = ''; g._p = E('path', null, g); }
    setA(g._p, 'd', n.d); setA(g._p, 'class', n.cls || 'pth');
    const P = pal();
    setA(g._p, 'stroke', n.stroke ? color(n.stroke) : (n.cls && n.cls.includes('arr') ? '' : P.ink2));
    if (n.sw != null) setA(g._p, 'stroke-width', n.sw);
    if (n.fillc) setA(g._p, 'fill', color(n.fillc));
    setA(g._p, 'stroke-dasharray', n.dash ? '5 5' : 'none');
    setA(g._p, 'marker-end', n.mk ? `url(#mk-${n.mk})` : 'none');
    setA(g._p, 'stroke-linecap', 'round');
  };

  function scene(list) {
    const seen = new Set();
    for (const n of list) {
      if (!n) continue;
      seen.add(n.k);
      let g = map.get(n.k), fresh = false;
      if (!g) {
        fresh = true; g = E('g', {class: 'nd'}, root); g._type = n.t; map.set(n.k, g);
      } else if (g._dying) { clearTimeout(g._dying); g._dying = 0; }
      if (g._type !== n.t) { g.textContent = ''; g._type = n.t; g._sig = g._e = g._r = g._p = null; }
      R[n.t](g, n);
      if (n.t !== 'box') setA(g, 'class', 'nd' + (n.click ? ' clk' : ''));
      g.onclick = n.click || null;
      const x = n.x || 0, y = n.y || 0, o = n.o == null ? 1 : n.o;
      if (fresh) {
        const f = n.from || [x, y];
        g.style.transition = 'none'; setT(g, f[0], f[1], n.s0); setO(g, 0);
        g.getBoundingClientRect(); g.style.transition = '';
      }
      setT(g, x, y, n.sc); setO(g, o);
    }
    for (const [k, g] of map) if (!seen.has(k) && !g._dying) {
      setO(g, 0);
      g._dying = setTimeout(() => { g.remove(); map.delete(k); }, 480);
    }
  }

  const reduced = () => !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
  const ICON = {
    prev: '<svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    next: '<svg viewBox="0 0 24 24"><path d="M9 5l7 7-7 7" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    play: '<svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5z" fill="currentColor"/></svg>',
    pause: '<svg viewBox="0 0 24 24"><rect x="6.5" y="5" width="4" height="14" rx="1.2" fill="currentColor"/><rect x="13.5" y="5" width="4" height="14" rx="1.2" fill="currentColor"/></svg>',
    redo: '<svg viewBox="0 0 24 24"><path d="M19 12a7 7 0 1 1-2.1-5M19 4v4h-4" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  };

  function player(cfg) {
    const $ = id => document.getElementById(id);
    const fig = $('fig'), sv = $('svg'), ro = $('ro'), rng = $('rng'), cnt = $('cnt');
    const bPrev = $('prev'), bPlay = $('play'), bNext = $('next'), list = $('steps');
    mount(sv, $('tip'));
    const steps = cfg.steps, N = steps.length;
    let W = 0, L = null, i = 0, t = 1, playing = false, moved = 0, hold = 0, last = 0, raf = 0;
    const state = cfg.state || {};
    bPrev.innerHTML = ICON.prev; bNext.innerHTML = ICON.next;
    rng.max = N - 1;
    list.innerHTML = steps.map((s, k) => `<li><button type="button" data-k="${k}">${s.title}</button></li>`).join('');
    list.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { stop(); go(+b.dataset.k); } });
    function caption() {
      const s = steps[i];
      $('sn').textContent = `第 ${i + 1} 步 · 共 ${N} 步`;
      $('st').innerHTML = s.title; $('sb').innerHTML = s.body || '';
      $('sf').innerHTML = s.f || '';
      $('ss').innerHTML = (s.shapes || []).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('');
      $('sc').innerHTML = s.code || '';
      rng.value = i; rng.style.setProperty('--p', (N > 1 ? i / (N - 1) * 100 : 0) + '%');
      cnt.textContent = `${i + 1} / ${N}`;
      bPrev.disabled = i === 0;
      list.querySelectorAll('button').forEach((b, k) => { if (k === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); });
    }
    function setPlay() { bPlay.innerHTML = playing ? ICON.pause : (i === N - 1 && t >= 1 ? ICON.redo : ICON.play); bPlay.setAttribute('aria-label', playing ? '暂停' : '播放'); }
    function render() {
      if (!L) return;
      paintDefs();
      const out = steps[i].draw(L, t, state) || [];
      scene(Array.isArray(out) ? out : out.nodes);
      const r = Array.isArray(out) ? (steps[i].ro || '') : (out.ro || '');
      if (ro._h !== r) { ro._h = r; ro.innerHTML = r; }
    }
    function resize() {
      const w = fig.clientWidth || 360; if (w === W && L) return; W = w;
      L = cfg.layout(W); fig.style.height = L.H + 'px'; sv.setAttribute('viewBox', `0 0 ${W} ${L.H}`);
      render();
    }
    function go(k) {
      i = Math.max(0, Math.min(N - 1, k)); t = reduced() || !steps[i].dur ? 1 : 0;
      moved = performance.now(); hold = 0; tip(''); caption(); render(); setPlay(); kick();
    }
    function stop() { playing = false; setPlay(); }
    function loop(now) {
      raf = 0; const dt = Math.min(64, now - (last || now)); last = now;
      let more = false;
      if (t < 1) {
        more = true;
        if (now - moved > 600) { t = Math.min(1, t + dt / steps[i].dur); render(); if (t >= 1) setPlay(); }
      } else if (playing) {
        more = true; hold += dt;
        if (hold > (steps[i].hold || 2600)) { if (i < N - 1) go(i + 1); else stop(); }
      }
      if (more) kick();
    }
    function kick() { if (!raf) { last = 0; raf = requestAnimationFrame(loop); } }
    bPrev.onclick = () => { stop(); go(i - 1); };
    bNext.onclick = () => { stop(); if (i < N - 1) go(i + 1); };
    bPlay.onclick = () => {
      if (playing) { stop(); return; }
      playing = true;
      if (i === N - 1 && t >= 1) go(0); else { hold = t >= 1 ? 1e9 : 0; setPlay(); kick(); }
    };
    rng.oninput = () => { stop(); go(+rng.value); };
    document.addEventListener('keydown', e => {
      if (e.target.closest && e.target.closest('input,textarea,select')) return;
      if (e.key === 'ArrowRight') { stop(); if (i < N - 1) go(i + 1); }
      else if (e.key === 'ArrowLeft') { stop(); go(i - 1); }
      else if (e.key === ' ' && !(e.target.closest && e.target.closest('button'))) { e.preventDefault(); bPlay.click(); }
    });
    const roObs = new ResizeObserver(() => resize()); roObs.observe(fig);
    const thObs = new MutationObserver(() => render()); thObs.observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    if (window.matchMedia) { const mq = matchMedia('(prefers-color-scheme: dark)'); mq.addEventListener && mq.addEventListener('change', () => render()); }
    resize(); go(0);
    const api = {go, render, seek(k, tt) { i = k; t = tt; caption(); render(); }, get i() { return i; }, get t() { return t; }, state, steps, _L: () => L};
    window.__vz = api; return api;
  }
  return {player, heat, fmt, pal, color, rich};
})();
/* helpers shared by pages */
const RNG = seed => { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let z = s; z = Math.imul(z ^ (z >>> 15), z | 1); z ^= z + Math.imul(z ^ (z >>> 7), z | 61); return ((z ^ (z >>> 14)) >>> 0) / 4294967296; }; };
const gauss = r => { const u = Math.max(1e-9, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const randM = (r, n, m, sd, dec = 2) => Array.from({length: n}, () => Array.from({length: m}, () => +(gauss(r) * sd).toFixed(dec)));
const matmul = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
const T = A => A[0].map((_, j) => A.map(r => r[j]));
const sub = (A, c0, c1) => A.map(r => r.slice(c0, c1));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
const clamp01 = t => Math.max(0, Math.min(1, t));
const seg = (t, a, b) => clamp01((t - a) / (b - a));
const F = VZ.fmt;
