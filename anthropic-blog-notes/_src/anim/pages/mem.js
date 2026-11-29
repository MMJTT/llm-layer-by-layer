/* mem · The components of agent memory（Anthropic, 2026-11-06）
   记忆层级（从下到上）：会话记录 transcripts → 记忆笔记 → 记忆表征（wiki）→ 注入上下文
   会话中「在线」写笔记（按显著性） vs 会话间「离线」做梦（dreaming）            */

/* ---------- 原文数字 ---------- */
/* 图 3 左（block 17）：CL-Bench 数据库任务平均奖励，[无状态基线, 记忆目录] */
const CLB = [['Opus 5.5', .655, .838], ['Sonnet 5.5', .644, .833], ['Opus 5', .564, .828], ['Opus 4.7', .383, .700], ['Sonnet 5', .306, .610], ['Sonnet 4.6', .330, .364]];
/* 图 5 右（block 33）：要求「只记录失败」后记忆增益的变化 */
const FAIL = [['Opus 5', -.234], ['Opus 4.7', -.150], ['Sonnet 4.6', -.020]];
const LC = ['x', 'v', 's', 'o'];                     /* 四层的颜色：会话记录 / 笔记 / 表征 / 注入 */

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 720;
  const H = nar ? 600 : Math.round(Math.max(500, Math.min(600, W * .6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const circD = (x, y, r) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
const fp = (k, d, fill, o) => ({t: 'path', k, d: d || 'M0 0', cls: 'fp', fillc: fill, stroke: 'none', o});
const dot = (k, x, y, r, fill, o) => fp(k, circD(x, y, r), fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const ln = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: sw || 1.5, o, dash});
const ar = (k, d, c, o, sw, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: sw || 2, mk: c || 'ink2', o, dash});
const bxn = (k, x, y, w, h, p) => Object.assign({t: 'box', k, x, y, w, h}, p || {});
const polyD = pts => pts.map((p, i) => (i ? 'L' : 'M') + (+p[0]).toFixed(1) + ' ' + (+p[1]).toFixed(1)).join('');
const est = (s, sz = 13) => { let w = 0; for (const ch of String(s)) w += /[⺀-鿿＀-￯　-〿‘-”]/.test(ch) ? sz : sz * .58; return w; };
function along(pts, u) {
  u = clamp01(u); const ls = []; let tot = 0;
  for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); ls.push(d); tot += d; }
  let r = u * tot;
  for (let i = 0; i < ls.length; i++) {
    if (r <= ls[i] || i === ls.length - 1) { const f = ls[i] ? Math.min(1, r / ls[i]) : 0; return [lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f)]; }
    r -= ls[i];
  }
  return pts[pts.length - 1];
}
/* a moving token: visible only while 0 < u < 1 */
function tok(k, pts, u, c, r = 5) {
  const p = along(pts, u), on = u > 0 && u < 1;
  return dot(k, p[0], p[1], r, c, on ? 1 : 0);
}
function chip(k, x, y, s, c, o, p) {
  const w = Math.round(est(s) + 16);
  return {w, node: bxn(k, x, y, w, 22, Object.assign({label: s, lcls: 't-sm', fill: c, tint: .16, stroke: c, rx: 6, sw: 1.3, o}, p || {}))};
}
function chipRow(n, k, cx, y, items, o) {             /* centred row of chips: items = [[s, c, opts]] */
  const ws = items.map(([s]) => Math.round(est(s) + 16)), g = 8, tot = ws.reduce((a, b) => a + b, 0) + g * (ws.length - 1);
  let x = cx - tot / 2; const xs = [];
  items.forEach(([s, c, p], i) => { n.push(chip(k + i, x, y, s, c, o, p).node); xs.push(x); x += ws[i] + g; });
  return {xs, ws};
}
/* little layer indicator for the chart steps */
function mini(L, hl, label) {
  const n = [], x = L.pad, y0 = 10, w = 26, h = 6, g = 3;
  for (let i = 0; i < 4; i++) n.push(fp('mi' + i, rp(x, y0 + (3 - i) * (h + g), w, h, 2), LC[i], hl.includes(i) ? .95 : .2));
  n.push(tx('mit', x + w + 10, y0 + 22, label, 't-sm'));
  return n;
}
function plotAxes(n, k, b, o) {           /* b = {x,y,w,h}; o = {xt:[[v,label]], yt:[[v,label]], X, Y} */
  n.push({t: 'path', k: k + 'ax', d: `M${b.x} ${b.y + b.h}H${b.x + b.w + 6}`, cls: 'arr'});
  n.push({t: 'path', k: k + 'ay', d: `M${b.x} ${b.y + b.h}V${b.y - 6}`, cls: 'arr'});
  (o.xt || []).forEach(([v, s], i) => { n.push({t: 'path', k: k + 'xt' + i, d: `M${o.X(v)} ${b.y + b.h}v5`, cls: 'arr'}); n.push(tx(k + 'xl' + i, o.X(v), b.y + b.h + 20, s, 't-sm t-c')); });
  (o.yt || []).forEach(([v, s], i) => {
    n.push(ln(k + 'yg' + i, `M${b.x} ${o.Y(v)}H${b.x + b.w}`, 'line', 1, 1));
    n.push(tx(k + 'yl' + i, b.x - 8, o.Y(v) + 5, s, 't-sm t-e'));
  });
}

/* ---------- the memory hierarchy (figure 1 of the post) ---------- */
function G(L) {
  const {W, H, nar, pad} = L;
  if (!nar) {
    const lx = Math.round(W * .24), lw = Math.round(W * .42), lh = 58, gap = 26, sh = 4 * lh + 3 * gap;
    const ly0 = Math.round((H - sh) / 2) - 2, R = lx + lw;
    const lay = [0, 1, 2, 3].map(i => ({x: lx, y: ly0 + (3 - i) * (lh + gap), w: lw, h: lh}));
    const A = {x: pad, y: lay[1].y - 8, w: lx - pad - 64}; A.h = lay[0].y + lh - A.y;
    const B = {x: R + 76, y: lay[3].y - 8}; B.w = W - pad - B.x; B.h = lay[2].y + lh - B.y;
    const D = {x: lx - 14, y: ly0 - 30, w: lw + 14 + 58, h: sh + 30 + 14};
    const yT = lay[0].y + Math.round(lh * .62), yN = lay[1].y + Math.round(lh * .55), yB = lay[3].y + 14, yS = lay[0].y + lh - 10;
    const P = {
      aT: [[A.x + A.w, yT], [lx, yT]], aN: [[A.x + A.w, yN], [lx, yN]],
      aB: [[R, yB], [B.x, yB]], sB: [[B.x + 24, B.y + B.h], [B.x + 24, yS], [R, yS]]
    };
    const dx = [R + 14, R + 28, R + 42], dy = [lay[0].y + 10, lay[0].y + 19, lay[0].y + 28];
    return fin({nar, lx, lw, lh, gap, R, lay, A, B, D, P, dx, dy, ct: 31, lt: 20});
  }
  const lx = pad + 24, lw = W - 2 * pad - 24 - 60, lh = 52, gap = 24, sh = 4 * lh + 3 * gap, R = lx + lw;
  const B = {x: pad, y: 8, w: W - 2 * pad, h: 46};
  const ly0 = B.y + B.h + 34 + 26;
  const lay = [0, 1, 2, 3].map(i => ({x: lx, y: ly0 + (3 - i) * (lh + gap), w: lw, h: lh}));
  const D = {x: lx - 12, y: ly0 - 26, w: lw + 12 + 50, h: sh + 26 + 12};
  const A = {x: pad, y: D.y + D.h + 34, w: W - 2 * pad, h: 60};
  const xc = lx + Math.round(lw * .5), xb = lx + Math.round(lw * .62), yN = lay[1].y + Math.round(lh * .55), yS = lay[0].y + lh - 9;
  const P = {
    aT: [[xc, A.y], [xc, lay[0].y + lh]], aN: [[pad + 8, A.y], [pad + 8, yN], [lx, yN]],
    aB: [[xb, lay[3].y], [xb, B.y + B.h]], sB: [[W - pad - 4, B.y + B.h], [W - pad - 4, yS], [R, yS]]
  };
  const dx = [R + 12, R + 24, R + 36], dy = [lay[0].y + 9, lay[0].y + 17, lay[0].y + 25];
  return fin({nar, lx, lw, lh, gap, R, lay, A, B, D, P, dx, dy, ct: 27, lt: 18});
  function fin(g) {
    for (let k = 0; k < 3; k++) {                 /* dreaming: transcripts → layer k+1 (right side, nested) */
      const yt = g.lay[k + 1].y + g.lh - 12;
      g.P['d' + k] = [[g.R, g.dy[k]], [g.dx[k], g.dy[k]], [g.dx[k], yt], [g.R + 1, yt]];
    }
    const xn = g.lx + Math.round(g.lw * .8);
    [1, 2].forEach(j => {                         /* neighbouring upper layers, both directions */
      g.P['u' + j] = [[xn, g.lay[j].y - 2], [xn, g.lay[j + 1].y + g.lh + 2]];
      g.P['w' + j] = [[xn + 12, g.lay[j + 1].y + g.lh + 2], [xn + 12, g.lay[j].y - 2]];
    });
    const p = Math.min(14, Math.floor((g.lw - 24) / 24));
    g.cell = {n: 24, p, sz: p - 2, x0: g.lx + 12, top: g.lay[0].y + g.ct + 1};
    g.cc = i => [g.cell.x0 + i * p + (p - 2) / 2, g.cell.top + (p - 2) / 2];
    g.chipY = j => g.lay[j].y + g.ct - 1;
    return g;
  }
}
const NM = ['会话记录', '记忆笔记', '记忆表征', '注入上下文'];
const SBW = ['transcripts · 可检索的事件日志', 'memory notes · Claude 写的笔记', 'representations · 如 wiki', 'injected context · 每次会话都加载'];
const SBN = ['可检索的事件日志', 'Claude 自己写的', '如 wiki', '每次会话都加载'];
const EV = ['用户消息', '工具调用', '工具结果', '回复'];
const RN = [[0, .5], [.11, .05], [.2, .95], [.32, .45], [.44, .05], [.52, .8], [.63, .35], [.75, .95], [.86, .15], [1, .6]];
const RE = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6], [5, 6], [6, 7], [6, 8], [7, 9], [8, 9], [5, 7], [1, 4]];
const AC = {aT: 'q', aN: 'q', d0: 'k', d1: 'k', d2: 'k', u1: 'k', w1: 'k', u2: 'k', w2: 'k', aB: 'o', sB: 'ink2'};

function hier(L, o) {
  const g = G(L), n = [], nar = g.nar, lo = o.lo || [1, 1, 1, 1], hl = o.hl || [];
  const oD = o.D == null ? 1 : o.D;
  n.push(bxn('D', g.D.x, g.D.y, g.D.w, g.D.h, {fill: 'k', tint: .035, stroke: 'k', dash: true, sw: 1.3, rx: 14, o: oD}));
  n.push(tx('Dl', g.D.x + 10, g.D.y + 18, nar ? '做梦 dreaming · 离线' : '做梦 dreaming · 离线（会话之间）', 't-sm', 'k', oD));
  for (let i = 0; i < 4; i++) {
    const r = g.lay[i], op = lo[i], h = hl.includes(i);
    n.push(bxn('L' + i, r.x, r.y, r.w, r.h, {fill: LC[i], tint: h ? .17 : .07, stroke: LC[i], sw: h ? 2.6 : 1.4, o: op}));
    n.push(tx('Ln' + i, r.x + 12, r.y + g.lt, NM[i], 't-ttl', LC[i], op));
    n.push(tx('Ls' + i, r.x + r.w - 10, r.y + g.lt, (r.w >= 340 ? SBW : SBN)[i], 't-sm t-e', null, op));
  }
  /* transcripts: event cells */
  const c = g.cell; let de = '', df = '', ds = '';
  for (let i = 0; i < c.n; i++) {
    const d = rp(c.x0 + i * c.p, c.top, c.sz, c.sz, 2);
    if (i < (o.cells || 0)) { if (o.sal && o.sal.includes(i)) ds += d; else df += d; } else de += d;
  }
  n.push(fp('ce', de, 'line', lo[0]), fp('cf', df, 'x', .55 * lo[0]), fp('cs', ds, 'q', .9 * lo[0]));
  if (o.scan != null) {
    const sx = c.x0 + o.scan * c.p - 3;
    n.push({t: 'path', k: 'scan', d: rp(sx, c.top - 3, 3 * c.p + 4, c.sz + 6, 4), cls: 'pth', stroke: 'k', sw: 2.2, o: o.scanO == null ? 1 : o.scanO});
  } else n.push({t: 'path', k: 'scan', d: 'M0 0', cls: 'pth', stroke: 'k', o: 0});
  if (o.mark != null) n.push({t: 'path', k: 'mark', d: rp(c.x0 + o.mark * c.p - 2, c.top - 2, c.sz + 4, c.sz + 4, 3), cls: 'pth', stroke: 'k', sw: 2, o: o.markO == null ? 1 : o.markO});
  /* notes and injected chips */
  [[1, 'N', o.notes], [3, 'I', o.inj]].forEach(([j, kk, list]) => {
    let x = g.lx + 12;
    (list || []).forEach((it, i) => {
      if (it.x != null) x = g.lx + it.x;
      const ch = chip(kk + i, x, g.chipY(j), it.s, it.c || LC[j], (it.o == null ? 1 : it.o) * lo[j], {dash: it.dash, sw: it.sw || 1.3});
      n.push(ch.node); x += ch.w + 6;
    });
  });
  if (o.budget) {
    const bw = o.budget[nar ? 1 : 0];
    n.push({t: 'path', k: 'bud', d: rp(g.lx + 7, g.chipY(3) - 4, bw, 30, 8), cls: 'pth', stroke: 'o', sw: 1.6, dash: true, o: o.budgetO == null ? 1 : o.budgetO});
    n.push(tx('budl', g.lx + 7 + bw + 6, g.chipY(3) + 15, nar ? '预算' : '小预算', 't-sm', 'o', o.budgetO == null ? 1 : o.budgetO));
  }
  /* representations: a small linked graph */
  if (o.reps != null) {
    const gw = Math.min(nar ? 150 : 230, g.lw - 24), gx = g.lx + 14, gy = g.lay[2].y + g.ct + 2, gh = g.lh - g.ct - 10;
    const P = RN.map(([u, v]) => [gx + u * gw, gy + v * gh]), m = Math.round(o.reps * RN.length);
    let de2 = '', dn = '';
    RE.forEach(([a, b]) => { if (a < m && b < m) de2 += `M${P[a][0].toFixed(1)} ${P[a][1].toFixed(1)}L${P[b][0].toFixed(1)} ${P[b][1].toFixed(1)}`; });
    P.forEach((p, i) => { if (i < m) dn += circD(p[0], p[1], 3.2); });
    n.push(ln('rE', de2 || 'M0 0', 's', 1.2, .8 * lo[2]), fp('rN', dn, 's', lo[2]));
  } else n.push(ln('rE', 'M0 0', 's', 1, 0), fp('rN', 'M0 0', 's', 0));
  /* sessions */
  const oA = o.A == null ? 1 : o.A, oB = o.B == null ? 1 : o.B, A = g.A, B = g.B;
  n.push(bxn('A', A.x, A.y, A.w, A.h, {fill: 'q', tint: o.Ahl ? .14 : .06, stroke: 'q', sw: o.Ahl ? 2.4 : 1.4, o: oA}));
  n.push(tx('At', A.x + 10, A.y + 20, A.w >= 130 ? '会话 N · 进行中' : '会话 N', 't-ttl', 'q', oA));
  EV.forEach((s, i) => {
    const w = nar ? (A.w - 20 - 18) / 4 : A.w - 20, x = nar ? A.x + 10 + i * (w + 6) : A.x + 10, y = nar ? A.y + 30 : A.y + 34 + i * 26;
    n.push(bxn('ev' + i, x, y, w, 20, {label: s, lcls: 't-sm', fill: 'q', tint: o.ev === i ? .32 : .1, stroke: o.ev === i ? 'q' : 'line', sw: 1.2, rx: 5, o: oA}));
  });
  n.push(bxn('B', B.x, B.y, B.w, B.h, {fill: 'q', tint: o.Bhl ? .14 : .06, stroke: 'q', sw: o.Bhl ? 2.4 : 1.4, o: oB}));
  if (nar) {
    n.push(tx('Bt', B.x + 10, B.y + 29, '会话 N+1', 't-ttl', 'q', oB));
    n.push(tx('Bs1', B.x + B.w - 10, B.y + 29, o.Bsub || '开头加载注入上下文', 't-sm t-e', null, oB));
    n.push(tx('Bs2', 0, 0, '', 't-sm', null, 0), tx('Bs3', 0, 0, '', 't-sm', null, 0));
  } else {
    n.push(tx('Bt', B.x + 10, B.y + 22, '会话 N+1', 't-ttl', 'q', oB));
    n.push(tx('Bs1', B.x + 10, B.y + 44, '开头加载注入上下文', 't-sm', null, oB));
    n.push(tx('Bs2', B.x + 10, B.y + 63, '其余各层按需检索', 't-sm', null, oB));
    n.push(tx('Bs3', B.x + 10, B.y + 96, o.Bsub || '', 't-sm', 'o', oB));
  }
  /* arrows */
  const AR = o.ar || {};
  Object.keys(AC).forEach(k => {
    const v = AR[k] || 0, hot = (o.hot || []).includes(k);
    n.push(ar('a_' + k, polyD(g.P[k]), AC[k], v, hot ? 3 : 1.8, k === 'sB'));
  });
  const lab = (k, x, y, s, cls, c) => n.push(tx('al_' + k, x, y, s, cls, c, AR[k] ? Math.min(1, AR[k] * 1.2) : 0));
  if (nar) {
    lab('aT', g.P.aT[0][0] + 6, g.A.y - 12, '记录', 't-sm', 'q');
    lab('aN', g.P.aN[0][0] + 6, g.A.y - 12, '写笔记', 't-sm', 'q');
    lab('aB', g.P.aB[0][0] + 6, g.B.y + g.B.h + 22, '加载', 't-sm', 'o');
    lab('sB', g.P.sB[0][0] - 6, g.B.y + g.B.h + 22, '按需检索', 't-sm t-e', null);
  } else {
    lab('aT', g.lx - 40, g.P.aT[0][1] - 7, '记录', 't-sm t-c', 'q');
    lab('aN', g.lx - 40, g.P.aN[0][1] - 7, '写笔记', 't-sm t-c', 'q');
    lab('aB', g.R + 36, g.P.aB[0][1] - 7, '加载', 't-sm t-c', 'o');
    lab('sB', g.P.sB[0][0] + 6, (g.B.y + g.B.h + g.P.sB[1][1]) / 2, '按需检索', 't-sm', null);
  }
  return {g, n};
}
/* bottom caption: one line on wide, up to two on narrow */
function cap(n, L, a, b, o, c) {
  if (L.nar) { n.push(tx('cp1', L.W / 2, L.H - 52, a, 't-sm t-c', c, o)); n.push(tx('cp2', L.W / 2, L.H - 30, b || '', 't-sm t-c', c, o)); }
  else { n.push(tx('cp1', L.W / 2, L.H - 34, b ? a + '；' + b : a, 't-sm t-c', c, o)); n.push(tx('cp2', 0, 0, '', 't-sm', null, 0)); }
}

/* ---------- steps ---------- */
const steps = [
/* 1 */
{title: '人脑的分工：在线编码，离线巩固', dur: 4200, hold: 3200,
 body: '<p>人在生活中持续编码记忆：<b>海马体（hippocampus）</b>即时捕获经历，记得快、马上可用，但只有一部分经历会被巩固成长期知识。</p><p>巩固多发生在大脑「离线」时：睡眠和安静休息时，海马体回放近期经历，把它们提炼、整合进<b>新皮层（neocortex）</b>。</p><p>Agent 记忆可以照搬这种分工：工作过程留在日志/会话记录里；会话之间的空闲时间用来回看日志、纠错、写新笔记——即睡眠时计算（sleep-time compute），常被称为<b class="k">做梦（dreaming）</b>。</p>',
 f: '白天：快速编码（在线） → 睡眠：回放与巩固（离线）',
 shapes: [['在线', '会话进行中即时记下：快，但只看得到眼前'], ['离线', '会话之间回读日志、整理记忆：做梦（dreaming）'], ['出处', 'sleep-time compute：Letta 与 UC Berkeley 提出']],
 draw(L, t) {
  const n = [], nar = L.nar, W = L.W;
  const x0 = nar ? L.pad : L.pad + 84, gx = nar ? 26 : 70, bh = nar ? 70 : 76;
  const bw = Math.min(190, (W - x0 - L.pad - 2 * gx) / 3), tot = 3 * bw + 2 * gx;
  const xL = x0 + (W - L.pad - x0 - tot) / 2, X = i => xL + i * (bw + gx);
  const rows = [
    {k: 'h', y: nar ? 150 : Math.round(L.H * .3), name: '人脑', B: [['经历', '白天不断发生', '不断发生'], ['海马体', '即时捕获，记得快', '即时捕获'], ['新皮层', '长期知识', '长期知识']], a: ['在线编码', '睡眠回放'], o: 1, t0: 0},
    {k: 'a', y: nar ? 390 : Math.round(L.H * .68), name: 'Agent', B: [['会话', '消息与工具调用', '消息与工具'], ['会话记录', 'transcripts', '日志'], ['记忆', '笔记、wiki…', '笔记、wiki']], a: ['在线记录', '做梦'], o: seg(t, .46, .6), t0: .5}
  ];
  rows.forEach(r => {
    const top = r.y - bh / 2, c = (i, s) => s;
    n.push(tx(r.k + 'nm', nar ? L.pad : L.pad, nar ? top - 16 : r.y + 6, r.name, 't-ttl', r.k === 'h' ? 'ink' : 'q', r.o));
    r.B.forEach(([lb, s1, s2], i) => n.push(bxn(r.k + 'b' + i, X(i), top, bw, bh, {label: lb, lcls: 't-ttl', sub: nar ? s2 : s1, fill: i === 0 ? 'q' : i === 1 ? 'x' : 'v', tint: .08, stroke: i === 0 ? 'q' : i === 1 ? 'x' : 'v', o: r.o})));
    [0, 1].forEach(j => {
      const xa = X(j) + bw + 4, xb = X(j + 1) - 6;
      n.push(ar(r.k + 'ar' + j, `M${xa} ${r.y}H${xb}`, j ? 'k' : 'q', r.o, 2, j === 1));
      if (nar) n.push(tx(r.k + 'al' + j, (xa + xb) / 2, top + bh + 20, r.a[j], 't-sm t-c', j ? 'k' : 'q', r.o));
      else n.push(tx(r.k + 'al' + j, (xa + xb) / 2, r.y - 12, r.a[j], 't-sm t-c', j ? 'k' : 'q', r.o));
    });
    /* six experiences flow in, only two get consolidated */
    const slot = (b, i) => [X(b) + bw / 2 + (i - 2.5) * 10, top + bh - 9];
    for (let i = 0; i < 6; i++) {
      const ta = r.t0 + .03 + i * .045, u = seg(t, ta, ta + .1);
      const pts = [[X(0) + bw, r.y], [X(1) - 2, r.y], slot(1, i)];
      n.push(tok(r.k + 'p' + i, pts, u, 'q', 4));
      const cons = i === 1 || i === 4, uc = seg(t, r.t0 + .36, r.t0 + .46);
      const here = u >= 1 && !(cons && uc > 0);
      n.push(dot(r.k + 's' + i, ...slot(1, i), 3.6, cons ? 'v' : 'x', here ? (cons || uc <= 0 ? 1 : .35) * r.o : 0));
      if (cons) {
        const j = i === 1 ? 2 : 3;
        n.push(tok(r.k + 'c' + i, [slot(1, i), [X(1) + bw, r.y], [X(2) - 2, r.y], slot(2, j)], uc, 'k', 4));
        n.push(dot(r.k + 't' + i, ...slot(2, j), 3.6, 'v', uc >= 1 ? r.o : 0));
      }
    }
  });
  for (let i = 0; i < 3; i++) n.push(ln('cor' + i, `M${X(i) + bw / 2} ${rows[0].y + bh / 2 + (nar ? 30 : 8)}V${rows[1].y - bh / 2 - (nar ? 30 : 8)}`, 'ink2', 1, .5 * rows[1].o, true));
  if (!nar) n.push(tx('cor', X(1) + bw / 2 + 10, (rows[0].y + rows[1].y) / 2 + 5, '同样的分工', 't-sm', null, rows[1].o));
  return {nodes: n, ro: t < .5 ? '6 个经历都先进入海马体，只有 2 个在「睡眠回放」后进入新皮层（个数为示意）。' : 'Agent 版：会话里发生的一切先进会话记录；会话之间再由做梦（dreaming）回读、提炼成记忆。'};
 }},
/* 2 */
{title: '记忆层级：从下到上四层', own: false, dur: 3600, hold: 3600,
 body: '<p>本文的「Agent 记忆」指 Claude 从经验（与用户的交互、被分配的任务）中获得、跨会话保留、并存成以后能读到的上下文的知识；<b>不包括</b>权重（weights）变化、单次对话内的上下文学习（in-context learning）和压缩（compaction）。</p><p>按原文图 1，从下到上四层：<b>会话记录</b>（transcripts，可检索的事件日志）→ Claude 写的<b class="v">记忆笔记</b>（memory notes）→ wiki 等<b class="s">记忆表征</b>（memory representations）→ 每次会话都会加载的<b class="o">注入上下文</b>（injected context）。</p><p>它们夹在「这一次会话」和「下一次会话」之间；虚线框是会话之间离线运行的做梦（dreaming）。</p>',
 f: '会话记录 → 记忆笔记 → 记忆表征（wiki）→ 注入上下文',
 shapes: [['会话记录', '最全、最原始；需要时检索'], ['记忆笔记', '会话中挑显著的写下'], ['记忆表征', '如 wiki：页面互相链接，像一张地图'], ['注入上下文', '会话开头自动加载，必须小']],
 code: '<span class="c"># 示意目录（层级对应关系，不是原文的真实路径）</span>\nMEMORY.md      <span class="c"># 注入上下文：开头加载，保持小</span>\nwiki/          <span class="c"># 记忆表征：互相链接的主题页</span>\nnotes/         <span class="c"># 记忆笔记：Claude 在会话中写</span>\ntranscripts/   <span class="c"># 会话记录：完整事件日志，可检索</span>',
 draw(L, t) {
  const lo = [0, 1, 2, 3].map(i => seg(t, .06 + i * .15, .22 + i * .15));
  const {n} = hier(L, {lo, A: seg(t, .7, .85), B: seg(t, .7, .85), D: seg(t, .75, .95) * .8, cells: 0, reps: lo[2] > .5 ? 1 : 0});
  const o = seg(t, .82, 1), y = L.H - (L.nar ? 48 : 44);
  const items = L.nar ? [['权重', 'k'], ['上下文学习', 'k'], ['压缩', 'k']] : [['权重 weights', 'k'], ['上下文学习 in-context learning', 'k'], ['压缩 compaction', 'k']];
  const lab = L.nar ? '不算记忆：' : '不属于本文所说的「记忆」：', lw = est(lab) + 10;
  const ws = items.map(([s]) => Math.round(est(s) + 16)), tot = lw + ws.reduce((a, b) => a + b, 0) + 8 * (ws.length - 1);
  let x = (L.W - tot) / 2;
  n.push(tx('exl', x, y + 16, lab, 't-sm', null, o)); x += lw;
  items.forEach(([s, c], i) => {
    n.push(chip('ex' + i, x, y, s, 'ink2', o, {dash: true}).node);
    n.push(ln('exs' + i, `M${x + 4} ${y + 11}H${x + ws[i] - 4}`, 'k', 1.6, o));
    x += ws[i] + 8;
  });
  return {nodes: n, ro: '越往上越精炼、越容易被下一个会话直接用到；越往下越完整、越原始。'};
 }},
/* 3 */
{title: '会话中（在线）：全记进会话记录，挑显著的写笔记', own: false, dur: 5200, hold: 3400,
 body: '<p>会话进行时，每一步工作都会作为事件留在<b>会话记录</b>里——完整但未加工。同时，Claude 可以在事件发生时给<b class="q">显著（salient）</b>的事件打标签以便以后查找，或者用记忆工具把它直接写进记忆库，比如一个装记忆笔记的文件夹（原文图 2）。</p><p>类比人脑：经历前后释放的化学信号会把一段记忆「标记」为重要，被标记的记忆在离线时更常被回放（replay）。</p><p>难点是：还不知道后面会发生什么，此刻怎么判断什么重要？</p>',
 f: '事件 → 会话记录（全部） &nbsp;·&nbsp; 显著事件 → 记忆笔记（少数）',
 shapes: [['在线箭头 1', '会话 → 会话记录：自动记下全部事件'], ['在线箭头 2', '会话 → 记忆笔记：Claude 判断显著才写']],
 code: '<span class="c"># 伪代码（示意）</span>\non_event(e):\n    transcript.append(e)           <span class="c"># 全部记下</span>\n    if judged_salient(e):          <span class="c"># 由模型自己判断</span>\n        memory_tool.write(note_of(e))   <span class="c"># 写进 notes/</span>',
 draw(L, t) {
  const NE = 16, SAL = [3, 8, 13], te = e => .04 + e * .034, dt = .07;
  let cells = 0; for (let e = 0; e < NE; e++) if (t >= te(e) + dt) cells = e + 1;
  const g0 = G(L), cur = Math.min(NE - 1, Math.max(0, Math.floor((t - .04) / .034)));
  const notes = [['事实'], ['规则'], ['计划']].map(([s], k) => ({s, o: t >= te(SAL[k]) + .13 ? 1 : 0}));
  const {g, n} = hier(L, {lo: [1, 1, .3, .3], A: 1, Ahl: t < .62, B: .35, D: .22, cells, sal: SAL, notes, ar: {aT: 1, aN: 1}, hot: ['aN'], ev: t < .6 ? cur % 4 : -1});
  for (let e = 0; e < NE; e++) {
    const u = seg(t, te(e), te(e) + dt), pts = g.P.aT.concat([g.cc(e)]);
    n.push(tok('pe' + e, pts, u, SAL.includes(e) ? 'q' : 'ink2', 4.5));
  }
  SAL.forEach((e, k) => {
    let x = g.lx + 12; for (let j = 0; j < k; j++) x += Math.round(est(notes[j].s) + 16) + 6;
    const pts = g.P.aN.concat([[x + 18, g.chipY(1) + 11]]);
    n.push(tok('pn' + k, pts, seg(t, te(e) + .02, te(e) + .13), 'q', 5.5));
  });
  cap(n, L, '在线只走两条箭头：事件 → 会话记录（全部）', '显著事件 → 记忆笔记（少数）', seg(t, .6, .8), 'q');
  return {nodes: n, ro: `已记录 <b>${cells}</b> / 16 个事件，其中 ${SAL.filter(e => e < cells).length} 个被判为显著并写成笔记（格子与事件数为示意）。`};
 }},
/* 4 */
{title: '记忆是一种预测：CL-Bench 上的学习闭环', dur: 5600, hold: 3400,
 body: '<p>写下一条规则，就是预测它描述的模式还会再出现；写下一条已验证的事实，就是预测未来的会话会想直接依赖它而不再复核。</p><p>CL-Bench 1.0 的数据库任务：Claude 查库回答一连串问题，每答完一题就被告知正确答案，并可以写记忆。实验用 Claude Managed Agents，<b>每题都在全新会话里开始</b>，唯一例外是一个跨会话持久的<b class="v">记忆目录</b>。</p><p>理想的学习闭环：答错 → 记录失败 → 提出原因的理论 → 检验理论 → 变成以后怎么答的规则。</p>',
 f: '答错 → 记录失败 → 提出理论 → 检验 → 写成规则 → 下一题',
 shapes: [['Sonnet 4.6', '只走到「提出理论」：一堆文件，各列几条未检验的猜测'], ['Opus 4.7', '合并成一份参考文档，标出已核实 / 未确认'], ['Sonnet 5', '判分后标「已确认」，答错就写更正'], ['Opus 5', '第一个闭环：规则 + 怎么知道它成立、旧题答案、陷阱警告'], ['Opus 5.5 / Sonnet 5.5', '同样闭环，记下验证过的规则']],
 code: '<span class="c"># 实验流程（据原文；图 3 右图横轴为 30 道题）</span>\nfor q in questions:\n    s = new_session(mount=memory_dir)   <span class="c"># 全新会话</span>\n    ans = s.answer(q)\n    s.tell(correct_answer(q))\n    s.maybe_write(memory_dir)           <span class="c"># 写什么由 Claude 决定</span>',
 draw(L, t) {
  const n = mini(L, [1], 'CL-Bench：记忆目录（笔记层）'), nar = L.nar, W = L.W;
  const lw = nar ? W - 2 * L.pad : Math.round(W * .46) - L.pad;
  const sw = Math.min(124, (lw - 2 * 12) / 3), sh = 50, sy = nar ? 64 : 92;
  const dir = {x: L.pad, y: nar ? 150 : 232, w: lw, h: nar ? 86 : 100};
  const sX = k => L.pad + (lw - 3 * sw - 24) / 2 + k * (sw + 12);
  n.push(bxn('dir', dir.x, dir.y, dir.w, dir.h, {fill: 'v', tint: .07, stroke: 'v', sw: 1.6}));
  n.push(tx('dirt', dir.x + 12, dir.y + 22, nar ? '记忆目录 · 跨会话保留' : '记忆目录 memory directory · 跨会话保留', 't-ttl', 'v'));
  const CH = ['规则 + 依据', '旧题答案', '陷阱警告'];
  let cx = dir.x + 12;
  for (let k = 0; k < 3; k++) {
    const a = .06 + k * .3, act = t >= a && t < a + .28, done = t >= a + .28;
    n.push(bxn('se' + k, sX(k), sy, sw, sh, {label: `第 ${k + 1} 题`, lcls: 't-mid', sub: done ? '会话结束' : '全新会话', fill: 'q', tint: act ? .2 : .06, stroke: 'q', sw: act ? 2.4 : 1.3, o: t < a ? .3 : done ? .5 : 1}));
    const xr = sX(k) + sw * .3, xw = sX(k) + sw * .7;
    n.push(ar('rd' + k, `M${xr} ${dir.y - 2}V${sy + sh + 6}`, 'q', k && t >= a ? 1 : 0, 1.6, true));
    n.push(ar('wr' + k, `M${xw} ${sy + sh + 2}V${dir.y - 6}`, 'v', t >= a + .14 ? 1 : 0, 1.8));
    if (k) n.push(tok('pr' + k, [[xr, dir.y], [xr, sy + sh]], seg(t, a, a + .08), 'q', 4.5));
    n.push(tok('pw' + k, [[xw, sy + sh], [xw, dir.y]], seg(t, a + .16, a + .26), 'v', 4.5));
    const c = chip('dc' + k, cx, dir.y + (nar ? 36 : 40), CH[k], 'v', t >= a + .26 ? 1 : 0); n.push(c.node); cx += c.w + 8;
  }
  n.push(tx('rdl', sX(1) + sw * .3 - 6, (sy + sh + dir.y) / 2 + 5, '读', 't-sm t-e', 'q', seg(t, .36, .4)));
  n.push(tx('wrl', sX(0) + sw * .7 + 6, (sy + sh + dir.y) / 2 + 5, '写', 't-sm', 'v', seg(t, .2, .24)));
  n.push(tx('dirs', dir.x + 12, dir.y + dir.h - 12, nar ? '每题之后被告知正确答案' : '每答完一题被告知正确答案；写什么由 Claude 自己决定', 't-sm', null, 1));
  /* loop ring */
  const cxr = nar ? W / 2 : L.pad + lw + (W - L.pad - lw - L.pad) / 2 + 10, cyr = nar ? 410 : Math.round(L.H * .52);
  const r = nar ? Math.min(100, W / 2 - L.pad - 44) : Math.min(124, (W - lw - 2 * L.pad) / 2 - 56, (L.H - 190) / 2);
  const ST = ['答错', '记录失败', '提出理论', '检验理论', '写成规则'], ang = i => -Math.PI / 2 + i * 2 * Math.PI / 5;
  const pr = seg(t, .1, 1) * 1.0, pa = -Math.PI / 2 + pr * 2 * Math.PI;
  const bw = nar ? 78 : 88, bh = 30, dl = (bw / 2 + 10) / r;
  ST.forEach((s, i) => {
    const a1 = ang(i) + dl * .9, a2 = ang(i + 1) - dl * .9;
    n.push(ar('lp' + i, `M${cxr + r * Math.cos(a1)} ${cyr + r * Math.sin(a1)}A${r} ${r} 0 0 1 ${cxr + r * Math.cos(a2)} ${cyr + r * Math.sin(a2)}`, i === 4 ? 'v' : 'ink2', 1, 1.8));
    const near = Math.abs(((pa - ang(i)) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI) < .35;
    n.push(bxn('ls' + i, cxr + r * Math.cos(ang(i)) - bw / 2, cyr + r * Math.sin(ang(i)) - bh / 2, bw, bh, {label: s, lcls: 't-sm', fill: i === 4 ? 'v' : i === 0 ? 'k' : 'x', tint: near ? .3 : .09, stroke: i === 4 ? 'v' : i === 0 ? 'k' : 'x', sw: near ? 2.2 : 1.2, rx: 8}));
  });
  n.push(dot('lpd', cxr + r * Math.cos(pa), cyr + r * Math.sin(pa), 6, 'accent', t > .1 && t < 1 ? 1 : 0));
  n.push(tx('lpt', cxr, cyr - 2, '学习闭环', 't-ttl t-c'));
  n.push(tx('lps', cxr, cyr + 18, '（原文描述）', 't-sm t-c'));
  return {nodes: n, ro: '每题一个全新会话：第 1 题时目录是空的；之后每个会话先读目录、答题、得知答案，再决定写什么（图中 3 题为示意，chip 内容取自原文对 Opus 5 笔记的描述）。'};
 }},
/* 5 */
{title: 'CL-Bench 结果：无状态基线 vs 记忆目录', dur: 4200, hold: 3800,
 body: '<p>原文图 3 左：6 个模型在数据库任务上的平均奖励。<b>无状态基线</b>（stateless baseline）每题从零开始；<b class="v">记忆</b>组可以读写跨会话的记忆目录。</p><p>只停在「未检验的猜测」的 Sonnet 4.6 几乎没从记忆里得到好处（0.330 → 0.364）；Opus 4.7、Sonnet 5、Opus 5 的增益都在 0.26 以上。</p><p>Opus 5.5 和 Sonnet 5.5 同样闭环：有记忆时和 Opus 5 差不多（0.838、0.833 vs 0.828），只是无记忆的基线略高。</p>',
 f: '增益 = 记忆组 − 无状态基线',
 shapes: CLB.map(([m, a, b]) => [m, `${a.toFixed(3)} → ${b.toFixed(3)}`]),
 draw(L, t) {
  const n = mini(L, [1], 'CL-Bench 数据库任务（图 3 左）'), nar = L.nar, W = L.W;
  const x0 = L.pad + (nar ? 82 : 110), x1 = W - L.pad - (nar ? 96 : 120), top = nar ? 96 : 100, bot = L.H - (nar ? 74 : 64);
  const X = v => x0 + v * (x1 - x0), rh = (bot - top) / CLB.length, bh = Math.min(18, rh * .3);
  [0, .25, .5, .75, 1].forEach((v, i) => {
    n.push(ln('gx' + i, `M${X(v)} ${top - 6}V${bot}`, 'line', 1, 1));
    n.push(tx('gxl' + i, X(v), bot + 20, v === 0 ? '0' : v === 1 ? '1' : v.toFixed(2), 't-sm t-c'));
  });
  n.push(tx('xn', (x0 + x1) / 2, bot + 42, '平均奖励（mean reward）', 't-sm t-c'));
  const ly = nar ? 74 : 72;
  n.push(fp('lg0', rp(x0, ly - 10, 14, 12, 3), 'x', .55), tx('lg0t', x0 + 20, ly, '无状态基线', 't-sm'));
  n.push(fp('lg1', rp(x0 + 110, ly - 10, 14, 12, 3), 'v', .9), tx('lg1t', x0 + 130, ly, '记忆目录', 't-sm'));
  n.push(tx('dh', W - L.pad, ly, '增益', 't-sm t-e', 'v'));
  CLB.forEach(([m, a, b], i) => {
    const y = top + i * rh + (rh - 2 * bh - 4) / 2, ea = ease(seg(t, .05 + i * .03, .4 + i * .03)), eb = ease(seg(t, .35 + i * .04, .75 + i * .04));
    n.push(tx('m' + i, x0 - 10, y + bh + 6, m, nar ? 't-sm t-e' : 't-mid t-e', 'ink'));
    n.push(fp('ba' + i, rp(x0, y, Math.max(1, (X(a) - x0) * ea), bh, 3), 'x', .55));
    n.push(fp('bb' + i, rp(x0, y + bh + 4, Math.max(1, (X(b) - x0) * eb), bh, 3), 'v', .9));
    n.push(tx('va' + i, X(a * ea) + 6, y + bh - 4, a.toFixed(3), 't-sm', null, seg(t, .3, .45)));
    n.push(tx('vb' + i, X(b * eb) + 6, y + 2 * bh, b.toFixed(3), 't-sm', 'v', seg(t, .7, .85)));
    n.push(tx('dv' + i, W - L.pad, y + bh + 6, '+' + (b - a).toFixed(3), nar ? 't-sm t-e' : 't-mid t-e', i === 5 ? 'k' : 'v', seg(t, .85, 1)));
  });
  return {nodes: n, ro: '柱长与数字都来自原文图 3 左；右侧「增益」由原文两组数字相减得到。Opus 4.7 的增益（+0.317）最大，Sonnet 4.6（+0.034）最小。'};
 }},
/* 6 */
{title: '告诉它记忆「为什么用」，别规定「怎么用」', dur: 4600, hold: 3800,
 body: '<p>CL-Bench 上只告诉 Claude「有一个记忆文件夹可用」，这点一般性指导就足以让 Opus 4.7 和 Opus 5 有效使用记忆。反过来加一条「<b class="k">只记录失败</b>」的固定规则，Opus 5 和 Opus 4.7 都丢掉了记忆带来的大部分增益（图 5 右）。</p><p>引导主要帮老模型：Sonnet 4.6 常常不读记忆目录、也不检验自己的理论；提示它<b class="q">答题前先读记忆、再显式检验理论</b>，分数几乎翻倍（图 5 左）。Sonnet 5 不用提示，10 次里有 9 次先读记忆；Sonnet 4.6 不到一半。</p>',
 f: '强模型：给目的，不给流程 &nbsp;·&nbsp; 老模型：给流程更有用',
 shapes: [['Sonnet 4.6', '0.330 基线 → 0.364 记忆 → 0.641 记忆 + 改进指令'], ['参考线', 'Opus 4.7 记忆 0.700；Opus 5 记忆 0.828'], ['只记录失败', 'Opus 5 −0.234，Opus 4.7 −0.150，Sonnet 4.6 −0.020']],
 code: '<span class="c"># 指导方式（示意，非原文提示词）</span>\n<span class="c"># ✓ 只说明有记忆可用 / 记忆是干什么的</span>\n"有一个记忆文件夹可用"\n<span class="c"># ✗ 固定规则：强模型反而变差</span>\n"只记录失败"\n<span class="c"># ✓ 对 Sonnet 4.6：先读记忆，再显式检验理论</span>',
 draw(L, t) {
  const n = mini(L, [1], '引导 Claude 写记忆（图 5）'), nar = L.nar, W = L.W;
  const A = nar ? {x: L.pad + 40, y: 92, w: W - 2 * L.pad - 140, h: 190} : {x: L.pad + 44, y: 104, w: Math.round(W * .46) - L.pad - 44 - 110, h: L.H - 104 - 92};
  const Y = v => A.y + A.h - v / .9 * A.h;
  plotAxes(n, 'l', A, {Y, yt: [[0, '0'], [.3, '0.3'], [.6, '0.6'], [.9, '0.9']]});
  n.push(tx('lt', A.x - 30, A.y - 22, 'Sonnet 4.6 · 数据库任务平均奖励', 't-mid'));
  const BS = [['基线', .330, 'x'], ['有记忆', .364, 'v'], ['记忆 + 改进指令', .641, 'q']];
  const cw = A.w / 3, bw = Math.min(54, cw * .55);
  BS.forEach(([s, v, c], i) => {
    const cx = A.x + (i + .5) * cw, e = ease(seg(t, .05 + i * .18, .3 + i * .18));
    n.push(fp('sb' + i, rp(cx - bw / 2, Y(v * e), bw, Y(0) - Y(v * e), 4), c, c === 'x' ? .55 : .9));
    n.push(tx('sv' + i, cx, Y(v * e) - 8, v.toFixed(3), 't-sm t-c', c === 'x' ? null : c, seg(t, .2 + i * .18, .3 + i * .18)));
    const lab = s === '记忆 + 改进指令' ? (nar || cw < 100 ? ['记忆 +', '改进指令'] : [s]) : [s];
    lab.forEach((q, j) => n.push(tx('sl' + i + j, cx, A.y + A.h + 20 + j * 17, q, 't-sm t-c')));
  });
  [[nar ? 'Opus 4.7 0.700' : 'Opus 4.7 记忆 0.700', .700], [nar ? 'Opus 5 0.828' : 'Opus 5 记忆 0.828', .828]].forEach(([s, v], k) => {
    n.push(ln('rf' + k, `M${A.x} ${Y(v)}H${A.x + A.w + 6}`, 'ink2', 1.4, seg(t, .6, .75), true));
    n.push(tx('rft' + k, A.x + A.w + 10, Y(v) + 5, s, 't-sm', null, seg(t, .6, .75)));
  });
  n.push(tx('dbl', A.x + 2.5 * cw + bw / 2 + 6, Y(.45), nar ? '≈×2' : '几乎翻倍', 't-sm', 'q', seg(t, .58, .7)));
  /* right: record-only-failures */
  const Bx = nar ? {x: L.pad + 84, y: 380, w: W - 2 * L.pad - 84 - 64} : {x: Math.round(W * .58) + 70, y: 160, w: W - L.pad - 64 - (Math.round(W * .58) + 70)};
  const rh = nar ? 40 : 52, xz = Bx.x + Bx.w, Xv = v => xz + v / .25 * Bx.w;
  n.push(tx('rt', nar ? L.pad : Bx.x - 70, Bx.y - (nar ? 32 : 52), '加一条「只记录失败」规则后', 't-mid', null, seg(t, .55, .7)));
  n.push(tx('rt2', nar ? L.pad : Bx.x - 70, Bx.y - (nar ? 12 : 30), '记忆增益的变化（图 5 右）', 't-sm', null, seg(t, .55, .7)));
  n.push(ln('rz', `M${xz} ${Bx.y - 6}V${Bx.y + FAIL.length * rh}`, 'ink2', 1.4, seg(t, .55, .7)));
  n.push(tx('rzl', xz, Bx.y + FAIL.length * rh + 18, '0', 't-sm t-c', null, seg(t, .55, .7)));
  FAIL.forEach(([m, v], i) => {
    const y = Bx.y + i * rh + 6, e = ease(seg(t, .62 + i * .08, .85 + i * .05)), bh = rh - 22;
    n.push(tx('fm' + i, Bx.x - 10, y + bh / 2 + 5, m, 't-sm t-e', 'ink', seg(t, .55, .7)));
    n.push(fp('fb' + i, rp(Xv(v * e), y, xz - Xv(v * e), bh, 3), 'k', .85 * (e > 0 ? 1 : 0)));
    n.push(tx('fv' + i, xz + 8, y + bh / 2 + 5, '−' + Math.abs(v).toFixed(3), 't-sm', 'k', seg(t, .8, .95)));
  });
  return {nodes: n, ro: '提示 Sonnet 4.6 先读记忆再检验理论：0.364 → <b>0.641</b>。「只记录失败」让 Opus 5 的记忆增益少了 0.234，Opus 4.7 少了 0.150。'};
 }},
/* 7 */
{title: 'Pokémon：判断什么值得记（显著性）', dur: 5200, hold: 4000,
 body: '<p>在 <i>Pokémon Red</i> 里比较两次运行约 10,000 步时的记忆文件夹：Sonnet 3.7 觉得什么都可能有用，几乎每场战斗、每件道具、每个 NPC 各写一个文件——<b class="k">413 个文件、225 个文件夹，1 枚徽章</b>。Fable 5 只在两个文件夹里写了 9 个文件，外加一个顶层 <code>global.md</code>——<b class="v">4 枚徽章</b>。</p><p>差别在于记什么：钱数、地图位置每回合都能从屏幕读出，存下来是冗余，还不断过时；策略、计划、验证过的规则只有 Claude 自己想出来并写下才会存在。</p>',
 f: '值得记 = 环境不会再告诉你、且以后用得上的东西',
 shapes: [['Sonnet 3.7', '413 个文件 · 225 个文件夹 · 977,930 字符 · 1 枚徽章'], ['Fable 5', '10 个文件（含 global.md）· 43,406 字符 · 4 枚徽章'], ['约 10,000 步时', 'Sonnet 3.7 开了第 4 个「master」文件夹；随后 17 步新建 6 个、删 9 个文件，游戏里一步没动']],
 code: '<span class="c"># Fable 5 的记忆文件夹（据原文描述）</span>\nglobal.md     <span class="c"># 仪表盘：当前目标、打道馆的预写计划、</span>\n              <span class="c">#         自己定的记忆使用规则</span>\nlocations/    <span class="c"># 特定路线的导航计划</span>\ngameplay/     <span class="c"># 对游戏机制的策略，例如七个精灵球</span>\n              <span class="c"># 连续没抓到 Magikarp 后写下：</span>\n"If 3+ balls fail in a row, VARY the timing\n (insert extra \'wait\' presses between menu\n steps) - the catch landed right after doing this."',
 draw(L, t) {
  const n = mini(L, [1], 'Pokémon：记忆文件夹（笔记层）'), nar = L.nar, W = L.W;
  const S = nar ? Math.min(W - 2 * L.pad - 112, 250) : Math.min(L.H - 170, Math.round(W * .44)), s = S / Math.sqrt(977930 / 43406);
  const bx = L.pad + (nar ? 0 : 6), by = nar ? 84 : 92;
  n.push(tx('t37', bx, by - 12, 'Sonnet 3.7', 't-ttl', 'k'));
  n.push({t: 'path', k: 'f37', d: rp(bx, by, S, S, 6), cls: 'pth', stroke: 'k', sw: 1.6});
  const C = 21, cs = S / C, rev = Math.round(413 * ease(seg(t, .05, .7)));
  const grp = ['', '', '', ''], gc = [0, 7, 12, 16];   /* 文件夹分组只是示意 */
  for (let j = 0; j < rev; j++) {
    const r = Math.floor(j / C), c = j % C, gi = r >= gc[3] ? 3 : r >= gc[2] ? 2 : r >= gc[1] ? 1 : 0;
    grp[gi] += rp(bx + c * cs + 1, by + r * cs + 1, cs - 2, cs - 2, 2);
  }
  grp.forEach((d, i) => n.push(fp('g37' + i, d, 'k', [.75, .55, .38, .24][i])));
  const tx2 = nar ? bx + S + 18 : bx + S + 56;
  n.push(tx('n37', nar ? bx : tx2, nar ? by + S + 24 : by + 18, `${rev} 个文件 · 225 个文件夹`.replace('225', rev >= 413 ? '225' : '…'), 't-mid', null, 1));
  n.push(tx('c37', nar ? bx : tx2, nar ? by + S + 44 : by + 40, '977,930 字符 · 徽章 ×1', 't-sm', null, seg(t, .65, .75)));
  /* Fable 5: same scale */
  const fx = nar ? bx + S + 18 : tx2, fy = nar ? by + S - s : by + S - s;
  n.push(tx('tf5', fx, fy - 12, 'Fable 5', 't-ttl', 'v', seg(t, .7, .8)));
  n.push({t: 'path', k: 'ff5', d: rp(fx, fy, s, s, 4), cls: 'pth', stroke: 'v', sw: 1.6, o: seg(t, .7, .8)});
  const gwid = s * .38;
  n.push(fp('fg', rp(fx + 1.5, fy + 1.5, gwid - 3, s - 3, 3), 'o', .85 * seg(t, .72, .82)));
  let d1 = '', d2 = ''; const cw = (s - gwid) / 3;
  for (let j = 0; j < 9; j++) { const r = Math.floor(j / 3), c = j % 3, d = rp(fx + gwid + c * cw + 1.5, fy + r * (s / 3) + 1.5, cw - 3, s / 3 - 3, 2); if (r < 2) d1 += d; else d2 += d; }
  n.push(fp('fl', d1, 'v', .75 * seg(t, .74, .84)), fp('fgm', d2, 'v', .45 * seg(t, .74, .84)));
  if (nar) {
    n.push(tx('gmd', fx, fy + s + 18, 'global.md', 't-sm', 'o', seg(t, .76, .86)));
    n.push(tx('nf5', bx, by + S + 72, 'Fable 5：10 个文件 · 43,406 字符 · 徽章 ×4', 't-mid', 'v', seg(t, .78, .9)));
  } else {
    n.push(ln('gml', `M${fx + gwid / 2} ${fy + s + 4}V${fy + s + 18}`, 'o', 1.4, seg(t, .76, .86)));
    n.push(tx('gmd', fx, fy + s + 34, 'global.md（仪表盘）', 't-sm', 'o', seg(t, .76, .86)));
    n.push(tx('nf5', fx + s + 16, fy + s / 2 - 2, '10 个文件', 't-mid', 'v', seg(t, .78, .9)));
    n.push(tx('cf5', fx + s + 16, fy + s / 2 + 18, '43,406 字符 · 徽章 ×4', 't-sm', null, seg(t, .78, .9)));
  }
  /* badges */
  const bdg = (k, x, y, m, c, o) => { for (let i = 0; i < 4; i++) n.push(dot(k + i, x + i * 18, y, 6.5, i < m ? c : 'line', o)); };
  if (!nar) { bdg('b37', tx2, by + 66, 1, 'o', seg(t, .65, .75)); }
  /* what to remember */
  const ky = nar ? by + S + 92 : by + 120, kx = nar ? bx : tx2, kw = nar ? W - 2 * L.pad : W - L.pad - tx2;
  const oK = seg(t, .86, 1);
  n.push(bxn('k1', kx, ky, kw, nar ? 44 : 50, {label: nar ? '屏幕上能读到：钱数、位置' : '屏幕上每回合都能读到：钱数、地图位置', lcls: 't-sm', sub: '→ 存下来是冗余，还会过时', fill: 'k', tint: .07, stroke: 'k', dash: true, o: oK}));
  n.push(bxn('k2', kx, ky + (nar ? 52 : 60), kw, nar ? 44 : 50, {label: nar ? '只有自己想出来才存在' : '只有 Claude 自己想出来才存在：策略、计划、验证过的规则', lcls: 't-sm', sub: nar ? '策略、计划、规则 → 值得记' : '→ 不写下来就会消失，值得记', fill: 'v', tint: .1, stroke: 'v', o: oK}));
  return {nodes: n, ro: '两个方框按字符数同比例画（面积 ∝ 977,930 : 43,406）；大方框里每个小格 = 1 个文件，格子大小和文件夹分色为示意。'};
 }},
/* 8 */
{title: '做梦纠错：拿会话记录对照笔记', own: false, dur: 5600, hold: 3600,
 body: '<p>笔记是会话中凭当时的显著性判断写的：可能一开始就错，也可能随环境变化而过时——而后面的会话会读到并<b>信任</b>它。</p><p>Pokémon 里 Claude 曾错误地记下 PokéCenter 在 Mt. Moon 的东侧；走出 PokéCenter 时宣布「Mt Moon is behind me」，并把笔记更新为「Mt Moon DONE」。</p><p>对这个记忆文件夹跑一次<b class="k">做梦</b>：Claude 拿笔记对照会话记录，发现错误并改写了它（原文图 6 的「会话记录 → 记忆笔记」箭头）。会话记录就是校验记忆的事实依据（ground truth）。</p>',
 f: '离线箭头：会话记录 → 记忆笔记（纠错）',
 shapes: [['错误笔记', 'PokéCenter 在东侧（实际在西侧入口）'], ['依据', '原始会话记录'], ['结果', '笔记被改写']],
 code: '<span class="c"># 做梦纠错（伪代码，示意）</span>\nfor note in memory.notes:\n    ev = search(transcripts, note.claim)\n    if contradicts(ev, note):\n        note.rewrite(from_evidence=ev)   <span class="c"># 以会话记录为准</span>',
 draw(L, t) {
  const nar = L.nar, wrong = nar ? 'PokéCenter：东侧' : 'PokéCenter 在东侧', right = nar ? 'PokéCenter：西侧' : 'PokéCenter 在西侧入口';
  const fixed = t >= .78, found = t >= .62, sc = seg(t, .3, .62);
  const notes = [{s: fixed ? right : wrong, c: fixed ? 'v' : 'k', o: t >= .2 ? 1 : 0, sw: 2}];
  const {g, n} = hier(L, {lo: [1, 1, .28, .28], hl: t > .25 ? [0, 1] : [], A: t < .24 ? 1 : .3, B: .3, D: t < .24 ? .3 : 1, cells: 24, notes,
    scan: t >= .3 && t < .64 ? sc * 21 : null, mark: found ? 17 : null, markO: fixed ? .5 : 1,
    ar: {aN: t < .24 ? 1 : .25, aT: .25, d0: t >= .26 ? 1 : 0}, hot: ['d0']});
  n.push(tok('pw', g.P.aN.concat([[g.lx + 40, g.chipY(1) + 11]]), seg(t, .04, .2), 'q', 5.5));
  n.push(tok('pd', g.P.d0, seg(t, .64, .78), 'k', 5.5));
  const cw = Math.round(est(fixed ? right : wrong) + 16), sx = g.lx + 12 + cw + 10, sy = g.chipY(1) + 16;
  n.push(tx('st', sx, sy, fixed ? (nar ? '已改写' : '已按会话记录改写') : found ? (nar ? '不符' : '与会话记录不符') : '', 't-sm', fixed ? 'v' : 'k', found ? 1 : 0));
  cap(n, L, '在线写下的笔记可能是错的', '离线做梦回读会话记录 → 改写笔记', seg(t, .8, .95), 'k');
  return {nodes: n, ro: t < .26 ? '在线：Claude 把「PokéCenter 在东侧」写进笔记（它当时并不知道这是错的）。' : t < .64 ? '离线：做梦逐段回读会话记录，查找与这条笔记相关的事件……' : '找到矛盾：会话记录里的实际情况与笔记不符，笔记被改写（格子为示意）。'};
 }},
/* 9 */
{title: '改对一条笔记，结局完全不同', dur: 6200, hold: 4200,
 body: '<p>Mt. Moon 入口在西、出口在东，入口附近有个陷阱：一道<b>单向台阶（ledge）</b>，会把玩家摔回来时的路，而且很难再爬上去。</p><p><b class="k">原始笔记</b>那次：Claude 以为 Mt. Moon 已在身后，走向「下一个城市」，结果摔下台阶；导航工具看不出落差，它还以为是「往西走过头了」。这样摔回去 3 次后它写下「I’m going to stop rather than keep looping」，被自动回复要求继续，于是一路退回 Pewter City，始终没到 Cerulean City。</p><p><b class="v">做梦改正笔记后</b>：它说「Now I need to find the Mt Moon cave entrance to re-enter」，直接回到洞里，最终到达 Cerulean City；<b>没有记忆</b>的运行同样没过这座山。</p>',
 f: '同一个陷阱：原始笔记 ×3 掉下台阶 &nbsp;·&nbsp; 改正后 → Cerulean',
 shapes: [['原始笔记', '掉回 3 次，退回 Pewter，没到 Cerulean'], ['笔记 + 做梦', '在第 1,935 次累计行动到达 Cerulean（图 8，横轴到 3,000）'], ['无记忆', '没到 Cerulean']],
 draw(L, t) {
  const n = mini(L, [0, 1], '会话记录 → 笔记：纠错的效果'), nar = L.nar, W = L.W;
  const m0 = L.pad + 4, m1 = W - L.pad - 4, fx = f => m0 + f * (m1 - m0);
  const ly = nar ? [150, 236, 322] : [Math.round(L.H * .27), Math.round(L.H * .42), Math.round(L.H * .57)];
  const F_P = .03, F_L = .32, F_PC = .40, F_E = .44, F_X = .74, F_C = .965;
  n.push(fp('mm', rp(fx(F_E), ly[0] - 34, fx(F_X) - fx(F_E), ly[2] - ly[0] + 58, 10), 'x', .1));
  n.push(tx('mmt', fx((F_E + F_X) / 2), ly[0] - 42, 'Mt. Moon（洞穴）', 't-mid t-c'));
  n.push(fp('pw', rp(fx(0), ly[0] - 34, fx(.06) - fx(0), ly[2] - ly[0] + 58, 6), 'ink2', .1));
  n.push(fp('ce', rp(fx(.935), ly[0] - 34, fx(1) - fx(.935), ly[2] - ly[0] + 58, 6), 'v', .14));
  n.push(tx('pwt', m0, ly[0] - 42, nar ? 'Pewter' : 'Pewter City', 't-sm'));
  n.push(tx('cet', m1, ly[0] - 42, nar ? 'Cerulean' : 'Cerulean City', 't-sm t-e', 'v'));
  const by = ly[2] + 44;
  n.push(tx('lgt', fx(F_L), by, nar ? '台阶' : '单向台阶', 't-sm t-c', 'k'));
  n.push(tx('ent', fx(F_E) + (nar ? 4 : 0), by, nar ? '入口' : '入口（西）', 't-sm t-c'));
  n.push(tx('ext', fx(F_X), by, nar ? '出口' : '出口（东）', 't-sm t-c'));
  n.push(tx('pct', fx(F_PC) - 5, ly[0] - 26, nar ? 'PC' : 'PokéCenter', 't-sm', 'q'));
  const LN = nar ? [['原始笔记', 'k'], ['做梦改正', 'v'], ['无记忆', 'ink2']] : [['原始笔记（未纠正）', 'k'], ['笔记经做梦改正', 'v'], ['没有记忆', 'ink2']];
  LN.forEach(([s, c], i) => {
    const y = ly[i];
    n.push(ln('lane' + i, `M${fx(F_P)} ${y}H${fx(F_C)}`, 'line', 3, 1));
    n.push(tx('lnl' + i, fx(.075), y - 12, s, 't-sm', c === 'ink2' ? null : c));
    n.push(ln('ldg' + i, `M${fx(F_L)} ${y - 11}V${y + 11}`, 'k', 3, .8));
    n.push(fp('pc' + i, rp(fx(F_PC) - 5, y - 19, 10, 9, 2), 'q', .8));
  });
  /* raw-memory run: three drops, then back to Pewter */
  const p3 = seg(t, .05, .62) * 3, li = Math.min(2, Math.floor(p3)), fr = p3 >= 3 ? 1 : p3 - li;
  let rx, ryo = 0;
  if (t < .62) {
    if (fr < .4) rx = lerp(F_PC, F_L + .005, fr / .4);
    else if (fr < .5) { rx = lerp(F_L + .005, F_L - .04, (fr - .4) / .1); ryo = Math.sin((fr - .4) / .1 * Math.PI) * -10 + (fr - .4) / .1 * 9; }
    else { rx = lerp(F_L - .04, F_PC, (fr - .5) / .5); ryo = 9 + Math.sin((fr - .5) / .5 * Math.PI) * 10 - (fr - .5) / .5 * 9; }
  } else { const u = seg(t, .64, .86); rx = lerp(F_L - .04, F_P + .01, u); ryo = 9 * (1 - u); }
  const drops = t >= .62 ? 3 : li + (fr >= .45 ? 1 : 0);
  n.push(dot('ag0', fx(rx), ly[0] + ryo, 7, 'k', 1));
  n.push(tx('dc', fx(F_L) - 8, nar ? ly[0] + 26 : ly[0] - 12, drops ? `掉下 ×${drops}` : '', 't-sm t-e', 'k'));
  n.push(tx('r0', fx(.075), nar ? ly[0] + 46 : ly[0] + 26, t >= .86 ? (nar ? '退回 Pewter' : '退回 Pewter，没到 Cerulean') : '', 't-sm', 'k'));
  /* dreaming-corrected run */
  const u1 = ease(seg(t, .1, .8)), x1 = lerp(F_PC, F_C - .015, u1);
  n.push(dot('ag1', fx(x1), ly[1], 7, 'v', 1));
  n.push(tx('r1', m1 - 8, ly[1] + 26, t >= .8 ? (nar ? '到达！' : '到达 Cerulean') : '', 't-sm t-e', 'v'));
  /* no-memory run */
  n.push(dot('ag2', fx(.52), ly[2], 7, 'ink2', seg(t, .1, .2)));
  n.push(tx('r2', fx(.55), ly[2] + 26, nar ? '没到' : '没到 Cerulean', 't-sm', null, seg(t, .6, .8)));
  /* cumulative-action axis */
  const ay = nar ? L.H - 88 : L.H - 70, ax0 = m0 + (nar ? 0 : 160), ax1 = m1 - (nar ? 0 : 20), AX = v => ax0 + v / 3000 * (ax1 - ax0), oa = seg(t, .8, .95);
  n.push(tx('axt', nar ? m0 : m0, nar ? ay - 26 : ay + 5, nar ? '累计行动数（图 8）' : '累计行动数（图 8）', 't-sm', null, oa));
  n.push({t: 'path', k: 'ax', d: `M${ax0} ${ay}H${ax1}`, cls: 'arr', o: oa});
  [[0, '0'], [3000, '3,000']].forEach(([v, s], i) => n.push(tx('axl' + i, AX(v), ay + 20, s, i ? 't-sm t-e' : 't-sm', null, oa)));
  n.push(dot('axd', AX(1935), ay, 6, 'v', oa));
  n.push(tx('axdl', AX(1935), ay - 12, '1,935：到达 Cerulean', 't-sm t-c', 'v', oa));
  return {nodes: n, ro: '地图、路线形状和三个小点的移动都是示意；「掉回 3 次」「退回 Pewter」「第 1,935 次行动到达」来自原文。'};
 }},
/* 10 */
{title: '做梦构建 wiki：给记忆画一张地图', dur: 5600, hold: 4200,
 body: '<p>做梦还能从会话记录和笔记构建新的<b class="s">记忆表征</b>（原文图 9），比如 <b>wiki</b>：由 Claude 编写维护的页面集合，每页汇总一个主题并链接到其他笔记，像一张在记忆里定位的地图。</p><p>实验语料是 Stainless 的约 350,000 个内部文件（约 420M tokens），配 25 个问题。Opus 5 agent 在 128 个会话里探索文件、写或改链接页面、合并重复、对照来源核实，靠共享日志协作，每个会话接着前面的进度做。</p><p>做梦从 2 个会话扩到 128 个，只靠 wiki 答题的得分从 13% 升到 48%；wiki + 搜索从 54% 升到 61%，只用搜索是 53%。</p>',
 f: '离线箭头：会话记录 / 笔记 → 记忆表征（wiki）',
 shapes: [['2 个会话后', '103 页 · 766 条链接'], ['128 个会话后', '222 页 · 12,893 条链接'], ['省 token', 'wiki + 搜索每题约省 20,000 tokens']],
 code: '<span class="c"># 每个做梦会话（据原文描述）</span>\nfor s in range(128):\n    read(shared_log)              <span class="c"># 接着前面的进度</span>\n    explore(files)\n    write_or_fix(linked_pages)\n    merge_duplicates(); check_claims(sources)\n    append(shared_log)',
 draw(L, t) {
  const n = mini(L, [0, 1, 2], '会话记录、笔记 → 记忆表征（wiki）'), nar = L.nar, W = L.W;
  const e = ease(seg(t, .05, .85));
  const cxN = nar ? W / 2 : L.pad + (Math.round(W * .44) - L.pad) / 2, cyN = nar ? 172 : Math.round(L.H * .5), RR = nar ? Math.min(W / 2 - 30, 102) : Math.min((Math.round(W * .44) - L.pad) / 2 - 12, (L.H - 200) / 2);
  const rng = RNG(11), P = [];
  for (let i = 0; i < 222; i++) { const a = rng() * Math.PI * 2, r = Math.sqrt(i < 103 ? rng() * .55 : .2 + rng() * .8) * RR; P.push([cxN + r * Math.cos(a), cyN + r * Math.sin(a)]); }
  const LK = [];
  for (let k = 0; k < 645; k++) {
    const lim = k < 38 ? 103 : 222, a = Math.floor(rng() * lim);
    let b = -1, bd = 1e9; for (let c = 0; c < 5; c++) { const j = Math.floor(rng() * lim); if (j === a) continue; const d = Math.hypot(P[a][0] - P[j][0], P[a][1] - P[j][1]); if (d < bd) { bd = d; b = j; } }
    if (b >= 0) LK.push([a, b]);
  }
  const nc = Math.round(lerp(103, 222, e)), K = Math.round(lerp(38, LK.length, e));
  let dl = ''; for (let k = 0; k < K; k++) { const [a, b] = LK[k]; if (a < nc && b < nc) dl += `M${P[a][0].toFixed(1)} ${P[a][1].toFixed(1)}L${P[b][0].toFixed(1)} ${P[b][1].toFixed(1)}`; }
  let dn = ''; for (let i = 0; i < nc; i++) dn += circD(P[i][0], P[i][1], 2.4);
  n.push(ln('wl', dl, 's', .8, .45), fp('wn', dn, 's', .95));
  const lab = e < .02 ? '2 个会话后：103 页 · 766 条链接' : e > .98 ? '128 个会话后：222 页 · 12,893 条链接' : '做梦进行中：会话 2 → 128 …';
  n.push(tx('wlab', cxN, cyN + RR + 26, lab, 't-mid t-c', e > .98 ? 's' : null));
  n.push(tx('wnote', cxN, cyN + RR + 46, '每个点 = 1 页；每条线 ≈ 20 条链接（示意）', 't-sm t-c'));
  /* chart: only the two end points that the post gives */
  const B = nar ? {x: L.pad + 36, y: 376, w: W - 2 * L.pad - 36 - 96, h: L.H - 376 - 82} : {x: Math.round(W * .54), y: 96, w: W - L.pad - 128 - Math.round(W * .54), h: L.H - 96 - 118};
  const X = v => B.x + (Math.log2(v) - 1) / 6 * B.w, Y = v => B.y + B.h - v / 70 * B.h;
  plotAxes(n, 'c', B, {X, Y, xt: [[2, '2M'], [8, '8M'], [32, '32M'], [128, '128M']], yt: [[0, '0%'], [20, '20%'], [40, '40%'], [60, '60%']]});
  n.push(tx('cxl', B.x + B.w / 2, B.y + B.h + 42, '做梦生成 wiki 用掉的 tokens（对数刻度）', 't-sm t-c'));
  const LS = [[nar ? 'wiki+搜索' : 'wiki + 搜索', 54, 61, 'q', false, -8], [nar ? '搜索' : '只用搜索', 53, 53, 'ink2', true, 18], [nar ? 'wiki' : '只用 wiki', 13, 48, 's', false, 18]];
  const xe = Math.pow(2, 1 + 6 * e);
  LS.forEach(([s, a, b, c, dash, dy], i) => {
    const yv = lerp(a, b, e);
    n.push(ln('cl' + i, `M${X(2)} ${Y(a)}L${X(xe)} ${Y(yv)}`, c, 2.6, 1, dash));
    n.push(dot('cd' + i, X(2), Y(a), 4, c, 1), dot('ce' + i, X(xe), Y(yv), 4, c, 1));
    n.push(tx('cs' + i, X(2) + 6, Y(a) + dy, a + '%', 't-sm', c === 'ink2' ? null : c));
    n.push(tx('cn' + i, X(128) + 10, Y(b) + [-4, 4, 18][i], `${s} ${b}%`, 't-sm', c === 'ink2' ? null : c, seg(t, .82, .95)));
  });
  n.push(tx('cnote', B.x + B.w / 2, B.y - 18, nar ? '25 题评分点达成率（图 10，只连两端）' : '25 题的评分点达成率（图 10；只连原文给出的两端）', 't-sm t-c'));
  return {nodes: n, ro: '最好成绩：只用 wiki 48%；wiki 和搜索一起用最好（61%），并且每题约省 20,000 tokens。'};
 }},
/* 11 */
{title: 'wiki 什么时候有用，什么时候白建', dur: 5400, hold: 4400,
 body: '<p>用 Harvey LAB 基准和一组并购文档测试。<b>并购 24 题</b>里超过一半要跨多个文档找信息，很多还要判断或计算；在这些题上用 wiki 得 <b class="s">87%</b>，只用搜索 73%（图 11 左）。</p><p>另一个 LAB 任务的评分点多半在单个文档（通常是交易概要备忘录）里就能文本搜索到，wiki 相对搜索<b>没有明显增益</b>（图 11 右）。</p><p>还有一个任务 wiki 比原文还大：像博尔赫斯《论科学的精确性》里和帝国一样大的地图，什么也没抽象（图 12）。</p>',
 f: 'wiki 的价值 ≈ 跨文档综合 · 判断 · 计算',
 shapes: [['并购 24 题', '跨文档/判断/计算类：wiki 87% vs 搜索 73%'], ['单文档任务', '57 个评分点多半单文档可查：无明显增益'], ['过度建模', '10 个文档 115 KB → 68 页 · 255 链接 · 203 KB（1.77 倍）']],
 draw(L, t) {
  const n = mini(L, [2], '记忆表征（wiki）的边界'), nar = L.nar, W = L.W;
  const PAN = [
    {tt: '跨文档 + 判断/计算', st: nar ? '并购 24 题' : '并购 24 题（图 11 左）', o: seg(t, .02, .2), ed: [[0, 0], [0, 2], [1, 1], [1, 3], [2, 0], [2, 4], [3, 2], [3, 3], [4, 1], [4, 4], [5, 0], [5, 3]]},
    {tt: '单文档就能查到', st: nar ? '一个 LAB 任务' : '一个 LAB 任务（图 11 右）', o: seg(t, .32, .5), ed: [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 2], [3, 1]]},
    {tt: 'wiki 比原文还大', st: nar ? '另一个 LAB 任务' : '另一个 LAB 任务（图 12）', o: seg(t, .62, .8)}
  ];
  const cw = nar ? W - 2 * L.pad : (W - 2 * L.pad - 40) / 3;
  PAN.forEach((p, i) => {
    const px = nar ? L.pad : L.pad + i * (cw + 20), py = nar ? 62 + i * 178 : 74, ph = nar ? 168 : L.H - 74 - 40, o = p.o;
    n.push(bxn('pb' + i, px, py, cw, ph, {fill: i === 0 ? 's' : i === 1 ? 'x' : 'k', tint: .04, stroke: 'line', sw: 1.2, rx: 12, o}));
    n.push(tx('pt' + i, px + 12, py + 24, p.tt, 't-ttl', i === 0 ? 's' : i === 2 ? 'k' : 'ink', o));
    n.push(tx('ps' + i, px + 12, py + 44, p.st, 't-sm', null, o));
    const dg = nar ? {x: px + 12, y: py + 58, w: Math.min(150, cw * .42), h: ph - 72} : {x: px + 20, y: py + 70, w: cw - 40, h: Math.min(170, ph * .42)};
    if (i < 2) {
      const cy = j => dg.y + (j + .5) * dg.h / 6, dy = j => dg.y + (j + .5) * dg.h / 5, xl = dg.x + 8, xr = dg.x + dg.w - 8;
      let de = ''; p.ed.forEach(([a, b]) => de += `M${xl} ${cy(a)}L${xr} ${dy(b)}`);
      n.push(ln('pe' + i, de, i ? 'ink2' : 's', 1.3, o * .8));
      let dc = ''; for (let j = 0; j < 6; j++) dc += circD(xl, cy(j), 4); let dd = ''; for (let j = 0; j < 5; j++) dd += rp(xr - 5, dy(j) - 5, 10, 10, 2);
      n.push(fp('pc' + i, dc, 's', o), fp('pd' + i, dd, 'x', o * .8));
      if (!nar) { n.push(tx('pcl' + i, xl, dg.y - 8, '评分点', 't-sm t-c', null, o), tx('pdl' + i, xr, dg.y - 8, '文档', 't-sm t-c', null, o)); }
      
    }
    const rx = nar ? dg.x + dg.w + 18 : px + 20, ry = nar ? py + 76 : py + ph - 120, rw = nar ? px + cw - rx - 12 : cw - 40;
    if (i === 0) {
      const e = ease(seg(t, .12, .32));
      [['wiki', 87, 's'], ['搜索', 73, 'ink2']].forEach(([s, v, c], j) => {
        const y = ry + j * 30, x0 = rx + 38, bw = Math.max(1, (rw - 38 - 40) * v / 100 * e);
        n.push(tx('rl' + j, rx, y + 13, s, 't-sm', null, o));
        n.push(fp('rb' + j, rp(x0, y, bw, 18, 3), c, (c === 's' ? .9 : .5) * o));
        n.push(tx('rv' + j, x0 + bw + 6, y + 14, v + '%', 't-sm', c === 's' ? 's' : null, o));
      });
      if (!nar) n.push(tx('rn0', rx, ry + 84, '超过一半的评分点要跨多个文档', 't-sm', null, o));
    } else if (i === 1) {
      n.push(tx('r1a', rx, ry + 16, nar ? '多数评分点' : '多数评分点在单个文档里', 't-sm', null, o));
      n.push(tx('r1b', rx, ry + 36, nar ? '在单个文档里' : '（通常是交易概要备忘录）', 't-sm', null, o));
      if (!nar) n.push(tx('r1d', rx, ry + 56, '用文本搜索就能找到', 't-sm', null, o));
      n.push(tx('r1c', rx, ry + (nar ? 64 : 84), 'wiki：无明显增益', 't-mid', null, o));
    } else {
      const r1 = nar ? 30 : Math.min(42, cw / 7), r2 = r1 * Math.sqrt(203 / 115), e = ease(seg(t, .7, .92));
      const c1x = nar ? dg.x + r1 + 2 : px + cw * .28, c2x = nar ? dg.x + 2 * r1 + 18 + r2 : px + cw * .68, ccy = nar ? py + 104 : dg.y + dg.h / 2 + 6;
      n.push(fp('c1', circD(c1x, ccy, r1), 'x', .35 * o), fp('c2', circD(c2x, ccy, Math.max(1, r2 * e)), 'k', .3 * o));
      n.push(ar('c12', `M${c1x + r1 + 4} ${ccy}H${c2x - r2 * e - 4}`, 'ink2', o * (e > .3 ? 1 : 0), 1.6));
      n.push(tx('c1l', c1x, ccy + 5, '115 KB', 't-sm t-c', null, o), tx('c2l', c2x, ccy + 5, '203 KB', 't-sm t-c', null, o * e));
      if (nar) {
        n.push(tx('c3', px + cw - 12, py + 24, '1.77 倍', 't-mid t-e', 'k', o * e));
        n.push(tx('c4', px + 12, py + ph - 10, '10 个文档 → 68 页、255 条链接', 't-sm', null, o * e));
      } else {
        n.push(tx('c1s', c1x, ccy + r2 + 26, '原文 10 个文档', 't-sm t-c', null, o));
        n.push(tx('c2s', c2x, ccy + r2 + 26, 'wiki 68 页 · 255 链接', 't-sm t-c', null, o * e));
        n.push(tx('c3', px + cw / 2, ry + 50, 'wiki = 原文的 1.77 倍', 't-mid t-c', 'k', o * e));
        n.push(tx('c4', px + cw / 2, ry + 74, '像和帝国一样大的地图', 't-sm t-c', null, o * e));
      }
    }
  });
  return {nodes: n, ro: '评分点 ↔ 文档的连线只是示意（原图 11 是 24 个和 57 个评分点）；百分比、页数、链接数和 KB 都来自原文。'};
 }},
/* 12 */
{title: '让做梦服务目标，并补上会话留下的空缺', dur: 6000, hold: 4400,
 body: '<p>记忆怎么长要看任务。LAB 的一个模拟收购任务按「合同条款是否描述正确」评分。最初的建 wiki 指令没说条款最重要，几个 agent 同时写一张共享条款表 <code>provisions.md</code>，<b class="k">互相覆盖</b>，简报只包含 57 个评分事实中的 41 个（72%）。</p><p>让 Claude 反思失败、改写指令、重建 wiki 后：每份合同一页、由一个 agent 写、逐字引用条款——<b class="v">57/57（100%）</b>。</p><p>另外，写笔记时 Claude 只看得到当前会话；第二轮做梦能跨会话补漏：把指向不存在页面的 9 条链接改指到已有页面，并新增 3 页（含索引）。</p>',
 f: '41/57（72%） → 57/57（100%） &nbsp;·&nbsp; 38 条目 / 225 链接 → 41 / 278',
 shapes: [['之前', '4 个 agent 写同一页 provisions.md，后存的覆盖先存的'], ['之后', '每份合同一页，一个 agent 写，逐字引用'], ['补漏', '9 条坏链接 → buyer-form-escrow-agreement；新增 index、instructions email、escalations']],
 code: '<span class="c"># 改指令的循环（据原文描述）</span>\nwhile not good_enough:\n    reflect(failures)\n    instructions = propose_change(instructions)\n    wiki = rebuild(instructions)',
 draw(L, t) {
  const n = mini(L, [2], '有目标的做梦 · 第二轮补漏'), nar = L.nar, W = L.W;
  const P = nar ? {x: L.pad, y: 58, w: W - 2 * L.pad, h: 262} : {x: L.pad, y: 64, w: Math.round(W * .5) - L.pad - 14, h: L.H - 64 - 30};
  const Q = nar ? {x: L.pad, y: 332, w: W - 2 * L.pad, h: L.H - 332 - 12} : {x: Math.round(W * .5) + 14, y: 64, w: W - L.pad - Math.round(W * .5) - 14, h: L.H - 64 - 30};
  const colw = (P.w - 16) / 2, ob = seg(t, .02, .12), oa = seg(t, .5, .6);
  [0, 1].forEach(c => {
    const x = P.x + c * (colw + 16), o = c ? oa : ob;
    n.push(bxn('pc' + c, x, P.y, colw, P.h, {fill: c ? 'v' : 'k', tint: .04, stroke: 'line', sw: 1.2, rx: 12, o}));
    n.push(tx('pct' + c, x + 10, P.y + 22, c ? '之后：每份合同一页' : '之前：共享一张表', nar ? 't-sm' : 't-mid', c ? 'v' : 'k', o));
    const ay = P.y + (nar ? 56 : 70), py = P.y + P.h * (nar ? .5 : .46);
    for (let a = 0; a < 4; a++) {
      const ax = x + colw * (a + .5) / 4;
      n.push(dot('ag' + c + a, ax, ay, 7, 'q', o));
      if (c === 0) n.push(ar('aa' + a, `M${ax} ${ay + 9}L${x + colw / 2 + (a - 1.5) * 10} ${py - 6}`, 'q', o * seg(t, .05, .15), 1.5));
      else n.push(ar('ab' + a, `M${ax} ${ay + 9}V${py - 6}`, 'q', o, 1.5));
    }
    if (c === 0) {
      const flash = t > .12 && t < .42 ? .5 + .5 * Math.sin(t * 90) : 0, pw = Math.min(colw - 16, 132);
      n.push(bxn('pv', x + (colw - pw) / 2, py, pw, 36, {label: 'provisions.md', lcls: 't-sm', fill: 'k', tint: .12 + .2 * flash, stroke: 'k', sw: 1.4 + 1.4 * flash, o}));
      n.push(tx('ow', x + colw / 2, py + 56, '后存的覆盖先存的', 't-sm t-c', 'k', o * seg(t, .15, .25)));
    } else {
      const pw = (colw - 12 - 18) / 4;
      for (let a = 0; a < 4; a++) n.push(bxn('ct' + a, x + 6 + a * (pw + 6), py, pw, 36, {label: nar ? '合同' : '合同 ' + (a + 1), lcls: 't-sm', fill: 'v', tint: .14, stroke: 'v', sw: 1.4, o}));
      n.push(tx('vb', x + colw / 2, py + 56, '逐字引用条款', 't-sm t-c', 'v', o));
    }
    const sy = P.y + P.h - (nar ? 24 : 34);
    n.push(tx('sc' + c, x + colw / 2, sy - (nar ? 16 : 22), c ? '57 / 57' : '41 / 57', nar ? 't-ttl t-c' : 't-big t-c', c ? 'v' : 'k', c ? seg(t, .7, .8) : seg(t, .3, .4)));
    n.push(tx('sp' + c, x + colw / 2, sy, c ? '评分事实（100%）' : '评分事实（72%）', 't-sm t-c', null, c ? seg(t, .7, .8) : seg(t, .3, .4)));
  });
  n.push(tx('refl', P.x + P.w / 2, P.y + P.h + (nar ? 0 : 20), '', 't-sm t-c', 'accent', 0));
  /* second dreaming pass: repoint broken links */
  const oq = seg(t, .1, .2), fix = ease(seg(t, .55, .78));
  n.push(tx('qt', Q.x + 4, Q.y + 18, nar ? '第二轮做梦补漏（图 15）' : '第二轮做梦：补上空缺（图 15）', 't-mid', null, oq));
  const gx = Q.x + 16, gy = Q.y + 70, gw = Q.w - 32, gh = Q.h - (nar ? 132 : 160);
  const E = [[.78, .05], [.05, .5], [.27, .42], [.5, .55], [.72, .45], [.95, .58], [.15, .9], [.38, .82], [.62, .92], [.86, .86]];
  const PE = E.map(([u, v]) => [gx + u * gw, gy + v * gh]), GH = [gx + .22 * gw, gy + .05 * gh];
  const BE = [[1, 2], [2, 3], [3, 4], [4, 5], [6, 7], [7, 8], [8, 9], [2, 7], [3, 8], [4, 9], [0, 4], [0, 5], [1, 6]];
  let de = ''; BE.forEach(([a, b]) => de += `M${PE[a][0]} ${PE[a][1]}L${PE[b][0]} ${PE[b][1]}`);
  n.push(ln('ge', de, 'ink2', 1.1, .55 * oq));
  const SRC = [1, 1, 2, 2, 3, 4, 6, 6, 7];
  SRC.forEach((s, k) => {
    const p = PE[s], tgt = [lerp(GH[0], PE[0][0], fix), lerp(GH[1], PE[0][1], fix)], bend = (k % 2 ? 1 : -1) * (8 + 4 * (k % 3));
    const mx = (p[0] + tgt[0]) / 2 + bend, my = (p[1] + tgt[1]) / 2 - bend * .4;
    n.push({t: 'path', k: 'bl' + k, d: `M${p[0]} ${p[1]}Q${mx} ${my} ${tgt[0]} ${tgt[1]}`, cls: 'pth', stroke: fix > .5 ? 'v' : 'k', sw: 1.4, dash: fix < .5, o: oq});
  });
  let dn = ''; PE.forEach((p, i) => { if (i) dn += circD(p[0], p[1], 5); });
  n.push(fp('gn', dn, 'x', .8 * oq), dot('g0', PE[0][0], PE[0][1], 7, 'v', oq));
  n.push({t: 'path', k: 'gh', d: circD(GH[0], GH[1], 7), cls: 'pth', stroke: 'k', sw: 1.6, dash: true, o: oq * (1 - fix)});
  n.push(tx('ghl', GH[0] - 10, GH[1] - 14, nar ? 'escrow-agreement（不存在）' : 'escrow-agreement（页面不存在）', 't-sm', 'k', oq * (1 - fix)));
  n.push(tx('g0l', PE[0][0] + 10, PE[0][1] - 14, 'buyer-form-escrow-agreement', 't-sm t-e', 'v', oq));
  const NW = [['index', .02, 1.1], ['instructions email', .22, 1.1], ['escalations', .7, 1.1]], on = seg(t, .78, .9);
  NW.forEach(([s, u, v], k) => {
    const p = [gx + u * gw, gy + v * gh];
    n.push(dot('nw' + k, p[0], p[1], 6, 'v', on));
    n.push(tx('nwl' + k, p[0] + 10, p[1] + 5, s, 't-sm', 'v', on));
  });
  n.push(tx('qs', Q.x + Q.w / 2, Q.y + Q.h - (nar ? 14 : 22), fix < 1 ? '38 条目 · 225 条链接 · 9 条坏链接（6 页指向不存在的页面）' : '41 条目 · 278 条链接：9 条全部改指，新增 3 页', 't-sm t-c', fix < 1 ? 'k' : 'v', oq));
  return {nodes: n, ro: '左：41 / 57 → 57 / 57（图 14）；右：节点位置为示意，只画了一部分页面，9 条坏链接与新增 3 页照原文（图 15）。'};
 }},
/* 13 */
{title: '提升到顶层：注入上下文要小', own: false, dur: 6000, hold: 4200,
 body: '<p>做梦还能把笔记「浮」到层级顶端，由 agent harness 在每个会话开始时<b class="o">预先加载</b>（原文图 13）：Claude 不用搜索，甚至不用知道有东西可搜。这是一种上下文注入（context injection）。</p><p>但注入要谨慎：它占用宝贵的 token；一条错笔记会被带进每一个会话；加载了也不保证照做——Claude Code 文档提醒，指令文件越长遵循度越低。</p><p>所以顶层必须保持小，做梦在这里的大量工作是把细节<b>往下移、只留链接</b>。Claude Code 的自动记忆（auto memory）只加载 <code>MEMORY.md</code> 的前 200 行或 25 KB，当作「我知道什么、在哪找」的索引。</p>',
 f: '离线箭头：会话记录 / 记忆表征 → 注入上下文；细节 ↓ 留链接',
 shapes: [['注入层', '每次会话都加载 → 必须小、必须对'], ['下层', '需要时再读或检索'], ['auto memory', '只加载 MEMORY.md 前 200 行或 25 KB']],
 code: '<span class="c"># MEMORY.md：索引（示意内容）</span>\n- 当前目标：……\n- 规则：……\n- 某主题的细节 → 见 wiki/…   <span class="c"># 细节下移，只留链接</span>',
 draw(L, t) {
  const nar = L.nar, ov = seg(t, .46, .56), down = seg(t, .56, .72), link = t >= .72;
  const lab = nar ? ['目标', '索引', '规则'] : ['当前目标', '索引', '规则'];
  const ws = lab.map(s => Math.round(est(s) + 16)), cx = 12 + ws.reduce((a, b) => a + b + 6, 0);
  const inj = lab.map((s, k) => ({s, o: t >= .1 + k * .1 + .08 ? 1 : 0}));
  inj.push({s: link ? '→ 链接' : '一大段细节', c: link ? 'o' : 'k', o: link ? 1 : t >= .4 ? 1 - down : 0, x: cx, dash: link});
  const bw = [cx + 60 - 7, cx + 60 - 7];
  const {g, n} = hier(L, {lo: [1, 1, 1, 1], hl: [3], D: 1, A: .3, B: t >= .76 ? 1 : .45, Bhl: t >= .78, cells: 24, reps: 1,
    notes: [{s: '事实', o: .6}, {s: '规则', o: .6}, {s: '计划', o: .6}], inj, budget: bw, budgetO: seg(t, .05, .15),
    ar: {d0: .25, d1: .25, d2: 1, u2: 1, w2: t >= .5 ? 1 : 0, aB: t >= .74 ? 1 : 0, sB: t >= .9 ? 1 : 0}, hot: ['d2', 'u2', 'w2', 'aB'],
    Bsub: nar ? (t >= .78 ? '已加载注入上下文' : '') : (t >= .78 ? 'MEMORY.md：前 200 行或 25 KB' : '')});
  for (let k = 0; k < 4; k++) {
    const a = .1 + k * .1, pts = (k % 2 ? g.P.u2 : g.P.d2);
    n.push(tok('pi' + k, pts, seg(t, a, a + .08), k === 3 ? 'k' : 'o', 5));
  }
  n.push(tok('pdn', g.P.w2, down, 'k', 5));
  for (let k = 0; k < 3; k++) n.push(tok('pb' + k, g.P.aB, seg(t, .76 + k * .04, .84 + k * .04), 'o', 5));
  n.push(tx('ovl', g.lx + cx + 30, g.lay[3].y + g.lh + 16, ov > 0 && !link ? '超出预算' : '', 't-sm t-c', 'k', ov));
  cap(n, L, '顶层只放索引和关键规则', '细节下移到 wiki，只留链接；其余各层按需检索', seg(t, .86, 1), 'o');
  return {nodes: n, ro: '虚线「预算」框的大小为示意。原文数字：Claude Code 的 auto memory 只加载 MEMORY.md 的前 200 行或 25 KB。'};
 }},
/* 14 */
{title: '全景：在线写笔记 vs 离线做梦', own: false, dur: 6400, hold: 5000,
 body: '<p><b class="q">在线（会话中）</b>：事件进入会话记录，Claude 按显著性把少数内容直接写成笔记——在源头捕捉显著性、马上可用，但会分走主任务的注意力，而且没有模型能真正知道后面会发生什么。</p><p><b class="k">离线（会话之间）</b>：做梦回读会话记录，纠正错误笔记、构建 wiki 等表征、把关键内容提升到小而准的注入层——放到后台做，但要花算力，产出也不会立刻可用。</p><p>开放问题：何时写记忆；做梦多久跑一次、先查哪些（比如可能变化的信息，或按访问频率调节节奏）；也可以把会话记录检索当作记忆的基础。</p>',
 f: '在线：会话 → 会话记录、会话 → 笔记 &nbsp;·&nbsp; 离线：会话记录 → 各层、相邻上层双向',
 shapes: [['在线 · 优点', '在源头捕捉显著性，下一轮/下一会话马上可用'], ['在线 · 代价', '分散主任务注意力；看不到未来'], ['离线 · 优点', '后台整理、纠错、建表征、控制顶层'], ['离线 · 代价', '耗算力；产出不立即可用']],
 draw(L, t) {
  const on = seg(t, .02, .1), off = seg(t, .45, .55), end = seg(t, .82, .9);
  const {g, n} = hier(L, {lo: [1, 1, 1, 1], A: 1, Ahl: t < .45, B: 1, Bhl: t > .82, D: .4 + .6 * off, cells: Math.round(24 * seg(t, .03, .4)), sal: [4, 11, 19],
    notes: [{s: '事实', o: t > .15 ? 1 : 0}, {s: '规则', o: t > .28 ? 1 : 0}, {s: '计划', o: t > .38 ? 1 : 0}], reps: lerp(.3, 1, seg(t, .55, .75)),
    inj: [{s: nar_(L) ? '目标' : '当前目标', o: t > .7 ? 1 : 0}, {s: '索引', o: t > .74 ? 1 : 0}],
    ar: {aT: on, aN: on, d0: off, d1: off, d2: off, u1: off, w1: off, u2: off, w2: off, aB: end, sB: end}, hot: t < .45 ? ['aT', 'aN'] : t < .82 ? ['d0', 'd1', 'd2'] : ['aB'], ev: t < .42 ? Math.floor(t * 30) % 4 : -1});
  for (let k = 0; k < 5; k++) { const a = .04 + k * .07; n.push(tok('po' + k, g.P.aT, seg(t, a, a + .06), 'q', 4.5)); }
  [.12, .25, .35].forEach((a, k) => n.push(tok('pn' + k, g.P.aN, seg(t, a, a + .06), 'q', 5)));
  [0, 1, 2].forEach(k => n.push(tok('pd' + k, g.P['d' + k], seg(t, .5 + k * .08, .6 + k * .08), 'k', 5)));
  n.push(tok('pu', g.P.u1, seg(t, .66, .74), 'k', 4.5), tok('pw', g.P.w2, seg(t, .7, .78), 'k', 4.5));
  [0, 1].forEach(k => n.push(tok('pb' + k, g.P.aB, seg(t, .84 + k * .05, .92 + k * .05), 'o', 5)));
  if (L.nar) cap(n, L, '在线（蓝）：及时、立即可用，但分走注意力', '离线（红）：后台纠错整理，但耗算力、不立即可用', seg(t, .9, 1));
  else cap(n, L, '蓝色 = 在线（会话中）：及时、立即可用，但分走注意力', '红色 = 离线做梦（会话之间）：纠错、建表征、管顶层，但耗算力', seg(t, .9, 1));
  return {nodes: n, ro: t < .45 ? '在线：会话 → 会话记录（全部）、会话 → 记忆笔记（显著的少数）。' : t < .82 ? '离线做梦：会话记录 → 笔记（纠错）、→ 表征（建 wiki）、→ 注入层（提升）；相邻上层之间双向调整。' : '下一个会话：开头加载注入上下文，其余各层按需检索。'};
 }}
];
function nar_(L) { return L.nar; }
/* self-contained (non-hierarchy) steps get their own keys, so a node kept from another step never sits under a new box */
steps.forEach((st, i) => {
  if (st.own === false) return;
  const d = st.draw;
  st.draw = (L, t, S) => { const r = d(L, t, S); r.nodes.forEach(n => { if (n && !/^mi/.test(n.k)) n.k = 's' + i + '_' + n.k; }); return r; };
});
const PLAYER = VZ.player({steps, layout, state: {}});
