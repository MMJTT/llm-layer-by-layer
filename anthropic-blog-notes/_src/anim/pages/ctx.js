/* ---------- 上下文工程：注意力预算、Agent 循环、即时检索、压缩 / 笔记 / 子代理 ---------- */
/* 窗口画成 20 格（示意），每格代表若干 token；只有文中出现的数字才写成数字 */
const N = 20;
const CAT = {
  sys: {c: 'x', n: '系统提示', l: '系'},
  tool: {c: 'q', n: '工具定义', l: '工'},
  user: {c: 'o', n: '消息历史', l: '问'},
  call: {c: 'o', n: '消息历史', l: '调'},
  ans: {c: 'o', n: '消息历史', l: '答'},
  plan: {c: 'o', n: '高层计划', l: '计'},
  res: {c: 'k', n: '工具结果', l: '果'},
  ghost: {c: 'k', n: '整块数据', l: '', lt: true, dash: true},
  id: {c: 'k', n: '轻量标识符', l: '#', lt: true},
  file: {c: 'k', n: '最近访问的 5 个文件', l: '文', lt: true},
  sum: {c: 'v', n: '摘要', l: '摘'},
  note: {c: 's', n: '笔记', l: '记'},
  clr: {c: 'k', n: '已清理', l: '', hatch: true}
};
const BASE6 = ['sys', 'sys', 'sys', 'tool', 'tool', 'tool'];
/* 一段典型的消息历史：用户请求 → 调用 → 结果 … → 回答（第 5、6 步一轮一轮长出来） */
const HIST = ['user', 'call', 'res', 'res', 'ans', 'call', 'res', 'res', 'res', 'call', 'res', 'res', 'ans'];
const FULL = BASE6.concat(HIST);                     /* 19 格 */

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(580, Math.min(660, W * 1.62))) : Math.round(Math.max(480, Math.min(560, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arrowD = (k, d, c, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: 2, mk: c || 'ink2', o, dash});
const curveD = (f, a, b, X, Y, n = 120) => { let d = ''; for (let i = 0; i <= n; i++) { const v = a + (b - a) * i / n; d += (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(f(v)).toFixed(1); } return d; };
const chW = (c, fs) => /[⺀-￿]/.test(c) ? fs : (/[A-Z0-9#]/.test(c) ? fs * .64 : fs * .56);
const tW = (s, fs) => [...s].reduce((a, c) => a + chW(c, fs), 0);
function wrap(s, maxW, fs) {
  const out = []; let cur = '', w = 0;
  for (const c of s) { const d = chW(c, fs); if (w + d > maxW && cur) { out.push(cur); cur = ''; w = 0; if (c === ' ') continue; } cur += c; w += d; }
  if (cur) out.push(cur); return out;
}
/* paragraph: wrapped lines, returns y after the last line */
function para(n, k, x, y, s, maxW, cls = 't-sm', fill, o, lh) {
  const fs = /t-mid/.test(cls) ? 15 : 13, ls = wrap(s, maxW, fs); lh = lh || fs + 7;
  ls.forEach((l, i) => n.push(tx(k + i, x, y + i * lh, l, cls, fill, o)));
  return y + ls.length * lh;
}
const ez = t => ease(clamp01(t));
const lp2 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

/* the context window: 20 slots in one row (wide) or 2 rows of 10 (phone) */
function bar(L, y, o = {}) {
  const gap = 3;
  if (!L.nar) {
    const avail = o.w || (L.W - 2 * L.pad - 12);
    const cw = Math.min(40, (avail - 19 * gap) / 20), ch = o.ch || 46, tot = 20 * cw + 19 * gap;
    const x0 = o.x0 != null ? o.x0 : (L.W - tot) / 2;
    return {cw, ch, gap, x0, y, tot, h: ch, rows: 1, pos: k => [x0 + k * (cw + gap), y]};
  }
  const cw = (L.W - 2 * L.pad - 12 - 9 * gap) / 10, ch = o.ch || 38, rg = 6, tot = 10 * cw + 9 * gap, x0 = (L.W - tot) / 2;
  return {cw, ch, gap, x0, y, tot, h: 2 * ch + rg, rows: 2, pos: k => { const r = Math.min(1, Math.floor(k / 10 + 1e-6)), c = k - r * 10; return [x0 + c * (cw + gap), y + r * (ch + rg)]; }};
}
const ctr = (g, k) => { const p = g.pos(k); return [p[0] + g.cw / 2, p[1] + g.ch / 2]; };
function cellN(k, g, cat, xy, o = 1, ex = {}) {
  const C = CAT[cat], w = ex.w != null ? ex.w : g.cw, h = ex.h || g.ch;
  const lab = w > 14 && h > 20 && !ex.nolab ? C.l : '';
  if (C.hatch) return {t: 'box', k, x: xy[0], y: xy[1], w: Math.max(.5, w), h, rx: 5, fill: 'url(#hatch)', stroke: C.c, sw: 1.2, dash: true, label: '', o, sc: ex.sc};
  if (C.lt) return {t: 'box', k, x: xy[0], y: xy[1], w: Math.max(.5, w), h, rx: 5, fill: C.c, tint: .2, stroke: C.c, sw: 1.4, dash: !!C.dash, label: lab, lcls: 't-sm', tc: C.c, o, sc: ex.sc};
  return {t: 'box', k, x: xy[0], y: xy[1], w: Math.max(.5, w), h, rx: 5, fill: C.c, stroke: 'none', label: lab, lcls: 't-sm', o, sc: ex.sc};
}
/* empty dashed slots + frame + header (title left, usage right) */
function frame(n, L, g, opt = {}) {
  const o = opt.o == null ? 1 : opt.o;
  for (let i = 0; i < N; i++) {
    const p = g.pos(i);
    n.push({t: 'box', k: 'e' + i, x: p[0], y: p[1], w: g.cw, h: g.ch, rx: 5, fill: 'bg', stroke: 'line', sw: 1.2, dash: true, label: '', o: opt.slotO ? opt.slotO(i) : o});
  }
  const fx = g.x0 - 6, fy = g.y - 6, fw = g.tot + 12, fh = g.h + 12;
  n.push(line('frm', rp(fx, fy, fw, fh, 9), opt.hot ? 'k' : 'ink2', opt.hot ? 2.4 : 1.6, o));
  if (opt.title !== false) n.push(tx('fT', fx, fy - 10, opt.title || '上下文窗口（context window）', 't-sm', opt.titleFill, o));
  if (opt.used != null) n.push(tx('fU', fx + fw, fy - 10, `已用 ${opt.used} / ${N} 格`, 't-sm t-e', opt.used >= 18 ? 'k' : 'ink2', o));
  return {fx, fy, fw, fh, bot: fy + fh};
}
/* names of the categories that are on screen, as a wrapped mini legend */
function compLegend(n, L, cats, y, o = 1) {
  const seen = []; cats.forEach(c => { if (c && !seen.some(s => CAT[s].n === CAT[c].n)) seen.push(c); });
  const items = seen.map(c => ({c, w: 16 + tW(CAT[c].n, 13) + 18}));
  const maxW = L.W - 2 * L.pad, rows = [[]]; let w = 0;
  items.forEach(it => { if (w + it.w > maxW && rows[rows.length - 1].length) { rows.push([]); w = 0; } rows[rows.length - 1].push(it); w += it.w; });
  rows.forEach((r, ri) => {
    let x = (L.W - r.reduce((a, b) => a + b.w, 0) + 18) / 2;
    r.forEach(it => {
      const C = CAT[it.c], yy = y + ri * 22;
      n.push(C.lt ? {t: 'box', k: 'lg' + it.c, x, y: yy - 10, w: 12, h: 12, rx: 3, fill: C.c, tint: .2, stroke: C.c, sw: 1.2, label: '', o}
        : C.hatch ? {t: 'box', k: 'lg' + it.c, x, y: yy - 10, w: 12, h: 12, rx: 3, fill: 'url(#hatch)', stroke: C.c, sw: 1, label: '', o}
          : fp('lg' + it.c, rp(x, yy - 10, 12, 12, 3), C.c, o));
      n.push(tx('lgt' + it.c, x + 17, yy + 1, C.n, 't-sm', null, o));
      x += it.w;
    });
  });
  return y + rows.length * 22;
}
/* row of source / actor boxes */
function actors(L, y, list, o = 1) {
  const n = [], pos = [];
  if (!L.nar) {
    const gap = 14, bw = Math.min(160, (L.W - 2 * L.pad - 4 * gap) / 5), tot = 5 * bw + 4 * gap, x0 = (L.W - tot) / 2;
    list.forEach((a, i) => pos.push({x: x0 + i * (bw + gap), y, w: bw, h: 40}));
  } else {
    const gap = 8, bw = (L.W - 2 * L.pad - 2 * gap) / 3;
    list.forEach((a, i) => {
      if (i < 3) pos.push({x: L.pad + i * (bw + gap), y, w: bw, h: 34});
      else { const x0 = (L.W - (2 * bw + gap)) / 2; pos.push({x: x0 + (i - 3) * (bw + gap), y: y + 42, w: bw, h: 34}); }
    });
  }
  list.forEach((a, i) => {
    const p = pos[i], oo = typeof o === 'function' ? o(i) : o;
    n.push({t: 'box', k: 'a' + i, x: p.x, y: p.y, w: p.w, h: p.h, label: a[0], lcls: L.nar ? 't-sm' : 't-mid', fill: a[1], tint: a[2] || .1, stroke: a[1], sw: a[3] || 1.5, o: oo, tc: L.nar ? 'ink' : null});
    p.cx = p.x + p.w / 2; p.bot = p.y + p.h;
  });
  return {n, pos};
}
const ACT = [['系统提示', 'x'], ['工具定义', 'q'], ['用户', 'o'], ['模型（LLM）', 'accent'], ['环境 / 工具执行', 'k']];
/* geometry shared by the loop steps 4–6 */
function loopGeo(L) {
  const ay = L.nar ? 14 : 36, by = L.nar ? 148 : 186;
  return {ay, g: bar(L, by)};
}
/* cell flying from a source point into slot k; p in [0,1] */
function flyIn(n, key, g, cat, k, src, p, ex = {}) {
  if (p <= 0) return;
  const dst = g.pos(k), s0 = [src[0] - g.cw / 2, src[1] - g.ch / 2], e = ez(p);
  n.push(cellN(key, g, cat, lp2(s0, dst, e), Math.min(1, p * 4), ex));
}

/* ---------- steps ---------- */
const steps = [
/* 1 */
{title: '上下文 = 采样时放进模型的全部 token', dur: 2600, hold: 2800,
 body: '<p>原文的定义：<b>上下文（context）</b>是从 LLM 采样时包含的那组 token。<b>工程</b>问题是：在 LLM 固有的约束下，让这些 token 的效用最大，稳定地得到想要的结果。</p><p>Agent 能用的信息越来越多：系统指令、工具、MCP、外部数据、消息历史……但窗口是有限的。和「写一次提示词」不同，<b>每一轮</b>都要重新决定把什么放进去。</p>',
 f: '<span class="n">提示词工程：怎么写好提示词 → 上下文工程：每一轮挑出最合适的那组 token</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const A = actors(L, nar ? 14 : 32, [['系统指令', 'x'], ['工具', 'q'], ['MCP', 'q'], ['外部数据', 'k'], ['消息历史', 'o']], i => seg(t, i * .06, i * .06 + .25));
  n.push(...A.n);
  const g = bar(L, nar ? 160 : 190), fr = frame(n, L, g, {slotO: i => seg(t, .3 + i * .015, .42 + i * .015), title: '上下文窗口（示意：20 格）'});
  if (!nar) A.pos.forEach((p, i) => n.push(arrowD('ar' + i, `M${p.cx} ${p.bot + 6}L${p.cx} ${g.y - 34}`, 'ink2', seg(t, .25, .45))));
  else n.push(arrowD('ar0', `M${L.W / 2} ${A.pos[4].bot + 6}L${L.W / 2} ${g.y - 32}`, 'ink2', seg(t, .25, .45)));
  n.push(tx('cur', nar ? L.W / 2 + 10 : L.W / 2, nar ? g.y - 40 : g.y - 52, nar ? '' : '', 't-sm', 'accent', 0));
  const ly = fr.bot + (nar ? 60 : 70), bw = nar ? 220 : 260;
  n.push(arrowD('arm', `M${L.W / 2} ${fr.bot + 6}L${L.W / 2} ${ly - 8}`, 'accent', seg(t, .6, .8)));
  n.push(tx('rd', L.W / 2 + 10, fr.bot + 34, '推理时一次读入', 't-sm', 'accent', seg(t, .6, .8)));
  n.push({t: 'box', k: 'llm', x: (L.W - bw) / 2, y: ly, w: bw, h: 52, label: 'LLM', lcls: 't-ttl', sub: '基于窗口里的全部 token 采样', fill: 'accent', tint: .1, stroke: 'accent', o: seg(t, .65, .85)});
  const by = ly + 52 + (nar ? 46 : 56);
  para(n, 'cap', L.W / 2, by, nar ? '每一轮都要从不断变化的信息里，挑出放进有限窗口的那一小部分' : '每一轮都要从不断变化的信息里，挑出放进有限窗口的那一小部分', L.W - 2 * L.pad, 't-mid t-c', 'ink', seg(t, .8, 1));
  return {nodes: n, ro: '窗口有多少格是固定的；能放进去的候选信息却越来越多。<b>放什么、不放什么</b>，就是上下文工程要回答的问题。'};
 }},
/* 2 */
{title: '注意力预算：n 个 token，n² 对关系', dur: 3600, hold: 3000,
 body: '<p>Transformer 让每个 token 关注上下文里的<b>每一个</b> token，n 个 token 就有 <b>n²</b> 个两两关系。上下文越长，模型捕捉这些关系的能力就被摊得越薄。</p><p>原文的比喻：LLM 像人的工作记忆一样有一份<b>「注意力预算」（attention budget）</b>，每个新 token 都会消耗一点。再加上训练数据里短序列更常见，模型对长距离依赖的经验和专用参数都更少。</p>',
 f: 'n 个 token → n<sup>2</sup> 个两两关系',
 draw(L, t) {
  const n = [], nar = L.nar, e = ez(seg(t, .05, .85)), m = 2 + Math.round(10 * e);
  const cx = nar ? L.W / 2 : L.W * .29, cy = nar ? 168 : L.H * .48, R = nar ? Math.min(128, L.W / 2 - 40) : Math.min(180, L.H * .34);
  const P = i => { const a = -Math.PI / 2 + 2 * Math.PI * i / m; return [cx + R * Math.cos(a), cy + R * Math.sin(a)]; };
  const lo = Math.min(.85, 5 / m);
  for (let a = 0; a < 12; a++) for (let b = a + 1; b < 12; b++) {
    if (a < m && b < m) { const p = P(a), q = P(b); n.push(line('pl' + a + '_' + b, `M${p[0].toFixed(1)} ${p[1].toFixed(1)}L${q[0].toFixed(1)} ${q[1].toFixed(1)}`, 'accent', 1.2, lo)); }
  }
  for (let i = 0; i < m; i++) { const p = P(i); n.push(dotN('pd' + i, p[0], p[1], nar ? 9 : 11, 'o', 1)); }
  n.push(tx('ctl', cx, cy + 5, `${m} 个 token`, 't-sm t-c', 'ink'));
  const rx = nar ? L.pad + 10 : L.W * .56, rw = nar ? L.W - 2 * L.pad - 20 : L.W - L.pad - rx;
  let y = nar ? cy + R + 54 : L.H * .2;
  n.push(tx('nn', rx, y, `n = ${m}`, 't-big', 'o'));
  n.push(tx('n2', rx + (nar ? 110 : 120), y, `n² = ${m * m}`, 't-big', 'accent'));
  y += 28;
  y = para(n, 'n2s', rx, y, '每个 token 都关注所有 token，两两关系随 n² 增长', rw, 't-sm');
  y += nar ? 26 : 40;
  n.push(tx('bt', rx, y, '固定的注意力预算，被 n 个 token 分（示意）', 't-sm', 'ink'));
  y += 12;
  const bh = nar ? 26 : 30, gp = 2, sw = (rw - (m - 1) * gp) / m;
  for (let i = 0; i < 12; i++) n.push(fp('bs' + i, rp(rx + i * (sw + gp), y, i < m ? sw : 0, bh, 3), 'v', i < m ? .85 : 0));
  n.push(line('bfr', rp(rx - 3, y - 3, rw + 6, bh + 6, 5), 'ink2', 1.2));
  y += bh + 26;
  y = para(n, 'bs2', rx, y, '每个新 token 都会耗掉一部分预算 → 每一份越来越薄', rw, 't-sm', 'v');
  if (!nar) { y += 22; para(n, 'bs3', rx, y, '而且训练数据里短序列更常见，模型对「全局依赖」的经验更少', rw, 't-sm'); }
  return {nodes: n, ro: `n = <b>${m}</b> 个 token：两两关系 n² = <b>${m * m}</b>（图上每条线是一对 token；n 翻倍，关系数变成 4 倍）。`};
 }},
/* 3 */
{title: '上下文腐烂（context rot）：渐变，不是悬崖', dur: 3200, hold: 3000,
 body: '<p>「大海捞针」（needle-in-a-haystack）式的测试发现了<b>上下文腐烂（context rot）</b>：窗口里的 token 越多，模型从中准确回忆信息的能力越差。</p><p>所有模型都会这样，只是有的下降更平缓。它是一条<b>性能渐变</b>而不是硬悬崖：长上下文下模型依然很能干，但信息检索和长程推理的精度会下降。所以要把上下文当成<b>边际收益递减的有限资源</b>。</p>',
 f: '<span class="n">token 越多 → 准确回忆越难（曲线形状为示意）</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = nar ? {x: L.pad + 30, y: 64, w: L.W - 2 * L.pad - 46, h: 250} : {x: L.pad + 40, y: 74, w: L.W * .54, h: L.H - 180};
  const X = v => bx.x + v * bx.w, Y = v => bx.y + bx.h - v * bx.h;
  n.push({t: 'path', k: 'ax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 8}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 10}`, cls: 'arr', mk: 'ink2'});
  n.push(tx('xn', bx.x + bx.w, bx.y + bx.h + 24, '窗口里的 token 数 →', 't-sm t-e'));
  n.push(tx('yn', bx.x + 8, bx.y - 14, '从上下文中准确回忆信息的能力', 't-sm'));
  const f1 = x => .9 - .26 * Math.pow(x, 1.5), f2 = x => .9 - .64 * Math.pow(x, 1.15), e = seg(t, .05, .75);
  n.push(line('c1', curveD(f1, 0, Math.max(.001, e), X, Y), 'v', 3));
  n.push(line('c2', curveD(f2, 0, Math.max(.001, e), X, Y), 'k', 3));
  const u = Math.max(.001, e);
  n.push(dotN('d1', X(u), Y(f1(u)), 6, 'v', e > .02 ? 1 : 0));
  n.push(dotN('d2', X(u), Y(f2(u)), 6, 'k', e > .02 ? 1 : 0));
  n.push(tx('l1', X(.5), Y(f1(.5)) - 14, '下降较平缓的模型', 't-sm', 'v', seg(t, .7, .9)));
  n.push(tx('l2', X(1) - 4, Y(f2(1)) + 26, '下降较快的模型', 't-sm t-e', 'k', seg(t, .7, .9)));
  n.push(tx('sk', bx.x + bx.w / 2, bx.y + bx.h + (nar ? 46 : 48), '曲线形状为示意，不是实验数据', 't-sm t-c', null, seg(t, .5, .8)));
  const rx = nar ? L.pad + 6 : bx.x + bx.w + 50, rw = nar ? L.W - 2 * L.pad - 12 : L.W - L.pad - rx;
  let y = nar ? bx.y + bx.h + 88 : bx.y + 30;
  const pts = [['所有模型都会出现', 'ink'], ['有的模型下降更平缓', 'ink'], ['长上下文仍然可用，但检索与长程推理的精度下降', 'ink'], ['→ 上下文是边际收益递减的有限资源', 'accent']];
  pts.forEach((p, i) => { y = para(n, 'pt' + i, rx, y, (i < 3 ? '· ' : '') + p[0], rw, i === 3 ? 't-mid' : 't-sm', p[1], seg(t, .3 + i * .15, .5 + i * .15)) + (nar ? 6 : 14); });
  return {nodes: n, ro: '原文强调：这不是某个模型的缺陷，而是<b>所有模型</b>都有的特性，区别只在下降得快还是慢。'};
 }},
/* 4 */
{title: 'Agent 循环开始：系统提示与工具定义先占位', dur: 2800, hold: 3000,
 body: '<p>一个 Agent 启动时，<b>系统提示</b>和<b>工具定义</b>先进入窗口，之后每一轮都在。原文给出的指导原则：找到<b>最小的一组高信号 token</b>，最大化期望结果出现的概率。</p><p>系统提示要找准<b>「合适的高度」（right altitude）</b>：既不把脆弱的 if-else 逻辑硬编码进去，也不只给空泛的高层指导。工具集要<b>最小可用</b>：如果人类工程师都说不清该用哪个工具，Agent 也做不到。</p>',
 f: '<span class="n">最小 ≠ 最短：要给足信息，但每个 token 都要有用</span>',
 shapes: [['系统提示', '按 &lt;background_information&gt;、&lt;instructions&gt;、## Tool guidance 等分节'], ['工具', '自成一体、容错、用途清楚，功能少重叠']],
 draw(L, t) {
  const n = [], nar = L.nar, G = loopGeo(L), g = G.g;
  const A = actors(L, G.ay, ACT, i => i < 2 ? 1 : .35);
  n.push(...A.n);
  const k = Math.round(6 * seg(t, .1, .9) + .0001);
  const fr = frame(n, L, g, {used: Math.min(6, k)});
  for (let i = 0; i < 6; i++) {
    const src = i < 3 ? A.pos[0] : A.pos[1], p = seg(t, .1 + i * .12, .28 + i * .12);
    flyIn(n, 'c' + i, g, BASE6[i], i, [src.cx, src.bot], p);
  }
  const ly = compLegend(n, L, BASE6, fr.bot + 30, seg(t, .3, .6));
  const ny = ly + (nar ? 26 : 34), cw = nar ? L.W - 2 * L.pad : (fr.fw - 30) / 2;
  const x1 = nar ? L.pad : fr.fx, x2 = nar ? L.pad : fr.fx + cw + 30;
  let y1 = para(n, 'n1', x1, ny, '系统提示：具体到足以引导行为，又灵活到留有启发', cw, 't-sm', 'x', seg(t, .4, .7));
  para(n, 'n2', x2, nar ? y1 + 10 : ny, '工具定义：功能少重叠、用途清楚，返回的信息要省 token', cw, 't-sm', 'q', seg(t, .6, .9));
  return {nodes: n, ro: '窗口里先有了 6 格「常驻」内容（示意）。它们每一轮都会被模型重新读一遍，所以每个 token 都要值得。'};
 }},
/* 5 */
{title: '一轮循环：调用工具，结果回到上下文', dur: 4200, hold: 3200,
 body: '<p>原文对 Agent 的简单定义：<b>LLM 在循环中自主地使用工具</b>。用户提出任务 → 模型读入整个窗口，决定调用工具 → 环境执行，把<b>工具结果</b>写回窗口 → 模型再读、再决定。</p><p>循环中产生的每一份数据，都<b>可能</b>和下一轮推理有关，于是它们默认都留在窗口里。</p>',
 f: '<span class="n">用户请求 → 模型（调用）→ 环境（结果）→ 模型（回答 / 下一次调用）→ …</span>',
 code: '<span class="c"># Agent = LLM 在循环里自主用工具（示意）</span>\nmessages = [system, tools, user_msg]\nwhile True:\n    reply = llm(messages)        <span class="c"># 读入整个窗口</span>\n    messages.append(reply)\n    if not reply.tool_calls: break\n    messages.append(run(reply.tool_calls))',
 draw(L, t) {
  const n = [], nar = L.nar, G = loopGeo(L), g = G.g;
  const ph = [seg(t, 0, .2), seg(t, .24, .44), seg(t, .5, .66), seg(t, .58, .74), seg(t, .8, .98)];
  const act = i => i === 2 ? (ph[0] > 0 && ph[0] < 1 ? 1 : .55) : i === 3 ? (t > .2 && t < .5 || t > .74 ? 1 : .55) : i === 4 ? (t > .44 && t < .76 ? 1 : .55) : .55;
  const A = actors(L, G.ay, ACT, act);
  n.push(...A.n);
  const used = 6 + ph.filter(p => p >= 1).length;
  const fr = frame(n, L, g, {used});
  for (let i = 0; i < 6; i++) n.push(cellN('c' + i, g, BASE6[i], g.pos(i)));
  const srcs = [A.pos[2], A.pos[3], A.pos[4], A.pos[4], A.pos[3]], cats = ['user', 'call', 'res', 'res', 'ans'];
  cats.forEach((c, j) => flyIn(n, 'c' + (6 + j), g, c, 6 + j, [srcs[j].cx, srcs[j].bot], ph[j]));
  /* model reads the window; model → environment */
  const rdO = (t > .2 && t < .5) || t > .74 ? 1 : 0;
  const m = A.pos[3], ev = A.pos[4];
  if (!nar) {
    n.push(arrowD('rd', `M${m.cx + 40} ${g.y - 30}L${m.cx + 40} ${m.bot + 8}`, 'accent', rdO * .9, true));
    n.push(tx('rdl', m.cx + 48, (g.y - 30 + m.bot) / 2 + 12, '读入整个窗口', 't-sm', 'accent', rdO));
    n.push(arrowD('me', `M${m.x + m.w + 2} ${m.y + 20}L${ev.x - 4} ${ev.y + 20}`, 'k', t > .4 && t < .7 ? 1 : 0));
  } else {
    n.push(tx('rdl', L.W / 2, g.y - 24, '', 't-sm t-c', 'accent', 0));
  }
  const ly = compLegend(n, L, BASE6.concat(cats), fr.bot + 30);
  const msg = t < .22 ? '① 用户提出任务' : t < .48 ? '② 模型读入整个窗口，决定调用工具' : t < .78 ? '③ 环境执行工具，结果写回窗口' : '④ 模型再读一遍，给出回答（或下一次调用）';
  n.push(tx('ph', L.W / 2, ly + (nar ? 30 : 40), msg, 't-mid t-c', 'accent'));
  para(n, 'nt', L.W / 2, ly + (nar ? 62 : 76), '循环中产生的每一份数据都「可能」和下一轮有关，默认全都留在窗口里', nar ? L.W - 2 * L.pad : L.W * .8, 't-sm t-c', null, seg(t, .85, 1));
  return {nodes: n, ro: `${msg}。窗口已用 <b>${used}</b> / ${N} 格（示意）。`};
 }},
/* 6 */
{title: '一轮接一轮：窗口被填满，注意力被摊薄', dur: 4200, hold: 3200,
 body: '<p>多轮之后，调用和<b>工具结果</b>不断堆积，窗口逼近上限。真正关键的信息（比如用户最初的任务，红框那一格）还在，但它在越来越多的 token 里只占越来越小的一份注意力。</p><p>这就是第 2、3 步的后果在 Agent 里的样子：token 不是越多越好，<b>低信号的 token 会稀释高信号的 token</b>。</p>',
 f: '<span class="n">窗口越满 → 每个 token 分到的注意力越少 → 回忆与推理更不准</span>',
 draw(L, t) {
  const n = [], nar = L.nar, G = loopGeo(L), g = G.g;
  const A = actors(L, G.ay, ACT, i => i >= 3 ? .8 : .4);
  n.push(...A.n);
  for (let i = 0; i < 11; i++) n.push(cellN('c' + i, g, FULL[i], g.pos(i)));
  let used = 11;
  for (let j = 11; j < 19; j++) {
    const p = seg(t, .05 + (j - 11) * .1, .17 + (j - 11) * .1), src = FULL[j] === 'res' ? A.pos[4] : A.pos[3];
    flyIn(n, 'c' + j, g, FULL[j], j, [src.cx, src.bot], p);
    if (p >= 1) used++;
  }
  const fr = frame(n, L, g, {used, hot: used >= 18});
  const p6 = g.pos(6);
  n.push(line('ring', rp(p6[0] - 4, p6[1] - 4, g.cw + 8, g.ch + 8, 7), 'k', 2.6, 1));
  const ly = compLegend(n, L, FULL, fr.bot + 30);
  /* attention share of the original task */
  const my = ly + (nar ? 26 : 34), mw = nar ? L.W - 2 * L.pad - 20 : Math.min(520, L.W * .6), mx = (L.W - mw) / 2;
  n.push(tx('mt', L.W / 2, my, '原始任务（红框）分到的注意力份额（示意）', 't-sm t-c', 'ink'));
  const share = 6 / used;
  n.push(fp('mbg', rp(mx, my + 12, mw, 16, 8), 'line', 1));
  n.push(fp('mfg', rp(mx, my + 12, Math.max(8, mw * share), 16, 8), 'k', .9));
  if (used >= 18) n.push(tx('lim', fr.fx + fr.fw, fr.fy - 28, '接近上限', 't-sm t-e', 'k', seg(t, .8, 1)));
  return {nodes: n, ro: `窗口已用 <b>${used}</b> / ${N} 格（示意）。新增的大多是工具结果，原始任务那一格的「份额」从 1/6 一路被稀释（示意比例）。`};
 }},
/* 7 */
{title: '即时检索 ①：别把整块数据预先塞进来', dur: 4200, hold: 3200,
 body: '<p>常见做法是推理前先用 embedding 检索，把相关数据预先放进窗口。数据一大，窗口立刻被挤满甚至放不下。</p><p><b>「即时」（just-in-time）</b>策略换了思路：窗口里只放<b>轻量标识符</b>——文件路径、存储的查询、网页链接——数据本体留在窗口外，需要时再用工具加载。就像人不背整本书，而是靠文件系统、收件箱、书签按需查找。</p>',
 f: '<span class="n">窗口里放「指针」，不放「数据本体」</span>',
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 52 : 64);
  const A = storeGeo(L), pa = seg(t, 0, .45), pb = seg(t, .55, 1), IDT = ['# 文件路径', '# 文件路径', '# 网页链接'];
  n.push(...A.n);
  for (let i = 0; i < 6; i++) n.push(cellN('c' + i, g, BASE6[i], g.pos(i)));
  let gUsed = 0;
  for (let j = 6; j < N; j++) {
    const ob = A.obj[(j - 6) % 3], p = seg(pa, (j - 6) * .05, (j - 6) * .05 + .3);
    if (p > 0 && pb < .5) { flyIn(n, 'g' + j, g, 'ghost', j, [ob.cx, ob.y + 10], p, {}); if (p >= 1) gUsed++; }
    if (p > 0 && pb >= .5) n.push(cellN('g' + j, g, 'ghost', g.pos(j), 0));
  }
  if (pb > 0) for (let j = 0; j < 3; j++) {
    const ob = A.obj[j], p = seg(pb, .35 + j * .15, .6 + j * .15);
    flyIn(n, 'c' + (6 + j), g, 'id', 6 + j, [ob.cx, ob.y + 10], p);
    n.push(tx('tag' + j, ob.x + (nar ? 20 : 12), ob.y + 20, IDT[j], 't-sm', 'k', p >= 1 ? 1 : 0));
  }
  const used = pb >= .6 ? 6 + Math.min(3, [0, 1, 2].filter(j => seg(pb, .35 + j * .15, .6 + j * .15) >= 1).length) : 6 + gUsed;
  const over = pa >= 1 && pb < .5;
  const fr = frame(n, L, g, {used: Math.min(N, used), hot: over, title: pb >= .5 ? '上下文窗口：只放标识符' : '上下文窗口：预先全部加载'});
  n.push(tx('ov', fr.fx + fr.fw, fr.bot + 20, '还没装完就满了：放不下', 't-sm t-e', 'k', over ? 1 : 0));
  const ly = compLegend(n, L, pb >= .5 ? BASE6.concat(['id']) : BASE6.concat(['ghost']), fr.bot + (nar ? 42 : 46));
  para(n, 'idt', L.W / 2, ly + (nar ? 16 : 20), '轻量标识符 = 文件路径 · 存储的查询 · 网页链接（「#」格各指向下方一份数据）', L.W - 2 * L.pad, 't-sm t-c', 'k', seg(pb, .7, 1));
  return {nodes: n, ro: pb < .5 ? '预先加载：三份数据还没装完，剩下的 14 格就满了（示意）。' : '即时策略：窗口里只多了 3 格标识符（示意），数据本体都留在窗口外。'};
 }},
/* 8 */
{title: '即时检索 ②：用工具按需取回需要的片段', dur: 4400, hold: 3400,
 body: '<p>需要时，模型用工具<b>按需</b>把数据的一小片加载进窗口。原文举的例子：Claude Code 写有针对性的查询、保存结果，用 head、tail 这类 Bash 命令分析大量数据，<b>从不把完整的数据对象装进上下文</b>。</p><p>每次探索的结果又指导下一步（文件大小暗示复杂度，命名暗示用途，时间戳暗示相关性），这叫<b>渐进式披露（progressive disclosure）</b>。Claude Code 是混合式：CLAUDE.md 一开始就放进窗口，glob、grep 则即时检索文件。代价是：运行时探索比直接用预先算好的数据慢。</p>',
 f: '<span class="n">标识符 →（工具调用）→ 只取回需要的那一片</span>',
 code: '<span class="c"># 只看需要的部分（示意）</span>\n$ head -n 20 sales.csv\n$ grep -rn "def load" src/\n<span class="c"># 完整文件始终留在窗口外</span>',
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 52 : 64);
  const A = storeGeo(L);
  n.push(...A.n);
  const CC = BASE6.concat(['id', 'id', 'id']);
  for (let i = 0; i < 9; i++) n.push(cellN('c' + i, g, CC[i], g.pos(i)));
  const ph = [seg(t, .02, .2), seg(t, .25, .48), seg(t, .52, .7), seg(t, .75, .98)];
  const tgt = [A.obj[0], A.obj[0], A.obj[1], A.obj[1]], cats = ['call', 'res', 'call', 'res'];
  let used = 9;
  for (let j = 0; j < 4; j++) {
    const k = 9 + j, p = ph[j];
    if (cats[j] === 'call') { if (p > 0) n.push(cellN('c' + k, g, 'call', g.pos(k), Math.min(1, p * 3))); }
    else flyIn(n, 'c' + k, g, 'res', k, [tgt[j].cx, tgt[j].y + 30], p);
    if (p >= 1) used++;
    if (cats[j] === 'call') {
      const c = ctr(g, k), act = p > 0 && ph[j + 1] < 1 ? 1 : 0;
      const sy0 = A.top - (nar ? 62 : 52);
      n.push(arrowD('q' + j, `M${c[0]} ${sy0}L${tgt[j].cx} ${tgt[j].y - 6}`, 'accent', act * .9, true));
    }
  }
  const cmd = [['head -n 20 sales.csv', ph[0] > 0 && ph[1] < 1], ['grep -rn "def load" src/', ph[2] > 0 && ph[3] < 1]];
  cmd.forEach((c, j) => { const ob = A.obj[j]; n.push(nar ? tx('cmd' + j, ob.x + ob.w - 10, ob.y + 20, c[0], 't-sm t-e', 'accent', c[1] ? 1 : 0) : tx('cmd' + j, ob.cx, ob.y + ob.h - 12, c[0], 't-sm t-c', 'accent', c[1] ? 1 : 0)); });
  for (let j = 0; j < 2; j++) { const ob = A.obj[j], hot = j === 0 ? ph[1] : ph[3]; n.push(fp('sl' + j, nar ? rp(ob.x + 6, ob.y + 8, 7, ob.h - 16, 3) : rp(ob.x + 10, ob.y + 32, ob.w - 20, 10, 3), 'k', hot > 0 && hot < 1 ? .85 : .3)); }
  ['# 文件路径', '# 文件路径', '# 网页链接'].forEach((s, j) => { const ob = A.obj[j]; n.push(tx('tag' + j, ob.x + (nar ? 20 : 12), ob.y + 20, s, 't-sm', 'k')); });
  const fr = frame(n, L, g, {used, title: '上下文窗口：按需取回'});
  compLegend(n, L, CC.concat(cats), fr.bot + (nar ? 42 : 46));
  return {nodes: n, ro: `窗口已用 <b>${used}</b> / ${N} 格（示意）。每次只取回一小片（橙色细条），完整的 sales.csv 和 src/ 一直在窗口外。`};
 }},
/* 9 */
{title: '长程任务：总 token 远超一个窗口', dur: 4200, hold: 3200,
 body: '<p>大型代码库迁移、全面的研究项目这类任务，要连续工作<b>几十分钟到数小时</b>，产生的 token 总量远超窗口大小。窗口只能「滑」过整个任务，滑出去的内容就丢了。</p><p>等更大的窗口似乎是个办法，但原文认为在可预见的未来，<b>任何尺寸</b>的窗口都会受上下文污染（context pollution）和信息相关性问题困扰。为此 Anthropic 给出三招：<b>压缩</b>、<b>结构化笔记</b>、<b>子代理架构</b>。</p>',
 f: '<span class="n">任务的 token 总量 ≫ 窗口大小</span>',
 draw(L, t) {
  const n = [], nar = L.nar, M = 60, r = RNG(11), cats = Array.from({length: M}, (_, i) => i % 7 === 0 ? 'call' : r() < .62 ? 'res' : 'ans');
  const e = seg(t, .05, .85);
  n.push(tx('tt', L.W / 2, nar ? 34 : 54, '整个任务的 token 流（示意：60 格）', 't-mid t-c', 'ink'));
  if (!nar) {
    const gap = 1.5, cw = (L.W - 2 * L.pad - 12 - (M - 1) * gap) / M, ch = 40, x0 = (L.W - (M * cw + (M - 1) * gap)) / 2, y = L.H * .3;
    const s = 40 * ez(e);
    for (let i = 0; i < M; i++) {
      const vis = i < s + 20, past = i < s - .5;
      n.push(cellN('tp' + i, {cw, ch}, cats[i], [x0 + i * (cw + gap), y], vis ? (past ? .22 : 1) : 0, {nolab: true}));
      n.push({t: 'box', k: 'te' + i, x: x0 + i * (cw + gap), y, w: cw, h: ch, rx: 3, fill: 'bg', stroke: 'line', sw: 1, dash: true, label: '', o: vis ? 0 : 1});
    }
    const fx = x0 + s * (cw + gap) - 5, fw = 20 * cw + 19 * gap + 10;
    n.push(line('wf', rp(fx, y - 6, fw, ch + 12, 8), 'accent', 2.6));
    n.push(tx('wfl', fx + fw / 2, y - 16, '上下文窗口（20 格）', 't-sm t-c', 'accent'));
    n.push(tx('pl', x0, y + ch + 26, s > 4 ? '← 已滑出窗口：看不到了' : '', 't-sm', 'ink2'));
    n.push(tx('fl', x0 + M * (cw + gap), y + ch + 26, s < 38 ? '还没发生 →' : '', 't-sm t-e', 'ink2'));
  } else {
    const gap = 1.5, cw = (L.W - 2 * L.pad - 12 - 19 * gap) / 20, ch = 30, rg = 22, x0 = (L.W - (20 * cw + 19 * gap)) / 2, y0 = 74;
    const s = Math.min(2, Math.floor(e * 3 + 1e-6));
    for (let i = 0; i < M; i++) {
      const rr = Math.floor(i / 20), c = i % 20, vis = rr <= s;
      n.push(cellN('tp' + i, {cw, ch}, cats[i], [x0 + c * (cw + gap), y0 + rr * (ch + rg)], vis ? (rr < s ? .22 : 1) : 0, {nolab: true}));
      n.push({t: 'box', k: 'te' + i, x: x0 + c * (cw + gap), y: y0 + rr * (ch + rg), w: cw, h: ch, rx: 3, fill: 'bg', stroke: 'line', sw: 1, dash: true, label: '', o: vis ? 0 : 1});
    }
    n.push(line('wf', rp(x0 - 5, y0 + s * (ch + rg) - 5, 20 * cw + 19 * gap + 10, ch + 10, 7), 'accent', 2.6));
    n.push(tx('wfl', L.W / 2, y0 + 3 * (ch + rg) + 8, '蓝框 = 上下文窗口（20 格）；淡色 = 已滑出', 't-sm t-c', 'accent'));
  }
  const cy = nar ? 300 : L.H * .62, items = [['压缩', 'compaction', 'v'], ['结构化笔记', 'note-taking', 's'], ['子代理', 'sub-agents', 'q']];
  n.push(tx('ch', L.W / 2, cy - 18, '三招绕过窗口大小的限制', 't-mid t-c', 'ink', seg(t, .75, .9)));
  items.forEach((it, i) => {
    const bw = nar ? L.W - 2 * L.pad : Math.min(220, (L.W - 2 * L.pad - 40) / 3), x = nar ? L.pad : L.W / 2 + (i - 1) * (bw + 20) - bw / 2, y = nar ? cy + i * 54 : cy;
    n.push({t: 'box', k: 'ch' + i, x, y, w: bw, h: 44, label: it[0], lcls: 't-ttl', sub: it[1], fill: it[2], tint: .12, stroke: it[2], o: seg(t, .78 + i * .06, .9 + i * .06)});
  });
  if (!nar) para(n, 'pol', L.W / 2, cy + 80, '等更大的窗口不够：任何尺寸的窗口都会有上下文污染和信息相关性问题', L.W * .8, 't-sm t-c', null, seg(t, .85, 1));
  return {nodes: n, ro: '窗口在任务上滑动：滑过去的部分模型再也看不到。接下来三步分别看三招怎么解决这个问题。'};
 }},
/* 10 */
{title: '压缩（compaction）：总结后开一个新窗口', dur: 4800, hold: 3400,
 body: '<p>对话<b>接近窗口上限</b>时，把内容交给模型总结，再用这份摘要<b>开一个新窗口</b>继续。它通常是改善长程连贯性的第一根杠杆。</p><p>Claude Code 的做法：把消息历史交给模型压缩，<b>保留</b>架构决策、未解决的 bug、实现细节，<b>丢弃</b>冗余的工具输出和消息；然后带着压缩后的上下文，加上<b>最近访问的 5 个文件</b>继续工作。难点在取舍：压得太狠，会丢掉日后才显出重要性的细节。</p>',
 f: '<span class="n">接近上限 → 总结 → 新窗口 = 常驻内容 + 摘要 + 最近 5 个文件</span>',
 shapes: [['调提示词', '先最大化召回（别漏信息），再提高精度（删多余内容）']],
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 150 : 196);
  const pw = nar ? 200 : 230, px = (L.W - pw) / 2, py = nar ? 34 : 56, pc = [L.W / 2, py + 26];
  const pa = seg(t, 0, .18), pb = seg(t, .18, .55), pd = seg(t, .62, 1);
  n.push({t: 'box', k: 'pill', x: px, y: py, w: pw, h: 52, label: '模型总结', lcls: 't-ttl', sub: pb >= 1 ? '保留关键细节，丢弃冗余' : '读入消息历史', fill: 'accent', tint: pb > 0 ? .16 : .06, stroke: 'accent', o: seg(t, .05, .2)});
  for (let i = 0; i < 6; i++) n.push(cellN('c' + i, g, BASE6[i], g.pos(i)));
  let used = 19;
  for (let j = 6; j < 19; j++) {
    const p = seg(pb, (j - 6) * .05, (j - 6) * .05 + .4), e = ez(p), dst = [pc[0] - g.cw / 2, pc[1] - g.ch / 2];
    if (p < 1) n.push(cellN('c' + j, g, FULL[j], lp2(g.pos(j), dst, e), 1 - p * .7, {sc: 1 - .5 * e}));
    else used--;
  }
  if (pb >= 1) used = 6;
  if (pa > 0 && pb < .2) { const a = g.pos(6), b = g.pos(18); n.push(line('br', nar ? rp(g.x0 - 3, g.y - 3, g.tot + 6, g.h + 6, 6) : rp(a[0] - 3, a[1] - 3, b[0] + g.cw - a[0] + 6, g.ch + 6, 6), 'accent', 2.4, 1 - seg(pb, 0, .2))); }
  const outs = ['sum', 'sum', 'file', 'file'];
  outs.forEach((c, j) => { const p = seg(pd, j * .15, j * .15 + .45); flyIn(n, 'n' + j, g, c, 6 + j, [pc[0], py + 52], p); if (p >= 1) used++; });
  const fr = frame(n, L, g, {used, hot: t < .2, title: pd > 0 ? '新的上下文窗口' : '上下文窗口：接近上限'});
  if (!nar) n.push(arrowD('up', `M${L.W / 2 - 60} ${g.y - 30}L${L.W / 2 - 60} ${py + 60}`, 'accent', pb > 0 && pb < 1 ? 1 : 0));
  if (!nar) n.push(arrowD('dn', `M${L.W / 2 + 60} ${py + 60}L${L.W / 2 + 60} ${g.y - 30}`, 'v', pd > 0 ? 1 : 0));
  const ly = compLegend(n, L, pd > 0 ? BASE6.concat(outs) : FULL, fr.bot + 30);
  const ky = ly + (nar ? 20 : 30), mw = nar ? L.W - 2 * L.pad : L.W * .8;
  const y2 = para(n, 'kp', L.W / 2, ky, '保留：架构决策 · 未解决的 bug · 实现细节', mw, 't-sm t-c', 'v', seg(t, .5, .65));
  para(n, 'dc', L.W / 2, y2 + 4, '丢弃：冗余的工具输出和消息', mw, 't-sm t-c', 'k', seg(t, .55, .7));
  return {nodes: n, ro: pd >= 1 ? '新窗口：6 格常驻内容 + 2 格摘要 + 最近访问的 5 个文件（画成 2 格），共 <b>10</b> / 20 格（格数为示意）。' : pb > 0 ? '消息历史被送去总结……' : '窗口已用 19 / 20 格：该压缩了。'};
 }},
/* 11 */
{title: '最轻量的压缩：清理旧的工具结果', dur: 4200, hold: 3200,
 body: '<p>最容易删掉的冗余是<b>工具调用的结果</b>：一个工具在消息历史深处被调用过之后，Agent 为什么还要再看一遍原始结果？</p><p><b>工具结果清理（tool result clearing）</b>是最安全、动作最轻的一种压缩，已作为 Claude Developer Platform 上的功能推出。调用记录（「调」）还在，只是把旧的原始结果清掉，最近的结果保留。</p>',
 f: '<span class="n">保留调用记录，清掉深处的原始结果</span>',
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 110 : 150);
  const CL = [8, 9, 12, 13, 14], pa = seg(t, .05, .45), pb = seg(t, .52, .95);
  const w = FULL.map((c, i) => CL.includes(i) ? 1 - ez(pb) : 1);
  let k = 0, used = 0;
  FULL.forEach((c, i) => {
    const cleared = CL.includes(i) && pa >= (CL.indexOf(i) + 1) / 6, cat = cleared ? 'clr' : c;
    const p = g.pos(k), ww = g.cw * w[i] + (w[i] < 1 ? -g.gap * (1 - w[i]) * 0 : 0);
    n.push(cellN('c' + i, g, cat, p, w[i] < .05 ? 0 : 1, {w: Math.max(.5, g.cw * w[i])}));
    k += w[i]; if (!(cleared && pb >= 1)) used++;
  });
  const fr = frame(n, L, g, {used, title: pb > 0 ? '上下文窗口：清理之后' : '上下文窗口：深处堆着旧的工具结果'});
  const ly = compLegend(n, L, FULL.concat(pa > 0 ? ['clr'] : []), fr.bot + 30);
  const mw = nar ? L.W - 2 * L.pad : L.W * .8;
  let y = para(n, 'q1', L.W / 2, ly + (nar ? 24 : 34), '已经在深处被用过的原始结果，Agent 不需要再看一遍', mw, 't-sm t-c', 'ink', seg(t, .1, .3));
  para(n, 'q2', L.W / 2, y + 6, '最近的两格结果保留：它们可能马上还要用', mw, 't-sm t-c', 'k', seg(t, .4, .6));
  return {nodes: n, ro: pb >= 1 ? `清掉 5 格旧结果后，窗口已用 <b>${used}</b> / ${N} 格（示意）。` : `斜线格 = 被清理的旧工具结果。窗口已用 ${used} / ${N} 格（示意）。`};
 }},
/* 12 */
{title: '结构化笔记：写到窗口外，重置后再读回', dur: 5000, hold: 3600,
 body: '<p><b>结构化笔记（structured note-taking）</b>，也叫 Agent 记忆（agentic memory）：Agent 定期把笔记写到<b>窗口之外</b>持久保存，之后再拉回窗口。像 Claude Code 建待办清单，或者自定义 Agent 维护一个 NOTES.md。</p><p>原文的例子：Claude 玩宝可梦时，会在几千步里精确记账，比如「过去 1,234 步一直在 1 号道路练级，皮卡丘已升 8 级，目标 10 级」。上下文重置后，它读自己的笔记，接着练级或探索地牢。</p>',
 f: '<span class="n">写入（窗口内 → 文件）→ 重置窗口 → 读回（文件 → 窗口）</span>',
 shapes: [['记忆工具（memory tool）', '随 Sonnet 4.5 发布、在 Claude Developer Platform 公测，基于文件存取窗口外的信息']],
 code: '<span class="c"># NOTES.md（示意，内容来自原文的宝可梦例子）</span>\n- 过去 1,234 步：一直在 1 号道路练级\n- 皮卡丘已升 8 级（目标 10 级）\n- 已探索区域地图 / 已解锁成就 / 战斗策略',
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 82 : 100);
  const pa = seg(t, 0, .4), pb = seg(t, .44, .6), pc = seg(t, .64, .95);
  const sess = pc > 0 ? '会话 2：先读回笔记，再继续' : pb > 0 ? '上下文重置' : '会话 1：边干边记';
  n.push(tx('ss', L.W / 2, nar ? 30 : 38, sess, 't-ttl t-c', pb > 0 && pc <= 0 ? 'k' : 'accent'));
  const H8 = ['user', 'call', 'res', 'res', 'ans', 'call', 'res', 'res'];
  for (let i = 0; i < 6; i++) n.push(cellN('c' + i, g, BASE6[i], g.pos(i)));
  H8.forEach((c, j) => { const p = g.pos(6 + j), e = ez(seg(pb, j * .05, j * .05 + .6)); if (e < 1) n.push(cellN('h' + j, g, c, [p[0], p[1] - 40 * e], 1 - e)); });
  /* NOTES.md panel */
  const pw = nar ? L.W - 2 * L.pad : Math.min(460, L.W - 2 * L.pad), px = (L.W - pw) / 2, py = nar ? 300 : 268, ph = nar ? 150 : 170;
  n.push({t: 'box', k: 'np', x: px, y: py, w: pw, h: ph, rx: 10, fill: 's', tint: .07, stroke: 's', label: '', o: 1});
  n.push(tx('nph', px + 14, py + 24, 'NOTES.md', 't-ttl', 's'));
  n.push(tx('nps', px + pw - 14, py + 24, '窗口之外，持久保存', 't-sm t-e'));
  const LN = ['过去 1,234 步：一直在 1 号道路练级', '皮卡丘已升 8 级（目标 10 级）', '已探索区域地图 · 已解锁成就 · 战斗策略'];
  const lh = nar ? 30 : 34, srcK = [11, 12, 9];
  LN.forEach((s, j) => {
    const y = py + 54 + j * lh, p = j < 2 ? seg(pa, .1 + j * .35, .45 + j * .35) : 1;
    n.push(tx('nl' + j, px + 34, y + 4, s, 't-sm', 'ink', j < 2 ? (p >= 1 ? 1 : 0) : .75));
    n.push(fp('nb' + j, rp(px + 14, y - 7, 12, 12, 3), 's', j < 2 ? (p >= 1 ? 1 : 0) : .6));
    if (j < 2 && p > 0 && p < 1) { const s0 = g.pos(srcK[j]); n.push(cellN('w' + j, g, 'note', lp2(s0, [px + 14, y - 12], ez(p)), 1, {sc: 1 - .6 * ez(p)})); }
  });
  /* read back */
  let used = pb >= 1 ? 6 : 14;
  for (let j = 0; j < 2; j++) {
    const p = seg(pc, j * .25, j * .25 + .55);
    flyIn(n, 'r' + j, g, 'note', 6 + j, [px + 40, py + 40 + j * lh], p);
    if (p >= 1) used++;
  }
  const pcn = seg(pc, .85, 1); if (pcn > 0) n.push(cellN('r2', g, 'call', g.pos(8), pcn)); if (pcn >= 1) used++;
  if (!nar) {
    n.push(arrowD('aw', `M${L.W / 2 - 200} ${g.y + g.h + 40}L${L.W / 2 - 200} ${py - 8}`, 's', pa > 0 && pa < 1 ? 1 : 0));
    n.push(tx('awl', L.W / 2 - 210, (g.y + g.h + py) / 2 + 18, '写入', 't-sm t-e', 's', pa > 0 && pa < 1 ? 1 : 0));
    n.push(arrowD('ar', `M${L.W / 2 + 200} ${py - 8}L${L.W / 2 + 200} ${g.y + g.h + 40}`, 's', pc > 0 ? 1 : 0));
    n.push(tx('arl', L.W / 2 + 210, (g.y + g.h + py) / 2 + 18, '读回', 't-sm', 's', pc > 0 ? 1 : 0));
  }
  const fr = frame(n, L, g, {used});
  compLegend(n, L, pc > 0 ? BASE6.concat(['note', 'call']) : BASE6.concat(H8, ['note']), fr.bot + 30);
  return {nodes: n, ro: pc > 0 ? '新会话的窗口里没有旧的消息历史，只有读回来的 2 格笔记（示意），却足以接着干。' : pb > 0 ? '上下文重置：消息历史全部清空，但 NOTES.md 还在。' : '会话 1：Agent 把进度写进窗口外的 NOTES.md。'};
 }},
/* 13 */
{title: '子代理：在干净窗口里深挖，只交回精炼摘要', dur: 5000, hold: 3600,
 body: '<p><b>子代理架构（sub-agent architectures）</b>：主代理拿着高层计划做协调，专门的子代理各自在<b>干净的上下文窗口</b>里做深入的技术工作或用工具找信息。</p><p>每个子代理可能探索得很广，用掉<b>数万 token 甚至更多</b>，但只交回一份精炼摘要（<b>通常 1,000～2,000 token</b>）。详细的搜索上下文被隔离在子代理里，主代理专心综合与分析。原文提到，这种模式在复杂研究任务上明显优于单代理系统。</p>',
 f: '<span class="n">子代理：数万 token 的探索 → 1,000～2,000 token 的摘要 → 主代理</span>',
 draw(L, t) {
  const n = [], nar = L.nar, g = bar(L, nar ? 52 : 70, {ch: nar ? 34 : 40});
  const pa = seg(t, 0, .18), pb = seg(t, .18, .62), pc = seg(t, .64, .98);
  for (let i = 0; i < 6; i++) n.push(cellN('c' + i, g, BASE6[i], g.pos(i)));
  n.push(cellN('c6', g, 'plan', g.pos(6), seg(t, 0, .12)));
  /* sub-agent panels */
  const top = nar ? 196 : 228, gp = nar ? 10 : 20;
  const pw = nar ? L.W - 2 * L.pad : (L.W - 2 * L.pad - 2 * gp) / 3, ph = nar ? (L.H - top - 16 - 2 * gp) / 3 : Math.min(L.H - top - 30, 236);
  const cols = nar ? 18 : 10, rows = nar ? 3 : 5, mg = 2;
  let used = 7;
  for (let s = 0; s < 3; s++) {
    const px = nar ? L.pad : L.pad + s * (pw + gp), py = nar ? top + s * (ph + gp) : top;
    n.push({t: 'box', k: 'sp' + s, x: px, y: py, w: pw, h: ph, rx: 10, fill: 'bg', stroke: 'ink2', sw: 1.3, label: '', o: seg(pa, s * .2, s * .2 + .6)});
    n.push(tx('spt' + s, px + 12, py + 22, `子代理 ${s + 1} · 干净的窗口`, 't-sm', 'ink', seg(pa, s * .2, s * .2 + .6)));
    const gw = nar ? pw - 24 - 70 : pw - 24, mw = (gw - (cols - 1) * mg) / cols, mh = nar ? 11 : 16, gx = px + 12, gy = py + 34;
    const r = RNG(31 + s), fill = seg(pb, s * .08, s * .08 + .75);
    for (let q = 0; q < cols * rows; q++) {
      const c = q % cols, rr = Math.floor(q / cols), on = q / (cols * rows) < fill;
      n.push({t: 'box', k: `m${s}_${q}`, x: gx + c * (mw + mg), y: gy + rr * (mh + mg), w: mw, h: mh, rx: 2, fill: on ? (r() < .6 ? 'k' : 'o') : 'bg', stroke: on ? 'none' : 'line', sw: .8, label: '', o: seg(pa, s * .2, s * .2 + .6) * (on ? .9 : .7)});
    }
    const gb = gy + rows * (mh + mg);
    n.push(tx('spl' + s, nar ? gx : px + pw / 2, gb + (nar ? 14 : 22), nar ? '数万 token 以上的探索' : '数万 token 以上的探索', nar ? 't-sm' : 't-sm t-c', 'k', seg(pb, .3, .6)));
    /* summary block */
    const sx = nar ? px + pw - 62 : px + pw / 2 - 24, sy = nar ? py + 34 : gb + 36;
    const p = seg(pc, s * .22, s * .22 + .5), born = seg(pb, .85, 1);
    if (p <= 0) n.push({t: 'box', k: 'sb' + s, x: sx, y: sy, w: 48, h: nar ? 30 : 32, rx: 5, fill: 'v', stroke: 'none', label: '摘', lcls: 't-sm', o: born});
    else flyIn(n, 'sb' + s, g, 'sum', 7 + s, [sx + 24, sy + 16], p);
    if (p >= 1) used++;
    if (!nar) n.push(tx('sbl' + s, px + pw / 2, sy + 52, '1,000～2,000 token 的摘要', 't-sm t-c', 'v', born * (p <= 0 ? 1 : 0)));
    const c6 = ctr(g, 6);
    if (!nar) n.push(arrowD('dp' + s, `M${c6[0]} ${g.y + g.h + 60}L${px + pw / 2} ${py - 8}`, 'ink2', pa > .3 && pc <= 0 ? .7 : 0, true));
  }
  const fr = frame(n, L, g, {used, title: '主代理（lead agent）的窗口'});
  const my = nar ? fr.bot + 22 : fr.bot + 36;
  n.push(tx('mid', L.W / 2, my, pc > 0 ? '↑ 只交回精炼摘要（通常 1,000～2,000 token）' : '↓ 分派聚焦的子任务；探索细节留在子代理里', 't-sm t-c', pc > 0 ? 'v' : 'ink'));
  return {nodes: n, ro: pc >= 1 ? `主代理窗口只多了 3 格摘要：已用 <b>${used}</b> / ${N} 格（示意）。子代理们用掉的大量 token 都没有进来。` : pb > 0 ? '三个子代理各自在干净的窗口里探索，各自的窗口被大量 token 填满（示意）。' : '主代理拿着高层计划（「计」），把聚焦的子任务分派出去。'};
 }},
/* 14 */
{title: '怎么选：按任务特点挑工具', dur: 3200, hold: 3600,
 body: '<p>三种方法怎么选取决于任务特点：<b>压缩</b>适合需要大量来回对话的任务，保持对话流；<b>结构化笔记</b>适合有清晰里程碑的迭代式开发；<b>多代理架构</b>适合并行探索有回报的复杂研究与分析。</p><p>贯穿全文的原则只有一条：把上下文当作珍贵、有限的资源，找到<b>最小的一组高信号 token</b>，最大化期望结果出现的概率。</p>',
 f: '<span class="n">smallest set of high-signal tokens → 最大化期望结果的概率</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const C3 = [
    ['压缩（compaction）', 'v', '需要大量来回对话的任务：保持对话流', BASE6.slice(0, 4).concat(['sum', 'sum', 'file'])],
    ['结构化笔记', 's', '有清晰里程碑的迭代式开发', BASE6.slice(0, 4).concat(['note', 'note', 'call'])],
    ['子代理架构', 'q', '并行探索有回报的复杂研究与分析', BASE6.slice(0, 4).concat(['plan', 'sum', 'sum', 'sum'])]
  ];
  const top = nar ? 20 : 40, gp = nar ? 12 : 20, cw = nar ? L.W - 2 * L.pad : (L.W - 2 * L.pad - 2 * gp) / 3, chh = nar ? 128 : Math.min(L.H - top - 160, 200);
  C3.forEach((c, i) => {
    const x = nar ? L.pad : L.pad + i * (cw + gp), y = nar ? top + i * (chh + gp) : top, o = seg(t, i * .18, i * .18 + .35);
    n.push({t: 'box', k: 'cd' + i, x, y, w: cw, h: chh, rx: 12, fill: c[1], tint: .07, stroke: c[1], label: '', o});
    n.push(tx('ct' + i, x + 14, y + 28, c[0], 't-ttl', c[1], o));
    const mc = 10, mg = 2, mw = (cw - 28 - (mc - 1) * mg) / mc, mh = nar ? 22 : 30, my = y + (nar ? 42 : 50);
    for (let q = 0; q < mc; q++) {
      const cat = c[3][q];
      if (cat) n.push(cellN(`mi${i}_${q}`, {cw: mw, ch: mh}, cat, [x + 14 + q * (mw + mg), my], o, {nolab: true}));
      else n.push({t: 'box', k: `mi${i}_${q}`, x: x + 14 + q * (mw + mg), y: my, w: mw, h: mh, rx: 3, fill: 'bg', stroke: 'line', sw: 1, dash: true, label: '', o});
    }
    para(n, 'cx' + i, x + 14, my + mh + (nar ? 22 : 30), c[2], cw - 28, nar ? 't-sm' : 't-mid', 'ink', o);
  });
  const by = nar ? top + 3 * (chh + gp) + 6 : top + chh + 48, bw = nar ? L.W - 2 * L.pad : Math.min(760, L.W - 2 * L.pad);
  const o = seg(t, .65, .95);
  n.push({t: 'box', k: 'bn', x: (L.W - bw) / 2, y: by, w: bw, h: nar ? 84 : 76, rx: 12, fill: 'accent', tint: .1, stroke: 'accent', label: '', o});
  n.push(tx('bn1', L.W / 2, by + (nar ? 26 : 30), '总原则', 't-ttl t-c', 'accent', o));
  para(n, 'bn2', L.W / 2, by + (nar ? 50 : 56), '找到最小的一组高信号 token，最大化期望结果出现的概率', bw - 28, nar ? 't-sm t-c' : 't-mid t-c', 'ink', o);
  return {nodes: n, ro: '模型越来越强，需要的「硬性设计」会越来越少，但把上下文当作珍贵、有限的资源，仍会是构建可靠 Agent 的核心。'};
 }}
];

/* store panel for steps 7–8: three big data objects that stay outside the window */
function storeGeo(L) {
  const n = [], nar = L.nar, top = nar ? 290 : 262, ph = L.H - top - (nar ? 14 : 24);
  n.push({t: 'box', k: 'stp', x: L.pad, y: top, w: L.W - 2 * L.pad, h: ph, rx: 12, fill: 'k', tint: .04, stroke: 'line', sw: 1.4, dash: true, label: ''});
  n.push(tx('stt', L.pad + 14, top + 24, '窗口之外：文件系统 / 数据库 / 网页', 't-sm', 'ink'));
  const OB = [['sales.csv', '很大的表格'], ['src/', '整个代码库'], ['网页文档', '链接指向的页面']], obj = [];
  if (!nar) {
    const gp = 20, ow = (L.W - 2 * L.pad - 28 - 2 * gp) / 3, oh = ph - 54;
    OB.forEach((o, i) => obj.push({x: L.pad + 14 + i * (ow + gp), y: top + 40, w: ow, h: oh}));
  } else {
    const gp = 8, oh = (ph - 46 - 2 * gp) / 3;
    OB.forEach((o, i) => obj.push({x: L.pad + 12, y: top + 36 + i * (oh + gp), w: L.W - 2 * L.pad - 24, h: oh}));
  }
  obj.forEach((b, i) => {
    b.cx = b.x + b.w / 2;
    n.push({t: 'box', k: 'ob' + i, x: b.x, y: b.y, w: b.w, h: b.h, rx: 8, fill: 'k', tint: .12, stroke: 'k', sw: 1.4, label: OB[i][0], lcls: 't-ttl', sub: OB[i][1] + '（完整数据留在这里）', tc: 'ink'});
  });
  return {n, obj, top};
}

VZ.player({steps, layout, state: {}});
