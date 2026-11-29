/* ---------- orch：Anthropic Research 的多智能体（编排者-执行者）流程 ----------
   数字全部来自 How we built our multi-agent research system 原文；
   查询例子取自原文图 1（2025 年的 AI agent 公司），子任务、查询词、格子数都是示意。 */

/* ---------- toy content (示意) ---------- */
const TASK = ['融资初创公司', '大厂 agent 产品', '开源框架公司'];
const QRY = [['agent 初创', 'agent 初创 2025 融资', '融资额最高的几家'],
  ['大厂 agent', '2025 发布的 agent 产品', '企业版与定价'],
  ['开源 agent 框架', '框架背后的公司']];
const ROUNDS = [3, 3, 2];                       /* 每个子代理的搜索轮数（示意） */
const NEWQ = ['大厂 agent 企业版', '发布时间与地区'];
const CARD = [
  [['目标', '拿到融资的 agent 初创'], ['格式', '公司 + 简介 + 来源'], ['工具', '网页搜索，重一手来源'], ['边界', '不含大厂和开源项目']],
  [['目标', '大厂发布的 agent 产品'], ['格式', '公司 / 产品 / 时间'], ['工具', '网页搜索 + 官方博客'], ['边界', '只看大厂']],
  [['目标', '开源框架背后的公司'], ['格式', '框架 + 公司 + 来源'], ['工具', '网页搜索 + 代码托管站'], ['边界', '只看开源']]];
const CHIP = [['搜', 'k', .22], ['果', 'x', .14], ['思', 'q', .2]];      /* 搜索调用 / 工具结果 / 交错思考 */
const CHIP_CELLS = [0, 2, 1];                                              /* 每个 chip 往子代理窗口里加几格（示意） */
const CELLC = {x: ['x', .45], q: ['q', .5], v: ['v', .62], o: ['o', .7]};
const NCELL = 20, SCELL = 12;                    /* Lead 窗口 20 格（每格 ≈ 1 万 token，示意），子代理窗口 12 格 */

/* Lead 上下文里依次写进去的东西（x 查询，q 思考/计划/任务说明，v 子代理摘要，o 从 Memory 读回的计划） */
const SEQ = ['x', 'q', 'q', 'q', 'q', 'q', 'v', 'v', 'v', 'q', 'v', 'v', 'v', 'q', 'v', 'v', 'v', 'q', 'v', 'v'];
const LEADN = [3, 3, 4, 6, 6, 6, 9, 11, 20, 20];   /* 每一步结束时 Lead 里的格数（第 9 步另有截断） */
const DROP = 6;

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? 700 : Math.round(Math.max(500, Math.min(580, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 22};
}
function geo(L) {
  const {W, H, pad: p} = L;
  if (!L.nar) {
    const uw = Math.round(Math.max(112, Math.min(150, W * .16)));
    const lw = Math.round(Math.max(176, Math.min(224, W * .25)));
    const g1 = Math.round(Math.max(28, W * .045)), g2 = Math.round(Math.max(36, W * .06));
    const LD = {x: p + uw + g1, y: Math.round(H * .3), w: lw, h: 158};
    const U = {x: p, y: LD.y + 34, w: uw, h: 86};
    const M = {x: LD.x, y: 26, w: lw, h: 72};
    const C = {x: LD.x, y: LD.y + LD.h + 56, w: lw, h: 62};
    const R = {x: p, y: C.y, w: uw, h: 62};
    const sx = LD.x + lw + g2, sw = W - p - sx, top = 22, bot = H - 46, pitch = (bot - top) / 3, lh = Math.round(pitch - 16);
    const lanes = [0, 1, 2].map(k => ({x: sx, y: Math.round(top + k * pitch), w: sw, h: lh}));
    return {U, LD, M, C, R, lanes, Z: {x: sx, y: top, w: sw, h: bot - top}};
  }
  const U = {x: p, y: 8, w: W - 2 * p, h: 58};
  const LD = {x: p, y: 96, w: Math.round((W - 2 * p) * .63), h: 150};
  const M = {x: LD.x + LD.w + 18, y: 96, w: W - 2 * p - LD.w - 18, h: 150};
  const lanes = [0, 1, 2].map(k => ({x: p + 16, y: 280 + k * 106, w: W - 2 * p - 32, h: 96}));
  const cw = (W - 2 * p - 32 - 14) / 2;
  const C = {x: p + 16, y: 612, w: cw, h: 58}, R = {x: p + 16 + cw + 14, y: 612, w: cw, h: 58};
  return {U, LD, M, C, R, lanes, Z: {x: p + 16, y: 280, w: W - 2 * p - 32, h: 306}};
}

/* ---------- builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const bx = (k, x, y, w, h, o) => Object.assign({t: 'box', k, x, y, w, h}, o || {});
const ln = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: sw || 1.6, o, dash});
const ar = (k, d, c, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: 1.8, mk: c || 'ink2', o, dash});
const polyD = pts => pts.map((q, i) => (i ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1)).join('');
const cub = (a, b, c, d, n = 22) => Array.from({length: n + 1}, (_, i) => {
  const u = i / n, v = 1 - u;
  return [v * v * v * a[0] + 3 * v * v * u * b[0] + 3 * v * u * u * c[0] + u * u * u * d[0], v * v * v * a[1] + 3 * v * v * u * b[1] + 3 * v * u * u * c[1] + u * u * u * d[1]];
});
function along(pts, u) {
  u = clamp01(u); let tot = 0; const ls = [];
  for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); ls.push(l); tot += l; }
  let d = u * tot;
  for (let i = 0; i < ls.length; i++) {
    if (d <= ls[i] || i === ls.length - 1) { const f = ls[i] ? Math.min(1, d / ls[i]) : 0; return [lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f)]; }
    d -= ls[i];
  }
  return pts[pts.length - 1];
}
const mid = r => r.y + r.h / 2;
const cyc = (t, arr) => arr[Math.min(arr.length - 1, Math.floor(t * arr.length))];

/* ---------- routes ---------- */
function rUL(g, L) {      /* 用户 → Lead */
  if (!L.nar) return [[g.U.x + g.U.w + 4, mid(g.U)], [g.LD.x - 6, mid(g.U)]];
  const x = g.LD.x + g.LD.w / 2; return [[x, g.U.y + g.U.h + 4], [x, g.LD.y - 6]];
}
function rLM(g, L) {      /* Lead → Memory */
  if (!L.nar) { const x = g.LD.x + g.LD.w / 2; return [[x, g.LD.y - 4], [x, g.M.y + g.M.h + 6]]; }
  return [[g.LD.x + g.LD.w + 3, mid(g.LD)], [g.M.x - 5, mid(g.LD)]];
}
function rML(g, L) {      /* Memory → Lead（读回计划） */
  if (!L.nar) { const x = g.LD.x + g.LD.w / 2 + 34; return [[x, g.M.y + g.M.h + 4], [x, g.LD.y - 6]]; }
  return [[g.M.x - 3, mid(g.LD) + 26], [g.LD.x + g.LD.w + 5, mid(g.LD) + 26]];
}
function rFan(g, L, k) {  /* Lead → 子代理 k */
  const a = g.lanes[k];
  if (!L.nar) {
    const s = [g.LD.x + g.LD.w + 4, g.LD.y + 44 + k * 30], e = [a.x - 6, mid(a) - 12], cx = (s[0] + e[0]) / 2;
    return cub(s, [cx, s[1]], [cx, e[1]], e);
  }
  const bxs = L.pad + 5, y0 = g.LD.y + g.LD.h + 4;
  return [[bxs, y0], [bxs, mid(a) - 10], [a.x - 4, mid(a) - 10]];
}
function rRet(g, L, k) {  /* 子代理 k → Lead（压缩结果） */
  const a = g.lanes[k];
  if (!L.nar) {
    const s = [a.x - 6, mid(a) + 14], e = [g.LD.x + g.LD.w + 6, g.LD.y + 58 + k * 30], cx = (s[0] + e[0]) / 2;
    return cub(s, [cx, s[1]], [cx, e[1]], e);
  }
  const xr = L.W - L.pad - 5, yb = g.LD.y + g.LD.h + 16, xe = g.LD.x + g.LD.w - 26;
  return [[a.x + a.w + 4, mid(a) + 10], [xr, mid(a) + 10], [xr, yb], [xe, yb], [xe, g.LD.y + g.LD.h + 5]];
}
function rLC(g, L) {      /* Lead → CitationAgent */
  if (!L.nar) { const x = g.LD.x + g.LD.w / 2; return [[x, g.LD.y + g.LD.h + 4], [x, g.C.y - 6]]; }
  const bxs = L.pad + 5; return [[bxs, g.LD.y + g.LD.h + 4], [bxs, mid(g.C)], [g.C.x - 4, mid(g.C)]];
}
function rCR(g, L) {      /* CitationAgent → 最终报告 */
  if (!L.nar) return [[g.C.x - 4, mid(g.C)], [g.R.x + g.R.w + 6, mid(g.C)]];
  return [[g.C.x + g.C.w + 3, mid(g.C)], [g.R.x - 5, mid(g.C)]];
}
function rRU(g, L) {      /* 报告 → 用户（宽屏） */
  const x = g.R.x + g.R.w / 2; return [[x, g.R.y - 4], [x, g.U.y + g.U.h + 6]];
}

/* ---------- persistent pieces ---------- */
function userBox(n, g, L, o, hi) {
  const U = g.U;
  n.push(bx('U', U.x, U.y, U.w, U.h, {fill: 'x', tint: hi ? .12 : .06, stroke: 'x', sw: hi ? 2.2 : 1.5, o}));
  if (!L.nar) {
    n.push(tx('Ut', U.x + U.w / 2, U.y + 26, '用户查询', 't-mid t-c', null, o));
    n.push(tx('Uq1', U.x + U.w / 2, U.y + 50, '2025 年有哪些', 't-sm t-c', null, o));
    n.push(tx('Uq2', U.x + U.w / 2, U.y + 68, 'AI agent 公司？', 't-sm t-c', null, o));
  } else {
    n.push(tx('Ut', U.x + 12, U.y + 24, '用户查询', 't-mid', null, o));
    n.push(tx('Uq1', U.x + 12, U.y + 44, '「2025 年有哪些 AI agent 公司？」', 't-sm', null, o));
  }
}
function leadBox(n, g, L, status, o = 1, hi) {
  const D = g.LD;
  n.push(bx('LD', D.x, D.y, D.w, D.h, {fill: 'q', tint: hi ? .1 : .05, stroke: 'q', sw: hi ? 2.4 : 1.6, o}));
  n.push(tx('LDt', D.x + D.w / 2, D.y + 25, 'LeadResearcher', 't-ttl t-c', 'q', o));
  n.push(tx('LDs', D.x + D.w / 2, D.y + 45, '编排者 orchestrator', 't-sm t-c', null, o));
  n.push(tx('LDst', D.x + D.w / 2, D.y + 70, status || '', 't-sm t-c', 'q', o));
  n.push(tx('LDcl', D.x + 12, D.y + 96, '上下文窗口', 't-sm', null, o));
}
function leadCS(g) { return (g.LD.w - 24) / 10; }
function leadSlot(g, i) {
  const cs = leadCS(g);
  return [g.LD.x + 12 + (i % 10) * cs, g.LD.y + 104 + Math.floor(i / 10) * cs];
}
/* cells: [{id, ty, slot, o}] ；full 时把 200K 那条线标红 */
function leadCells(n, g, L, cells, o = 1, full = 0) {
  const cs = leadCS(g), D = g.LD;
  for (let i = 0; i < NCELL; i++) {
    const [x, y] = leadSlot(g, i);
    n.push(bx('le' + i, x, y, cs - 3, cs - 3, {rx: 3, fill: 'bg', stroke: 'line', sw: 1, o: o * .9}));
  }
  for (const c of cells) {
    const [x, y] = c.xy || leadSlot(g, c.slot), [col, tint] = CELLC[c.ty];
    n.push(bx('lc' + c.id, x, y, cs - 3, cs - 3, {rx: 3, fill: col, tint, stroke: col, sw: 1, o: o * (c.o == null ? 1 : c.o)}));
  }
  const xe = D.x + 12 + 10 * cs + 1, y0 = D.y + 101, y1 = D.y + 104 + 2 * cs;
  n.push(ln('l2k', `M${xe} ${y0}V${y1}`, full ? 'k' : 'ink2', full ? 2.4 : 1.2, o, !full));
  n.push(tx('l2kt', D.x + D.w - 10, D.y + 96, full ? '200K 截断' : '200K', 't-sm t-e', full ? 'k' : null, o));
}
/* 常规情况：前 cnt 个格子 */
function seqCells(cnt, from = 0) {
  const out = [];
  for (let i = from; i < cnt; i++) out.push({id: i, ty: SEQ[i], slot: i - from});
  return out;
}
function memBox(n, g, L, o, plan, hi) {
  const M = g.M;
  n.push(bx('M', M.x, M.y, M.w, M.h, {fill: 'o', tint: hi ? .12 : .05, stroke: 'o', sw: hi ? 2.2 : 1.5, o}));
  const cw = Math.min(120, M.w - 24), cx = M.x + (M.w - cw) / 2, cy = L.nar ? M.y + 40 : M.y + 36;
  n.push(tx('Mt', M.x + M.w / 2, M.y + 23, L.nar ? 'Memory' : 'Memory · 外部记忆', 't-mid t-c', 'o', o));
  n.push(bx('Mslot', cx, cy, cw, 28, {rx: 6, fill: 'bg', stroke: 'o', sw: 1, dash: true, o: o * .8}));
  if (L.nar) {
    n.push(tx('Ms1', M.x + M.w / 2, M.y + 94, '外部记忆', 't-sm t-c', null, o));
    n.push(tx('Ms2', M.x + M.w / 2, M.y + 114, '不随截断丢失', 't-sm t-c', null, o));
  }
  if (plan) n.push(bx('plan', plan.x != null ? plan.x : cx, plan.y != null ? plan.y : cy, cw, 28, {rx: 6, label: '研究计划', lcls: 't-sm', fill: 'o', tint: .3, stroke: 'o', o: o * (plan.o == null ? 1 : plan.o)}));
  return {cx, cy, cw};
}
function laneBox(n, a, k, o, head, task, hi) {
  n.push(bx('ln' + k, a.x, a.y, a.w, a.h, {fill: 'v', tint: hi ? .09 : .04, stroke: 'v', sw: hi ? 2 : 1.4, dash: !hi, o}));
  n.push(tx('lh' + k, a.x + 12, a.y + 22, head, 't-mid', 'v', o));
  n.push(tx('lt' + k, a.x + 100, a.y + 22, task, 't-sm', null, o));
}
function laneGeom(a, L) {
  const nar = L.nar;
  const qy = a.y + (nar ? 39 : 46), cy = a.y + (nar ? 46 : 58), ch = nar ? 22 : 28;
  const cgap = 5, cw = Math.min(34, (a.w - 24 - 8 * cgap) / 9);
  const gx = a.x + 64, gcs = Math.min(nar ? 18 : 21, (a.w - 76) / SCELL), gy = a.y + (nar ? 74 : Math.round(a.h - gcs - 14));
  return {qy, cy, ch, cw, cgap, gx, gy, gcs, chip: i => a.x + 12 + i * (cw + cgap), cell: i => [gx + i * gcs, gy]};
}
/* chips = 已出现的 chip 数，fill = 窗口里已占格数, q = 当前查询 */
function laneBody(n, a, k, L, o, chips, fill, q, opt = {}) {
  const G = laneGeom(a, L);
  n.push(tx('lq' + k, a.x + 12, G.qy, '查询：' + (q || '—'), 't-sm', null, o * (opt.qo == null ? 1 : opt.qo)));
  for (let i = 0; i < 9; i++) {
    const [s, c, tt] = CHIP[i % 3], on = i < chips;
    n.push(bx('ch' + k + '_' + i, G.chip(i), G.cy, G.cw, G.ch, {rx: 5, label: on ? s : '', lcls: 't-sm', fill: on ? c : 'bg', tint: on ? tt : null, stroke: on ? c : 'line', sw: 1, o: o * (on ? (opt.co == null ? 1 : opt.co) : .5)}));
  }
  n.push(tx('lcl' + k, a.x + 12, G.gy + G.gcs - 5, '上下文', 't-sm', null, o));
  for (let i = 0; i < SCELL; i++) {
    const [x, y] = G.cell(i);
    n.push(bx('se' + k + '_' + i, x, y, G.gcs - 3, G.gcs - 3, {rx: 3, fill: 'bg', stroke: 'line', sw: 1, o: o * .9}));
  }
  const col = opt.col || (i => i % 3 === 2 ? 'q' : 'x');
  for (let i = 0; i < fill; i++) {
    let [x, y] = G.cell(i), oo = 1;
    if (opt.squash != null) { x = lerp(x, G.cell(0)[0], opt.squash); oo = 1 - opt.squash; }
    const c = col(i);
    n.push(bx('sc' + k + '_' + i, x, y, G.gcs - 3, G.gcs - 3, {rx: 3, fill: c, tint: c === 'q' ? .5 : .4, stroke: c, sw: 1, o: o * oo}));
  }
  return G;
}
/* 子代理在时间 u∈[0,1] 时的进度 */
function laneProg(k, u) {
  const tot = ROUNDS[k] * 3, c = Math.min(tot, Math.floor(u * tot + 1e-6));
  let fill = 0; for (let i = 0; i < c; i++) fill += CHIP_CELLS[i % 3];
  const r = Math.min(ROUNDS[k] - 1, Math.floor(Math.max(0, c - 1) / 3));
  return {chips: c, fill, q: c ? QRY[k][r] : ''};
}
const laneDone = k => laneProg(k, 1);
function chipLegend(n, g, L, o) {
  const Z = g.Z, y = L.nar ? g.lanes[2].y + g.lanes[2].h + 10 : Z.y + Z.h + 14;
  const items = [['搜', 'k', .22, '搜索'], ['果', 'x', .14, '工具结果'], ['思', 'q', .2, '交错思考']];
  let x = Z.x + 4;
  items.forEach(([s, c, tt, lab], i) => {
    n.push(bx('lg' + i, x, y, 16, 16, {rx: 4, fill: c, tint: tt, stroke: c, sw: 1, o}));
    n.push(tx('lgt' + i, x + 22, y + 13, lab, 't-sm', null, o));
    x += 22 + lab.length * 13 + 16;
  });
}
function placeholder(n, g, L, o) {   /* 子代理区的占位提示（前两步） */
  const Z = g.Z;
  n.push(bx('ph', Z.x, Z.y, Z.w, Z.h, {fill: 'bg', stroke: 'line', sw: 1.2, dash: true, o: o * .8}));
  n.push(tx('pht', Z.x + Z.w / 2, Z.y + Z.h / 2 - 4, '子代理（subagent）稍后在这里并行工作', 't-sm t-c', null, o));
  n.push(tx('pht2', Z.x + Z.w / 2, Z.y + Z.h / 2 + 16, '先看 Lead 怎么想、怎么存计划', 't-sm t-c', null, o));
}
function arrows(n, g, L, o) {   /* o: {ul, lm, fan:[...], ret:[...], lc, cr, ru, ml} */
  if (o.ul) n.push(ar('aUL', polyD(rUL(g, L)), 'ink2', o.ul));
  if (o.lm) n.push(ar('aLM', polyD(rLM(g, L)), 'o', o.lm));
  if (o.ml) n.push(ar('aML', polyD(rML(g, L)), 'o', o.ml));
  for (let k = 0; k < 3; k++) {
    if (o.fan && o.fan[k]) n.push(ar('aF' + k, polyD(rFan(g, L, k)), 'q', o.fan[k]));
    if (o.ret && o.ret[k]) n.push(ar('aR' + k, polyD(rRet(g, L, k)), 'v', o.ret[k], true));
  }
  if (o.lc) n.push(ar('aLC', polyD(rLC(g, L)), 's', o.lc));
  if (o.cr) n.push(ar('aCR', polyD(rCR(g, L)), 's', o.cr));
  if (o.ru && !L.nar) n.push(ar('aRU', polyD(rRU(g, L)), 'ink2', o.ru));
}
const tok = (k, p, col, o, lab, w) => bx(k, p[0] - (w || 14) / 2, p[1] - 8, w || 14, 16, {rx: 4, label: lab || '', lcls: 't-sm', fill: col, tint: .55, stroke: col, sw: 1, o});

/* ---------- chart helpers (steps 11–14) ---------- */
function hbar(n, k, x, y, w, h, frac, col, o, tint) {
  n.push(fp(k + 'bg', rp(x, y, w, h, 5), 'base', o));
  if (frac > 0) n.push(fp(k, rp(x, y, Math.max(2, w * frac), h, 5), col, o * (tint || .9)));
}

/* ---------- steps ---------- */
const steps = [
{title: '查询进来，LeadResearcher 先想', dur: 3400, hold: 3000,
 body: '<p>用户提交查询后，系统创建一个 <b>LeadResearcher</b>（主研究代理，编排者 orchestrator）。例子用的是原文图 1 的查询：2025 年有哪些 AI agent 公司。</p><p>它先用<b>扩展思考（extended thinking）</b>当草稿纸：看哪些工具合适、判断查询有多复杂、决定派几个子代理、每个子代理做什么。</p><p>Lead 框里的 20 个格子是它的上下文窗口（每格示意 1 万 token），思考也会占格子。</p>',
 f: 'query → LeadResearcher.think( )',
 shapes: [['思考内容', '选工具 · 判复杂度 · 定子代理数量与角色']],
 code: 'lead = LeadResearcher(query)\nplan = lead.think(query)   <span class="c"># extended thinking：可控的草稿纸</span>',
 draw(L, t) {
  const n = [], g = geo(L), p = along(rUL(g, L), seg(t, .05, .3));
  userBox(n, g, L, 1, t < .35);
  const st = t < .3 ? '收到查询' : cyc(seg(t, .3, 1), ['想：用哪些工具？', '想：查询有多复杂？', '想：派几个、各做什么？']);
  leadBox(n, g, L, st, seg(t, 0, .15), t >= .3);
  const cnt = t < .32 ? 0 : t < .5 ? 1 : t < .7 ? 2 : 3;
  leadCells(n, g, L, seqCells(cnt), seg(t, 0, .15));
  arrows(n, g, L, {ul: 1});
  placeholder(n, g, L, seg(t, .2, .4));
  if (t > .04 && t < .32) n.push(tok('qtok', p, 'x', 1, '', 18));
  return {nodes: n, ro: t < .35 ? '查询沿箭头进入 Lead，先占 1 格（示意）。' : '思考也写进上下文：现在占了 <b>' + cnt + '</b> / 20 格（示意，每格约 1 万 token）。'};
 }},
{title: '把计划存进 Memory', dur: 3000, hold: 3000,
 body: '<p>想好之后，Lead 把<b>研究计划存进 Memory</b>（外部记忆），让这份上下文持久保留。</p><p>原文（「Architecture overview」一节的流程图说明）给的理由：上下文窗口一旦超过 <b>200,000 token 就会被截断</b>，而计划必须保住。后面第 9 步会看到它派上用场。</p>',
 f: 'memory.save(plan)',
 shapes: [['截断阈值', '200,000 token（原文）'], ['示意', '20 格 × 1 万 token']],
 code: 'memory.save(plan)   <span class="c"># 窗口 &gt; 200K token 会被截断，计划要放在窗口外</span>',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, 1);
  leadBox(n, g, L, t < .7 ? '把计划写进 Memory' : '计划已保存', 1);
  leadCells(n, g, L, seqCells(3));
  const mo = seg(t, 0, .2), e = ease(seg(t, .25, .75));
  const M = g.M, cw = Math.min(120, M.w - 24), cx = M.x + (M.w - cw) / 2, cy = L.nar ? M.y + 40 : M.y + 36;
  const sx = g.LD.x + (g.LD.w - cw) / 2, sy = g.LD.y + 56;
  memBox(n, g, L, mo, {x: lerp(sx, cx, e), y: lerp(sy, cy, e), o: seg(t, .15, .3)}, t > .7);
  arrows(n, g, L, {ul: .5, lm: seg(t, .1, .3)});
  placeholder(n, g, L, 1);
  return {nodes: n, ro: t < .75 ? '「研究计划」从 Lead 写到 Memory。' : '计划在窗口<b>外面</b>：Lead 的窗口以后就算超过 200K 被截断（原文），计划也还在。'};
 }},
{title: '按查询复杂度定规模', dur: 3200, hold: 3600,
 body: '<p>agent 很难自己判断该花多少力气，所以 Anthropic 把<b>规模规则</b>直接写进了提示词（原文「Scale effort to query complexity」）。</p><p>早期版本的典型失败是简单查询也派出 <b>50 个子代理</b>（原文）。本例要列出很多家公司，属于广度优先，示意中 Lead 选了 3 个子代理。</p>',
 f: '复杂度 ↑ → 子代理数 ↑、每个的调用次数 ↑',
 shapes: [['简单事实', '1 个 agent，3–10 次工具调用'], ['直接比较', '2–4 个子代理，每个 10–15 次'], ['复杂研究', '10 个以上子代理，分工清楚']],
 code: '<span class="c"># 提示词里的规模规则（原文意译）</span>\n简单事实查找: 1 个 agent, 3-10 次工具调用\n直接比较:     2-4 个子代理, 每个 10-15 次\n复杂研究:     10+ 个子代理, 职责清楚划分',
 draw(L, t) {
  const n = [], g = geo(L), Z = g.Z, nar = L.nar;
  userBox(n, g, L, 1);
  leadBox(n, g, L, '判断：广度优先查询', 1);
  leadCells(n, g, L, seqCells(t > .2 ? 4 : 3));
  memBox(n, g, L, 1, {});
  arrows(n, g, L, {ul: .5, lm: .5});
  const rows = [['简单事实查找', '1 个 agent · 3–10 次调用', 1, 0], ['直接比较', '2–4 个子代理 · 每个 10–15 次', 2, 2], ['复杂研究', '10 个以上子代理 · 分工清楚', 11, 0]];
  const rh = nar ? 84 : Math.min(110, (Z.h - 60) / 3), y0 = Z.y + (nar ? 26 : 34);
  n.push(tx('scT', Z.x + 4, Z.y + (nar ? 10 : 14), '提示词里的规模规则（原文）', 't-sm', null, seg(t, 0, .15)));
  rows.forEach(([a, b, nd, nh], i) => {
    const y = y0 + i * rh, o = seg(t, .1 + i * .15, .3 + i * .15), pick = i === 1 && t > .7;
    n.push(bx('sc' + i, Z.x, y, Z.w, rh - 12, {fill: pick ? 'q' : 'x', tint: pick ? .1 : .04, stroke: pick ? 'q' : 'line', sw: pick ? 2.2 : 1.2, o}));
    n.push(tx('sca' + i, Z.x + 12, y + 22, a, 't-mid', null, o));
    n.push(tx('scb' + i, Z.x + 12, y + 42, b, 't-sm', null, o));
    const r = nar ? 6 : 7, dg = r * 2 + 5, maxd = Math.floor((Z.w - 24) / dg);
    for (let d = 0; d < Math.min(nd + nh, maxd); d++) {
      const cx = Z.x + 12 + r + d * dg, cy = y + rh - 12 - (nar ? 14 : 18);
      n.push({t: 'path', k: 'sd' + i + '_' + d, d: `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, cls: 'fp', stroke: 'v', sw: 1.4, fillc: d < nd ? 'v' : 'bg', o});
    }
    if (i === 2) n.push(tx('scm', Z.x + 12 + Math.min(11, maxd) * dg + 2, y + rh - 12 - (nar ? 14 : 18) + 5, '…', 't-mid', 'v', o));
  });
  n.push(tx('scp', Z.x + Z.w - 10, y0 + rh + 22, t > .7 ? '本例：3 个（示意）' : '', 't-sm t-e', 'q', seg(t, .7, .85)));
  return {nodes: n, ro: '圆点 = 子代理（空心表示区间上限）。本例要列很多家公司、方向彼此独立，属于原文说的广度优先查询，多智能体最擅长这类。'};
 }},
{title: '把委派写清楚', dur: 4200, hold: 4200,
 body: '<p>早期 Lead 只给一句短指令，比如「research the semiconductor shortage」。结果子代理理解偏了、互相重复：一个查了 2021 年汽车芯片危机，另外 2 个都在查 2025 年的供应链（原文「Teach the orchestrator how to delegate」）。</p><p>改进后，每个子代理拿到 4 样东西：<b>目标</b>、<b>输出格式</b>、<b>该用的工具和来源</b>、<b>清楚的任务边界</b>。</p>',
 f: 'task = {目标, 输出格式, 工具与来源, 边界}',
 shapes: [['缺了会怎样', '重复劳动、留下空白、找不到关键信息']],
 code: 'tasks = lead.delegate(plan)\n<span class="c"># 每个 task：objective / output format /</span>\n<span class="c">#          tools &amp; sources / task boundaries</span>',
 draw(L, t) {
  const n = [], g = geo(L), Z = g.Z, nar = L.nar;
  userBox(n, g, L, 1);
  leadBox(n, g, L, t < .5 ? '一句话委派（早期）' : '写任务说明 ×3', 1);
  leadCells(n, g, L, seqCells(t < .55 ? 4 : t < .75 ? 5 : 6));
  memBox(n, g, L, 1, {});
  arrows(n, g, L, {ul: .5, lm: .5});
  const bo = Math.min(seg(t, 0, .1), 1 - seg(t, .45, .55));
  n.push(bx('bad', Z.x, Z.y + 6, Z.w, 58, {label: '“research the semiconductor shortage”', lcls: 't-sm', sub: '早期的一句话指令（原文例子）', fill: 'k', tint: .06, stroke: 'k', o: bo}));
  const bad = [['子代理 A', '2021 汽车芯片危机', 0], ['子代理 B', '2025 供应链', 1], ['子代理 C', '2025 供应链', 1]];
  bad.forEach(([a, b, dup], i) => {
    const y = Z.y + 84 + i * (nar ? 44 : 52), o = Math.min(seg(t, .1 + i * .08, .2 + i * .08), bo);
    n.push(bx('bd' + i, Z.x + 16, y, Z.w - 16, 36, {fill: dup ? 'k' : 'x', tint: dup ? .12 : .05, stroke: dup ? 'k' : 'line', sw: 1.2, o}));
    n.push(tx('bda' + i, Z.x + 28, y + 23, a + '：' + b, 't-sm', null, o));
    if (dup) n.push(tx('bdd' + i, Z.x + Z.w - 12, y + 23, '重复', 't-sm t-e', 'k', o));
    n.push(ln('bdl' + i, `M${Z.x + 8} ${Z.y + 64}V${y + 18}H${Z.x + 16}`, 'ink2', 1.2, o));
  });
  for (let k = 0; k < 3; k++) {
    const a = g.lanes[k], o = seg(t, .52 + k * .1, .66 + k * .1);
    n.push(bx('ln' + k, a.x, a.y, a.w, a.h, {fill: 'q', tint: .05, stroke: 'q', sw: 1.4, o}));
    n.push(tx('lh' + k, a.x + 12, a.y + 20, '任务说明 ' + (k + 1), 't-mid', 'q', o));
    CARD[k].forEach(([f, v], j) => {
      const y = a.y + (nar ? 38 : 44) + j * (nar ? 15 : Math.min(22, (a.h - 52) / 4));
      n.push(tx('cf' + k + j, a.x + 12, y, f + '：' + v, 't-sm', null, o));
    });
  }
  arrows(n, g, L, {fan: [0, 1, 2].map(k => seg(t, .52 + k * .1, .66 + k * .1) * .6)});
  return {nodes: n, ro: t < .5 ? '一句话指令 → 3 个子代理里有 2 个在做同一件事（原文例子）。' : '每份任务说明都写明目标、输出格式、工具与来源、边界（内容为示意），子代理之间不再撞车。'};
 }},
{title: '并行派出子代理', dur: 3000, hold: 2800,
 body: '<p>Lead 通过工具调用<b>同时</b>创建多个<b>子代理（subagent）</b>，原文说一般并行起 3–5 个，这里画 3 个。</p><p>关键是每个子代理都有<b>自己独立的上下文窗口</b>，以及各自的工具、提示词和探索路径。原文把这叫「关注点分离（separation of concerns）」，可以减少路径依赖。</p>',
 f: 'parallel( subagent₁, subagent₂, subagent₃ )',
 shapes: [['并行规模', 'Lead 并行起 3–5 个子代理（原文）'], ['每个子代理', '独立窗口 · 独立工具 · 独立提示词']],
 code: 'subs = [Subagent(task) for task in tasks]   <span class="c"># 同时启动</span>',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, 1);
  leadBox(n, g, L, '派出 3 个子代理', 1);
  leadCells(n, g, L, seqCells(6));
  memBox(n, g, L, 1, {});
  arrows(n, g, L, {ul: .5, lm: .5, fan: [1, 1, 1]});
  const u = seg(t, .1, .55);
  for (let k = 0; k < 3; k++) {
    const a = g.lanes[k], o = seg(t, .45, .7);
    laneBox(n, a, k, o, 'Subagent ' + (k + 1), TASK[k], true);
    laneBody(n, a, k, L, o, 0, 0, '');
    if (t > .08 && t < .6) n.push(tok('tk' + k, along(rFan(g, L, k), u), 'q', 1));
  }
  chipLegend(n, g, L, seg(t, .6, .8) * 0);
  return {nodes: n, ro: t < .55 ? '3 份任务说明<b>同时</b>出发（不是一个接一个）。' : '每个子代理一出生就有自己的空窗口（12 格，示意），和 Lead 的窗口互不相占。'};
 }},
{title: '子代理：多轮搜索 + 交错思考', dur: 5200, hold: 3400,
 body: '<p>每个子代理自己循环：<b>搜索</b> → 读<b>工具结果</b> → <b>交错思考（interleaved thinking）</b>评估结果质量、找缺口、改写下一个查询 → 再搜索。</p><p>查询词<b>先短而宽、再逐步收窄</b>（原文「Start wide, then narrow down」），像人类专家先看全貌再钻细节。3 个子代理各自推进、互不等待，所以进度不一样。</p>',
 f: 'loop: search → result → think(评估, 找缺口, 改查询)',
 shapes: [['子代理 1 / 2 / 3', '3 / 3 / 2 轮（示意）'], ['窗口占用', '9 / 9 / 6 格（示意）']],
 code: 'while not sub.done():\n    r = sub.search(q)          <span class="c"># 子代理也会并行调 3+ 个工具</span>\n    q = sub.think(r)           <span class="c"># interleaved thinking</span>',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, .6);
  leadBox(n, g, L, '等子代理返回…', .8);
  leadCells(n, g, L, seqCells(6), .8);
  memBox(n, g, L, .6, {});
  arrows(n, g, L, {ul: .3, lm: .3, fan: [.5, .5, .5]});
  const sp = [.85, 1, .7];
  for (let k = 0; k < 3; k++) {
    const a = g.lanes[k], P = laneProg(k, seg(t, .03, sp[k]));
    laneBox(n, a, k, 1, 'Subagent ' + (k + 1), TASK[k], P.chips < ROUNDS[k] * 3);
    laneBody(n, a, k, L, 1, P.chips, P.fill, P.q);
  }
  chipLegend(n, g, L, 1);
  const P = [0, 1, 2].map(k => laneProg(k, seg(t, .03, sp[k])));
  return {nodes: n, ro: `各子代理窗口：<b>${P[0].fill}</b> / <b>${P[1].fill}</b> / <b>${P[2].fill}</b> 格（示意）。Lead 的窗口这时一格都没涨，因为搜索结果全落在子代理自己的窗口里。`};
 }},
{title: '压缩后交回 Lead', dur: 4200, hold: 3200,
 body: '<p>原文说「<b>搜索的本质是压缩</b>」：子代理像智能过滤器，在自己的窗口里读完大量结果，只把<b>最重要的 token 浓缩</b>后交给 Lead。</p><p>于是 Lead 的窗口只增加很少的格子，却拿到了 3 个方向的结论。本例里交回的是各自找到的公司清单（原文图 1 的情景）。</p>',
 f: '9 + 9 + 6 格 → 1 + 1 + 1 格（示意）',
 shapes: [['子代理交回', '压缩后的发现（本例：公司清单）']],
 code: 'findings = [sub.result() for sub in subs]   <span class="c"># 只交回浓缩结果</span>\nlead.context += findings',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, .6);
  memBox(n, g, L, .6, {});
  const sq = ease(seg(t, .05, .35));
  const ret = [0, 1, 2].map(k => seg(t, .38 + k * .08, .72 + k * .08));
  const cells = seqCells(6);
  for (let k = 0; k < 3; k++) {
    const a = g.lanes[k], D = laneDone(k);
    laneBox(n, a, k, 1, 'Subagent ' + (k + 1), TASK[k], false);
    const G = laneBody(n, a, k, L, 1, D.chips, D.fill, D.q, {squash: sq, co: .45});
    const start = G.cell(0), dest = leadSlot(g, 6 + k), u = ease(ret[k]);
    const pts = [start].concat(rRet(g, L, k), [dest]);
    if (t > .3) cells.push({id: 6 + k, ty: 'v', xy: ret[k] >= 1 ? dest : along(pts, u), o: seg(t, .3, .38)});
  }
  leadBox(n, g, L, ret[2] >= 1 ? '综合 3 份结果' : '收到摘要…', 1, t > .4);
  leadCells(n, g, L, cells);
  arrows(n, g, L, {ul: .3, lm: .3, fan: [.25, .25, .25], ret: ret.map(r => r > 0 ? 1 : .3)});
  chipLegend(n, g, L, .6);
  return {nodes: n, ro: t < .38 ? '子代理把自己窗口里的 9 / 9 / 6 格压成 1 格摘要（示意）。' : 'Lead 只多了 3 格（示意）：现在 <b>9</b> / 20。搜索的大头 token 留在了子代理那边。'};
 }},
{title: 'Lead 判断：还要继续吗？', dur: 5200, hold: 3200,
 body: '<p>Lead 综合结果后决定<b>是否需要更多研究</b>。如果需要，它可以<b>再创建子代理</b>，或者<b>调整策略</b>（原文流程图说明）。这是一个循环，不是一次性流水线。</p><p>示意：Lead 发现「大厂产品」这一块还缺细节，于是新派一个子代理去补，结果同样压缩后交回。</p>',
 f: 'while not lead.enough(): 再派子代理 / 改策略',
 shapes: [['新派', 'Subagent 4（示意）']],
 code: 'while not lead.enough(findings):\n    tasks = lead.refine(plan, findings)\n    findings += run_parallel(tasks)',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, .6);
  memBox(n, g, L, .6, {});
  const cells = seqCells(t > .14 ? 10 : 9);
  for (const k of [0, 2]) {
    const a = g.lanes[k], D = laneDone(k);
    laneBox(n, a, k, .35, 'Subagent ' + (k + 1), '已完成', false);
    laneBody(n, a, k, L, .35, D.chips, 0, D.q, {co: .45});
  }
  const a = g.lanes[1], u = seg(t, .32, .7), c = Math.min(6, Math.floor(u * 6 + 1e-6));
  let fill = 0; for (let i = 0; i < c; i++) fill += CHIP_CELLS[i % 3];
  const lo = seg(t, .2, .3);
  laneBox(n, a, 1, lo, 'Subagent 4', '补：大厂产品细节', true);
  const sq = ease(seg(t, .72, .8));
  const G = laneBody(n, a, 1, L, lo, c, fill, c ? NEWQ[Math.min(1, Math.floor((c - 1) / 3))] : '', {squash: t > .72 ? sq : null});
  const rr = seg(t, .8, .96), pts = [G.cell(0)].concat(rRet(g, L, 1), [leadSlot(g, 10)]);
  if (t > .78) cells.push({id: 10, ty: 'v', xy: rr >= 1 ? leadSlot(g, 10) : along(pts, ease(rr)), o: seg(t, .78, .8)});
  const st = t < .14 ? '信息够了吗？' : t < .32 ? '还缺：大厂产品细节' : t < .96 ? '等 Subagent 4…' : '再判断一次';
  leadBox(n, g, L, st, 1, t < .32 || t > .8);
  leadCells(n, g, L, cells);
  if (t > .2 && t < .34) n.push(tok('tk1', along(rFan(g, L, 1), seg(t, .2, .32)), 'q', 1));
  arrows(n, g, L, {ul: .3, lm: .3, fan: [.2, t > .2 ? 1 : .2, .2], ret: [.2, t > .8 ? 1 : .2, .2]});
  chipLegend(n, g, L, .6);
  return {nodes: n, ro: t < .32 ? '<b>否</b>：还缺一块 → 写新的任务说明（Lead 窗口 +1 格）。' : '新子代理同样多轮搜索、压缩后交回；Lead 再判断一次，<b>够了</b>才退出研究循环。'};
 }},
{title: '窗口超过 200K：靠 Memory 保住计划', dur: 5600, hold: 3600,
 body: '<p>研究轮数一多，Lead 的窗口会逐渐填满。原文：超过 <b>200,000 token</b> 会被<b>截断</b>，这正是第 2 步要把计划写进 Memory 的原因。</p><p>附录「Long-horizon conversation management」补充了做法：完成一个阶段先总结、把要点存进外部记忆；接近上限时可以起<b>上下文干净的新子代理</b>接力，并从 Memory 里<b>读回研究计划</b>，而不是丢掉之前的工作。</p>',
 f: 'context > 200K → 截断；plan ← memory.load( )',
 shapes: [['截断阈值', '200,000 token（原文）'], ['示意', '最早的 6 格被截掉']],
 code: 'if lead.tokens() &gt; 200_000:     <span class="c"># 截断（示意）</span>\n    plan = memory.load("plan")   <span class="c"># 计划还在</span>',
 draw(L, t) {
  const n = [], g = geo(L);
  userBox(n, g, L, .6);
  for (let k = 0; k < 3; k++) {
    const a = g.lanes[k];
    laneBox(n, a, k, .25, k === 1 ? 'Subagent 4' : 'Subagent ' + (k + 1), '已完成', false);
  }
  const cnt = 11 + Math.floor(seg(t, 0, .42) * 9 + 1e-6), full = cnt >= 20;
  const dr = ease(seg(t, .5, .64));
  const cells = [];
  for (let i = 0; i < cnt; i++) {
    if (i < DROP) {
      const [x, y] = leadSlot(g, i);
      cells.push({id: i, ty: SEQ[i], xy: [x - dr * 40, y], o: 1 - dr});
    } else {
      const s0 = leadSlot(g, i), s1 = leadSlot(g, i - DROP * (dr >= 1 ? 1 : 0));
      cells.push({id: i, ty: SEQ[i], xy: dr >= 1 ? s1 : [lerp(s0[0], leadSlot(g, i - DROP)[0], dr), lerp(s0[1], leadSlot(g, i - DROP)[1], dr)]});
    }
  }
  const M = g.M, cw = Math.min(120, M.w - 24), mx = M.x + (M.w - cw) / 2, my = L.nar ? M.y + 40 : M.y + 36;
  const pu = seg(t, .66, .84), pts = [[mx, my]].concat(rML(g, L), [leadSlot(g, 14)]);
  if (t > .84) cells.push({id: 20, ty: 'o', slot: 14});
  memBox(n, g, L, 1, {}, t > .64 && t < .9);
  if (t > .64 && t < .86) { const q = along(pts, ease(pu)); n.push(bx('pcopy', q[0], q[1], Math.min(80, cw), 22, {rx: 5, label: '计划', lcls: 't-sm', fill: 'o', tint: .4, stroke: 'o', sw: 1})); }
  const st = t < .44 ? '多轮之后，窗口在涨' : t < .66 ? '超过 200K：截断！' : t < .88 ? '从 Memory 读回计划' : '够了：退出研究循环';
  leadBox(n, g, L, st, 1, true);
  leadCells(n, g, L, cells, 1, full && t < .9);
  arrows(n, g, L, {ul: .3, lm: .3, ml: seg(t, .64, .7)});
  n.push(tx('trn', g.LD.x + g.LD.w / 2, g.LD.y + g.LD.h + 18, t > .5 && t < .9 ? '最早的查询和计划被截掉（示意）' : '', 't-sm t-c', 'k', seg(t, .5, .56) * (1 - seg(t, .86, .9))));
  return {nodes: n, ro: t < .44 ? `Lead 窗口：<b>${cnt}</b> / 20 格（示意）。` : t < .66 ? '满 20 格 ≈ 200K token：最早的 6 格（查询原文和最初的计划）被截掉（示意）。' : '计划在 Memory 里完好无损，读回来只占 1 格。研究可以接着做。'};
 }},
{title: 'CitationAgent 补引用，交付报告', dur: 5000, hold: 3600,
 body: '<p>信息够了，系统退出研究循环，把<b>全部发现</b>交给 <b>CitationAgent</b>（引用代理）。它处理来源文档和研究报告，<b>为每条论断找到具体的引用位置</b>，确保都能追溯到出处。</p><p>带引用的最终研究结果再返回给用户。注意引用是单独一个代理做的，研究代理只管找和写。</p>',
 f: 'report = CitationAgent(draft, documents)',
 shapes: [['输入', '研究报告草稿 + 来源文档'], ['输出', '每条论断都标出处的最终报告']],
 code: 'draft = lead.synthesize(findings)\nreport = citation_agent(draft, documents)\nreturn report   <span class="c"># 带引用，返回用户</span>',
 draw(L, t) {
  const n = [], g = geo(L), Z = g.Z, nar = L.nar;
  userBox(n, g, L, 1, t > .9);
  memBox(n, g, L, .5, {});
  leadBox(n, g, L, t < .3 ? '综合成报告草稿' : '交给 CitationAgent', 1);
  const cells = []; for (let i = DROP; i < 20; i++) cells.push({id: i, ty: SEQ[i], slot: i - DROP}); cells.push({id: 20, ty: 'o', slot: 14});
  leadCells(n, g, L, cells, .9);
  const co = seg(t, 0, .15);
  n.push(bx('C', g.C.x, g.C.y, g.C.w, g.C.h, {label: 'CitationAgent', lcls: 't-mid', sub: '给论断标出处', fill: 's', tint: t > .3 && t < .8 ? .14 : .06, stroke: 's', sw: 1.8, o: co}));
  n.push(bx('R', g.R.x, g.R.y, g.R.w, g.R.h, {label: '最终报告', lcls: 't-mid', sub: '带引用', fill: 'x', tint: t > .8 ? .16 : .05, stroke: 'x', sw: 1.6, o: co}));
  if (nar) n.push(tx('Rru', g.R.x + g.R.w / 2, g.R.y + g.R.h + 18, '→ 返回给用户', 't-sm t-c', null, seg(t, .85, 1)));
  arrows(n, g, L, {ul: .3, lc: co, cr: seg(t, .7, .8), ru: seg(t, .82, .92)});
  /* 文档面板：示意报告 + 引用 */
  const po = seg(t, .1, .25), lines = nar ? 6 : 6, lh2 = nar ? 26 : Math.min(40, (Z.h - 100) / lines);
  n.push(bx('doc', Z.x, Z.y, Z.w, Z.h - (nar ? 0 : 8), {fill: 'bg', stroke: 'line', sw: 1.2, o: po}));
  n.push(tx('docT', Z.x + 14, Z.y + 26, '研究报告（示意）', 't-mid', null, po));
  const ws = [.82, .64, .74, .58, .78, .5];
  for (let i = 0; i < lines; i++) {
    const y = Z.y + 50 + i * lh2, bw = (Z.w - 80) * ws[i];
    n.push(fp('dl' + i, rp(Z.x + 14, y, bw, 10, 3), 'x', po * .35));
    const co2 = seg(t, .35 + i * .06, .45 + i * .06);
    n.push(bx('dc' + i, Z.x + 20 + bw, y - 4, 30, 18, {rx: 4, label: '[' + (i % 3 + 1) + ']', lcls: 't-sm', fill: 's', tint: .25, stroke: 's', sw: 1, o: co2 * po}));
  }
  const sy = Z.y + 50 + lines * lh2 + (nar ? 4 : 10);
  n.push(tx('srcT', Z.x + 14, sy + 14, '来源', 't-sm', null, seg(t, .3, .4)));
  for (let j = 0; j < 3; j++) {
    const sw2 = Math.min(90, (Z.w - 70) / 3 - 8);
    n.push(bx('src' + j, Z.x + 54 + j * (sw2 + 8), sy, sw2, 22, {rx: 5, label: '[' + (j + 1) + '] 文档', lcls: 't-sm', fill: 's', tint: .08, stroke: 's', sw: 1, o: seg(t, .3, .4)}));
  }
  const tu = seg(t, .12, .32);
  if (t > .12 && t < .32) n.push(tok('dtok', along(rLC(g, L), tu), 's', 1, '', 18));
  if (t > .8 && t < .96 && !nar) n.push(tok('rtok', along(rRU(g, L), seg(t, .82, .96)), 'x', 1, '', 18));
  return {nodes: n, ro: t < .35 ? '研究循环结束：草稿和全部来源文档交给 CitationAgent。' : t < .8 ? 'CitationAgent 给每条论断配上具体出处 [1][2][3]（示意）。' : '带引用的最终报告返回给用户。'};
 }},
{title: '为什么有效：主要是花够了 token', dur: 3800, hold: 4200,
 body: '<p>在内部研究评测上，<b>Claude Opus 4 当 Lead + Claude Sonnet 4 当子代理</b>的多智能体系统，比单智能体 Claude Opus 4 <b>高出 90.2%</b>。例如找出标普 500 信息技术板块所有公司的董事会成员：多智能体拆成子任务找到了，单智能体串行搜索又慢又没找到。</p><p>在 BrowseComp 上，<b>3 个因素解释了 95% 的性能方差</b>，其中 <b>token 用量单独解释 80%</b>，另两个是工具调用次数和模型选择。多个独立窗口，等于给并行推理加了容量。</p>',
 f: '性能 ≈ f( token 用量, 工具调用次数, 模型 )',
 shapes: [['多智能体 vs 单智能体', '+90.2%（内部研究评测）'], ['3 个因素', '解释 95% 方差（BrowseComp）'], ['token 用量', '单独解释 80%']],
 code: '<span class="c"># 原文：升级到 Claude Sonnet 4 的收益，</span>\n<span class="c"># 大于在 Claude Sonnet 3.7 上把 token 预算翻倍</span>',
 draw(L, t) {
  const n = [], nar = L.nar, p = L.pad + (nar ? 6 : 20), W = L.W - 2 * p;
  const o1 = seg(t, 0, .2);
  n.push(tx('h1', p, nar ? 28 : 34, '内部研究评测（原文「Benefits」一节）', 't-sm', null, o1));
  const bw = nar ? W : (W - 70) / 2, bh = 60, y1 = nar ? 44 : 50;
  n.push(bx('sa', p, y1, bw, bh, {label: '单智能体', lcls: 't-mid', sub: 'Claude Opus 4', fill: 'x', tint: .06, stroke: 'x', o: o1}));
  const x2 = nar ? p : p + bw + 70, y2 = nar ? y1 + bh + 46 : y1;
  n.push(bx('ma', x2, y2, bw, bh, {label: '多智能体', lcls: 't-mid', sub: 'Opus 4 当 Lead + Sonnet 4 子代理', fill: 'v', tint: .12, stroke: 'v', sw: 2, o: seg(t, .1, .3)}));
  if (nar) n.push(ar('sma', `M${p + 40} ${y1 + bh + 4}V${y2 - 6}`, 'v', seg(t, .1, .3)));
  else n.push(ar('sma', `M${p + bw + 6} ${y1 + bh / 2}H${x2 - 8}`, 'v', seg(t, .1, .3)));
  n.push(tx('pct', nar ? p + 56 : p + bw + 35, nar ? y1 + bh + 29 : y1 - 8, '+90.2%', nar ? 't-big' : 't-big t-c', 'v', seg(t, .2, .35)));
  const y3 = y2 + bh + (nar ? 70 : 92);
  const o3 = seg(t, .35, .5), e = ease(seg(t, .45, .8)), bH = 34;
  n.push(tx('h3', p, y3 - 24, 'BrowseComp 性能方差的解释比例', 't-mid', null, o3));
  n.push(fp('vbg', rp(p, y3, W, bH, 6), 'base', o3));
  n.push(fp('v95', rp(p, y3, W * .95 * e, bH, 6), 'v', o3 * .35));
  n.push(fp('v80', rp(p, y3, W * .8 * Math.min(1, e * 1.19), bH, 6), 'v', o3 * .9));
  n.push(tx('v80t', p + 12, y3 + 22, 'token 用量 80%', 't-mid', 'bg', seg(t, .6, .75)));
  [[0, '0'], [.8, '80%'], [1, '100%']].forEach(([v, s], i) => {
    n.push(ln('vt' + i, `M${p + W * v} ${y3 + bH}v6`, 'ink2', 1.2, o3));
    n.push(tx('vtl' + i, p + W * v, y3 + bH + 22, s, i === 2 ? 't-sm t-e' : i ? 't-sm t-c' : 't-sm', null, o3));
  });
  n.push(ln('vt95', `M${p + W * .95} ${y3 - 6}v6`, 'ink2', 1.2, o3));
  n.push(tx('vtl95', p + W * .95, y3 - 10, '95%', 't-sm t-c', null, o3));
  const y4 = y3 + bH + 50;
  n.push(ln('brk', `M${p + W * .8} ${y4 - 12}V${y4 - 4}H${p + W * .95}V${y4 - 12}`, 'v', 1.4, seg(t, .75, .9)));
  n.push(tx('brkt', p + W * .95, y4 + 14, nar ? '+ 工具调用次数、模型选择' : '80% → 95%：再加上工具调用次数和模型选择', 't-sm t-e', null, seg(t, .75, .9)));
  n.push(tx('up', p, y4 + (nar ? 50 : 52), nar ? '升级到 Sonnet 4 > 在 Sonnet 3.7 上' : '升级到 Claude Sonnet 4 的收益 > 在 Claude Sonnet 3.7 上把 token 预算翻倍', 't-sm', null, seg(t, .85, 1)));
  if (nar) n.push(tx('up2', p, y4 + 70, '把 token 预算翻倍（原文）', 't-sm', null, seg(t, .85, 1)));
  return {nodes: n, ro: '3 个因素合计解释 95% 的方差，token 用量一项就占 80%（BrowseComp，原文）。多智能体之所以有效，主要是把足够多的 token 花在了问题上。'};
 }},
{title: '代价：token 烧得很快', dur: 3600, hold: 4200,
 body: '<p>原文数据：agent 通常比聊天多用约 <b>4 倍</b> token，多智能体系统约 <b>15 倍</b>。所以只有任务价值高到能为性能买单时才划算。</p><p>适合：<b>高度可并行</b>、信息<b>超出单个上下文窗口</b>、要对接<b>大量复杂工具</b>的高价值任务。不适合：所有 agent 必须共享同一上下文、agent 之间依赖很多的任务，比如大多数编程任务。</p>',
 f: 'token：聊天 1× · agent ≈ 4× · 多智能体 ≈ 15×',
 shapes: [['agent', '≈ 4× 聊天'], ['多智能体', '≈ 15× 聊天']],
 code: '',
 draw(L, t) {
  const n = [], nar = L.nar, p = L.pad + (nar ? 6 : 20), W = L.W - 2 * p;
  const LW = nar ? 76 : 120, bwm = W - LW - (nar ? 46 : 60), y0 = nar ? 46 : 56, rh = nar ? 46 : 52;
  n.push(tx('h', p, y0 - 20, 'token 用量（以聊天为 1，原文「Benefits」一节）', 't-sm', null, seg(t, 0, .15)));
  [['聊天', 1, 'x'], ['单个 agent', 4, 'q'], ['多智能体', 15, 'v']].forEach(([s, v, c], i) => {
    const y = y0 + i * rh, e = ease(seg(t, .1 + i * .15, .4 + i * .15)), o = seg(t, .05 + i * .15, .15 + i * .15);
    n.push(tx('bl' + i, p + LW - 10, y + 22, s, 't-mid t-e', null, o));
    n.push(fp('b' + i, rp(p + LW, y + 4, Math.max(3, bwm * v / 15 * e), 28, 5), c, o * .85));
    n.push(tx('bv' + i, p + LW + Math.max(3, bwm * v / 15 * e) + 8, y + 23, (i ? '≈ ' : '') + v + '×', 't-mid', c, seg(t, .3 + i * .15, .4 + i * .15)));
  });
  const fy = y0 + 3 * rh + (nar ? 30 : 40), o = seg(t, .6, .8), o2 = seg(t, .72, .92);
  const fit = ['价值高，付得起 token', '能大量并行', '信息超出单个上下文窗口', '要对接大量复杂工具'];
  const bad = ['所有 agent 要共享同一上下文', 'agent 之间依赖很多', '例：大多数编程任务'];
  const cw = nar ? W : (W - 24) / 2, ch = nar ? 22 + fit.length * 20 : 40 + fit.length * 26;
  const y2 = nar ? fy + ch + 12 : fy, x2 = nar ? p : p + cw + 24;
  n.push(bx('fit', p, fy, cw, ch, {fill: 'v', tint: .06, stroke: 'v', o}));
  n.push(tx('fitT', p + 12, fy + 22, '适合多智能体', 't-mid', 'v', o));
  fit.forEach((s, i) => n.push(tx('fi' + i, p + 12, fy + (nar ? 42 : 50) + i * (nar ? 18 : 26), '· ' + s, 't-sm', null, o)));
  n.push(bx('bad', x2, y2, cw, nar ? 22 + bad.length * 20 : ch, {fill: 'k', tint: .05, stroke: 'k', o: o2}));
  n.push(tx('badT', x2 + 12, y2 + 22, '目前不适合', 't-mid', 'k', o2));
  bad.forEach((s, i) => n.push(tx('ba' + i, x2 + 12, y2 + (nar ? 42 : 50) + i * (nar ? 18 : 26), '· ' + s, 't-sm', null, o2)));
  return {nodes: n, ro: '多智能体 ≈ 15× 聊天的 token（原文）。原文还说：LLM agent 目前还不擅长实时地互相协调、委派，所以依赖多的任务不划算。'};
 }},
{title: '两层并行：研究时间最多缩短 90%', dur: 4600, hold: 4200,
 body: '<p>早期 agent 串行搜索，慢得痛苦。后来加了<b>两层并行</b>：① Lead 并行起 <b>3–5 个</b>子代理；② 每个子代理并行调用 <b>3 个以上</b>工具。原文：复杂查询的研究时间<b>最多缩短 90%</b>（「Parallel tool calling transforms speed and performance」）。</p><p>但目前子代理是<b>同步</b>执行的：Lead 要等这一批全部完成才往下走，会被最慢的那个卡住，Lead 也没法中途引导子代理（原文「Synchronous execution creates bottlenecks」）。</p>',
 f: '串行 27 格 → 并行 3 格（玩具时间单位，示意）',
 shapes: [['第一层', 'Lead 并行起 3–5 个子代理'], ['第二层', '子代理并行调 3+ 个工具'], ['效果', '复杂查询研究时间最多 −90%']],
 code: '<span class="c"># 同步：等这一批全部完成</span>\nresults = await gather(*[s.run() for s in subs])',
 draw(L, t) {
  const n = [], nar = L.nar, p = L.pad + (nar ? 4 : 16), LW = nar ? 0 : 92, x0 = p + LW, W = L.W - p - x0 - (nar ? 4 : 10);
  const u = W / 27, y0 = nar ? 50 : 56, bh = nar ? 16 : 20;
  const o1 = seg(t, 0, .12);
  n.push(tx('sT', nar ? p : p, nar ? y0 - 14 : y0 - 18, '早期：串行搜索（3 个方向 × 3 轮 × 3 次搜索，示意）', 't-sm', null, o1));
  const ns = Math.floor(seg(t, .05, .4) * 27 + 1e-6);
  for (let i = 0; i < 27; i++) n.push(fp('s' + i, rp(x0 + i * u + .5, y0, u - 1.5, bh, 2), ['k', 'o', 's'][Math.floor(i / 9)], i < ns ? .8 : 0));
  if (!nar) n.push(tx('sL', p, y0 + 15, '串行', 't-mid', null, o1));
  const ax = y0 + bh + 18;
  n.push(ln('ax', `M${x0} ${ax}H${x0 + W}`, 'ink2', 1.2, o1));
  [0, 9, 18, 27].forEach((v, i) => { n.push(ln('axt' + i, `M${x0 + v * u} ${ax}v5`, 'ink2', 1.2, o1)); n.push(tx('axl' + i, x0 + v * u, ax + 19, i === 3 ? (nar ? '27' : '27（玩具时间单位）') : String(v), i === 3 ? 't-sm t-e' : i ? 't-sm t-c' : 't-sm', null, o1)); });
  const y1 = ax + (nar ? 62 : 72), o2 = seg(t, .4, .52), pr = seg(t, .5, .8);
  n.push(tx('pT', p, y1 - 16, '现在：Lead 并行起子代理，子代理再并行调工具', 't-sm', null, o2));
  const lh = nar ? 3 * 9 + 8 : 3 * 11 + 10;
  for (let k = 0; k < 3; k++) {
    const yy = y1 + k * (lh + 8);
    if (!nar) n.push(tx('pl' + k, p, yy + lh / 2 + 5, '子代理 ' + (k + 1), 't-sm', null, o2));
    else n.push(tx('pl' + k, x0 + 3 * u + 10, yy + lh / 2 + 5, '子代理 ' + (k + 1) + (k === 2 ? '（2 轮，先完成）' : '（3 轮）'), 't-sm', null, o2));
    for (let r = 0; r < ROUNDS[k]; r++) for (let j = 0; j < 3; j++) {
      const on = pr * 3 >= r + .999 ? 1 : 0;
      n.push(fp('p' + k + r + j, rp(x0 + r * u + .5, yy + j * (nar ? 9 : 11), u - 1.5, nar ? 7 : 9, 2), ['k', 'o', 's'][k], on * .8 * o2));
    }
  }
  const pe = y1 + 3 * (lh + 8) - 8, so = seg(t, .8, .92);
  n.push(ln('bar', `M${x0 + 3 * u} ${y1 - 6}V${pe + 4}`, 'q', 2, so, true));
  n.push(tx('barT', x0 + 3 * u + 8, pe + 20, nar ? '同步：等最慢的子代理' : '同步屏障：Lead 等这一批全部完成（最慢的那个决定何时继续）', 't-sm', 'q', so));
  const ry = pe + (nar ? 62 : 70), ro2 = seg(t, .88, 1);
  n.push(tx('res', p, ry, '原文：复杂查询的研究时间最多缩短 90%', 't-mid', 'v', ro2));
  n.push(tx('res2', p, ry + 22, nar ? '（格子长度只是示意）' : '（上面的格子和时间单位只是示意，90% 来自原文）', 't-sm', null, ro2));
  return {nodes: n, ro: '同样 27 次搜索（示意）：串行要 27 个时间单位；两层并行后只要 3 个。Lead 等最慢的子代理（3 轮）完成才继续。'};
 }},
{title: '对比 01 篇：编排者-执行者工作流', dur: 4600, hold: 5000,
 body: '<p>《Building effective agents》里的<b>编排者-执行者（orchestrator-workers）工作流</b>：一个中央 LLM 动态拆分任务、委派给 worker LLM、再综合结果。子任务不预先定义，由编排者根据输入决定，但整体仍是<b>预定义代码路径</b>编排的工作流（workflow）。</p><p>Research 系统把它推成了 <b>agent</b>：每个子代理自己循环调用工具、有独立窗口；Lead 能<b>决定要不要再来一轮</b>；外加 Memory 保住计划、CitationAgent 补引用。</p>',
 f: 'workflow：拆分 → 委派 → 综合（一轮） &nbsp;vs&nbsp; agent：循环到够了为止',
 shapes: [['01 篇 worker', '图里是单次 LLM 调用'], ['06 篇子代理', '多轮工具循环 + 交错思考'], ['06 篇新增', 'Memory、CitationAgent、继续/退出判断']],
 code: '<span class="c"># 01：workflow（单轮）</span>\nsubtasks = orchestrator(x); y = synth([llm(s) for s in subtasks])\n<span class="c"># 06：agent（循环）</span>\nwhile not lead.enough(): findings += run_parallel(lead.refine())',
 draw(L, t) {
  const n = [], nar = L.nar, p = L.pad + (nar ? 4 : 14);
  const W = L.W - 2 * p, cw = nar ? W : (W - 30) / 2, chH = nar ? 290 : L.H - 40;
  const A = {x: p, y: 14}, B = nar ? {x: p, y: 14 + chH + 14} : {x: p + cw + 30, y: 14};
  const oA = seg(t, 0, .3), oB = seg(t, .35, .65);
  /* ---- 左：01 工作流 ---- */
  const bh = nar ? 30 : 36;
  const colA = [A.x + 12, A.x + cw - 12];
  n.push(tx('aT', A.x, A.y + 16, '01 · Orchestrator-workers 工作流', 't-mid', 'x', oA));
  const cx = A.x + cw / 2, ya = A.y + (nar ? 30 : 40), gap = nar ? 22 : 34, ww = Math.min(150, cw - 40);
  const node = (k, y, lab, col, w) => n.push(bx(k, cx - (w || ww) / 2, y, w || ww, bh, {label: lab, lcls: 't-sm', fill: col, tint: .08, stroke: col, sw: 1.4, o: oA}));
  node('a0', ya, 'In', 'x', 70);
  node('a1', ya + bh + gap, 'Orchestrator', 'q');
  const wy = ya + 2 * (bh + gap), wwid = Math.min(80, (cw - 40) / 3 - 8);
  for (let j = 0; j < 3; j++) {
    const xx = cx + (j - 1) * (wwid + 10) - wwid / 2;
    n.push(bx('aw' + j, xx, wy, wwid, bh, {label: 'LLM 调用', lcls: 't-sm', fill: 'v', tint: .08, stroke: 'v', sw: 1.2, o: oA}));
    n.push(ar('awa' + j, `M${cx} ${ya + 2 * bh + gap + 4}L${xx + wwid / 2} ${wy - 5}`, 'ink2', oA));
    n.push(ar('awb' + j, `M${xx + wwid / 2} ${wy + bh + 4}L${cx} ${wy + bh + gap - 5}`, 'ink2', oA));
  }
  node('a3', wy + bh + gap, 'Synthesizer', 'q');
  node('a4', wy + 2 * (bh + gap), 'Out', 'x', 70);
  n.push(ar('aa0', `M${cx} ${ya + bh + 4}V${ya + bh + gap - 5}`, 'ink2', oA));
  n.push(ar('aa4', `M${cx} ${wy + 2 * bh + gap + 4}V${wy + 2 * bh + 2 * gap - 5}`, 'ink2', oA));
  n.push(tx('aN', A.x, wy + 3 * bh + 2 * gap + 22, '一轮：拆分 → 委派 → 综合', 't-sm', null, oA));
  /* ---- 右：06 Research ---- */
  n.push(tx('bT', B.x, B.y + 16, '06 · Research 多智能体系统', 't-mid', 'v', oB));
  const by = B.y + (nar ? 30 : 40), lw2 = Math.min(150, cw * .46);
  n.push(bx('bL', B.x, by + bh + gap, lw2, bh + 14, {label: 'LeadResearcher', lcls: 't-sm', sub: '判断：继续 / 退出', fill: 'q', tint: .08, stroke: 'q', sw: 1.6, o: oB}));
  n.push(bx('bM', B.x, by, lw2, bh, {label: 'Memory（计划）', lcls: 't-sm', fill: 'o', tint: .1, stroke: 'o', sw: 1.4, o: oB}));
  n.push(ar('bLM', `M${B.x + lw2 / 2} ${by + bh + gap - 4}V${by + bh + 5}`, 'o', oB));
  const sx = B.x + lw2 + 28, sw2 = cw - lw2 - 28, sh = nar ? 30 : 34;
  for (let j = 0; j < 3; j++) {
    const yy = by + j * (sh + 10);
    n.push(bx('bs' + j, sx, yy, sw2, sh, {label: '子代理 ' + (j + 1), lcls: 't-sm', fill: 'v', tint: .08, stroke: 'v', sw: 1.2, dash: true, o: oB}));
    n.push({t: 'path', k: 'bsl' + j, d: `M${sx + sw2 - 22} ${yy + sh / 2 - 6}a7 7 0 1 1 -1 0`, cls: 'pth', stroke: 'v', sw: 1.4, mk: 'v', o: oB * seg(t, .6, .8)});
    n.push(ln('bsa' + j, `M${B.x + lw2 + 4} ${by + bh + gap + (bh + 14) / 2}L${sx - 5} ${yy + sh / 2}`, 'ink2', 1.2, oB));
  }
  const ly = by + bh + gap + bh + 14;
  n.push({t: 'path', k: 'bLoop', d: `M${B.x + 24} ${ly + 4}C${B.x + 24} ${ly + 30},${B.x + lw2 - 24} ${ly + 30},${B.x + lw2 - 24} ${ly + 6}`, cls: 'pth', stroke: 'q', sw: 1.6, mk: 'q', o: oB * seg(t, .6, .8)});
  n.push(tx('bLoopT', B.x + lw2 / 2, ly + 44, '不够就再来一轮', 't-sm t-c', 'q', oB * seg(t, .6, .8)));
  const cy2 = ly + (nar ? 58 : 68);
  n.push(bx('bC', B.x, cy2, lw2, bh, {label: 'CitationAgent', lcls: 't-sm', fill: 's', tint: .1, stroke: 's', sw: 1.4, o: oB}));
  n.push(bx('bR', sx, cy2, sw2, bh, {label: '带引用的报告', lcls: 't-sm', fill: 'x', tint: .08, stroke: 'x', sw: 1.2, o: oB}));
  n.push(ar('bCR', `M${B.x + lw2 + 4} ${cy2 + bh / 2}H${sx - 5}`, 's', oB));
  const ny = cy2 + bh + (nar ? 24 : 30), oN = seg(t, .7, .95);
  const notes = nar ? ['子代理 = 循环调用工具的 agent', '各有独立上下文窗口'] : ['子代理 = 自己循环调用工具的 agent（圈形箭头）', '每个有独立的上下文窗口', '多了 Memory 与 CitationAgent'];
  notes.forEach((s, i) => n.push(tx('bn' + i, B.x, ny + i * 20, s, 't-sm', null, oN)));
  return {nodes: n, ro: '形状相似（拆分 → 并行 → 汇总），区别在于：06 篇的执行者本身就是 agent，编排者在循环里决定何时结束。'};
 }}
];
VZ.player({steps, layout, state: {}});
