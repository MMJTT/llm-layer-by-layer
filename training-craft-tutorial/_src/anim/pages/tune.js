/* ---------- the toy problem: 1 → 16 (tanh) → 1 MLP fitting y = sin(1.6x) + 0.25x on 48 points ---------- */
const NH = 16, ND = 48, SEED = 3, DSEED = 11;
const XS = Array.from({length: ND}, (_, i) => -2.5 + 5 * i / (ND - 1));
const YS = XS.map(x => Math.sin(1.6 * x) + 0.25 * x);
const YBAD = XS.map(() => 8);                                  /* the injected "bad batch": every label = 8 */
const XG = Array.from({length: 41}, (_, i) => -2.5 + 5 * i / 40);
function init(seed) {
  const r = RNG(seed);
  return {w1: Array.from({length: NH}, () => gauss(r) * 1.2), b1: Array.from({length: NH}, () => gauss(r) * 0.8),
    w2: Array.from({length: NH}, () => gauss(r) / Math.sqrt(NH)), b2: 0};
}
function fwd(p, x) { let y = p.b2; for (let j = 0; j < NH; j++) y += p.w2[j] * Math.tanh(p.w1[j] * x + p.b1[j]); return y; }
function lossAll(p) { let s = 0; for (let i = 0; i < ND; i++) { const d = fwd(p, XS[i]) - YS[i]; s += d * d; } return s / ND; }
function grad(p, idx, ys) {
  const g = {w1: Array(NH).fill(0), b1: Array(NH).fill(0), w2: Array(NH).fill(0), b2: 0};
  for (const i of idx) {
    const x = XS[i], h = []; let y = p.b2;
    for (let j = 0; j < NH; j++) { h[j] = Math.tanh(p.w1[j] * x + p.b1[j]); y += p.w2[j] * h[j]; }
    const dy = 2 * (y - ys[i]) / idx.length;
    g.b2 += dy;
    for (let j = 0; j < NH; j++) { g.w2[j] += dy * h[j]; const dh = dy * p.w2[j] * (1 - h[j] * h[j]); g.w1[j] += dh * x; g.b1[j] += dh; }
  }
  return g;
}
const gnorm = g => Math.sqrt(g.b2 * g.b2 + [...g.w1, ...g.b1, ...g.w2].reduce((s, v) => s + v * v, 0));
function sgdStep(p, g, lr, clip) {
  const n = gnorm(g), sc = clip && n > clip ? clip / n : 1;          /* clip_grad_norm_: g ← g·min(1, c/‖g‖) */
  p.b2 -= lr * sc * g.b2;
  for (let j = 0; j < NH; j++) { p.w1[j] -= lr * sc * g.w1[j]; p.b1[j] -= lr * sc * g.b1[j]; p.w2[j] -= lr * sc * g.w2[j]; }
  return n;
}
function train(o) {
  const bs = o.bs || 8, steps = o.steps || 300, p = init(SEED), r = RNG(DSEED);
  const loss = [lossAll(p)], gn = [], lrs = [], fits = o.snap ? [XG.map(x => fwd(p, x))] : null;
  let div = -1;
  for (let s = 0; s < steps; s++) {
    const lr = o.lrFn ? o.lrFn(s) : o.lr;
    const idx = Array.from({length: bs}, () => Math.floor(r() * ND));
    const g = grad(p, idx, s === o.inject ? YBAD : YS);
    if (s === o.inject) { for (const k of ['w1', 'b1', 'w2']) g[k] = g[k].map(v => v * 5); g.b2 *= 5; }
    gn.push(sgdStep(p, g, lr, o.clip || 0)); lrs.push(lr);
    const l = lossAll(p); loss.push(l);
    if (o.snap) fits.push(XG.map(x => fwd(p, x)));
    if (!isFinite(l) || l > 1e6) { div = s + 1; break; }
  }
  return {loss, gn, lrs, fits, div};
}
const tailMean = (a, n = 50) => a.slice(-n).reduce((s, v) => s + v, 0) / n;

/* ---------- every number below is computed here, at load, with fixed seeds ---------- */
const STEPS = 300;
const PAN = [0.003, 0.02, 0.08, 0.15, 0.17, 0.3];                          /* the six learning rates of steps 2–4 */
const PCOL = ['x', 'q', 'v', 'o', 'k', 's'];
const PRUN = PAN.map(lr => train({lr, snap: true}));
const PCAT = PRUN.map((R, k) => {
  if (R.div > 0) return '发散：NaN';
  const pk = Math.max(...R.loss.slice(3));
  if (pk > 15) return '太大：剧烈震荡';
  if (pk > R.loss[0]) return '偏大：先冲高';
  const f = tailMean(R.loss);
  return f > 0.1 ? '太小：几乎不动' : f > 0.02 ? '偏小：慢' : '合适：快速下降';
});
const GRID = Array.from({length: 17}, (_, k) => 0.002 * Math.pow(200, k / 16));
const GRUN = GRID.map(lr => train({lr}));
const GVAL = GRUN.map(R => R.div > 0 ? null : tailMean(R.loss));
const GBEST = GVAL.reduce((b, v, i) => v != null && (b < 0 || v < GVAL[b]) ? i : b, -1);
const GGOOD = GVAL.map((v, i) => v != null && v <= GVAL[GBEST] * 1.5);
const GLO = GGOOD.indexOf(true), GHI = GGOOD.lastIndexOf(true);
const GEDGE = GVAL.findIndex(v => v == null);
/* LR range test: lr grows exponentially from 1e-5 to 1 in 240 steps, stop when loss explodes */
const RT_LO = 1e-5, RT_HI = 1, RT_S = 240;
const RTR = train({steps: RT_S, lrFn: s => RT_LO * Math.pow(RT_HI / RT_LO, s / (RT_S - 1))});
const RT_LR = RTR.lrs, RT_RAW = RTR.loss.slice(1);
const RT_SM = (() => { let a = 0; return RT_RAW.map((v, i) => { a = .9 * a + .1 * v; return a / (1 - Math.pow(.9, i + 1)); }); })();
const RT_MIN = RT_SM.reduce((b, v, i) => v < RT_SM[b] ? i : b, 0);
const RT_LIM = (() => { for (let i = RT_MIN; i < RT_SM.length; i++) if (RT_SM[i] > 4 * RT_SM[RT_MIN]) return i; return RT_SM.length; })();
const RT_SL = RT_SM.map((v, i) => i === 0 || i === RT_SM.length - 1 ? 0 : (RT_SM[i + 1] - RT_SM[i - 1]) / (Math.log10(RT_LR[i + 1]) - Math.log10(RT_LR[i - 1])));
const RT_STEEP = (() => { let b = 5; for (let i = 5; i < RT_LIM - 5; i++) if (RT_SL[i] < RT_SL[b]) b = i; return b; })();
/* batch size: same lr 0.05, same budget of 2400 samples */
const BLR = 0.05, BUDGET = 2400, BSS = [2, 8, 32], BCOL = ['q', 'v', 'k'];
const BRUN = BSS.map(bs => train({lr: BLR, bs, steps: BUDGET / bs}));
/* gradient clipping: lr 0.05, bs 8; at step 120 a bad batch (all labels = 8, gradient ×5) */
const CLR = 0.05, CINJ = 120, CC = 1.0;
const CRUN = [train({lr: CLR, inject: CINJ}), train({lr: CLR, inject: CINJ, clip: CC})];
const CNORM = CRUN[0].gn.slice(0, CINJ).slice().sort((a, b) => a - b)[Math.floor(CINJ / 2)];
const E = (v, d = 1) => {                                                         /* 0.0123 → 1.2e-2 */
  if (v == null || !isFinite(v)) return 'NaN';
  const s = v.toExponential(d).replace('e-', 'e−').replace('e+', 'e'); return s;
};
const G3 = v => v >= 0.1 ? F(v, 3) : E(v, 1);
const lrS = v => v >= 0.01 ? String(+v.toPrecision(2)) : E(v, 0);
const log = Math.log10;

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(600, Math.min(700, W * 1.7))) : Math.round(Math.max(500, Math.min(600, W * 0.64)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- small builders (same style as llm-animations / advanced-topics pages) ---------- */
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const cross = (k, x, y, r, c, o) => ({t: 'path', k, d: `M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}`, cls: 'pth', stroke: c, sw: 3, o});
const rectD = (x, y, w, h) => `M${x} ${y}H${x + w}V${y + h}H${x}Z`;
const polyD = pts => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');
function axes(k, bx, xr, yr, o = {}) {
  const X = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${bx.y + bx.h}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, X(v), bx.y + bx.h + 19, o.xf ? o.xf(v) : String(v), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 5, o.yf ? o.yf(v) : String(v), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, bx.y + bx.h - 8, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 4, o.yn, 't-sm'));
  return {X, Y, n};
}
const p10 = v => '10^{' + (v < 0 ? '−' + (-v) : v) + '}';
/* a loss series → screen points on a log-y plot; values above the frame are pinned to the top */
function seriesPts(P, xs, ys, yr, nmax) {
  const pts = []; let out = -1;
  for (let i = 0; i < Math.min(nmax, ys.length); i++) {
    const v = ys[i];
    if (!isFinite(v) || v > 1e6) { pts.push([P.X(xs[i]), P.Y(yr[1])]); out = i; break; }   /* overflow: the run is over */
    pts.push([P.X(xs[i]), P.Y(Math.max(yr[0], Math.min(yr[1], log(v))))]);                /* a spike above the frame is pinned to the top */
  }
  return {pts, out};
}
/* six small panels: 3×2 on a laptop, 2×3 on a phone */
function cellBox(L, k) {
  const nar = L.nar, cols = nar ? 2 : 3, rows = nar ? 3 : 2;
  const top = nar ? 50 : 52, bot = nar ? 8 : 10, gx = nar ? 10 : 22, gy = nar ? 14 : 18;
  const cw = (L.W - 2 * L.pad - (cols - 1) * gx) / cols, ch = (L.H - top - bot - (rows - 1) * gy) / rows;
  const c = k % cols, r = Math.floor(k / cols), x0 = L.pad + c * (cw + gx), y0 = top + r * (ch + gy);
  const ml = nar ? 34 : 40;
  return {x0, y0, cw, ch, x: x0 + ml, y: y0 + 30, w: cw - ml - 8, h: ch - 30 - 24};
}
const LY = [-3, 1.2];                                     /* log10 loss range of the panels */
function lossPanel(n, L, k, upto, o = {}) {
  const c = cellBox(L, k), R = PRUN[k], col = PCOL[k];
  const P = axes('pa' + k, c, [0, STEPS], LY, {xt: L.nar ? [0, 300] : [0, 150, 300], yt: [-3, -1, 1], yf: p10});
  n.push(...P.n);
  n.push(tx('pt' + k, c.x0 + 4, c.y0 + 14, 'η = ' + PAN[k], 't-ttl', col));
  const xs = R.loss.map((_, i) => i), S = seriesPts(P, xs, R.loss, LY, Math.floor(upto * STEPS) + 1);
  n.push(line('pc' + k, polyD(S.pts), col, 2.2));
  if (S.out >= 0) n.push(cross('px' + k, S.pts[S.pts.length - 1][0], S.pts[S.pts.length - 1][1], 7, 'k'));
  if (o.cat) {
    n.push(tx('pg' + k, c.x0 + c.cw - 6, c.y0 + 14, L.nar ? PCAT[k].split('：')[0] : PCAT[k], 't-sm t-e', col, o.cat));
    const last = R.div > 0 ? `第 ${R.div} 步溢出` : `末 50 步 ${G3(tailMean(R.loss))}`;
    n.push(tx('pf' + k, c.x + c.w, c.y + 14, last, 't-sm t-e', R.div > 0 ? 'k' : null, o.cat));
  }
  return P;
}
function fitPanel(n, L, k, s) {
  const c = cellBox(L, k), R = PRUN[k], col = PCOL[k], yr = [-2.4, 2.4];
  const P = axes('pa' + k, c, [-2.6, 2.6], yr, {xt: [-2, 0, 2], yt: [-2, 0, 2]});
  n.push(...P.n);
  n.push(tx('pt' + k, c.x0 + 4, c.y0 + 14, 'η = ' + PAN[k], 't-ttl', col));
  for (let i = 0; i < ND; i += 2) n.push(dotN('pd' + k + '_' + i, P.X(XS[i]), P.Y(YS[i]), 2.6, 'ink2', .75));
  const si = Math.min(s, R.fits.length - 1), f = R.fits[si];
  const ok = f.every(isFinite) && Math.max(...f.map(Math.abs)) < 50;
  const pts = XG.map((x, i) => [P.X(x), P.Y(Math.max(yr[0], Math.min(yr[1], f[i])))]);
  n.push(line('pc' + k, polyD(pts), col, 2.4, ok ? 1 : 0));
  n.push(tx('pg' + k, c.x0 + c.cw - 6, c.y0 + 14, ok ? `第 ${si} 步` : (si >= R.fits.length - 1 && R.div > 0 ? '参数已是 NaN / ∞' : `第 ${si} 步：飞出画框`), 't-sm t-e', ok ? null : 'k'));
  return P;
}
/* the single big plot used by steps 5–10 */
function bigBox(L) {
  const nar = L.nar;
  const x = L.pad + (nar ? 42 : 66), y = nar ? 76 : 70;
  return {x, y, w: L.W - L.pad - x - (nar ? 12 : 30), h: L.H - y - (nar ? 86 : 70)};
}
const UX = [log(GRID[0]) - 0.12, log(GRID[GRID.length - 1]) + 0.12], UY = [-2.7, 0];
function uPlot(n, L, upto, o = {}) {
  const bx = bigBox(L);
  const P = axes('u', bx, UX, UY, {xt: [-2, -1], xf: p10, yt: [-2, -1], yf: p10, xn: '学习率 η（对数轴）', yn: '最后 50 步的平均 loss（对数轴）'});
  n.push(...P.n);
  if (o.band) {
    const x0 = P.X(log(GRID[GLO]) - 0.06), x1 = P.X(log(GRID[GHI]) + 0.06);
    n.push(fp('ugb', rectD(x0, bx.y, x1 - x0, bx.h), 'v', .12 * o.band));
    n.push(tx('ugt', (x0 + x1) / 2, bx.y + 16, '好区间', 't-sm t-c', 'v', o.band));
    n.push(tx('ugt2', (x0 + x1) / 2, bx.y + 33, '≤ 最优 × 1.5', 't-sm t-c', 'v', o.band));
    const xe = P.X(log(GRID[GEDGE]) - 0.06);
    n.push(fp('ueb', rectD(xe, bx.y, bx.x + bx.w - xe, bx.h), 'k', .10 * o.band));
    n.push(tx('uet', (xe + bx.x + bx.w) / 2, bx.y + 40, '发散', 't-sm t-c', 'k', o.band));
  }
  const pts = [];
  GRID.forEach((lr, i) => {
    const a = seg(upto, i / GRID.length, (i + 0.6) / GRID.length);
    if (a <= 0) return;
    const x = P.X(log(lr));
    if (GVAL[i] == null) n.push(cross('ux' + i, x, P.Y(UY[1]) + 8, 7, 'k', a));
    else { const y = P.Y(log(GVAL[i])); pts.push([x, y]); n.push(dotN('ud' + i, x, y, i === GBEST && o.band ? 8 : 5.5, i === GBEST && o.band ? 'o' : 'x', a)); }
  });
  if (pts.length > 1) n.push(line('ul', polyD(pts), 'x', 1.6, .7));
  return P;
}
function rtPlot(n, L, upto, o = {}) {
  const bx = bigBox(L), yr = [-1.3, 0.35];
  const P = axes('r', bx, [-5.1, 0.1], yr, {xt: [-5, -4, -3, -2, -1, 0], xf: p10, yt: [-1, -0.5, 0], yf: v => F(Math.pow(10, v), v < -0.7 ? 2 : 1), xn: '这一步的学习率 η（对数轴）', yn: '训练 loss（对数轴）'});
  n.push(...P.n);
  if (o.band) {
    const x0 = P.X(log(GRID[GLO]) - 0.06), x1 = P.X(log(GRID[GHI]) + 0.06);
    n.push(fp('rgb', rectD(x0, bx.y, x1 - x0, bx.h), 'v', .12 * o.band));
    n.push(tx('rgt', x0 - 6, bx.y + 34, 'U 形好区间', 't-sm t-e', 'v', o.band));
  }
  const nmax = Math.floor(upto * RT_LR.length);
  const xs = RT_LR.map(log);
  const raw = seriesPts(P, xs, RT_RAW, yr, nmax), sm = seriesPts(P, xs, RT_SM, yr, nmax);
  n.push(line('rraw', polyD(raw.pts), 'x', 1, .35));
  n.push(line('rsm', polyD(sm.pts), 'q', 2.6));
  const lp = sm.pts[sm.pts.length - 1];
  if (lp && (sm.out >= 0 || (RTR.div > 0 && nmax >= RT_LR.length))) n.push(cross('rx', lp[0], lp[1] + 8, 7, 'k'));
  return P;
}

/* ---------- steps ---------- */
const PANTXT = PAN.map((lr, k) => `η = ${lr}：${PCAT[k]}`).join('；');
const steps = [
{title: '任务：一个小 MLP 拟合一条曲线', dur: 2400, hold: 2600,
 body: `<p>整段动画都在浏览器里<b>真的训练</b>同一个小网络：1 → 16（tanh）→ 1 的 MLP，拟合 48 个点上的 y = sin(1.6x) + 0.25x。优化器是最朴素的 SGD，每步随机抽 <b>8 个点</b>（batch = 8）。</p><p>灰点是数据，蓝线是<b>初始化时</b>网络的输出（固定种子）。接下来只改学习率 η，其余全部相同：同一个初始化、同一串随机 batch。</p>`,
 f: 'θ ← θ − η · ∇<sub>θ</sub> L<sub>batch</sub>(θ)',
 shapes: [['x, y', '48 个点'], ['w1, b1, w2', '[16] 各一份'], ['b2', '标量'], ['参数量', '49']],
 code: 'h = tanh(w1 * x + b1)          <span class="c"># [16]</span>\ny = w2 @ h + b2\nL = mean((y - target) ** 2)    <span class="c"># MSE，8 个点的平均</span>\nθ -= lr * grad(L, θ)           <span class="c"># 普通 SGD</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = nar ? {x: L.pad + 30, y: 230, w: L.W - 2 * L.pad - 40, h: L.H - 300} : {x: L.pad + 280, y: 70, w: L.W - 2 * L.pad - 310, h: L.H - 140};
  const P = axes('fa', bx, [-2.6, 2.6], [-2.4, 2.4], {xt: [-2, -1, 0, 1, 2], yt: [-2, 0, 2], xn: 'x'});
  n.push(...P.n);
  for (let i = 0; i < ND; i++) n.push(dotN('fd' + i, P.X(XS[i]), P.Y(YS[i]), 3.4, 'ink2', seg(t, i / ND * .5, i / ND * .5 + .1)));
  const f0 = PRUN[0].fits[0];
  n.push(line('f0', polyD(XG.map((x, i) => [P.X(x), P.Y(f0[i])])), 'q', 2.6, seg(t, .55, .8)));
  n.push(tx('f0l', P.X(-2.4), P.Y(f0[1]) - 12, '初始化时的输出', 't-sm', 'q', seg(t, .55, .8)));
  /* network diagram */
  const dx = nar ? L.pad + 20 : L.pad + 10, dy = nar ? 58 : 110, dw = nar ? L.W - 2 * L.pad - 40 : 230;
  const cy = nar ? dy + 70 : dy + 150;
  n.push({t: 'box', k: 'nx', x: dx, y: cy - 22, w: 46, h: 44, label: 'x', lcls: 't-big sm', fill: 'x', tint: .1, stroke: 'x'});
  n.push({t: 'box', k: 'nh', x: dx + dw / 2 - 40, y: cy - (nar ? 50 : 90), w: 80, h: nar ? 100 : 180, label: '16 个', sub: 'tanh', fill: 'q', tint: .1, stroke: 'q'});
  n.push({t: 'box', k: 'ny', x: dx + dw - 46, y: cy - 22, w: 46, h: 44, label: 'y', lcls: 't-big sm', fill: 'o', tint: .1, stroke: 'o'});
  n.push({t: 'path', k: 'na1', d: `M${dx + 50} ${cy}L${dx + dw / 2 - 46} ${cy}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: 'na2', d: `M${dx + dw / 2 + 44} ${cy}L${dx + dw - 52} ${cy}`, cls: 'arr', mk: 'ink2'});
  n.push(tx('nt', dx + dw / 2, nar ? dy - 18 : dy - 30, '1 → 16 → 1 的 MLP，49 个参数', 't-sm t-c'));
  return {nodes: n, ro: `初始化时在全部 48 个点上的 MSE = <b>${F(PRUN[0].loss[0], 3)}</b>。目标函数的取值范围约 −1.6 ～ 1.6。`};
 }},
{title: '6 个学习率同时开训', dur: 4200, hold: 2800,
 body: `<p>同一个初始化、同一串 batch，只换 η，各训 300 步。每个小图是<b>全部 48 个点上的 loss</b>（对数纵轴）随步数的变化。</p><p>看曲线怎么长出来：η 太小时几乎是一条缓坡；η 合适时前几十步就掉了一个数量级；η 再大，曲线开始出现尖刺；最右下角的那条在几步之内冲出画框。</p>`,
 f: 'loss<sub>t</sub> = (1/48) Σ<sub>i</sub> (f<sub>θ<sub>t</sub></sub>(x<sub>i</sub>) − y<sub>i</sub>)<sup>2</sup>',
 shapes: [['η', PAN.join(', ')], ['步数', '300'], ['batch', '8']],
 code: '<span class="c"># notebook 2.2 节的同一件事（微型 MiniMind）：</span>\nLRS = [1e-4, 3e-4, 1e-3, ..., 0.5, 1.0]\ngrid = {lr: train(lr) for lr in LRS}',
 draw(L, t) {
  const n = [], u = ease(seg(t, 0, 1));
  for (let k = 0; k < 6; k++) lossPanel(n, L, k, u);
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, '训练 loss（对数轴）vs 步数', 't-mid t-c'));
  const s = Math.floor(u * STEPS);
  return {nodes: n, ro: `第 <b>${s}</b> 步：` + PRUN.map((R, k) => `η=${PAN[k]} → ${R.div > 0 && s >= R.div ? 'NaN' : G3(R.loss[Math.min(s, R.loss.length - 1)])}`).join('，')};
 }},
{title: '读懂四种形态：慢、好、抖、炸', dur: 1600, hold: 3200,
 body: `<p>同样 300 步，结局完全不同：</p><p><b>太小</b>（${PAN[0]}）：每步走得太短，300 步后 loss 还在 ${G3(tailMean(PRUN[0].loss))}；<b>合适</b>（${PAN[2]}）：最快降到 ${G3(tailMean(PRUN[2].loss))}；<b>太大</b>（${PAN[3]}、${PAN[4]}）：前几步就冲高到 ${F(Math.max(...PRUN[3].loss.slice(1, 20)), 1)} 和 ${F(Math.max(...PRUN[4].loss.slice(1, 20)), 1)}，之后虽然降下来但一直带尖刺；<b>发散</b>（${PAN[5]}）：第 ${PRUN[5].div} 步 loss 溢出，参数变成无穷大，再也回不来（红色 ×）。</p><p>注意 η = ${PAN[3]} 和 ${PAN[4]} 只差一点，后者的尖刺高得多：<b>越靠近发散边界，训练越像在走钢丝</b>。</p>`,
 f: '太小 → 慢；合适 → 快；太大 → 震荡；更大 → 发散',
 shapes: [['判定', '最后 50 步平均 loss；或出现 NaN / ∞']],
 code: 'def unstable(h):   <span class="c"># notebook 2.2 节的判据</span>\n    return (not all(map(math.isfinite, h["loss"]))) \\\n        or max(h["loss"][10:]) > h["loss"][0]',
 draw(L, t) {
  const n = [];
  for (let k = 0; k < 6; k++) lossPanel(n, L, k, 1, {cat: seg(t, .1 + k * .1, .3 + k * .1)});
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, '同样 300 步，四种结局', 't-mid t-c'));
  return {nodes: n, ro: PANTXT};
 }},
{title: '每个学习率学到了什么函数', dur: 4200, hold: 2800,
 body: `<p>换个角度看同样 6 次训练：每个小图画数据点（灰）和网络当前的输出曲线，随训练步数动起来。</p><p>η 太小时曲线还没「弯」过来；合适的 η 很快贴住数据；太大的 η 曲线在前几步上下乱甩；发散的那个在第 ${PRUN[5].div} 步之后参数已经是无穷大，画不出来了。</p>`,
 f: 'f<sub>θ</sub>(x) = w<sub>2</sub> · tanh(w<sub>1</sub> x + b<sub>1</sub>) + b<sub>2</sub>',
 shapes: [['画的点', '41 个等距 x 上的 f(x)']],
 code: 'fits[s] = [fwd(p, x) for x in XG]   <span class="c"># 每一步都记下来</span>',
 draw(L, t) {
  const n = [], s = Math.round(ease(seg(t, 0, 1)) * STEPS);
  for (let k = 0; k < 6; k++) fitPanel(n, L, k, s);
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, `第 ${s} 步时网络的输出`, 't-mid t-c'));
  return {nodes: n, ro: `第 <b>${s}</b> 步。` + (s >= 20 ? `η = ${PAN[2]} 已经基本贴住数据；η = ${PAN[0]} 的曲线还很平。` : '前 20 步：大学习率的曲线在上下乱甩。')};
 }},
{title: '扫一遍：最终 loss vs 学习率', dur: 3800, hold: 2800,
 body: `<p>把「训练 300 步、看最后 50 步的平均 loss」这件事，在 ${GRID[0]} 到 ${GRID[GRID.length - 1]} 之间按<b>对数等距</b>取 ${GRID.length} 个学习率各做一次，每个学习率得到一个点。</p><p>从左往右：loss 先一路下降（学习率越大走得越快），到底部后变平，再往右突然断崖：从 η ≈ ${lrS(GRID[GEDGE])} 开始全部发散（红色 ×）。</p>`,
 f: 'η<sub>k</sub> = 0.002 × 200<sup>k/16</sup>, &nbsp; k = 0…16',
 shapes: [['GRID', String(GRID.length) + ' 个 η'], ['每个点', '一次 300 步训练']],
 code: 'GRID = [0.002 * 200 ** (k / 16) for k in range(17)]\nval = [tail_mean(train(lr).loss) for lr in GRID]',
 draw(L, t) {
  const n = [];
  uPlot(n, L, ease(seg(t, 0, .95)));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, '「最终 loss vs 学习率」', 't-mid t-c'));
  const shown = Math.min(GRID.length, Math.floor(ease(seg(t, 0, .95)) * GRID.length + 0.4));
  return {nodes: n, ro: GRID.slice(0, shown).map((lr, i) => `${lrS(lr)}: ${GVAL[i] == null ? 'NaN' : G3(GVAL[i])}`).join('，')};
 }},
{title: '读 U 形：最优点、好区间、发散边界', dur: 2000, hold: 3400,
 body: `<p><b>最优</b> η* ≈ ${lrS(GRID[GBEST])}（橙点，loss ${G3(GVAL[GBEST])}）。<b>好区间</b>：loss 不超过最优 1.5 倍的范围是 ${lrS(GRID[GLO])} ～ ${lrS(GRID[GHI])}，底部又宽又平。</p><p><b>发散边界</b>：${lrS(GRID[GEDGE])}。最优点只比边界小 ${F(GRID[GEDGE] / GRID[GBEST], 1)} 倍，好区间的右端几乎贴着悬崖：<b>宁可偏左，不要偏右</b>。左边是慢一点，右边是随时会炸。</p><p>notebook 2.2 节在微型 MiniMind 上得到同样的形状（最优 1e-2，0.2 开始失稳）。</p>`,
 f: 'η* = argmin<sub>η</sub> loss(η), &nbsp; 好区间 = { η : loss(η) ≤ 1.5 · loss(η*) }',
 shapes: [['η*', lrS(GRID[GBEST])], ['好区间', `${lrS(GRID[GLO])} ～ ${lrS(GRID[GHI])}`], ['边界', lrS(GRID[GEDGE])]],
 code: 'best_lr = min(LRS, key=lambda lr: grid[lr]["val"])\nedge = min(lr for lr in LRS if unstable(grid[lr]))\ngood = [lr for lr in LRS if grid[lr]["val"] <= best_val * 1.05]',
 draw(L, t) {
  const n = [], a = ease(seg(t, .1, .7));
  const P = uPlot(n, L, 1, {band: a});
  const bx = P.X(log(GRID[GBEST])), by = P.Y(log(GVAL[GBEST]));
  n.push(tx('ubl', bx, by + 26, 'η* = ' + lrS(GRID[GBEST]), 't-mid t-c', 'o', seg(t, .5, .9)));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, '「最终 loss vs 学习率」', 't-mid t-c'));
  return {nodes: n, ro: `最优 η* = <b>${lrS(GRID[GBEST])}</b>（loss ${G3(GVAL[GBEST])}）；好区间 ${lrS(GRID[GLO])} ～ ${lrS(GRID[GHI])}；从 ${lrS(GRID[GEDGE])} 起发散。`};
 }},
{title: 'LR range test：一次训练扫完所有学习率', dur: 4400, hold: 2600,
 body: `<p>网格扫描要训练 ${GRID.length} 次。LR range test 只训<b>一次</b>：每一步把学习率乘一个常数，${RT_S} 步内从 10<sup>−5</sup> 指数涨到 1，记录每步的 loss。横轴是这一步的学习率，也就是时间。</p><p>浅色是每步的原始 loss，深色是 EMA 平滑。曲线先平（学习率太小，什么都没学）、再下降、到底，然后在 η ≈ ${lrS(RT_LR[RT_LR.length - 1])} 附近炸掉。</p>`,
 f: 'η<sub>s</sub> = η<sub>min</sub> (η<sub>max</sub> / η<sub>min</sub>)<sup>s/(S−1)</sup>',
 shapes: [['η_min, η_max', '1e−5, 1'], ['S', String(RT_S) + ' 步（第 ' + RTR.div + ' 步溢出，停）']],
 code: 'rt_lr = lambda s: LO * (HI / LO) ** (s / (S - 1))\nrt = train(1.0, steps=S, lr_fn=rt_lr)\nrt_sm = ema(rt["loss"], 0.9)',
 draw(L, t) {
  const n = [];
  rtPlot(n, L, ease(seg(t, 0, .95)));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, 'LR range test：学习率每步变大', 't-mid t-c'));
  const i = Math.max(0, Math.min(RT_LR.length - 1, Math.floor(ease(seg(t, 0, .95)) * RT_LR.length) - 1));
  return {nodes: n, ro: `第 ${i + 1} 步：η = <b>${E(RT_LR[i], 2)}</b>，平滑 loss = ${isFinite(RT_SM[i]) && RT_SM[i] < 1e3 ? G3(RT_SM[i]) : '溢出'}`};
 }},
{title: '怎么读：选最陡处，不选最低点', dur: 2200, hold: 3600,
 body: `<p><b>下降最陡处</b>（平滑 loss 对 log η 斜率最负）：η ≈ ${E(RT_LR[RT_STEEP], 1)}。<b>最低点</b>：η ≈ ${E(RT_LR[RT_MIN], 1)}，紧挨着爆炸，不能选。</p><p>把上一步 U 形的好区间（绿）叠上来对照：在这个 MLP 上，最低点落在好区间右端，最陡处则<b>偏保守</b>（比 η* 小 ${F(GRID[GBEST] / RT_LR[RT_STEEP], 0)} 倍左右）：一开始任何学习率都能让 loss 快速下降，「最陡」被训练早期的进展抢走了。notebook 3 节的微型 MiniMind 上，最陡处（6.6e−3）则正好落在好区间里。</p><p>所以 range test 最可靠的用法是给出<b>范围</b>：「从哪里开始有效」到「从哪里开始炸」，再在这个范围里做网格扫描。</p>`,
 f: 'η<sub>建议</sub> = argmin<sub>s</sub> d loss<sub>EMA</sub> / d log η',
 shapes: [['最陡处', E(RT_LR[RT_STEEP], 1)], ['最低点', E(RT_LR[RT_MIN], 1)], ['U 形 η*', lrS(GRID[GBEST])]],
 code: 'slope = np.gradient(rt_sm, np.log10(rt_lrs))\ni_steep = np.argmin(slope[5:-5]) + 5\ni_min = np.argmin(rt_sm)',
 draw(L, t) {
  const n = [], P = rtPlot(n, L, 1, {band: ease(seg(t, .5, .9))});
  const a = seg(t, 0, .35), b = seg(t, .25, .6);
  const sx = P.X(log(RT_LR[RT_STEEP])), sy = P.Y(log(RT_SM[RT_STEEP]));
  n.push(dotN('rs', sx, sy, 8, 'o', a));
  n.push(tx('rsl', sx - 10, sy + 28, '最陡处 ' + E(RT_LR[RT_STEEP], 1), 't-sm t-e', 'o', a));
  const mx = P.X(log(RT_LR[RT_MIN])), my = P.Y(log(RT_SM[RT_MIN]));
  n.push(dotN('rm', mx, my, 8, 's', b));
  n.push(tx('rml', mx - 14, my + 36, '最低点 ' + E(RT_LR[RT_MIN], 1), 't-sm t-e', 's', b));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, 'LR range test：学习率每步变大', 't-mid t-c'));
  return {nodes: n, ro: `最陡处 <b>${E(RT_LR[RT_STEEP], 1)}</b>；最低点 <b>${E(RT_LR[RT_MIN], 1)}</b>（最低点 ÷ 10 = ${E(RT_LR[RT_MIN] / 10, 1)}）；网格最优 η* = ${lrS(GRID[GBEST])}，好区间 ${lrS(GRID[GLO])} ～ ${lrS(GRID[GHI])}。`};
 }},
{title: 'batch size：小 batch 噪声大，大 batch 平滑', dur: 4200, hold: 2600,
 body: `<p>学习率固定 ${BLR}，batch 分别是 ${BSS.join(' / ')}。为了公平，三者看<b>同样多的样本</b>（${BUDGET} 个点，batch 2 走 ${BUDGET / 2} 步，batch 32 只走 ${BUDGET / 32} 步）。</p><p>横轴先按<b>步数</b>画：batch 越大，每步的梯度越准，曲线越平滑、每一步降得越多。同一步数（第 ${BUDGET / 32} 步）时，batch 32 的 loss 最低。看起来「batch 越大越好」？</p>`,
 f: 'g<sub>B</sub> = (1/B) Σ<sub>i∈batch</sub> ∇ℓ<sub>i</sub>, &nbsp; Var[g<sub>B</sub>] ∝ 1/B',
 shapes: [['batch', BSS.join(', ')], ['样本预算', String(BUDGET)]],
 code: 'for bs in [2, 8, 32]:\n    runs[bs] = train(lr=0.05, bs=bs, steps=2400 // bs)',
 draw(L, t) {
  const n = [], u = ease(seg(t, 0, .95));
  bsPlot(n, L, 0, u);
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, '横轴 = 步数', 't-mid t-c'));
  const s = Math.floor(u * 300);
  return {nodes: n, ro: `第 <b>${s}</b> 步：` + BRUN.map((R, k) => `batch ${BSS[k]} → ${s < R.loss.length ? G3(R.loss[s]) : '已结束（' + G3(R.loss[R.loss.length - 1]) + '）'}`).join('，')};
 }},
{title: '换横轴：按看过的样本数', dur: 3000, hold: 3800,
 body: `<p>同样三条曲线，横轴换成<b>看过的样本数</b>（= 步数 × batch）。结论反过来了：同样 ${BUDGET} 个样本，batch 2 最终 ${G3(BRUN[0].loss[BRUN[0].loss.length - 1])}，batch 8 是 ${G3(BRUN[1].loss[BRUN[1].loss.length - 1])}，batch 32 只有 ${G3(BRUN[2].loss[BRUN[2].loss.length - 1])}。</p><p>每一步的成本和 batch 成正比，所以<b>比较不同 batch 要按样本数（token 数 / 算力）</b>。大 batch 的价值在于并行（墙钟时间），只要它低于<b>临界 batch size</b>，就几乎不浪费样本；超过以后，多出来的样本就白花了。notebook 4.3 节在微型 MiniMind 上得到同样的反转。</p>`,
 f: 'E = S × B &nbsp;（样本数 = 步数 × batch）',
 shapes: [['batch 2', BUDGET / 2 + ' 步'], ['batch 8', BUDGET / 8 + ' 步'], ['batch 32', BUDGET / 32 + ' 步']],
 code: 'steps_ax = np.arange(1, len(y) + 1)\ntok_ax = steps_ax * bs * SEQ     <span class="c"># 换横轴</span>',
 draw(L, t) {
  const n = [], e = ease(seg(t, 0, .8));
  bsPlot(n, L, e, 1, seg(t, .75, 1));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 32, e < .5 ? '横轴 = 步数' : '横轴 = 看过的样本数', 't-mid t-c'));
  return {nodes: n, ro: `同样 ${BUDGET} 个样本的最终 loss：` + BRUN.map((R, k) => `batch ${BSS[k]} → <b>${G3(R.loss[R.loss.length - 1])}</b>`).join('，')};
 }},
{title: '梯度裁剪：一个坏 batch', dur: 4400, hold: 3000,
 body: `<p>η = ${CLR}、batch 8，第 ${CINJ} 步混进一个<b>坏 batch</b>：标签全被改成 8，梯度再放大 5 倍。下面是裁剪前的梯度范数 ‖g‖：平时约 ${F(CNORM, 2)}，这一步是 ${F(CRUN[0].gn[CINJ], 0)}。</p><p><span class="k">不裁剪</span>：这一步按原样更新，loss 瞬间跳到 ${F(CRUN[0].loss[CINJ + 1], 0)}，之后用了几十步才爬回来。<span class="q">裁剪到 c = ${CC}</span>：梯度被缩成范数 1，方向不变，loss 几乎看不出波动。</p><p>这就是为什么要监控<b>裁剪前</b>的 grad norm：孤立的尖峰就是坏数据或数值问题的指纹。</p>`,
 f: 'g ← g · min(1, c / ‖g‖)',
 shapes: [['c', String(CC)], ['坏 batch', '第 ' + CINJ + ' 步']],
 code: 'gn = torch.nn.utils.clip_grad_norm_(\n        model.parameters(), 1.0)   <span class="c"># 返回裁剪前的 ‖g‖</span>\nhist["gnorm"].append(gn.item())',
 draw(L, t) {
  const n = [], nar = L.nar, u = ease(seg(t, 0, .95)), upto = Math.floor(u * STEPS) + 1;
  const bb = bigBox(L), gap = nar ? 56 : 50, h1 = (bb.h - gap) * .58, h2 = bb.h - gap - h1;
  const b1 = {x: bb.x, y: bb.y - 10, w: bb.w, h: h1}, b2 = {x: bb.x, y: bb.y - 10 + h1 + gap, w: bb.w, h: h2};
  const y1 = [-2.3, 3], y2 = [-1.5, 2.5];
  const P1 = axes('c1', b1, [0, STEPS], y1, {xt: [0, 100, 200, 300], yt: [-2, 0, 2], yf: p10, yn: '全部数据上的 loss（对数轴）'});
  const P2 = axes('c2', b2, [0, STEPS], y2, {xt: [0, 100, 200, 300], yt: [-1, 0, 1, 2], yf: p10, yn: '裁剪前 ‖g‖（对数轴）'});
  n.push(...P1.n, ...P2.n);
  const ix = P1.X(CINJ);
  n.push(fp('cb1', rectD(ix - 3, b1.y, 6, b1.h), 'o', .25), fp('cb2', rectD(ix - 3, b2.y, 6, b2.h), 'o', .25));
  n.push(line('cth', `M${b2.x} ${P2.Y(log(CC))}H${b2.x + b2.w}`, 'v', 1.6, 1, true));
  n.push(tx('cthl', b2.x + b2.w, P2.Y(log(CC)) - 7, '阈值 c = ' + CC, 't-sm t-e', 'v'));
  ['k', 'q'].forEach((c, r) => {
    const R = CRUN[r];
    n.push(line('cl' + r, polyD(R.loss.slice(0, upto).map((v, i) => [P1.X(i), P1.Y(Math.max(y1[0], Math.min(y1[1], log(v))))])), c, r ? 2.4 : 2));
    n.push(line('cg' + r, polyD(R.gn.slice(0, upto).map((v, i) => [P2.X(i), P2.Y(Math.max(y2[0], Math.min(y2[1], log(v))))])), c, 1.4, r ? 1 : .75));
  });
  const lx = b1.x + b1.w, a = seg(t, .45, .7);
  n.push(tx('ck', lx, b1.y + 14, '不裁剪', 't-sm t-e', 'k'));
  n.push(tx('cq', lx, b1.y + 32, '裁剪 c = ' + CC, 't-sm t-e', 'q'));
  n.push(tx('cinj', ix + 8, P1.Y(y1[1]) + 14, '坏 batch', 't-sm', 'o', a));
  n.push(tx('ttl', L.W / 2, nar ? 30 : 32, '同一个坏 batch，有无裁剪', 't-mid t-c'));
  const s = Math.min(STEPS, upto - 1);
  return {nodes: n, ro: `第 ${s} 步：不裁剪 loss ${G3(CRUN[0].loss[s])}，裁剪 loss ${G3(CRUN[1].loss[s])}` + (s > CINJ ? `；坏 batch 那步 ‖g‖ = <b>${F(CRUN[0].gn[CINJ], 0)}</b>` : '')};
 }},
{title: '小结：调参的顺序', dur: 2600, hold: 4200,
 body: `<p>把这个动画里看到的东西排成顺序（也是本章的结构）：</p><p>先确认<b>正确性</b>（loss 从合理的值开始、能过拟合一小批）；再<b>扫学习率</b>（range test 定范围、对数网格找 U 形底部，取偏左）；然后<b>定 batch</b>（按样本数比较，学习率跟着缩放）；最后是<b>调度、裁剪、正则</b>。全程盯两条曲线：loss 和裁剪前的 grad norm。</p>`,
 f: '正确性 → η → batch → 调度 / 裁剪 → 正则',
 shapes: [['本动画', 'η* ≈ ' + lrS(GRID[GBEST]) + '，边界 ' + lrS(GRID[GEDGE])]],
 code: '<span class="c"># notebook 第 10 节有完整的「调参优先级」总表</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const items = [
    ['0  正确性', '初始 loss ' + F(PRUN[0].loss[0], 2) + '；能过拟合一小批', 'x'],
    ['1  学习率', `η* ≈ ${lrS(GRID[GBEST])}，好区间 ${lrS(GRID[GLO])}～${lrS(GRID[GHI])}`, 'v'],
    ['2  batch', `按样本数比：batch 2 → ${G3(BRUN[0].loss[BRUN[0].loss.length - 1])}，32 → ${G3(BRUN[2].loss[BRUN[2].loss.length - 1])}`, 'q'],
    ['3  裁剪 / 调度', `坏 batch ‖g‖ = ${F(CRUN[0].gn[CINJ], 0)}，裁到 ${CC}`, 'o'],
    ['4  正则', 'weight decay、dropout（第 7 节）', 's']];
  const bw = nar ? L.W - 2 * L.pad - 20 : Math.min(560, L.W - 2 * L.pad - 40), bh = nar ? 76 : 64, gap = nar ? 22 : 18;
  const x = (L.W - bw) / 2, y0 = nar ? 62 : Math.max(56, (L.H - items.length * (bh + gap)) / 2 + 10);
  items.forEach(([a, b, c], i) => {
    const o = seg(t, i * .15, i * .15 + .25), y = y0 + i * (bh + gap);
    n.push({t: 'box', k: 'sm' + i, x, y, w: bw, h: bh, label: a, lcls: 't-ttl', sub: b, fill: c, tint: .1, stroke: c, o});
    if (i) n.push({t: 'path', k: 'sa' + i, d: `M${L.W / 2} ${y - gap + 2}L${L.W / 2} ${y - 4}`, cls: 'arr', mk: 'ink2', o});
  });
  n.push(tx('ttl', L.W / 2, nar ? 30 : 32, '调参的顺序', 't-mid t-c'));
  return {nodes: n, ro: '每一步都是「一次只改一个变量、同种子对比」；比较 batch 时横轴用样本数，监控 loss 和裁剪前的 grad norm。'};
 }}
];

/* batch plot used by steps 9 and 10: e = 0 → x is steps (0..300), e = 1 → x is samples (0..2400) */
function bsPlot(n, L, e, upto, lab = 0) {
  const bx = bigBox(L), yr = [-3, 0];
  const X = u => bx.x + u * bx.w, Y = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  n.push({t: 'path', k: 'bax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: 'bay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'});
  [-3, -2, -1, 0].forEach((v, i) => { n.push({t: 'path', k: 'byt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'}); n.push(tx('byl' + i, bx.x - 8, Y(v) + 5, p10(v), 't-sm t-e')); });
  [0, .25, .5, .75, 1].forEach((u, i) => {
    n.push({t: 'path', k: 'bxt' + i, d: `M${X(u)} ${bx.y + bx.h}v5`, cls: 'arr'});
    n.push(tx('bxl' + i, X(u), bx.y + bx.h + 19, e < .5 ? String(Math.round(u * 300)) : String(Math.round(u * BUDGET)), 't-sm t-c'));
  });
  n.push(tx('bxn', bx.x + bx.w, bx.y + bx.h - 8, e < .5 ? '训练步' : '看过的样本数', 't-sm t-e'));
  n.push(tx('byn', bx.x + 8, bx.y - 4, '全部数据上的 loss（对数轴）', 't-sm'));
  const nStep = Math.floor(upto * 300);
  BRUN.forEach((R, k) => {
    const pts = [];
    for (let i = 0; i < R.loss.length; i++) {
      const u = lerp(i / 300, i * BSS[k] / BUDGET, e);
      if (u > 1.0001 || i > nStep) break;
      pts.push([X(u), Y(Math.max(yr[0], Math.min(yr[1], log(R.loss[i]))))]);
    }
    n.push(line('bl' + k, polyD(pts), BCOL[k], 2));
    const last = pts[pts.length - 1];
    n.push(tx('blab' + k, L.nar ? bx.x + bx.w : bx.x + bx.w - 4, bx.y + 16 + k * 18, 'batch ' + BSS[k], 't-sm t-e', BCOL[k]));
    if (lab) n.push(dotN('bend' + k, last[0], last[1], 5, BCOL[k], lab));
  });
}

VZ.player({steps, layout, state: {}});
