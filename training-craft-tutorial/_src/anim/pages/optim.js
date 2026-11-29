/* ---------- 数学：和 05_优化器与学习率调度.ipynb 里的手写实现是同一套公式 ---------- */
const LAM = [1, 25], P0 = [-8, 2.5];
const fq = p => 0.5 * (LAM[0] * p[0] * p[0] + LAM[1] * p[1] * p[1]);          /* f = ½(x² + 25y²) */
const gq = p => [LAM[0] * p[0], LAM[1] * p[1]];
const C2 = [6, 3];                                                          /* AdamW 一步用的平移二次函数最优点 */
const gs = p => [LAM[0] * (p[0] - C2[0]), LAM[1] * (p[1] - C2[1])];
const P1 = (v, d = 2) => (v > 0 ? '+' : '') + F(v, d);
const V2 = (v, d = 2) => `(${F(v[0], d)}, ${F(v[1], d)})`;
const fe = v => { if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); return Math.abs(e) <= 2 ? F(v, Math.max(0, 3 - e)) : (v / Math.pow(10, e)).toFixed(2) + 'e' + e; };

/* MySGD：b ← μb + g（第一步 b = g），Nesterov 用 g + μb；θ ← θ − η·方向 */
function runSGD(lr, n, mu = 0, nest = false, p0 = P0, grad = gq) {
  let p = p0.slice(), b = null;
  const P = [p.slice()], I = [null];
  for (let s = 1; s <= n; s++) {
    const g = grad(p); let d = g;
    if (mu) { b = b ? [mu * b[0] + g[0], mu * b[1] + g[1]] : g.slice(); d = nest ? [g[0] + mu * b[0], g[1] + mu * b[1]] : b.slice(); }
    const u = [-lr * d[0], -lr * d[1]];
    p = [p[0] + u[0], p[1] + u[1]]; P.push(p.slice()); I.push({g, b: b && b.slice(), u});
  }
  return {P, I};
}
/* MyAdam：m、v 的 EMA → bias correction → θ ← θ − η m̂/(√v̂+ε)；wd：L2 或 decoupled（θ ← θ(1 − ηλ)） */
function runAdam(lr, n, o = {}) {
  const b1 = o.b1 || 0.9, b2 = o.b2 || 0.999, eps = 1e-8, wd = o.wd || 0, grad = o.grad || gq;
  let p = (o.p0 || P0).slice(), m = [0, 0], v = [0, 0];
  const P = [p.slice()], I = [null];
  for (let s = 1; s <= n; s++) {
    let g = grad(p), dec = [0, 0];
    if (wd && o.decoupled) dec = [-lr * wd * p[0], -lr * wd * p[1]];
    else if (wd) g = [g[0] + wd * p[0], g[1] + wd * p[1]];
    m = [b1 * m[0] + (1 - b1) * g[0], b1 * m[1] + (1 - b1) * g[1]];
    v = [b2 * v[0] + (1 - b2) * g[0] * g[0], b2 * v[1] + (1 - b2) * g[1] * g[1]];
    const mh = m.map(x => x / (1 - Math.pow(b1, s))), vh = v.map(x => x / (1 - Math.pow(b2, s)));
    const r = [mh[0] / (Math.sqrt(vh[0]) + eps), mh[1] / (Math.sqrt(vh[1]) + eps)];
    const u = [-lr * r[0], -lr * r[1]];
    p = [p[0] + dec[0] + u[0], p[1] + dec[1] + u[1]];
    P.push(p.slice()); I.push({g, m: m.slice(), v: v.slice(), mh, vh, r, u, dec});
  }
  return {P, I};
}
const SGD = runSGD(0.07, 40), BIG = runSGD(0.081, 40), MOM = runSGD(0.01, 40, 0.9), ADAM = runAdam(0.3, 40);
const KX = MOM.P.reduce((a, p, i) => p[0] > MOM.P[a][0] ? i : a, 0);          /* 动量冲得最远的那一步 */
/* AdamW 一步：λ = 0.5、lr = 0.05，3000 步 */
const WD = 0.5, NW = 3000;
const AL2 = runAdam(0.05, NW, {grad: gs, wd: WD, p0: [-2, -1]}), AW = runAdam(0.05, NW, {grad: gs, wd: WD, decoupled: true, p0: [-2, -1]});
/* bias correction：梯度恒为 1 */
const BT = 300, B1 = 0.9, B2 = 0.999;
const MRAW = Array.from({length: BT}, (_, i) => 1 - Math.pow(B1, i + 1));
const EFFNO = Array.from({length: BT}, (_, i) => (1 - Math.pow(B1, i + 1)) / Math.sqrt(1 - Math.pow(B2, i + 1)));
const KMAX = EFFNO.reduce((a, v, i) => v > EFFNO[a] ? i : a, 0);
/* β2 模拟：64 个坐标，g = s·(0.3 + ξ)，第 300–350 步 s = 10 */
function beta2Sim(b2, n = 64, T = 1000, t0 = 300, t1 = 350) {
  const r = RNG(11); let m = new Array(n).fill(0), v = new Array(n).fill(0); const out = [];
  for (let s = 1; s <= T; s++) {
    const sc = (s - 1 >= t0 && s - 1 < t1) ? 10 : 1; let ss = 0;
    for (let i = 0; i < n; i++) {
      const g = sc * (0.3 + gauss(r));
      m[i] = 0.9 * m[i] + 0.1 * g; v[i] = b2 * v[i] + (1 - b2) * g * g;
      const u = (m[i] / (1 - Math.pow(0.9, s))) / (Math.sqrt(v[i] / (1 - Math.pow(b2, s))) + 1e-8); ss += u * u;
    }
    out.push(Math.sqrt(ss / n));
  }
  return out;
}
const R999 = beta2Sim(0.999), R95 = beta2Sim(0.95);
const avg = (a, i, j) => a.slice(i, j).reduce((x, y) => x + y, 0) / (j - i);
/* 学习率调度：MiniMind get_lr（warmup + cosine 到 0.1）与 WSD；T = 200 */
const TS = 200, PK = 0.05;
function get_lr(s, T, lr, wr) {
  const w = wr > 0 ? Math.max(1, Math.floor(wr * T)) : 0;
  if (w > 0 && s <= w) return lr * s / w;
  const a = Math.PI * (s - w) / Math.max(1, T - w);
  return lr * (0.1 + 0.45 * (1 + Math.cos(a)));
}
function lr_wsd(s, T, peak, warm = 0.1, decay = 0.2, fin = 0.1) {
  const w = Math.floor(warm * T), d0 = Math.floor((1 - decay) * T);
  if (s <= w) return peak * s / w;
  if (s <= d0) return peak;
  return peak * (1 - (1 - fin) * (s - d0) / (T - d0));
}
/* loss 小模拟：16 维带噪二次函数（曲率 1…100），Adam(0.9, 0.95)，按调度跑 200 步 */
function lossSim(fn) {
  const r = RNG(7), D = 16, sig = 2;
  const h = Array.from({length: D}, (_, i) => Math.pow(10, 2 * i / (D - 1)));
  const th = h.map(() => 1 + 0.5 * gauss(r)), m = new Array(D).fill(0), v = new Array(D).fill(0), L = [];
  for (let s = 1; s <= TS; s++) {
    const lr = fn(s);
    for (let i = 0; i < D; i++) {
      const g = h[i] * th[i] + sig * gauss(r);
      m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.95 * v[i] + 0.05 * g * g;
      th[i] -= lr * (m[i] / (1 - Math.pow(0.9, s))) / (Math.sqrt(v[i] / (1 - Math.pow(0.95, s))) + 1e-8);
    }
    L.push(th.reduce((a, t, i) => a + 0.5 * h[i] * t * t, 0) / D);
  }
  return L;
}
const SCH = {cos: s => get_lr(s, TS, PK, 0.1), wsd: s => lr_wsd(s, TS, PK, 0.1, 0.2, 0.1), cst: () => PK};
const LOSS = {cos: lossSim(SCH.cos), wsd: lossSim(SCH.wsd), cst: lossSim(SCH.cst)};
const tail = k => avg(LOSS[k], TS - 20, TS);

/* ---------- 布局 ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(600, Math.min(680, W * 1.65))) : Math.round(Math.max(480, Math.min(580, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- 小构件（和 llm-animations / advanced-topics 同一套写法） ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${(x - r).toFixed(1)} ${y.toFixed(1)}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arrowD = (k, d, c, o, sw = 2) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw, mk: c || 'ink2', o});
const polyD = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join('');
function plot(k, bx, xr, yr, o = {}) {
  const X = o.logx ? v => bx.x + (Math.log10(v) - Math.log10(xr[0])) / (Math.log10(xr[1]) - Math.log10(xr[0])) * bx.w : v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = o.logy ? v => bx.y + bx.h - (Math.log10(Math.max(v, yr[0])) - Math.log10(yr[0])) / (Math.log10(yr[1]) - Math.log10(yr[0])) * bx.h : v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const ya = o.xAxisAt != null ? o.xAxisAt : yr[0];
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${Y(ya)}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${Y(ya)}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, X(v), Y(ya) + 20, o.xf ? o.xf(v) : F(v, 0), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 5, o.yf ? o.yf(v) : F(v, 1), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, Y(ya) - 10, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 6, o.yn, 't-sm'));
  return {X, Y, n};
}

/* 等高线面板：等比例坐标，在 [x0,x1]×[y0,y1] 里画 f = c 的椭圆 */
function cpanel(L, xr, yr, o = {}) {
  const nar = L.nar, top = o.top != null ? o.top : (nar ? 46 : 52), bot = o.bot != null ? o.bot : (nar ? 20 : 28);
  const aw = (o.w || L.W - 2 * L.pad) - 8, ah = (o.h || L.H - top - bot);
  /* 宽屏：x、y 等比例；手机竖屏：y 方向最多拉伸 2.2 倍，免得图只占屏幕的一条 */
  const s = Math.min(aw / (xr[1] - xr[0]), ah / (yr[1] - yr[0]));
  const sy = nar ? Math.min(ah / (yr[1] - yr[0]), s * 2.2) : s;
  const w = s * (xr[1] - xr[0]), h = sy * (yr[1] - yr[0]);
  const x0 = (o.x != null ? o.x : L.pad) + (aw + 8 - w) / 2, y0 = top + (ah - h) / 2;
  const X = v => x0 + (v - xr[0]) * s, Y = v => y0 + (yr[1] - v) * sy;
  return {X, Y, s, sy, x0, y0, w, h, xr, yr};
}
function contours(n, C, center, levels, kp = 'cl') {
  n.push({t: 'path', k: kp + 'bx', d: rp(C.x0, C.y0, C.w, C.h, 8), cls: 'pth', stroke: 'ink2', sw: 0.6, o: .45});
  levels.forEach((c, j) => {
    const rx = Math.sqrt(2 * c / LAM[0]), ry = Math.sqrt(2 * c / LAM[1]);
    let d = '', pen = false;
    for (let i = 0; i <= 180; i++) {
      const a = 2 * Math.PI * i / 180, x = center[0] + rx * Math.cos(a), y = center[1] + ry * Math.sin(a);
      const inside = x >= C.xr[0] && x <= C.xr[1] && y >= C.yr[0] && y <= C.yr[1];
      if (inside) { d += (pen ? 'L' : 'M') + C.X(x).toFixed(1) + ' ' + C.Y(y).toFixed(1); pen = true; } else pen = false;
    }
    if (d) n.push(line(kp + j, d, 'ink2', 1, .32));
  });
  n.push(dotN(kp + 'opt', C.X(center[0]), C.Y(center[1]), 5, 'o'));
}
const LV = [0.25, 1, 3, 7, 14, 25, 40, 60, 85, 115];
/* 轨迹：前 k 步的折线 + 每步一个点 */
function trail(n, C, P, k, col, key, o = 1, dots = true, sw = 2) {
  const m = Math.max(1, Math.min(P.length - 1, k));
  n.push(line(key + 'L', polyD(P.slice(0, m + 1).map(p => C.X(p[0])), P.slice(0, m + 1).map(p => C.Y(p[1]))), col, sw, o));
  if (dots) for (let i = 0; i <= m; i++) n.push(dotN(key + 'd' + i, C.X(P[i][0]), C.Y(P[i][1]), i === m ? 5.5 : 2.6, col, o));
}
const clipP = (C, p) => [Math.max(C.xr[0], Math.min(C.xr[1], p[0])), Math.max(C.yr[0], Math.min(C.yr[1], p[1]))];
const kOf = (t, N, a = 0.05, b = 0.95) => Math.max(1, Math.round(seg(t, a, b) * N));
const QXR = [-9, 2.5], QYR = [-3.4, 3.4];

/* ---------- 步骤 ---------- */
const steps = [
{title: '病态的损失地形', dur: 2400, hold: 3000,
 body: '<p>损失 f = ½(x² + 25y²)：y 方向的曲率是 x 方向的 <b>25 倍</b>（条件数 κ = 25），等高线是扁椭圆。真实网络的损失在局部也像这样，不同方向的曲率差好几个数量级。</p><p>起点 (−8, 2.5)。梯度 <span class="s">g = (x, 25y) = (−8, 62.5)</span> 几乎垂直指向椭圆的长轴——它主要在说「y 方向很陡」，而真正要走的远路在 x 方向。</p>',
 f: 'f(x, y) = ½(λ<sub>1</sub>x<sup>2</sup> + λ<sub>2</sub>y<sup>2</sup>), &nbsp; λ<sub>1</sub> = 1, λ<sub>2</sub> = 25',
 shapes: [['θ', '[2]'], ['g = ∇f', '(λ₁x, λ₂y)']],
 code: 'LAM = torch.tensor([1.0, 25.0])\nP0 = torch.tensor([-8.0, 2.5])\ndef f_quad(p): return 0.5 * (LAM * p ** 2).sum(-1)\ndef g_quad(p): return LAM * p',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, QYR);
  contours(n, C, [0, 0], LV);
  const e = seg(t, .2, .7), g = gq(P0), sc = 0.045;
  const ex = P0[0] - sc * g[0] * e, ey = P0[1] - sc * g[1] * e;
  n.push(dotN('p0', C.X(P0[0]), C.Y(P0[1]), 6, 'x'));
  n.push(tx('p0l', C.X(P0[0]) + 10, C.Y(P0[1]) - 10, '起点 (−8, 2.5)', 't-sm'));
  n.push(arrowD('ga', `M${C.X(P0[0])} ${C.Y(P0[1])}L${C.X(ex)} ${C.Y(ey)}`, 's', e > .02 ? 1 : 0, 2.5));
  n.push(tx('gal', C.X(ex) + 8, C.Y(ey) + 16, '−g（缩小画）', 't-sm', 's', seg(t, .6, .8)));
  n.push(tx('opl', C.X(0) + (L.nar ? -8 : 8), C.Y(0) - 12, '最优点 (0, 0)', L.nar ? 't-sm t-e' : 't-sm', 'o'));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, 'f = ½(x² + 25y²) 的等高线', 't-mid t-c'));
  n.push(tx('hx', C.x0 + C.w / 2, C.Y(QYR[0]) - 10, L.nar ? 'x 平缓（曲率 1）· y 陡峭（曲率 25）' : 'x 方向：平缓（曲率 1）；y 方向：陡峭（曲率 25）', 't-sm t-c', null, seg(t, .7, 1)));
  return {nodes: n, ro: `f(θ₀) = <b>${F(fq(P0), 2)}</b>；g = (−8, 62.5)：y 分量是 x 分量的 7.8 倍，可要走的路 x 方向（8）比 y 方向（2.5）长得多。`};
 }},
{title: 'SGD：在陡的方向上之字形', dur: 4200, hold: 2600,
 body: '<p>梯度下降 θ ← θ − η g，η = 0.07。每个方向各乘一个收缩因子：x 方向 1 − 0.07 = <b>0.93</b>，y 方向 1 − 0.07×25 = <b>−0.75</b>。</p><p>y 的因子是负的：每一步都<b>翻到椭圆的另一侧</b>，这就是之字形。x 方向每步只缩 7%，慢慢挪。</p>',
 f: 'x<sub>t</sub> = (1 − ηλ<sub>1</sub>) x<sub>t−1</sub>, &nbsp; y<sub>t</sub> = (1 − ηλ<sub>2</sub>) y<sub>t−1</sub>',
 shapes: [['η', '0.07（最优 2/26 ≈ 0.077）']],
 code: 'class MySGD:\n    def step(self):\n        for p in self.params:\n            p.add_(p.grad, alpha=-self.lr)   <span class="c"># θ ← θ − η g</span>',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, QYR), k = kOf(t, 30);
  contours(n, C, [0, 0], LV);
  trail(n, C, SGD.P, k, 'x', 'sg');
  const I = SGD.I[k], p = SGD.P[k];
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `SGD η = 0.07：第 ${k} 步`, 't-mid t-c'));
  return {nodes: n, ro: `<b>t = ${k}</b>：g = ${V2(I.g)}，更新 Δθ = −ηg = ${V2(I.u, 3)}，θ = ${V2(p, 3)}，f = ${fe(fq(p))}`};
 }},
{title: '学习率越过 2/λ<sub>max</sub>：发散', dur: 4200, hold: 2600,
 body: '<p>把 η 从 0.07 调到 <b>0.081</b>，只大了一点点。y 方向的因子变成 1 − 0.081×25 = <b>−1.025</b>，绝对值大于 1：之字形的振幅<b>每步放大 2.5%</b>。</p><p>稳定条件是所有 |1 − ηλ<sub>i</sub>| &lt; 1，即 η &lt; 2/λ<sub>max</sub> = 0.08。<b>学习率的上限由最陡的方向决定</b>；训练中曲率变大，原来安全的 lr 也会突然不安全——这就是很多 loss spike 的来历。</p>',
 f: '|1 − ηλ<sub>max</sub>| &lt; 1 &nbsp;⇔&nbsp; η &lt; 2 / λ<sub>max</sub> = 0.08',
 shapes: [['η', '0.081'], ['|1 − ηλ₂|', '1.025']],
 code: 'paths = {lr: run_gd(lr) for lr in (0.01, 0.07, 0.081)}\n<span class="c"># 0.081：f(θ_30) = 343，f(θ_60) = 1512</span>',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, [-5.3, 5.3]), k = kOf(t, 28);
  contours(n, C, [0, 0], LV.concat([150, 220, 300]));
  trail(n, C, SGD.P, 30, 'x', 'sg', .22, false, 1.5);
  const P = BIG.P.map(p => clipP(C, p));
  trail(n, C, P, k, 'k', 'bg');
  const p = BIG.P[k];
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `η = 0.081：第 ${k} 步（灰线是 η = 0.07）`, 't-mid t-c'));
  return {nodes: n, ro: `<b>t = ${k}</b>：y = ${F(p[1], 3)}（|y| 每步 ×1.025），f = <b>${fe(fq(p))}</b>${fq(p) > fq(P0) ? '：已经比起点的 110 还大' : ''}`};
 }},
{title: 'Momentum：冲过头再回来', dur: 4800, hold: 2600,
 body: '<p>重球法：b ← μb + g，θ ← θ − ηb（PyTorch 写法，第一步 b = g）。用 η = 0.01（之前「太小」的学习率）和 μ = 0.9。</p><p>x 方向的梯度每步同号，<b>速度不断累加</b>（稳态有效学习率 η/(1−μ) = 0.1）；y 方向的梯度正负交替，在 b 里<b>互相抵消</b>。代价是惯性：轨迹越过原点（x 最大到 ' + F(MOM.P[KX][0], 2) + '）再折回来。</p>',
 f: 'b<sub>t</sub> = μ b<sub>t−1</sub> + g<sub>t</sub>, &nbsp; θ<sub>t</sub> = θ<sub>t−1</sub> − η b<sub>t</sub>',
 shapes: [['η, μ', '0.01, 0.9'], ['b', '[2]，1 份状态']],
 code: 'if self.buf[i] is None: self.buf[i] = g.clone()\nelse: self.buf[i].mul_(self.mu).add_(g)\ng = self.buf[i]          <span class="c"># 重球；Nesterov 用 g + μ·b</span>\np.add_(g, alpha=-self.lr)',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, QYR), k = kOf(t, 40);
  contours(n, C, [0, 0], LV);
  trail(n, C, SGD.P, 30, 'x', 'sg', .22, false, 1.5);
  trail(n, C, MOM.P, k, 'k', 'mo');
  const I = MOM.I[k], p = MOM.P[k], K = 3;
  n.push(arrowD('bv', `M${C.X(p[0])} ${C.Y(p[1])}L${C.X(p[0] + K * I.u[0])} ${C.Y(p[1] + K * I.u[1])}`, 'k', .9));
  if (k >= KX) n.push(tx('ov', C.X(MOM.P[KX][0]), C.Y(MOM.P[KX][1]) - 14, '冲过头', 't-sm t-c', 'k'));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `Momentum η = 0.01, μ = 0.9：第 ${k} 步`, 't-mid t-c'));
  return {nodes: n, ro: `<b>t = ${k}</b>：g = ${V2(I.g)}，速度 b = ${V2(I.b)}，Δθ = −ηb = ${V2(I.u, 3)}（箭头 = 3 倍 Δθ），f = ${fe(fq(p))}`};
 }},
{title: '动量 = 梯度的指数滑动平均', dur: 3600, hold: 3200,
 body: '<p>展开 b<sub>t</sub> = Σ μ<sup>k</sup> g<sub>t−k</sub>：乘上 (1 − μ) 就是梯度的 <b>EMA</b>，记忆约 1/(1 − μ) = 10 步。</p><p>上图 x 方向：梯度（灰柱）一直同号，EMA（橙线）跟着它，不抵消。下图 y 方向：梯度<b>正负交替</b>，EMA 的幅度明显小于梯度本身——之字形被平均掉了。数据就是上一步那条轨迹的前 30 步。</p>',
 f: '(1 − μ) b<sub>t</sub> = (1 − μ) Σ<sub>k</sub> μ<sup>k</sup> g<sub>t−k</sub>',
 shapes: [['记忆长度', '1/(1−μ) = 10 步']],
 code: 'G.append(p.grad.clone()); B.append(opt.buf[0].clone())\nax.plot(G[:, k]); ax.plot((1 - mu) * B[:, k])',
 draw(L, t) {
  const n = [], nar = L.nar, N = 30, k = kOf(t, N, .05, .9);
  const bx1 = {x: L.pad + (nar ? 40 : 60), y: nar ? 70 : 64, w: L.W - 2 * L.pad - (nar ? 56 : 90), h: (L.H - (nar ? 190 : 170)) / 2};
  const bx2 = {x: bx1.x, y: bx1.y + bx1.h + (nar ? 74 : 70), w: bx1.w, h: bx1.h};
  [[0, bx1, [-9, 3], [-8, -4, 0], 'x 方向（平缓）：g 一直同号'], [1, bx2, [-70, 70], [-60, 0, 60], 'y 方向（陡峭）：g 正负交替']].forEach(([c, bx, yr, yt, ttl]) => {
    const P = plot('p' + c, bx, [0, N + 1], yr, {xAxisAt: 0, yt, yf: v => F(v, 0), xt: c ? [1, 10, 20, 30] : [], xn: c ? '步数 t' : ''});
    n.push(...P.n);
    n.push(tx('pt' + c, bx.x + bx.w / 2, bx.y - 14, ttl, 't-mid t-c'));
    const bw = Math.max(3, bx.w / (N + 1) * .55);
    for (let i = 1; i <= N; i++) {
      const g = MOM.I[i].g[c];
      n.push(fp('g' + c + '_' + i, rp(P.X(i) - bw / 2, P.Y(0), bw, P.Y(g) - P.Y(0), 2), 'ink2', i <= k ? .32 : 0));
    }
    const xs = [], ys = [];
    for (let i = 1; i <= k; i++) { xs.push(P.X(i)); ys.push(P.Y(0.1 * MOM.I[i].b[c])); }
    n.push(line('e' + c, polyD(xs, ys), 'k', 2.5));
    n.push(dotN('ed' + c, xs[xs.length - 1], ys[ys.length - 1], 4.5, 'k'));
  });
  const lx = nar ? L.pad + 40 : L.W - L.pad - 250, ly = nar ? 30 : 30;
  n.push(fp('lg1', rp(lx, ly - 10, 12, 12, 2), 'ink2', .32)); n.push(tx('lg1t', lx + 18, ly, '梯度 g', 't-sm'));
  n.push(line('lg2', `M${lx + 84} ${ly - 4}h18`, 'k', 2.5)); n.push(tx('lg2t', lx + 108, ly, '(1−μ)·b（EMA）', 't-sm'));
  const I = MOM.I[k], kk = Math.min(k, 10);
  const mg = c => avg(MOM.I.slice(1, kk + 1).map(z => Math.abs(z.g[c])), 0, kk), me = c => avg(MOM.I.slice(1, kk + 1).map(z => Math.abs(0.1 * z.b[c])), 0, kk);
  return {nodes: n, ro: `<b>t = ${k}</b>：g = ${V2(I.g)}，(1−μ)b = ${V2([0.1 * I.b[0], 0.1 * I.b[1]])}。前 ${kk} 步平均幅度：y 方向 |g| ${F(mg(1), 1)} vs |EMA| <b>${F(me(1), 1)}</b>；x 方向 |g| ${F(mg(0), 1)} vs |EMA| ${F(me(0), 1)}`};
 }},
{title: 'Adam：每个坐标自己归一化', dur: 4800, hold: 2600,
 body: '<p>Adam 用 g 的 EMA <span class="q">m</span> 做分子，g² 的 EMA <span class="q">v</span> 开方做分母，<b>逐坐标</b>相除：m̂/√v̂ 是无量纲的，大约在 ±1 之间。于是 x 和 y 两个方向<b>每步都挪 ≈ η</b>，不管梯度是 8 还是 62。</p><p>轨迹先沿 45° 对角线走到 y ≈ 0，再沿 x 轴直奔原点，没有之字形。离原点很近时步长不会自己变小，会小幅来回——要靠学习率衰减收尾（后面几步）。</p>',
 f: 'm<sub>t</sub> = β<sub>1</sub>m + (1−β<sub>1</sub>)g, &nbsp; v<sub>t</sub> = β<sub>2</sub>v + (1−β<sub>2</sub>)g<sup>2</sup>, &nbsp; Δθ = −η m̂ / (√v̂ + ε)',
 shapes: [['η, β₁, β₂', '0.3, 0.9, 0.999'], ['m, v', '[2] 各一份，共 2 份状态']],
 code: 'm.mul_(b1).add_(g, alpha=1 - b1)\nv.mul_(b2).addcmul_(g, g, value=1 - b2)\nm_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)\np.add_(-lr * m_hat / (v_hat.sqrt() + eps))',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, QYR), k = kOf(t, 40);
  contours(n, C, [0, 0], LV);
  trail(n, C, SGD.P, 30, 'x', 'sg', .22, false, 1.5);
  trail(n, C, ADAM.P, k, 'q', 'ad');
  const I = ADAM.I[k], p = ADAM.P[k];
  n.push(arrowD('ua', `M${C.X(p[0] - I.u[0])} ${C.Y(p[1] - I.u[1])}L${C.X(p[0])} ${C.Y(p[1])}`, 'q', .9));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `Adam η = 0.3：第 ${k} 步`, 't-mid t-c'));
  return {nodes: n, ro: `<b>t = ${k}</b>：g = ${V2(I.g)}，m = ${V2(I.m)}，v = ${V2(I.v)}，<b>m̂/√v̂ = ${V2(I.r, 3)}</b>，Δθ = ${V2(I.u, 3)}`};
 }},
{title: '三条轨迹放在一起', dur: 4000, hold: 3200,
 body: '<p>同一起点，各走 40 步：<b>SGD</b>（η = 0.07）在 y 方向之字形；<span class="k">Momentum</span>（η = 0.01, μ = 0.9）大弧线冲过原点再回来；<span class="q">Adam</span>（η = 0.3）先走对角线再走直线。</p><p>注意：在这个确定性二次函数上，调好的 SGD 并不慢。Adam 的真正优势在<b>不同参数的梯度尺度差几个数量级</b>（不同层、embedding 与注意力权重）时，不用为每个参数单独调学习率。</p>',
 f: 'SGD：η g &nbsp;|&nbsp; Momentum：η Σ μ<sup>k</sup>g &nbsp;|&nbsp; Adam：η m̂/√v̂',
 shapes: [['步数', '各 40 步']],
 code: 'runs = {"GD": MySGD(q, 0.07), "Momentum": MySGD(q, 0.01, 0.9),\n        "Adam": MyAdam(q, 0.3)}',
 draw(L, t) {
  const n = [], C = cpanel(L, QXR, QYR), k = kOf(t, 40);
  contours(n, C, [0, 0], LV);
  trail(n, C, SGD.P, k, 'x', 'sg', 1, true, 1.8);
  trail(n, C, MOM.P, k, 'k', 'mo', 1, true, 1.8);
  trail(n, C, ADAM.P, k, 'q', 'ad', 1, true, 1.8);
  const nar = L.nar;
  [['x', 'SGD'], ['k', 'Momentum'], ['q', 'Adam']].forEach(([c, s], i) => {
    const lx = nar ? L.pad + 20 + i * 110 : C.x0 + 16, ly = nar ? C.y0 + C.h + 24 : C.y0 + C.h - 64 + i * 20;
    n.push(line('lg' + i, `M${lx} ${ly}h18`, c, 3)); n.push(tx('lgt' + i, lx + 24, ly + 5, s, 't-sm'));
  });
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `第 ${k} 步`, 't-mid t-c'));
  return {nodes: n, ro: `第 ${k} 步的 f：SGD <b>${fe(fq(SGD.P[k]))}</b>，Momentum <b>${fe(fq(MOM.P[k]))}</b>，Adam <b>${fe(fq(ADAM.P[k]))}</b>`};
 }},
{title: 'bias correction：前几步的 m 与 m̂', dur: 3600, hold: 3200,
 body: '<p>m、v 从 0 开始，前几步被「拉向 0」：梯度恒为 1 时 m<sub>t</sub> = 1 − 0.9<sup>t</sup>，第 1 步只有 0.1（灰柱）。除以 1 − β<sub>1</sub><sup>t</sup> 后 <span class="q">m̂</span> 每步都正好是 1。</p><p>v 用 β<sub>2</sub> = 0.999，偏差要上千步才消失。<b>两个都不修</b>时每步的有效步长是 (1 − β<sub>1</sub><sup>t</sup>)/√(1 − β<sub>2</sub><sup>t</sup>) 倍 η（右图橙线）：第 1 步 3.16 倍，第 ' + (KMAX + 1) + ' 步最大 ' + F(EFFNO[KMAX], 2) + ' 倍——早期步长被放大好几倍，容易发散。</p>',
 f: 'm̂<sub>t</sub> = m<sub>t</sub> / (1 − β<sub>1</sub><sup>t</sup>), &nbsp; v̂<sub>t</sub> = v<sub>t</sub> / (1 − β<sub>2</sub><sup>t</sup>)',
 shapes: [['β₁, β₂', '0.9, 0.999'], ['梯度', '恒为 1']],
 code: 'if self.bc:\n    m_hat = m / (1 - b1 ** self.t)\n    v_hat = v / (1 - b2 ** self.t)\nelse:\n    m_hat, v_hat = m, v',
 draw(L, t) {
  const n = [], nar = L.nar, NB = 12, kb = kOf(t, NB, .02, .5), kc = seg(t, .45, .95);
  const b1 = nar ? {x: L.pad + 40, y: 84, w: L.W - 2 * L.pad - 56, h: (L.H - 230) / 2} : {x: L.pad + 50, y: 100, w: (L.W - 2 * L.pad - 150) * .46, h: L.H - 200};
  const b2 = nar ? {x: b1.x, y: b1.y + b1.h + 100, w: b1.w, h: b1.h} : {x: b1.x + b1.w + 100, y: 100, w: (L.W - 2 * L.pad - 150) * .54, h: L.H - 200};
  const P = plot('m', b1, [0.3, NB + 0.7], [0, 1.15], {yt: [0, 0.5, 1], yf: v => F(v, 1), xt: [1, 4, 8, 12], xn: 't'});
  n.push(...P.n);
  n.push(tx('mt', b1.x + b1.w / 2, b1.y - 28, '梯度恒为 1 时的一阶矩', 't-mid t-c'));
  const bw = b1.w / (NB + 0.4) * .36;
  for (let i = 1; i <= NB; i++) {
    const o = i <= kb ? 1 : 0;
    n.push(fp('mr' + i, rp(P.X(i) - bw - 1, P.Y(0), bw, P.Y(MRAW[i - 1]) - P.Y(0), 2), 'ink2', .4 * o));
    n.push(fp('mh' + i, rp(P.X(i) + 1, P.Y(0), bw, P.Y(1) - P.Y(0), 2), 'q', .85 * o));
  }
  n.push(line('one', `M${b1.x} ${P.Y(1)}H${b1.x + b1.w}`, 'ink2', 1, .6, true));
  const ly = b1.y - 2;
  n.push(fp('l1', rp(b1.x + 8, ly - 10, 11, 11, 2), 'ink2', .4)); n.push(tx('l1t', b1.x + 24, ly, 'm_{t}（有偏）', 't-sm'));
  n.push(fp('l2', rp(b1.x + 120, ly - 10, 11, 11, 2), 'q', .85)); n.push(tx('l2t', b1.x + 136, ly, 'm̂_{t} = m_{t}/(1−β_{1}^{t})', 't-sm'));
  const Q = plot('e', b2, [1, BT], [0, 7], {logx: true, yt: [1, 3, 5, 7], yf: v => F(v, 0), xt: [1, 10, 100, 300], xn: 't（对数轴）'});
  n.push(...Q.n);
  n.push(tx('et', b2.x + b2.w / 2, b2.y - 28, '有效步长 |Δθ| / η', 't-mid t-c'));
  const m = Math.max(2, Math.round(kc * BT)), xs = [], ys = [], ys2 = [];
  for (let i = 1; i <= m; i++) { xs.push(Q.X(i)); ys.push(Q.Y(EFFNO[i - 1])); ys2.push(Q.Y(1)); }
  n.push(line('eno', polyD(xs, ys), 'k', 2.5, kc > 0 ? 1 : 0));
  n.push(line('ebc', polyD(xs, ys2), 'q', 2.5, kc > 0 ? 1 : 0));
  n.push(tx('enol', Q.X(KMAX + 1) + 8, Q.Y(EFFNO[KMAX]) - 8, '都不修正', 't-sm', 'k', seg(t, .7, .9)));
  n.push(tx('ebcl', Q.X(1.3), Q.Y(1) - 8, 'Adam（都修正）= 1', 't-sm', 'q', seg(t, .7, .9)));
  const tt = Math.min(kb, NB);
  return {nodes: n, ro: `t = ${tt}：m = <b>${F(MRAW[tt - 1], 3)}</b>，m̂ = <b>1.000</b>；不修正时有效步长：t = 1 → ${F(EFFNO[0], 2)}，t = 10 → ${F(EFFNO[9], 2)}，t = 300 → ${F(EFFNO[299], 2)}`};
 }},
{title: 'β<sub>2</sub>：梯度突然变大 10 倍时', dur: 4200, hold: 3400,
 body: '<p>64 个坐标，梯度 = 尺度 × (0.3 + 噪声)，第 300–350 步尺度变成 10（阴影）。m（β<sub>1</sub> = 0.9）十几步就跟上；<span class="k">β<sub>2</sub> = 0.999</span> 的 v 要上千步才跟上：<b>分子变大、分母没变</b>，每步更新冲到原来的好几倍。<span class="q">β<sub>2</sub> = 0.95</span> 的 v 几步就跟上，几乎不冲高。</p><p>突变结束后，0.999 的 v 还「记着」那段大梯度，更新被压小很久；0.95 一两百步就恢复。这是 LLM 预训练普遍用 β<sub>2</sub> = 0.95 的常见解释（Llama 2、DeepSeek-V3 都是 0.9 / 0.95）。</p>',
 f: 'v 的记忆长度 ≈ 1/(1 − β<sub>2</sub>)：0.999 → 1000 步，0.95 → 20 步',
 shapes: [['坐标数', '64'], ['突变', '第 300–350 步 ×10']],
 code: 'opt = MyAdam([p], lr=1.0, betas=(0.9, beta2))\np.grad = s * (0.3 + torch.randn(n))\nrms.append(opt.last_update[0].pow(2).mean().sqrt())',
 draw(L, t) {
  const n = [], nar = L.nar, NT = R999.length, m = Math.max(2, Math.round(seg(t, .03, .95) * NT));
  const bx = {x: L.pad + (nar ? 40 : 60), y: nar ? 80 : 74, w: L.W - 2 * L.pad - (nar ? 56 : 90), h: L.H - (nar ? 150 : 140)};
  const P = plot('b', bx, [0, NT], [0, 1.6], {xt: [0, 300, 350, 600, 1000].filter(v => !(nar && v === 350)), yt: [0, 0.4, 0.8, 1.2, 1.6], yf: v => F(v, 1), xn: '步数'});
  n.push(fp('sh', `M${P.X(300)} ${bx.y}H${P.X(350)}V${bx.y + bx.h}H${P.X(300)}Z`, 'k', .1));
  n.push(...P.n);
  n.push(tx('bt', L.W / 2, nar ? 30 : 34, '每步更新量的 RMS / η', 't-mid t-c'));
  [[R999, 'k', 'a'], [R95, 'q', 'b']].forEach(([R, c, kk]) => {
    const xs = [], ys = [];
    for (let i = 0; i < m; i++) { xs.push(P.X(i + 1)); ys.push(P.Y(R[i])); }
    n.push(line('r' + kk, polyD(xs, ys), c, 1.6));
  });
  const lx = bx.x + bx.w - (nar ? 130 : 160), ly = bx.y + 4;
  n.push(line('lg1', `M${lx} ${ly}h18`, 'k', 3)); n.push(tx('lg1t', lx + 24, ly + 5, 'β_{2} = 0.999', 't-sm'));
  n.push(line('lg2', `M${lx} ${ly + 22}h18`, 'q', 3)); n.push(tx('lg2t', lx + 24, ly + 27, 'β_{2} = 0.95', 't-sm'));
  const pre9 = avg(R999, 200, 300), pre5 = avg(R95, 200, 300);
  const mx9 = Math.max(...R999.slice(300, 350)), mx5 = Math.max(...R95.slice(300, 350));
  return {nodes: n, ro: `突变前 ≈ ${F(pre9, 2)}；突变期间最大：<b>0.999 → ${F(mx9, 2)}（${F(mx9 / pre9, 1)}×）</b>，0.95 → ${F(mx5, 2)}（${F(mx5 / pre5, 1)}×）；突变结束 150 步后：0.999 ${F(avg(R999, 500, 550) / pre9, 2)}×，0.95 ${F(avg(R95, 500, 550) / pre5, 2)}×`};
 }},
{title: 'AdamW：衰减项把参数拉向原点', dur: 4600, hold: 3600,
 body: '<p>把最优点挪到 c = (6, 3)，起点 (−2, −1)，weight decay λ = 0.5（故意很大）。<span class="k">Adam + L2</span> 把 λθ 加进梯度，再被 √v̂ 除；<span class="v">AdamW</span> 把衰减拿到外面，直接 θ ← θ(1 − ηλ)。</p><p>绿色箭头是当前点上 AdamW 的两部分（放大画）：<span class="q">−η m̂/√v̂</span>（每个坐标 ≈ η）和 <span class="v">−ηλθ</span>（指向原点）。两者平衡时 |θ<sub>i</sub>| = 1/λ = 2（虚线框），所以 AdamW 停在框的角上，而 Adam + L2 停在「加了 L2 的损失」的极小点 (4.00, 2.94)。<b>同一个 λ，两种写法得到不同的模型</b>。</p>',
 f: 'AdamW：θ<sub>t</sub> = θ<sub>t−1</sub> − η( m̂<sub>t</sub>/(√v̂<sub>t</sub> + ε) + λθ<sub>t−1</sub> )',
 shapes: [['η, λ', '0.05, 0.5'], ['步数', '3000']],
 code: 'if self.wd and self.decoupled:\n    p.mul_(1 - self.lr * self.wd)   <span class="c"># AdamW</span>\nelif self.wd:\n    g = g + self.wd * p             <span class="c"># Adam + L2</span>',
 draw(L, t) {
  const n = [], xr = [-3, 7], yr = [-1.6, 3.7], C = cpanel(L, xr, yr);
  contours(n, C, C2, [0.3, 1.5, 4, 8, 14, 22, 32, 45, 60]);
  const k = Math.max(1, Math.round(Math.pow(seg(t, .03, .9), 2) * NW));
  const sub = P => { const out = []; for (let i = 0; i <= k; i += Math.max(1, Math.floor(k / 120))) out.push(P[i]); out.push(P[k]); return out; };
  [[AL2, 'k', 'l2'], [AW, 'v', 'aw']].forEach(([R, c, kk]) => {
    const S = sub(R.P);
    n.push(line(kk + 'L', polyD(S.map(p => C.X(p[0])), S.map(p => C.Y(p[1]))), c, 2.2));
    n.push(dotN(kk + 'p', C.X(R.P[k][0]), C.Y(R.P[k][1]), 5.5, c));
  });
  n.push({t: 'path', k: 'box', d: `M${C.X(-2)} ${C.Y(2)}H${C.X(2)}V${C.Y(-1.6)}M${C.X(-2)} ${C.Y(2)}V${C.Y(-1.6)}`, cls: 'pth', stroke: 'v', sw: 1.2, dash: true, o: .8});
  n.push(tx('boxl', C.X(-1.9), C.Y(2) - 8, '|θ_{i}| ≤ 1/λ = 2', 't-sm', 'v'));
  n.push(dotN('org', C.X(0), C.Y(0), 4, 'ink2')); n.push(tx('orgl', C.X(0) + 6, C.Y(0) + 16, '原点', 't-sm'));
  n.push(tx('cl', C.X(C2[0]) - 8, C.Y(C2[1]) - 10, 'c = (6, 3)', 't-sm t-e', 'o'));
  const I = AW.I[k], p = AW.P[k - 1], K = 10;
  const a1 = [p[0] + K * I.u[0], p[1] + K * I.u[1]], a2 = [p[0] + K * I.dec[0], p[1] + K * I.dec[1]];
  n.push(arrowD('au', `M${C.X(p[0])} ${C.Y(p[1])}L${C.X(a1[0])} ${C.Y(a1[1])}`, 'q', 1));
  n.push(arrowD('ad', `M${C.X(p[0])} ${C.Y(p[1])}L${C.X(a2[0])} ${C.Y(a2[1])}`, 'v', 1));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, `第 ${k} 步（箭头放大 ${K} 倍）`, 't-mid t-c'));
  const q = AL2.P[k], w = AW.P[k];
  return {nodes: n, ro: `<b>t = ${k}</b>：Adam + L2 θ = ${V2(q, 3)}；AdamW θ = ${V2(w, 3)}，m̂/√v̂ = ${V2(I.r, 2)}，λθ = ${V2([WD * p[0], WD * p[1]], 2)}`};
 }},
{title: 'warmup + cosine：MiniMind 的 get_lr', dur: 4600, hold: 2800,
 body: '<p>最后切到<b>学习率调度</b>。MiniMind 的 <code>get_lr</code>：前 warmup_ratio·T 步从 0 线性升到峰值，然后余弦衰减——注意终点是<b>峰值的 10%</b>，不是 0（和 Llama 2 的约定一样）。</p><p>为什么要 warmup：Adam 第一步就是 ±η 的 sign 步，早期 v̂ 只用了很少的样本、方差大（RAdam 的论点）；初始化附近地形又更陡。先用小学习率，等 m、v 和参数都「进入状态」再放开。</p>',
 f: 'η<sub>s</sub> = η·s/w &nbsp;(s ≤ w)；&nbsp; η·(0.1 + 0.45(1 + cos π(s−w)/(T−w)))',
 shapes: [['T, w', '200, 20（warmup_ratio = 0.1）'], ['峰值', String(PK)]],
 code: 'def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):\n    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0\n    if warmup > 0 and current_step <= warmup:\n        return lr * current_step / warmup\n    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)\n    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))',
 draw(L, t) {
  const n = [], nar = L.nar, s = Math.max(1, Math.round(seg(t, .05, .95) * TS));
  const bx = {x: L.pad + (nar ? 46 : 70), y: nar ? 80 : 80, w: L.W - 2 * L.pad - (nar ? 62 : 110), h: L.H - (nar ? 170 : 160)};
  const P = plot('l', bx, [0, TS], [0, 0.055], {xt: [0, 20, 100, 200], yt: [0, 0.005, 0.025, 0.05], yf: v => F(v, 3), xn: '步数 s'});
  n.push(fp('wsh', `M${P.X(0)} ${bx.y}H${P.X(20)}V${bx.y + bx.h}H${P.X(0)}Z`, 'o', .1));
  n.push(...P.n);
  const xs = [], ys = [];
  for (let i = 1; i <= TS; i++) { xs.push(P.X(i)); ys.push(P.Y(SCH.cos(i))); }
  n.push(line('cv', polyD(xs, ys), 'o', 3));
  n.push(line('fl', `M${bx.x} ${P.Y(0.1 * PK)}H${bx.x + bx.w}`, 'ink2', 1, .7, true));
  n.push(tx('fll', P.X(nar ? 70 : 110), P.Y(0.1 * PK) + 18, '终点 = 0.1 × 峰值（不是 0）', 't-sm t-c'));
  n.push(tx('wl', P.X(10), bx.y + 18, 'warmup', 't-sm t-c', 'o'));
  n.push(line('cur', `M${P.X(s)} ${bx.y}V${bx.y + bx.h}`, 'accent', 1.5, .8));
  n.push(dotN('cd', P.X(s), P.Y(SCH.cos(s)), 6, 'accent'));
  n.push(tx('ttl', L.W / 2, nar ? 30 : 36, `get_lr(s, 200, ${PK}, warmup_ratio=0.1)`, 't-mid t-c'));
  return {nodes: n, ro: `<b>s = ${s}</b>：lr = <b>${F(SCH.cos(s), 5)}</b>（峰值的 ${F(SCH.cos(s) / PK * 100, 1)}%）${s <= 20 ? '，warmup 中' : ''}`};
 }},
{title: '游标同步：lr 与 loss', dur: 5200, hold: 3000,
 body: '<p>同一个游标走过两张图：上面是 lr，下面是 loss。loss 来自一个小模拟：16 维带噪声的二次函数（曲率 1～100），用 Adam(0.9, 0.95) 按调度真跑 200 步。</p><p><span class="o">warmup + cosine</span>（实线）在 warmup 阶段学习率还小，loss 比<b>恒定 lr</b>（灰虚线）降得慢一点；<b>学习率降下来以后</b>，梯度噪声带来的抖动变小，loss 降到更低的「噪声地板」——恒定 lr 一直在高处抖。这就是训练末期要衰减学习率的原因。</p>',
 f: 'loss<sub>s</sub> = (1/16) Σ<sub>i</sub> ½ h<sub>i</sub> θ<sub>i</sub><sup>2</sup>, &nbsp; g<sub>i</sub> = h<sub>i</sub>θ<sub>i</sub> + 2ξ',
 shapes: [['维度', '16，h 从 1 到 100'], ['优化器', 'Adam β = (0.9, 0.95)']],
 code: 'for s in range(1, T + 1):\n    lr = get_lr(s, T, 0.05, 0.1)\n    for g in opt.param_groups: g["lr"] = lr\n    ...; opt.step()',
 draw(L, t) { return schedDraw(L, t, ['cos', 'cst']); }},
{title: 'cosine vs WSD', dur: 5200, hold: 3600,
 body: '<p><span class="v">WSD</span>（warmup–stable–decay，MiniCPM 提出）：warmup 后<b>保持峰值</b>，只在最后 20% 线性降到 0.1 倍。常数段 loss 和恒定 lr 一样在高处抖；<b>一进入衰减段 loss 就快速下降</b>，最后和 cosine 差不多。</p><p>WSD 的好处：常数段可以任意延长，衰减段可以从任意 checkpoint 分叉；cosine 必须事先定好总步数。比较两者要等衰减结束——只看中途会误以为 WSD 更差。DeepSeek-V3 的调度也是这种「先常数、后衰减」的形状。</p>',
 f: 'WSD：η·s/w → η → 线性降到 0.1η（最后 20%）',
 shapes: [['w', '20 步'], ['衰减段', '第 160–200 步']],
 code: 'def lr_wsd(s, T, peak, warm=0.05, decay=0.2, final=0.1):\n    w, d0 = int(warm * T), int((1 - decay) * T)\n    if s <= w: return peak * s / w\n    if s <= d0: return peak\n    return peak * (1 - (1 - final) * (s - d0) / (T - d0))\nlr = lr_wsd(s, 200, 0.05, warm=0.1, decay=0.2, final=0.1)',
 draw(L, t) { return schedDraw(L, t, ['cos', 'wsd', 'cst']); }}
];

/* 第 12、13 步共用：上面 lr，下面 loss（对数轴），游标同步 */
function schedDraw(L, t, keys) {
  const n = [], nar = L.nar, s = Math.max(1, Math.round(seg(t, .04, .96) * TS));
  const gap = nar ? 62 : 58, top = nar ? 56 : 60;
  const hh = (L.H - top - gap - (nar ? 40 : 40));
  const b1 = {x: L.pad + (nar ? 46 : 70), y: top, w: L.W - 2 * L.pad - (nar ? 62 : 110), h: hh * .36};
  const b2 = {x: b1.x, y: b1.y + b1.h + gap, w: b1.w, h: hh * .64};
  const P = plot('l', b1, [0, TS], [0, 0.055], {yt: [0, 0.025, 0.05], yf: v => F(v, 3)});
  const Q = plot('s', b2, [0, TS], [1e-3, 30], {logy: true, xt: [0, 50, 100, 150, 200], yt: [1e-3, 1e-2, 1e-1, 1, 10], yf: v => v >= 1 ? F(v, 0) : String(v), xn: '步数 s'});
  n.push(...P.n, ...Q.n);
  n.push(tx('t1', b1.x + 6, b1.y - 10, '学习率', 't-sm'));
  n.push(tx('t2', b2.x + 6, b2.y - 10, 'loss（对数轴）', 't-sm'));
  const sty = {cos: ['o', false, 'warmup + cosine'], wsd: ['v', false, 'WSD'], cst: ['ink2', true, '恒定 lr']};
  keys.forEach(kk => {
    const [c, dash] = sty[kk];
    const xs = [], ys = [], zs = [];
    for (let i = 1; i <= TS; i++) { xs.push(P.X(i)); ys.push(P.Y(SCH[kk](i))); }
    for (let i = 1; i <= s; i++) zs.push(Q.Y(LOSS[kk][i - 1]));
    n.push(line('lr' + kk, polyD(xs, ys), c, kk === 'cst' ? 1.6 : 2.6, 1, dash));
    n.push(line('ls' + kk, polyD(xs.slice(0, s), zs), c, kk === 'cst' ? 1.3 : 1.8, kk === 'cst' ? .8 : 1, dash));
    n.push(dotN('ld' + kk, P.X(s), P.Y(SCH[kk](s)), 4.5, c));
    n.push(dotN('sd' + kk, Q.X(s), Q.Y(LOSS[kk][s - 1]), 4.5, c));
  });
  n.push(line('cur', `M${P.X(s)} ${b1.y - 4}V${b2.y + b2.h}`, 'accent', 1.3, .7));
  const lx = b2.x + b2.w - (nar ? 150 : 170), ly = b2.y + 6;
  keys.forEach((kk, i) => { const [c, dash, nm] = sty[kk];
    n.push(line('lg' + kk, `M${lx} ${ly + i * 20}h18`, c, 3, 1, dash)); n.push(tx('lgt' + kk, lx + 24, ly + i * 20 + 5, nm, 't-sm')); });
  const parts = keys.map(kk => `${sty[kk][2]}：lr ${F(SCH[kk](s), 4)}，loss <b>${fe(LOSS[kk][s - 1])}</b>`).join('；');
  const fin = s >= TS - 2 ? `<br>最后 20 步平均 loss：${keys.map(kk => `${sty[kk][2]} ${fe(tail(kk))}`).join('，')}` : '';
  return {nodes: n, ro: `<b>s = ${s}</b>　${parts}${fin}`};
}

VZ.player({steps, layout, state: {}});
