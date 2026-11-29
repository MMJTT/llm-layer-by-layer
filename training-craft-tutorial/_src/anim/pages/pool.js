/* ---------- data: everything below is computed here with fixed seeds ---------- */
/* Part A：一张 6×6 特征图，2×2 窗口、stride 2 */
const rA = RNG(20261208);
const X = Array.from({length: 6}, () => Array.from({length: 6}, () => +(rA() * 9).toFixed(1)));
const XS = X.map(row => [0, ...row.slice(0, 5)]);                       /* 整张图向右平移 1 像素，左边补 0 */
function pool2(A, mode) {
  const Y = [], ARG = [];
  for (let i = 0; i < 3; i++) {
    Y.push([]); ARG.push([]);
    for (let j = 0; j < 3; j++) {
      const w = [[2 * i, 2 * j], [2 * i, 2 * j + 1], [2 * i + 1, 2 * j], [2 * i + 1, 2 * j + 1]];
      if (mode === 'max') { let b = w[0]; w.forEach(p => { if (A[p[0]][p[1]] > A[b[0]][b[1]]) b = p; }); Y[i].push(A[b[0]][b[1]]); ARG[i].push(b); }
      else { Y[i].push(w.reduce((s, p) => s + A[p[0]][p[1]], 0) / 4); ARG[i].push(null); }
    }
  }
  return {Y, ARG};
}
const MX = pool2(X, 'max'), AV = pool2(X, 'avg'), MXS = pool2(XS, 'max'), AVS = pool2(XS, 'avg');
const same = (A, B) => { let n = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (Math.abs(A[i][j] - B[i][j]) < 1e-9) n++; return n; };
const SAME_MAX = same(MX.Y, MXS.Y), SAME_AVG = same(AV.Y, AVS.Y);
const G = [[1, -2, 0.5], [3, 1.5, -1], [-0.5, 2, 1]];                   /* 上游梯度 dL/dy，和 notebook 2.2 节一样 */
const DXM = X.map(() => Array(6).fill(null)), DXA = X.map(() => Array(6).fill(0));
for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
  const [u, v] = MX.ARG[i][j]; DXM[u][v] = G[i][j];
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) DXA[2 * i + a][2 * j + b] = G[i][j] / 4;
}
/* GAP：3 个通道 */
const CH = [X, randM(rA, 6, 6, 1.5, 1), randM(rA, 6, 6, 1.0, 1).map(r => r.map(v => +(v + 2).toFixed(1)))];
const GAPV = CH.map(c => c.flat().reduce((s, v) => s + v, 0) / 36);

/* Part B：两条序列，D = 4。A 长 6，B 长 4（右 padding 补 2 个 pad） */
const rB = RNG(20261129);
const TA = ['小', '猫', '爱', '吃', '鱼', '。'], TB = ['你', '好', '呀', '！', 'pad', 'pad'];
const HA = randM(rB, 6, 4, 1.0), HBr = randM(rB, 4, 4, 1.0);
const HBp = randM(rB, 2, 4, 1.0).map(r => r.map(v => +(v + 1.6).toFixed(2)));   /* pad 位置的「垃圾」隐状态 */
const HB = HBr.concat(HBp);                                                       /* 右 padding：真 token 在前 */
const HBL = HBp.concat(HBr);                                                      /* 左 padding：pad 在前（真 token 的值不变，见 notebook 5.1） */
const MB = [1, 1, 1, 1, 0, 0];
const colMean = R => R[0].map((_, d) => R.reduce((s, r) => s + r[d], 0) / R.length);
const colMax = R => R[0].map((_, d) => Math.max(...R.map(r => r[d])));
const WRONG = colMean(HB), RIGHT = colMean(HBr), MAXB = colMax(HBr);
const ARGMAXB = HBr[0].map((_, d) => { let b = 0; HBr.forEach((r, t) => { if (r[d] > HBr[b][d]) b = t; }); return b; });
const QV = [0.8, -0.6, 0.4, 0.8];                                                 /* 一个「已经学好」的 query（示意） */
const SC = HB.map((h, t) => MB[t] ? h.reduce((s, v, d) => s + v * QV[d], 0) / 2 : null);   /* /√D，D = 4 */
const SMAX = Math.max(...SC.filter(v => v != null));
const EX = SC.map(v => v == null ? 0 : Math.exp(v - SMAX)), ZS = EX.reduce((a, b) => a + b, 0);
const ALPHA = EX.map(v => v / ZS);
const EATT = HB[0].map((_, d) => HB.reduce((s, h, t) => s + ALPHA[t] * h[d], 0));
/* 单测：同一句话（B）单独跑 vs 放进 batch 跑 */
const cos = (u, v) => { const a = u.reduce((s, x, i) => s + x * v[i], 0), nu = Math.hypot(...u), nv = Math.hypot(...v); return a / nu / nv; };
const attnPool = (Hs, M) => { const s = Hs.map((h, t) => M[t] ? h.reduce((a, v, d) => a + v * QV[d], 0) / 2 : -Infinity), m = Math.max(...s), ex = s.map(v => Math.exp(v - m)), z = ex.reduce((a, b) => a + b, 0); return Hs[0].map((_, d) => Hs.reduce((a, h, t) => a + ex[t] / z * h[d], 0)); };
const EATT_SOLO = attnPool(HBr, [1, 1, 1, 1]);
const TESTS = [
  ['H.mean(1)', cos(colMean(HBr), WRONG), false],
  ['masked mean', cos(colMean(HBr), RIGHT), true],
  ['masked max（填 −∞）', cos(colMax(HBr), MAXB), true],
  ['H[:, -1]（右 padding）', cos(HBr[3], HB[5]), false],
  ['last_pool（按 mask 找）', cos(HBr[3], HB[3]), true],
  ['attention（pad 为 −∞）', cos(EATT_SOLO, attnPool(HB, MB)), true]
];
const NORM_R = Math.hypot(...RIGHT);
const SUM = a => a.map((v, i) => i === 0 ? F(v) : (v < 0 ? ' − ' : ' + ') + F(Math.abs(v))).join('');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(640, Math.min(720, W * 1.8))) : Math.round(Math.max(500, Math.min(580, W * 0.62)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- small builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arw = (k, d, o, c = 'ink2') => ({t: 'path', k, d, cls: 'arr', mk: c, stroke: c === 'ink2' ? null : c, o});
const ring = (k, x, y, w, h, o, c = 'accent', dash) => ({t: 'path', k, d: rp(x, y, w, h, 6), cls: 'pth', stroke: c, sw: 2.5, o, dash});
const mat = (k, x, y, data, cs, o = {}) => Object.assign({t: 'mat', k, x, y, data, cs, kind: 'x', label: '', shape: ''}, o);
const dec = cs => cs < 33 ? 1 : 2;

/* Part A：输入在左（窄屏在上），输出在右（窄屏在下） */
function geoA(L, nOut = 1) {
  if (!L.nar) {
    const gap = 96, cs = Math.min(54, (L.H - 150) / 6, (L.W - 2 * L.pad - gap - 60) / 9);
    const cs2 = nOut === 1 ? cs : Math.min(cs, (6 * cs - 56) / 6);
    const tw = 6 * cs + gap + 3 * cs2, x0 = (L.W - tw) / 2 + 10, y0 = (L.H - 6 * cs) / 2 + 6;
    const ox = x0 + 6 * cs + gap;
    const outs = nOut === 1 ? [{x: ox, y: y0 + 1.5 * cs}] : [{x: ox, y: y0}, {x: ox, y: y0 + 6 * cs - 3 * cs2}];
    return {cs, cs2, X: {x: x0, y: y0}, outs};
  }
  const cs = Math.min(46, (L.W - 2 * L.pad - 30) / 6), x0 = (L.W - 6 * cs) / 2 + 8, y0 = 58;
  const cs2 = nOut === 1 ? cs : Math.min(cs, (L.W - 2 * L.pad - 60) / 6);
  const oy = y0 + 6 * cs + 86;
  const outs = nOut === 1 ? [{x: (L.W - 3 * cs) / 2, y: oy}] : [{x: L.W / 2 - 3 * cs2 - 22, y: oy}, {x: L.W / 2 + 22, y: oy}];
  return {cs, cs2, X: {x: x0, y: y0}, outs};
}
const CL6 = ['0', '1', '2', '3', '4', '5'];

/* Part B：两条序列并排，结果在右（窄屏在下） */
function geoB(L) {
  if (!L.nar) {
    const RL = 46, gap = 60, cs = Math.min(46, (L.W - 2 * L.pad - 2 * RL - 2 * gap - 40) / 12, (L.H - 170) / 6);
    const tw = 2 * RL + 12 * cs + 2 * gap, x0 = (L.W - tw) / 2 + RL, y0 = (L.H - 6 * cs) / 2 - 6;
    return {cs, RL, A: {x: x0, y: y0}, B: {x: x0 + 4 * cs + gap + RL, y: y0}, O: {x: x0 + 8 * cs + 2 * gap + RL, y: y0}};
  }
  const RL = 30, gap = 14, cs = Math.min(38, (L.W - 2 * L.pad - 2 * RL - gap) / 8);
  const tw = 2 * RL + 8 * cs + gap, x0 = (L.W - tw) / 2 + RL, y0 = 70;
  return {cs, RL, A: {x: x0, y: y0}, B: {x: x0 + 4 * cs + gap + RL, y: y0}, O: {x: (L.W - 4 * cs) / 2, y: y0 + 6 * cs + 100}};
}
const DL = ['d0', 'd1', 'd2', 'd3'];
function seqMats(g, o = {}) {
  const n = [];
  const nar = g.RL < 40;
  n.push(mat('HA', g.A.x, g.A.y, HA, g.cs, {name: 'H[A]', label: nar ? 'A（长 6）' : '序列 A（长 6）', cl: DL, rl: TA, dec: dec(g.cs), num: true, op: o.opA}));
  n.push(mat('HB', g.B.x, g.B.y, o.HB || HB, g.cs, {name: 'H[B]', label: o.labB || (nar ? 'B（4 + 2 pad）' : '序列 B（长 4 + 2 pad）'), cl: DL, rl: o.rlB || TB, dec: dec(g.cs), num: true,
    op: o.opB || ((i) => MB[i] ? 1 : .45), mask: o.maskB, pos: o.posB, rlop: o.rlopB}));
  return n;
}

const C_POOL = 'def pool2d_unfold(x, k, s=None, p=0, mode="max"):\n    cols = F.unfold(xp, k, stride=s)        <span class="c"># 每列一个窗口</span>\n    cols = cols.view(N, C, k * k, Ho * Wo)\n    y = cols.max(dim=2).values if mode == "max" \\\n        else cols.mean(dim=2)';

/* ---------- steps ---------- */
const steps = [
{title: 'max pool：2×2 窗口滑过 6×6 特征图', dur: 6400, hold: 1800,
 body: '<p>一个 <b>2×2</b> 窗口、<b>stride 2</b> 在 6×6 特征图上滑：每停一次取窗口里的<b>最大值</b>（框出来的格子），飞到输出的对应位置。窗口互不重叠，9 次停留得到 3×3 的输出。</p><p>池化没有参数，按通道各算各的。</p>',
 f: 'y<sub>ij</sub> = max<sub>(u,v)∈窗口(i,j)</sub> x<sub>uv</sub>, &nbsp; H<sub>out</sub> = ⌊(6 − 2)/2⌋ + 1 = 3',
 shapes: [['x', '[N, C, 6, 6]'], ['y', '[N, C, 3, 3]']],
 code: 'y, idx = F.max_pool2d(x, kernel_size=2, return_indices=True)\n<span class="c"># stride 默认 = kernel_size</span>',
 draw(L, t) {
  const g = geoA(L), cs = g.cs, n = [];
  const w = t >= 1 ? 9 : Math.floor(t * 9), wi = Math.min(8, w), I = Math.floor(wi / 3), J = wi % 3, sub = t >= 1 ? 1 : (t * 9) % 1;
  const [u, v] = MX.ARG[I][J];
  n.push(mat('X', g.X.x, g.X.y, X, cs, {name: 'x', label: 'x：6×6 特征图', cl: CL6, vmax: 9, boxes: t < 1 ? [{r: 2 * I, c: 2 * J, h: 2, w: 2}, {r: u, c: v, h: 1, w: 1, a: true}] : []}));
  n.push(mat('Y', g.outs[0].x, g.outs[0].y, MX.Y, cs, {kind: 'o', name: 'y', label: 'y = maxpool(x)', vmax: 9, reveal: t >= 1 ? 9 : w, boxes: t < 1 ? [{r: I, c: J, h: 1, w: 1, a: true}] : []}));
  if (t < 1) {
    const p = ease(seg(sub, .25, .85));
    n.push(mat('fly', lerp(g.X.x + v * cs, g.outs[0].x + J * cs, p), lerp(g.X.y + u * cs, g.outs[0].y + I * cs, p), [[X[u][v]]], cs, {kind: 'o', vmax: 9, o: sub > .2 && sub < .95 ? 1 : 0}));
  }
  if (!L.nar) n.push(arw('ar', `M${g.X.x + 6 * cs + 16} ${g.outs[0].y + 1.5 * cs}H${g.outs[0].x - 16}`, 1, 'o'));
  else n.push(arw('ar', `M${L.W / 2} ${g.X.y + 6 * cs + 18}V${g.outs[0].y - 36}`, 1, 'o'));
  const win = [X[2 * I][2 * J], X[2 * I][2 * J + 1], X[2 * I + 1][2 * J], X[2 * I + 1][2 * J + 1]];
  return {nodes: n, ro: t < 1 ? `窗口 (${I}, ${J})：max(${win.map(a => F(a, 1)).join(', ')}) = <b>${F(MX.Y[I][J], 1)}</b>，来自 x[${u}, ${v}]` : `9 个窗口的最大值组成 3×3 输出；每个输出都「记住」了自己来自哪个位置（反向时要用）。`};
 }},
{title: 'avg pool：同一个窗口取平均', dur: 4200, hold: 2400,
 body: '<p>同样的窗口，avg pool 取 4 个数的<b>平均</b>。和 max pool 对比：max 只保留最强的响应，avg 把整个窗口都考虑进来，输出更「平滑」。</p><p>有 padding 时 PyTorch 默认 <b>count_include_pad=True</b>：补的 0 也算进分母。</p>',
 f: 'y<sub>ij</sub> = ¼ Σ<sub>(u,v)∈窗口(i,j)</sub> x<sub>uv</sub>',
 shapes: [['y<sup>max</sup>, y<sup>avg</sup>', '[N, C, 3, 3]']],
 code: C_POOL,
 draw(L, t) {
  const g = geoA(L, 2), cs = g.cs, c2 = g.cs2, n = [];
  const w = t >= 1 ? 9 : Math.floor(t * 9), wi = Math.min(8, w), I = Math.floor(wi / 3), J = wi % 3;
  n.push(mat('X', g.X.x, g.X.y, X, cs, {name: 'x', label: 'x：6×6 特征图', cl: CL6, vmax: 9, boxes: t < 1 ? [{r: 2 * I, c: 2 * J, h: 2, w: 2}] : []}));
  n.push(mat('Y', g.outs[0].x, g.outs[0].y, MX.Y, c2, {kind: 'o', name: 'max', label: 'max pool', vmax: 9, dec: 1}));
  n.push(mat('YA', g.outs[1].x, g.outs[1].y, AV.Y, c2, {kind: 'v', name: 'avg', label: 'avg pool', vmax: 9, reveal: w, dec: c2 < 40 ? 1 : 2, boxes: t < 1 ? [{r: I, c: J, h: 1, w: 1, a: true}] : []}));
  const win = [X[2 * I][2 * J], X[2 * I][2 * J + 1], X[2 * I + 1][2 * J], X[2 * I + 1][2 * J + 1]];
  const mm = MX.Y.flat().reduce((a, b) => a + b, 0) / 9, ma = AV.Y.flat().reduce((a, b) => a + b, 0) / 9;
  return {nodes: n, ro: t < 1 ? `窗口 (${I}, ${J})：(${win.map(a => F(a, 1)).join(' + ')}) / 4 = <b>${F(AV.Y[I][J])}</b>，max 是 ${F(MX.Y[I][J], 1)}` : `max pool 输出的平均 ${F(mm)}，avg pool 输出的平均 ${F(ma)}：max 总是 ≥ avg。`};
 }},
{title: '平移 1 像素：max pool 的输出有几格没变', dur: 2600, hold: 3000,
 body: `<p>把整张图<b>向右平移 1 像素</b>（左边补 0）。卷积特征图会跟着平移，每个格子的值都变了；max pool 只看窗口里的最大值，如果最大值移动后还在同一个窗口里，输出就<b>不变</b>。</p><p>这张图上 max pool 有 <b>${SAME_MAX} / 9</b> 格没变（框出），avg pool 只有 ${SAME_AVG} / 9 格。这就是「对小于窗口的平移有局部容忍」；平移跨过窗口边界，输出照样会变。</p>`,
 f: 'x′<sub>u,v</sub> = x<sub>u,v−1</sub> &nbsp;（右移 1 像素）',
 shapes: [['不变的格数', `max ${SAME_MAX}/9，avg ${SAME_AVG}/9`]],
 code: 'def shift_right(x, d):\n    return F.pad(x, (d, 0))[..., :-d]   <span class="c"># 左边补 0</span>\ny1 = F.max_pool2d(shift_right(x, 1), 2)',
 draw(L, t) {
  const g = geoA(L, 2), cs = g.cs, c2 = g.cs2, n = [], e = ease(t);
  const unchanged = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (Math.abs(MX.Y[i][j] - MXS.Y[i][j]) < 1e-9) unchanged.push({r: i, c: j, h: 1, w: 1, a: true, op: seg(t, .5, 1)});
  n.push(mat('X', g.X.x, g.X.y, XS, cs, {name: 'x′', label: 'x′：右移 1 像素（第 0 列补 0）', cl: CL6, vmax: 9, vis: (i, j) => j > 0 || e > .3}));
  n.push(mat('Y', g.outs[0].x, g.outs[0].y, MX.Y, c2, {kind: 'o', name: 'max(x)', label: 'maxpool(x)', vmax: 9, dec: 1}));
  n.push(mat('YA', g.outs[1].x, g.outs[1].y, MXS.Y, c2, {kind: 'o', name: 'max(x′)', label: 'maxpool(x′)', vmax: 9, dec: 1, boxes: unchanged, reveal: Math.floor(e * 9.5)}));
  return {nodes: n, ro: `平移后 max pool 输出 9 格里有 <b>${SAME_MAX}</b> 格和原来完全相同；avg pool 只有 <b>${SAME_AVG}</b> 格相同（4 个数里只要有一个变了，平均就变）。`};
 }},
{title: '反向：max pool 的梯度只回到最大值', dur: 6400, hold: 2200,
 body: '<p>上游传来 3×3 的梯度 g = ∂L/∂y。max pool 的反向是一次<b>路由</b>：每个 g<sub>ij</sub> 原样送回它的窗口里<b>前向时的最大值位置</b>（前向记下的 argmax），窗口里另外 3 格梯度为 0。</p><p>36 个输入只有 9 个拿到梯度：没被选中的特征这一步<b>学不到东西</b>。</p>',
 f: '∂y<sub>ij</sub>/∂x<sub>uv</sub> = 1[(u,v) = argmax<sub>窗口(i,j)</sub> x]',
 shapes: [['g = ∂L/∂y', '[N, C, 3, 3]'], ['∂L/∂x', '[N, C, 6, 6]，只有 9 个非零']],
 code: 'man = torch.zeros(36).scatter_(0, idx.flatten(), g.flatten())\ncheck("max pool 梯度", x.grad, man.view(1, 1, 6, 6))',
 draw(L, t) {
  const g = geoA(L), cs = g.cs, n = [];
  const w = t >= 1 ? 9 : Math.floor(t * 9), wi = Math.min(8, w), I = Math.floor(wi / 3), J = wi % 3, sub = t >= 1 ? 1 : (t * 9) % 1;
  const [u, v] = MX.ARG[I][J];
  /* 梯度矩阵放在左边（窄屏放上面），上游 g 放在右边（窄屏下面）：箭头从 g 指回 x */
  const done = (a, b) => { for (let q = 0; q < Math.min(9, w + (sub > .85 ? 1 : 0)); q++) { const p = MX.ARG[Math.floor(q / 3)][q % 3]; if (p[0] === a && p[1] === b) return true; } return false; };
  n.push(mat('X', g.X.x, g.X.y, DXM, cs, {kind: 's', name: '∂L/∂x', label: '∂L/∂x（空白 = 0）', cl: CL6, vmax: 3, dec: 1, vis: (a, b) => DXM[a][b] != null && (t >= 1 || done(a, b)), boxes: t < 1 ? [{r: 2 * I, c: 2 * J, h: 2, w: 2}, {r: u, c: v, h: 1, w: 1, a: true}] : []}));
  n.push(mat('Y', g.outs[0].x, g.outs[0].y, G, cs, {kind: 's', name: 'g', label: 'g = ∂L/∂y（上游梯度）', vmax: 3, dec: 1, boxes: t < 1 ? [{r: I, c: J, h: 1, w: 1, a: true}] : []}));
  if (t < 1) {
    const p = ease(seg(sub, .2, .85));
    n.push(mat('fly', lerp(g.outs[0].x + J * cs, g.X.x + v * cs, p), lerp(g.outs[0].y + I * cs, g.X.y + u * cs, p), [[G[I][J]]], cs, {kind: 's', vmax: 3, dec: 1, o: sub > .15 && sub < .95 ? 1 : 0}));
  }
  if (!L.nar) n.push(arw('ar', `M${g.outs[0].x - 16} ${g.outs[0].y + 1.5 * cs}H${g.X.x + 6 * cs + 16}`, 1, 's'));
  else n.push(arw('ar', `M${L.W / 2} ${g.outs[0].y - 36}V${g.X.y + 6 * cs + 18}`, 1, 's'));
  return {nodes: n, ro: t < 1 ? `g[${I}, ${J}] = ${F(G[I][J], 1)} → 只送到 x[${u}, ${v}]（前向时这个窗口的最大值 ${F(X[u][v], 1)}）` : `只有 9 个位置拿到梯度，其余 27 个为 0。`};
 }},
{title: '反向：avg pool 把梯度平均分给 4 格', dur: 3600, hold: 2400,
 body: '<p>avg pool 是线性的：每个输出等于 4 个输入的平均，所以每个 g<sub>ij</sub> 被<b>除以 4</b>，均匀地撒回窗口里的 4 格。</p><p>36 个输入都拿到梯度，但每个只有上游的 1/4。窗口重叠（k &gt; s）时，同一个位置属于多个窗口，梯度要<b>累加</b>。</p>',
 f: '∂y<sub>ij</sub>/∂x<sub>uv</sub> = 1/4 &nbsp; for (u,v) ∈ 窗口(i,j)',
 shapes: [['∂L/∂x', '[N, C, 6, 6]，每格 = g/4']],
 code: 'man = (g / 4).repeat_interleave(2, dim=2)\n           .repeat_interleave(2, dim=3)\ncheck("avg pool 梯度", x.grad, man)',
 draw(L, t) {
  const g = geoA(L), cs = g.cs, n = [];
  const w = t >= 1 ? 9 : Math.floor(t * 9), wi = Math.min(8, w), I = Math.floor(wi / 3), J = wi % 3;
  n.push(mat('X', g.X.x, g.X.y, DXA, cs, {kind: 's', name: '∂L/∂x', label: '∂L/∂x = g / 4', cl: CL6, vmax: 3, dec: 3 > 2 && cs >= 44 ? 2 : 1, vis: (a, b) => t >= 1 || Math.floor(a / 2) * 3 + Math.floor(b / 2) < w + 1, boxes: t < 1 ? [{r: 2 * I, c: 2 * J, h: 2, w: 2, a: true}] : []}));
  n.push(mat('Y', g.outs[0].x, g.outs[0].y, G, cs, {kind: 's', name: 'g', label: 'g = ∂L/∂y', vmax: 3, dec: 1, boxes: t < 1 ? [{r: I, c: J, h: 1, w: 1, a: true}] : []}));
  if (!L.nar) n.push(arw('ar', `M${g.outs[0].x - 16} ${g.outs[0].y + 1.5 * cs}H${g.X.x + 6 * cs + 16}`, 1, 's'));
  else n.push(arw('ar', `M${L.W / 2} ${g.outs[0].y - 36}V${g.X.y + 6 * cs + 18}`, 1, 's'));
  return {nodes: n, ro: `g[${I}, ${J}] = ${F(G[I][J], 1)} → 窗口里 4 格各得 <b>${F(G[I][J] / 4, 3)}</b>`};
 }},
{title: 'global average pooling：整张图压成一个数', dur: 3400, hold: 2800,
 body: `<p>GAP 把每个通道的整张 H×W 图<b>平均成一个数</b>：C 个通道 → 长度 C 的向量，再接一层小 FC 分类。</p><p>对比「展平 + FC」：这 3 个 6×6 通道展平是 108 维，FC 到 10 类要 1,090 个参数；GAP 后只要 3×10 + 10 = 40 个。ResNet-50 最后 7×7×2048：展平 + 1000 类 FC 约 100M 参数，GAP + FC 只要 2.05M。GAP 还和位置无关、能画 CAM。</p>`,
 f: 'GAP(x)<sub>c</sub> = (1/HW) Σ<sub>u,v</sub> x<sub>c,u,v</sub>',
 shapes: [['x', '[N, C, H, W] = [1, 3, 6, 6]'], ['GAP(x)', '[N, C] = [1, 3]']],
 code: 'g = nn.AdaptiveAvgPool2d(1)(feat).flatten(1)\ncheck("GAP", g, feat.mean(dim=(2, 3)))\nlogits = fc(g)      <span class="c"># nn.Linear(C, n_cls)</span>',
 draw(L, t) {
  const n = [], nar = L.nar, e = ease(t);
  const gap = nar ? 12 : 30, cs = nar ? Math.min(19, (L.W - 2 * L.pad - 2 * gap) / 18) : Math.min(30, (L.W - 2 * L.pad - 2 * gap) / 18, (L.H - 250) / 6);
  const tw = 18 * cs + 2 * gap, x0 = (L.W - tw) / 2, y0 = nar ? 80 : 70;
  const kinds = ['x', 'q', 'v'];
  CH.forEach((c, k) => {
    const xx = x0 + k * (6 * cs + gap);
    n.push(mat('C' + k, xx, y0, c, cs, {kind: kinds[k], name: 'x' + k, label: `通道 ${k}：6×6`, num: false, vmax: 9, op: () => 1 - .55 * seg(t, .5, 1)}));
  });
  const ocs = 48, ox = (L.W - 3 * ocs) / 2, oy = y0 + 6 * cs + (nar ? 120 : 110);
  n.push(mat('GV', ox, oy, [GAPV], ocs, {kind: 'o', name: 'GAP', label: 'GAP(x)：每个通道 1 个数', lpos: 'bottom', reveal: Math.floor(e * 3.3), cl: ['c0', 'c1', 'c2'], vmax: 9}));
  CH.forEach((c, k) => {
    const sx = x0 + k * (6 * cs + gap) + 3 * cs, sy = y0 + 6 * cs + 6, ex = ox + (k + .5) * ocs, ey = oy - 26;
    n.push(arw('a' + k, `M${sx} ${sy}C${sx} ${sy + 50},${ex} ${ey - 40},${ex} ${ey}`, seg(t, k * .2, k * .2 + .4), 'o'));
  });
  if (!nar) n.push(tx('pc', L.W / 2, oy + ocs + 66, '展平 + FC(10 类)：108×10 + 10 = 1,090 个参数　｜　GAP + FC：3×10 + 10 = 40 个', 't-sm t-c', null, seg(t, .6, 1)));
  const k = Math.min(2, Math.floor(e * 3));
  return {nodes: n, ro: `通道 ${k}：36 个数的和 ${F(GAPV[k] * 36, 1)} / 36 = <b>${F(GAPV[k])}</b>`};
 }},
{title: 'LLM：一个 batch 里两条长度不同的序列', dur: 1600, hold: 3000,
 body: '<p>切到序列。每个 token 一个 D = 4 的隐状态（最后一层输出）。序列 A 有 6 个 token，B 只有 4 个，batch 要求等长，于是 B 末尾补 2 个 <b>pad</b>（右 padding）。</p><p>pad 位置也会算出隐状态，但那是<b>垃圾值</b>（半透明的两行）。attention_mask 记录哪些是真 token：A 是 [1,1,1,1,1,1]，B 是 [1,1,1,1,0,0]。</p>',
 f: 'H ∈ ℝ<sup>B×T×D</sup>, &nbsp; M ∈ {0,1}<sup>B×T</sup>',
 shapes: [['H', '[B, T, D] = [2, 6, 4]'], ['M', '[B, T] = [2, 6]']],
 code: 'ids, mask = pad_batch(seqs, "right")\nH = lm.model(ids, attention_mask=mask)[0]   <span class="c"># [B, T, D]</span>',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, n = seqMats(g);
  const mx = (p, i) => p.x + 4 * cs + 8;
  if (!L.nar) [[g.A, [1, 1, 1, 1, 1, 1], 'A'], [g.B, MB, 'B']].forEach(([p, m, s]) => {
    m.forEach((v, i) => n.push(tx(`m${s}${i}`, mx(p, i), p.y + (i + .5) * cs + 5, 'M=' + v, 't-sm', v ? null : 'k', seg(t, .3 + i * .1, .5 + i * .1))));
  });
  else n.push(tx('mm', L.W / 2, g.B.y + 6 * cs + 56, 'M[A] = [1,1,1,1,1,1]，M[B] = [1,1,1,1,0,0]', 't-sm t-c', null, seg(t, .3, .8)));
  n.push(ring('padr', g.B.x - 3, g.B.y + 4 * cs - 3, 4 * cs + 6, 2 * cs + 6, seg(t, .5, 1), 'k', true));
  n.push(tx('padt', g.B.x + 2 * cs, g.B.y + 6 * cs + 26, 'pad：垃圾隐状态', 't-sm t-c', 'k', seg(t, .5, 1)));
  return {nodes: n, ro: `B 的 pad 行（第 4、5 行）也有数，例如 H[B, 4] = [${HB[4].map(v => F(v)).join(', ')}]，但它们不属于这句话。`};
 }},
{title: '错误的 mean：把 pad 也平均进去', dur: 2600, hold: 3000,
 body: '<p>最常见的 bug：<b>H.mean(dim=1)</b>。它把 B 的 6 行全部相加再除以 6：pad 的垃圾值进了分子，分母也从 4 变成 6。</p><p>更糟的是：同一句话放进不同的 batch，补的 pad 数不同，句向量就不同。</p>',
 f: 'e<sub>wrong</sub> = (1/T) Σ<sub>t=1..T</sub> H<sub>t</sub> &nbsp;（T = 6）',
 shapes: [['e', '[B, D]']],
 code: 'e = H.mean(dim=1)            <span class="c"># ✗ pad 也被平均</span>',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, n = seqMats(g, {opB: () => 1});
  n.push(ring('allr', g.B.x - 3, g.B.y - 3, 4 * cs + 6, 6 * cs + 6, seg(t, 0, .4), 'k'));
  n.push(mat('EW', g.O.x, g.O.y + (L.nar ? 0 : 2.5 * cs), [WRONG], cs, {num: true, kind: 'k', name: 'e_wrong', label: 'H.mean(1)：6 行 / 6', cl: L.nar ? null : DL, reveal: Math.floor(seg(t, .3, 1) * 4.2), dec: dec(cs)}));
  return {nodes: n, ro: `d0：(${SUM(HB.map(r => r[0]))}) / 6 = <b>${F(WRONG[0])}</b>`};
 }},
{title: '正确的 masked mean：只平均真 token', dur: 2600, hold: 3200,
 body: '<p>乘上 mask：pad 行变成 0，不进分子；分母是 mask 的和（真 token 数 4）。这样 B 的句向量和「单独跑、不补 pad」完全一样。</p><p>和上一步的错误结果逐维对比，差距就是 pad 带来的污染。</p>',
 f: 'e = Σ<sub>t</sub> M<sub>t</sub>H<sub>t</sub> / Σ<sub>t</sub> M<sub>t</sub>',
 shapes: [['M.unsqueeze(-1)', '[B, T, 1]'], ['e', '[B, D]']],
 code: 'def mean_pool(H, M):\n    m = M.unsqueeze(-1).to(H.dtype)\n    return (H * m).sum(1) / m.sum(1).clamp(min=1e-9)',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, e = ease(t);
  const n = seqMats(g, {opB: (i) => MB[i] ? 1 : 1 - .85 * e});
  n.push(ring('allr', g.B.x - 3, g.B.y - 3, 4 * cs + 6, 4 * cs + 6, 1, 'v'));
  const oy = g.O.y + (L.nar ? 0 : 1.5 * cs);
  n.push(mat('EW', g.O.x, oy, [WRONG], cs, {kind: 'k', name: 'e_wrong', label: '错：H.mean(1)', dec: dec(cs), cl: L.nar ? null : DL}));
  n.push(mat('ER', g.O.x, oy + cs + (L.nar ? 46 : 52), [RIGHT], cs, {num: true, kind: 'v', name: 'e', label: '对：masked mean（4 行 / 4）', reveal: Math.floor(seg(t, .3, 1) * 4.2), dec: dec(cs)}));
  return {nodes: n, ro: `d0：(${SUM(HBr.map(r => r[0]))}) / 4 = <b>${F(RIGHT[0])}</b>（错误写法 ${F(WRONG[0])}）；整体余弦 cos(e, e<sub>wrong</sub>) = ${F(cos(RIGHT, WRONG), 3)}`};
 }},
{title: 'masked max：pad 先填 −∞ 再取最大', dur: 3000, hold: 3000,
 body: '<p>max pooling 对每一维取所有真 token 里的最大值。pad 位置要先填 <b>−∞</b>（斜线格），保证永远不会被选中。</p><p>填 0 是错的：如果某一维的真实值全是负数，0 会冒充最大值。</p>',
 f: 'e<sub>d</sub> = max<sub>t: M<sub>t</sub>=1</sub> H<sub>t,d</sub>',
 shapes: [['e', '[B, D]']],
 code: 'def max_pool(H, M):\n    return H.masked_fill(M.unsqueeze(-1) == 0, float("-inf"))\n            .max(dim=1).values',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, e = ease(t);
  const boxes = ARGMAXB.map((tt, d) => ({r: tt, c: d, h: 1, w: 1, a: true, op: seg(t, .3, .8)}));
  const n = [mat('HA', g.A.x, g.A.y, HA, g.cs, {name: 'H[A]', label: L.nar ? 'A' : '序列 A', cl: DL, rl: TA, dec: dec(cs), num: true, op: () => .35}),
    mat('HB', g.B.x, g.B.y, HB, cs, {name: 'H[B]', num: true, label: L.nar ? 'B：pad 填 −∞' : '序列 B：pad 填 −∞', cl: DL, rl: TB, dec: dec(cs), mask: (i) => !MB[i] && e > .15, boxes})];
  n.push(mat('EM', g.O.x, g.O.y + (L.nar ? 0 : 2.5 * cs), [MAXB], cs, {num: true, kind: 'v', name: 'e_max', label: 'masked max', cl: L.nar ? null : DL, reveal: Math.floor(seg(t, .45, 1) * 4.2), dec: dec(cs)}));
  return {nodes: n, ro: `每一维的最大值来自的 token：${ARGMAXB.map((tt, d) => `d${d} ← ${TB[tt]}`).join('，')}；e = [${MAXB.map(v => F(v)).join(', ')}]`};
 }},
{title: '右 padding：first 在 0，last 在 len − 1', dur: 2400, hold: 3200,
 body: '<p>[CLS] / first pooling 取第一个真 token，last-token pooling 取最后一个真 token。右 padding 时：first 都在位置 0；last 在 <b>mask.sum(1) − 1</b>：A 是 5，B 是 3。</p><p>直接写 <b>H[:, -1]</b> 对 B 取到的是 pad（红色）。decoder-only 模型的第一个 token 看不到后文，first pooling 在那里没用。</p>',
 f: 'last<sub>b</sub> = T − 1 − argmax( flip(M<sub>b</sub>) )',
 shapes: [['last', '[B] = [5, 3]'], ['H[arange(B), last]', '[B, D]']],
 code: 'def last_pool(H, M):\n    last = M.size(1) - 1 - M.flip(dims=[1]).argmax(dim=1)\n    return H[torch.arange(H.size(0)), last]',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, n = seqMats(g);
  const rowRing = (k, p, row, c, o, dash) => n.push(ring(k, p.x - 3, p.y + row * cs - 3, 4 * cs + 6, cs + 6, o, c, dash));
  rowRing('fA', g.A, 0, 'q', seg(t, 0, .3)); rowRing('fB', g.B, 0, 'q', seg(t, 0, .3));
  rowRing('lA', g.A, 5, 'v', seg(t, .2, .5)); rowRing('lB', g.B, 3, 'v', seg(t, .3, .6));
  rowRing('wB', g.B, 5, 'k', seg(t, .6, .9), true);
  const cy = g.B.y + 6 * cs + (L.nar ? 30 : 34);
  n.push(tx('cap1', L.W / 2, cy, '蓝框 = first（位置 0）　绿框 = last（mask.sum − 1）', 't-sm t-c', null, seg(t, .2, .6)));
  n.push(tx('cap2', L.W / 2, cy + 20, '红色虚线框 = H[:, -1]：B 取到了 pad', 't-sm t-c', 'k', seg(t, .6, .9)));
  return {nodes: n, ro: `B 的 last = 6 − 1 − argmax(flip(M)) = 6 − 1 − argmax([0, 0, 1, 1, 1, 1]) = 6 − 1 − 2 = <b>3</b>；H[:, -1] 会取到 H[B, 5] = [${HB[5].map(v => F(v)).join(', ')}]（pad）。`};
 }},
{title: '左 padding：pad 挪到前面，指针跟着动', dur: 2600, hold: 3400,
 body: '<p>batch 生成时常用<b>左 padding</b>：pad 在前，真 token 靠右对齐。真 token 的隐状态<b>不变</b>（mask 屏蔽了 pad；RoPE 只看相对位置，notebook 5.1 节逐元素验证过）。</p><p>现在 last 对所有序列都是 T − 1，<b>H[:, -1] 反而对了</b>；而 first 对 B 变成了位置 2，<b>H[:, 0]</b> 取到的是 pad。用 mask 找位置的写法两种情况都对。</p>',
 f: 'first<sub>b</sub> = argmax(M<sub>b</sub>), &nbsp; last<sub>b</sub> = T − 1 − argmax(flip(M<sub>b</sub>))',
 shapes: [['M[B]', '[0, 0, 1, 1, 1, 1]'], ['first, last', 'A: 0, 5；B: 2, 5']],
 code: 'def first_pool(H, M):\n    first = M.argmax(dim=1)       <span class="c"># 第一个 1</span>\n    return H[torch.arange(H.size(0)), first]',
 draw(L, t) {
  const g = geoB(L), cs = g.cs, e = ease(seg(t, 0, .6));
  const disp = i => MB[i] ? i + 2 : i - 4;                      /* 左 padding 后 B 的第 i 个 token 显示在第几行 */
  const n = seqMats(g, {posB: (i, j) => [j, lerp(i, disp(i), e)], labB: L.nar ? 'B（左 padding）' : '序列 B（左 padding）', rlB: ['', '', '', '', '', ''], opB: (i) => MB[i] ? 1 : .45});
  const lab = [0, 1, 2, 3, 4, 5].map(r => { const i = [0, 1, 2, 3, 4, 5].find(q => Math.round(lerp(q, disp(q), e)) === r); return TB[i]; });
  lab.forEach((s, r) => n.push(tx('rb' + r, g.B.x - 10, g.B.y + (r + .5) * cs + 5, s, 't-mid t-e', null, e > .98 ? 1 : 0)));
  n.push(ring('fA', g.A.x - 3, g.A.y - 3, 4 * cs + 6, cs + 6, 1, 'q'));
  n.push(ring('fB', g.B.x - 3, g.B.y + lerp(0, 2, e) * cs - 3, 4 * cs + 6, cs + 6, 1, 'q'));
  n.push(ring('lA', g.A.x - 3, g.A.y + 5 * cs - 3, 4 * cs + 6, cs + 6, 1, 'v'));
  n.push(ring('lB', g.B.x - 3, g.B.y + lerp(3, 5, e) * cs - 3, 4 * cs + 6, cs + 6, 1, 'v'));
  n.push(ring('wB', g.B.x - 3, g.B.y - 3, 4 * cs + 6, cs + 6, seg(t, .7, 1), 'k', true));
  const cy = g.B.y + 6 * cs + (L.nar ? 30 : 34);
  n.push(tx('cap1', L.W / 2, cy, '蓝框 = first　绿框 = last（现在都在 T − 1）', 't-sm t-c', null, 1));
  n.push(tx('cap2', L.W / 2, cy + 20, '红色虚线框 = H[:, 0]：左 padding 时 B 取到 pad', 't-sm t-c', 'k', seg(t, .7, 1)));
  return {nodes: n, ro: `左 padding：B 的 first = argmax([0, 0, 1, 1, 1, 1]) = <b>2</b>，last = <b>5</b>；取到的 H[B, 5] = [${HBr[3].map(v => F(v)).join(', ')}]，和右 padding 时的 H[B, 3] 完全相同。`};
 }},
{title: 'attention pooling：可学习 query 打分', dur: 4600, hold: 3400,
 body: '<p>一个可学习的 query <b>q</b> 和每个 token 打分 s<sub>t</sub> = q·h<sub>t</sub> / √D，pad 位置<b>加 −∞</b>，softmax 得到权重 α<sub>t</sub>（pad 的权重为 0），再加权求和。</p><p>它介于 mean（权重全相等）和 last-token（权重 one-hot）之间，「看哪里」是学出来的。为少画一个矩阵，这里令 W<sub>k</sub> = I。</p>',
 f: 'α<sub>t</sub> = softmax<sub>t</sub>(q<sup>T</sup>h<sub>t</sub>/√D + log M<sub>t</sub>), &nbsp; e = Σ<sub>t</sub> α<sub>t</sub> h<sub>t</sub>',
 shapes: [['q', '[D] = [4]'], ['s, α', '[B, T] = [·, 6]'], ['e', '[B, D]']],
 code: 's = self.k(H) @ self.q / H.size(-1) ** 0.5\ns = s.masked_fill(M == 0, float("-inf"))\nw = s.softmax(dim=-1)\ne = (w.unsqueeze(-1) * H).sum(dim=1)',
 draw(L, t) {
  const nar = L.nar, n = [];
  const cs = nar ? Math.min(36, (L.W - 2 * L.pad - 40 - 70) / 6) : Math.min(46, (L.H - 200) / 7, (L.W - 2 * L.pad - 46 - 300) / 7);
  const gp = nar ? 22 : 56, tw = 46 + 4 * cs + 2 * gp + 2 * cs + (nar ? 0 : 4 * cs + gp);
  const x0 = (L.W - tw) / 2 + 46, y0 = nar ? 120 : (L.H - 6 * cs) / 2 + 30;
  const xs = x0 + 4 * cs + gp, xa = xs + cs + gp;
  n.push(mat('Q', x0, y0 - cs - 46, [QV], cs, {num: true, kind: 'q', name: 'q', label: '可学习 query q', dec: dec(cs)}));
  n.push(mat('HB', x0, y0, HB, cs, {num: true, name: 'H[B]', label: '', rl: TB, dec: dec(cs), op: (i) => MB[i] ? 1 : .45}));
  n.push(mat('S', xs, y0, SC.map(v => [v]), cs, {num: true, kind: 's', name: 's', label: 's', mask: (i) => !MB[i], vis: (i) => t >= 1 || i < seg(t, 0, .35) * 6.5, dec: dec(cs)}));
  n.push(mat('AL', xa, y0, ALPHA.map(v => [v]), cs, {num: true, kind: 'p', name: 'α', label: 'α', vmax: 1, vis: (i) => t >= 1 || seg(t, .35, .6) > i / 6, dec: 2}));
  const eo = nar ? {x: (L.W - 4 * cs) / 2, y: y0 + 6 * cs + 60} : {x: xa + cs + gp, y: y0 + 2.5 * cs};
  n.push(mat('E', eo.x, eo.y, [EATT], cs, {num: true, kind: 'o', name: 'e', label: 'e = Σ α · h', reveal: Math.floor(seg(t, .65, 1) * 4.2), dec: dec(cs)}));
  n.push(arw('a1', `M${x0 + 4 * cs + 6} ${y0 + 3 * cs}H${xs - 6}`, seg(t, 0, .2), 's'));
  n.push(arw('a2', `M${xs + cs + 6} ${y0 + 3 * cs}H${xa - 6}`, seg(t, .3, .45), 's'));
  if (!nar) n.push(arw('a3', `M${xa + cs + 6} ${y0 + 3 * cs}H${eo.x - 8}`, seg(t, .6, .75), 'o'));
  else n.push(arw('a3', `M${xa + cs / 2} ${y0 + 6 * cs + 6}V${eo.y - 30}`, seg(t, .6, .75), 'o'));
  const best = ALPHA.indexOf(Math.max(...ALPHA));
  return {nodes: n, ro: `s[${TB[best]}] = q·h / 2 = <b>${F(SC[best])}</b> 最大 → α = ${F(ALPHA[best])}；pad 的 s = −∞，α = 0。α 之和 = ${F(ALPHA.reduce((a, b) => a + b, 0))}`};
 }},
{title: '单测：同一句话单独跑 vs 放进 batch', dur: 3000, hold: 3600,
 body: '<p>判断聚合写得对不对的最简单办法：<b>同一句话</b>（B）单独跑（不补 pad）和放进 batch 跑（补 2 个 pad），句向量的余弦相似度应该是 <b>1</b>。</p><p>绿色的写法都用 mask 排除了 pad；红色的两个（忘了 mask 的 mean、右 padding 下的 H[:, -1]）都不是 1。检索前再把句向量 <b>L2 归一化</b>，点积就是余弦。</p>',
 f: 'cos(e<sub>单独</sub>, e<sub>batch</sub>) = 1 &nbsp; ⇔ &nbsp; 实现与 padding 无关',
 shapes: [['‖e<sub>mean</sub>‖', F(NORM_R, 3) + ' → F.normalize 后 = 1']],
 code: 'check("右 padding = 单独跑", fn(H_r, M_r), ref)\ncheck("左 padding = 单独跑", fn(H_l, M_l), ref)\ne = F.normalize(e, dim=-1)       <span class="c"># 检索前</span>',
 draw(L, t) {
  const nar = L.nar, n = [];
  const lw = nar ? 0 : 230, x0 = nar ? L.pad + 6 : (L.W - lw - 380) / 2 + lw, bw = nar ? L.W - 2 * L.pad - 70 : 380;
  const rh = nar ? 78 : Math.min(58, (L.H - 120) / 6), y0 = nar ? 60 : (L.H - 6 * rh) / 2 + 10;
  const vmin = 0.5, X1 = v => x0 + Math.max(0, (v - vmin) / (1 - vmin)) * bw;
  n.push(line('ax0', `M${x0} ${y0 - 10}V${y0 + 6 * rh}`, 'line', 1.2));
  n.push(line('ax1', `M${X1(1)} ${y0 - 10}V${y0 + 6 * rh}`, 'ink2', 1, 1, true));
  n.push(tx('axt0', x0, y0 + 6 * rh + 20, String(vmin), 't-sm t-c')); n.push(tx('axt1', X1(1), y0 + 6 * rh + 20, '1', 't-sm t-c'));
  n.push(tx('axl', (x0 + X1(1)) / 2, y0 + 6 * rh + 40, '余弦相似度（单独跑 vs 放进 batch）', 't-sm t-c'));
  TESTS.forEach(([lab, v, ok], i) => {
    const a = seg(t, i * .12, i * .12 + .35), y = nar ? y0 + i * rh + 26 : y0 + i * rh + 10, h = nar ? 22 : rh - 22;
    if (nar) n.push(tx('lb' + i, x0, y - 6, lab, 't-sm', ok ? 'v' : 'k', a));
    else n.push(tx('lb' + i, x0 - 12, y + h / 2 + 5, lab, 't-mid t-e', ok ? 'v' : 'k', a));
    n.push(fp('br' + i, rp(x0, y, Math.max(2, (X1(v) - x0) * a), h, 4), ok ? 'v' : 'k', .85));
    n.push(tx('bv' + i, Math.min(X1(1) + 8, X1(v) + 8), y + h / 2 + 5, F(v, 3), 't-sm', null, a));
  });
  return {nodes: n, ro: `忘了 mask 的 mean：cos = <b>${F(TESTS[0][1], 3)}</b>；右 padding 下的 H[:, -1]：cos = <b>${F(TESTS[3][1], 3)}</b>；其余写法都是 1.000。`};
 }}
];
const P = VZ.player({steps, layout, state: {}});
