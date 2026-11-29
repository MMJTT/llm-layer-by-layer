/* ---------- data: a real [B=4, T=3, D=6] activation, everything below is computed here with fixed seeds ---------- */
const B = 4, TT = 3, D = 6, R = B * TT, EPS = 1e-5;
const COFF = [1.5, -0.8, 0.3, 0.6, -1.4, 0.9];          /* 每个通道（特征维）自己的偏移和尺度：BN 要消掉的东西 */
const CSC = [0.6, 1.4, 1.0, 2.0, 0.7, 1.1];
const TOKSD = 0.6;                                       /* 每个 token 自己的整体偏移：LN 要消掉的东西 */
function genBatch(r, n) {
  return Array.from({length: n}, () => { const o = gauss(r) * TOKSD; return COFF.map((c, j) => +(c + CSC[j] * gauss(r) + o).toFixed(2)); });
}
const X = genBatch(RNG(20261128), R);
const RL = Array.from({length: R}, (_, i) => `b${Math.floor(i / TT) + 1}·t${i % TT + 1}`);
const RLN = Array.from({length: R}, (_, i) => `${Math.floor(i / TT) + 1}·${i % TT + 1}`);
const CL = Array.from({length: D}, (_, j) => 'd' + (j + 1));
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const varB = a => { const m = mean(a); return mean(a.map(v => (v - m) * (v - m))); };     /* 有偏方差 */
const col = (M, j) => M.map(r => r[j]);
/* BatchNorm：每一列（通道）一组 */
const BMU = Array.from({length: D}, (_, j) => mean(col(X, j)));
const BSD = Array.from({length: D}, (_, j) => Math.sqrt(varB(col(X, j)) + EPS));
const YBN = X.map(r => r.map((v, j) => (v - BMU[j]) / BSD[j]));
/* LayerNorm：每一行（token）一组 */
const LMU = X.map(mean), LSD = X.map(r => Math.sqrt(varB(r) + EPS));
const YLN = X.map((r, i) => r.map(v => (v - LMU[i]) / LSD[i]));
/* γ、β（假设已经训练好的一组参数） */
const GAM = [1.5, 0.6, 1.0, 1.2, 0.8, 2.0], BET = [0.5, 0.0, -0.5, 0.2, 1.0, -0.3];
const YAF = YLN.map(r => r.map((v, j) => GAM[j] * v + BET[j]));
/* RMSNorm：只除以 RMS */
const RMS = X.map(r => Math.sqrt(mean(r.map(v => v * v)) + EPS));
const YRM = X.map((r, i) => r.map(v => v / RMS[i]));
const DIF = YRM.map((r, i) => r.map((v, j) => v - YLN[i][j]));
const RMMEAN = YRM.map(mean);
/* GroupNorm（G=2）：每个 token 的 6 维分成 2 组 */
const G = 2, GS = D / G;
const GMU = X.map(r => Array.from({length: G}, (_, g) => mean(r.slice(g * GS, g * GS + GS))));
const GSD = X.map(r => Array.from({length: G}, (_, g) => Math.sqrt(varB(r.slice(g * GS, g * GS + GS)) + EPS)));
const YGN = X.map((r, i) => r.map((v, j) => (v - GMU[i][Math.floor(j / GS)]) / GSD[i][Math.floor(j / GS)]));
/* running stats：40 个训练 batch（每个 12 个 token），momentum = 0.1，running_var 用无偏方差更新 */
const NBAT = 40, MOM = 0.1, CH = 0;
const rb = RNG(7);
const RUNM = [Array(D).fill(0)], RUNV = [Array(D).fill(1)], BM = [];
for (let s = 0; s < NBAT; s++) {
  const xb = s === 0 ? X : genBatch(rb, R);
  const mu = Array.from({length: D}, (_, j) => mean(col(xb, j)));
  const vu = Array.from({length: D}, (_, j) => varB(col(xb, j)) * R / (R - 1));
  BM.push(mu);
  RUNM.push(RUNM[s].map((v, j) => (1 - MOM) * v + MOM * mu[j]));
  RUNV.push(RUNV[s].map((v, j) => (1 - MOM) * v + MOM * vu[j]));
}
const TRUEM = COFF, TRUEV = CSC.map(c => c * c + TOKSD * TOKSD);
const RMF = RUNM[NBAT], RVF = RUNV[NBAT];
/* 推理：batch = 1 的一个新 token */
const XS = genBatch(RNG(99), 1)[0];
const BNEV = XS.map((v, j) => (v - RMF[j]) / Math.sqrt(RVF[j] + EPS));
const BNTR = XS.map(() => 0);                            /* 单个样本：x − μ = 0、方差 0（PyTorch 训练模式直接报错） */
const LNS = (() => { const m = mean(XS), s = Math.sqrt(varB(XS) + EPS); return XS.map(v => (v - m) / s); })();
/* Post-LN vs Pre-LN：16 维、8 层、FFN(ReLU, 64) 子层的玩具残差网络，40 个随机种子；
   反向传播到第 l 层的梯度，和输出端梯度的夹角余弦（「梯度方向还剩多少」） */
const mv = (M, v) => M.map(row => row.reduce((a, m, k) => a + m * v[k], 0));
const mtv = (M, v) => M[0].map((_, j) => M.reduce((a, row, i) => a + row[j] * v[i], 0));
const nrm = v => Math.sqrt(v.reduce((a, b) => a + b * b, 0));
function lnF(v) { const n = v.length, mu = mean(v), sd = Math.sqrt(varB(v) + EPS); const xh = v.map(a => (a - mu) / sd); return {y: xh, xh, sd}; }
function lnB(inf, g) { const n = g.length, gm = mean(g), gx = g.reduce((a, b, i) => a + b * inf.xh[i], 0) / n; return g.map((gi, i) => (gi - gm - inf.xh[i] * gx) / inf.sd); }
const GD = 16, GL = 8, GH = 64, NSEED = 40;
function gradCos(seed, pre) {
  const r = RNG(seed);
  const W1 = Array.from({length: GL}, () => randM(r, GH, GD, Math.sqrt(2 / GD), 6));
  const W2 = Array.from({length: GL}, () => randM(r, GD, GH, 1 / Math.sqrt(GH), 6));
  const x0 = Array.from({length: GD}, () => gauss(r)), gout = Array.from({length: GD}, () => gauss(r));
  const ffn = (l, v) => { const z = mv(W1[l], v), a = z.map(q => Math.max(0, q)); return {z, o: mv(W2[l], a)}; };
  const ffnB = (l, c, go) => { const ga = mtv(W2[l], go); return mtv(W1[l], ga.map((q, i) => c.z[i] > 0 ? q : 0)); };
  let x = x0; const cache = [], rmsR = [nrm(x0) / Math.sqrt(GD)];
  for (let l = 0; l < GL; l++) {
    if (pre) { const inf = lnF(x), c = ffn(l, inf.y); cache.push({inf, c}); x = x.map((a, i) => a + c.o[i]); }
    else { const c = ffn(l, x), inf = lnF(x.map((a, i) => a + c.o[i])); cache.push({inf, c}); x = inf.y; }
    rmsR.push(nrm(x) / Math.sqrt(GD));
  }
  let g = pre ? lnB(lnF(x), gout) : gout.slice();
  const gTop = g.slice(), cs = Array(GL + 1); cs[GL] = 1;
  const cosv = v => v.reduce((a, b, i) => a + b * gTop[i], 0) / nrm(v) / nrm(gTop);
  for (let l = GL - 1; l >= 0; l--) {
    const {inf, c} = cache[l];
    if (pre) { const gi = lnB(inf, ffnB(l, c, g)); g = g.map((q, i) => q + gi[i]); }
    else { const gh = lnB(inf, g), gi = ffnB(l, c, gh); g = gh.map((q, i) => q + gi[i]); }
    cs[l] = cosv(g);
  }
  return {cs, rmsR};
}
const avgOf = pre => { const acc = Array(GL + 1).fill(0), rm = Array(GL + 1).fill(0); for (let k = 0; k < NSEED; k++) { const o = gradCos(500 + k, pre); o.cs.forEach((v, i) => acc[i] += v / NSEED); o.rmsR.forEach((v, i) => rm[i] += v / NSEED); } return {cs: acc, rms: rm}; };
const POST = avgOf(false), PRE = avgOf(true);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640, pad = nar ? 10 : 24;
  const H = nar ? 660 : Math.round(Math.max(580, Math.min(680, W * 0.72)));
  const lw = nar ? 30 : 52;                               /* 行标签宽 */
  const gap = nar ? 22 : 96;                              /* X 与输出之间 */
  const cs = Math.min(nar ? 24 : 38, (W - 2 * pad - lw - gap - 10) / 14.6, (H - (nar ? 150 : 140)) / 14.4);
  const mx = pad + lw + Math.max(0, (W - 2 * pad - lw - gap - 10 - 14.6 * cs) / 2);
  const my = nar ? Math.max(48, Math.round((H - 15.6 * cs) / 2)) : 56;
  return {W, H, nar, pad, cs, mx, my, sx: mx + 6.4 * cs, yx: mx + 8.6 * cs + gap, by: my + 13.3 * cs};
}
/* ---------- builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arw = (k, d, o, c = 'ink2') => ({t: 'path', k, d, cls: 'arr', mk: c, stroke: c === 'ink2' ? null : c, o});
const box = (k, x, y, w, h, label, o = {}) => Object.assign({t: 'box', k, x, y, w, h, label, lcls: 't-mid'}, o);
const posB = (i, j) => [j, i + Math.floor(i / TT) * 0.3];   /* 每句之间留一点缝 */
const rowY = i => i + Math.floor(i / TT) * 0.3;
const MH = rowY(R - 1) + 1;                                  /* 12 行加 3 条缝后的总高（单位 cs） */
const VOUT = 2.6;
/* the input matrix X, shared by many steps */
function matX(L, o = {}) {
  return Object.assign({t: 'mat', k: 'X', x: L.mx, y: L.my, data: X, cs: L.cs, kind: 'x', name: 'X', label: L.nar ? '' : 'X', shape: '',
    cl: CL, pos: posB, num: !L.nar && L.cs >= 30, dec: 1, vmax: 4.5}, o);
}
const rowLabs = (L, k, o = 1) => (L.nar ? RLN : RL).map((s, i) => tx(k + i, L.mx - 8, L.my + (rowY(i) + .5) * L.cs + 4.5, s, (L.nar ? 't-sm' : 't-sm') + ' t-e', null, o));
function matY(L, k, data, kind, label, o = {}) {
  return Object.assign({t: 'mat', k, x: L.yx, y: L.my, data, cs: L.cs, kind, name: k, label: L.nar ? '' : label, shape: '', cl: CL,
    pos: posB, num: !L.nar && L.cs >= 30, dec: 1, vmax: VOUT}, o);
}
const arrowXY = (L, txt, o = 1, c = 'accent') => [
  arw('axy', `M${L.sx + (L.nar ? 0.2 : 2.3) * L.cs} ${L.my + MH * L.cs / 2}H${L.yx - 8}`, o, c),
  L.nar ? null : tx('axyt', (L.sx + 2.3 * L.cs + L.yx - 8) / 2, L.my + MH * L.cs / 2 - 10, txt, 't-sm t-c', c, o)];
const statRows = (L, k, mu, sd, kind, o = {}) => ({t: 'mat', k, x: L.mx, y: L.by, data: [mu, sd], cs: L.cs, kind: 's', name: k,
  rl: ['μ', 'σ'], num: !L.nar && L.cs >= 30, dec: 2, vmax: 3, label: '', shape: '', ...o});
const statCols = (L, k, cols, labs, o = {}) => ({t: 'mat', k, x: L.sx, y: L.my, data: X.map((_, i) => cols.map(c => c[i])), cs: L.cs, kind: 's', name: k,
  cl: labs, pos: posB, num: !L.nar && L.cs >= 30, dec: 2, vmax: 3, label: '', shape: '', ...o});
const avgAbs = a => mean(a.map(Math.abs));
const fmtv = (a, d = 2) => '[' + a.map(v => F(v, d)).join(', ') + ']';

const CODE_NORM = 'def normalize(x, dims, center=True, eps=1e-5):\n    mu = x.mean(dims, keepdim=True) if center else 0.0\n    var = ((x - mu) ** 2).mean(dims, keepdim=True)  <span class="c"># 有偏</span>\n    return (x - mu) / torch.sqrt(var + eps)';
const CODE_BN = 'normalize(x, dims=(0, 1))     <span class="c"># [B,T,D]：在 B·T 上，每个 d 一组</span>\n<span class="c"># = nn.BatchNorm1d(D)(x.transpose(1,2)).transpose(1,2)</span>';
const CODE_LN = 'normalize(x, dims=(-1,))      <span class="c"># 只在 D 上，每个 token 一组</span>\n<span class="c"># = F.layer_norm(x, (D,))</span>';
const CODE_RMS = 'def rms_norm(x, weight, eps=1e-6):\n    return weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)';
const CODE_RUN = 'mu = x.mean(0); var = x.var(0, unbiased=False)\nwith torch.no_grad():\n    self.running_mean.mul_(1 - m).add_(m * mu)\n    self.running_var.mul_(1 - m).add_(m * var * n / (n - 1))  <span class="c"># 无偏</span>';

/* ---------- steps ---------- */
const steps = [
{title: '一个 [B, T, D] 的激活张量', dur: 1800, hold: 2600,
 body: '<p>4 句话、每句 3 个 token、每个 token 6 维：<b>[B=4, T=3, D=6]</b>。把 B 和 T 摊平成 12 行，每行一个 token，每列一个特征维（通道）。</p><p>这组数是用固定种子生成的：<b>每一列</b>有自己的偏移和尺度（比如 d4 抖得很大、d5 整体偏负），<b>每一行</b>也有自己的整体偏移。归一化要消掉的就是这两种「尺度不齐」——BN 消列的，LN 消行的。</p>',
 f: 'x ∈ ℝ<sup>B×T×D</sup> &nbsp;→&nbsp; 摊平成 (B·T) × D',
 shapes: [['X', '[B, T, D] = [4, 3, 6] → [12, 6]']],
 code: 'x = torch.randn(B, T, D)  <span class="c"># 本页用 JS 固定种子生成</span>\nx2d = x.reshape(B * T, D)  <span class="c"># 一行一个 token</span>',
 draw(L, t) {
  const cm = BMU, cs = Array.from({length: D}, (_, j) => Math.sqrt(varB(col(X, j))));
  const n = [matX(L, {reveal: Math.ceil(ease(t) * R * D)}), ...rowLabs(L, 'rl')];
  n.push(tx('hint', L.yx, L.my + 30, L.nar ? '' : '每列的均值 / 标准差：', 't-sm', null, seg(t, .5, 1)));
  if (!L.nar) CL.forEach((c, j) => n.push(tx('hs' + j, L.yx, L.my + 58 + j * 24, `${c}：μ ${F(cm[j])}，σ ${F(cs[j])}`, 't-sm', null, seg(t, .55 + j * .06, .75 + j * .05))));
  return {nodes: n, ro: `列均值从 <b>${F(Math.min(...cm))}</b> 到 <b>${F(Math.max(...cm))}</b>，列标准差从 <b>${F(Math.min(...cs))}</b> 到 <b>${F(Math.max(...cs))}</b>；行均值从 <b>${F(Math.min(...LMU))}</b> 到 <b>${F(Math.max(...LMU))}</b>。`};
 }},
{title: 'BatchNorm：每一列在 B·T 上统计', dur: 6000, hold: 1600,
 body: '<p>BatchNorm 对<b>每个特征维 d</b>（每一列），把 batch 里<b>所有句子、所有位置</b>的 12 个值放在一起，算一组 μ<sub>d</sub>、σ<sub>d</sub>。</p><p>框在扫过每一列；下面两行就是 6 组统计量。注意：要算第 1 句的统计量，用到了第 2～4 句的数——这就是 BN「依赖 batch」的根源。</p>',
 f: 'μ<sub>d</sub> = <span class="n">1</span>⁄<sub>BT</sub> Σ<sub>b,t</sub> x<sub>b,t,d</sub>, &nbsp; σ<sub>d</sub><sup>2</sup> = <span class="n">1</span>⁄<sub>BT</sub> Σ<sub>b,t</sub>(x<sub>b,t,d</sub> − μ<sub>d</sub>)<sup>2</sup>',
 shapes: [['μ, σ', '[D] = [6]：一共 6 组'], ['每组', 'B·T = 12 个数']],
 code: CODE_BN,
 draw(L, t) {
  const j = Math.min(D - 1, Math.floor(t * D)), done = t >= 1 ? D : j;
  const n = [matX(L, {boxes: [t < 1 ? {r: 0, c: j, h: MH, w: 1, a: true} : null]}), ...rowLabs(L, 'rl'),
    statRows(L, 'bst', BMU, BSD, 's', {vis: (i, jj) => jj < done || (jj === j && t < 1 && seg(t * D - j, .5, 1) > 0)})];
  if (!L.nar) n.push(tx('bstl', L.mx - 8, L.by + 2 * L.cs + 22, '每列一组：μ_{d}、σ_{d}', 't-sm'));
  const c = X.map(r => r[j]);
  return {nodes: n, ro: `第 ${j + 1} 列 d${j + 1}：12 个值 [${c.slice(0, 4).map(v => F(v)).join(', ')}, …] → μ = <b>${F(BMU[j], 3)}</b>，σ = <b>${F(BSD[j], 3)}</b>`};
 }},
{title: 'BN 归一化：每一列变成均值 0、方差 1', dur: 2600, hold: 2600,
 body: '<p>每个值减去<b>它所在列</b>的 μ<sub>d</sub>、除以 σ<sub>d</sub>，得到右边的 x̂。</p><p>现在每一列的均值都是 0、标准差都是 1（右下角是逐列验算），列与列之间的尺度差别没了；但<b>每一行</b>的均值并不是 0——BN 不管单个 token 内部的尺度。</p>',
 f: 'x̂<sub>b,t,d</sub> = (x<sub>b,t,d</sub> − μ<sub>d</sub>) / √(σ<sub>d</sub><sup>2</sup> + ε)',
 shapes: [['x̂', '[12, 6]'], ['ε', '1e-5（nn.BatchNorm1d 默认）']],
 code: CODE_NORM,
 draw(L, t) {
  const e = ease(t), rev = t >= 1 ? R : Math.floor(e * R);
  const ym = Array.from({length: D}, (_, j) => mean(col(YBN, j))), ys = Array.from({length: D}, (_, j) => Math.sqrt(varB(col(YBN, j))));
  const n = [matX(L), ...rowLabs(L, 'rl'), statRows(L, 'bst', BMU, BSD, 's'), ...arrowXY(L, '减 μ、除 σ'),
    matY(L, 'YBN', YBN, 'q', 'BN 输出', {vis: i => i < rev}),
    {t: 'mat', k: 'ychk', x: L.yx, y: L.by, data: [ym, ys], cs: L.cs, kind: 'v', name: 'x̂ 的列统计', rl: ['均值', '标准差'], num: !L.nar && L.cs >= 30, dec: 2, vmax: 1.5, label: '', shape: '', vis: () => t >= 1}];
  const rowm = YBN.map(mean);
  return {nodes: n, ro: t >= 1 ? `x̂ 每列均值 = ${fmtv(ym, 3)}，标准差 = ${fmtv(ys, 3)}；但第 1 行的均值是 <b>${F(rowm[0])}</b>，第 4 行是 <b>${F(rowm[3])}</b>——行没有被归一化。` : `第 ${Math.min(R, rev + 1)} 行：x̂ = (x − μ) / σ，逐列用各自的 μ、σ`};
 }},
{title: 'LayerNorm：每一行（一个 token）自己统计', dur: 6000, hold: 1600,
 body: '<p>LayerNorm 反过来：对<b>每个 token</b>（每一行），只用它自己的 6 个数算 μ、σ。框在扫过每一行；右边两列是 12 组统计量。</p><p>算第 1 句的统计量时<b>完全不看别的句子</b>：和 batch 大小、batch 里有谁、有没有 padding 都无关，训练和推理一模一样。</p>',
 f: 'μ<sub>b,t</sub> = <span class="n">1</span>⁄<sub>D</sub> Σ<sub>d</sub> x<sub>b,t,d</sub>, &nbsp; σ<sub>b,t</sub><sup>2</sup> = <span class="n">1</span>⁄<sub>D</sub> Σ<sub>d</sub>(x<sub>b,t,d</sub> − μ<sub>b,t</sub>)<sup>2</sup>',
 shapes: [['μ, σ', '[B, T] = [4, 3]：一共 12 组'], ['每组', 'D = 6 个数']],
 code: CODE_LN,
 draw(L, t) {
  const i = Math.min(R - 1, Math.floor(t * R)), done = t >= 1 ? R : i;
  const n = [matX(L, {boxes: [t < 1 ? {r: rowY(i), c: 0, h: 1, w: D, a: true} : null]}), ...rowLabs(L, 'rl'),
    statCols(L, 'lst', [LMU, LSD], ['μ', 'σ'], {vis: ii => ii < done || (ii === i && t < 1)})];
  return {nodes: n, ro: `第 ${i + 1} 行 ${RL[i]}：[${X[i].map(v => F(v)).join(', ')}] → μ = <b>${F(LMU[i], 3)}</b>，σ = <b>${F(LSD[i], 3)}</b>`};
 }},
{title: 'LN 归一化：每一行均值 0、方差 1', dur: 2600, hold: 2600,
 body: '<p>每个值减去<b>它所在行</b>的 μ、除以 σ。现在每个 token 的 6 个数均值 0、标准差 1：token 之间的整体偏移和整体尺度被消掉了。</p><p>反过来，<b>每一列</b>的均值不再是 0（右下角）：LN 不保证某个特征维在 batch 上居中。对 LLM 来说这没关系，后面的线性层和 γ 会处理。</p>',
 f: 'x̂<sub>b,t,d</sub> = (x<sub>b,t,d</sub> − μ<sub>b,t</sub>) / √(σ<sub>b,t</sub><sup>2</sup> + ε)',
 shapes: [['x̂', '[12, 6]，每行均值 0、方差 1']],
 code: CODE_NORM.replace('return', 'return') + '\nx_hat = normalize(x, dims=(-1,))',
 draw(L, t) {
  const e = ease(t), rev = t >= 1 ? R : Math.floor(e * R);
  const cm = Array.from({length: D}, (_, j) => mean(col(YLN, j)));
  const n = [matX(L), ...rowLabs(L, 'rl'), statCols(L, 'lst', [LMU, LSD], ['μ', 'σ']), ...arrowXY(L, '每行归一化', 1, 'v'),
    matY(L, 'YLN', YLN, 'v', 'LN 输出', {vis: i => i < rev}),
    {t: 'mat', k: 'ychk', x: L.yx, y: L.by, data: [cm], cs: L.cs, kind: 's', name: 'x̂ 的列均值', rl: ['列均值'], num: !L.nar && L.cs >= 30, dec: 2, vmax: 1.5, label: '', shape: '', vis: () => t >= 1}];
  const r0 = YLN[0];
  return {nodes: n, ro: t >= 1 ? `第 1 行 x̂ = [${r0.map(v => F(v)).join(', ')}]，均值 ${F(mean(r0), 3)}、标准差 ${F(Math.sqrt(varB(r0)), 3)}；各列均值 = ${fmtv(cm)}（不是 0）` : `第 ${Math.min(R, rev + 1)} 行：用自己的 μ、σ`};
 }},
{title: 'γ、β：把尺度「还」给模型', dur: 2400, hold: 2600,
 body: '<p>归一化把每个 token 都压成「均值 0、方差 1」，可能压掉了有用的信息。所以每个特征维再配一对<b>可学习</b>的 γ<sub>d</sub>（缩放）、β<sub>d</sub>（平移）：y = γ ⊙ x̂ + β。</p><p>γ、β 按<b>列</b>（特征维）作用、所有 token 共享，形状 [D]。这里用一组假设已经训练好的值；PyTorch 里它们叫 <b>weight</b> 和 <b>bias</b>，初始化为 1 和 0。</p>',
 f: 'y = γ ⊙ x̂ + β, &nbsp; γ, β ∈ ℝ<sup>D</sup>',
 shapes: [['γ', '[6] = weight，初始 1'], ['β', '[6] = bias，初始 0（RMSNorm 没有）']],
 code: 'ln = nn.LayerNorm(D)          <span class="c"># ln.weight = γ, ln.bias = β</span>\ny = ln.weight * x_hat + ln.bias',
 draw(L, t) {
  const e = ease(t);
  const mix = YLN.map((r, i) => r.map((v, j) => lerp(v, YAF[i][j], e)));
  const n = [matX(L, {o: .35}), ...rowLabs(L, 'rl', .5), ...arrowXY(L, '× γ + β', 1, 'v'),
    matY(L, 'YLN', mix, 'v', t < .5 ? 'LN 输出' : 'γ ⊙ LN 输出 + β'),
    {t: 'mat', k: 'gb', x: L.yx, y: L.by, data: [GAM, BET], cs: L.cs, kind: 'o', name: 'γ / β', rl: ['γ', 'β'], num: !L.nar && L.cs >= 30, dec: 1, vmax: 2, label: '', shape: ''}];
  return {nodes: n, ro: `第 1 行：x̂ = [${YLN[0].map(v => F(v)).join(', ')}] → y = [${YAF[0].map(v => F(v)).join(', ')}]。比如 d6：${F(GAM[5], 1)} × ${F(YLN[0][5])} + (${F(BET[5], 1)}) = <b>${F(YAF[0][5])}</b>`};
 }},
{title: 'RMSNorm：只除以 RMS，不减均值', dur: 3000, hold: 2600,
 body: '<p>RMSNorm 也是每行一组，但只算一个数：<b>RMS = √(mean(x²) + ε)</b>，然后 x / RMS。没有减均值，也没有 β。</p><p>少一次归约、少 D 个参数。Llama、Qwen、DeepSeek、MiniMind 都用它（MiniMind 的 eps = 1e-6，并且先转 float32 再算）。</p>',
 f: 'RMSNorm(x) = γ ⊙ x / √( <span class="n">1</span>⁄<sub>D</sub> Σ<sub>d</sub> x<sub>d</sub><sup>2</sup> + ε )',
 shapes: [['RMS', '[B, T] = 12 个数'], ['γ', '[D]，没有 β']],
 code: CODE_RMS,
 draw(L, t) {
  const i = Math.min(R - 1, Math.floor(seg(t, 0, .6) * R)), rev = t >= 1 ? R : Math.floor(seg(t, .5, 1) * R);
  const n = [matX(L, {boxes: [t < .6 ? {r: rowY(i), c: 0, h: 1, w: D, a: true} : null]}), ...rowLabs(L, 'rl'),
    statCols(L, 'rst', [RMS], ['RMS'], {vis: ii => t >= .6 || ii <= i}), ...arrowXY(L, '÷ RMS', seg(t, .5, .7), 'o'),
    matY(L, 'YRM', YRM, 'o', 'RMSNorm 输出', {vis: ii => ii < rev})];
  return {nodes: n, ro: `第 ${i + 1} 行：mean(x²) = ${F(RMS[i] * RMS[i] - EPS, 3)}，RMS = <b>${F(RMS[i], 3)}</b>（同一行 LN 的 σ = ${F(LSD[i], 3)}，μ = ${F(LMU[i], 3)}；RMS² = μ² + σ²）`};
 }},
{title: 'RMSNorm 和 LN 差在哪：均值没被移走', dur: 2400, hold: 3000,
 body: '<p>左边是 RMSNorm 的输出，右边是它和 LN 输出的差。差别全部来自 <b>token 自己的均值 μ</b>：μ 大的行（看右侧那一列 RMSNorm 输出的行均值）差得多，μ ≈ 0 的行几乎一样。</p><p>两者的方向夹角有闭式：<b>cos = σ / RMS = 1 / √(1 + (μ/σ)²)</b>。真实 LLM 的隐藏状态里 μ/σ 通常很小（教程 4.4 节在训好的玩具 MiniMind 上量过），所以 RMSNorm 效果与 LN 相当。</p>',
 f: 'cos( LN(x), RMS(x) ) = σ / RMS = 1 / √( 1 + (μ/σ)<sup>2</sup> )',
 shapes: [['差', 'RMSNorm(x) − LN(x)：[12, 6]'], ['行均值', 'RMSNorm 输出每行的均值 = μ / RMS']],
 code: CODE_RMS + '\n<span class="c"># 若 μ = 0：RMS = σ，两者完全相同</span>',
 draw(L, t) {
  const e = ease(t);
  const n = [{t: 'mat', k: 'X', x: L.mx, y: L.my, data: YRM, cs: L.cs, kind: 'o', name: 'RMSNorm 输出', label: L.nar ? '' : 'RMSNorm 输出', shape: '', cl: CL, pos: posB, num: !L.nar && L.cs >= 30, dec: 1, vmax: VOUT},
    ...rowLabs(L, 'rl'), statCols(L, 'rmm', [RMMEAN], ['行均值'], {vmax: 1.2}),
    ...arrowXY(L, '− LN 输出', 1, 's'),
    matY(L, 'DIF', DIF, 's', 'RMSNorm − LN', {vis: i => t >= 1 || i < e * R, vmax: 1.6})];
  const cosr = LSD.map((s, i) => s / RMS[i]);
  const iMax = cosr.indexOf(Math.min(...cosr)), iMin = cosr.indexOf(Math.max(...cosr));
  return {nodes: n, ro: `差得最多的是第 ${iMax + 1} 行：μ = ${F(LMU[iMax])}、σ = ${F(LSD[iMax])}，cos = <b>${F(cosr[iMax], 3)}</b>；最接近的是第 ${iMin + 1} 行：μ = ${F(LMU[iMin])}，cos = <b>${F(cosr[iMin], 3)}</b>`};
 }},
{title: '训练时：BN 用 EMA 记住统计量', dur: 4200, hold: 2600,
 body: `<p>推理时没有「batch」可以统计，所以 BN 训练时一边用当前 batch 的 μ<sub>B</sub> 归一化，一边用<b>指数滑动平均</b>维护 running_mean / running_var。PyTorch 默认 <b>momentum = 0.1</b>，是「新值的权重」（等价于 TF 的 0.9）。</p><p>图里模拟了 ${NBAT} 个训练 batch（每个 12 个 token，来自同一分布），只画通道 d${CH + 1}：灰点是每个 batch 的均值，蓝线是 running_mean，虚线是真实均值。running_var 更新时用的是<b>无偏</b>方差（× n/(n−1)），归一化当前 batch 时用的是有偏方差。</p>`,
 f: 'running ← (1 − m) · running + m · μ<sub>B</sub>, &nbsp; m = 0.1',
 shapes: [['running_mean', '[D] = buffer，不求梯度'], ['有效窗口', '≈ 1/m = 10 个 batch']],
 code: CODE_RUN,
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = nar ? {x: L.pad + 40, y: 60, w: L.W - 2 * L.pad - 56, h: (L.H - 200) / 2} : {x: L.pad + 60, y: 70, w: L.W * 0.5, h: L.H - 190};
  const k = Math.round(ease(t) * NBAT);
  const ys = BM.map(m => m[CH]).concat(RUNM.map(m => m[CH]));
  const y0 = Math.min(-0.2, ...ys) - 0.2, y1 = Math.max(TRUEM[CH], ...ys) + 0.3;
  const Xp = s => bx.x + s / NBAT * bx.w, Yp = v => bx.y + bx.h - (v - y0) / (y1 - y0) * bx.h;
  n.push(arw('ax', `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 10}`), arw('ay', `M${bx.x} ${bx.y + bx.h}V${bx.y - 10}`));
  [0, 10, 20, 30, 40].forEach(s => n.push(tx('xt' + s, Xp(s), bx.y + bx.h + 18, String(s), 't-sm t-c')));
  [0, 0.5, 1, 1.5, 2].filter(v => v >= y0 && v <= y1).forEach(v => n.push(tx('yt' + v, bx.x - 8, Yp(v) + 4, F(v, 1), 't-sm t-e')));
  n.push(tx('xl', bx.x + bx.w, bx.y + bx.h + 36, '训练 batch', 't-sm t-e'));
  n.push(line('true', `M${bx.x} ${Yp(TRUEM[CH])}H${bx.x + bx.w}`, 'ink2', 1.4, 1, true));
  n.push(tx('truel', bx.x + 10, Yp(TRUEM[CH]) + 18, `真实均值 ${F(TRUEM[CH], 1)}`, 't-sm'));
  for (let s = 0; s < NBAT; s++) n.push(dotN('bm' + s, Xp(s + 1), Yp(BM[s][CH]), 3.2, 'ink2', s < k ? .55 : 0));
  const pts = RUNM.slice(0, k + 1).map((m, s) => [Xp(s), Yp(m[CH])]);
  n.push(line('run', pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('') || 'M0 0', 'q', 2.6));
  if (k > 0) n.push(dotN('runp', pts[k][0], pts[k][1], 5, 'q'));
  n.push(tx('runl', bx.x + 8, bx.y - 14, `running_mean[d${CH + 1}]（m = 0.1）`, 't-sm', 'q'));
  /* side panel: all channels after k batches */
  const sx = nar ? L.pad + 56 : bx.x + bx.w + 90, sy = nar ? bx.y + bx.h + 76 : bx.y + 10, cw = nar ? (L.W - 2 * L.pad - 62) / D : Math.min(44, (L.W - sx - L.pad - 6) / D);
  n.push({t: 'mat', k: 'rmall', x: sx, y: sy, data: [RUNM[k], TRUEM, RUNV[k], TRUEV], cs: cw, kind: 's', name: 'running', cl: CL, rl: ['run_μ', '真 μ', 'run_σ²', '真 σ²'], num: cw >= 30, dec: 1, vmax: 4, label: '', shape: ''});
  n.push(tx('rmallt', sx - (nar ? 46 : 70), sy - 34, `第 ${k} 个 batch 之后，全部 6 个通道：`, 't-sm'));
  return {nodes: n, ro: `第 ${k} 个 batch 后：running_mean[d${CH + 1}] = <b>${F(RUNM[k][CH], 3)}</b>（真实 ${F(TRUEM[CH], 2)}）；running_var[d${CH + 1}] = <b>${F(RUNV[k][CH], 3)}</b>（真实 ${F(TRUEV[CH], 2)}）`};
 }},
{title: '推理时 batch = 1：BN 只能靠 running stats', dur: 2200, hold: 3000,
 body: '<p>生成时一次只来<b>一个 token</b>。训练模式的 BN 对单个样本算不出统计量：x − μ = 0、方差 0（PyTorch 直接报 ValueError）。</p><p>所以 BN 必须切到 <b>eval 模式</b>，用训练时攒下的 running stats——它代表的是训练数据的分布，推理分布一变就不准。LN 完全不受影响：这个 token 自己的 6 个数就够了，训练和推理是同一个公式。</p>',
 f: 'BN<sub>eval</sub>(x) = (x − running_mean) / √(running_var + ε)',
 shapes: [['x*', '[1, 6]：推理时的一个新 token']],
 code: 'bn.eval()           <span class="c"># 忘了这句 = batch=1 报错 / 结果随 batch 变</span>\ny_bn = bn(x_star)   <span class="c"># 用 running stats</span>\ny_ln = ln(x_star)   <span class="c"># 训练推理同一个公式</span>',
 draw(L, t) {
  const n = [], cs = L.nar ? Math.min(40, (L.W - 2 * L.pad - 110) / 6) : Math.min(52, (L.W * 0.6) / 6);
  const x0 = L.nar ? L.pad + 100 : (L.W - 6 * cs) / 2 + 60, gap = cs * 1.9, y0 = L.nar ? 70 : 64;
  const rows = [['x*', [XS], 'x', '新 token（输入）', 4.5], ['BN 训练模式', [BNTR], 'q', '单个样本：全 0（PyTorch 报错）', VOUT], ['BN eval 模式', [BNEV], 'q', '用 running stats', VOUT], ['LayerNorm', [LNS], 'v', '只看自己', VOUT]];
  rows.forEach(([lab, data, kind, note, vm], r) => {
    const o = r === 0 ? 1 : seg(t, .15 + r * .2, .35 + r * .2);
    n.push({t: 'mat', k: 'm' + r, x: x0, y: y0 + r * gap, data, cs, kind, name: lab, num: cs >= 30, dec: 2, vmax: vm, label: '', shape: '', op: () => o, rl: [lab], cl: r === 0 ? CL : null});
    n.push(tx('nt' + r, x0 + 3 * cs, y0 + r * gap + cs + 18, note, 't-sm t-c', r === 1 ? 'k' : null, o));
    if (r === 1) n.push({t: 'path', k: 'cross', d: `M${x0 - 4} ${y0 + gap - 4}L${x0 + 6 * cs + 4} ${y0 + gap + cs + 4}M${x0 + 6 * cs + 4} ${y0 + gap - 4}L${x0 - 4} ${y0 + gap + cs + 4}`, cls: 'pth', stroke: 'k', sw: 2, o: o * .7});
  });
  return {nodes: n, ro: `x* = [${XS.map(v => F(v)).join(', ')}] → BN(eval) = [${BNEV.map(v => F(v)).join(', ')}]；LN = [${LNS.map(v => F(v)).join(', ')}]`};
 }},
{title: 'GroupNorm：通道分组，组内统计', dur: 5000, hold: 2400,
 body: '<p>GroupNorm 把每个样本的通道分成 G 组，<b>每个 (样本, 组)</b> 算一组统计量。这里 G = 2：d1–d3 一组、d4–d6 一组，每个 token 有 2 组 μ、σ。</p><p><b>G = 1 就是 LayerNorm，G = C 就是 InstanceNorm</b>。它和 batch 无关，是检测、分割这类每卡 batch 只有 1～2 的 CNN 任务里替代 BN 的标准做法（论文默认 G = 32）。</p>',
 f: 'μ<sub>n,g</sub>, σ<sub>n,g</sub> 在 (C/G, H, W) 上统计',
 shapes: [['统计量', '[B·T, G] = [12, 2]'], ['每组', 'D/G = 3 个数']],
 code: 'xg = x.view(N, G, C // G, H, W)\nnormalize(xg, dims=(2, 3, 4)).view_as(x)\n<span class="c"># = F.group_norm(x, G)</span>',
 draw(L, t) {
  const k = Math.min(R * G - 1, Math.floor(seg(t, 0, .8) * R * G)), i = Math.floor(k / G), g = k % G, rev = t >= 1 ? R : Math.floor(seg(t, .3, 1) * R);
  const bxs = [t < .8 ? {r: rowY(i), c: g * GS, h: 1, w: GS, a: true} : null];
  const n = [matX(L, {boxes: bxs}), ...rowLabs(L, 'rl'),
    statCols(L, 'gst', [GMU.map(m => m[0]), GMU.map(m => m[1])], ['μ1', 'μ2'], {vis: ii => t >= .8 || ii <= i}),
    ...arrowXY(L, '组内归一化', seg(t, .3, .45), 'k'),
    matY(L, 'YGN', YGN, 'k', 'GroupNorm 输出（G=2）', {vis: ii => ii < rev})];
  n.push(line('gsep', `M${L.mx + 3 * L.cs} ${L.my - 4}V${L.my + MH * L.cs + 4}`, 'k', 2, 1, true));
  return {nodes: n, ro: `第 ${i + 1} 行第 ${g + 1} 组 [${X[i].slice(g * GS, g * GS + GS).map(v => F(v)).join(', ')}]：μ = <b>${F(GMU[i][g], 3)}</b>，σ = <b>${F(GSD[i][g], 3)}</b>`};
 }},
{title: 'Post-LN：残差相加之后再过 LN', dur: 3000, hold: 3200,
 body: `<p>原版 Transformer、BERT：<b>x ← LN(x + F(x))</b>。残差主干上每层都有一个 LN，梯度从输出往回传，<b>每过一层都要穿过一个 LN 的 Jacobian</b>：它按当前尺度缩放、并把均值方向和 x̂ 方向投影掉。</p><p>右图是真算的：一个 16 维、${GL} 层、FFN 子层的玩具残差网络（${NSEED} 个随机种子平均），反传到第 l 层的梯度和输出端梯度的<b>夹角余弦</b>。Post-LN 每往下一层，方向就被打乱一些。</p>`,
 f: 'x<sub>l+1</sub> = LN( x<sub>l</sub> + F<sub>l</sub>(x<sub>l</sub>) ), &nbsp; ∂x<sub>l+1</sub>/∂x<sub>l</sub> = J<sub>LN</sub> (I + ∂F/∂x)',
 shapes: [['玩具网络', `d = ${GD}，${GL} 层，FFN 隐藏 ${GH}`], ['J<sub>LN</sub>', '(I − 11ᵀ/D − x̂x̂ᵀ/D) / σ']],
 code: 'def forward(self, x):   <span class="c"># Post-LN（notebook 5.2 节 Block）</span>\n    x = self.ln1(x + self.attn(x))\n    x = self.ln2(x + self.ffn(x))\n    return x',
 draw(L, t) { return blockScene(L, t, false); }},
{title: 'Pre-LN：主干上有一条不经过 norm 的直通路', dur: 3000, hold: 3200,
 body: '<p>GPT-2 之后、Llama、Qwen、MiniMind：<b>x ← x + F(Norm(x))</b>。Norm 只在子层入口，主干是纯加法，所以 x<sub>L</sub> = x<sub>l</sub> + Σ F(·)，反传时 ∂x<sub>L</sub>/∂x<sub>l</sub> 里有一项<b>恒等矩阵 I</b>：梯度可以原封不动地直达任何一层（绿线）。</p><p>同一个玩具网络换成 Pre-LN，梯度方向在 8 层之后仍保留得多得多（右图绿色）。代价：主干越加越大，所以<b>最后必须有一个 final norm</b> 再交给 lm_head。教程 5.3 节的实验里，学习率 1e-2 不加 warmup 时 Post-LN 训崩、Pre-LN 照常训练。</p>',
 f: 'x<sub>l+1</sub> = x<sub>l</sub> + F<sub>l</sub>( Norm(x<sub>l</sub>) ), &nbsp; ∂x<sub>L</sub>/∂x<sub>l</sub> = I + …',
 shapes: [['final norm', 'MiniMindModel.norm'], ['每块', 'input_layernorm + post_attention_layernorm']],
 code: 'def forward(self, x):   <span class="c"># Pre-LN（MiniMindBlock 同构）</span>\n    x = x + self.attn(self.ln1(x))\n    x = x + self.ffn(self.ln2(x))\n    return x\nh = final_norm(h)       <span class="c"># 所有层之后</span>',
 draw(L, t) { return blockScene(L, t, true); }},
{title: '总结：在哪个轴上统计、用在哪', dur: 1600, hold: 4000,
 body: '<p>所有 norm 都是 (x − μ)/σ · γ + β，区别只在<b>哪些元素共享一组 μ、σ</b>。BN 依赖 batch（训练 / 推理两套行为），LN、RMSNorm、GN 每个样本自己算。</p><p>现代 LLM 的标配：<b>RMSNorm + Pre-Norm + final norm</b>，越来越多的模型（Qwen3、MiniMind）再在 q、k 上加 <b>QK-Norm</b>，防止注意力 logits 爆炸。</p>',
 f: 'y = γ ⊙ (x − μ<sub>𝒮</sub>) / √(σ<sub>𝒮</sub><sup>2</sup> + ε) + β',
 shapes: [['BN', '𝒮 = (N, H, W) / (B, T)'], ['LN / RMS', '𝒮 = (C, H, W) / (D)'], ['GN', '𝒮 = (C/G, H, W)']],
 code: CODE_NORM,
 draw(L, t) {
  const n = [], nar = L.nar;
  const rows = [['BatchNorm', '每个通道一组：(N,H,W) 或 (B,T)', '依赖 batch；推理用 running stats', 'CNN 大 batch（ResNet）', 'q'],
    ['LayerNorm', '每个样本/token 一组：(C,H,W) 或 (D)', '减均值、除 σ；γ、β', '原版 Transformer、BERT、GPT-2、ViT', 'v'],
    ['RMSNorm', '同 LN，但不减均值', '只除 RMS；只有 γ', 'Llama、Qwen、DeepSeek、MiniMind', 'o'],
    ['GroupNorm', '每个 (样本, 通道组) 一组', 'G=1 是 LN，G=C 是 IN', '检测 / 分割（小 batch）', 'k']];
  const x0 = L.pad, w = L.W - 2 * L.pad, rh = nar ? 118 : Math.min(98, (L.H - 120) / 4), y0 = nar ? 30 : 40;
  rows.forEach(([a, b, c, d, kd], i) => {
    const o = seg(t, i * .15, i * .15 + .4), y = y0 + i * (rh + 10);
    n.push(box('sb' + i, x0, y, w, rh, '', {fill: kd, tint: .1, stroke: kd, o}));
    n.push(tx('sa' + i, x0 + 16, y + 30, a, 't-ttl', kd, o));
    if (nar) {
      n.push(tx('sbb' + i, x0 + 16, y + 54, b, 't-sm', null, o)); n.push(tx('sc' + i, x0 + 16, y + 76, c, 't-sm', null, o)); n.push(tx('sd' + i, x0 + 16, y + 98, '用在：' + d, 't-sm', null, o));
    } else {
      n.push(tx('sbb' + i, x0 + 150, y + 30, b, 't-mid', null, o)); n.push(tx('sc' + i, x0 + 150, y + 58, c, 't-sm', null, o)); n.push(tx('sd' + i, x0 + w - 16, y + 58, '用在：' + d, 't-sm t-e', null, o));
    }
  });
  n.push(tx('foot', L.W / 2, y0 + 4 * (rh + 10) + 18, nar ? 'LLM：RMSNorm + Pre-Norm + final norm' : '现代 LLM：RMSNorm + Pre-Norm + final norm（+ QK-Norm）', 't-mid t-c', 'accent', seg(t, .6, 1)));
  return {nodes: n, ro: '回到教程：第 3 节 BatchNorm 细节、第 4 节 LN vs RMSNorm、第 5 节 Pre/Post-LN 的学习率实验。'};
 }}
];

/* Post-LN / Pre-LN block diagram + gradient-direction bars */
function blockScene(L, t, pre) {
  const n = [], nar = L.nar, P = pre ? PRE : POST, Q = pre ? POST : PRE;
  /* diagram */
  const dw = nar ? L.W - 2 * L.pad : L.W * 0.44, dx = nar ? L.pad : L.pad + 10, dy = nar ? 18 : 30, dh = nar ? 300 : L.H - 80;
  const cx = dx + dw / 2 + (nar ? 30 : 30), bw = Math.min(150, dw * 0.5), bh = nar ? 30 : 36;
  const ys = pre ? [0.10, 0.22, 0.36, 0.48, 0.62, 0.76, 0.90] : [0.12, 0.26, 0.38, 0.52, 0.66, 0.78, 0.92];
  const Yf = f => dy + dh * (1 - f);
  const hl = seg(t, .35, .7);
  const labs = pre ? [['Norm', 'k'], ['Attention', 'q'], ['+', null], ['Norm', 'k'], ['FFN', 'q'], ['+', null], ['final Norm', 'o']]
    : [['Attention', 'q'], ['+', null], ['LayerNorm', 'k'], ['FFN', 'q'], ['+', null], ['LayerNorm', 'k']];
  const yy = labs.map((_, i) => Yf(ys[i]));
  n.push(tx('din', cx, Yf(0) + (nar ? 10 : 14), '输入 x（第 l 层）', 't-sm t-c'));
  n.push(arw('a0', `M${cx} ${Yf(0) - 8}V${yy[0] + bh / 2 + 4}`));
  labs.forEach(([lab, kd], i) => {
    if (lab === '+') {
      n.push(fp('pc' + i, `M${cx - 13} ${yy[i]}a13 13 0 1 0 26 0a13 13 0 1 0 -26 0Z`, 'bg'));
      n.push(line('pco' + i, `M${cx - 13} ${yy[i]}a13 13 0 1 0 26 0a13 13 0 1 0 -26 0Z`, 'ink', 1.6));
      n.push(tx('pct' + i, cx, yy[i] + 6, '+', 't-mid t-c'));
    } else {
      const isN = kd === 'k' || kd === 'o';
      n.push(box('bb' + i, cx - bw / 2, yy[i] - bh / 2, bw, bh, lab, {fill: kd, tint: isN ? .14 + .2 * (pre ? 0 : hl) : .12, stroke: kd, sw: isN && !pre ? 1.5 + 1.5 * hl : 1.5}));
    }
    if (i < labs.length - 1) n.push(arw('ab' + i, `M${cx} ${yy[i] - (lab === '+' ? 14 : bh / 2) - 2}V${yy[i + 1] + (labs[i + 1][0] === '+' ? 14 : bh / 2) + 4}`));
  });
  n.push(arw('aout', `M${cx} ${yy[yy.length - 1] - bh / 2 - 2}V${Yf(1) + 2}`));
  /* residual branches */
  const lx = cx - bw / 2 - (nar ? 26 : 34);
  const plusIdx = labs.map((l, i) => l[0] === '+' ? i : -1).filter(i => i >= 0);
  if (pre) {
    n.push(line('hw', `M${cx} ${Yf(0.05)}H${lx}V${yy[plusIdx[1]]}H${cx - 14}`, 'v', 2 + 2.5 * hl));
    n.push(line('hw2', `M${lx} ${yy[plusIdx[0]]}H${cx - 14}`, 'v', 2 + 2.5 * hl));
    n.push(tx('hwt', lx - 6, (Yf(0.05) + yy[plusIdx[1]]) / 2, nar ? '直通' : '恒等直通路', 't-sm t-e', 'v', hl));
  } else {
    n.push(line('r1', `M${cx} ${Yf(0.05)}H${lx}V${yy[plusIdx[0]]}H${cx - 14}`, 'v', 2));
    const yb = (yy[2] + yy[3]) / 2;
    n.push(line('r2', `M${cx} ${yb}H${lx}V${yy[plusIdx[1]]}H${cx - 14}`, 'v', 2));
    n.push(tx('lnt', cx + bw / 2 + 8, yy[2] + 4, nar ? '' : '梯度要穿过', 't-sm', 'k', hl));
    n.push(tx('lnt2', cx + bw / 2 + 8, yy[5] + 4, nar ? '' : '每层都穿过', 't-sm', 'k', hl));
  }
  /* bars: cos(g_l, g_top) */
  const bx = nar ? {x: L.pad + 34, y: dy + dh + 70, w: L.W - 2 * L.pad - 44, h: L.H - dy - dh - 140} : {x: L.W * 0.52 + 30, y: 80, w: L.W * 0.44 - 50, h: L.H - 190};
  const nb = GL + 1, cw = bx.w / nb, Yb = v => bx.y + bx.h - Math.max(0, v) * bx.h;
  n.push(line('bbase', `M${bx.x - 4} ${bx.y + bx.h}H${bx.x + bx.w + 4}`, 'line', 1.2));
  [0, 0.5, 1].forEach(v => { n.push(tx('byt' + v, bx.x - 8, Yb(v) + 4, F(v, 1), 't-sm t-e')); n.push(line('byg' + v, `M${bx.x} ${Yb(v)}H${bx.x + bx.w}`, 'line', 1, .6, true)); });
  n.push(tx('btt', bx.x, bx.y - 26, nar ? 'cos(第 l 层梯度, 输出端梯度)' : '反传到第 l 层的梯度与输出端梯度的 cos', 't-sm'));
  const e = ease(t);
  for (let l = 0; l <= GL; l++) {
    const x = bx.x + l * cw + cw * .18, w = cw * .3;
    const vis = (GL - l) / GL <= e * 1.05 ? 1 : 0;           /* 从输出端往下长 */
    const v = P.cs[l], q = Q.cs[l];
    n.push(fp('bq' + l, rp(x + w + 2, Yb(Math.max(0, q)), w, Math.max(1, Math.max(0, q) * bx.h), 3), pre ? 'k' : 'v', .28 * vis));
    n.push(fp('bp' + l, rp(x, Yb(Math.max(0, v)), w, Math.max(1, Math.max(0, v) * bx.h), 3), pre ? 'v' : 'k', vis));
    n.push(tx('bv' + l, x + w / 2, Yb(Math.max(0, v)) - 6, nar ? '' : F(v, 2), 't-sm t-c', null, vis));
    n.push(tx('bl' + l, x + w, bx.y + bx.h + 18, l === GL ? '输出' : String(l), 't-sm t-c'));
  }
  n.push(tx('bxl', bx.x + bx.w, bx.y + bx.h + 38, '层 l（0 = 输入端）', 't-sm t-e'));
  n.push(fp('lg1', rp(bx.x, bx.y + bx.h + 50, 12, 12, 3), pre ? 'v' : 'k'));
  n.push(tx('lg1t', bx.x + 18, bx.y + bx.h + 61, pre ? 'Pre-LN（本步）' : 'Post-LN（本步）', 't-sm'));
  n.push(fp('lg2', rp(bx.x + (nar ? 140 : 150), bx.y + bx.h + 50, 12, 12, 3), pre ? 'k' : 'v', .28));
  n.push(tx('lg2t', bx.x + (nar ? 158 : 168), bx.y + bx.h + 61, pre ? 'Post-LN（对照）' : 'Pre-LN（对照）', 't-sm'));
  return {nodes: n, ro: `${pre ? 'Pre-LN' : 'Post-LN'}：梯度传回第 0 层（输入端）时，与输出端梯度的 cos = <b>${F(P.cs[0], 3)}</b>（${pre ? 'Post-LN' : 'Pre-LN'} 为 ${F(Q.cs[0], 3)}）；第 4 层：${F(P.cs[4], 3)} vs ${F(Q.cs[4], 3)}。${GL} 层、${NSEED} 个种子平均，网页里实时算的。`};
}

VZ.player({steps, layout, state: {}});
