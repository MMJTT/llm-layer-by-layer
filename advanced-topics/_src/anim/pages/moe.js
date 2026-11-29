/* ---------- data: a real toy MoE layer, everything computed here with a fixed seed ---------- */
const TOK = ['小', '猫', '爱', '吃', '鱼'];
const NT = 5, DM = 6, NE = 8, KK = 2, NB = 64, HID = 4, GAM = 0.01, ROUNDS = 30;
const rr = RNG(20261128);
const MUv = randM(rr, 1, DM, 0.7)[0];                                   /* 所有 token 共享的公共方向 */
const XB = randM(rr, NB, DM, 0.8).map(row => row.map((v, j) => +(v + MUv[j]).toFixed(2)));   /* 一个 batch 64 个 token */
const EC = randM(rr, NE, DM, 0.45);                                     /* 8 个专家质心 e_i（路由器权重） */
const ZB = matmul(XB, T(EC));                                           /* logits u_t·e_i */
const sig = z => 1 / (1 + Math.exp(-z));
const smax = row => { const m = Math.max(...row), e = row.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const topk = (row, k) => row.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, k).map(p => p[1]);
const SMB = ZB.map(smax), SGB = ZB.map(row => row.map(sig));
const X = XB.slice(0, NT), Z = ZB.slice(0, NT), SM = SMB.slice(0, NT), SG = SGB.slice(0, NT);
const IDX = SG.map(row => topk(row, KK));                               /* sigmoid 与 softmax 都单调：top-2 相同 */
const sparse = (S, I) => S.map((row, i) => row.map((v, j) => I[i].includes(j) ? v : null));
const renorm = G => G.map(row => { const s = row.reduce((a, v) => a + (v || 0), 0); return row.map(v => v == null ? null : v / s); });
const GS_RAW = sparse(SM, IDX), GS = renorm(GS_RAW), GV_RAW = sparse(SG, IDX), GV = renorm(GV_RAW);
const rowSum = row => row.reduce((a, v) => a + (v || 0), 0);
/* 专家 FFN：silu(x W1) W2，hidden 4 */
const silu = v => v / (1 + Math.exp(-v));
const W1E = Array.from({length: NE}, () => randM(rr, DM, HID, 0.5)), W2E = Array.from({length: NE}, () => randM(rr, HID, DM, 0.5));
const W1S = randM(rr, DM, HID, 0.5), W2S = randM(rr, HID, DM, 0.5);
const ffn = (x, W1, W2) => matmul([matmul([x], W1)[0].map(silu)], W2)[0];
const T0 = 0, A0 = IDX[T0][0], B0 = IDX[T0][1];
const TD = (() => { let best = 0, bd = -1; for (let i = 0; i < NT; i++) { const d = Math.abs(GS[i][IDX[i][0]] - GV[i][IDX[i][0]]); if (d > bd) { bd = d; best = i; } } return best; })();
const FS0 = ffn(X[T0], W1S, W2S), FA0 = ffn(X[T0], W1E[A0], W2E[A0]).map(v => v * GV[T0][A0]), FB0 = ffn(X[T0], W1E[B0], W2E[B0]).map(v => v * GV[T0][B0]);
const H0 = X[T0].map((v, j) => v + FS0[j] + FA0[j] + FB0[j]);
/* batch 统计 */
const loadsOf = b => { const c = Array(NE).fill(0); SGB.forEach(row => topk(row.map((v, j) => v + b[j]), KK).forEach(j => c[j]++)); return c; };
const CNT0 = loadsOf(Array(NE).fill(0)), MEANC = NB * KK / NE;
const FI = CNT0.map(c => c * NE / (KK * NB));
const PI = Array.from({length: NE}, (_, j) => SMB.reduce((a, row) => a + row[j], 0) / NB);
const LAUX = FI.reduce((a, f, j) => a + f * PI[j], 0);
const GRAD = Array.from({length: NE}, (_, i) => SMB.reduce((a, s) => a + s[i] * (FI[i] - s.reduce((q, sj, j) => q + FI[j] * sj, 0)), 0) / NB);
/* V3 bias：过载 −γ、欠载 +γ，在这个 batch 上真的模拟 30 轮 */
const BH = [Array(NE).fill(0)], LH = [CNT0];
for (let it = 0; it < ROUNDS; it++) {
  const b = BH[it], c = loadsOf(b);
  const nb = b.map((v, j) => v + GAM * Math.sign(MEANC - c[j]));
  BH.push(nb); LH.push(loadsOf(nb));
}
const BF = BH[ROUNDS];
const TC = (() => { for (let t = 0; t < NT; t++) { const a = topk(SG[t], KK).sort(), b = topk(SG[t].map((v, j) => v + BF[j]), KK).sort(); if (a.join() !== b.join()) return t; } return 0; })();
const SELB = topk(SG[TC], KK), SELA = topk(SG[TC].map((v, j) => v + BF[j]), KK);
const wOf = (s, sel) => { const z = sel.reduce((a, j) => a + s[j], 0); return sel.map(j => s[j] / z); };
const WB = wOf(SG[TC], SELB), WA = wOf(SG[TC], SELA);
const comb = (n, k) => { let r = 1; for (let i = 1; i <= k; i++) r = r * (n - k + i) / i; return Math.round(r); };
const nfmt = n => n.toLocaleString('en-US');
const maxOver = c => Math.max(...c) / MEANC;
const EN = i => 'E_{' + (i + 1) + '}';
const ELAB = Array.from({length: NE}, (_, i) => String(i + 1));
const CNT5 = Array(NE).fill(0); IDX.forEach(I => I.forEach(j => CNT5[j]++));
const HOT5 = CNT5.indexOf(Math.max(...CNT5)), ZERO5 = CNT5.map((c, j) => c ? -1 : j).filter(j => j >= 0);
const FANS = IDX.map((I, i) => I.includes(HOT5) ? TOK[i] : null).filter(Boolean);
const HOTB = CNT0.indexOf(Math.max(...CNT0)), COLDB = CNT0.indexOf(Math.min(...CNT0));
const jn = a => a.map(j => j + 1).join('、');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(600, Math.min(700, W * 1.75))) : Math.round(Math.max(480, Math.min(600, W * 0.64)));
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
const ring = (k, x, y, w, h, o, c = 'accent') => ({t: 'path', k, d: rp(x, y, w, h, 6), cls: 'pth', stroke: c, sw: 2.5, o});
const arw = (k, d, o, c = 'ink2') => ({t: 'path', k, d, cls: 'arr', mk: c === 'ink2' ? 'ink2' : c, stroke: c === 'ink2' ? null : c, o});
const box = (k, x, y, w, h, label, o = {}) => Object.assign({t: 'box', k, x, y, w, h, label, lcls: 't-mid'}, o);
const tkn = s => s;
/* a row of n boxes spread between x0..x1 */
function rowBoxes(x0, x1, n, gap) { const w = (x1 - x0 - (n - 1) * gap) / n; return Array.from({length: n}, (_, i) => ({x: x0 + i * (w + gap), w})); }
/* bar chart frame */
function barFrame(k, bx, n, vmax, labels, o = {}) {
  const nodes = [], cw = bx.w / n, base = bx.y + bx.h;
  nodes.push(line(k + 'base', `M${bx.x - 4} ${base}H${bx.x + bx.w + 4}`, 'line', 1.2));
  labels.forEach((s, i) => nodes.push(tx(k + 'xl' + i, bx.x + (i + .5) * cw, base + 18, s, 't-sm t-c')));
  if (o.xn) nodes.push(tx(k + 'xn', bx.x + bx.w + 4, base + 18, o.xn, 't-sm'));
  return {nodes, cw, base, Y: v => base - v / vmax * bx.h};
}

/* the matmul scene X · E^T = Z (step 2) */
function sysWide(L) {
  const RL = 46, RR = 20, gap = 22, padT = 54, padB = 56;
  const cs = Math.min(46, (L.W - 2 * L.pad - RL - RR - gap) / 14, (L.H - padT - padB - gap) / 11);
  const tw = RL + 14 * cs + gap + RR, ox = (L.W - tw) / 2 + RL, oy = Math.max(padT, (L.H - 11 * cs - gap - padB + padT) / 2);
  return {cs, A: {x: ox, y: oy + 6 * cs + gap}, B: {x: ox + 6 * cs + gap, y: oy}, C: {x: ox + 6 * cs + gap, y: oy + 6 * cs + gap}};
}
function sysNar(L) {
  const RL = 30, gv = 30;
  const cs = Math.min(34, (L.W - 2 * L.pad - RL - 10) / 8, (L.H - 150 - 2 * gv) / 16);
  const ox = (L.W - (RL + 8 * cs)) / 2 + RL, oy = 40;
  return {cs, A: {x: ox, y: oy}, B: {x: ox, y: oy + 5 * cs + gv + 14}, C: {x: ox, y: oy + 11 * cs + 2 * gv + 14}};
}

/* expert boxes for dispatch / overview */
function expertGrid(L, top, bottom) {
  const out = [];
  if (!L.nar) {
    const gap = 10, sw = 16, xs = rowBoxes(L.pad, L.W - L.pad - sw, 9, gap);
    xs.forEach((b, i) => out.push({x: b.x + (i ? sw : 0), y: top, w: b.w, h: bottom - top}));
  } else {
    const gap = 8, xs = rowBoxes(L.pad, L.W - L.pad, 3, gap), rh = (bottom - top - 2 * gap) / 3;
    for (let i = 0; i < 9; i++) out.push({x: xs[i % 3].x, y: top + Math.floor(i / 3) * (rh + gap), w: xs[i % 3].w, h: rh});
  }
  return out;   /* index 0 = 共享专家, 1..8 = 路由专家 1..8 */
}

const CODE_ROUTE = 'def route_softmax(logits, k, norm_topk=True):\n    s = logits.softmax(dim=-1)        <span class="c"># [T, N]</span>\n    w, idx = s.topk(k, dim=-1)        <span class="c"># [T, k]</span>\n    if norm_topk:\n        w = w / w.sum(dim=-1, keepdim=True)\n    return s, w, idx';
const CODE_V3 = 'def route_v3(u, centroids, b, k):\n    s = torch.sigmoid(u @ centroids.T)\n    idx = (s + b).topk(k, dim=-1).indices   <span class="c"># 选择用 s + b</span>\n    g = torch.zeros_like(s).scatter(1, idx, s.gather(1, idx))\n    return g / g.sum(-1, keepdim=True), idx  <span class="c"># 值用原始 s</span>';

/* ---------- steps ---------- */
const steps = [
{title: '把一个 FFN 换成一组专家', dur: 2600, hold: 2600,
 body: '<p>稠密模型里，每个 token 都要乘过 FFN 的<b>全部</b>参数，参数翻倍、算力也翻倍。</p><p>MoE 把 FFN 换成一组小 FFN（<b>专家</b>）加一个很小的<b>路由器</b>：路由器给每个 token 挑 K 个专家，只算这几个。本动画的玩具：<b>8 个路由专家 + 1 个共享专家，每个 token 选 top-2</b>。</p><p>总参数 ≈ 9 个专家，每个 token 只激活 3 个：这就是「671B-A37B」里 A 的含义。</p>',
 f: 'h<sub>t</sub> = u<sub>t</sub> + FFN<sup>(s)</sup>(u<sub>t</sub>) + Σ<sub>i</sub> g<sub>i,t</sub> FFN<sub>i</sub>(u<sub>t</sub>)',
 shapes: [['u<sub>t</sub>', '[d] = [6]（V3: 7168）'], ['路由专家', 'N<sub>r</sub> = 8（V3: 256）'], ['每 token 激活', 'K = 2 路由 + 1 共享（V3: 8 + 1）']],
 code: 'class MoELayer(nn.Module):\n    def forward(self, u):                   <span class="c"># u: [T, d]</span>\n        s, w, idx = route(self.gate(u), k=2)\n        y = moe_grouped(u, self.experts, w, idx)\n        return u + self.shared(u) + y',
 draw(L, t) {
  const n = [], nar = L.nar, e = ease(t);
  /* dense column */
  const dTop = nar ? 30 : 44, dx = nar ? L.W / 2 : L.pad + Math.min(150, L.W * .14), dW = nar ? 170 : 130;
  if (!nar) {
    n.push(tx('dt', dx, dTop, '稠密 FFN', 't-ttl t-c'));
    n.push(box('du', dx - 40, dTop + 22, 80, 38, 'u_{t}', {lcls: 't-big sm', fill: 'x', tint: .1, stroke: 'x'}));
    n.push(arw('da1', `M${dx} ${dTop + 64}V${dTop + 92}`));
    n.push(box('dffn', dx - dW / 2, dTop + 96, dW, L.H - dTop - 260, 'FFN', {lcls: 't-ttl', sub: '全部参数都参与', fill: 'k', tint: .14, stroke: 'k'}));
    n.push(arw('da2', `M${dx} ${L.H - 160}V${L.H - 132}`));
    n.push(box('dh', dx - 40, L.H - 128, 80, 38, 'h_{t}', {lcls: 't-big sm', fill: 'o', tint: .12, stroke: 'o'}));
    n.push(tx('dc', dx, L.H - 64, '激活 = 总参数', 't-sm t-c'));
    n.push(line('sep', `M${dx + 100} ${dTop}V${L.H - 50}`, 'line', 1, 1, true));
  }
  /* MoE column */
  const x0 = nar ? L.pad : dx + 124, x1 = L.W - L.pad, cx = (x0 + x1) / 2;
  const top = nar ? 30 : dTop;
  n.push(tx('mt', cx, top, nar ? 'MoE 层（8 路由 + 1 共享，top-2）' : 'MoE 层', 't-ttl t-c'));
  n.push(box('mu', cx - 40, top + 22, 80, 38, 'u_{t}', {lcls: 't-big sm', fill: 'x', tint: .1, stroke: 'x'}));
  n.push(arw('ma1', `M${cx} ${top + 64}V${top + 86}`));
  const rw = nar ? 190 : 230;
  n.push(box('rt', cx - rw / 2, top + 90, rw, 44, '路由器', {sub: '打分 u·e，选 top-2', fill: 's', tint: .12, stroke: 's'}));
  const eTop = top + 176, eBot = nar ? L.H - 170 : L.H - 150;
  const G = nar ? expertGrid(L, eTop, eBot) : (() => { const gap = 8, sw = 18, xs = rowBoxes(x0, x1 - sw, 9, gap); return xs.map((b, i) => ({x: b.x + (i ? sw : 0), y: eTop, w: b.w, h: eBot - eTop})); })();
  G.forEach((g, i) => {
    const sel = i === 0 || IDX[T0].includes(i - 1), on = sel ? seg(t, .2, .6) : 0;
    const lab = i === 0 ? '共享' : String(i);
    n.push(box('eb' + i, g.x, g.y, g.w, g.h, lab, {lcls: 't-mid', sub: i === 0 ? '每个都走' : (sel ? '被选中' : ''), fill: i === 0 ? 'v' : 'q', tint: .06 + .22 * on, stroke: i === 0 ? 'v' : (sel ? 'q' : 'line'), dash: i === 0, sw: sel ? 2.2 : 1.2}));
    if (sel) {
      const ex = g.x + g.w / 2;
      n.push(arw('ea' + i, i === 0 ? `M${cx - rw / 2 - 6} ${top + 112}C${g.x + g.w / 2} ${top + 112},${ex} ${eTop - 30},${ex} ${eTop - 6}` : `M${cx} ${top + 138}C${cx} ${top + 160},${ex} ${eTop - 26},${ex} ${eTop - 6}`, on, i === 0 ? 'v' : 'q'));
      n.push(arw('eo' + i, `M${ex} ${g.y + g.h + 4}C${ex} ${eBot + 40},${cx} ${eBot + 30},${cx} ${eBot + 50}`, seg(t, .55, .85), i === 0 ? 'v' : 'q'));
    }
  });
  n.push(box('sum', cx - 70, eBot + 54, 140, 36, 'Σ g·FFN + u', {lcls: 't-mid', fill: 'o', tint: .14, stroke: 'o', o: seg(t, .6, .9)}));
  n.push(tx('mc', cx, eBot + 120, '总参数 9 个专家，每个 token 只算 3 个', 't-sm t-c', null, seg(t, .7, 1)));
  return {nodes: n, ro: t >= 1 ? `token「${TOK[T0]}」被路由到专家 <b>${A0 + 1}</b> 和 <b>${B0 + 1}</b>，再加上共享专家。其余 6 个专家这次不参与计算。` : ''};
 }},
{title: '亲和度：token 和专家质心做点积', dur: 7200, hold: 1600,
 body: '<p>路由器就是一个无 bias 的 <b>nn.Linear(d, N)</b>：它的第 i 行 e<sub>i</sub> 叫专家 i 的<b>质心</b>。token 和质心的点积 u<sub>t</sub>·e<sub>i</sub> 就是「这个 token 有多适合专家 i」。</p><p>5 个 token 叠成 <b>U</b> [5, 6]，质心转置后是 <b>E<sup>T</sup></b> [6, 8]，一次矩阵乘得到 logits <b>Z</b> [5, 8]：每行一个 token，每列一个专家。</p><p>这些 token 有一个公共方向（模拟真实隐藏状态的各向异性），所以很多 token 都偏爱同几个专家。</p>',
 f: 'z<sub>i,t</sub> = u<sub>t</sub><sup>T</sup> e<sub>i</sub>, &nbsp; Z = U · E<sup>T</sup>',
 shapes: [['U', '[T, d] = [5, 6]'], ['E<sup>T</sup>', '[d, N] = [6, 8]'], ['Z', '[T, N] = [5, 8]']],
 code: 'W_g = nn.Linear(d, N, bias=False)   <span class="c"># 第 i 行 = 质心 e_i</span>\nlogits = W_g(u)                     <span class="c"># [T, N]</span>',
 draw(L, t) {
  const g = L.nar ? sysNar(L) : sysWide(L), cs = g.cs, nar = L.nar;
  const total = NT * NE, rev = t >= 1 ? total : Math.floor(t * total), id = Math.min(total - 1, rev), i = Math.floor(id / NE), j = id % NE, on = t < 1;
  const dec = cs < 33 ? 1 : 2, num = cs >= 24;
  const n = [
    {t: 'mat', k: 'U', x: g.A.x, y: g.A.y, data: X, cs, kind: 'x', name: 'U', label: nar ? '' : 'U', shape: nar ? '' : '[5, 6]', lpos: 'bottom', rl: TOK, dec, num, boxes: [on ? {r: i, c: 0, h: 1, w: DM} : null]},
    {t: 'mat', k: 'ET', x: g.B.x, y: g.B.y, data: T(EC), cs, kind: 's', name: 'Eᵀ', label: nar ? '' : '每列是一个专家的质心 e，记作 E^{T}', shape: '', cl: ELAB, dec, num, boxes: [on ? {r: 0, c: j, h: DM, w: 1} : null]},
    {t: 'mat', k: 'Z', x: g.C.x, y: g.C.y, data: Z, cs, kind: 'x', name: 'Z', label: nar ? '' : 'Z = U · E^{T}', shape: nar ? '' : '[5, 8]', lpos: 'bottom', reveal: rev, rl: nar ? TOK : null, dec, num, boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]}
  ];
  if (!nar) {
    n.push(tx('fx', g.A.x - 40, g.B.y + 20, 'z = u · e', 't-big sm'));
    n.push(tx('fx2', g.A.x - 40, g.B.y + 46, 'nn.Linear(6, 8, bias=False)', 't-sm'));
  } else {
    n.push(tx('nl1', g.A.x - 30, g.A.y - 12, 'U  [5, 6]：每行一个 token', 't-sm'));
    n.push(tx('nl2', g.B.x - 30, g.B.y - 26, '[6, 8] 每列一个专家质心：E^{T}', 't-sm'));
    n.push(tx('nl3', g.C.x - 30, g.C.y - 12, '[5, 8] Z = U · E^{T}', 't-sm'));
  }
  const terms = X[i].slice(0, 3).map((a, q) => `${F(a)}×${EC[j][q] < 0 ? '(' + F(EC[j][q]) + ')' : F(EC[j][q])}`).join(' + ');
  return {nodes: n, ro: `<b>Z</b>[${TOK[i]}, 专家 ${j + 1}] = ${terms} + …（6 项相乘再求和）= <b>${F(Z[i][j])}</b>`};
 }},
{title: 'softmax：每个 token 一行概率', dur: 2200, hold: 2400,
 body: `<p>DeepSeekMoE、V2、Mixtral、MiniMind 都用 <b>softmax</b> 把每一行 logits 变成亲和度 s<sub>i,t</sub>：每行 8 个数加起来是 1，是「8 个专家抢一份概率」。</p><p>颜色越深越大。可以看到${FANS.map(x => '「' + x + '」').join('')}都把专家 ${HOT5 + 1} 排在前两名，这是公共方向带来的。</p>`,
 f: 's<sub>i,t</sub> = Softmax<sub>i</sub>( u<sub>t</sub><sup>T</sup> e<sub>i</sub> )',
 shapes: [['S', '[T, N] = [5, 8]，每行和为 1']],
 code: CODE_ROUTE,
 draw(L, t) {
  const nar = L.nar, n = [], e = ease(t), RL = nar ? 30 : 40;
  let cs, za, sa;
  if (!nar) { cs = Math.min(48, (L.W - 2 * L.pad - 2 * RL - 110) / 16); const tw = 2 * RL + 16 * cs + 110; const x0 = (L.W - tw) / 2 + RL, y0 = (L.H - 5 * cs) / 2; za = {x: x0, y: y0}; sa = {x: x0 + 8 * cs + 110, y: y0}; }
  else { cs = Math.min(40, (L.W - 2 * L.pad - RL - 50) / 8); const x0 = (L.W - RL - 8 * cs - 50) / 2 + RL; za = {x: x0, y: 70}; sa = {x: x0, y: 70 + 5 * cs + 110}; }
  n.push({t: 'mat', k: 'Z', x: za.x, y: za.y, data: Z, cs, kind: 'x', name: 'Z', label: 'Z（logits）', shape: '', cl: ELAB, rl: TOK, num: true, dec: cs < 33 ? 1 : 2});
  n.push({t: 'mat', k: 'S', x: sa.x, y: sa.y, data: SM, cs, kind: 'p', name: 'S', label: 'S = softmax(Z)', shape: '', cl: ELAB, rl: nar ? TOK : null, num: true, dec: cs < 33 ? 1 : 2, vis: (i) => t >= 1 || i < e * 5.2});
  if (!nar) n.push(arw('ar', `M${za.x + 8 * cs + 14} ${za.y + 2.5 * cs}H${sa.x - 14}`, 1, 's'));
  else n.push(arw('ar', `M${L.W / 2} ${za.y + 5 * cs + 26}V${sa.y - 54}`, 1, 's'));
  n.push(tx('art', nar ? L.W / 2 + 10 : (za.x + 8 * cs + sa.x) / 2, nar ? za.y + 5 * cs + 50 : za.y + 2.5 * cs - 12, '按行 softmax', 't-sm' + (nar ? '' : ' t-c'), 's'));
  SM.forEach((row, i) => n.push(tx('rs' + i, sa.x + 8 * cs + 8, sa.y + (i + .5) * cs + 5, 'Σ=1', 't-sm', null, t >= 1 || i < e * 5.2 ? 1 : 0)));
  const i = Math.min(4, Math.floor(e * 5));
  return {nodes: n, ro: `「${TOK[i]}」：logits [${Z[i].map(v => F(v, 1)).join(', ')}] → softmax → [${SM[i].map(v => F(v)).join(', ')}]`};
 }},
{title: '每个 token 选 top-2', dur: 1800, hold: 2600,
 body: `<p>每一行只保留分数最高的 <b>K = 2</b> 个专家（框出来的格子），其余专家这个 token 不去。代码就是一次 <b>topk(k=2)</b>，得到 idx [5, 2] 和对应的分数 w [5, 2]。</p><p>右边列出每个 token 选中的专家编号。专家 ${HOT5 + 1} 被 ${CNT5[HOT5]} 个 token 选中，专家 ${jn(ZERO5)} 一次都没被选：这就是负载不均衡的苗头。</p>`,
 f: 'idx<sub>t</sub> = TopK( { s<sub>j,t</sub> }<sub>j=1..8</sub>, K = 2 )',
 shapes: [['idx', '[T, K] = [5, 2]'], ['w', '[T, K] = [5, 2]']],
 code: 'w, idx = s.topk(k, dim=-1)\n<span class="c"># 每个 token 只送进 idx 里的 2 个专家</span>',
 draw(L, t) {
  const nar = L.nar, n = [], e = ease(t), RL = nar ? 30 : 40, side = nar ? 64 : 120;
  const cs = Math.min(54, (L.W - 2 * L.pad - RL - side) / 8, (L.H - 150) / 5);
  const x0 = (L.W - RL - 8 * cs - side) / 2 + RL, y0 = (L.H - 5 * cs) / 2;
  const boxes = []; IDX.forEach((I, i) => I.forEach(j => boxes.push({r: i, c: j, h: 1, w: 1, a: true, op: e})));
  n.push({t: 'mat', k: 'S', x: x0, y: y0, data: SM, cs, kind: 'p', name: 'S', label: 'S（softmax 亲和度）', shape: '', cl: ELAB, rl: TOK, boxes, num: true, dec: cs < 33 ? 1 : 2,
    op: (i, j) => IDX[i].includes(j) ? 1 : 1 - .7 * e});
  IDX.forEach((I, i) => n.push(tx('id' + i, x0 + 8 * cs + 14, y0 + (i + .5) * cs + 5, nar ? `${I[0] + 1}, ${I[1] + 1}` : `→ 专家 ${I[0] + 1}, ${I[1] + 1}`, 't-mid', 'accent', e)));
  n.push(tx('idh', x0 + 8 * cs + 14, y0 - 12, 'idx', 't-sm', null, e));
  const cnt = Array(NE).fill(0); IDX.forEach(I => I.forEach(j => cnt[j]++));
  cnt.forEach((c, j) => n.push(tx('cn' + j, x0 + (j + .5) * cs, y0 + 5 * cs + 24, '×' + c, 't-sm t-c', c === CNT5[HOT5] ? 'k' : (c === 0 ? 'ink2' : null), seg(t, .5, 1))));
  n.push(tx('cnl', x0 - 8, y0 + 5 * cs + 24, '被选', 't-sm t-e', null, seg(t, .5, 1)));
  return {nodes: n, ro: `每个专家被选中的次数：[${cnt.join(', ')}]，合计 10 = 5 个 token × top-2`};
 }},
{title: '门控值：在选中的 2 个上归一化', dur: 2400, hold: 2600,
 body: '<p>左边是只保留 top-2 后的门控 g′（其余为空，即 0）。选中的两个 softmax 分数加起来<b>不到 1</b>（右侧 Σ）。</p><p><b>DeepSeekMoE / V2 不归一化</b>，直接用这两个数；<b>Mixtral、MiniMind（norm_topk_prob）</b>在选中的 K 个上重新归一化，右边每行和为 1。</p><p>归一化与否只改变两个专家输出的「比例和总尺度」，不改变选谁。</p>',
 f: 'g<sub>i,t</sub> = g′<sub>i,t</sub> / Σ<sub>j</sub> g′<sub>j,t</sub>',
 shapes: [['g′, g', '[T, N] = [5, 8]，每行 2 个非零']],
 code: 'if norm_topk:\n    w = w / w.sum(dim=-1, keepdim=True)\n<span class="c"># DeepSeekMoE 16B：norm_topk_prob = false</span>',
 draw(L, t) {
  const nar = L.nar, n = [], e = ease(t), RL = nar ? 30 : 40;
  let cs, a, b;
  if (!nar) { cs = Math.min(44, (L.W - 2 * L.pad - 2 * RL - 170) / 16); const tw = 2 * RL + 16 * cs + 170, x0 = (L.W - tw) / 2 + RL, y0 = (L.H - 5 * cs) / 2; a = {x: x0, y: y0}; b = {x: x0 + 8 * cs + 120, y: y0}; }
  else { cs = Math.min(38, (L.W - 2 * L.pad - RL - 60) / 8); const x0 = (L.W - RL - 8 * cs - 60) / 2 + RL; a = {x: x0, y: 70}; b = {x: x0, y: 70 + 5 * cs + 110}; }
  n.push({t: 'mat', k: 'GR', x: a.x, y: a.y, data: GS_RAW, cs, kind: 'p', name: 'g′', label: 'g′（只留 top-2）', shape: '', cl: ELAB, rl: TOK, vmax: 1, num: true, dec: cs < 33 ? 1 : 2});
  n.push({t: 'mat', k: 'GN', x: b.x, y: b.y, data: GS, cs, kind: 'p', name: 'g', label: 'g（归一化后）', shape: '', cl: ELAB, rl: nar ? TOK : null, vmax: 1, num: true, dec: cs < 33 ? 1 : 2, vis: (i) => t >= 1 || i < e * 5.2});
  GS_RAW.forEach((row, i) => {
    n.push(tx('ra' + i, a.x + 8 * cs + 8, a.y + (i + .5) * cs + 5, 'Σ=' + F(rowSum(row)), 't-sm'));
    n.push(tx('rb' + i, b.x + 8 * cs + 8, b.y + (i + .5) * cs + 5, 'Σ=1', 't-sm', null, t >= 1 || i < e * 5.2 ? 1 : 0));
  });
  if (!nar) n.push(arw('ar', `M${a.x + 8 * cs + 66} ${a.y + 2.5 * cs}H${b.x - 10}`, 1, 'accent'));
  else n.push(arw('ar', `M${L.W / 2} ${a.y + 5 * cs + 20}V${b.y - 54}`, 1, 'accent'));
  const i = Math.min(4, Math.floor(e * 5)), I = IDX[i];
  return {nodes: n, ro: `「${TOK[i]}」：专家 ${I[0] + 1}、${I[1] + 1} 的分数 ${F(SM[i][I[0]], 3)}、${F(SM[i][I[1]], 3)}，和 ${F(SM[i][I[0]] + SM[i][I[1]], 3)} → 归一化后 <b>${F(GS[i][I[0]], 3)}</b>、<b>${F(GS[i][I[1]], 3)}</b>`};
 }},
{title: 'DeepSeek-V3：sigmoid 亲和度', dur: 2400, hold: 2800,
 body: '<p>V3 把 softmax 换成 <b>sigmoid</b>：每个专家的亲和度独立落在 (0, 1)，不再互相抢一份概率。sigmoid 的和不是 1，所以选完 top-K 之后<b>必须</b>在选中的专家上归一化。</p><p>softmax 和 sigmoid 都是单调函数：<b>选出来的 top-2 完全相同</b>（同样的框）；但归一化后的权重不同，sigmoid 版通常更「平均」。</p>',
 f: 's<sub>i,t</sub> = Sigmoid( u<sub>t</sub><sup>T</sup> e<sub>i</sub> ), &nbsp; g<sub>i,t</sub> = g′<sub>i,t</sub> / Σ<sub>j</sub> g′<sub>j,t</sub>',
 shapes: [['s', '[T, N]，每个独立 ∈ (0,1)'], ['g', '[T, N]，每行 2 个非零、和为 1']],
 code: CODE_V3,
 draw(L, t) {
  const nar = L.nar, n = [], e = ease(t), RL = nar ? 30 : 40;
  let cs, a, b;
  if (!nar) { cs = Math.min(44, (L.W - 2 * L.pad - 2 * RL - 110) / 16); const tw = 2 * RL + 16 * cs + 110, x0 = (L.W - tw) / 2 + RL, y0 = (L.H - 5 * cs) / 2; a = {x: x0, y: y0}; b = {x: x0 + 8 * cs + 110, y: y0}; }
  else { cs = Math.min(40, (L.W - 2 * L.pad - RL - 20) / 8); const x0 = (L.W - RL - 8 * cs - 20) / 2 + RL; a = {x: x0, y: 70}; b = {x: x0, y: 70 + 5 * cs + 110}; }
  const boxes = []; IDX.forEach((I, i) => I.forEach(j => boxes.push({r: i, c: j, h: 1, w: 1, a: true})));
  n.push({t: 'mat', k: 'SG', x: a.x, y: a.y, data: SG, cs, kind: 's', name: 's', label: 's = sigmoid(Z)', shape: '', cl: ELAB, rl: TOK, vmax: 1, boxes, num: true, dec: cs < 33 ? 1 : 2});
  n.push({t: 'mat', k: 'GV', x: b.x, y: b.y, data: GV, cs, kind: 'p', name: 'g', label: 'g（top-2 后归一化）', shape: '', cl: ELAB, rl: nar ? TOK : null, vmax: 1, num: true, dec: cs < 33 ? 1 : 2, vis: (i) => t >= 1 || i < e * 5.2});
  if (!nar) n.push(arw('ar', `M${a.x + 8 * cs + 14} ${a.y + 2.5 * cs}H${b.x - 14}`, 1, 'accent'));
  else n.push(arw('ar', `M${L.W / 2} ${a.y + 5 * cs + 20}V${b.y - 54}`, 1, 'accent'));
  const i = TD, I = IDX[i];
  return {nodes: n, ro: `「${TOK[i]}」选专家 ${I[0] + 1}、${I[1] + 1}：softmax 归一化后 ${F(GS[i][I[0]])} / ${F(GS[i][I[1]])}；sigmoid（${F(SG[i][I[0]])}、${F(SG[i][I[1]])}）归一化后 <b>${F(GV[i][I[0]])} / ${F(GV[i][I[1]])}</b>`};
 }},
{title: 'dispatch：把 token 送到专家', dur: 3600, hold: 2600,
 body: '<p>每个 token 复制 K = 2 份，送进它选中的两个专家（卡片上的数是 V3 式门控值 g）；共享专家（绿色虚线）收下所有 token，权重 1。</p><p>实现上不是逐个 token 循环：把 idx 展平、按专家编号 <b>argsort</b>，同一个专家的 token 排成连续的一段，每个专家做一次矩阵乘。大规模训练时专家分布在不同 GPU 上，这一步就是一次 <b>all-to-all</b> 通信。</p>',
 f: 'order = argsort(idx.flatten()), &nbsp; tok = order // K',
 shapes: [['idx.flatten()', '[T·K] = [10]'], ['xs = x[tok]', '[10, 6]，按专家分好组']],
 code: 'flat_e = idx.reshape(-1)\norder = flat_e.argsort(stable=True)\ntok = order // k\ncounts = torch.bincount(flat_e, minlength=N).tolist()\nxs = x[tok]                     <span class="c"># dispatch</span>',
 draw(L, t) {
  const nar = L.nar, n = [];
  const cw = nar ? 46 : 56, ch = 36, gap = nar ? 10 : 16, cx0 = (L.W - (NT * cw + (NT - 1) * gap)) / 2, cy = 26;
  TOK.forEach((s, i) => n.push(box('tk' + i, cx0 + i * (cw + gap), cy, cw, ch, s, {lcls: 't-ttl', fill: 'x', tint: .1, stroke: 'x'})));
  const G = expertGrid(L, nar ? 104 : 130, nar ? L.H - 30 : Math.min(L.H - 40, 130 + 230));
  G.forEach((g, i) => n.push(box('eb' + i, g.x, g.y, g.w, g.h, '', {fill: i ? 'q' : 'v', tint: .05, stroke: i ? 'q' : 'v', dash: !i})));
  G.forEach((g, i) => n.push(tx('el' + i, g.x + g.w / 2, g.y + 18, i ? (nar ? '专家 ' : '') + i : '共享', 't-sm t-c', i ? 'q' : 'v')));
  const slots = Array(9).fill(0), mh = nar ? 22 : 26;
  const add = (ti, ei, w, ord) => {
    const g = G[ei], sl = slots[ei]++, mw = Math.min(g.w - 10, 64);
    const X1 = g.x + (g.w - mw) / 2, Y1 = g.y + 28 + sl * (mh + 4), X0 = cx0 + ti * (cw + gap) + (cw - mw) / 2, Y0 = cy;
    const p = ease(seg(t, ord / 15 * .55, ord / 15 * .55 + .4));
    n.push(box(`c${ti}_${ei}`, lerp(X0, X1, p), lerp(Y0, Y1, p), mw, mh, ei ? `${TOK[ti]} ${F(w)}` : TOK[ti], {lcls: 't-sm', fill: ei ? 'q' : 'v', tint: .2, stroke: ei ? 'q' : 'v', rx: 6, o: p > 0 ? 1 : 0}));
  };
  let ord = 0;
  for (let e = 0; e < NE; e++) for (let ti = 0; ti < NT; ti++) if (IDX[ti].includes(e)) add(ti, e + 1, GV[ti][e], ord++);
  for (let ti = 0; ti < NT; ti++) add(ti, 0, 1, ord + ti);
  const cnt = Array(NE).fill(0); IDX.forEach(I => I.forEach(j => cnt[j]++));
  return {nodes: n, ro: `按专家排好序后各专家收到的 token 数：[${cnt.join(', ')}]（共 10 个槽位）；共享专家收下全部 5 个。`};
 }},
{title: 'combine：加权求和 + 共享专家 + 残差', dur: 3200, hold: 2800,
 body: `<p>以「${TOK[T0]}」为例：它被送进专家 ${A0 + 1} 和 ${B0 + 1}。每个专家是一个小 SwiGLU/MLP，输出乘上自己的门控值；共享专家的输出权重是 1；最后加上残差 u<sub>t</sub>。</p><p>代码里用 <b>index_add_</b> 把每个槽位的输出加回原 token 的那一行：同一个 token 的 2 个输出要<b>累加</b>，直接赋值会互相覆盖。</p>`,
 f: 'h′<sub>t</sub> = u<sub>t</sub> + FFN<sup>(s)</sup>(u<sub>t</sub>) + Σ<sub>i</sub> g<sub>i,t</sub> FFN<sup>(r)</sup><sub>i</sub>(u<sub>t</sub>)',
 shapes: [['每行', '[d] = [6]'], ['out', '[T·K, d] → index_add_ → [T, d]']],
 code: 'out = torch.cat(outs) * w.reshape(-1)[order].unsqueeze(-1)\ny = torch.zeros(T, d).index_add_(0, tok, out)   <span class="c"># combine</span>\nh = u + shared(u) + y',
 draw(L, t) {
  const nar = L.nar, n = [], RL = nar ? 84 : 170;
  const cs = Math.min(50, (L.W - 2 * L.pad - RL - (nar ? 50 : 80)) / 6, (L.H - 120) / 7.4);
  const x0 = (L.W - RL - 6 * cs - (nar ? 50 : 80)) / 2 + RL, gy = cs * .45, y0 = (L.H - (5 * cs + 4 * gy + 30)) / 2;
  const rows = [[X[T0], 'x', 'u（残差）', ''], [FS0, 'v', nar ? '共享专家' : '共享专家 FFN(u)', '× 1'],
    [FA0, 'q', nar ? `专家 ${A0 + 1}` : `g × 专家 ${A0 + 1}(u)`, '× ' + F(GV[T0][A0])], [FB0, 'q', nar ? `专家 ${B0 + 1}` : `g × 专家 ${B0 + 1}(u)`, '× ' + F(GV[T0][B0])]];
  const vmax = Math.max(...[].concat(X[T0], FS0, FA0, FB0, H0).map(Math.abs));
  rows.forEach(([v, kd, lab, wt], r) => {
    const y = y0 + r * (cs + gy), a = seg(t, r * .15, r * .15 + .3);
    n.push({t: 'mat', k: 'r' + r, x: x0, y, data: [v], cs, kind: kd, name: lab, label: '', shape: '', rl: [lab], vmax, dec: cs < 33 ? 1 : 2, num: true, op: () => a, rlop: () => a});
    if (r) n.push(tx('pl' + r, x0 - RL + 2, y - gy / 2 + 6, '+', 't-mid', null, a));
    if (wt) n.push(tx('wt' + r, x0 + 6 * cs + (nar ? 6 : 12), y + cs / 2 + 5, wt, nar ? 't-sm' : 't-mid', kd, a));
  });
  const yh = y0 + 4 * (cs + gy) + 18, a = seg(t, .7, 1);
  n.push(line('eq', `M${x0 - 6} ${yh - 10}H${x0 + 6 * cs + 6}`, 'ink2', 1.6, a));
  n.push({t: 'mat', k: 'h', x: x0, y: yh, data: [H0], cs, kind: 'o', name: 'h′', label: '', shape: '', rl: ['h′'], vmax, dec: cs < 33 ? 1 : 2, num: true, op: () => a, rlop: () => a});
  return {nodes: n, ro: `h′[0] = ${F(X[T0][0])} + ${F(FS0[0])} + ${F(FA0[0])} + ${F(FB0[0])} = <b>${F(H0[0])}</b>（第 1 维；其余各维同理）`};
 }},
{title: '一个 batch 的负载：不均衡', dur: 2200, hold: 2800,
 body: `<p>把同样的路由用在一个 <b>${NB} 个 token</b> 的 batch 上（top-2，共 ${NB * KK} 个槽位，平均每个专家 ${MEANC} 个）。</p><p>因为 token 有公共方向、路由器又不关心忙闲，专家 ${HOTB + 1} 拿到了平均的 <b>${F(maxOver(CNT0))} 倍</b>，专家 ${COLDB + 1} 只拿到 ${CNT0[COLDB]} 个，几乎闲着。专家并行时一步的耗时由最忙的专家决定；有容量上限时，超出的 token 会被丢掉。</p>`,
 f: 'load<sub>i</sub> = Σ<sub>t</sub> 1( i ∈ idx<sub>t</sub> )',
 shapes: [['batch', `T = ${NB}，T·K = ${NB * KK} 个槽位`], ['load', '[N] = [8]']],
 code: 'counts = torch.bincount(idx.flatten(), minlength=N)\nprint(counts.max() / counts.float().mean())',
 draw(L, t) {
  const nar = L.nar, e = ease(t);
  const bx = {x: L.pad + (nar ? 34 : 70), y: 70, w: L.W - 2 * L.pad - (nar ? 44 : 140), h: L.H - 170};
  const vmax = Math.max(...CNT0) * 1.12, fr = barFrame('b', bx, NE, vmax, ELAB.map(s => nar ? s : '专家 ' + s));
  const n = fr.nodes, bw = Math.min(54, fr.cw * .6);
  n.push(tx('ttl', L.W / 2, 34, `${NB} 个 token 的负载（每个专家收到的槽位数）`, 't-mid t-c'));
  CNT0.forEach((c, i) => {
    const cx = bx.x + (i + .5) * fr.cw, v = c * e, hot = c > MEANC;
    n.push(fp('bar' + i, rp(cx - bw / 2, fr.base, bw, -(v / vmax) * bx.h, 4), hot ? 'k' : 'q', .85));
    n.push(tx('bv' + i, cx, fr.Y(v) - 8, String(Math.round(v)), 't-sm t-c', hot ? 'k' : null));
  });
  n.push(line('mean', `M${bx.x} ${fr.Y(MEANC)}H${bx.x + bx.w}`, 'ink2', 1.4, 1, true));
  n.push(tx('ml', bx.x - 6, fr.Y(MEANC) + 4, `均 ${MEANC}`, 't-sm t-e'));
  return {nodes: n, ro: `负载 [${CNT0.join(', ')}]：最大 / 平均 = <b>${F(maxOver(CNT0))}</b>；变异系数 CV = ${F(Math.sqrt(CNT0.reduce((a, c) => a + (c - MEANC) ** 2, 0) / NE) / MEANC)}`};
 }},
{title: '辅助损失：Σ f<sub>i</sub>·P<sub>i</sub>', dur: 2600, hold: 3200,
 body: '<p>DeepSeekMoE / Switch 的做法：给 loss 加一项 <b>α Σ f<sub>i</sub>P<sub>i</sub></b>。<span class="o">f<sub>i</sub></span> 是专家 i 实际拿到的 token 比例（来自 topk 计数，<b>不可导</b>，均衡时每个 = 1）；<span class="s">P<sub>i</sub></span> 是路由器给它的平均 softmax 概率（<b>可导</b>）。</p><p>反向时 f<sub>i</sub> 是常数权重，梯度 ∝ s<sub>i,t</sub>(f<sub>i</sub> − Σ<sub>j</sub>f<sub>j</sub>s<sub>j,t</sub>)：<b>过载专家的 logit 被压低（↓）</b>、欠载的被抬高（↑）。完全均衡时损失 = 1。</p>',
 f: 'L<sub>ExpBal</sub> = α<sub>1</sub> Σ<sub>i</sub> f<sub>i</sub>P<sub>i</sub>, &nbsp; f<sub>i</sub> = N/(K T) · Σ<sub>t</sub> 1(t 选 i), &nbsp; P<sub>i</sub> = (1/T) Σ<sub>t</sub> s<sub>i,t</sub>',
 shapes: [['f, P', '[N] = [8]'], ['V2 的 α₁', '0.003'], ['V3 序列级 α', '0.0001']],
 code: 'f = torch.bincount(idx.flatten(), minlength=N).float() * N / (k * T)\nP = s.mean(0)                  <span class="c"># 可导</span>\nloss_bal = (f * P).sum()       <span class="c"># f 当常数</span>',
 draw(L, t) {
  const nar = L.nar, e = ease(t);
  const bx = {x: L.pad + (nar ? 28 : 60), y: 76, w: L.W - 2 * L.pad - (nar ? 36 : 120), h: L.H - (nar ? 230 : 220)};
  const vmax = Math.max(...FI, ...PI.map(p => p * NE)) * 1.1, fr = barFrame('b', bx, NE, vmax, ELAB.map(s => nar ? s : '专家 ' + s));
  const n = fr.nodes, bw = Math.min(26, fr.cw * .3);
  n.push(tx('ttl', L.W / 2, 30, `Σ f·P = ${F(LAUX * e, 3)}（完全均衡时 = 1）`, 't-mid t-c', 'accent'));
  n.push(fp('lg1', rp(L.W / 2 - (nar ? 120 : 150), 46, 12, 12, 2), 'o')); n.push(tx('lg1t', L.W / 2 - (nar ? 104 : 134), 57, 'f（不可导）', 't-sm'));
  n.push(fp('lg2', rp(L.W / 2 + (nar ? 10 : 20), 46, 12, 12, 2), 's')); n.push(tx('lg2t', L.W / 2 + (nar ? 26 : 36), 57, 'N·P（可导）', 't-sm'));
  for (let i = 0; i < NE; i++) {
    const cx = bx.x + (i + .5) * fr.cw, f = FI[i] * e, p = PI[i] * NE * e;
    n.push(fp('f' + i, rp(cx - bw - 1, fr.base, bw, -(f / vmax) * bx.h, 3), 'o', .9));
    n.push(fp('p' + i, rp(cx + 1, fr.base, bw, -(p / vmax) * bx.h, 3), 's', .9));
    const up = GRAD[i] < 0, a = seg(t, .6, 1), ay = fr.base + 36;
    n.push({t: 'path', k: 'ga' + i, d: up ? `M${cx} ${ay + 26}V${ay + 2}` : `M${cx} ${ay}V${ay + 24}`, cls: 'pth', stroke: up ? 'v' : 'k', sw: 3, mk: up ? 'v' : 'k', o: a * Math.min(1, .35 + Math.abs(GRAD[i]) / Math.max(...GRAD.map(Math.abs))) });
    if (!nar) n.push(tx('pv' + i, cx, ay + 50, 'f·P=' + F(FI[i] * PI[i], 3), 't-sm t-c', null, a));
  }
  n.push(line('one', `M${bx.x} ${fr.Y(1)}H${bx.x + bx.w}`, 'ink2', 1.2, 1, true));
  n.push(tx('onel', bx.x + bx.w, fr.Y(1) - 6, '均衡 = 1', 't-sm t-e'));
  n.push(tx('gl', bx.x - 6, fr.base + 54, nar ? '' : '梯度方向', 't-sm t-e', null, seg(t, .6, 1)));
  const hi = FI.indexOf(Math.max(...FI));
  return {nodes: n, ro: `专家 ${hi + 1}：f = ${F(FI[hi])}，P = ${F(PI[hi], 3)}，对 logit 的平均梯度 +${F(GRAD[hi], 3)}（正 → 被压低）。f = [${FI.map(v => F(v)).join(', ')}]`};
 }},
{title: 'V3：用 bias 调负载，模拟 30 轮', dur: 6000, hold: 2600,
 body: `<p>V3 去掉了辅助损失（只留 α = 0.0001 的序列级小损失）。每个专家有一个 <b>bias b<sub>i</sub></b>，只加在「选谁」的分数上。每个训练步结束后看负载：<span class="k">过载 b<sub>i</sub> −= γ</span>，<span class="v">欠载 b<sub>i</sub> += γ</span>。</p><p>这里在同一个 ${NB} 个 token 的 batch 上真的模拟 ${ROUNDS} 轮（γ = ${GAM}，论文是 0.001，按每个训练步更新）。上图负载、下图 bias：过载的专家 ${HOTB + 1} 的 bias 一路下降，闲着的专家 ${COLDB + 1} 的上升，负载很快被拉平。</p><p>bias 不进 loss、没有梯度，不会和语言建模的目标打架。</p>`,
 f: 'b<sub>i</sub> ← b<sub>i</sub> − γ · sign( load<sub>i</sub> − mean(load) )',
 shapes: [['b', '[N]，buffer，不是参数'], ['γ', `玩具 ${GAM}；V3 前 14.3T token 0.001，最后 500B 为 0`]],
 code: 'def update_bias(b, idx, n_exp, gamma):\n    load = torch.bincount(idx.flatten(), minlength=n_exp).float()\n    return b + gamma * torch.sign(load.mean() - load)',
 draw(L, t) {
  const nar = L.nar, k = t >= 1 ? ROUNDS : Math.floor(t * ROUNDS), c = LH[k], b = BH[k];
  const lx = L.pad + (nar ? 30 : 64), w = L.W - 2 * L.pad - (nar ? 40 : 128);
  const h1 = (L.H - 200) * .55, h2 = (L.H - 200) * .45;
  const bx1 = {x: lx, y: 56, w, h: h1}, bx2 = {x: lx, y: 56 + h1 + 76, w, h: h2};
  const vmax = Math.max(...CNT0) * 1.1, fr = barFrame('l', bx1, NE, vmax, ELAB.map(s => nar ? s : '专家 ' + s));
  const n = fr.nodes, bw = Math.min(50, fr.cw * .58);
  n.push(tx('t1', L.W / 2, 30, `第 ${k} 轮：负载 最大/平均 = ${F(maxOver(c))}`, 't-mid t-c', maxOver(c) < 1.2 ? 'v' : 'k'));
  c.forEach((v, i) => {
    const cx = bx1.x + (i + .5) * fr.cw, hot = v > MEANC;
    n.push(fp('lb' + i, rp(cx - bw / 2, fr.base, bw, -(v / vmax) * bx1.h, 4), hot ? 'k' : 'q', .85));
    n.push(tx('lv' + i, cx, fr.Y(v) - 7, String(v), 't-sm t-c'));
    n.push(fp('g' + i, rp(cx - bw / 2, fr.base, bw, -(CNT0[i] / vmax) * bx1.h, 4), 'x', 0));
  });
  n.push(line('mean', `M${bx1.x} ${fr.Y(MEANC)}H${bx1.x + bx1.w}`, 'ink2', 1.4, 1, true));
  n.push(tx('ml', bx1.x - 6, fr.Y(MEANC) + 4, '均 ' + MEANC, 't-sm t-e'));
  const bmax = Math.max(.05, ...BH[ROUNDS].map(Math.abs)) * 1.15, mid = bx2.y + bx2.h / 2;
  n.push(line('bz', `M${bx2.x - 4} ${mid}H${bx2.x + bx2.w + 4}`, 'line', 1.2));
  n.push(tx('bt', bx2.x - 8, mid + 5, 'bias', 't-sm t-e'));
  b.forEach((v, i) => {
    const cx = bx2.x + (i + .5) * fr.cw, hh = v / bmax * bx2.h / 2;
    n.push(fp('bb' + i, rp(cx - bw / 2, mid, bw, -hh, 3), v < 0 ? 'k' : 'v', .85));
    n.push(tx('bbv' + i, cx, v < 0 ? mid - hh + 16 : mid - hh - 6, F(v, 2), 't-sm t-c'));
  });
  return {nodes: n, ro: `第 ${k} 轮：负载 [${c.join(', ')}]；bias [${b.map(v => F(v, 2)).join(', ')}]`};
 }},
{title: 'bias 只决定选谁，不改变权重', dur: 3000, hold: 3200,
 body: `<p>看 batch 里的「${TOK[TC]}」。灰色细条是原始亲和度 s<sub>i</sub>，彩色是用来<b>选择</b>的 s<sub>i</sub> + b<sub>i</sub>。加 bias 之前选专家 ${SELB.map(j => j + 1).join('、')}；加上训练好的 bias 后，过载专家被压低，改选专家 ${SELA.map(j => j + 1).join('、')}。</p><p>但门控权重<b>只用原始 s</b> 在新选中的专家上归一化，b 的数值完全不进入输出：bias 只负责「把 token 分到哪」，不负责「输出怎么混」。</p>`,
 f: 'g′<sub>i,t</sub> = s<sub>i,t</sub> &nbsp;若 s<sub>i,t</sub> + b<sub>i</sub> ∈ TopK({s<sub>j,t</sub> + b<sub>j</sub>}, K<sub>r</sub>)，否则 0',
 shapes: [['s + b', '只用于 topk'], ['g', '只用 s']],
 code: 'idx = (s + b).topk(k, dim=-1).indices      <span class="c"># 选择：s + b</span>\ng = torch.zeros_like(s).scatter(1, idx, s.gather(1, idx))\ng = g / g.sum(-1, keepdim=True)           <span class="c"># 值：原始 s</span>',
 draw(L, t) {
  const nar = L.nar, e = ease(seg(t, 0, .6)), s = SG[TC], sel = e > .5 ? SELA : SELB;
  const bx = {x: L.pad + (nar ? 34 : 70), y: 60, w: L.W - 2 * L.pad - (nar ? 44 : 140), h: L.H - (nar ? 260 : 230)};
  const vals = s.map((v, j) => v + BF[j]);
  const vmax = Math.max(...s, ...vals) * 1.12, fr = barFrame('b', bx, NE, vmax, ELAB.map(q => nar ? q : '专家 ' + q));
  const n = fr.nodes, bw = Math.min(46, fr.cw * .56);
  n.push(tx('ttl', L.W / 2, 30, `「${TOK[TC]}」用来选择的分数：${e < .5 ? 's（加 bias 前）' : 's + b（加 bias 后）'}`, 't-mid t-c'));
  s.forEach((v, j) => {
    const cx = bx.x + (j + .5) * fr.cw, val = v + e * BF[j], on = sel.includes(j);
    n.push(fp('bs' + j, rp(cx - bw / 2, fr.base, bw, -(val / vmax) * bx.h, 4), on ? 'accent' : 'x', on ? .85 : .35));
    n.push(fp('sg' + j, rp(cx - 3, fr.base, 6, -(v / vmax) * bx.h, 2), 'ink2', .55));
    n.push(tx('bv' + j, cx, fr.Y(Math.max(val, v)) - 8, F(val), 't-sm t-c', on ? 'accent' : null));
    n.push(ring('r' + j, cx - bw / 2 - 4, fr.Y(Math.max(val, v)) - 24, bw + 8, fr.base - fr.Y(Math.max(val, v)) + 28, on ? 1 : 0));
  });
  const y1 = fr.base + 50, a = seg(t, .6, 1);
  n.push(tx('wb', L.W / 2, y1, `加 bias 前：选 ${SELB.map(j => j + 1).join('、')}，g = ${WB.map(v => F(v)).join(' / ')}`, nar ? 't-sm t-c' : 't-mid t-c'));
  n.push(tx('wa', L.W / 2, y1 + 28, `加 bias 后：选 ${SELA.map(j => j + 1).join('、')}，g = ${WA.map(v => F(v)).join(' / ')}`, nar ? 't-sm t-c' : 't-mid t-c', 'accent', a));
  n.push(tx('wc', L.W / 2, y1 + 54, `= s 在新选择上归一化：${SELA.map(j => F(s[j])).join(' / ')} ÷ ${F(SELA.reduce((q, j) => q + s[j], 0))}`, 't-sm t-c', null, a));
  return {nodes: n, ro: `bias = [${BF.map(v => F(v, 2)).join(', ')}]。新权重 ${WA.map(v => F(v, 3)).join(' / ')} 只由 s 决定，和 b 的大小无关。`};
 }},
{title: '细粒度专家 + 共享专家（DeepSeekMoE）', dur: 3000, hold: 3600,
 body: '<p>同样的专家总参数、同样的每 token 激活参数，三种切法：</p><p><b>①</b> 8 个大专家选 2：只有 C(8,2) = 28 种组合；<b>②</b> 每个切成 4 份，32 个小专家选 8：组合数暴涨，专家可以更专一（缓解知识混杂）；<b>③</b> 再拿出 1 个做<span class="v">共享专家</span>，所有 token 都走，负责通用知识，路由专家 31 选 7（减少冗余）。</p><p>论文的例子：16 选 2 是 120 种，切 4 份后 64 选 8 是 4,426,165,368 种。V3：1 共享 + 256 路由选 8。</p>',
 f: 'mN 个专家选 mK 个；共享 K<sub>s</sub> 个后：路由 mN − K<sub>s</sub> 选 mK − K<sub>s</sub>',
 shapes: [['DeepSeekMoE 16B', '2 共享 + 64 路由，选 6'], ['DeepSeek-V3', '1 共享 + 256 路由，选 8']],
 code: '<span class="c"># 第 5 节：三种切法参数完全相同</span>\nCFG5 = {"粗粒度": dict(n_exp=8,  k=2, h=8),\n        "细粒度": dict(n_exp=32, k=8, h=2),\n        "细+共享": dict(n_exp=31, k=7, h=2, n_shared=1)}',
 draw(L, t) {
  const nar = L.nar, n = [], e = ease(t);
  const cfg = [{rows: 2, cols: 4, sel: [1, 6], sh: 0, t1: '① 8 选 2', t2: `C(8, 2) = ${comb(8, 2)}`},
    {rows: 4, cols: 8, sel: [2, 5, 9, 14, 19, 22, 27, 30], sh: 0, t1: '② 32 选 8', t2: `C(32, 8) = ${nfmt(comb(32, 8))}`},
    {rows: 4, cols: 8, sel: [3, 6, 10, 13, 20, 25, 29], sh: 1, t1: '③ 1 共享 + 31 选 7', t2: `C(31, 7) = ${nfmt(comb(31, 7))}`}];
  const pw = nar ? Math.min(250, L.W - 2 * L.pad) : Math.min(230, (L.W - 2 * L.pad - 60) / 3), ph = nar ? (L.H - 3 * 74 - 20) / 3 : Math.min(150, pw * .62);
  cfg.forEach((c, ci) => {
    const px = nar ? (L.W - pw) / 2 : L.pad + (L.W - 2 * L.pad - 3 * pw - 60) / 2 + ci * (pw + 30), py = nar ? 28 + ci * (ph + 74) : (L.H - ph) / 2 - 10;
    const a = seg(t, ci * .2, ci * .2 + .45), gap = 4, cw = (pw - (c.cols - 1) * gap) / c.cols, chh = (ph - (c.rows - 1) * gap) / c.rows;
    n.push(tx('ct' + ci, px + pw / 2, py - 12, c.t1, 't-mid t-c', null, a));
    for (let q = 0; q < c.rows * c.cols; q++) {
      const r = Math.floor(q / c.cols), cc = q % c.cols, shared = c.sh && q === 0, on = shared || c.sel.includes(q);
      n.push(fp(`c${ci}_${q}`, rp(px + cc * (cw + gap), py + r * (chh + gap), cw, chh, 3), shared ? 'v' : (on ? 'q' : 'x'), a * (on ? .85 * Math.max(.25, e) + .1 : .16)));
    }
    n.push(tx('cc' + ci, px + pw / 2, py + ph + 24, c.t2, 't-sm t-c', ci ? 'accent' : null, a));
  });
  if (!nar) n.push(tx('ft', L.W / 2, (L.H - Math.min(150, Math.min(230, (L.W - 2 * L.pad - 60) / 3) * .62)) / 2 + Math.min(150, Math.min(230, (L.W - 2 * L.pad - 60) / 3) * .62) + 56, '蓝 = 某个 token 激活的路由专家，绿 = 共享专家；三种切法激活的总面积相同', 't-sm t-c', null, seg(t, .7, 1)));
  return {nodes: n, ro: `组合数：28 → ${nfmt(comb(32, 8))} → ${nfmt(comb(31, 7))}。论文：C(16,2) = 120，C(64,8) = 4,426,165,368。`};
 }}
];
const P = VZ.player({steps, layout, state: {}});
