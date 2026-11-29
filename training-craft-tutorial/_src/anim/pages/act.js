/* ---------- data: everything below is computed here with a fixed seed ---------- */
const erf = x => {            /* Abramowitz & Stegun 7.1.26，最大误差 1.5e-7，足够画图和显示 3 位小数 */
  const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
};
const sigm = z => 1 / (1 + Math.exp(-z));
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
const phi = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const silu = z => z * sigm(z);
const ACT = [
  {id: 'sig', name: 'sigmoid', c: 'q', f: sigm, d: z => sigm(z) * (1 - sigm(z)), fs: 'σ(z)', ds: 'σ′(z)'},
  {id: 'tanh', name: 'tanh', c: 'v', f: Math.tanh, d: z => 1 - Math.tanh(z) ** 2, fs: 'tanh(z)', ds: 'tanh′(z)'},
  {id: 'relu', name: 'ReLU', c: 'k', f: z => Math.max(0, z), d: z => z > 0 ? 1 : 0, fs: 'ReLU(z)', ds: 'ReLU′(z)'},
  {id: 'gelu', name: 'GELU', c: 's', f: z => z * Phi(z), d: z => Phi(z) + z * phi(z), fs: 'GELU(z)', ds: 'GELU′(z)'},
  {id: 'silu', name: 'SiLU', c: 'o', f: silu, d: z => sigm(z) * (1 + z * (1 - sigm(z))), fs: 'SiLU(z)', ds: 'SiLU′(z)'}
];
const XR = [-6, 6], YR = [-1.15, 1.6];
const NS = 481, ZS = Array.from({length: NS}, (_, i) => XR[0] + (XR[1] - XR[0]) * i / (NS - 1));
ACT.forEach(a => {
  a.fv = ZS.map(a.f); a.dv = ZS.map(a.d);
  a.dmax = Math.max(...a.dv.map(Math.abs));
  /* 饱和区：|f′| < 5% · max|f′|，在 [-6, 6] 上数值地找出所有区间 */
  const low = a.dv.map(v => Math.abs(v) < 0.05 * a.dmax), zones = [];
  let st = null;
  low.forEach((b, i) => { if (b && st == null) st = i; if ((!b || i === NS - 1) && st != null) { zones.push([ZS[st], ZS[b ? i : i - 1]]); st = null; } });
  a.zones = zones.filter(zr => zr[0] <= XR[0] + 1e-9 || zr[1] >= XR[1] - 1e-9);   /* 只保留两端的饱和区（导数过零点附近的窄带不算） */
  a.inZone = z => a.zones.some(zr => z >= zr[0] && z <= zr[1]);
  const im = a.fv.indexOf(Math.min(...a.fv)); a.zmin = ZS[im]; a.fmin = a.fv[im];
  const id = a.dv.indexOf(Math.max(...a.dv)); a.zdm = ZS[id];
});
/* 每个激活函数的点最后停在哪：sigmoid 停在右饱和区，tanh 左饱和区，ReLU 负半轴，GELU 停在负半轴（导数为负但不为 0），SiLU 停在导数最大处 */
const STOP = {sig: 4.5, tanh: -3, relu: -2, gelu: -1.5, silu: +ACT[4].zdm.toFixed(2)};

/* 一个神经元在 8 个 token 上的 pre-activation */
const r0 = RNG(20261128);
const TOK8 = ['今', '天', '天', '气', '真', '不', '错', '啊'];
const Z8 = Array.from({length: 8}, () => +(gauss(r0) * 1.3).toFixed(2));
const R8 = Z8.map(z => Math.max(0, z)), RD8 = Z8.map(z => z > 0 ? 1 : 0);
const S8 = Z8.map(z => +silu(z).toFixed(4)), SD8 = Z8.map(z => +ACT[4].d(z).toFixed(4));
const NDEAD8 = RD8.filter(v => v === 0).length;

/* 一个 SwiGLU FFN：4 个 token，d = 3，d_ff = 8（= 8/3 · 3） */
const TT = 4, DD = 3, DF = 8;
const r1 = RNG(31337);
const X = randM(r1, TT, DD, 1.0), WG = randM(r1, DD, DF, 0.8), WU = randM(r1, DD, DF, 0.8), WD = randM(r1, DF, DD, 0.45);
const G = matmul(X, WG), U = matmul(X, WU);
const S = G.map(r => r.map(silu)), Hm = S.map((r, i) => r.map((v, j) => v * U[i][j])), Y = matmul(Hm, WD);
const CLOSE = 0.2;                                          /* |SiLU(g)| < 0.2 视为门基本关闭 */
const CLOSED = S.map(r => r.map(v => Math.abs(v) < CLOSE));
const NCLOSED = CLOSED.flat().filter(Boolean).length;
/* 例子格：找一个门关着、但 |u| 很大的格子（最能说明「门把值挡住了」） */
const EX = (() => { let b = [0, 0], bv = -1; for (let i = 0; i < TT; i++) for (let j = 0; j < DF; j++) if (CLOSED[i][j] && Math.abs(U[i][j]) > bv) { bv = Math.abs(U[i][j]); b = [i, j]; } return b; })();
const EXO = (() => { let b = [0, 0], bv = -1; for (let i = 0; i < TT; i++) for (let j = 0; j < DF; j++) if (!CLOSED[i][j] && Math.abs(Hm[i][j]) > bv) { bv = Math.abs(Hm[i][j]); b = [i, j]; } return b; })();
const TLAB = ['t_{1}', 't_{2}', 't_{3}', 't_{4}'], CLAB8 = Array.from({length: DF}, (_, j) => String(j + 1)), CLAB3 = ['1', '2', '3'];
/* 参数量（每层 FFN） */
const PARAM = [
  {name: '玩具 d = 3', d: 3, dff: 8},
  {name: 'MiniMind d = 768', d: 768, dff: 2432},
  {name: 'Llama-7B d = 4096', d: 4096, dff: 11008}
];
const nfmt = n => n >= 1e6 ? (n / 1e6).toFixed(2) + 'M' : n.toLocaleString('en-US');
const P1 = (v, d = 2) => (v >= 0 ? '' : '−') + Math.abs(v).toFixed(d);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(640, Math.min(720, W * 1.8))) : Math.round(Math.max(500, Math.min(600, W * 0.62)));
  return {W, H, nar, pad: nar ? 12 : 24};
}

/* ---------- small builders (same style as advanced-topics/moe.js, r1.js) ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const ring = (k, x, y, w, h, o, c = 'accent', sw = 2.5) => ({t: 'path', k, d: rp(x, y, w, h, 6), cls: 'pth', stroke: c, sw, o});
const arw = (k, d, o, c = 'ink2') => ({t: 'path', k, d, cls: 'arr', mk: c, stroke: c === 'ink2' ? null : c, o});
const box = (k, x, y, w, h, label, o = {}) => Object.assign({t: 'box', k, x, y, w, h, label, lcls: 't-mid'}, o);

/* ---------- the activation plot (steps 1–6) ---------- */
function plotBox(L) {
  if (L.nar) return {x: L.pad + 30, y: 96, w: L.W - 2 * L.pad - 38, h: L.H - 310};
  return {x: L.pad + 46, y: 70, w: L.W - 2 * L.pad - 70, h: L.H - 172};
}
function axes(L, bx) {
  const X = v => bx.x + (v - XR[0]) / (XR[1] - XR[0]) * bx.w;
  const Yf = v => bx.y + bx.h - (v - YR[0]) / (YR[1] - YR[0]) * bx.h;
  const n = [];
  n.push({t: 'path', k: 'ax', d: `M${bx.x} ${Yf(0)}H${bx.x + bx.w + 8}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: 'ay', d: `M${X(0)} ${bx.y + bx.h}V${bx.y - 10}`, cls: 'arr', mk: 'ink2'});
  [-6, -4, -2, 2, 4, 6].forEach((v, i) => {
    if (L.nar && Math.abs(v) === 6) return;
    n.push({t: 'path', k: 'xt' + i, d: `M${X(v)} ${Yf(0)}v5`, cls: 'arr'});
    n.push(tx('xl' + i, X(v), Yf(0) + 19, String(v).replace('-', '−'), 't-sm t-c'));
  });
  [-1, 0.5, 1, 1.5].forEach((v, i) => {
    n.push(line('yg' + i, `M${bx.x} ${Yf(v)}H${bx.x + bx.w}`, 'line', 1, 0.8, true));
    n.push(tx('yl' + i, bx.x - 6, Yf(v) + 4, String(v).replace('-', '−'), 't-sm t-e'));
  });
  n.push(tx('xn', bx.x + bx.w + 4, Yf(0) - 8, 'z', 't-big sm t-e'));
  return {X, Y: Yf, n};
}
/* curve path, clipped to the plot box and drawn up to fraction p (left → right) */
function curveD(vals, X, Y, p = 1) {
  const last = Math.max(1, Math.round(p * (NS - 1)));
  let d = '', pen = false;
  for (let i = 0; i <= last; i++) {
    const v = vals[i];
    if (v < YR[0] || v > YR[1]) { pen = false; continue; }
    d += (pen ? 'L' : 'M') + X(ZS[i]).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true;
  }
  return d || `M${X(ZS[0])} ${Y(0)}`;
}
const CODE_ACT = {
  sig: '<span class="c"># 2.1 节</span>\ny = torch.sigmoid(z)\ndy = y * (1 - y)          <span class="c"># 最大 0.25（z = 0）</span>',
  tanh: '<span class="c"># 2.1 节</span>\ny = torch.tanh(z)\ndy = 1 - y ** 2           <span class="c"># 最大 1（z = 0）</span>',
  relu: '<span class="c"># 3.1 节</span>\ny = F.relu(z)             <span class="c"># max(0, z)</span>\ndy = (z > 0).float()      <span class="c"># 负半轴恒为 0</span>',
  gelu: '<span class="c"># 4.1 节</span>\ndef gelu_exact(z):\n    return z * 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))\n<span class="c"># = F.gelu(z)；tanh 近似 = F.gelu(z, approximate="tanh")</span>',
  silu: '<span class="c"># 4.2 节</span>\ndef silu(z):\n    return z * torch.sigmoid(z)        <span class="c"># = F.silu(z)</span>\ndef silu_grad(z):\n    s = torch.sigmoid(z)\n    return s * (1 + z * (1 - s))'
};
function actScene(L, t, ai, opt = {}) {
  const a = ACT[ai], bx = plotBox(L), A = axes(L, bx), n = A.n, nar = L.nar;
  const drawP = opt.sweepOnly ? 1 : ease(seg(t, 0, opt.sweep ? .4 : .75));
  /* ghosts of earlier curves */
  (opt.ghost || []).forEach(gi => n.push(line('gh' + gi, curveD(ACT[gi].fv, A.X, A.Y), 'ink2', 1.3, 0.28)));
  /* saturation zones */
  const zo = opt.sweepOnly ? 1 : seg(t, .35, .6);
  a.zones.forEach((zr, i) => {
    const x0 = A.X(zr[0]), x1 = A.X(zr[1]);
    if (x1 - x0 < 4) return;
    n.push(fp('zn' + i, rp(x0, bx.y, x1 - x0, bx.h, 2), 'k', 0.10 * zo));
    const lab = a.id === 'relu' ? '梯度 = 0' : '梯度≈0';
    if (x1 - x0 > (nar ? 40 : 54)) n.push(tx('zl' + i, (x0 + x1) / 2, bx.y + 16, lab, 't-sm t-c', 'k', zo));
  });
  n.push(line('cf', curveD(a.fv, A.X, A.Y, drawP), a.c, 3, 1));
  n.push(line('cd', curveD(a.dv, A.X, A.Y, drawP), a.c, 2, 0.9, true));
  /* legend */
  const lx = nar ? bx.x + 6 : bx.x + 14, ly = bx.y - (nar ? 46 : 40);
  n.push(line('lgf', `M${lx} ${ly}h26`, a.c, 3, 1)); n.push(tx('lgft', lx + 32, ly + 5, a.fs, 't-mid', null));
  const l2 = lx + (nar ? 104 : 128);
  n.push(line('lgd', `M${l2} ${ly}h26`, a.c, 2, 0.9, true)); n.push(tx('lgdt', l2 + 32, ly + 5, a.ds + '（导数）', 't-mid'));
  /* moving point */
  let z = null;
  if (opt.sweep) {
    const tt = opt.sweepOnly ? t : seg(t, .45, 1);
    const stop = STOP[a.id];
    z = tt < .7 ? lerp(-5.6, 5.6, ease(tt / .7)) : lerp(5.6, stop, ease((tt - .7) / .3));
    if (t >= 1) z = stop;
    const fz = a.f(z), dz = a.d(z), sat = a.inZone(z);
    const px = A.X(z), py = Math.max(bx.y, Math.min(bx.y + bx.h, A.Y(fz))), pdy = A.Y(dz);
    const po = seg(tt, 0, .05) || (t >= 1 ? 1 : 0);
    n.push(line('pv', `M${px} ${A.Y(0)}V${Math.min(py, pdy) - 6}`, 'ink2', 1.2, po, true));
    n.push(dotN('pz', px, A.Y(0), 5, 'ink', po));
    n.push(dotN('pf', px, py, 6.5, a.c, po * (fz <= YR[1] ? 1 : 0.3)));
    n.push(dotN('pd', px, pdy, 5, sat ? 'k' : a.c, po));
    const vy = bx.y + bx.h + (nar ? 46 : 42);
    const vs = `z = ${P1(z)}    ${a.fs.replace('(z)', '')} = ${P1(fz, 3)}    ${a.ds.replace('(z)', '')} = ${P1(dz, 3)}`;
    n.push(tx('val', nar ? L.W / 2 : bx.x + bx.w / 2, vy, vs, 't-mid t-c', null, po));
    n.push(tx('valw', nar ? L.W / 2 : bx.x + bx.w / 2, vy + 22, sat ? (a.id === 'relu' ? '负半轴：梯度恰好为 0，这个输入对参数没有任何梯度' : '饱和区：梯度≈0，反向传播到这里几乎停住') : (dz > 1 ? '导数 > 1：梯度在这里被放大' : dz < 0 ? '导数为负但不为 0：仍有梯度（非单调）' : '梯度正常通过'), 't-sm t-c', sat ? 'k' : 'v', po));
  }
  if (opt.note && !nar) n.push(tx('note', bx.x + bx.w - 4, bx.y + bx.h - 10, opt.note, 't-sm t-e', null, seg(t, .6, 1)));
  if (opt.note && nar) n.push(tx('note', L.W / 2, bx.y + bx.h + 46, opt.note, 't-sm t-c', null, seg(t, .6, 1)));
  return {n, z};
}
function actRO(ai, z) {
  const a = ACT[ai];
  if (z == null) return '';
  const fz = a.f(z), dz = a.d(z);
  return `<span class="m">z</span> = <b>${P1(z)}</b> · <span class="m">${a.fs.replace('(z)', '')}</span> = <b>${P1(fz, 3)}</b> · 导数 = <b>${P1(dz, 4)}</b>` + (a.inZone(z) ? (a.id === 'relu' ? ' · <b>梯度恰好为 0</b>' : ' · <b>梯度≈0</b>（不到峰值 ' + F(a.dmax, 2) + ' 的 5%）') : (dz > 1 ? ' · 导数 <b>&gt; 1</b>' : ''));
}

/* ---------- matrix-scene geometry ---------- */
/* matmul A[TT×p] · B[p×q] = C[TT×q]: classic layout (A left of C, B above C) */
function mmGeom(L, p, q, extraTop = 0) {
  const nar = L.nar, RL = 34, gap = nar ? 14 : 22;
  if (!nar) {
    const cs = Math.min(46, (L.W - 2 * L.pad - RL - gap - 30) / (p + q), (L.H - 120 - gap - extraTop) / (p + TT));
    const tw = RL + (p + q) * cs + gap, ox = (L.W - tw) / 2 + RL, oy = Math.max(60 + extraTop, (L.H - (p + TT) * cs - gap) / 2 + 6);
    return {cs, A: {x: ox, y: oy + p * cs + gap}, B: {x: ox + p * cs + gap, y: oy}, C: {x: ox + p * cs + gap, y: oy + p * cs + gap}};
  }
  const cs = Math.min(36, (L.W - 2 * L.pad - RL - 6) / Math.max(q, p), (L.H - 250) / (TT + p + TT));
  const ox = (L.W - (RL + q * cs)) / 2 + RL, oy = 44;
  return {cs, A: {x: (L.W - p * cs) / 2 + RL / 2, y: oy}, B: {x: (L.W - q * cs) / 2 + RL / 2, y: oy + TT * cs + 46}, C: {x: ox, y: oy + (TT + p) * cs + 92}};
}
const dot3 = (row, M, j) => row.map((v, k) => `${P1(v)}·${P1(M[k][j])}`).join(' + ');
function revealMM(L, t, Am, Bm, Cm, names, kinds, keys) {
  const g = mmGeom(L, Am[0].length, Bm[0].length), cs = g.cs, nar = L.nar;
  const q = Bm[0].length, total = TT * q, rev = t >= 1 ? total : Math.floor(seg(t, .08, .92) * total);
  const id = Math.min(total - 1, rev), i = Math.floor(id / q), j = id % q, on = t < 1 && rev > 0;
  const dec = cs < 30 ? 1 : 2, num = cs >= 22;
  const n = [
    {t: 'mat', k: keys[0], x: g.A.x, y: g.A.y, data: Am, cs, kind: kinds[0], name: names[0], label: names[0], shape: nar ? '' : `[${TT}, ${Am[0].length}]`, lpos: nar ? 'top' : 'bottom', rl: TLAB, dec, num, boxes: [on ? {r: i, c: 0, h: 1, w: Am[0].length} : null]},
    {t: 'mat', k: keys[1], x: g.B.x, y: g.B.y, data: Bm, cs, kind: kinds[1], name: names[1], label: names[1], shape: nar ? '' : `[${Bm.length}, ${q}]`, cl: nar ? null : CLAB8.slice(0, q), dec, num, boxes: [on ? {r: 0, c: j, h: Bm.length, w: 1} : null]},
    {t: 'mat', k: keys[2], x: g.C.x, y: g.C.y, data: Cm, cs, kind: kinds[2], name: names[2], label: names[2], shape: nar ? '' : `[${TT}, ${q}]`, lpos: 'bottom', reveal: rev, rl: nar ? TLAB : null, dec, num, boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]}
  ];
  if (nar) {
    n.push(tx('x1', L.pad + 4, g.B.y + Bm.length * cs / 2 + 8, '×', 't-big'));
    n.push(tx('x2', L.pad + 4, g.C.y + TT * cs / 2 + 8, '=', 't-big'));
  }
  const nm = names[2].split(' ')[0];
  const ro = on ? `<span class="m">${nm}</span>[${i + 1},${j + 1}] = ${dot3(Am[i], Bm, j)} = <b>${P1(Cm[i][j], 3)}</b>`
    : (t >= 1 ? `<span class="m">${nm}</span> [4, 8] 算完：最大 <b>${P1(Math.max(...Cm.flat()), 2)}</b>，最小 <b>${P1(Math.min(...Cm.flat()), 2)}</b>；${Cm.flat().filter(v => v < 0).length} / 32 个是负数。` : '');
  return {n, ro, g};
}

/* ---------- SwiGLU architecture diagram (step 8) ---------- */
function archNodes(L, t, hi) {
  const n = [], nar = L.nar, e = k => seg(t, k * .12, k * .12 + .3);
  const P = nar ? {
    x: [L.W / 2, 60], gate: [L.W * .28, 190], up: [L.W * .72, 190], act: [L.W * .28, 300], mul: [L.W / 2, 400], down: [L.W / 2, 490], y: [L.W / 2, 590]
  } : {
    x: [L.pad + 44, L.H / 2], gate: [L.W * .30, L.H * .30], up: [L.W * .30, L.H * .70], act: [L.W * .48, L.H * .30], mul: [L.W * .62, L.H / 2], down: [L.W * .78, L.H / 2], y: [L.W - L.pad - 44, L.H / 2]
  };
  const bw = nar ? Math.min(150, L.W * .4) : Math.min(140, L.W * .13), bh = 54;
  const B = (k, key, label, sub, col, o, w = bw) => box(k, P[key][0] - w / 2, P[key][1] - bh / 2, w, bh, label, {sub, fill: col, tint: hi && hi.includes(key) ? .32 : .12, stroke: col, sw: hi && hi.includes(key) ? 2.6 : 1.5, o});
  n.push(B('ax', 'x', 'x', `[${TT}, ${DD}]`, 'x', e(0), nar ? 110 : 84));
  n.push(B('ag', 'gate', 'gate_proj', `[${DD}, ${DF}]`, 'q', e(1)));
  n.push(B('au', 'up', 'up_proj', `[${DD}, ${DF}]`, 'v', e(1)));
  n.push(B('aa', 'act', 'SiLU', 'g·σ(g)', 's', e(2), nar ? 120 : 100));
  n.push({t: 'box', k: 'am', x: P.mul[0] - 26, y: P.mul[1] - 26, w: 52, h: 52, rx: 26, label: '⊙', lcls: 't-big', fill: 'o', tint: hi && hi.includes('mul') ? .35 : .14, stroke: 'o', sw: 2, o: e(3)});
  n.push(B('ad', 'down', 'down_proj', `[${DF}, ${DD}]`, 'k', e(4)));
  n.push(B('ay', 'y', 'FFN(x)', `[${TT}, ${DD}]`, 'o', e(5), nar ? 110 : 84));
  const xr = (k, f, tt, o, c) => n.push(arw(k, f, o, c));
  if (!nar) {
    const xR = P.x[0] + 44;
    xr('e1', `M${xR} ${P.x[1] - 8}C${xR + 50} ${P.x[1] - 8},${P.gate[0] - bw / 2 - 60} ${P.gate[1]},${P.gate[0] - bw / 2 - 6} ${P.gate[1]}`, 0, e(1));
    xr('e2', `M${xR} ${P.x[1] + 8}C${xR + 50} ${P.x[1] + 8},${P.up[0] - bw / 2 - 60} ${P.up[1]},${P.up[0] - bw / 2 - 6} ${P.up[1]}`, 0, e(1));
    xr('e3', `M${P.gate[0] + bw / 2 + 4} ${P.gate[1]}H${P.act[0] - 56}`, 0, e(2));
    xr('e4', `M${P.act[0] + 52} ${P.act[1]}C${P.mul[0]} ${P.act[1]},${P.mul[0]} ${P.act[1]},${P.mul[0]} ${P.mul[1] - 32}`, 0, e(3));
    xr('e5', `M${P.up[0] + bw / 2 + 4} ${P.up[1]}C${P.mul[0]} ${P.up[1]},${P.mul[0]} ${P.up[1]},${P.mul[0]} ${P.mul[1] + 32}`, 0, e(3));
    xr('e6', `M${P.mul[0] + 30} ${P.mul[1]}H${P.down[0] - bw / 2 - 6}`, 0, e(4));
    xr('e7', `M${P.down[0] + bw / 2 + 4} ${P.mul[1]}H${P.y[0] - 48}`, 0, e(5));
    n.push(tx('lg', (P.gate[0] + P.act[0]) / 2 + 4, P.gate[1] - 36, 'g', 't-big sm t-c', 'q', e(2)));
    n.push(tx('lu', (P.up[0] + P.mul[0]) / 2 + 10, P.up[1] - 12, 'u（值，不过激活）', 't-sm t-c', 'v', e(3)));
    n.push(tx('lh', (P.mul[0] + 28 + P.down[0] - bw / 2) / 2, P.mul[1] - 10, 'h', 't-big sm t-c', 'o', e(4)));
    n.push(tx('lw', P.gate[0], P.gate[1] - 36, 'W_{gate}', 't-sm t-c', 'q', e(1)));
    n.push(tx('lw2', P.up[0], P.up[1] + 46, 'W_{up}', 't-sm t-c', 'v', e(1)));
    n.push(tx('lw3', P.down[0], P.down[1] + 46, 'W_{down}', 't-sm t-c', 'k', e(4)));
  } else {
    xr('e1', `M${P.x[0] - 20} ${P.x[1] + 30}C${P.x[0] - 20} ${P.x[1] + 70},${P.gate[0]} ${P.gate[1] - 70},${P.gate[0]} ${P.gate[1] - 33}`, 0, e(1));
    xr('e2', `M${P.x[0] + 20} ${P.x[1] + 30}C${P.x[0] + 20} ${P.x[1] + 70},${P.up[0]} ${P.up[1] - 70},${P.up[0]} ${P.up[1] - 33}`, 0, e(1));
    xr('e3', `M${P.gate[0]} ${P.gate[1] + 30}V${P.act[1] - 33}`, 0, e(2));
    xr('e4', `M${P.act[0]} ${P.act[1] + 30}C${P.act[0]} ${P.mul[1]},${P.act[0]} ${P.mul[1]},${P.mul[0] - 32} ${P.mul[1]}`, 0, e(3));
    xr('e5', `M${P.up[0]} ${P.up[1] + 30}C${P.up[0]} ${P.mul[1]},${P.up[0]} ${P.mul[1]},${P.mul[0] + 32} ${P.mul[1]}`, 0, e(3));
    xr('e6', `M${P.mul[0]} ${P.mul[1] + 30}V${P.down[1] - 33}`, 0, e(4));
    xr('e7', `M${P.down[0]} ${P.down[1] + 30}V${P.y[1] - 33}`, 0, e(5));
    n.push(tx('lu', P.up[0] + 8, P.mul[1] - 50, 'u：值', 't-sm t-c', 'v', e(3)));
    n.push(tx('lg', P.act[0] - 6, P.mul[1] - 50, 'SiLU(g)：门', 't-sm t-c', 's', e(3)));
  }
  return n;
}

const CODE_FFN = 'class SwiGLUFFN(nn.Module):          <span class="c"># 5.2 节</span>\n    def forward(self, x):              <span class="c"># x: [B, T, d]</span>\n        g = self.gate_proj(x)          <span class="c"># [B, T, d_ff]</span>\n        u = self.up_proj(x)            <span class="c"># [B, T, d_ff]</span>\n        h = F.silu(g) * u              <span class="c"># 门 ⊙ 值</span>\n        return self.down_proj(h)       <span class="c"># [B, T, d]</span>';
const hl = (code, ln) => code.split('\n').map((l, i) => i === ln ? '<b>' + l + '</b>' : l).join('\n');

/* ---------- steps ---------- */
const steps = [
{title: 'sigmoid：把任意实数压进 (0, 1)', dur: 2600, hold: 2400,
 body: '<p>一条坐标轴上先画 <b class="q">sigmoid</b>（实线）和它的导数（虚线）。曲线从左往右画出来，每个点都是 JS 里按公式真实算的。</p><p>导数 σ′ = σ(1 − σ) 的最大值只有 <b>0.25</b>，在 z = 0；|z| 一大，曲线贴住 0 或 1，导数迅速趋近 0。</p><p>红色区域是「导数不到峰值 5%」的<b>饱和区</b>，下一步让一个输入点走过它。</p>',
 f: 'σ(z) = 1 / (1 + e<sup>−z</sup>), &nbsp; σ′(z) = σ(z)(1 − σ(z)) ≤ 0.25',
 shapes: [['z', '标量（逐元素作用在任意形状的张量上）'], ['横轴', 'z ∈ [−6, 6]']],
 code: CODE_ACT.sig,
 draw(L, t) {
  const s = actScene(L, t, 0, {note: `饱和区：|z| > ${F(ACT[0].zones[1][0], 2)}`});
  return {nodes: s.n, ro: t >= 1 ? `σ′(0) = <b>0.25</b>，σ′(3) = <b>${F(ACT[0].d(3), 4)}</b>，σ′(6) = <b>${F(ACT[0].d(6), 4)}</b>：反向传播每经过一个 sigmoid，梯度至少要乘 0.25。` : ''};
 }},
{title: '输入点走过饱和区：梯度≈0', dur: 5200, hold: 1800,
 body: '<p>一个输入点 z 从 −5.6 走到 +5.6，再退回 4.5。下方实时显示 σ(z) 和 σ′(z)。</p><p>进入红色区域（|z| &gt; ' + F(ACT[0].zones[1][0], 2) + '）后，导数点（虚线上的点）变红：这里 <b>σ′ 不到 0.0125</b>（峰值的 5%），反向传播经过这个神经元时梯度几乎被乘成 0。</p><p>10 层 sigmoid 网络里，越靠近输入的层梯度越小，就是这个原因（notebook 2.2 节的实验）。</p>',
 f: '∂L/∂z = ∂L/∂a · σ′(z), &nbsp; σ′(4.5) ≈ ' + F(ACT[0].d(4.5), 4),
 shapes: [['饱和判据', '|f′(z)| < 5% · max|f′|'], ['sigmoid 饱和区', `|z| > ${F(ACT[0].zones[1][0], 2)}`]],
 code: CODE_ACT.sig,
 draw(L, t) { const s = actScene(L, t, 0, {sweep: true, sweepOnly: true}); return {nodes: s.n, ro: actRO(0, s.z)}; }},
{title: 'tanh：以 0 为中心，但一样会饱和', dur: 5600, hold: 1800,
 body: '<p><b class="v">tanh</b> = 2σ(2z) − 1：sigmoid 纵向拉到 (−1, 1)、横向压缩 2 倍。输出<b>以 0 为中心</b>，导数峰值是 <b>1</b>（sigmoid 的 4 倍）。</p><p>但它照样饱和，而且饱和得更早：|z| 超过约 2.2 就进入红区。灰色细线是上一步的 sigmoid。</p><p>点停在 z = −3：tanh′(−3) 只有约 0.01。</p>',
 f: 'tanh′(z) = 1 − tanh<sup>2</sup>(z) ≤ 1',
 shapes: [['tanh 饱和区', `|z| > ${F(ACT[1].zones[1][0], 2)}`], ['均值（z∼N(0,1)）', '0（sigmoid 是 0.5）']],
 code: CODE_ACT.tanh,
 draw(L, t) { const s = actScene(L, t, 1, {sweep: true, ghost: [0]}); return {nodes: s.n, ro: actRO(1, s.z)}; }},
{title: 'ReLU：正半轴不饱和，负半轴梯度恰好为 0', dur: 5600, hold: 1800,
 body: '<p><b class="k">ReLU</b> = max(0, z)。正半轴导数恒为 1，<b>永远不饱和</b>，梯度能一路传下去；计算只是一次比较。</p><p>代价在负半轴：导数恒为 <b>0</b>（整个负半轴都是红区）。如果一个神经元对所有输入的 z 都 ≤ 0，它的参数永远收不到梯度：<b>dead ReLU</b>（notebook 3.2 节）。</p>',
 f: 'ReLU′(z) = 1[z > 0]',
 shapes: [['PyTorch 在 z = 0', '导数取 0'], ['Leaky ReLU', '负半轴斜率 0.01（默认）']],
 code: CODE_ACT.relu,
 draw(L, t) { const s = actScene(L, t, 2, {sweep: true, ghost: [0, 1]}); return {nodes: s.n, ro: actRO(2, s.z)}; }},
{title: 'GELU：用正态 CDF 当「软门」', dur: 5600, hold: 1800,
 body: '<p><b class="s">GELU</b> = z·Φ(z)：按标准正态的累积概率决定「放行多少」。z 很大时 ≈ z（全放行），z 很负时 ≈ 0（全关），中间<b>平滑</b>过渡。</p><p>它<b>不单调</b>：负半轴有一个小凹坑，最小值约 <b>' + F(ACT[3].fmin, 3) + '</b>（z ≈ ' + F(ACT[3].zmin, 2) + '）。点停在 z = −1.5：这里导数是负的（约 ' + F(ACT[3].d(-1.5), 3) + '），但<b>不为 0</b>，神经元不容易「死」。只有 z 很负（左侧红区）时才饱和。</p>',
 f: 'GELU(z) = z Φ(z) ≈ 0.5z(1 + tanh[√(2/π)(z + 0.044715z<sup>3</sup>)])',
 shapes: [['最小值', `${F(ACT[3].fmin, 3)}（z = ${F(ACT[3].zmin, 2)}）`], ['用在', 'BERT、GPT-2（tanh 近似）']],
 code: CODE_ACT.gelu,
 draw(L, t) { const s = actScene(L, t, 3, {sweep: true, ghost: [2]}); return {nodes: s.n, ro: actRO(3, s.z)}; }},
{title: 'SiLU / Swish：z·σ(z)，导数可以超过 1', dur: 5600, hold: 2000,
 body: '<p><b class="o">SiLU</b> = z·σ(z)，也叫 Swish<sub>1</sub>。形状和 GELU（灰色细线）很像，但凹坑更深：最小值约 <b>' + F(ACT[4].fmin, 3) + '</b>（z ≈ ' + F(ACT[4].zmin, 2) + '）。</p><p>注意虚线：导数最大约 <b>' + F(ACT[4].dmax, 3) + '</b>（z ≈ ' + F(ACT[4].zdm, 2) + '，点停在这里），<b>超过 1</b>。sigmoid / tanh 只会衰减梯度，SiLU 在正半轴附近还会略微放大。</p><p>Llama、Qwen、MiniMind 的 FFN 用的就是它，但不是单独用，而是当 SwiGLU 的「门」。</p>',
 f: 'SiLU′(z) = σ(z)(1 + z(1 − σ(z)))',
 shapes: [['最小值', `${F(ACT[4].fmin, 3)}（z = ${F(ACT[4].zmin, 2)}）`], ['导数最大值', `${F(ACT[4].dmax, 3)}（z = ${F(ACT[4].zdm, 2)}）`]],
 code: CODE_ACT.silu,
 draw(L, t) { const s = actScene(L, t, 4, {sweep: true, ghost: [3]}); return {nodes: s.n, ro: actRO(4, s.z)}; }},
{title: '8 个 token 过 ReLU：负的全部变 0', dur: 4200, hold: 2600,
 body: '<p>同一个神经元在一句话 8 个 token 上的 pre-activation <b>z</b>（固定种子随机生成）。</p><p>过 <b class="k">ReLU</b>：负的全部变成 0，而且这些位置的导数也是 <b>0</b>（红框）：这 ' + NDEAD8 + ' 个 token 对这个神经元的参数没有任何梯度。如果对<b>所有</b> token 都这样，它就是 dead ReLU。</p><p>换成 <b class="o">SiLU</b>：负值被压成小的负数，导数虽小但<b>不为 0</b>，还能学。</p>',
 f: 'ReLU′(z) = 1[z &gt; 0] &nbsp; vs &nbsp; SiLU′(z) = σ(z)(1 + z(1 − σ(z)))',
 shapes: [['z', '[8]：一个神经元 × 8 个 token'], ['红框', `ReLU′ = 0 的 ${NDEAD8} 个位置`]],
 code: '<span class="c"># 3.2 节：死亡比例 = 对所有样本都 z ≤ 0 的神经元占比</span>\ndead = (z &lt;= 0).all(dim=0).float().mean()\nr, dr = F.relu(z), (z &gt; 0).float()\ns, ds = F.silu(z), silu_grad(z)',
 draw(L, t) {
  const nar = L.nar, RL = nar ? 76 : 120;
  const cs = Math.min(54, (L.W - 2 * L.pad - RL - 10) / 8);
  const ox = (L.W - (RL + 8 * cs)) / 2 + RL;
  const rows = [['z（输入）', [Z8], 'x'], ['ReLU(z)', [R8], 'o'], ['ReLU′(z)', [RD8], 'v'], ['SiLU(z)', [S8], 'o'], ['SiLU′(z)', [SD8], 'v']];
  const gap = nar ? 22 : 16, sepg = nar ? 34 : 30, top = nar ? 70 : 64;
  const n = [], ys = [];
  rows.forEach((r, k) => ys.push(top + k * (cs + gap) + (k >= 3 ? sepg : 0)));
  rows.forEach((r, k) => {
    const o = k === 0 ? 1 : seg(t, .12 + (k - 1) * .18, .3 + (k - 1) * .18);
    n.push({t: 'mat', k: 'r' + k, x: ox, y: ys[k], data: r[1], cs, kind: r[2], name: r[0], rl: [r[0]], cl: k === 0 ? TOK8 : null, dec: 2, num: true, vmax: k === 0 ? 2.5 : (r[2] === 'v' ? 1.1 : 2.5), op: () => o, rlop: () => o});
  });
  Z8.forEach((z, j) => { if (z <= 0) { const o = seg(t, .32, .5); [1, 2].forEach(k => n.push(ring('dk' + k + j, ox + j * cs + 1, ys[k] + 1, cs - 2, cs - 2, o, 'k', 2.4))); } });
  n.push(line('sep', `M${L.pad + 4} ${(ys[2] + cs + ys[3]) / 2}H${L.W - L.pad - 4}`, 'line', 1, seg(t, .5, .7), true));
  n.push(tx('lab1', L.W / 2, ys[2] + cs + 22, `ReLU：${NDEAD8} 个 token 的梯度恰好为 0`, 't-sm t-c', 'k', seg(t, .4, .6)));
  const nz = SD8.filter((v, j) => Z8[j] <= 0);
  n.push(tx('lab2', L.W / 2, ys[4] + cs + 24, `SiLU：同样这些位置导数在 ${F(Math.min(...nz), 3)} 到 ${F(Math.max(...nz), 3)} 之间，仍有梯度`, 't-sm t-c', 'v', seg(t, .8, 1)));
  return {nodes: n, ro: t >= 1 ? `z = [${Z8.map(v => P1(v)).join(', ')}]：ReLU 后 <b>${NDEAD8}</b> 个变 0（梯度也是 0）；SiLU 后最负的输出是 <b>${P1(Math.min(...S8), 3)}</b>。` : ''};
 }},
{title: 'SwiGLU FFN 的结构：一路当门，一路当值', dur: 3600, hold: 2600,
 body: '<p>现在把 SiLU 放进 FFN。<b>SwiGLU</b> 让输入 x 同时走两条线性路：<b class="q">gate_proj</b> 的结果 g 过 SiLU 当<b>门</b>，<b class="v">up_proj</b> 的结果 u 不过激活当<b>值</b>，两者逐元素相乘，再由 <b class="k">down_proj</b> 投影回 d。</p><p>所以它有 <b>3 个矩阵</b>。接下来用一个真实的小例子走一遍：4 个 token，d = 3，d<sub>ff</sub> = 8（= 8/3·d）。</p>',
 f: 'FFN(x) = ( SiLU(x W<sub>gate</sub>) ⊙ x W<sub>up</sub> ) W<sub>down</sub>',
 shapes: [['x', `[${TT}, ${DD}]`], ['W<sub>gate</sub>, W<sub>up</sub>', `[${DD}, ${DF}]`], ['W<sub>down</sub>', `[${DF}, ${DD}]`]],
 code: CODE_FFN,
 draw(L, t) { return {nodes: archNodes(L, t), ro: t >= 1 ? 'MiniMind <span class="m">mm_lite.py</span> 里就一行：<b>down_proj(act_fn(gate_proj(x)) * up_proj(x))</b>，act_fn = SiLU。' : ''}; }},
{title: '门控分支：G = X · W_gate', dur: 7000, hold: 1600,
 body: '<p>4 个 token 叠成 <b>X</b> [4, 3]，乘 <b class="q">W<sub>gate</sub></b> [3, 8]，得到门控分支的 pre-activation <b>G</b> [4, 8]。</p><p>每个格子 G[i, j] 是第 i 个 token 和 W<sub>gate</sub> 第 j 列的点积（黑框 = 正在算的行和列）。8 个通道 = d<sub>ff</sub> 个「门」。</p>',
 f: 'G = X W<sub>gate</sub>, &nbsp; G<sub>ij</sub> = Σ<sub>k</sub> X<sub>ik</sub> W<sub>gate,kj</sub>',
 shapes: [['X', `[${TT}, ${DD}]`], ['W<sub>gate</sub>', `[${DD}, ${DF}]`], ['G', `[${TT}, ${DF}]`]],
 code: hl(CODE_FFN, 2),
 draw(L, t) { const r = revealMM(L, t, X, WG, G, ['X', 'W_{gate}', 'G = X W_{gate}'], ['x', 'q', 'q'], ['X', 'WG', 'G']); return {nodes: r.n, ro: r.ro}; }},
{title: '值分支：U = X · W_up', dur: 7000, hold: 1600,
 body: '<p>同一个 <b>X</b> 再乘另一个矩阵 <b class="v">W<sub>up</sub></b> [3, 8]，得到值分支 <b>U</b> [4, 8]。这一路<b>不过激活函数</b>。</p><p>两路是独立的参数：工程上常把 W<sub>gate</sub> 和 W<sub>up</sub> 拼成一个 [3, 16] 的大矩阵，一次矩阵乘再切开（notebook 5.2 节验证过二者相等）。</p>',
 f: 'U = X W<sub>up</sub>',
 shapes: [['W<sub>up</sub>', `[${DD}, ${DF}]`], ['U', `[${TT}, ${DF}]`], ['融合写法', 'x @ [W_g | W_u] → chunk(2)']],
 code: hl(CODE_FFN, 3),
 draw(L, t) { const r = revealMM(L, t, X, WU, U, ['X', 'W_{up}', 'U = X W_{up}'], ['x', 'v', 'v'], ['X', 'WU', 'U']); return {nodes: r.n, ro: r.ro}; }},
{title: 'G 过 SiLU：哪些门关上了', dur: 4200, hold: 2600,
 body: '<p>门控分支逐元素过 <b class="o">SiLU</b>：S = SiLU(G)。正的 g 基本原样通过，负的 g 被压到 (−0.28, 0)。</p><p>红框标出 |SiLU(g)| &lt; ' + CLOSE + ' 的格子：这些门<b>基本关闭</b>，不管值分支 u 有多大，乘出来都很小。这里 ' + TT * DF + ' 个门里有 <b>' + NCLOSED + '</b> 个关着：负的 g 经过 SiLU 后绝对值不超过 0.278，所以大多数负的 g 都等于「关门」。</p><p>和 ReLU 不同：关着的门导数也不为 0，还能学会重新打开。</p>',
 f: 'S = SiLU(G) = G ⊙ σ(G)',
 shapes: [['G, S', `[${TT}, ${DF}]`], ['关闭判据', `|SiLU(g)| < ${CLOSE}`]],
 code: hl(CODE_FFN, 4),
 draw(L, t) {
  const nar = L.nar, RL = 34, n = [];
  const cs = nar ? Math.min(36, (L.W - 2 * L.pad - RL - 6) / DF) : Math.min(46, (L.W - 2 * L.pad - RL - 60) / (2 * DF));
  let A, B;
  if (!nar) { const tw = RL + 2 * DF * cs + 60, ox = (L.W - tw) / 2 + RL, oy = (L.H - TT * cs) / 2 - 10; A = {x: ox, y: oy}; B = {x: ox + DF * cs + 60, y: oy}; }
  else { const ox = (L.W - (RL + DF * cs)) / 2 + RL; A = {x: ox, y: 70}; B = {x: ox, y: 70 + TT * cs + 110}; }
  const rev = t >= 1 ? TT * DF : Math.floor(seg(t, .1, .7) * TT * DF);
  const dec = cs < 30 ? 1 : 2;
  n.push({t: 'mat', k: 'G', x: A.x, y: A.y, data: G, cs, kind: 'q', name: 'G', label: 'G（门控 pre-activation）', lpos: 'top', rl: TLAB, cl: nar ? null : CLAB8, dec, num: true});
  n.push({t: 'mat', k: 'S', x: B.x, y: B.y, data: S, cs, kind: 'o', name: 'SiLU(G)', label: 'S = SiLU(G)（门）', lpos: nar ? 'top' : 'top', rl: TLAB, cl: nar ? null : CLAB8, dec, num: true, reveal: rev});
  if (!nar) n.push(arw('ga', `M${A.x + DF * cs + 8} ${A.y + TT * cs / 2}H${B.x - RL - 6}`, 1));
  else n.push(arw('ga', `M${L.W / 2} ${A.y + TT * cs + 12}V${B.y - 40}`, 1));
  n.push(tx('gl', !nar ? (A.x + DF * cs + B.x - RL) / 2 : L.W / 2 + 34, !nar ? A.y + TT * cs / 2 - 10 : A.y + TT * cs + 44, 'SiLU', 't-sm t-c', 'o'));
  const ro_ = seg(t, .7, .9);
  for (let i = 0; i < TT; i++) for (let j = 0; j < DF; j++) if (CLOSED[i][j]) n.push(ring('cl' + i + '_' + j, B.x + j * cs + 1, B.y + i * cs + 1, cs - 2, cs - 2, ro_, 'k', 2.4));
  n.push(tx('cn', L.W / 2, (nar ? B.y + TT * cs + 40 : B.y + TT * cs + 44), `红框：${NCLOSED} / ${TT * DF} 个门基本关闭（|SiLU(g)| < ${CLOSE}）`, 't-sm t-c', 'k', ro_));
  const ex = EX;
  return {nodes: n, ro: t >= 1 ? `例：G[${ex[0] + 1},${ex[1] + 1}] = <b>${P1(G[ex[0]][ex[1]], 3)}</b> → SiLU = <b>${P1(S[ex[0]][ex[1]], 3)}</b>，这个门几乎关着。` : ''};
 }},
{title: '门 ⊙ 值：H = SiLU(G) ⊙ U', dur: 4600, hold: 2800,
 body: '<p>门 <b>S</b> 和值 <b>U</b> 逐元素相乘，得到 <b>H</b> [4, 8]，也就是 down_proj 的输入。</p><p>红框里的门关着：即使 U 在那里是个大数，H 也接近 0（看下面的例子）。门开着的地方，H ≈ g·u，是<b>两个线性函数的乘积</b>：这就是门控能表示二次交互的原因（notebook 5.5 节的实验）。</p>',
 f: 'H = SiLU(G) ⊙ U, &nbsp; H<sub>ij</sub> = SiLU(G<sub>ij</sub>) · U<sub>ij</sub>',
 shapes: [['S, U, H', `[${TT}, ${DF}]`], ['H', '= down_proj 的输入']],
 code: hl(CODE_FFN, 4),
 draw(L, t) {
  const nar = L.nar, RL = 34, n = [];
  let cs, P;
  if (!nar) {
    cs = Math.min(44, (L.W - 2 * L.pad - 2 * RL - 50) / (2 * DF), (L.H - 170) / (2 * TT));
    const tw = 2 * (RL + DF * cs) + 50, ox = (L.W - tw) / 2 + RL, oy = 64;
    P = {S: {x: ox, y: oy}, U: {x: ox + DF * cs + 50 + RL, y: oy}, H: {x: (L.W - DF * cs) / 2 + RL / 2, y: oy + TT * cs + 76}};
  } else {
    cs = Math.min(36, (L.W - 2 * L.pad - RL - 6) / DF, (L.H - 260) / (3 * TT));
    const ox = (L.W - (RL + DF * cs)) / 2 + RL;
    P = {S: {x: ox, y: 60}, U: {x: ox, y: 60 + TT * cs + 58}, H: {x: ox, y: 60 + 2 * (TT * cs + 58)}};
  }
  const dec = cs < 30 ? 1 : 2, rev = t >= 1 ? TT * DF : Math.floor(seg(t, .15, .8) * TT * DF);
  n.push({t: 'mat', k: 'S', x: P.S.x, y: P.S.y, data: S, cs, kind: 'o', name: 'S', label: 'S = SiLU(G)', rl: TLAB, dec, num: true});
  n.push({t: 'mat', k: 'U', x: P.U.x, y: P.U.y, data: U, cs, kind: 'v', name: 'U', label: 'U', rl: TLAB, dec, num: true});
  n.push({t: 'mat', k: 'H', x: P.H.x, y: P.H.y, data: Hm, cs, kind: 'o', name: 'H', label: 'H = S ⊙ U', lpos: 'bottom', rl: TLAB, dec, num: true, reveal: rev});
  if (!nar) n.push(tx('mul', P.S.x + DF * cs + 25 + RL / 2, P.S.y + TT * cs / 2 + 8, '⊙', 't-big t-c'));
  else n.push(tx('mul', L.pad + 2, P.U.y + TT * cs / 2 + 8, '⊙', 't-big'));
  const ro_ = seg(t, .05, .2);
  for (let i = 0; i < TT; i++) for (let j = 0; j < DF; j++) if (CLOSED[i][j]) {
    n.push(ring('cs' + i + '_' + j, P.S.x + j * cs + 1, P.S.y + i * cs + 1, cs - 2, cs - 2, ro_, 'k', 2.2));
    n.push(ring('ch' + i + '_' + j, P.H.x + j * cs + 1, P.H.y + i * cs + 1, cs - 2, cs - 2, (i * DF + j) < rev ? 1 : 0, 'k', 2.2));
  }
  const [ei, ej] = EX;
  n.push(ring('exU', P.U.x + ej * cs - 1, P.U.y + ei * cs - 1, cs + 2, cs + 2, seg(t, .82, .95), 'accent', 3));
  n.push(ring('exH', P.H.x + ej * cs - 1, P.H.y + ei * cs - 1, cs + 2, cs + 2, seg(t, .82, .95), 'accent', 3));
  const [oi, oj] = EXO;
  return {nodes: n, ro: t >= 1 ? `门关着：S[${ei + 1},${ej + 1}] = <b>${P1(S[ei][ej], 3)}</b>，U = <b>${P1(U[ei][ej], 2)}</b>（蓝框），乘积只有 <b>${P1(Hm[ei][ej], 3)}</b>。门开着：S[${oi + 1},${oj + 1}] = ${P1(S[oi][oj], 2)}，U = ${P1(U[oi][oj], 2)}，H = <b>${P1(Hm[oi][oj], 2)}</b>。` : ''};
 }},
{title: '投影回 d：FFN(x) = H · W_down', dur: 6000, hold: 2000,
 body: '<p>最后 <b>H</b> [4, 8] 乘 <b class="k">W<sub>down</sub></b> [8, 3]，回到隐藏维 d = 3，得到 FFN 的输出 [4, 3]，再加回残差流（MiniMind 里是 h = h + FFN(RMSNorm(h))）。</p><p>每个输出格是 8 个通道的加权和：关着的门对应的通道几乎不贡献。这就是「每个 token 自己决定用哪些通道」。</p>',
 f: 'FFN(x) = H W<sub>down</sub>',
 shapes: [['H', `[${TT}, ${DF}]`], ['W<sub>down</sub>', `[${DF}, ${DD}]`], ['输出', `[${TT}, ${DD}]`]],
 code: hl(CODE_FFN, 5),
 draw(L, t) {
  const nar = L.nar, n = [], RL = 34;
  const total = TT * DD, rev = t >= 1 ? total : Math.floor(seg(t, .08, .9) * total);
  const id = Math.min(total - 1, rev), i = Math.floor(id / DD), j = id % DD, on = t < 1 && rev > 0;
  let cs, A, B, C, cs2;
  if (!nar) {
    cs = Math.min(42, (L.W - 2 * L.pad - RL - 90) / (DF + 2 * DD), (L.H - 130) / DF);
    const tw = RL + (DF + 2 * DD) * cs + 90, ox = (L.W - tw) / 2 + RL, oy = (L.H - DF * cs) / 2;
    A = {x: ox, y: oy + (DF - TT) * cs / 2}; B = {x: ox + DF * cs + 45, y: oy}; C = {x: ox + (DF + DD) * cs + 90, y: oy + (DF - TT) * cs / 2}; cs2 = cs;
  } else {
    cs = Math.min(36, (L.W - 2 * L.pad - RL - 6) / DF, (L.H - 200) / (2 * TT + DF)); cs2 = cs;
    A = {x: (L.W - (RL + DF * cs)) / 2 + RL, y: 50}; B = {x: (L.W - DD * cs2) / 2, y: 50 + TT * cs + 44}; C = {x: (L.W - DD * cs) / 2 + RL / 2, y: B.y + DF * cs2 + 44};
  }
  const dec = cs < 30 ? 1 : 2;
  n.push({t: 'mat', k: 'H', x: A.x, y: A.y, data: Hm, cs, kind: 'o', name: 'H', label: 'H', rl: TLAB, dec, num: true, boxes: [on ? {r: i, c: 0, h: 1, w: DF} : null]});
  n.push({t: 'mat', k: 'WD', x: B.x, y: B.y, data: WD, cs: cs2, kind: 'k', name: 'W_down', label: nar ? '' : 'W_{down}', lpos: 'top', dec: cs2 < 30 ? 1 : 2, num: true, boxes: [on ? {r: 0, c: j, h: DF, w: 1} : null]});
  n.push({t: 'mat', k: 'Y', x: C.x, y: C.y, data: Y, cs, kind: 'o', name: 'FFN(x)', label: 'FFN(x)', lpos: 'bottom', rl: nar ? TLAB : null, reveal: rev, dec, num: true, boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]});
  if (!nar) { n.push(tx('m1', A.x + DF * cs + 22, A.y + TT * cs / 2 + 8, '×', 't-big t-c')); n.push(tx('m2', B.x + DD * cs + 22, A.y + TT * cs / 2 + 8, '=', 't-big t-c')); }
  else { n.push(tx('m1', L.pad + 4, B.y + DF * cs2 / 2 + 8, '×', 't-big')); n.push(tx('m1b', B.x + DD * cs2 + 14, B.y + DF * cs2 / 2 + 5, 'W_{down} [8, 3]', 't-mid')); n.push(tx('m2', L.pad + 4, C.y + TT * cs / 2 + 8, '=', 't-big')); }
  const ro = on ? `FFN(x)[${i + 1},${j + 1}] = Σ<sub>k</sub> H[${i + 1},k]·W<sub>down</sub>[k,${j + 1}]（8 项）= <b>${P1(Y[i][j], 3)}</b>` : (t >= 1 ? `输出 [4, 3]：每一行是一个 token 的 FFN 输出，会被加回残差流。` : '');
  return {nodes: n, ro};
 }},
{title: '参数账：3 个矩阵 × 8/3·d = 2 个矩阵 × 4d', dur: 4200, hold: 3200,
 body: '<p>原版 FFN 两个矩阵、d<sub>ff</sub> = 4d：参数 <b>8d²</b>。SwiGLU 三个矩阵，如果还用 4d 就是 <b>12d²</b>（红柱，多 50%）。把 d<sub>ff</sub> 缩到 <b>8/3·d</b>，3·d·(8/3)d = 8d²，又和原版一样（蓝柱）。</p><p>真实模型还会对齐：Llama-7B 的 (2/3)·4·4096 = 10922.7 → 11008（256 的倍数）；MiniMind 取 ⌈πd/64⌉·64 = 2432，比 8d² 多约 19%。</p>',
 f: '3 · d · d<sub>ff</sub> = 8d<sup>2</sup> &nbsp;⟹&nbsp; d<sub>ff</sub> = (8/3) d',
 shapes: [['原版 FFN', '2 · d · 4d = 8d²'], ['SwiGLU @ 4d', '3 · d · 4d = 12d²'], ['SwiGLU @ 实际 d<sub>ff</sub>', '3 · d · d<sub>ff</sub>']],
 code: '<span class="c"># 5.4 节</span>\np_ffn    = 2 * d * (4 * d)        <span class="c"># 8d²</span>\np_swiglu = 3 * d * d_ff           <span class="c"># d_ff = 8/3·d 时也是 8d²</span>\n<span class="c"># Llama-7B: 3·4096·11008 = 135,266,304 ≈ 8·4096²</span>',
 draw(L, t) {
  const nar = L.nar, n = [];
  const bx = nar ? {x: L.pad + 8, y: 110, w: L.W - 2 * L.pad - 16, h: L.H - 270} : {x: L.pad + 40, y: 80, w: L.W - 2 * L.pad - 80, h: L.H - 190};
  const base = bx.y + bx.h, vmax = 1.6, Yb = v => base - v / vmax * bx.h;
  n.push(line('base', `M${bx.x - 4} ${base}H${bx.x + bx.w + 4}`, 'line', 1.2));
  n.push(line('ref', `M${bx.x} ${Yb(1)}H${bx.x + bx.w}`, 'k', 1.2, seg(t, .1, .3), true));

  const gw = bx.w / PARAM.length, bw = Math.min(54, gw / 4.2);
  const kinds = [['原版 4d', 'x', p => 2 * p.d * 4 * p.d], ['SwiGLU@4d', 'k', p => 3 * p.d * 4 * p.d], ['SwiGLU 实际', 'q', p => 3 * p.d * p.dff]];
  PARAM.forEach((p, gi) => {
    const cx = bx.x + (gi + .5) * gw, ref = 8 * p.d * p.d;
    kinds.forEach((kd, ki) => {
      const v = kd[2](p) / ref, gr = ease(seg(t, .15 + gi * .2 + ki * .05, .45 + gi * .2 + ki * .05));
      const x = cx + (ki - 1) * (bw + 6) - bw / 2, h = v * gr / vmax * bx.h;
      n.push(fp('b' + gi + ki, rp(x, base - h, bw, Math.max(h, .5), 3), kd[1], ki === 0 ? .55 : .9));
      if (!nar || ki > 0) n.push(tx('bv' + gi + ki, x + bw / 2, base - h - 8, nar ? F(v, 2) + '×' : nfmt(kd[2](p)), 't-sm t-c', null, seg(t, .4 + gi * .2, .55 + gi * .2)));
    });
    if (!nar) {
      n.push(tx('gl' + gi, cx, base + 20, p.name, 't-mid t-c'));
      n.push(tx('gs' + gi, cx, base + 40, `d_ff = ${p.dff}（${F(p.dff / p.d, 2)}d）`, 't-sm t-c'));
    } else {
      n.push(tx('gl' + gi, cx, base + 20, p.name.split(' d')[0], 't-mid t-c'));
      n.push(tx('gs' + gi, cx, base + 38, 'd' + p.name.split(' d')[1], 't-sm t-c'));
      n.push(tx('gs2' + gi, cx, base + 56, `d_ff = ${p.dff}`, 't-sm t-c'));
    }
  });
  const lx = nar ? bx.x : bx.x + 4, ly = nar ? 30 : 34;
  const xx3 = nar ? lx : lx + 3 * 150, yy3 = nar ? ly + 44 : ly;
  n.push(line('lgr', `M${xx3} ${yy3 - 3}h22`, 'k', 1.4, 1, true));
  n.push(tx('lgrt', xx3 + 28, yy3 + 2, '8d²（= 原版 4d FFN 的参数量）', 't-sm'));
  kinds.forEach((kd, ki) => {
    const xx = nar ? lx + (ki % 2) * (bx.w / 2) : lx + ki * 150, yy = nar ? ly + Math.floor(ki / 2) * 22 : ly;
    n.push(fp('lg' + ki, rp(xx, yy - 10, 14, 14, 3), kd[1], ki === 0 ? .55 : .9));
    n.push(tx('lgt' + ki, xx + 20, yy + 2, kd[0], 't-sm'));
  });
  return {nodes: n, ro: t >= 1 ? `玩具：72 / 108 / 72；MiniMind 768：4.72M / 7.08M / <b>5.60M</b>（1.19×）；Llama-7B：134.2M / 201.3M / <b>135.3M</b>（1.008×）。每层 FFN 参数。` : ''};
 }}
];

const P = VZ.player({steps, layout, state: {}});
