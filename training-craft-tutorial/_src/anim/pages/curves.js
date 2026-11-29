/* ---------- a real tiny language model, trained in the browser ---------- */
/* bigram LM over V = 24 tokens: h = E[x] (d = 16) → dropout → z = h·U → softmax; Adam / SGD, clip, cosine lr (MiniMind get_lr) */
const V = 24, D = 16, LNV = Math.log(V);
const mkChain = seed => {                  /* a random ground-truth bigram chain P[i][j] */
  const r = RNG(seed), P = [];
  for (let i = 0; i < V; i++) {
    const z = Array.from({length: V}, () => gauss(r) * 2.2), m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    P.push(e.map(v => v / s));
  }
  return P;
};
const CHAIN = mkChain(11), CHAIN_B = mkChain(12);  /* CHAIN_B = a second "data source" for the sawtooth step */
function sampleChain(n, seed, P = CHAIN) {
  const r = RNG(seed), xs = [], ys = []; let x = Math.floor(r() * V);
  for (let k = 0; k < n; k++) {
    let u = r(), y = 0; const p = P[x];
    while (y < V - 1 && u > p[y]) { u -= p[y]; y++; }
    xs.push(x); ys.push(y); x = y;
  }
  return {xs, ys};
}
const TRAIN = sampleChain(4000, 21), VALD = sampleChain(600, 99);
/* entropy floor: H(next | prev) under the empirical prev-token frequency of the val set */
const H_FLOOR = (() => { let h = 0; VALD.xs.forEach(x => CHAIN[x].forEach(p => { if (p > 0) h -= p * Math.log(p); })); return h / VALD.xs.length; })();
/* the dirty batch: 16 copies of the rarest transition in the chain */
const BAD = (() => { let b = [0, 0, 1]; for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) if (CHAIN[i][j] < b[2]) b = [i, j, CHAIN[i][j]]; return b; })();
const getLr = (s, S, lr, wr = 0) => { const w = wr > 0 ? Math.max(1, Math.floor(wr * S)) : 0; if (w > 0 && s <= w) return lr * s / w; return lr * (0.1 + 0.45 * (1 + Math.cos(Math.PI * (s - w) / Math.max(1, S - w)))); };
function run(o) {
  const c = Object.assign({steps: 200, lr: 0.05, val: VALD, bs: 16, clip: 1.0, opt: 'adam', drop: 0, shuffle: true, data: TRAIN, ev: 5, seed: 3, sched: 'cos'}, o);
  const r = RNG(c.seed);
  const E = randM(r, V, D, 1.0, 6), U = randM(r, D, V, 0.05, 6);
  const mE = E.map(a => a.map(() => 0)), vE = E.map(a => a.map(() => 0)), mU = U.map(a => a.map(() => 0)), vU = U.map(a => a.map(() => 0));
  const N = c.data.xs.length; let order = [], t = 0;
  const H = {loss: [], ema: [], val: [], lr: [], gn: [], nan: null};
  let m = 0;
  const fwd = (x, y, mask) => {
    const h = E[x].map((v, k) => mask ? v * mask[k] : v), z = new Array(V);
    let mx = -Infinity;
    for (let j = 0; j < V; j++) { let s = 0; for (let k = 0; k < D; k++) s += h[k] * U[k][j]; z[j] = s; if (s > mx) mx = s; }
    let se = 0; for (let j = 0; j < V; j++) se += Math.exp(z[j] - mx);
    const lse = mx + Math.log(se);
    return {h, z, lse, loss: lse - z[y]};
  };
  const evalVal = () => { const Q = c.val; let s = 0; for (let i = 0; i < Q.xs.length; i++) s += fwd(Q.xs[i], Q.ys[i]).loss; return s / Q.xs.length; };
  H.val.push([0, evalVal()]);
  for (let step = 1; step <= c.steps; step++) {
    let bx = [], by = [];
    if (c.inject && c.inject[step]) { for (let b = 0; b < c.bs; b++) { bx.push(BAD[0]); by.push(BAD[1]); } }
    else for (let b = 0; b < c.bs; b++) {
      if (!order.length) { order = Array.from({length: N}, (_, i) => i); if (c.shuffle) for (let i = N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } }
      const i = order.shift(); bx.push(c.data.xs[i]); by.push(c.leak ? c.data.xs[i] : c.data.ys[i]);
    }
    const gE = E.map(a => a.map(() => 0)), gU = U.map(a => a.map(() => 0));
    let L = 0;
    for (let b = 0; b < c.bs; b++) {
      const mask = c.drop ? Array.from({length: D}, () => r() < c.drop ? 0 : 1 / (1 - c.drop)) : null;
      const f = fwd(bx[b], by[b], mask); L += f.loss / c.bs;
      const dz = f.z.map((v, j) => (Math.exp(v - f.lse) - (j === by[b] ? 1 : 0)) / c.bs);
      for (let k = 0; k < D; k++) { let dh = 0; for (let j = 0; j < V; j++) { gU[k][j] += f.h[k] * dz[j]; dh += U[k][j] * dz[j]; } gE[bx[b]][k] += dh * (mask ? mask[k] : 1); }
    }
    let gn = 0; gE.forEach(a => a.forEach(v => gn += v * v)); gU.forEach(a => a.forEach(v => gn += v * v)); gn = Math.sqrt(gn);
    const sc = c.clip && gn > c.clip ? c.clip / gn : 1;
    let lr = c.sched === 'const' ? c.lr : getLr(step, c.steps, c.lr, c.warm || 0);
    if (c.lrMult) lr *= c.lrMult(step);
    if (!c.noStep) {                       /* noStep = zero_grad between backward and step */
      t++;
      const upd = (W, G, M, S) => { for (let i = 0; i < W.length; i++) for (let j = 0; j < W[0].length; j++) {
        const g = G[i][j] * sc;
        if (c.opt === 'sgd') { W[i][j] -= lr * g; continue; }
        M[i][j] = 0.9 * M[i][j] + 0.1 * g; S[i][j] = 0.999 * S[i][j] + 0.001 * g * g;
        W[i][j] -= lr * (M[i][j] / (1 - Math.pow(0.9, t))) / (Math.sqrt(S[i][j] / (1 - Math.pow(0.999, t))) + 1e-8);
      } };
      upd(E, gE, mE, vE); upd(U, gU, mU, vU);
    }
    if (!Number.isFinite(L) && H.nan == null) H.nan = step;
    H.loss.push(L); H.lr.push(lr); H.gn.push(gn);
    if (Number.isFinite(L)) { m = 0.9 * m + 0.1 * L; H.ema.push(m / (1 - Math.pow(0.9, step))); } else H.ema.push(NaN);
    if (step % c.ev === 0) H.val.push([step, evalVal()]);
  }
  H.cfg = c; return H;
}

/* ---------- the 10 runs (each one a real training run of the model above) ---------- */
const cat = (p, q) => ({xs: p.xs.concat(q.xs), ys: p.ys.concat(q.ys)});
const SRC_A = sampleChain(320, 31), SRC_B = sampleChain(320, 32, CHAIN_B), VAL_AB = cat(sampleChain(300, 41), sampleChain(300, 42, CHAIN_B));
const RUN = {
  normal: run({}),
  small: run({lr: 2e-3}),
  nan: run({opt: 'sgd', lr: 3e4, clip: 0, steps: 60, ev: 2}),
  osc: run({bs: 4, lr: 0.05, sched: 'const'}),
  spike: run({inject: {100: 1, 101: 1}}),
  spikelr: run({clip: 0, lrMult: s => (s >= 100 && s < 103 ? 30 : 1)}),
  over: run({data: {xs: TRAIN.xs.slice(0, 120), ys: TRAIN.ys.slice(0, 120)}, steps: 300, bs: 8}),
  drop: run({drop: 0.5}),
  saw: run({data: cat(SRC_A, SRC_B), val: VAL_AB, shuffle: false, steps: 160, lr: 0.1, sched: 'const'}),
  leak: run({leak: true}),
  stuck: run({noStep: true})
};
const argminV = h => h.val.reduce((b, v) => (v[1] < b[1] ? v : b), [0, 1e9]);
const lastV = h => h.val[h.val.length - 1][1];
const lastE = h => h.ema[h.ema.length - 1];
const meanA = a => a.reduce((x, y) => x + y, 0) / a.length;

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640, pad = nar ? 12 : 24;
  if (nar) {
    const pw = W - 58;
    return {W, H: 820, nar, pad, lp: {x: 46, y: 58, w: pw, h: 236}, gp: {x: 46, y: 336, w: pw, h: 52}, rp: {x: 46, y: 428, w: pw, h: 40},
      card: {x: pad, y: 504, w: W - 2 * pad, h: 290}, leg: {x: 46, y: 22}};
  }
  const pw = Math.round(W * 0.6) - 62;
  return {W, H: 580, nar, pad, lp: {x: 62, y: 58, w: pw, h: 272}, gp: {x: 62, y: 376, w: pw, h: 62}, rp: {x: 62, y: 482, w: pw, h: 50},
    card: {x: 62 + pw + 44, y: 40, w: W - (62 + pw + 44) - 14, h: 300}, leg: {x: 62, y: 20}};
}

/* ---------- builders ---------- */
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d: d || 'M0 0', cls: 'pth', stroke: c, sw, o, dash});
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
function axes(k, bx, xr, yr, o = {}) {
  const X = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = v => bx.y + bx.h - (Math.min(yr[1], Math.max(yr[0], v)) - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 4.5, o.yf ? o.yf(v) : F(v, 0), 't-sm t-e'));
  });
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${bx.y + bx.h}v5`, cls: 'arr'});
    if (o.xlab !== false) n.push(tx(k + 'xl' + i, X(v), bx.y + bx.h + 19, F(v, 0), 't-sm t-c'));
  });
  if (o.name) n.push(tx(k + 'nm', bx.x + 6, bx.y - 4, o.name, 't-sm', o.ncol));
  return {X, Y, n};
}
/* polyline over (step, value) with gaps at non-finite values */
function pathOf(xs, ys, P, m) {
  let d = '', pen = false;
  for (let i = 0; i < Math.min(m, xs.length); i++) {
    const y = ys[i];
    if (!Number.isFinite(y)) { pen = false; continue; }
    d += (pen ? 'L' : 'M') + P.X(xs[i]).toFixed(1) + ' ' + P.Y(y).toFixed(1); pen = true;
  }
  return d;
}
const steps1 = n => Array.from({length: n}, (_, i) => i + 1);

/* draw one run on the loss / grad-norm / lr panels, revealed up to step m */
function board(L, h, m, o = {}) {
  const n = [], S = h.cfg.steps, xr = [0, o.xmax || S], yr = o.yr || [0, 3.8];
  const P = axes('L', L.lp, xr, yr, {yt: [0, 1, 2, 3], xt: [0, xr[1] / 2, xr[1]], name: 'loss'});
  n.push(...P.n);
  n.push(line('lnv', `M${L.lp.x} ${P.Y(LNV)}H${L.lp.x + L.lp.w}`, 's', 1.4, 1, true));
  n.push(tx('lnvT', L.lp.x + L.lp.w, P.Y(LNV) - 6, 'ln V = ' + F(LNV, 2), 't-sm t-e', 's'));
  const fl = o.floor === false ? 0 : 1;
  n.push(line('flr', `M${L.lp.x} ${P.Y(H_FLOOR)}H${L.lp.x + L.lp.w}`, 'v', 1.6, fl * .9, true));
  n.push(tx('flrT', L.lp.x + 8, P.Y(H_FLOOR) + 17, '数据熵下限 H_{floor} = ' + F(H_FLOOR, 2), 't-sm', 'v', fl));
  if (o.ref) { const r = RUN.normal; n.push(line('ref', pathOf(steps1(r.cfg.steps), r.ema, P, 1e9), 'ink2', 2, .3)); }
  if (o.ref2) n.push(line('ref2', pathOf(steps1(o.ref2.cfg.steps), o.ref2.ema, P, Math.min(m, o.ref2.cfg.steps)), 's', 2, .85, true));
  const xs = steps1(S);
  n.push(line('raw', pathOf(xs, h.loss, P, m), 'x', 1, o.rawO == null ? .4 : o.rawO));
  if (!o.noEma) n.push(line('ema', pathOf(xs, h.ema, P, m), 'q', 3));
  const vv = h.val.filter(v => v[0] <= m);
  if (!o.noVal) {
    n.push(line('val', pathOf(vv.map(v => v[0]), vv.map(v => v[1]), P, 1e9), 'k', 2));
    const every = Math.max(1, Math.round(vv.length / 30));
    for (let i = 0; i < 42; i++) {
      const v = vv[i * every];
      n.push(v && Number.isFinite(v[1]) ? dotN('vd' + i, P.X(v[0]), P.Y(v[1]), 2.8, 'k') : dotN('vd' + i, L.lp.x, L.lp.y + L.lp.h, 0, 'k', 0));
    }
  }
  /* grad norm strip */
  const gmax = o.gmax || 2;
  const G = axes('G', L.gp, xr, [0, gmax], {yt: [0, gmax], yf: v => F(v, v < 10 ? 1 : 0), xt: [0, xr[1] / 2, xr[1]], xlab: false, name: 'grad norm（clip 前）', ncol: 'v'});
  n.push(...G.n, line('gn', pathOf(xs, h.gn, G, m), 'v', 1.6));
  if (h.cfg.clip) n.push(line('clp', `M${L.gp.x} ${G.Y(h.cfg.clip)}H${L.gp.x + L.gp.w}`, 'ink2', 1, .6, true), tx('clpT', L.gp.x + L.gp.w, G.Y(h.cfg.clip) - 4, 'clip = ' + h.cfg.clip, 't-sm t-e'));
  else n.push(line('clp', 'M0 0', 'ink2', 1, 0), tx('clpT', 0, 0, '', 't-sm', null, 0));
  const lmax = o.lmax || Math.max(...h.lr) * 1.15;
  const R = axes('R', L.rp, xr, [0, lmax], {yt: [0, lmax], yf: v => (v === 0 ? '0' : v.toExponential(0).replace('e-', 'e−')), xt: [0, xr[1] / 2, xr[1]], name: 'lr', ncol: 'o'});
  n.push(...R.n, line('lr', pathOf(xs, h.lr, R, m), 'o', 2));
  n.push(tx('stepT', L.rp.x + L.rp.w, L.rp.y + L.rp.h + 34, 'step', 't-sm t-e'));
  return {n, P, G, R};
}
/* legend row above the plot */
function legend(L, o = {}) {
  const items = [['x', '原始 train', 1, .5], ['q', 'train EMA', 3, 1], ['k', 'val', 2, 1], ['s', 'ln V', 1.4, 1], ['v', 'H_{floor}', 1.6, 1]];
  const n = []; let x = L.nar ? L.pad : L.leg.x; const gap = L.nar ? 0 : 14;
  items.forEach(([c, s, sw, op], i) => {
    const lab = L.nar ? ['原始', 'EMA', 'val', 'ln V', '下限'][i] : s;
    n.push(line('lg' + i, `M${x} ${L.leg.y}h18`, c, sw + .5, op, i >= 3));
    n.push(tx('lgt' + i, x + 23, L.leg.y + 4.5, lab, 't-sm'));
    x += L.nar ? 23 + lab.length * 13 + 12 : 23 + lab.length * 11 + 24 + gap;
  });
  return n;
}
/* diagnosis card: 形态 / 嫌疑 / 下一步查 */
function card(L, c, t) {
  const n = [], b = L.card, a = seg(t, .55, .85);
  n.push({t: 'box', k: 'cd', x: b.x, y: b.y, w: b.w, h: b.h, label: '', fill: c.tone || 'accent', tint: .06, stroke: c.tone || 'accent', rx: 12, o: 1});
  let y = b.y + 30;
  n.push(tx('cdK', b.x + 16, y, '形态', 't-sm', c.tone || 'accent')); y += 24;
  n.push(tx('cdS', b.x + 16, y, c.shape, 't-ttl')); y += 32;
  n.push(tx('cdK2', b.x + 16, y, '嫌疑', 't-sm', 'k', a)); y += 22;
  for (let i = 0; i < 3; i++) { n.push(tx('cdA' + i, b.x + 16, y, c.sus[i] || '', 't-mid', null, a)); if (c.sus[i]) y += 22; }
  y += 10;
  n.push(tx('cdK3', b.x + 16, y, '下一步查', 't-sm', 'v', seg(t, .7, 1))); y += 22;
  for (let i = 0; i < 3; i++) { n.push(tx('cdB' + i, b.x + 16, y, c.chk[i] || '', 't-mid', null, seg(t, .7, 1))); if (c.chk[i]) y += 22; }
  return n;
}
const rev = (t, S) => Math.max(1, Math.ceil(ease(seg(t, .02, .62)) * S));
const roOf = (h, m, extra = '') => {
  const v = h.val.filter(x => x[0] <= m).pop();
  const l = h.loss[m - 1], e = h.ema[m - 1];
  const fm = x => (Number.isFinite(x) ? (Math.abs(x) > 1e4 ? x.toExponential(1) : F(x, 3)) : '<b>NaN</b>');
  return `step <b>${m}</b>：train 原始 ${fm(l)}，EMA ${fm(e)}，val ${fm(v[1])}，grad norm ${fm(h.gn[m - 1])}，lr ${h.lr[m - 1].toExponential(1)}` + extra;
};

/* ---------- steps ---------- */
const SH = [['模型', 'E [24, 16] → dropout → U [16, 24]，bigram 语言模型'], ['数据', '4000 个转移 (x→y)，val 600 个'], ['默认', 'Adam lr 0.05，batch 16，clip 1.0，余弦']];
const OV = RUN.over, OVB = argminV(OV);
const steps = [
{title: '起点：loss 应该从 ln V 出发', dur: 2400, hold: 3000,
 body: '<p>训练开始前先算三个数：<b>起点</b> ln V（随机初始化时在 V 个 token 里均匀乱猜），<b>终点下限</b> H<sub>floor</sub>（数据本身的熵，新数据上不可能更低），以及上一次正常训练的曲线。</p><p>这里是浏览器里真的在训练的一个小语言模型：24 个 token 的 bigram 模型。第 1 步实测 loss ' + F(RUN.normal.loss[0], 3) + '，ln 24 = ' + F(LNV, 3) + '。MiniMind 的 V = 6400，起点是 8.76。</p>',
 f: 'ℓ = logsumexp(z) − z<sub>y</sub> ≈ ln V + σ<sub>z</sub><sup>2</sup>/2',
 shapes: SH,
 code: 'out = model(x, labels=y)          <span class="c"># 第 0 步：≈ ln V</span>\nH_FLOOR = H_sample / N_pred        <span class="c"># 数据熵 / token 数</span>',
 draw(L, t) {
  const h = RUN.normal, m = Math.max(1, Math.ceil(seg(t, .3, .9) * 12)), B = board(L, h, m, {});
  const n = [...legend(L), ...B.n];
  n.push(tx('note', L.lp.x + L.lp.w * .5, B.P.Y(LNV) + 40, '起点 ≈ ln V：健康', 't-mid t-c', 'q', seg(t, .5, .9)));
  n.push(...card(L, {shape: '健康的起点', sus: ['第 0 步 ≫ ln V：logits / 初始化太大', '第 0 步 ≪ ln V：标签泄漏、mask 错'], chk: ['打印第一步 loss、logits 的 std', '有效 token 数对不对']}, t));
  return {nodes: n, ro: `第 1 步 loss = <b>${F(h.loss[0], 3)}</b>，ln V = ${F(LNV, 3)}；数据熵下限 H<sub>floor</sub> = <b>${F(H_FLOOR, 3)}</b>（由真实的转移矩阵算出）`};
 }},
{title: '正常：先陡后缓，val 紧跟 train', dur: 3600, hold: 3000,
 body: '<p>标准曲线：前几十步掉得最快，之后变缓；<span class="k">val</span> 和 <span class="q">train EMA</span> 贴在一起；grad norm 稳定在裁剪阈值附近，没有尖峰；lr 是 MiniMind <code>get_lr</code> 的余弦（衰减到 0.1×）。</p><p>浅灰色的原始 loss 很吵：batch 只有 16 个样本。<b>看趋势看 EMA，看泛化看 val</b>。</p>',
 f: 'lr<sub>t</sub> = lr · (0.1 + 0.45 (1 + cos(π t / T)))',
 shapes: SH,
 code: 'opt.zero_grad(); loss.backward()\ngn = torch.nn.utils.clip_grad_norm_(params, 1.0)\nopt.step()\nlg.log(step, loss=loss.item(), lr=cur, gnorm=gn.item())',
 draw(L, t) {
  const h = RUN.normal, m = rev(t, 200), B = board(L, h, m, {});
  const n = [...legend(L), ...B.n];
  n.push(...card(L, {shape: '正常', tone: 'v', sus: ['—（健康曲线：起点 ln V、先陡后缓、', '  val 和 train 贴在一起、无尖峰）'], chk: ['还要不要训：看 val 的斜率', '离 H_floor 还有多远']}, t));
  return {nodes: n, ro: roOf(h, m, `；最终 val ${F(lastV(h), 3)}，离下限 ${F(lastV(h) - H_FLOOR, 2)}`)};
 }},
{title: 'EMA 平滑：开头的偏差和修正', dur: 3000, hold: 3200,
 body: '<p>EMA m<sub>t</sub> = β m<sub>t−1</sub> + (1−β) ℓ<sub>t</sub> 从 m<sub>0</sub> = 0 起步，前几步被这个 0 往下拽：<span class="s">不修正的曲线</span>看起来像「loss 从 0 升上去」。除以 1 − β<sup>t</sup> 就修正了（和 Adam 一阶矩的偏差修正同一个式子）。</p><p>β 越大越平滑、也越滞后，还会把 spike 抹平：<b>原始值一定要存</b>，EMA 只在画图时算。</p>',
 f: 'm̂<sub>t</sub> = m<sub>t</sub> / (1 − β<sup>t</sup>), &nbsp; β = 0.9',
 shapes: [['有效窗口', '≈ 1 / (1 − β) = 10 步']],
 code: 'self.m = self.beta * self.m + (1 - self.beta) * kv["loss"]\nkv["ema"] = self.m / (1 - self.beta ** self.n)   <span class="c"># 偏差修正</span>',
 draw(L, t) {
  const h = RUN.normal, m = Math.max(2, Math.ceil(ease(seg(t, .02, .7)) * 60)), B = board(L, h, m, {xmax: 60, noVal: true, rawO: .8});
  const n = [...legend(L), ...B.n];
  let mm = 0; const raw = []; h.loss.forEach(v => { mm = .9 * mm + .1 * v; raw.push(mm); });
  n.push(line('emaRaw', pathOf(steps1(200), raw, B.P, m), 's', 2.5, 1, true));
  n.push(tx('erT', B.P.X(4) + 10, B.P.Y(raw[3]) + 4, '不修正（m_{0} = 0）', 't-sm', 's', seg(t, .3, .6)));
  n.push(tx('ecT', B.P.X(14), B.P.Y(h.ema[13]) - 14, '修正后', 't-sm', 'q', seg(t, .4, .7)));
  n.push(...card(L, {shape: 'EMA 的两个坑', tone: 'o', sus: ['开头被 m_{0} = 0 拽低：假的「先升后降」', 'β 太大：滞后、把 spike 抹平'], chk: ['日志里存原始值', 'EMA 除以 1 − β^{t}']}, t));
  return {nodes: n, ro: `step ${m}：原始 ${F(h.loss[m - 1], 3)}，不修正的 EMA ${F(raw[m - 1], 3)}，修正后 ${F(h.ema[m - 1], 3)}；第 1 步不修正的 EMA 只有原始值的 10%`};
 }},
{title: 'lr 太小：一条缓慢的斜坡', dur: 3400, hold: 3000,
 body: '<p>峰值 lr 小 25 倍。曲线也在降，但慢得多，200 步后还远高于灰色的正常曲线。注意 grad norm：<b>和正常训练一样大</b>，梯度一直在，只是每步只走一小步。</p><p>同样「降得慢」的还有 warmup 太长（前面 lr 一直在爬坡）和参数被冻结（早早停在一个高平台）。notebook 3b 节三种都做了。</p>',
 f: 'Δθ ≈ −lr · m̂ / √v̂ &nbsp;（Adam 每步走 ≈ lr）',
 shapes: [['lr', '2e-3（正常 5e-2）']],
 code: 'RUNS["lr_small"] = train(lr=3e-5)     <span class="c"># 正常 3e-3</span>\nRUNS["warmup"]   = train(warmup=0.9)\nRUNS["freeze"]   = train(bug="freeze")',
 draw(L, t) {
  const h = RUN.small, m = rev(t, 200), B = board(L, h, m, {ref: true, lmax: 0.06});
  const n = [...legend(L), ...B.n];
  n.push(tx('refT', B.P.X(150), B.P.Y(RUN.normal.ema[149]) + 22, '正常（灰）', 't-sm t-c', 'ink2', seg(t, .4, .8)));
  n.push(...card(L, {shape: '降得太慢 / 平台', tone: 'o', sus: ['lr 太小；warmup 太长', '参数被冻结、被 detach（停在高平台）'], chk: ['optimizer 里实际的 lr 曲线', '可训练参数量；grad norm 大不大']}, t));
  return {nodes: n, ro: roOf(h, m, `；正常曲线同一步 val ${F(RUN.normal.val.filter(v => v[0] <= m).pop()[1], 3)}`)};
 }},
{title: 'lr 太大：冲出画框，然后 NaN', dur: 3200, hold: 3200,
 body: '<p>SGD、lr 大到离谱、不裁剪梯度：<b>grad norm 先爆</b>（下面的绿线一下顶到格子外），loss 随后冲出画框，第 ' + RUN.nan.nan + ' 步变成 <b>NaN</b>，之后永远是 NaN：NaN 写进了权重。</p><p>AdamW 上 lr 太大通常是「不降反升」：loss 冲到 ln V 以上（比乱猜还差），notebook 3c 节两种都有。</p>',
 f: 'θ ← θ − lr · g, &nbsp; ‖g‖ → ∞ ⇒ θ → inf ⇒ NaN',
 shapes: [['优化器', 'SGD，lr 3e4，无 clip，60 步']],
 code: 'RUNS["lr_big"]  = train(steps=60, lr=1.0, clip=None)\nRUNS["sgd_nan"] = train(steps=30, lr=3.0, clip=None,\n                        opt_name="sgd")',
 draw(L, t) {
  const h = RUN.nan, m = rev(t, 60), B = board(L, h, m, {gmax: 4, lmax: 4e4});
  const n = [...legend(L), ...B.n];
  const sn = h.nan, shown = m >= sn;
  n.push(tx('nanX', B.P.X(sn), L.lp.y + 14, '×', 't-big t-c', 'k', shown ? 1 : 0));
  n.push(tx('nanT', B.P.X(sn) - 14, L.lp.y + 62, `第 ${sn} 步：NaN`, 't-sm t-e', 'k', shown ? 1 : 0));
  n.push(tx('upT', B.P.X(4) + 10, L.lp.y + 30, '↑ loss 冲出画框（10^{30} 量级）', 't-sm', 'ink2', m > 3 ? 1 : 0));
  n.push(...card(L, {shape: '发散 / NaN', tone: 'k', sus: ['lr 太大；没有梯度裁剪', 'fp16 溢出、log(0)、除零（第 9 章）'], chk: ['第一次异常是哪一步、哪个量先动', '那一步的 lr；从 NaN 前的 ckpt 恢复']}, t));
  return {nodes: n, ro: roOf(h, Math.min(m, 60))};
 }},
{title: '剧烈震荡：batch 太小 + lr 不衰减', dur: 3400, hold: 3000,
 body: '<p>batch 只有 4 个样本、lr 保持常数不衰减。要分清两种「抖」：<b>train 原始 loss</b> 抖得厉害主要是采样噪声（每步只看 4 个样本）；<b>val</b> 是固定集合，它也时升时降，才说明参数本身在谷底附近来回跳。</p><p>这条 val 在 2.4～2.8 之间反复，始终下不到正常曲线（灰）的水平。</p>',
 f: 'Var[ℓ̄<sub>batch</sub>] = Var[ℓ] / B',
 shapes: [['batch', '4（正常 16）'], ['lr', '5e-2 常数，不衰减']],
 code: 'const_lr = lambda s, S=120: 1 / get_lr(s, S, 1.0)\nRUNS["osc"] = train(bs=1, lr=3e-2, lr_mult=const_lr,\n                    eval_every=5)',
 draw(L, t) {
  const h = RUN.osc, m = rev(t, 200), B = board(L, h, m, {ref: true, gmax: 4, rawO: .4});
  const n = [...legend(L), ...B.n];
  n.push(...card(L, {shape: '震荡', tone: 'o', sus: ['只有 train 抖：batch 太小（采样噪声）', 'val 也抖：lr 相对 batch 偏大、不衰减'], chk: ['增大 batch / 梯度累积', '降 lr、加衰减']}, t));
  const vs = h.val.map(v => v[1]); let up = 0; for (let i = 1; i < vs.length; i++) if (vs[i] > vs[i - 1]) up++;
  return {nodes: n, ro: roOf(h, m, `；${vs.length - 1} 次 val 里有 ${up} 次比上一次高`)};
 }},
{title: 'loss spike：和 grad norm 同时尖峰', dur: 3600, hold: 3400,
 body: '<p>第 100、101 步换成<b>脏 batch</b>（16 个样本全是链里最罕见的转移），<span class="q">loss</span> 和 <span class="v">grad norm</span> 同时尖峰；梯度裁剪开着，一两步后就恢复。</p><p><span class="s">粉色虚线</span>是另一种：第 100～102 步 lr ×30、不裁剪。尖峰更宽，val 被推高后要几十步才慢慢回来。PaLM 在 540B 上遇到约 20 次 spike：从 spike 前约 100 步的 checkpoint 重启，跳过约 200～500 个 batch（arXiv 2204.02311 §5.1）。</p>',
 f: '尖峰 1～2 步就恢复 → 查数据；回不去 → 回滚',
 shapes: [['脏 batch', `16 × (${BAD[0]} → ${BAD[1]})，真实概率 ${BAD[2].toExponential(1)}`]],
 code: 'RUNS["spike_data"] = train(inject={60: garbage, 61: garbage})\nRUNS["spike_lr"] = train(clip=None,\n    lr_mult=lambda s: 100 if 60 &lt;= s &lt; 63 else 1)',
 draw(L, t) {
  const h = RUN.spike, m = rev(t, 200), B = board(L, h, m, {ref2: RUN.spikelr, gmax: 8});
  const n = [...legend(L), ...B.n];
  const sp = m >= 100;
  n.push(tx('spT', B.P.X(100) + 8, B.P.Y(h.loss[99]) - 4, `step 100：${F(h.loss[99], 2)}`, 't-sm', 'q', sp ? 1 : 0));
  n.push(tx('spG', B.G.X(100) + 8, L.gp.y + 10, `grad norm ${F(h.gn[100], 1)}`, 't-sm', 'v', sp ? 1 : 0));
  n.push(...card(L, {shape: 'loss spike', tone: 'k', sus: ['1～2 步恢复：脏 batch', '回不去：lr 突增、参数状态被破坏'], chk: ['把那几步的 batch 解码出来看', '回滚 ckpt、跳过附近数据、降 lr']}, t));
  return {nodes: n, ro: roOf(h, m, sp ? `；脏 batch 最终 val ${F(lastV(h), 3)}，lr ×30 那次最终 val ${F(lastV(RUN.spikelr), 3)}（正常 ${F(lastV(RUN.normal), 3)}）` : '')};
 }},
{title: '过拟合：val 回升，标出早停点', dur: 3600, hold: 3400,
 body: '<p>训练集只取 120 个转移，跑 300 步（20 个 epoch）。train 一路降、<b>跌破 H<sub>floor</sub></b>（在背这 120 个样本），val 先降后升。</p><p>竖线是 val 最低的那一步：<b>保存它作为最佳 checkpoint</b>（早停）。修法：更多数据、去重、正则、少几个 epoch。</p>',
 f: 'best = argmin<sub>s</sub> val(s)',
 shapes: [['训练集', '120 个转移，batch 8 → 每 epoch 15 步']],
 code: 'small = train_ids[:32]\nRUNS["overfit"] = train(data=small, epochs=50, val2=small,\n                        eval_every=8)',
 draw(L, t) {
  const h = OV, m = rev(t, 300), B = board(L, h, m, {});
  const n = [...legend(L), ...B.n], a = m >= h.cfg.steps * .7 ? 1 : 0;
  n.push(line('best', `M${B.P.X(OVB[0])} ${L.lp.y}V${L.lp.y + L.lp.h}`, 'ink2', 1.4, a, true));
  n.push(tx('bestT', B.P.X(OVB[0]) + 6, L.lp.y + L.lp.h - 10, `早停点：step ${OVB[0]}，val ${F(OVB[1], 2)}`, 't-sm', 'ink', a));
  n.push(...card(L, {shape: '过拟合', tone: 'k', sus: ['数据太少 / epoch 太多', 'train 跌破数据熵：在背训练集'], chk: ['val 最低点在哪 → 存那个 ckpt', '加数据、去重、正则、少 epoch']}, t));
  return {nodes: n, ro: roOf(h, m, `；val 最低 ${F(OVB[1], 3)} @ step ${OVB[0]}，最终 ${F(lastV(h), 3)}`)};
 }},
{title: 'val 比 train 还低：dropout', dur: 3400, hold: 3000,
 body: '<p>在 embedding 后面加 dropout = 0.5。train loss 是在 dropout 开着的「残缺网络」上算的，val 用 eval 模式（关掉 dropout），于是 <b>val 一直在 train 下面</b>。</p><p>另外两个原因：train loss 是整个 epoch 的平均、val 是 epoch 末算的（无害）；<b>验证集泄漏</b>进了训练集（有害）。区分：eval 模式下用同一个模型测一遍训练集。</p>',
 f: 'h̃ = h ⊙ m / (1 − p), &nbsp; m ∼ Bernoulli(1 − p)（只在训练时）',
 shapes: [['dropout', 'p = 0.5，作用在 E[x] 上']],
 code: 'RUNS["dropout"] = train(cfg=toy_config(**TINY, dropout=0.3),\n        data=train_ids[:400], epochs=3, eval_every=50)\ntr_eval = evaluate(lg.model, train_ids[:400])  <span class="c"># eval 模式</span>',
 draw(L, t) {
  const h = RUN.drop, m = rev(t, 200), B = board(L, h, m, {});
  const n = [...legend(L), ...B.n];
  n.push(...card(L, {shape: 'val < train', tone: 'o', sus: ['dropout / 正则只在训练时生效', 'train 是 epoch 平均；或数据泄漏'], chk: ['eval 模式测训练集 loss 再比', 'train / val 按文本哈希去重']}, t));
  return {nodes: n, ro: roOf(h, m, `；最后 20 步 train 原始均值 ${F(meanA(h.loss.slice(-20)), 3)}，最终 val ${F(lastV(h), 3)}`)};
 }},
{title: '锯齿：两个数据源拼接、没 shuffle', dur: 3600, hold: 3200,
 body: '<p>训练数据由两个来源拼接：前一半来自转移矩阵 A，后一半来自另一个矩阵 B，<b>不 shuffle</b>，每 epoch 40 步。每次切换来源（包括<b>每个 epoch 开头</b>切回 A）loss 都跳上去：模型刚被另一个来源「带偏」，在这一段里再降下来。曲线以 epoch 为周期重复同一个形状。</p><p>真实来源：数据按长度 / 文件顺序拼接、<code>DistributedSampler</code> 忘了 <code>set_epoch</code>。</p>',
 f: '周期 = 1 个 epoch = 40 步',
 shapes: [['数据', '320 个来自 A + 320 个来自 B，顺序固定'], ['lr', '0.1 常数']],
 code: 'sorted_ids = [enc(gen_text(rs, tmpl=1 if k &lt; 160 else 2))\n              for k in range(320)]\nRUNS["sawtooth"] = train(data=sorted_ids, epochs=4,\n                         shuffle=False)',
 draw(L, t) {
  const h = RUN.saw, m = rev(t, 160), B = board(L, h, m, {floor: false, gmax: 4, rawO: .85});
  const n = [...legend(L), ...B.n];
  for (let e = 0; e < 8; e++) {
    const x0 = B.P.X(e * 20 + .5), x1 = B.P.X(e * 20 + 20.5);
    n.push(fp('band' + e, `M${x0} ${L.lp.y}H${x1}V${L.lp.y + L.lp.h}H${x0}Z`, e % 2 ? 'v' : 'q', .06));
    n.push(tx('bandT' + e, (x0 + x1) / 2, L.lp.y + L.lp.h - 8, e % 2 ? 'B' : 'A', 't-sm t-c', e % 2 ? 'v' : 'q'));
  }
  for (let e = 1; e < 4; e++) n.push(line('ep' + e, `M${B.P.X(e * 40 + .5)} ${L.lp.y - 6}V${L.lp.y + L.lp.h}`, 'ink', 1.4, 1, true));
  n.push(...card(L, {shape: '以 epoch 为周期的锯齿', tone: 'o', sus: ['数据按来源 / 长度排序又不 shuffle', 'DDP 没调 sampler.set_epoch(epoch)'], chk: ['每个 batch 来自哪个来源', '周期和什么对齐：epoch？文件？']}, t));
  const blk = k => meanA(h.loss.slice(k * 20, k * 20 + 3));
  return {nodes: n, ro: roOf(h, m, m >= 100 ? `；各段前 3 步平均 ${[0, 1, 2, 3, 4].map(k => F(blk(k), 2)).join(' → ')}…` : '')};
 }},
{title: '降得「太好」：标签泄漏', dur: 3400, hold: 3200,
 body: '<p>训练时把 label 写成了<b>当前 token 自己</b>（等价于忘了 shift）。模型只要学会「抄输入」，loss 就降到 0：<b>远低于 H<sub>floor</sub></b>，这在有真实不确定性的数据上不可能。</p><p>同一个模型在正确的 val（预测下一个 token）上越来越差，升到 ln V 以上，比乱猜还差。</p>',
 f: 'ℓ<sub>train</sub> &lt; H<sub>floor</sub> ⇒ 泄漏 / loss 算错',
 shapes: [['bug', 'label = x（应为下一个 token）']],
 code: '<span class="c"># BUG：logits[t] 对 labels[t]，没 shift</span>\nloss = F.cross_entropy(out.logits.view(-1, V), y.view(-1),\n                       ignore_index=-100)',
 draw(L, t) {
  const h = RUN.leak, m = rev(t, 200), B = board(L, h, m, {yr: [0, 4]});
  const n = [...legend(L), ...B.n], a = m > 60 ? 1 : 0;
  n.push(fp('warn', `M${L.lp.x} ${B.P.Y(H_FLOOR)}H${L.lp.x + L.lp.w}V${B.P.Y(0)}H${L.lp.x}Z`, 'k', .07 * a));
  n.push(tx('warnT', L.lp.x + L.lp.w / 2, B.P.Y(H_FLOOR / 2), '⚠ 低于数据熵：新数据上不可能到这里', 't-mid t-c', 'k', a));
  n.push(...card(L, {shape: 'loss → 0：标签泄漏', tone: 'k', sus: ['labels 没 shift / shift 两次', '非因果 mask；答案进了 prompt'], chk: ['拿模型 generate 看输出', '核对 shift 和 attention mask']}, t));
  return {nodes: n, ro: roOf(h, m)};
 }},
{title: '卡在 ln V 不动：参数没更新', dur: 3000, hold: 3000,
 body: '<p><code>zero_grad()</code> 写在了 backward 和 step 之间：梯度算出来了（<span class="v">grad norm 和正常一样</span>），step 时却已经被清零。loss 就在 ln V 附近抖，val 一动不动。</p><p>嫌疑：没调 <code>step()</code>、zero_grad 位置错、optimizer 里的参数不是这个模型的、lr = 0。一招定位：看参数在两步之间有没有变。</p>',
 f: '‖Δθ‖ / ‖θ‖ = 0',
 shapes: [['bug', 'backward → zero_grad → step']],
 code: '<span class="c"># BUG：梯度算出来了，step 前又被清零</span>\nloss.backward(); gn = clip_grad_norm_(params, clip)\nopt.zero_grad(); opt.step()',
 draw(L, t) {
  const h = RUN.stuck, m = rev(t, 200), B = board(L, h, m, {});
  const n = [...legend(L), ...B.n];
  n.push(...card(L, {shape: '卡在 ln V', tone: 'k', sus: ['没 step / zero_grad 位置错', 'optimizer 参数不对；lr = 0'], chk: ['参数两步之间变了没有', 'grad norm 为 0 → 查 requires_grad']}, t));
  return {nodes: n, ro: roOf(h, m, `；val 始终 ${F(lastV(h), 4)} = 初始值`)};
 }},
{title: '图鉴：10 种形态一张图', dur: 3000, hold: 4200,
 body: '<p>把前面所有真实训练缩成一张小图鉴（深蓝 = train EMA，橙 = val，粉虚线 = ln V）。拿到一条曲线，先找它最像哪一格，再按右上角的「嫌疑 → 第一个检查」去查。</p><p>notebook 第 4 节有同样的 3×4 拼板（MiniMind 上的 12 次训练）和完整速查表。</p>',
 f: '先比参考线：起点 ln V · 终点 H<sub>floor</sub> · 上一次正常的 run',
 shapes: [],
 code: 'fig, axes = plt.subplots(3, 4, figsize=(13, 8.4))\nfor ax, (title, keys, ysc) in zip(axes.flat, PANELS): ...',
 draw(L, t) {
  const items = [['正常', 'normal'], ['lr 太小', 'small'], ['NaN', 'nan'], ['震荡', 'osc'], ['spike', 'spike'], ['过拟合', 'over'], ['val < train', 'drop'], ['锯齿', 'saw'], ['泄漏 → 0', 'leak'], ['卡在 ln V', 'stuck']];
  const cols = L.nar ? 2 : 5, rows = Math.ceil(items.length / cols);
  const gx = L.nar ? 12 : 24, gy = L.nar ? 40 : 52, top = L.nar ? 34 : 46;
  const cw = (L.W - 2 * L.pad - (cols - 1) * gx), w = cw / cols, hh = (L.H - top - 30 - (rows - 1) * gy) / rows;
  const n = [];
  items.forEach(([nm, k], i) => {
    const h = RUN[k], c = i % cols, r = Math.floor(i / cols), a = seg(t, i * .06, i * .06 + .3);
    const bx = {x: L.pad + c * (w + gx), y: top + r * (hh + gy), w, h: hh};
    const S = h.cfg.steps, X = v => bx.x + v / S * bx.w, Y = v => bx.y + bx.h - Math.min(4, Math.max(0, v)) / 4 * bx.h, P = {X, Y};
    n.push({t: 'box', k: 'tb' + i, x: bx.x, y: bx.y, w: bx.w, h: bx.h, label: '', fill: 'base', tint: .5, stroke: 'line', rx: 8, o: a});
    n.push(line('tl' + i, `M${bx.x} ${Y(LNV)}H${bx.x + bx.w}`, 's', 1, a, true));
    n.push(line('te' + i, pathOf(steps1(S), h.ema, P, S), 'q', 2.2, a));
    const vv = h.val; n.push(line('tv' + i, pathOf(vv.map(v => v[0]), vv.map(v => v[1]), P, 1e9), 'k', 1.6, k === 'nan' ? 0 : a));
    if (k === 'nan') n.push(tx('tx' + i, X(h.nan), bx.y + 18, '×', 't-big t-c', 'k', a));
    n.push(tx('tt' + i, bx.x + 2, bx.y - 8, (i + 1) + ' ' + nm, 't-mid', null, a));
  });
  return {nodes: n, ro: '每格都是这页里真实训练出来的曲线；纵轴 0～4，横轴是各自的步数。'};
 }}
];
const PL = VZ.player({steps, layout, state: {}});
