/* ---------- data: real forward / backward passes through an 8-layer MLP (fixed seed) ---------- */
const D = 64, B = 128, NL = 8;
const rr = RNG(20261128);
const gm = (n, m, sd) => Array.from({length: n}, () => Float64Array.from({length: m}, () => gauss(rr) * sd));
const X0 = gm(B, D, 1);                      /* the batch: 128 samples, width 64, N(0,1) */
const Z = Array.from({length: NL}, () => gm(D, D, 1));   /* one standard-normal matrix per layer; configs only change σ */
const RG = gm(B, D, 1);                      /* fixed upstream gradient ∂L/∂h_8, std 1 */
const ACT = {tanh: [Math.tanh, z => { const t = Math.tanh(z); return 1 - t * t; }], relu: [z => z > 0 ? z : 0, z => z > 0 ? 1 : 0]};
function lin(H, Wm, s) {                     /* H [B, D] · (s·W)^T */
  return H.map(h => { const o = new Float64Array(D); for (let i = 0; i < D; i++) { const w = Wm[i]; let a = 0; for (let j = 0; j < D; j++) a += h[j] * w[j]; o[i] = a * s; } return o; });
}
function linT(G, Wm, s) {                    /* G [B, D] · (s·W) : gradient w.r.t. the layer input */
  return G.map(g => { const o = new Float64Array(D); for (let i = 0; i < D; i++) { const gi = g[i] * s, w = Wm[i]; if (gi) for (let j = 0; j < D; j++) o[j] += gi * w[j]; } return o; });
}
const stdOf = M => { let s = 0, q = 0, n = 0; for (const r of M) for (const v of r) { s += v; q += v * v; n++; } const m = s / n; return Math.sqrt(Math.max(0, q / n - m * m)); };
const zeroFrac = M => { let z = 0, n = 0; for (const r of M) for (const v of r) { if (v === 0) z++; n++; } return z / n; };
function run(act, sigma, resid) {
  const [f, df] = ACT[act], H = [X0], Zs = [];
  for (let l = 0; l < NL; l++) {
    const z = lin(H[l], Z[l], sigma); Zs.push(z);
    H.push(z.map((r, b) => r.map((v, i) => (resid ? H[l][b][i] : 0) + f(v))));
  }
  const G = Array(NL + 1); G[NL] = RG;
  for (let l = NL - 1; l >= 0; l--) {
    const gz = G[l + 1].map((r, b) => r.map((v, i) => v * df(Zs[l][b][i])));
    const back = linT(gz, Z[l], sigma);
    G[l] = resid ? back.map((r, b) => r.map((v, i) => v + G[l + 1][b][i])) : back;
  }
  return {H, G, hs: H.map(stdOf), gs: G.map(stdOf), z0: H.map(zeroFrac)};
}
const SXAV = Math.sqrt(2 / (D + D)), SKAI = Math.sqrt(2 / D);
const CF = {
  small: {act: 'tanh', s: 0.01, name: 'σ = 0.01', col: 'k'},
  big: {act: 'tanh', s: 0.2, name: 'σ = 0.2', col: 's'},
  xav: {act: 'tanh', s: SXAV, name: 'Xavier σ = 0.125', col: 'q'},
  rxav: {act: 'relu', s: SXAV, name: 'Xavier σ = 0.125', col: 'o'},
  kai: {act: 'relu', s: SKAI, name: 'Kaiming σ = 0.177', col: 'v'}
};
for (const k in CF) Object.assign(CF[k], run(CF[k].act, CF[k].s, false));
const RES = run('tanh', 0.01, true);

/* residual stream: 24 Pre-LN blocks × 2 sublayers, x += W2·relu(W1·rmsnorm(x)) ; with / without ×1/√(2·24) */
const NB = 24, TT = 32;
const XR = gm(TT, D, 1);
const RW = Array.from({length: 2 * NB}, () => [gm(D, D, 1), gm(D, D, 1)]);
function stream(scale) {
  let x = XR.map(r => Float64Array.from(r)); const out = [];
  const nrm = M => M.reduce((a, r) => a + Math.sqrt(r.reduce((s, v) => s + v * v, 0)), 0) / M.length;
  out.push(nrm(x));
  for (let k = 0; k < 2 * NB; k++) {
    const xn = x.map(r => { const ms = Math.sqrt(r.reduce((s, v) => s + v * v, 0) / D + 1e-6); return r.map(v => v / ms); });
    const h = lin(xn, RW[k][0], SKAI).map(r => r.map(v => v > 0 ? v : 0));
    const o = lin(h, RW[k][1], (1 / Math.sqrt(D)) * scale);
    x = x.map((r, b) => r.map((v, i) => v + o[b][i]));
    if (k % 2 === 1) out.push(nrm(x));
  }
  return out;
}
const SN0 = stream(1), SN1 = stream(1 / Math.sqrt(2 * NB));

/* dropout on 16 real activations (sample 0, layer 4 of the Xavier-tanh net) */
const P = 0.25, XD = Array.from(CF.xav.H[4][0].slice(0, 16));
const rd = RNG(7);
const MASK = XD.map(() => rd() < 1 - P ? 1 : 0);
const YD = XD.map((v, i) => v * MASK[i] / (1 - P));
const AVG = {};
[1, 10, 100, 1000, 10000].forEach(K => { const r2 = RNG(99), acc = XD.map(() => 0); for (let k = 0; k < K; k++) XD.forEach((v, i) => { if (r2() < 1 - P) acc[i] += v / (1 - P); }); AVG[K] = acc.map(v => v / K); });
const maxDev = K => Math.max(...AVG[K].map((v, i) => Math.abs(v - XD[i])));
const meanA = a => a.reduce((s, v) => s + v, 0) / a.length;

/* ---------- formatting ---------- */
const E = v => { if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); if (e >= -2 && e <= 2) return F(v, e >= 1 ? 1 : 2); const m = v / Math.pow(10, e); return F(m, 1) + 'e' + (e < 0 ? '−' + (-e) : e); };
const nf = v => (v < 0 ? '−' : '') + Math.abs(v);
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? 660 : Math.round(Math.max(500, Math.min(600, W * 0.64)));
  return {W, H, nar, pad: nar ? 10 : 24};
}
/* the 8-layer stack: row 0 = input (bottom) … row 8 = layer 8 (top) */
function stack(L) {
  const nar = L.nar, top = nar ? 40 : 46, bot = nar ? 16 : 22;
  const rh = (L.H - top - bot) / (NL + 1);
  const bx = nar ? L.pad + 24 : L.pad + 34, bw = nar ? 60 : 104;
  const hx = bx + bw + (nar ? 10 : 16);
  const hw = nar ? L.W - L.pad - hx - 70 : Math.min(200, L.W * 0.22);
  const sx = hx + hw + (nar ? 66 : 12);
  const cx = nar ? 0 : sx + 84;
  return {top, rh, bx, bw, hx, hw, sx, bh: Math.min(36, rh - 12), y: r => top + (NL - r) * rh, cb: nar ? null : {x: cx + 52, y: top + 26, w: L.W - L.pad - cx - 52 - 110, h: L.H - top - bot - 100}};
}

/* ---------- node builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arrowD = (k, d, c, o, sw) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: sw || 1.8, mk: c || 'ink2', o});
const polyD = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join('');
/* histogram of a [B, D] matrix as one filled path; exact zeros (ReLU) are left out and reported separately */
function histD(M, lo, hi, x, y, w, h, nb = 31) {
  const c = new Array(nb).fill(0);
  for (const r of M) for (const v of r) { if (v === 0) continue; const b = Math.floor((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * nb); c[Math.min(nb - 1, Math.max(0, b))]++; }
  const mx = Math.max(1, ...c), bw = w / nb; let d = '';
  c.forEach((n, i) => { if (!n) return; const bh = Math.max(1.2, n / mx * h); d += `M${(x + i * bw + .6).toFixed(1)} ${(y + h).toFixed(1)}h${(bw - 1.2).toFixed(1)}v${(-bh).toFixed(1)}h${(-(bw - 1.2)).toFixed(1)}Z`; });
  return d || `M${x} ${y + h}h1v-1h-1Z`;
}
/* log-scale line chart of per-row values (rows 0…8) */
function logChart(n, k, bx, series, lo, hi, o = {}) {
  const X = r => bx.x + r / NL * bx.w, Y = v => bx.y + bx.h - (Math.log10(Math.max(v, Math.pow(10, lo))) - lo) / (hi - lo) * bx.h;
  n.push({t: 'path', k: k + 'ax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 8}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: k + 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'});
  for (let e = lo; e <= hi; e += (o.step || 2)) { n.push(line(k + 'g' + e, `M${bx.x} ${Y(Math.pow(10, e))}H${bx.x + bx.w}`, 'line', 1, .9)); n.push(tx(k + 'gl' + e, bx.x - 6, Y(Math.pow(10, e)) + 4, e === 0 ? '1' : '1e' + (e < 0 ? '−' + (-e) : e), 't-sm t-e')); }
  for (let r = 0; r <= NL; r += 2) n.push(tx(k + 'xl' + r, X(r), bx.y + bx.h + 18, r === 0 ? '输入' : '' + r, 't-sm t-c'));
  n.push(tx(k + 'xn', bx.x + bx.w, bx.y + bx.h + 36, o.xn || '层号', 't-sm t-e'));
  n.push(tx(k + 'yn', bx.x - 4, bx.y - 14, o.yn || 'std（对数轴）', 't-sm'));
  series.forEach((s, j) => {
    const rows = s.rows, xs = rows.map(X), ys = rows.map(r => Y(s.v[r]));
    n.push(line(k + 's' + j, polyD(xs, ys), s.c, s.w || 2.4, s.o == null ? 1 : s.o, s.dash));
    rows.forEach((r, i) => n.push(fp(k + 'p' + j + '_' + r, `M${xs[i] - 3.2} ${ys[i]}a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0Z`, s.c, s.o == null ? 1 : s.o)));
    const li = s.at === 'first' ? 0 : xs.length - 1;
    if (s.lab && rows.length) n.push(tx(k + 'sl' + j, xs[li] + (s.lx == null ? 8 : s.lx), ys[li] + (s.ly == null ? 4 : s.ly), s.lab, 't-sm', s.c, s.o == null ? 1 : s.o));
  });
}
/* the column of layer boxes, arrows between them, and the per-row histograms / std labels */
function stackScene(L, t, o) {
  const S = stack(L), n = [], nar = L.nar, up = o.dir !== 'down';
  const shown = r => o.all ? true : up ? t >= (r + .2) / (NL + 1.2) : t >= (NL - r + .2) / (NL + 1.2);
  for (let r = 0; r <= NL; r++) {
    const y = S.y(r), yc = y + S.bh / 2;
    const lab = r === 0 ? (nar ? 'x' : '输入 x') : (nar ? 'h_{' + r + '}' : `第 ${r} 层`);
    const sub = r === 0 ? (nar ? '' : 'N(0, 1)') : (nar ? '' : o.act === 'relu' ? 'ReLU(W·)' : o.act === 'tanh' ? 'tanh(W·)' : 'act(W·)');
    n.push({t: 'box', k: 'b' + r, x: S.bx, y, w: S.bw, h: S.bh, label: lab, lcls: nar ? 't-sm' : 't-mid', sub, fill: r === 0 ? 'x' : (o.boxc || 'x'), tint: r === 0 ? .1 : .14, stroke: r === 0 ? 'x' : (o.boxc || 'x'), rx: 8});
    if (r < NL) {
      const yt = S.y(r + 1) + S.bh, d = up ? `M${S.bx + S.bw / 2} ${y - 2}V${yt + 6}` : `M${S.bx + S.bw / 2 + (nar ? 0 : 0)} ${yt + 2}V${y - 6}`;
      n.push(arrowD('ar' + r, d, up ? 'ink2' : 'o', o.arrO == null ? 1 : o.arrO, 1.6));
    }
    const M = o.mats[r], on = shown(r) && M;
    if (M) {
      const hy = y - 2, hh = S.bh + 4;
      n.push(line('hb' + r, `M${S.hx} ${hy + hh}H${S.hx + S.hw}`, 'line', 1, 1));
      const [lo, hi] = r === 0 && !o.gradRow0 ? [-3, 3] : [o.lo, o.hi];
      n.push(fp('h' + r, histD(M, lo, hi, S.hx, hy, S.hw, hh), r === 0 && !o.gradRow0 ? 'x' : o.col, on ? .9 : 0));
      const showAx = r === 0 || (r === 1 && !o.gradRow0 && (lo !== -3 || hi !== 3));
      n.push(tx('hl' + r, S.hx, hy + hh + 10, nf(lo), 't-sm', null, showAx && on ? .85 : 0));
      n.push(tx('hr' + r, S.hx + S.hw, hy + hh + 10, nf(hi), 't-sm t-e', null, showAx && on ? .85 : 0));
      const sv = o.std[r];
      n.push(tx('sv' + r, nar ? L.W - L.pad : S.sx, yc + 2, (nar ? '' : 'std ') + E(sv), nar ? 't-sm t-e' : 't-mid', sv < 0.05 || sv > 20 ? 'k' : (o.col === 'o' ? 'o' : 'ink'), on ? 1 : 0));
      if (o.zeros && r > 0) n.push(tx('zf' + r, nar ? L.W - L.pad : S.sx, yc + 18, (nar ? '' : '另 ') + Math.round(o.zeros[r] * 100) + '% = 0', 't-sm' + (nar ? ' t-e' : ''), null, on ? 1 : 0));
    }
  }
  return {S, n};
}
/* forward-propagation step for one configuration */
function fwdStep(key, extraRo) {
  const c = CF[key];
  return (L, t) => {
    const lo = c.act === 'relu' ? -0.5 : -1.2, hi = c.act === 'relu' ? 3.5 : 1.2;
    const mats = c.H.slice(); mats[0] = X0;
    const {S, n} = stackScene(L, t, {mats, std: c.hs, lo, hi, col: c.col, act: c.act, boxc: c.col, zeros: c.act === 'relu' ? c.z0 : null});
    const rev = Math.min(NL, Math.floor(t * (NL + 1.2) - .2 + 1e-9));
    n.push(tx('ttl', L.W / 2, L.nar ? 24 : 26, `${c.act === 'relu' ? 'ReLU' : 'tanh'} 网络，${c.name}${L.nar ? '' : '：信号从下往上传'}`, 't-ttl t-c', c.col));
    if (S.cb) {
      const series = [];
      ['small', 'big', 'xav', 'rxav', 'kai'].forEach(k2 => { if (k2 === key) return; if (CF[k2].seen && CF[k2].seen(key)) series.push({v: CF[k2].hs, rows: [...Array(NL + 1).keys()], c: CF[k2].col, o: .28, w: 1.6}); });
      series.push({v: c.hs, rows: [...Array(Math.max(1, rev + 1)).keys()], c: c.col, lab: rev >= NL ? c.name : ''});
      logChart(n, 'ch', S.cb, series, -10, 2, {yn: '每层激活的 std（对数轴）'});
      if (series.length > 1) n.push(tx('ghost', S.cb.x + S.cb.w / 2, S.cb.y + S.cb.h + 58, '淡色线 = 前面几步的配置', 't-sm t-c'));
    }
    const r = Math.max(0, rev);
    return {nodes: n, ro: `第 ${r} 层激活 std = <b>${E(c.hs[r])}</b>${r ? `（上一层 ${E(c.hs[r - 1])}，比值 ${F(c.hs[r] / c.hs[r - 1], 2)}）` : ''}${extraRo ? '。' + extraRo : ''}`};
  };
}
/* which earlier configs to ghost on the chart */
const ORDER = ['small', 'big', 'xav', 'rxav', 'kai'];
ORDER.forEach((k, i) => { CF[k].seen = cur => ORDER.indexOf(cur) > i && (CF[k].act === CF[cur].act || cur === 'kai' || cur === 'rxav'); });

/* backward step */
function bwdStep(key) {
  const c = CF[key];
  return (L, t) => {
    const mats = c.G, lo = -3, hi = 3;
    const {S, n} = stackScene(L, t, {mats, std: c.gs, lo, hi, col: 'o', act: c.act, boxc: c.col, dir: 'down', gradRow0: true});
    const rev = Math.min(NL, Math.floor(t * (NL + 1.2) - .2 + 1e-9)), r = NL - Math.max(0, rev);
    n.push(tx('ttl', L.W / 2, L.nar ? 24 : 26, L.nar ? `反向梯度（${c.name}）` : `反向：梯度从第 8 层往下传（${c.name}）`, 't-ttl t-c', 'o'));
    if (S.cb) {
      const series = [];
      if (key === 'kai') series.push({v: CF.small.gs, rows: [...Array(NL + 1).keys()], c: 'k', o: .45, w: 1.6, lab: 'σ = 0.01', at: 'first', lx: 10, ly: 18});
      const rows = []; for (let q = NL; q >= r; q--) rows.push(q);
      series.push({v: c.gs, rows: rows.reverse(), c: key === 'kai' ? 'v' : 'o', lab: rev >= NL ? c.name : '', at: 'first', ly: key === 'kai' ? -12 : -10});
      logChart(n, 'ch', S.cb, series, -10, 2, {yn: '每层梯度 ∂L/∂h 的 std（对数轴）'});
    }
    return {nodes: n, ro: `∂L/∂h<sub>${r}</sub> 的 std = <b>${E(c.gs[r])}</b>（第 8 层收到的梯度 std = ${E(c.gs[NL])}）`};
  };
}

/* ---------- steps ---------- */
const CODE_MLP = 'h = torch.randn(B, d)              <span class="c"># 输入 N(0,1)</span>\nfor W in Ws:                       <span class="c"># W ~ N(0, σ²)，形状 [d, d]</span>\n    h = act(h @ W.T)\n    hs.append(h)';
const steps = [
{title: '8 层网络，一个 batch 从下往上', dur: 2400, hold: 3000,
 body: '<p>左边是一个 8 层、宽 64 的 MLP，没有归一化、没有残差。一个 batch（128 个样本）从最下面的输入 x 进入，每层做 h = act(W·h)。</p><p>每层右边会画出这一层<b>全部 128 × 64 个激活值的直方图</b>和它们的 std。所有数都是用固定种子的随机矩阵真实算出来的；后面几步只改权重的标准差 σ，随机矩阵本身不变。</p>',
 f: 'Var(y) = n<sub>in</sub> · σ<sub>w</sub><sup>2</sup> · E[x<sup>2</sup>] &nbsp; <span class="n">（每层乘一次）</span>',
 shapes: [['x', '[128, 64]'], ['W_l', '[64, 64]，W ~ σ · N(0, 1)'], ['h_l', '[128, 64]']],
 code: CODE_MLP,
 draw(L, t) {
  const mats = [X0, null, null, null, null, null, null, null, null], std = [stdOf(X0)];
  const {S, n} = stackScene(L, 1, {mats, std, lo: -3, hi: 3, col: 'x', act: 'none', boxc: 'x', all: true, arrO: seg(t, .2, .8)});
  n.push(tx('ttl', L.W / 2, L.nar ? 24 : 26, '8 层 MLP：h = act(W · h)', 't-ttl t-c'));
  if (S.cb) {
    const cx = S.cb.x + S.cb.w / 2 - 20, a = seg(t, .3, .9);
    n.push(tx('k1', cx, S.cb.y + 40, '每过一层，方差乘一个系数：', 't-mid t-c', null, a));
    n.push(tx('k2', cx, S.cb.y + 80, 'n · σ² · (激活函数的系数)', 't-big t-c', 'accent', a));
    n.push(tx('k3', cx, S.cb.y + 128, '系数 0.9：50 层后 0.9 的 50 次方 ≈ 0.005（消失）', 't-sm t-c', 'k', seg(t, .5, 1)));
    n.push(tx('k4', cx, S.cb.y + 152, '系数 1.1：50 层后 1.1 的 50 次方 ≈ 117（爆炸）', 't-sm t-c', 's', seg(t, .5, 1)));
    n.push(tx('k5', cx, S.cb.y + 176, '只有恰好 = 1 才能一路保持', 't-sm t-c', 'v', seg(t, .6, 1)));
  }
  return {nodes: n, ro: `输入 x：128 × 64 个数，std = <b>${F(stdOf(X0), 3)}</b>。接下来固定这 8 个随机矩阵，只改 σ。`};
 }},
{title: 'σ 太小（0.01）：分布塌到 0', dur: 3600, hold: 3200,
 body: '<p>σ = 0.01、宽 64：每层的系数是 (0.01 · √64)² = 0.0064，标准差每层乘约 0.08。tanh 在 0 附近几乎是线性的，救不了它。</p><p>看直方图：横轴固定在 ±1.2，第 1 层已经挤成中间一根细柱，到第 8 层 std 只剩 10<sup>−9</sup> 量级——<b>整层输出都是 0，和输入无关</b>。</p>',
 f: 'std(h<sub>l</sub>) ≈ (σ√n)<sup>l</sup> = 0.08<sup>l</sup>',
 shapes: [['σ', '0.01'], ['σ√n', '0.08']],
 code: 'Ws = [torch.randn(d, d) * 0.01 for _ in range(8)]\n' + CODE_MLP,
 draw: fwdStep('small')},
{title: 'σ 太大（0.2）：tanh 饱和', dur: 3600, hold: 3200,
 body: '<p>σ = 0.2：σ√n = 1.6，进入 tanh 的值有很大一部分落在饱和区，直方图<b>两端（±1 附近）最高</b>，std 卡在 0.63 不再变。宽度更大或 σ 更大时会变成 ±1 两个尖峰（notebook 1.3 节，宽 256）。</p><p>看起来「没消失」，但 tanh′(z) = 1 − tanh²(z) ≈ 0：每个神经元都变成开关，梯度很难通过（对 ReLU 这种无界激活，同样的 σ 则是一路<b>爆炸</b>）。</p>',
 f: 'tanh′(z) = 1 − tanh<sup>2</sup>(z) → 0 &nbsp;（|z| 大时）',
 shapes: [['σ', '0.2'], ['σ√n', '1.6']],
 code: 'Ws = [torch.randn(d, d) * 0.2 for _ in range(8)]\n' + CODE_MLP,
 draw: fwdStep('big')},
{title: 'Xavier（tanh）：方差基本保持', dur: 3600, hold: 3200,
 body: '<p>Xavier / Glorot：σ² = 2 / (n<sub>in</sub> + n<sub>out</sub>) = 2/128，σ = 0.125，σ√n = 1。前向保方差要 n<sub>in</sub>σ² = 1，反向要 n<sub>out</sub>σ² = 1，取调和折中。</p><p>直方图在各层形状接近，std 只是缓慢下降（tanh 离开 0 后斜率小于 1）。右边的灰线是前两种配置，对比很明显。</p>',
 f: 'Var(w) = 2 / (n<sub>in</sub> + n<sub>out</sub>)',
 shapes: [['σ', '√(2/128) = 0.125']],
 code: 'nn.init.xavier_normal_(W)       <span class="c"># std = sqrt(2/(fan_in+fan_out))</span>',
 draw: fwdStep('xav')},
{title: 'ReLU 用 Xavier：每层砍一半', dur: 3600, hold: 3200,
 body: '<p>同样的 σ = 0.125 换成 ReLU：负半轴全变成 0（右边的「另 50% = 0」），保留下来的二阶矩只有一半。</p><p>于是 E[h²] 每层乘 n σ² / 2 = 0.5，std 每层约 ×0.7，第 8 层只剩第 1 层的约 1/12。50 层就是 0.5<sup>50</sup> ≈ 10<sup>−15</sup>（notebook 1.2 节）。</p>',
 f: 'E[ReLU(z)<sup>2</sup>] = ½ · Var(z)',
 shapes: [['σ', '0.125'], ['n σ² / 2', '0.5']],
 code: 'h = torch.relu(h @ W.T)   <span class="c"># 一半的值被置 0</span>',
 draw: fwdStep('rxav')},
{title: 'Kaiming（ReLU）：乘 2 补回来', dur: 3600, hold: 3200,
 body: '<p>He et al. 2015：既然 ReLU 砍掉一半，就让 Var(w) = <b>2</b> / n<sub>in</sub>，σ = √(2/64) = 0.177。每层二阶矩乘 ½ · n · 2/n = 1。</p><p>8 层后激活的 std 仍和第 1 层一个量级；每层仍有约一半恰好为 0（直方图里没画这根尖峰，数字写在右边）。</p>',
 f: '½ · n<sub>in</sub> · Var(w) = 1 &nbsp;⇒&nbsp; Var(w) = 2 / n<sub>in</sub>',
 shapes: [['σ', '√(2/64) = 0.177'], ['gain', 'calculate_gain("relu") = √2']],
 code: 'nn.init.kaiming_normal_(W, mode="fan_in",\n                        nonlinearity="relu")',
 draw: fwdStep('kai')},
{title: '五种初始化放在一起', dur: 2600, hold: 3400,
 body: '<p>同一组随机矩阵、只改 σ 和激活函数，第 8 层的 std 从 10<sup>−9</sup> 到 1 跨了 9 个数量级。</p><p>纵轴是对数轴：<b>一条直线 = 指数级变化</b>，斜率就是每层的系数。网络再深（50 层、100 层），差距只会按斜率继续拉开。</p>',
 f: 'log std(h<sub>l</sub>) ≈ l · log(每层系数)',
 shapes: [['横轴', '层号 0…8'], ['纵轴', 'std（log10）']],
 code: '<span class="c"># notebook 1.2 节：50 层版本</span>\nRES = {(a, s): deep_mlp(ACTS[a], s) for ...}',
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = nar ? {x: L.pad + 46, y: 80, w: L.W - 2 * L.pad - 60, h: L.H - 260} : {x: L.pad + 70, y: 70, w: L.W * .56, h: L.H - 150};
  const keys = ORDER, rows = [...Array(NL + 1).keys()];
  logChart(n, 'ch', bx, keys.map((k, i) => ({v: CF[k].hs, rows: rows.filter(r => r <= Math.floor(seg(t, i * .1, i * .1 + .5) * NL + .001)), c: CF[k].col})), -10, 2, {yn: '每层激活的 std（对数轴）'});
  n.push(tx('ttl', L.W / 2, nar ? 24 : 30, '8 层后：std 跨了 9 个数量级', 't-ttl t-c'));
  const lx = nar ? L.pad + 10 : bx.x + bx.w + 50, ly0 = nar ? bx.y + bx.h + 60 : bx.y + 20;
  keys.forEach((k, i) => {
    const y = ly0 + i * (nar ? 22 : 50), a = seg(t, .6, 1);
    n.push(fp('lg' + i, rp(lx, y - 9, 14, 10, 2), CF[k].col, a));
    n.push(tx('lt' + i, lx + 22, y, `${CF[k].act === 'relu' ? 'ReLU' : 'tanh'} ${CF[k].name}`, 't-sm', null, a));
    n.push(tx('lv' + i, nar ? L.W - L.pad - 10 : lx + 22, nar ? y : y + 19, '第 8 层 std ' + E(CF[k].hs[NL]), nar ? 't-sm t-e' : 't-sm', CF[k].col, a));
  });
  return {nodes: n, ro: '第 8 层激活 std：' + keys.map(k => `${CF[k].name}（${CF[k].act}）<b>${E(CF[k].hs[NL])}</b>`).join('，')};
 }},
{title: '反向：σ 太小时梯度消失', dur: 3600, hold: 3200,
 body: '<p>现在让第 8 层收到一个 std = 1 的梯度（固定的随机矩阵 R），看它<b>从上往下</b>传回去。每往下一层：先乘 tanh′(z)，再乘 Wᵀ。</p><p>σ = 0.01 时每层又是 ×0.08：传到输入时梯度只剩 10<sup>−9</sup> 量级。<b>前面几层的权重收不到梯度，等于没在训练。</b></p>',
 f: '∂L/∂h<sub>l−1</sub> = ( ∂L/∂h<sub>l</sub> ⊙ act′(z<sub>l</sub>) ) · W<sub>l</sub>',
 shapes: [['∂L/∂h_8', 'R：[128, 64]，std 1'], ['∂L/∂h_l', '[128, 64]']],
 code: '(hs[-1] * R).sum().backward()     <span class="c"># ∂L/∂h_8 = R</span>\nh.retain_grad()                   <span class="c"># 每层都保留 .grad</span>',
 draw: bwdStep('small')},
{title: '反向：Kaiming 时梯度一路保持', dur: 3600, hold: 3200,
 body: '<p>同样的反传，换成 ReLU + Kaiming：每层梯度的 std 都在 1 附近（ReLU′ 只是把一半位置置 0，Kaiming 的 2 正好补回来）。</p><p>右边的灰线是上一步 σ = 0.01 的梯度。<b>初始化同时决定了前向信号和反向梯度</b>；He 2015 指出，只要前向保住了，反向的总缩放只差一个与深度无关的常数（n<sub>out</sub>/n<sub>in</sub> 的乘积）。</p>',
 f: '½ · n<sub>out</sub> · Var(w) = 1 &nbsp;<span class="n">（mode="fan_out" 版本）</span>',
 shapes: [['ReLU′(z)', '1（z > 0）或 0']],
 code: 'nn.init.kaiming_normal_(W, mode="fan_out",\n                        nonlinearity="relu")',
 draw: bwdStep('kai')},
{title: '加残差：梯度走直通路', dur: 3600, hold: 3400,
 body: '<p>还是 σ = 0.01 的 tanh 层，但改成 <b>h<sub>l</sub> = h<sub>l−1</sub> + tanh(W h<sub>l−1</sub>)</b>。左边彩色的弯箭头就是恒等路径。</p><p>反传时 ∂h<sub>l</sub>/∂h<sub>l−1</sub> = I + (…)，里面<b>永远有一个单位阵</b>：不管分支多弱，梯度都能原样传下去。右边：无残差时输入处的梯度是 10<sup>−9</sup> 量级，有残差时仍约等于 1。</p>',
 f: '∂h<sub>L</sub>/∂h<sub>l</sub> = ∏ ( I + ∂f<sub>k</sub>/∂h ) = I + Σ ∂f<sub>k</sub>/∂h + …',
 shapes: [['分支 f', 'tanh(W · h)，σ = 0.01']],
 code: 'h = h + blk(h) if residual else blk(h)\n<span class="c"># notebook 4.2 节：50 层有 / 无残差</span>',
 draw(L, t) {
  const mats = RES.G, {S, n} = stackScene(L, t, {mats, std: RES.gs, lo: -3, hi: 3, col: 'o', act: 'tanh', boxc: 'x', dir: 'down', gradRow0: true});
  const a = seg(t, 0, .25);
  for (let r = 0; r < NL; r++) {
    const y0 = S.y(r) + S.bh / 2, y1 = S.y(r + 1) + S.bh / 2, xl = S.bx - (L.nar ? 6 : 8), xc = S.bx - (L.nar ? 18 : 26);
    n.push(arrowD('sk' + r, `M${xl} ${y1}C${xc} ${y1},${xc} ${y0},${xl - 2} ${y0}`, 'accent', a, 2.2));
  }
  if (!L.nar) n.push(tx('skl', S.bx - 30, S.y(0) + S.bh + 18, '↑ 恒等路径（梯度直通）', 't-sm', 'accent', a));
  n.push(tx('ttl', L.W / 2, L.nar ? 24 : 26, '残差：h ← h + tanh(W·h)，σ = 0.01', 't-ttl t-c', 'accent'));
  if (S.cb) {
    const rev = Math.min(NL, Math.floor(t * (NL + 1.2) - .2 + 1e-9)), rows = []; for (let q = NL; q >= NL - Math.max(0, rev); q--) rows.push(q);
    logChart(n, 'ch', S.cb, [{v: CF.small.gs, rows: [...Array(NL + 1).keys()], c: 'k', o: .45, w: 1.8, lab: '无残差', at: 'first', lx: 10, ly: 18}, {v: RES.gs, rows: rows.reverse(), c: 'accent', lab: rev >= NL ? '有残差' : '', at: 'first', ly: -12}], -10, 2, {yn: '每层梯度的 std（对数轴）'});
  }
  return {nodes: n, ro: `输入处梯度 std：无残差 <b>${E(CF.small.gs[0])}</b>，有残差 <b>${E(RES.gs[0])}</b>（分支和权重完全相同，只多了「+ h」）`};
 }},
{title: '代价：残差流越加越大', dur: 3400, hold: 3600,
 body: '<p>残差流是一路<b>加</b>上去的：x<sub>L</sub> = x<sub>0</sub> + Σ f<sub>l</sub>。各子层输出近似独立时，每加一层方差多一份，范数按 √l 增长。</p><p>这里模拟 24 个 Pre-LN block（每个 2 次残差相加），灰色是原样，蓝色是把写回残差流的投影乘 <b>1/√(2·24)</b>（GPT-2 §2.3）。缩放后总共只多加一份方差，与深度无关。</p>',
 f: 'Var(x<sub>N</sub>) ≈ Var(x<sub>0</sub>) + N · v &nbsp;→&nbsp; × 1/√N 后 ≈ Var(x<sub>0</sub>) + v',
 shapes: [['x', '[32 token, 64]'], ['f', 'W₂ · ReLU(W₁ · RMSNorm(x))'], ['N', '2 × 24 = 48 次残差相加']],
 code: 'def scale_residual_proj_(model, n_layer):\n    for name, p in model.named_parameters():\n        if name.endswith(("o_proj.weight",\n                          "down_proj.weight")):\n            p.data.mul_(1 / math.sqrt(2 * n_layer))',
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = nar ? {x: L.pad + 40, y: 90, w: L.W - 2 * L.pad - 50, h: L.H - 250} : {x: L.pad + 60, y: 80, w: L.W - 2 * L.pad - 90, h: L.H - 170};
  const ymax = Math.ceil(SN0[NB] / 10) * 10, Y = v => bx.y + bx.h - v / ymax * bx.h, cw = bx.w / (NB + 1), bw = Math.max(2, cw * .36);
  n.push({t: 'path', k: 'ax', d: `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w + 8}`, cls: 'arr', mk: 'ink2'});
  n.push({t: 'path', k: 'ay', d: `M${bx.x} ${bx.y + bx.h}V${bx.y - 10}`, cls: 'arr', mk: 'ink2'});
  for (let v = 0; v <= ymax; v += 10) { n.push(line('g' + v, `M${bx.x} ${Y(v)}H${bx.x + bx.w}`, 'line', 1, .9)); n.push(tx('gl' + v, bx.x - 6, Y(v) + 4, '' + v, 't-sm t-e')); }
  for (let l = 0; l <= NB; l++) {
    const cx = bx.x + (l + .5) * cw, a0 = ease(seg(t, l / NB * .5, l / NB * .5 + .2)), a1 = ease(seg(t, .45 + l / NB * .4, .55 + l / NB * .4));
    n.push(fp('b0' + l, rp(cx - bw - .5, Y(0), bw, Y(SN0[l] * a0) - Y(0), 2), 'neg', .75));
    n.push(fp('b1' + l, rp(cx + .5, Y(0), bw, Y(SN1[l] * a1) - Y(0), 2), 'q', .9));
    if (l % (nar ? 6 : 4) === 0) n.push(tx('xl' + l, cx, bx.y + bx.h + 18, '' + l, 't-sm t-c'));
  }
  n.push(tx('xn', bx.x + bx.w, bx.y + bx.h + 36, 'block 序号（0 = embedding）', 't-sm t-e'));
  n.push(tx('yn', bx.x - 4, bx.y - 16, '残差流平均范数 ‖x‖', 't-sm'));
  n.push(tx('ttl', L.W / 2, nar ? 24 : 30, '24 个 Pre-LN block 的初始残差流', 't-ttl t-c'));
  const ly = nar ? bx.y + bx.h + 66 : bx.y + 6, lx = nar ? L.pad + 10 : bx.x + 20;
  n.push(fp('l0', rp(lx, ly - 9, 14, 10, 2), 'neg', .75)); n.push(tx('l0t', lx + 22, ly, `原样：${F(SN0[0], 1)} → ${F(SN0[NB], 1)}（×${F(SN0[NB] / SN0[0], 1)}）`, 't-sm'));
  n.push(fp('l1', rp(lx, ly + 15, 14, 10, 2), 'q', seg(t, .45, .6))); n.push(tx('l1t', lx + 22, ly + 24, `× 1/√48：${F(SN1[0], 1)} → ${F(SN1[NB], 1)}（×${F(SN1[NB] / SN1[0], 2)}）`, 't-sm', 'q', seg(t, .45, .6)));
  return {nodes: n, ro: `第 24 个 block 后：原样 ‖x‖ = <b>${F(SN0[NB], 1)}</b>（理论 ${F(SN0[0], 1)} × √49 ≈ ${F(SN0[0] * 7, 1)}），缩放后 <b>${F(SN1[NB], 1)}</b>（理论 × √2 ≈ ${F(SN1[0] * Math.SQRT2, 1)}）。Pre-LN 结构最后要加 final norm，就是因为残差流会这样长大。`};
 }},
{title: 'Dropout：随机置零，再乘 1/(1−p)', dur: 3600, hold: 3600,
 body: '<p>取 Xavier-tanh 网络第 4 层、第 0 个样本的前 16 个激活。训练时每个神经元以 <b>p = 0.25</b> 的概率被置 0（第二行的掩码，0 = 丢弃）。</p><p>保留下来的值<b>除以 (1 − p) = 0.75</b>，即乘 1.33：这样每个位置的期望保持不变，推理时 dropout 直接是恒等，不用改权重（inverted dropout）。</p>',
 f: 'y<sub>i</sub> = m<sub>i</sub> · x<sub>i</sub> / (1 − p), &nbsp; m<sub>i</sub> ∼ Bernoulli(1 − p)',
 shapes: [['x', '[16]'], ['m', '[16]，0 / 1'], ['p', '0.25']],
 code: 'def inverted_dropout(x, p, training=True):\n    if not training or p == 0:\n        return x\n    mask = torch.empty_like(x).bernoulli_(1 - p)\n    return x * mask / (1 - p)',
 draw(L, t) { return dropScene(L, t, false); }},
{title: '期望不变；eval 时关掉', dur: 4200, hold: 3800,
 body: '<p>一次 dropout 的输出很「吵」：每个位置要么 0，要么放大 1.33 倍（方差多 p/(1−p) 倍）。但对很多次独立的掩码取平均，结果收敛回 x 本身——<b>E[y] = x</b>。</p><p>推理时 <b>model.eval()</b>：dropout 原样返回 x。忘了切 eval，评估结果就带着这份噪声、每次都不一样（notebook 6.3 节）。大模型预训练数据大约只过一遍，通常干脆 p = 0（PaLM、MiniMind）。</p>',
 f: 'E[y<sub>i</sub>] = (1 − p) · x<sub>i</sub> / (1 − p) = x<sub>i</sub>',
 shapes: [['平均次数 K', '1 → 10 → 100 → 1000 → 10000']],
 code: 'model.train()   <span class="c"># dropout 生效</span>\nmodel.eval()    <span class="c"># dropout = 恒等</span>\nnn.Dropout(0.3).eval()(x) is x   <span class="c"># 原样返回</span>',
 draw(L, t) { return dropScene(L, t, true); }}
];

function dropScene(L, t, avg) {
  const n = [], nar = L.nar, per = nar ? 8 : 16;
  const cs = nar ? Math.min(42, (L.W - 2 * L.pad - 56) / 8) : Math.min(46, (L.W - 2 * L.pad - 120) / 16);
  const gw = per * cs, x0 = nar ? L.pad + 50 : (L.W - gw) / 2 + 40;
  const pos = (i, j) => [j % per, Math.floor(j / per)];
  const rowsH = (16 / per) * cs, gap = nar ? 44 : 50;
  const y0 = nar ? 74 : 92;
  const yA = y0, yB = yA + rowsH + gap, yC = yB + rowsH + gap, yD = yC + rowsH + gap;
  const mk = (k, y, data, kind, lab, extra = {}) => Object.assign({t: 'mat', k, x: x0, y, cs, data: [data], kind, vmax: 1.4, dec: 2, pos, name: lab}, extra);
  const rl = (k, y, s, c) => tx(k, x0 - 12, y + rowsH / 2 + 5, s, 't-mid t-e', c);
  n.push(mk('mx', yA, XD, 'x', 'x')); n.push(rl('rx', yA, 'x'));
  if (!avg) {
    const a = seg(t, .15, .5), b = seg(t, .5, .9);
    n.push(mk('mm', yB, MASK.map(v => v), 'v', 'm', {vmax: 1, dec: 0, op: () => a})); n.push(rl('rm', yB, 'm', 'v'));
    n.push(mk('my', yC, YD, 'o', 'y', {op: () => b})); n.push(rl('ry', yC, 'y', 'o'));
    const zx = [];
    MASK.forEach((m, j) => { if (!m) { const p = pos(0, j); n.push({t: 'path', k: 'xx' + j, d: `M${x0 + p[0] * cs + 6} ${yC + p[1] * cs + 6}L${x0 + (p[0] + 1) * cs - 6} ${yC + (p[1] + 1) * cs - 6}M${x0 + (p[0] + 1) * cs - 6} ${yC + p[1] * cs + 6}L${x0 + p[0] * cs + 6} ${yC + (p[1] + 1) * cs - 6}`, cls: 'pth', stroke: 'k', sw: 2, o: b * .8}); zx.push(j); } });
    const ty = yD + 6;
    n.push(tx('n1', L.W / 2, ty, `保留的位置乘 1/(1−p) = ${F(1 / (1 - P), 3)}；被丢弃 ${MASK.length - MASK.reduce((s, v) => s + v, 0)} 个（红叉）`, 't-sm t-c', null, b));
    n.push(tx('n2', L.W / 2, ty + 22, `这一次：mean(x) = ${F(meanA(XD), 3)}，mean(y) = ${F(meanA(YD), 3)}`, 't-sm t-c', null, b));
    n.push(tx('ttl', L.W / 2, nar ? 24 : 30, 'inverted dropout，p = 0.25', 't-ttl t-c'));
    return {nodes: n, ro: `x 的 16 个值来自 Xavier-tanh 网络第 4 层；掩码丢掉了第 ${MASK.map((m, j) => m ? null : j).filter(v => v != null).join('、')} 个。y = x · m / 0.75。`};
  }
  const Ks = [1, 10, 100, 1000, 10000], ki = Math.min(Ks.length - 1, Math.floor(seg(t, .05, .8) * Ks.length + 1e-9)), K = Ks[ki];
  n.push(mk('my', yB, AVG[K], 'o', `平均 ${K} 次`)); n.push(rl('ry', yB, nar ? '平均' : `平均（K=${K}）`, 'o'));
  const e = seg(t, .82, 1);
  n.push(mk('me', yC, XD, 'v', 'eval', {op: () => e})); n.push(rl('re', yC, nar ? 'eval' : 'eval：y = x', 'v'));
  n.push(tx('n1', L.W / 2, yD + 6, `对 K 个独立掩码取平均：max |平均 − x| = ${F(maxDev(K), 3)}`, 't-sm t-c', 'o'));
  n.push(tx('n2', L.W / 2, yD + 28, 'K 每 ×100，误差约 ÷10（1/√K）', 't-sm t-c', null, seg(t, .5, .8)));
  n.push(tx('ttl', L.W / 2, nar ? 24 : 30, '对很多次掩码取平均 → 回到 x', 't-ttl t-c'));
  return {nodes: n, ro: `K = ${K}：max |平均 − x| = <b>${F(maxDev(K), 4)}</b>（K = 1 时 ${F(maxDev(1), 3)}，K = 10000 时 ${F(maxDev(10000), 4)}）。eval 模式下 y 与 x 逐元素相同。`};
}

const PL = VZ.player({steps, layout, state: {}});
