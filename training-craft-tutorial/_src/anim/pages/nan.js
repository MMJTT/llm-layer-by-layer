/* ---------- fp16 rounding (IEEE 754 half, round to nearest) ---------- */
function h16(x) {
  if (!Number.isFinite(x)) return x;
  const a = Math.abs(x); if (a === 0) return 0;
  if (a >= 65520) return x > 0 ? Infinity : -Infinity;      /* 65504 + half an ulp rounds up to inf */
  if (a <= 2 ** -25) return 0;                               /* below half of the smallest subnormal */
  let e = Math.floor(Math.log2(a)); if (e < -14) e = -14;    /* subnormals share exponent -14 */
  const q = 2 ** (e - 10); return Math.sign(x) * Math.round(a / q) * q;
}
const LNMAX = Math.log(65504);                               /* 11.09: exp overflows in fp16 above this */

/* ---------- tiny net: x[4,4] -> L1 relu(xW1) [4,6] -> L2 relu(.W2) [4,6] -> L3 z = .W3 [4,4] -> L4 naive softmax -> CE ---------- */
const NB = 4, DI = 4, DH = 6, DO = 4, LR = 0.5;
const isN = Number.isNaN;
const relu = v => (v > 0 || isN(v) ? v : 0);                  /* torch.relu(nan) = nan */
function fwd(P, X, Y) {                                      /* every op's output is rounded to fp16 */
  const R = M => M.map(r => r.map(h16));
  const a1 = R(matmul(X, P.W1)), h1 = a1.map(r => r.map(relu));
  const a2 = R(matmul(h1, P.W2)), h2 = a2.map(r => r.map(relu));
  const z = R(matmul(h2, P.W3));
  const ez = z.map(r => r.map(v => h16(Math.exp(v))));
  const sm = ez.map(r => h16(r.reduce((a, b) => a + b, 0)));
  const p = ez.map((r, i) => r.map(v => h16(v / sm[i])));
  const li = p.map((r, i) => -Math.log(r[Y[i]]));
  return {a1, h1, a2, h2, z, ez, sm, p, li, loss: li.reduce((a, b) => a + b, 0) / NB};
}
function bwd(P, X, Y, Fw) {                                  /* plain float64 arithmetic; NaN propagates like IEEE */
  const dz = Fw.p.map((r, i) => r.map((v, j) => (v - (j === Y[i] ? 1 : 0)) / NB));
  const dW3 = matmul(T(Fw.h2), dz);
  const da2 = matmul(dz, T(P.W3)).map((r, i) => r.map((g, j) => (Fw.a2[i][j] > 0 ? g : 0)));   /* ReLU backward = where(a > 0, g, 0) */
  const dW2 = matmul(T(Fw.h1), da2);
  const da1 = matmul(da2, T(P.W2)).map((r, i) => r.map((g, j) => (Fw.a1[i][j] > 0 ? g : 0)));
  const dW1 = matmul(T(X), da1);
  return {dz, dW3, dW2, dW1, da2, da1};
}
const r0 = RNG(7);
const P0 = {W1: randM(r0, DI, DH, 0.6), W2: randM(r0, DH, DH, 0.5), W3: randM(r0, DH, DO, 0.5)};
const WT = randM(r0, DI, DO, 1);
const X = randM(r0, NB, DI, 1);
const Y = matmul(X, WT).map(r => r.indexOf(Math.max(...r)));           /* labels from a random linear teacher */
const upd = (P, G) => ({W1: P.W1.map((r, i) => r.map((w, j) => w - LR * G.dW1[i][j])), W2: P.W2.map((r, i) => r.map((w, j) => w - LR * G.dW2[i][j])), W3: P.W3.map((r, i) => r.map((w, j) => w - LR * G.dW3[i][j]))});
const hasNaN = M => M.flat().some(isN);
let PC = P0, CR = -1; const TRAJ = [], LOSS = [];
for (let s = 0; s < 200; s++) {
  const Fw = fwd(PC, X, Y);
  TRAJ.push(Math.max(...Fw.z.flat().map(Math.abs))); LOSS.push(Fw.loss);
  if (hasNaN(Fw.p)) { CR = s; break; }
  PC = upd(PC, bwd(PC, X, Y, Fw));
}
const F0 = fwd(P0, X, Y);                                    /* step 0, healthy */
const FC = fwd(PC, X, Y);                                    /* crash step */
const GC = bwd(PC, X, Y, FC);
const PN = upd(PC, GC);                                      /* after optimizer.step */
const FN = fwd(PN, X, Y);                                    /* the next forward */
const RB = FC.p.findIndex(r => r.some(isN));                 /* the sample that breaks */
const ZR = FC.z[RB], ER = FC.ez[RB], SR = FC.sm[RB], PR = FC.p[RB];
const ZMAX = Math.max(...ZR), ZS = ZR.map(v => h16(v - ZMAX)), ES = ZS.map(v => h16(Math.exp(v)));
const SS = h16(ES.reduce((a, b) => a + b, 0)), PS = ES.map(v => h16(v / SS));
const JINF = ER.findIndex(v => v === Infinity);
const nanFrac = M => M.flat().filter(isN).length / M.flat().length;
const maxFin = M => { const v = M.flat().filter(Number.isFinite).map(Math.abs); return v.length ? Math.max(...v) : NaN; };
const activeR = r => r.filter(v => v > 0).length;

/* ---------- deeper toy for the gradient-norm heatmap: 12-layer tanh / sigmoid MLP, width 16, batch 32 ---------- */
const DL = 12, DW = 16, DB = 32;
function deep(cfg) {
  const r = RNG(3);
  const gm = (n, m, sd) => Array.from({length: n}, () => Array.from({length: m}, () => gauss(r) * sd));
  const Xd = gm(DB, DW, 1), Wt = gm(DW, 1, 1 / Math.sqrt(DW));
  const Yd = Xd.map(x => Math.sin(2 * x.reduce((s, v, j) => s + v * Wt[j][0], 0)));
  const W = []; for (let l = 0; l < DL; l++) W.push(gm(DW, DW, cfg.gain / Math.sqrt(DW)));
  const Wo = gm(DW, 1, 1 / Math.sqrt(DW));
  const f = cfg.act === 'sig' ? (z => 1 / (1 + Math.exp(-z))) : Math.tanh;
  const df = cfg.act === 'sig' ? (h => h * (1 - h)) : (h => 1 - h * h);
  const rows = [], losses = []; let g0 = null;
  for (let s = 0; s < cfg.steps; s++) {
    const H = [Xd];
    for (let l = 0; l < DL; l++) H.push(H[l].map(h => W[l][0].map((_, j) => { let a = 0; for (let k = 0; k < DW; k++) a += h[k] * W[l][k][j]; return f(a); })));
    const out = H[DL].map(h => h.reduce((a, v, k) => a + v * Wo[k][0], 0));
    const e = out.map((o, b) => 2 * (o - Yd[b]) / DB);
    losses.push(out.reduce((a, o, b) => a + (o - Yd[b]) ** 2, 0) / DB);
    let G = H[DL].map((_, b) => Wo.map(w => e[b] * w[0]));
    const gWo = Wo.map((_, k) => H[DL].reduce((a, h, b) => a + h[k] * e[b], 0));
    const gW = Array(DL);
    for (let l = DL - 1; l >= 0; l--) {
      const dz = G.map((g, b) => g.map((v, j) => v * df(H[l + 1][b][j])));
      gW[l] = W[l].map((_, k) => W[l][0].map((_, j) => H[l].reduce((a, h, b) => a + h[k] * dz[b][j], 0)));
      G = dz.map(d => W[l].map(wk => wk.reduce((a, w, j) => a + w * d[j], 0)));
    }
    if (s === 0) g0 = gW;
    const nrm = gW.map(g => Math.sqrt(g.flat().reduce((a, v) => a + v * v, 0)));
    const tot = Math.sqrt(nrm.reduce((a, v) => a + v * v, 0) + gWo.reduce((a, v) => a + v * v, 0));
    const c = cfg.clip ? Math.min(1, cfg.clip / (tot + 1e-6)) : 1;        /* clip_grad_norm_: coef = max_norm / (total + 1e-6) */
    rows.push({n: nrm.map(v => v * c), tot});
    for (let l = 0; l < DL; l++) W[l] = W[l].map((row, k) => row.map((w, j) => w - cfg.lr * c * gW[l][k][j]));
    for (let k = 0; k < DW; k++) Wo[k][0] -= cfg.lr * c * gWo[k];
  }
  return {rows, losses, g0};
}
const NS = 40;
const HX = deep({act: 'tanh', gain: 4, lr: 0.02, steps: NS});            /* exploding */
const HC = deep({act: 'tanh', gain: 4, lr: 0.02, steps: NS, clip: 1});   /* same, clipped (post-clip norms) */
const HG = deep({act: 'tanh', gain: 1, lr: 0.02, steps: NS});            /* sane init */
const HS = deep({act: 'sig', gain: 1, lr: 0, steps: 1});                 /* vanishing: sigmoid, for the fp16 histogram */
const GABS = HS.g0.flat(2).map(Math.abs).filter(v => v > 0);
const GLOG = GABS.map(Math.log10);
const fate = v => (v <= 2 ** -25 ? 0 : v < 2 ** -14 ? 1 : v >= 65520 ? 3 : 2);   /* 0 → zero, 1 subnormal, 2 normal, 3 inf */
const fateFr = S => { const c = [0, 0, 0, 0]; GABS.forEach(v => c[fate(v * S)]++); return c.map(x => x / GABS.length); };
const pct = (v, d = 1) => F(100 * v, d) + '%';
const sci = v => { if (!Number.isFinite(v)) return isN(v) ? 'NaN' : (v > 0 ? '∞' : '−∞'); if (v === 0) return '0'; const a = Math.abs(v), sg = v < 0 ? '−' : '';
  if (a >= 1e5 || a < 1e-3) { const e = Math.floor(Math.log10(a)); return sg + (a / 10 ** e).toFixed(1) + 'e' + (e < 0 ? '−' : '') + Math.abs(e); }
  if (a >= 100) return sg + a.toFixed(0); if (a >= 10) return sg + a.toFixed(2); return sg + a.toFixed(3); };
const lmax = H => H.rows.map(r => Math.max(...r.n));

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? 640 : Math.round(Math.max(500, Math.min(580, W * 0.62)));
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
const arrowD = (k, d, c, o) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: 1.8, mk: c || 'ink2', o});
const ring = (k, cx, cy, rx, ry, c, o) => ({t: 'path', k, d: `M${cx - rx} ${cy}a${rx} ${ry} 0 1 0 ${2 * rx} 0a${rx} ${ry} 0 1 0 ${-2 * rx} 0Z`, cls: 'pth', stroke: c, sw: 3, o});
const polyD = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join('');
function plot(k, bx, xr, yr, o = {}) {
  const Xf = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Yf = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${Yf(yr[0])}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${Yf(yr[0])}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${Xf(v)} ${Yf(yr[0])}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, Xf(v), Yf(yr[0]) + 20, o.xf ? o.xf(v) : F(v, 0), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Yf(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Yf(v) + 5, o.yf ? o.yf(v) : F(v, 0), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, Yf(yr[0]) - 10, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 4, o.yn, 't-sm'));
  return {X: Xf, Y: Yf, n};
}
/* a matrix drawn as small coloured squares: NaN → vermilion, ±inf → berry, otherwise tinted by |v| / vmax */
function cells(n, k, x0, y0, cs, M, kind, vmax, o = 1) {
  M.forEach((row, i) => row.forEach((v, j) => {
    let c = kind, a;
    if (isN(v)) { c = 'k'; a = 1; } else if (!Number.isFinite(v)) { c = 's'; a = 1; }
    else { a = 0.1 + 0.9 * Math.min(1, Math.abs(v) / vmax); if (v < 0) c = 'x'; }
    n.push(fp(k + i + '_' + j, rp(x0 + j * cs + 1, y0 + i * cs + 1, cs - 2, cs - 2, 3), c, a * o));
  }));
}
/* one big cell with its number written inside */
function bigCell(n, k, x, y, w, h, v, kind, o = 1, fmtf = sci) {
  let c = kind, a, tc = null;
  if (isN(v)) { c = 'k'; a = 1; tc = 'lt'; } else if (!Number.isFinite(v)) { c = 's'; a = 1; tc = 'lt'; }
  else a = 0.16;
  n.push(fp(k + 'r', rp(x, y, w, h, 6), c, a * o));
  n.push(line(k + 'b', rp(x, y, w, h, 6), c, 1.4, 0.7 * o));
  n.push(tx(k + 't', x + w / 2, y + h / 2 + 5, fmtf(v), 't-mid t-c', tc, o));
}

/* ---------- the pipeline view (steps 1, 7, 8) ---------- */
const COLS = [{m: 'X', name: 'x', sub: '输入', kind: 'x'}, {m: 'h1', name: 'L1', sub: 'Linear+ReLU', kind: 'q'}, {m: 'h2', name: 'L2', sub: 'Linear+ReLU', kind: 'q'},
  {m: 'z', name: 'L3', sub: 'Linear', kind: 'q'}, {m: 'p', name: 'L4', sub: 'softmax', kind: 'q'}];
const MLAB = ['x', 'h1', 'h2', 'z（logits）', 'p'];
function pipeGeo(L) {
  const nar = L.nar, out = [];
  if (!nar) {
    const cs = L.W >= 1000 ? 26 : L.W >= 860 ? 24 : L.W >= 740 ? 20 : 16;
    const ws = [4, 6, 6, 4, 4].map(c => Math.max(c * cs, 84)), lw = 72;
    const gap = (L.W - 2 * L.pad - ws.reduce((a, b) => a + b, 0) - lw) / 5;
    const by = Math.round((L.H - (119 + 4 * cs)) / 2 + 6);
    let x = L.pad;
    ws.forEach((w, i) => { const nc = [4, 6, 6, 4, 4][i]; out.push({bx: x, by, bw: w, bh: 46, gx: x + (w - nc * cs) / 2, gy: by + 76, cs, nc, sx: x + w / 2, sy: by + 76 + 4 * cs + 24, anchor: 't-sm t-c'}); x += w + gap; });
    return {cols: out, loss: {x, y: by + 76 + 2 * cs - 26, w: lw, h: 52}, cs, nar};
  }
  const cs = 18, rowH = 4 * cs + 26, y0 = 54;
  for (let i = 0; i < 5; i++) {
    const nc = [4, 6, 6, 4, 4][i], gy = y0 + i * rowH;
    out.push({bx: L.pad, by: gy + 2 * cs - 23, bw: 98, bh: 46, gx: L.pad + 112, gy, cs, nc, sx: L.pad + 112 + 6 * cs + 12, sy: gy + 2 * cs - 4, anchor: 't-sm'});
  }
  return {cols: out, loss: {x: L.pad, y: y0 + 5 * rowH - 4, w: 98, h: 46}, cs, nar};
}
function pipeline(L, n, Fw, opt = {}) {
  const g = pipeGeo(L), mats = [X, Fw.h1, Fw.h2, Fw.z, Fw.p];
  g.cols.forEach((c, i) => {
    const o = opt.op ? opt.op(i) : 1, C = COLS[i];
    const st = opt.stroke && opt.stroke(i);
    n.push({t: 'box', k: 'pb' + i, x: c.bx, y: c.by, w: c.bw, h: c.bh, label: C.name, lcls: 't-ttl', sub: opt.sub ? opt.sub(i) : C.sub, fill: st || C.kind, tint: st ? .16 : .07, stroke: st || C.kind, sw: st ? 2.5 : 1.5, o});
    const M = mats[i], vm = i === 4 ? 1 : Math.max(1e-6, maxFin(M) || 1);
    cells(n, 'pc' + i + '_', c.gx, c.gy, c.cs, M, C.kind, vm, o);
    if (!g.nar) n.push(tx('pm' + i, c.sx, c.gy - 8, MLAB[i], 't-sm t-c', null, o));
    const s1 = opt.stat ? opt.stat(i, M) : statTxt(M, i);
    n.push(tx('ps' + i, c.sx, c.sy, s1[0], c.anchor, s1[2] || null, o));
    if (s1[1]) n.push(tx('pt' + i, c.sx, c.sy + 19, s1[1], c.anchor, s1[3] || null, o));
    if (i < 4) {
      const d = g.cols[i + 1];
      const ad = g.nar ? `M${c.bx + c.bw / 2} ${c.by + c.bh + 4}L${d.bx + d.bw / 2} ${d.by - 6}` : `M${c.bx + c.bw + 3} ${c.by + c.bh / 2}L${d.bx - 5} ${d.by + d.bh / 2}`;
      n.push(arrowD('pa' + i, ad, 'ink2', Math.min(o, opt.op ? opt.op(i + 1) : 1)));
    }
  });
  const lo = opt.lossOp == null ? 1 : opt.lossOp, ln = isN(Fw.loss);
  n.push({t: 'box', k: 'pl', x: g.loss.x, y: g.loss.y, w: g.loss.w, h: g.loss.h, label: 'loss', lcls: 't-ttl', sub: sci(Fw.loss), fill: ln ? 'k' : 'o', tint: ln ? .3 : .1, stroke: ln ? 'k' : 'o', o: lo});
  const lc = g.cols[4];
  const la = g.nar ? `M${lc.bx + lc.bw / 2} ${lc.by + lc.bh + 4}L${g.loss.x + g.loss.w / 2} ${g.loss.y - 6}` : `M${lc.gx + 4 * lc.cs + 4} ${g.loss.y + g.loss.h / 2}L${g.loss.x - 5} ${g.loss.y + g.loss.h / 2}`;
  n.push(arrowD('pla', la, 'ink2', lo));
  return g;
}
function statTxt(M, i) {
  const nf = nanFrac(M), mx = maxFin(M);
  const a = Number.isFinite(mx) ? 'max ' + sci(mx) : '全部非有限';
  return [a, nf > 0 ? 'NaN ' + pct(nf, 0) : '', null, nf > 0 ? 'k' : null];
}

/* ---------- row-zoom view (steps 3, 4, 5, 9) ---------- */
function zoomGeo(L, nrows) {
  const nar = L.nar, cw = nar ? 70 : 92, ch = nar ? 38 : 44, gx = nar ? 8 : 12;
  const rw = 4 * cw + 3 * gx, x0 = nar ? (L.W - rw) / 2 : Math.max(L.pad + 170, (L.W - rw) / 2 + 70);
  const rh = nar ? ch + 34 : ch + 22, y0 = nar ? 74 : Math.max(70, (L.H - nrows * rh) / 2 + 10);
  return {cw, ch, gx, x0, rw, rh, y0, row: i => y0 + i * rh, nar};
}
function zrow(n, L, G, i, k, lab, vals, kind, o = 1, opt = {}) {
  const y = G.row(i);
  if (G.nar) n.push(tx(k + 'l', G.x0, y - 9, lab, 't-sm', opt.lc || null, o));
  else n.push(tx(k + 'l', G.x0 - 14, y + G.ch / 2 + 5, lab, 't-mid t-e', opt.lc || null, o));
  vals.forEach((v, j) => bigCell(n, k + j, G.x0 + j * (G.cw + G.gx), y, G.cw, G.ch, v, kind, (opt.vo ? opt.vo(j) : 1) * o, opt.fmt));
}
const colX = (G, j) => G.x0 + j * (G.cw + G.gx) + G.cw / 2;

/* ---------- gradient grids (step 6) ---------- */
function gradGeo(L) {
  const nar = L.nar, cs = nar ? 17 : L.W >= 860 ? 22 : 19;
  const M = [['dW1', GC.dW1, '∂L/∂W1'], ['dW2', GC.dW2, '∂L/∂W2'], ['dW3', GC.dW3, '∂L/∂W3'], ['dz', GC.dz, '∂L/∂z']];
  const ws = M.map(m => m[1][0].length * cs), hs = M.map(m => m[1].length * cs);
  if (!nar) {
    const gap = (L.W - 2 * L.pad - ws.reduce((a, b) => a + b, 0)) / 4, y = Math.round(L.H / 2 - 60);
    let x = L.pad + gap / 2; const pos = [];
    M.forEach((m, i) => { pos.push({x, y: y + (6 * cs - hs[i]) / 2, w: ws[i], h: hs[i]}); x += ws[i] + gap; });
    return {M, pos, cs, nar};
  }
  const order = [3, 2, 1, 0], pos = Array(4), colw = (L.W - 2 * L.pad) / 2;
  order.forEach((mi, q) => { const r = Math.floor(q / 2), c = q % 2; pos[mi] = {x: L.pad + c * colw + (colw - ws[mi]) / 2, y: 100 + r * (6 * cs + 112) + (6 * cs - hs[mi]) / 2 * (r === 0 ? 1 : 0), w: ws[mi], h: hs[mi]}; });
  return {M, pos, cs, nar};
}

/* ---------- heatmap panels (steps 10–12) ---------- */
const LMIN = -2.2, LMAX = 2.0;
function hmGeo(L) {
  const nar = L.nar, x0 = L.pad + (nar ? 34 : 60), w = L.W - x0 - L.pad - (nar ? 4 : 30);
  const chh = nar ? 11 : Math.min(14, Math.round((L.H - 200) / 24));
  const y1 = nar ? 66 : 62, hh = DL * chh, y2 = y1 + hh + (nar ? 88 : 76);
  return {x0, w, cw: w / NS, chh, hh, y1, y2, nar};
}
function heatmap(n, k, G, y, H, o = 1) {
  const NL = 10, ds = Array(NL).fill('');
  H.rows.forEach((r, s) => r.n.forEach((v, l) => {
    const q = Math.max(0, Math.min(NL - 1, Math.floor((Math.log10(v) - LMIN) / (LMAX - LMIN) * NL)));
    const xx = G.x0 + s * G.cw, yy = y + (DL - 1 - l) * G.chh;
    ds[q] += `M${xx.toFixed(1)} ${yy.toFixed(1)}h${(G.cw - 0.6).toFixed(2)}v${G.chh - 0.6}h${-(G.cw - 0.6).toFixed(2)}Z`;
  }));
  ds.forEach((d, q) => { if (d) n.push(fp(k + 'q' + q, d, 'o', (0.08 + 0.92 * (q + 0.5) / NL) * o)); });
  n.push(line(k + 'fr', `M${G.x0} ${y}H${G.x0 + G.w}V${y + G.hh}H${G.x0}Z`, 'line', 1, o));
  [[11, 'L12'], [5, 'L6'], [0, 'L1']].forEach(([l, s]) => n.push(tx(k + 'yl' + l, G.x0 - 6, y + (DL - 1 - l) * G.chh + G.chh / 2 + 4, s, 't-sm t-e', null, o)));
  [0, 10, 20, 30, 39].forEach(s => n.push(tx(k + 'xl' + s, G.x0 + (s + .5) * G.cw, y + G.hh + 16, String(s), 't-sm t-c', null, o)));
}
function colorbar(n, L, G, y) {
  const nar = L.nar, w = nar ? 150 : 200, x = nar ? L.W - L.pad - w : G.x0 + G.w - w, NL = 10;
  for (let q = 0; q < NL; q++) n.push(fp('cb' + q, `M${x + q * w / NL} ${y}h${w / NL - 1}v10h${-(w / NL - 1)}Z`, 'o', 0.08 + 0.92 * (q + .5) / NL));
  n.push(tx('cb0', x, y + 26, '0.01', 't-sm t-c')); n.push(tx('cb1', x + w * (0 - LMIN) / (LMAX - LMIN), y + 26, '1', 't-sm t-c')); n.push(tx('cb2', x + w, y + 26, '100', 't-sm t-c'));
  n.push(tx('cbn', x - 10, y + 10, nar ? '‖g‖' : '每层 ‖∂L/∂W‖', 't-sm t-e'));
}
function stepAxis(n, L, G, y) { n.push(tx('sax', G.x0 + G.w, y, '训练步 →', 't-sm t-e')); }

/* ---------- fp16 histogram (steps 13–14) ---------- */
const XL = [-13, 8], BW = 0.5;
const HB = (() => { const nb = Math.round((XL[1] - XL[0]) / BW), b = Array.from({length: nb}, () => []); GABS.forEach((v, i) => { const q = Math.floor((GLOG[i] - XL[0]) / BW); if (q >= 0 && q < nb) b[q].push(v); }); return b; })();
const HMAXC = Math.max(...HB.map(b => b.length));
function histo(n, L, log2S, opt = {}) {
  const nar = L.nar, S = 2 ** log2S, ls = Math.log10(S);
  const bx = {x: L.pad + (nar ? 8 : 20), y: nar ? 180 : 128, w: L.W - 2 * L.pad - (nar ? 16 : 40), h: nar ? 250 : L.H - 290};
  const Xf = v => bx.x + (v - XL[0]) / (XL[1] - XL[0]) * bx.w, Yb = bx.y + bx.h, sy = bx.h / HMAXC * 0.92;
  const reg = [[XL[0], Math.log10(2 ** -25), 'k'], [Math.log10(2 ** -25), Math.log10(2 ** -14), 'o'], [Math.log10(65504), XL[1], 's']];
  reg.forEach(([a, b, c], i) => n.push(fp('rg' + i, `M${Xf(a)} ${bx.y - 6}H${Xf(b)}V${Yb}H${Xf(a)}Z`, c, 0.08)));
  const FC4 = ['k', 'o', 'v', 's'], cnt = [0, 0, 0, 0];
  HB.forEach((b, q) => {
    const c = [0, 0, 0, 0]; b.forEach(v => c[fate(v * S)]++); c.forEach((m, f) => (cnt[f] += m));
    const xl = Xf(XL[0] + q * BW + ls), wb = bx.w / ((XL[1] - XL[0]) / BW) - 1.2; let yy = Yb;
    [2, 1, 0, 3].forEach(f => { if (!c[f]) return; const h = c[f] * sy; n.push(fp('hb' + q + '_' + f, `M${xl.toFixed(1)} ${(yy - h).toFixed(1)}h${wb.toFixed(1)}V${yy.toFixed(1)}h${(-wb).toFixed(1)}Z`, FC4[f], 0.85)); yy -= h; });
  });
  n.push({t: 'path', k: 'hax', d: `M${bx.x} ${Yb}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'});
  const tk = nar ? [-12, -8, -4, 0, 4] : [-12, -10, -8, -6, -4, -2, 0, 2, 4, 6];
  tk.forEach(e => { n.push({t: 'path', k: 'htk' + e, d: `M${Xf(e)} ${Yb}v5`, cls: 'arr'}); n.push(tx('htl' + e, Xf(e), Yb + 22, e === 0 ? '1' : '1e' + (e < 0 ? '−' : '') + Math.abs(e), 't-sm t-c')); });
  n.push(tx('hxn', bx.x + bx.w, Yb + 44, nar ? '|g·S|（对数轴）' : '|梯度 × S|（对数轴）', 't-sm t-e'));
  const mk = [[Math.log10(2 ** -25), '2.98e−8 以下 → 0', 'k', nar ? 2 : 0], [Math.log10(2 ** -14), '6.10e−5 最小正规数', 'o', 1], [Math.log10(65504), '65504 最大值', 's', 0]];
  mk.forEach(([v, s, c, lv], i) => {
    n.push(line('mkl' + i, `M${Xf(v)} ${bx.y - 10 - lv * 22}V${Yb}`, c, 1.6, 1, true));
    const right = i === 2 ? false : true, xx = Xf(v) + (right ? 5 : -5);
    n.push(tx('mkt' + i, xx, bx.y - 16 - lv * 22, s, 't-sm' + (right ? '' : ' t-e'), c));
  });
  return {cnt: cnt.map(c => c / GABS.length), bx, Xf};
}

/* ---------- steps ---------- */
const NAMES = ['x', 'L1', 'L2', 'L3', 'L4'];
const steps = [
{title: '一个 4 层小网络，前向全用 fp16', dur: 2600, hold: 2800,
 body: '<p>batch 里 4 个样本，输入 4 维。L1、L2 是 Linear(·, 6) + ReLU，L3 是 Linear(6, 4)，输出 logits <b>z</b>，L4 是<b>手写的 softmax</b>：p = exp(z) / Σ exp(z)，最后算交叉熵 loss。</p><p>每个算子的输出都舍入到 fp16，页面里逐元素模拟 IEEE 半精度。每一格是一个数，颜色越深表示 |值| 越大，格子下面写着这一层输出的 max|·|。现在是训练第 0 步，一切正常。</p>',
 f: 'p<sub>ij</sub> = exp(z<sub>ij</sub>) / Σ<sub>k</sub> exp(z<sub>ik</sub>) &nbsp;<span class="n">（没有减最大值）</span>',
 shapes: [['x', '[4, 4]'], ['h₁, h₂', '[4, 6]'], ['z, p', '[4, 4]']],
 code: 'z = L3(relu(L2(relu(L1(x)))))          <span class="c"># 全部 fp16</span>\np = z.exp() / z.exp().sum(-1, keepdim=True)   <span class="c"># 手写 softmax</span>\nloss = -p[range(4), y].log().mean()',
 draw(L, t) {
  const n = [];
  pipeline(L, n, F0, {op: i => seg(t, i * .16, i * .16 + .3), lossOp: seg(t, .8, 1)});
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 34, '训练第 0 步：一次正常的前向', 't-ttl t-c'));
  return {nodes: n, ro: `第 0 步：max|z| = <b>${F(TRAJ[0], 2)}</b>，loss = <b>${F(F0.loss, 3)}</b>，所有数都是有限的。标签 y = [${Y.join(', ')}]，由一个随机线性「老师」生成。`};
 }},
{title: '训练中 logits 一步步变大', dur: 3000, hold: 2800,
 body: '<p>用 SGD（lr = 0.5）在这 4 个样本上反复训练。模型越来越自信，正确类的 logit 被越推越高。</p><p>fp16 能表示的最大数是 65504，所以 <b>z ≥ ln 65504 ≈ 11.09 时 exp(z) 就上溢成 inf</b>。fp32 和 bf16 的上限是 3.4e38，要到 z ≈ 88.7 才溢出。图中曲线是每一步的 max|z|。</p>',
 f: 'exp(z) &gt; 65504 &nbsp;⇔&nbsp; z &gt; ln 65504 ≈ 11.09',
 shapes: [['lr', '0.5（SGD）'], ['红线', 'ln 65504 = 11.09']],
 code: 'for step in range(200):\n    loss = forward_fp16(x, y)\n    loss.backward(); opt.step(); opt.zero_grad()\n    <span class="c"># 每步看一眼 logits 的量级</span>\n    print(step, z.abs().max().item())',
 draw(L, t) {
  const n = [], nar = L.nar;
  const bx = {x: L.pad + (nar ? 34 : 56), y: nar ? 110 : 90, w: L.W - 2 * L.pad - (nar ? 50 : 90), h: nar ? 360 : L.H - 200};
  const P = plot('pl', bx, [0, CR], [0, 12.5], {xt: [0, 5, 10, 15, 20, CR], yt: [0, 4, 8, 12], xn: '训练步', yn: 'max|z|'});
  n.push(...P.n);
  n.push(line('thr', `M${bx.x} ${P.Y(LNMAX)}H${bx.x + bx.w}`, 'k', 2, 1, true));
  n.push(tx('thl', bx.x + 10, P.Y(LNMAX) - 9, 'ln 65504 = 11.09：fp16 的 exp 从这里溢出', 't-sm', 'k'));
  const m = Math.max(1, Math.round(seg(t, .05, .9) * CR));
  const xs = [], ys = []; for (let s = 0; s <= m; s++) { xs.push(P.X(s)); ys.push(P.Y(TRAJ[s])); }
  n.push(line('cur', polyD(xs, ys), 'q', 2.6));
  if (m >= CR) n.push(fp('dot', rp(P.X(CR) - 6, P.Y(TRAJ[CR]) - 6, 12, 12, 6), 'k', 1));
  n.push(tx('ttl', L.W / 2, nar ? 30 : 34, '每一步的 max|z|', 't-ttl t-c'));
  return {nodes: n, ro: `第 0 步 max|z| = ${F(TRAJ[0], 2)}；第 ${CR - 1} 步 ${F(TRAJ[CR - 1], 3)}；第 <b>${CR}</b> 步 <b>${F(TRAJ[CR], 3)}</b>，越过 11.09。这一步的 fp16 前向第一次出现了 NaN。`};
 }},
{title: 'exp 上溢：一个数变成 inf', dur: 2800, hold: 3000,
 body: '<p>看第 ' + CR + ' 步出事的那个样本，也就是第 ' + (RB + 1) + ' 个样本的 4 个 logits。exp 之后，最大那格的真值约是 ' + F(Math.exp(ZR[JINF]), 0) + '，超过了 65504，在 fp16 里存成 <b>inf</b>（紫色）。</p><p>求和时只要有一项是 inf，Σ exp 也就是 inf。到这一步还没有 NaN：inf 只是表示「太大」。</p>',
 f: 'exp(' + F(ZR[JINF], 3) + ') ≈ ' + F(Math.exp(ZR[JINF]), 0) + ' &gt; 65504 &nbsp;→&nbsp; inf',
 shapes: [['z[' + RB + ']', '[4]，这一行的 logits']],
 code: 'e = z.exp()          <span class="c"># fp16：e[' + RB + ', ' + JINF + '] = inf</span>\ns = e.sum(-1)        <span class="c"># s[' + RB + '] = inf</span>',
 draw(L, t) {
  const n = [], G = zoomGeo(L, 4);
  zrow(n, L, G, 0, 'z', 'z（样本 ' + (RB + 1) + '）', ZR, 'q');
  zrow(n, L, G, 1, 'e', 'exp(z)，fp16', ER, 'q', seg(t, .2, .55));
  const a = seg(t, .6, .9), y = G.row(2);
  bigCell(n, 'sum', G.x0 + G.rw - G.cw, y, G.cw, G.ch, SR, 'q', a);
  n.push(tx('suml', G.nar ? G.x0 : G.x0 - 14, G.nar ? y - 9 : y + G.ch / 2 + 5, 'Σ exp(z)', G.nar ? 't-sm' : 't-mid t-e', null, a));
  n.push(line('sumb', `M${G.x0} ${y + G.ch / 2}H${G.x0 + G.rw - G.cw - 10}`, 'ink2', 1.4, a * .6, true));
  const cx = colX(G, JINF);
  n.push(tx('tv', cx, G.row(1) + G.ch + 17, '真值 ' + F(Math.exp(ZR[JINF]), 0) + ' > 65504', 't-sm t-c', 's', seg(t, .4, .6)));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, 'exp 在 fp16 里上溢', 't-ttl t-c'));
  return {nodes: n, ro: `exp(z) = [${ER.map(sci).join(', ')}]，Σ = <b>${sci(SR)}</b>。另外 3 个样本的 max z 都小于 11.09，exp 没有溢出。`};
 }},
{title: 'inf / inf = NaN', dur: 2600, hold: 3000,
 body: '<p>接着做除法。有限数 / inf = 0，而 <b>inf / inf 没有意义，IEEE 754 规定结果是 NaN</b>（红色）。这一行的 p 变成 [' + PR.map(sci).join(', ') + ']。</p><p>其余 3 个样本完全正常，概率和都是 1。NaN 只出现在这一格，但下一步就要把它扩散出去。</p>',
 f: 'p = e / s：&nbsp; x / ∞ = 0，&nbsp; ∞ / ∞ = NaN',
 shapes: [['p', '[4, 4]，只有 1 格 NaN']],
 code: 'p = e / s[:, None]\ntorch.isnan(p).sum()   <span class="c"># tensor(1)</span>',
 draw(L, t) {
  const n = [], G = zoomGeo(L, 4);
  zrow(n, L, G, 0, 'exp(z)', 'exp(z)', ER, 'q');
  const y = G.row(1);
  bigCell(n, 'sum', G.x0 + G.rw - G.cw, y, G.cw, G.ch, SR, 'q');
  n.push(tx('suml', G.nar ? G.x0 : G.x0 - 14, G.nar ? y - 9 : y + G.ch / 2 + 5, 'Σ exp(z)', G.nar ? 't-sm' : 't-mid t-e'));
  zrow(n, L, G, 2, 'p', 'p = exp / Σ', PR, 'q', seg(t, .2, .5));
  const fl = seg(t, .5, .65) - seg(t, .8, 1) * .6, cx = colX(G, JINF);
  n.push(ring('flash', cx, G.row(2) + G.ch / 2, G.cw / 2 + 10, G.ch / 2 + 6, 'k', fl));
  n.push(tx('nt', cx, G.row(2) + G.ch + 26, 'inf / inf', 't-sm t-c', 'k', seg(t, .5, .7)));
  n.push(tx('ok', L.W / 2, G.row(3) + 30, `其余 3 行：p 的行和 = ${FC.p.filter((_, i) => i !== RB).map(r => F(r.reduce((a, b) => a + b, 0), 3)).join('、')}`, 't-sm t-c', null, seg(t, .7, 1)));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, '第一个 NaN 出现', 't-ttl t-c'));
  return {nodes: n, ro: `p[${RB}] = [${PR.map(sci).join(', ')}]，整个 p 里 NaN 占 <b>${pct(nanFrac(FC.p), 2)}</b>（16 格中的 1 格）。`};
 }},
{title: 'NaN 进入 loss', dur: 2400, hold: 3000,
 body: '<p>每个样本的 loss 是 −log p[y]。样本 ' + (RB + 1) + ' 的标签 y = ' + Y[RB] + (Y[RB] === JINF ? '，正好指向 NaN 那一格' : '，没有指向 NaN 那一格，但它的 loss 仍在后面的反向里带出 NaN') + '。</p><p>batch 平均时，任何数加 NaN 都等于 NaN，所以<b>一个样本就让整个 loss 变成 NaN</b>。这时 loss.item() 打印 nan，通常这就是你第一次发现问题的地方。</p>',
 f: 'loss = (1/B) Σ<sub>i</sub> −log p<sub>i, y<sub>i</sub></sub> &nbsp;；&nbsp; a + NaN = NaN',
 shapes: [['loss_i', '[4]'], ['loss', '标量']],
 code: 'loss = -p[range(4), y].log().mean()\nloss.item()            <span class="c"># nan</span>',
 draw(L, t) {
  const n = [], G = zoomGeo(L, 3);
  zrow(n, L, G, 0, 'p[i, y_i]', 'p[i, y[i]]', FC.p.map((r, i) => r[Y[i]]), 'q');
  zrow(n, L, G, 1, 'li', '−log p', FC.li, 'o', seg(t, .15, .45));
  const a = seg(t, .55, .85), y = G.row(2), cx = G.x0 + G.rw / 2;
  bigCell(n, 'mean', cx - G.cw / 2, y, G.cw, G.ch, FC.loss, 'o', a);
  n.push(tx('ml', G.nar ? G.x0 : G.x0 - 14, G.nar ? y - 9 : y + G.ch / 2 + 5, 'mean → loss', G.nar ? 't-sm' : 't-mid t-e', null, a));
  for (let j = 0; j < 4; j++) n.push(line('mv' + j, `M${colX(G, j)} ${G.row(1) + G.ch + 2}L${cx} ${y - 3}`, j === RB ? 'k' : 'ink2', j === RB ? 2 : 1.2, a * .7));
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, '一个样本，整个 loss', 't-ttl t-c'));
  return {nodes: n, ro: `各样本 loss = [${FC.li.map(v => sci(v)).join(', ')}]，平均 = <b>${sci(FC.loss)}</b>。上一步（第 ${CR - 1} 步）的 loss 还是 ${F(LOSS[CR - 1], 4)}。`};
 }},
{title: '反向：NaN 流回每一层的梯度', dur: 3200, hold: 3400,
 body: '<p>∂L/∂z = (p − onehot)/B，样本 ' + (RB + 1) + ' 那一格是 NaN。∂L/∂W₃ = h₂ᵀ·∂L/∂z，而 <b>NaN 乘任何数（包括 0）还是 NaN</b>，所以 ∂L/∂W₃ 的那一整列都变成 NaN。</p><p>再往下，∂L/∂h₂ = ∂L/∂z·W₃ᵀ 让样本 ' + (RB + 1) + ' 的整行变成 NaN。ReLU 的反向是 where(a &gt; 0, g, 0)，没激活的单元直接给 0，所以 NaN 只沿着<b>激活了的单元</b>往下传。这个样本在 L2、L1 各有 ' + activeR(FC.a2[RB]) + '、' + activeR(FC.a1[RB]) + ' 个单元激活，对应 ∂L/∂W₂、∂L/∂W₁ 里 NaN 的列。</p>',
 f: '∂L/∂W<sub>l</sub> = h<sub>l−1</sub><sup>T</sup> · δ<sub>l</sub>，&nbsp; 0 × NaN = NaN',
 shapes: [['∂L/∂z', '[4, 4]'], ['∂L/∂W₃', '[6, 4]'], ['∂L/∂W₂', '[6, 6]'], ['∂L/∂W₁', '[4, 6]']],
 code: 'loss.backward()\nfor n, p in model.named_parameters():\n    print(n, p.grad.isnan().float().mean().item())',
 draw(L, t) {
  const n = [], G = gradGeo(L);
  G.M.forEach((m, i) => {
    const P = G.pos[i], o = seg(t, (3 - i) * .2, (3 - i) * .2 + .3), nf = nanFrac(m[1]);
    cells(n, 'g' + i + '_', P.x, P.y, G.cs, m[1], 'v', Math.max(1e-6, maxFin(m[1])), o);
    n.push(tx('gl' + i, P.x + P.w / 2, P.y - 12, m[2], 't-mid t-c', null, o));
    n.push(tx('gn' + i, P.x + P.w / 2, P.y + P.h + 22, 'NaN ' + pct(nf, 0) + '（' + m[1].flat().filter(isN).length + '/' + m[1].flat().length + '）', 't-sm t-c', nf > 0 ? 'k' : null, o));
    if (i < 3 && !G.nar) { const Q = G.pos[i + 1]; n.push(arrowD('ga' + i, `M${Q.x - 8} ${P.y + P.h / 2}L${P.x + P.w + 8} ${P.y + P.h / 2}`, 'v', seg(t, (2 - i) * .2 + .2, (2 - i) * .2 + .4))); }
  });
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, 'loss.backward()：从右往左', 't-ttl t-c'));
  if (!L.nar) n.push(tx('bw', L.W / 2, G.pos[0].y + 6 * G.cs + 70, '← 反向传播的方向', 't-sm t-c', 'v'));
  return {nodes: n, ro: `NaN 比例：∂L/∂z ${pct(nanFrac(GC.dz), 1)}，∂L/∂W₃ ${pct(nanFrac(GC.dW3), 1)}，∂L/∂W₂ ${pct(nanFrac(GC.dW2), 1)}，∂L/∂W₁ ${pct(nanFrac(GC.dW1), 1)}。每个参数都至少有一列被污染。`};
 }},
{title: 'optimizer.step 之后：下一次前向全红', dur: 2800, hold: 3400,
 body: '<p>W ← W − lr·∂L/∂W：哪个梯度格是 NaN，对应的参数就被写成 NaN。小方框下面是每个 W 里 NaN 的比例。</p><p>下一步前向时，每个样本的输入都要乘上含 NaN 的那些列，于是<b>每个样本的输出都带 NaN</b>，logits、p、loss 全部 NaN。从这里开始训练再也回不来了：NaN 不会自己消失，只能回滚到坏步之前的 checkpoint。</p>',
 f: 'W<sub>t+1</sub> = W<sub>t</sub> − η·NaN = NaN',
 shapes: [['W₁', '[4, 6]'], ['W₂', '[6, 6]'], ['W₃', '[6, 4]']],
 code: 'opt.step()\nany(p.isnan().any() for p in model.parameters())   <span class="c"># True</span>\nloss = forward_fp16(x, y)    <span class="c"># nan，之后每一步都是 nan</span>',
 draw(L, t) {
  const n = [], WN = [null, PN.W1, PN.W2, PN.W3, null];
  pipeline(L, n, FN, {op: i => seg(t, .1 + i * .14, .3 + i * .14), lossOp: seg(t, .85, 1),
    sub: i => (WN[i] ? 'W 里 NaN ' + pct(nanFrac(WN[i]), 0) : COLS[i].sub), stroke: i => (WN[i] && nanFrac(WN[i]) > 0 ? 'k' : null)});
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 34, `第 ${CR + 1} 步：用被污染的参数再前向一次`, 't-ttl t-c'));
  return {nodes: n, ro: `参数里 NaN 的比例：W₁ ${pct(nanFrac(PN.W1), 1)}，W₂ ${pct(nanFrac(PN.W2), 1)}，W₃ ${pct(nanFrac(PN.W3), 1)}。下一次前向：h₁ ${pct(nanFrac(FN.h1), 0)}，h₂ ${pct(nanFrac(FN.h2), 0)}，z ${pct(nanFrac(FN.z), 0)}，p ${pct(nanFrac(FN.p), 0)} 是 NaN。`};
 }},
{title: '回放：每层挂 forward hook 查 isfinite', dur: 4200, hold: 3000,
 body: '<p>排查时，把出事那一步的 batch 和参数存下来，重放前向，在每个模块的 forward hook 里检查输出是不是全部有限、max|output| 有多大。</p><p>放大镜按执行顺序扫过各层：L1、L2 正常。L3 的输出虽然有限，但 max|z| 已经超过 fp16 下 exp 的安全线（黄色告警）。L4 是<b>第一个输出非有限的模块</b>，而它的输入是有限的，所以元凶就是它。</p>',
 f: '第一个满足「输入有限、输出非有限」的模块 = 元凶',
 shapes: [['hook', 'register_forward_hook(m, inp, out)']],
 code: 'def make_hook(name):\n    def hook(m, inp, out):\n        if not torch.isfinite(out).all():\n            print("first non-finite:", name); raise StopForward\n        if out.abs().max() > warn: print("big:", name)\n    return hook\nfor name, m in model.named_modules():\n    m.register_forward_hook(make_hook(name))',
 draw(L, t) {
  const n = [], k = Math.min(4, 1 + Math.floor(seg(t, .05, .95) * 4.0001));     /* scanned through column k */
  const verdict = i => {
    const M = [X, FC.h1, FC.h2, FC.z, FC.p][i];
    if (i === 0) return ['输入', '', null, null];
    if (i > k) return ['…', '', null, null];
    if (hasNaN(M)) return ['× 非有限', '第一个！', 'k', 'k'];
    if (i === 3 && maxFin(M) > LNMAX) return ['⚠ max ' + sci(maxFin(M)), '> 11.09', 'o', 'o'];
    return ['✓ max ' + sci(maxFin(M)), '', 'v', null];
  };
  const g = pipeline(L, n, FC, {stat: i => verdict(i), stroke: i => (i <= k ? (i === 4 ? 'k' : i === 3 ? 'o' : null) : null)});
  const c = g.cols[k];
  const cx = c.gx + c.nc * c.cs / 2, cy = c.gy + 2 * c.cs, rx = c.nc * c.cs / 2 + 10, ry = 2 * c.cs + 6;
  n.push(Object.assign(ring('mag', 0, 0, rx, ry, 'accent', 1), {x: cx, y: cy}));
  n.push(Object.assign(line('magh', `M${rx * .7} ${ry * .7}l14 14`, 'accent', 4, 1), {x: cx, y: cy}));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 34, `回放第 ${CR} 步的前向`, 't-ttl t-c'));
  return {nodes: n, ro: k < 4 ? `正在检查 ${NAMES[k]} 的输出……` : `first non-finite：<b>L4 softmax</b>（输入 max|z| = ${sci(maxFin(FC.z))}，有限；输出有 ${FC.p.flat().filter(isN).length} 个 NaN）。L3 只是告警：它的数在 fp16 里能表示，但下游的 exp 会溢出。`};
 }},
{title: '元凶：没减最大值的 softmax', dur: 3200, hold: 3400,
 body: '<p>同一行 z，两种写法都在 fp16 里算。手写版直接 exp，得到 inf，再除出 NaN。</p><p><b>减最大值</b>的版本先算 z − max(z) ≤ 0，exp 的结果落在 (0, 1]，不会上溢，而算出的概率在数学上完全相同。F.softmax 和 F.cross_entropy 内部就是这样算的；在 CUDA 上，autocast 还会把 softmax 放到 fp32 里算（本章 5.3 节）。</p><p>修法：用 F.cross_entropy(logits.float(), y)，不要手写 exp。</p>',
 f: 'softmax(z) = softmax(z − max z)，&nbsp; exp(z − max z) ∈ (0, 1]',
 shapes: [['z − max z', '≤ 0']],
 code: '<span class="c"># 错：p = z.exp() / z.exp().sum(-1, keepdim=True)</span>\np = torch.softmax(z.float(), -1)\nloss = F.cross_entropy(z.float(), y)',
 draw(L, t) {
  const n = [], G = zoomGeo(L, 5), a = seg(t, .35, .65), b = seg(t, .6, .95);
  zrow(n, L, G, 0, 'z', 'z', ZR, 'q');
  zrow(n, L, G, 1, 'pn', '手写：p', PR, 'q', seg(t, .05, .3), {lc: 'k'});
  zrow(n, L, G, 2, 'zs', 'z − max z', ZS, 'v', a, {lc: 'v'});
  zrow(n, L, G, 3, 'es', 'exp(z − max)', ES, 'v', a, {lc: 'v'});
  zrow(n, L, G, 4, 'ps', '稳定版：p', PS, 'v', b, {lc: 'v'});
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, '同一行 z，两种 softmax（都是 fp16）', 't-ttl t-c'));
  return {nodes: n, ro: `稳定版 p = [${PS.map(sci).join(', ')}]，和 = ${F(PS.reduce((x, y) => x + y, 0), 4)}，正确类的 −log p = ${F(-Math.log(PS[Y[RB]]), 4)}，全部有限。`};
 }},
{title: '每层梯度范数热力图：梯度爆炸', dur: 3000, hold: 3400,
 body: '<p>换一个更深的玩具：12 层、宽 16 的 tanh MLP，权重 std = 4/√16（gain 4，故意偏大），用 SGD（lr = 0.02）训练 40 步。上图每一格是某一步、某一层的 ‖∂L/∂W‖，颜色按对数刻度。</p><p>爆炸的指纹是<b>越靠近输入（下面几行）梯度越大</b>：反向每经过一层，都要乘一次范数大于 1 的雅可比。下面的柱子是每一步的全局梯度范数，虚线是 clip 阈值 1.0。</p>',
 f: 'δ<sub>l−1</sub> = W<sub>l</sub><sup>T</sup> diag(tanh′) δ<sub>l</sub>，&nbsp; ‖W<sub>l</sub><sup>T</sup> diag(tanh′)‖ &gt; 1 ⇒ 越往下越大',
 shapes: [['热力图', '[12 层, 40 步]'], ['柱子', '每步全局 ‖g‖']],
 code: 'norms = {n: p.grad.norm().item() for n, p in model.named_parameters()}\nlog.append(norms)            <span class="c"># 每步记一行，画成 step × layer 热力图</span>',
 draw(L, t) {
  const n = [], G = hmGeo(L);
  n.push(tx('h1t', G.x0, G.y1 - 10, '不裁剪：每层 ‖∂L/∂W‖', 't-sm', 'o'));
  heatmap(n, 'A', G, G.y1, HX, seg(t, 0, .5));
  const by = G.y2, bh = G.hh, Yl = v => by + bh - (Math.log10(v) + 1) / 3.5 * bh;
  n.push(tx('h2t', G.x0, by - 10, '每步全局梯度范数（对数轴）', 't-sm', 'o', seg(t, .4, .7)));
  HX.rows.forEach((r, s) => n.push(fp('tb' + s, rp(G.x0 + s * G.cw + 1, Yl(Math.max(.1, r.tot)), Math.max(1, G.cw - 2), by + bh - Yl(Math.max(.1, r.tot)), 1), r.tot > 1 ? 'o' : 'v', .8 * seg(t, .45, .8))));
  n.push(line('t1', `M${G.x0} ${Yl(1)}H${G.x0 + G.w}`, 'k', 1.6, seg(t, .7, .9), true));
  n.push(tx('t1l', G.x0 + G.w, Yl(1) - 6, 'max_norm = 1.0', 't-sm t-e', 'k', seg(t, .7, .9)));
  [[.1, '0.1'], [1, '1'], [10, '10'], [100, '100']].forEach(([v, s]) => n.push(tx('tyl' + s, G.x0 - 6, Yl(v) + 4, s, 't-sm t-e', null, seg(t, .45, .8))));
  colorbar(n, L, G, G.y2 + G.hh + 30); stepAxis(n, L, G, G.y1 + G.hh + 34);
  const m = lmax(HX), r0 = HX.rows[0].n, tm = Math.max(...HX.rows.map(r => r.tot)), ts = HX.rows.findIndex(r => r.tot === tm);
  return {nodes: n, ro: `第 0 步：L1 的 ‖g‖ = <b>${F(r0[0], 1)}</b>，L12 = <b>${F(r0[DL - 1], 2)}</b>（差 ${F(r0[0] / r0[DL - 1], 0)} 倍）。全局范数最大 ${F(tm, 1)}（第 ${ts} 步），40 步里有 ${HX.rows.filter(r => r.tot > 1).length} 步超过 1。`};
 }},
{title: '加 clip_grad_norm_(1.0)：总量被压住，比例不变', dur: 2800, hold: 3600,
 body: '<p>同样的初始化和 lr，但每一步先把全局范数裁到不超过 1 再更新。下图画的是裁剪后的梯度，和上图用同一个色标。</p><p>所有格子都变浅了，但<b>层与层之间的比例没有变</b>，因为 clip 是给所有梯度乘同一个系数。顶层梯度仍比底层小几十倍，loss 也降得更慢。clip 是安全带，能挡住偶发的尖峰，但治不了病。</p>',
 f: 'g ← g · min(1, max_norm / (‖g‖ + 10<sup>−6</sup>))',
 shapes: [['max_norm', '1.0']],
 code: 'loss.backward()\ntotal = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\nopt.step()          <span class="c"># total 是裁剪前的范数，记下来</span>',
 draw(L, t) {
  const n = [], G = hmGeo(L);
  n.push(tx('h1t', G.x0, G.y1 - 10, '不裁剪', 't-sm', 'o'));
  heatmap(n, 'A', G, G.y1, HX, 1);
  n.push(tx('h2t', G.x0, G.y2 - 10, 'clip_grad_norm_(1.0) 之后', 't-sm', 'o', seg(t, .1, .4)));
  heatmap(n, 'B', G, G.y2, HC, seg(t, .15, .7));
  colorbar(n, L, G, G.y2 + G.hh + 30); stepAxis(n, L, G, G.y1 + G.hh + 34);
  const r = HC.rows[0].n;
  return {nodes: n, ro: `裁剪后第 0 步：L1 = ${F(r[0], 3)}，L12 = ${F(r[DL - 1], 4)}（仍差 ${F(r[0] / r[DL - 1], 0)} 倍）。第 39 步 loss：不裁剪 ${F(HX.losses[NS - 1], 3)}，裁剪 ${F(HC.losses[NS - 1], 3)}（第 0 步都是 ${F(HX.losses[0], 3)}）。`};
 }},
{title: '根治：把初始化改对（gain 1）', dur: 2600, hold: 3400,
 body: '<p>用同一组随机数，只把 gain 从 4 改成 1（Xavier 量级）。热力图上下几行的颜色接近，并且随训练平稳变浅，这才是健康的样子。</p><p>在真实的 Transformer 里，对应的手段是 Pre-Norm、残差连接和合理的初始化（第 01 章、第 04 章）。clip 留着当保险。</p>',
 f: 'W ∼ N(0, gain² / fan_in)，&nbsp; gain: 4 → 1',
 shapes: [['gain', '4 → 1']],
 code: 'for m in model.modules():\n    if isinstance(m, nn.Linear):\n        nn.init.xavier_normal_(m.weight)',
 draw(L, t) {
  const n = [], G = hmGeo(L);
  n.push(tx('h1t', G.x0, G.y1 - 10, '不裁剪，gain 4', 't-sm', 'o'));
  heatmap(n, 'A', G, G.y1, HX, 1);
  n.push(tx('h2t', G.x0, G.y2 - 10, '不裁剪，gain 1', 't-sm', 'v', seg(t, .1, .4)));
  heatmap(n, 'C', G, G.y2, HG, seg(t, .15, .7));
  colorbar(n, L, G, G.y2 + G.hh + 30); stepAxis(n, L, G, G.y1 + G.hh + 34);
  const r = HG.rows[0].n;
  return {nodes: n, ro: `gain 1 第 0 步：L1 = ${F(r[0], 3)}，L12 = ${F(r[DL - 1], 3)}（${F(r[0] / r[DL - 1], 1)} 倍）；全局范数最大 ${F(Math.max(...HG.rows.map(q => q.tot)), 2)}；第 39 步 loss = ${F(HG.losses[NS - 1], 3)}。`};
 }},
{title: 'fp16 数轴：太小的梯度直接变成 0', dur: 2800, hold: 3600,
 body: '<p>fp16 的正规数最小是 6.10e−5；再往下是次正规数，一直到 5.96e−8，精度越来越差；比 2.98e−8 还小就舍入成 0。</p><p>直方图是一个 12 层 sigmoid MLP（宽 16）第 0 步全部权重梯度的 |g|。sigmoid 的导数不超过 0.25，层层相乘，底层梯度能小到 1e−12。直接存成 fp16 的话，<b>红色部分变成 0</b>，黄色部分掉进次正规区。</p>',
 f: 'fp16：最大 65504，&nbsp; 最小正规 2<sup>−14</sup> ≈ 6.10e−5，&nbsp; 最小次正规 2<sup>−24</sup> ≈ 5.96e−8',
 shapes: [['|g|', GABS.length + ' 个梯度元素']],
 code: 'g16 = g.half()\n(g16 == 0).float().mean()      <span class="c"># 下溢成 0 的比例</span>',
 draw(L, t) {
  const n = [];
  const H = histo(n, L, 0);
  const c = H.cnt;
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, '梯度 |g| 的分布 vs fp16 能表示的范围', 't-ttl t-c'));
  const lg = [['变成 0', c[0], 'k'], ['次正规', c[1], 'o'], ['正常', c[2], 'v'], ['inf', c[3], 's']];
  lg.forEach(([s, v, col], i) => { const x = L.nar ? L.pad + 8 + (i % 2) * 160 : L.pad + 30 + i * 150, y = L.nar ? 66 + Math.floor(i / 2) * 24 : 70;
    n.push(fp('lg' + i, rp(x, y - 10, 12, 12, 3), col, .85)); n.push(tx('lgt' + i, x + 18, y, s + ' ' + pct(v, 1), 't-sm', null, seg(t, .3, .6))); });
  return {nodes: n, ro: `S = 1（不缩放）：<b>${pct(c[0])}</b> 的梯度在 fp16 里变成 0，${pct(c[1])} 落在次正规区，正常 ${pct(c[2])}。`};
 }},
{title: 'loss scaling：乘 S，整个直方图右移', dur: 4200, hold: 3800,
 body: '<p>反向之前把 loss 乘上 S。按链式法则，每个梯度也都乘了 S，在对数轴上就是整体右移 log₁₀S。S = 2¹⁶ 时几乎没有 0，也没有 inf。</p><p>S 太大时，最大的那些梯度会越过 65504 变成 inf（紫色）。GradScaler 一检测到 inf 就<b>跳过这一步，并把 S 减半</b>（backoff 0.5）；连续 growth_interval 步没有 inf 时，再把 S 翻倍。更新前会先 unscale（除以 S），所以参数和学习率都不受影响。</p>',
 f: '∂(S·L)/∂θ = S · ∂L/∂θ &nbsp;⇒&nbsp; log|g| + log S',
 shapes: [['S', '1 → 2⁸ → 2¹⁶ → 2²⁴']],
 code: 'scaler = torch.amp.GradScaler("cuda")   <span class="c"># init_scale = 65536</span>\nscaler.scale(loss).backward()\nscaler.unscale_(opt); clip_grad_norm_(model.parameters(), 1.0)\nscaler.step(opt)     <span class="c"># 有 inf/NaN 就跳过</span>\nscaler.update()      <span class="c"># 跳过 → S×0.5；连续 2000 步正常 → S×2</span>',
 draw(L, t) {
  const n = [], st = Math.min(3, Math.floor(seg(t, .05, .95) * 4)), ks = [0, 8, 16, 24], k = ks[st];
  const H = histo(n, L, k), c = H.cnt;
  n.push(tx('ttl', L.W / 2, L.nar ? 30 : 36, 'S = 2^' + k + (k ? '（' + sci(2 ** k) + '）' : '（不缩放）'), 't-ttl t-c'));
  const lg = [['变成 0', c[0], 'k'], ['次正规', c[1], 'o'], ['正常', c[2], 'v'], ['inf', c[3], 's']];
  lg.forEach(([s, v, col], i) => { const x = L.nar ? L.pad + 8 + (i % 2) * 160 : L.pad + 30 + i * 150, y = L.nar ? 66 + Math.floor(i / 2) * 24 : 70;
    n.push(fp('lg' + i, rp(x, y - 10, 12, 12, 3), col, .85)); n.push(tx('lgt' + i, x + 18, y, s + ' ' + pct(v, 1), 't-sm')); });
  if (c[3] > 0) n.push(tx('skip', L.W / 2, H.bx.y + H.bx.h + (L.nar ? 74 : 66), 'found_inf → 跳过这一步，S ← S / 2', 't-mid t-c', 's'));
  const rows = ks.map(q => { const f = fateFr(2 ** q); return `2^${q}：0 ${pct(f[0])}，inf ${pct(f[3], 1)}`; });
  return {nodes: n, ro: rows.join('；') + '。'};
 }}
];

const PL = VZ.player({steps, layout, state: {}});
