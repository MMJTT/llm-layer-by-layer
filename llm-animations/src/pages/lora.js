/* ---------- data: a toy LoRA on one 8×8 Linear, rank 2 ---------- */
const D = 8, RK = 2;
const rnd = RNG(20261129);
const W0 = randM(rnd, D, D, 0.5);                 // pretrained weight W0 [out, in]
const Am = randM(rnd, RK, D, 0.55);               // A [r, d]  (after training)
const Bm = randM(rnd, D, RK, 0.55);               // B [d, r]  (after training)
const NZ = randM(rnd, D, D, 0.1);
const DWF = randM(rnd, D, D, 0.35);               // a dense, full-rank update (full fine-tuning)
const A0 = randM(rnd, RK, D, 0.02);               // A at init: N(0, 0.02²)
const B0 = Array.from({length: D}, () => Array(RK).fill(0));
const XV = randM(rnd, 1, D, 1)[0];                // one input vector x
const DW = matmul(Bm, Am);                        // ΔW = B·A, rank 2
const OBS = DW.map((rw, i) => rw.map((v, j) => +(v + NZ[i][j]).toFixed(2)));   // a "measured" ΔW: low rank + noise
const OUT = [0, 1].map(k => Bm.map(b => Am[k].map(a => b[k] * a)));            // the two outer products
const WF = W0.map((rw, i) => rw.map((v, j) => v + DWF[i][j]));
const WM = W0.map((rw, i) => rw.map((v, j) => v + DW[i][j]));                  // merged W' = W0 + BA
const mv = (M, v) => M.map(rw => rw.reduce((s, a, j) => s + a * v[j], 0));
const W0X = mv(W0, XV), ZV = mv(Am, XV), BAX = mv(Bm, ZV), HV = W0X.map((v, i) => v + BAX[i]);
const ZERO8 = Array(D).fill(0), ZV0 = mv(A0, XV);
function svals(M) {           // singular values via Jacobi on MᵀM
  const n = M[0].length, A = matmul(T(M), M).map(r => r.slice());
  for (let sw = 0; sw < 80; sw++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p][q]; off += apq * apq; if (Math.abs(apq) < 1e-14) continue;
      const th = (A[q][q] - A[p][p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    }
    if (off < 1e-20) break;
  }
  return A.map((r, i) => Math.sqrt(Math.max(0, r[i]))).sort((a, b) => b - a);
}
const SV = svals(OBS), SE = SV.map(s => s * s), SET = SE.reduce((a, b) => a + b, 0);
const CUM = SE.map((_, k) => SE.slice(0, k + 1).reduce((a, b) => a + b, 0) / SET);
const vec = (v, d = 2) => '[' + v.map(x => F(x, d)).join(', ') + ']';
const pct = x => Math.round(x * 100) + '%';
const num = n => n.toLocaleString('en-US');
function tintC(k, a) {
  const P = VZ.pal(), h = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16));
  const b = h(P.bg), c = h(VZ.color(k));
  return `rgb(${b.map((v, i) => Math.round(v + (c[i] - v) * a)).join(',')})`;
}
const f2 = p => p[0].toFixed(1) + ' ' + p[1].toFixed(1);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(520, Math.min(620, W * 1.45))) : Math.round(Math.max(470, Math.min(590, W * 0.62)));
  return {W, H, nar, padX: nar ? 10 : 24};
}

/* B [8,2] on the left, A [2,8] on top, product [8,8] bottom-right */
function prodGeo(L) {
  const gap = L.nar ? 10 : 18, left = L.nar ? 34 : 70, right = L.nar ? 12 : 70, top = 36, bot = L.nar ? 150 : 70;
  const cs = Math.min(52, (L.W - 2 * L.padX - left - right - gap) / 10, (L.H - top - bot - gap) / 10);
  const tw = left + 10 * cs + gap + right, ox = (L.W - tw) / 2 + left;
  const oy = top + (L.nar ? 0 : Math.max(0, (L.H - top - bot - gap - 10 * cs) / 2));
  return {cs, gap, B: {x: ox, y: oy + 2 * cs + gap}, A: {x: ox + 2 * cs + gap, y: oy}, P: {x: ox + 2 * cs + gap, y: oy + 2 * cs + gap}, Q: {x: ox - left, y: oy, w: left + 2 * cs, h: 2 * cs}};
}
function prodScene(L, t, o) {
  const g = prodGeo(L), cs = g.cs, total = 64, rev = t >= 1 ? total : Math.floor(t * total), idx = Math.min(63, rev), i = idx >> 3, j = idx & 7, on = t < 1 && o.sweep;
  const nodes = [
    {t: 'mat', k: 'B', x: g.B.x, y: g.B.y, data: o.B, cs, kind: 'v', name: 'B', label: '', shape: '', vmax: o.vB, boxes: [on ? {r: i, c: 0, h: 1, w: 2} : null]},
    {t: 'mat', k: 'A', x: g.A.x, y: g.A.y, data: o.A, cs, kind: 'k', name: 'A', label: '', shape: '', vmax: o.vA, boxes: [on ? {r: 0, c: j, h: 2, w: 1} : null]},
    {t: 'mat', k: 'P', x: g.P.x, y: g.P.y, data: o.P, cs, kind: 's', name: 'ΔW', label: o.lP, shape: '[8, 8]', lpos: 'bottom', vmax: o.vP, reveal: o.sweep ? rev : null,
      boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]},
    {t: 'text', k: 'lB', x: g.B.x + cs, y: g.B.y - 12, s: 'B', cls: 't-big sm t-c'},
    {t: 'text', k: 'sB', x: g.B.x + cs, y: g.B.y + 8 * cs + 20, s: L.nar ? '' : '[8, 2]', cls: 't-sm t-c'},
    {t: 'text', k: 'lA', x: g.A.x + 8 * cs + 10, y: g.A.y + cs - 2, s: 'A', cls: 't-big sm', o: L.nar ? 0 : 1},
    {t: 'text', k: 'sA', x: g.A.x + 8 * cs + 10, y: g.A.y + cs + 17, s: '[2, 8]', cls: 't-sm', o: L.nar ? 0 : 1}
  ];
  if (L.nar) {
    nodes.push({t: 'text', k: 'lAn', x: g.A.x + 4 * cs, y: g.A.y - 12, s: 'A  [2, 8]', cls: 't-big sm t-c'});
    nodes.push({t: 'text', k: 'fx', x: L.W / 2, y: g.P.y + 8 * cs + 74, s: o.f1, cls: 't-big sm t-c'});
    if (o.f2) nodes.push({t: 'text', k: 'fx2', x: L.W / 2, y: g.P.y + 8 * cs + 100, s: o.f2, cls: 't-sm t-c'});
  } else {
    nodes.push({t: 'text', k: 'fx', x: g.Q.x + 4, y: g.Q.y + 30, s: o.f1, cls: 't-big'});
    if (o.f2) nodes.push({t: 'text', k: 'fx2', x: g.Q.x + 4, y: g.Q.y + 54, s: o.f2, cls: 't-sm'});
  }
  return {nodes, i, j, on};
}

/* ---------- the two-branch LoRA diagram (flow: bottom→top on wide, left→right on phones) ---------- */
function bgeo(L) {
  const nar = L.nar, g = nar ? 44 : 60;
  let cs, s1, s2, s3, s4, Pd, gz;
  if (nar) { cs = Math.min(24, (L.H - 100 - g) / 16); s1 = 20; s2 = 12; s3 = 16; Pd = 24; s4 = 14; gz = 8; }
  else { cs = Math.min(40, (L.W - 2 * L.padX - 180 - g) / 16); s1 = 40; s2 = 22; s3 = 36; Pd = 30; s4 = 26; gz = 12; }
  const ulen = nar ? L.W - 2 * L.padX : L.H - 70;
  const Lb = ulen - (3 * cs + s1 + s2 + s3 + Pd + s4), tl = (Lb - cs - 2 * gz) / 2, off = 4 * cs + g / 2;
  const u = {x: 0, b0: cs + s1}; u.b1 = u.b0 + Lb; u.a1 = u.b0 + tl; u.z = u.a1 + gz; u.bb = u.z + cs + gz; u.o = u.b1 + s2; u.p = u.o + cs + s3; u.h = u.p + Pd + s4;
  const cx = L.W / 2, y0 = L.H - 34, x0 = L.padX, cy = L.H / 2 + 2;
  const S = (uu, v) => nar ? [x0 + uu, cy + v] : [cx + v, y0 - uu];
  const R = (ua, ub, va, vb) => nar ? {x: x0 + ua, y: cy + va, w: ub - ua, h: vb - va} : {x: cx + va, y: y0 - ub, w: vb - va, h: ub - ua};
  const dS = dv => nar ? [0, dv] : [dv, 0];
  return {nar, cs, off, u, S, R, Pd, tl, g, dS};
}
function vecN(G, k, v, ua, vc, kind, ex) {
  const n = v.length, cs = G.cs, r = G.R(ua, ua + cs, vc - n * cs / 2, vc + n * cs / 2);
  return Object.assign({t: 'mat', k, x: r.x, y: r.y, data: G.nar ? v.map(a => [a]) : [v], cs, kind, name: ex && ex.name || k, label: '', shape: '', vmax: 2.6, live: true}, ex || {});
}
function vlab(G, k, s, ua, vc, n, side, o, cls) {
  const cs = G.cs, va = vc - n * cs / 2, vb = vc + n * cs / 2;
  if (G.nar) {
    const X = G.S(ua + cs / 2, 0)[0], Y = side < 0 ? G.S(0, va)[1] - 10 : G.S(0, vb)[1] + 22;
    return {t: 'text', k, x: X, y: Y, s, cls: (cls || 't-big sm') + ' t-c', o};
  }
  const Y = G.S(ua + cs / 2, 0)[1] + 6;
  return side < 0 ? {t: 'text', k, x: G.S(0, va)[0] - 12, y: Y, s, cls: (cls || 't-big sm') + ' t-e', o} : {t: 'text', k, x: G.S(0, vb)[0] + 12, y: Y, s, cls: cls || 't-big sm', o};
}
function trap(G, ua, ub, wa, wb, vc) {
  const p = [G.S(ua, vc - wa / 2), G.S(ua, vc + wa / 2), G.S(ub, vc + wb / 2), G.S(ub, vc - wb / 2)];
  return 'M' + p.map(f2).join('L') + 'Z';
}
function curve(G, u1, v1, u2, v2) {
  const um = (u1 + u2) / 2;
  return `M${f2(G.S(u1, v1))}C${f2(G.S(um, v1))} ${f2(G.S(um, v2))} ${f2(G.S(u2, v2))}`;
}
/* o: {ph (0..4 forward progress), grad (0..1), merge (0|1|2), init, frozen} */
function branch(L, o) {
  const G = bgeo(L), cs = G.cs, u = G.u, off = G.off, nodes = [], ph = o.ph == null ? 4 : o.ph;
  const mg = o.merge || 0, shift = mg >= 1 ? G.dS(-2 * off) : [0, 0], lo = mg >= 2 ? 0 : (mg === 1 ? .45 : 1), lt1 = mg >= 1 ? 0 : 1;
  const fwdO = o.grad != null ? .28 : 1;
  const bVals = o.init ? ZERO8 : BAX, zVals = o.init ? ZV0 : ZV, hVals = o.init ? W0X : HV;
  // input
  nodes.push(vecN(G, 'vx', XV, u.x, 0, 'x', {name: 'x'}), vlab(G, 'lx', 'x', u.x, 0, D, -1));
  // main path W0
  const wb = G.R(u.b0, u.b1, -off - 4 * cs, -off + 4 * cs);
  nodes.push({t: 'box', k: 'W0', x: wb.x, y: wb.y, w: wb.w, h: wb.h, rx: 12, fill: mg >= 2 ? 's' : 'x', tint: mg >= 2 ? .14 : .09, stroke: mg >= 2 ? 's' : 'x', sw: 1.5, dash: o.grad != null,
    label: mg >= 2 ? 'W′ = W_{0} + BA' : (mg === 1 ? '' : 'W_{0}'), lcls: G.nar && mg >= 2 ? 't-big sm' : 't-big', sub: o.grad != null ? '冻结 · 无梯度' : (mg >= 2 ? '一个普通 Linear' : (mg === 1 ? '' : '冻结的预训练权重')), tc: 'ink'});
  // LoRA path
  const lt = 'k', lb = 'v', gOn = o.grad != null;
  const aD = trap(G, u.b0, u.a1, 8 * cs, 2 * cs, off), bD = trap(G, u.bb, u.b1, 2 * cs, 8 * cs, off);
  nodes.push({t: 'path', k: 'trA', d: aD, cls: 'tz', fillc: tintC(lt, gOn && o.grad > .75 ? .3 : .16), stroke: lt, sw: gOn && o.grad > .75 ? 2.6 : 1.5, x: shift[0], y: shift[1], o: lo});
  nodes.push({t: 'path', k: 'trB', d: bD, cls: 'tz', fillc: tintC(lb, gOn && o.grad > .5 ? .3 : .16), stroke: lb, sw: gOn && o.grad > .5 ? 2.6 : 1.5, x: shift[0], y: shift[1], o: lo});
  const ca = G.S((u.b0 + u.a1) / 2 - G.tl * .08, off), cb = G.S((u.bb + u.b1) / 2 + G.tl * .08, off);
  const subA = gOn ? (o.grad > .75 ? '∂L/∂A = 0' : '') : (o.init ? 'N(0, 0.02²)' : 'r × d'), subB = gOn ? (o.grad > .5 ? '∂L/∂B ≠ 0' : '') : (o.init ? '全 0' : 'd × r');
  nodes.push({t: 'text', k: 'tA', x: ca[0] + shift[0], y: ca[1] + shift[1] - (G.nar ? 2 : 0), s: 'A', cls: 't-big t-c', o: lt1});
  nodes.push({t: 'text', k: 'tA2', x: ca[0] + shift[0], y: ca[1] + shift[1] + 20, s: subA, cls: 't-sm t-c', o: lt1});
  nodes.push({t: 'text', k: 'tB', x: cb[0] + shift[0], y: cb[1] + shift[1] - (G.nar ? 2 : 0), s: 'B', cls: 't-big t-c', o: lt1});
  nodes.push({t: 'text', k: 'tB2', x: cb[0] + shift[0], y: cb[1] + shift[1] + 20, s: subB, cls: 't-sm t-c', o: lt1});
  const zn = vecN(G, 'vz', zVals, u.z, off, 'k', {name: 'z', vis: () => ph >= 2, vmax: o.init ? .2 : 2.6});
  zn.x += shift[0]; zn.y += shift[1]; zn.o = lt1; nodes.push(zn);
  const zl = vlab(G, 'lz', 'z', u.z, off, RK, 1, lt1); zl.x += shift[0]; zl.y += shift[1]; nodes.push(zl);
  // outputs
  const mainOut = mg >= 2 ? HV : W0X;
  nodes.push(vecN(G, 'vwx', mainOut, u.o, -off, 'x', {name: mg >= 2 ? 'W′x' : 'W₀x', vis: () => ph >= 2}),
    vlab(G, 'lwx', mg >= 2 ? 'W′x' : 'W_{0}x', u.o, -off, D, -1));
  const bx = vecN(G, 'vbx', bVals, u.o, off, 's', {name: 'BAx', vis: () => ph >= 3});
  bx.o = lt1; nodes.push(bx, vlab(G, 'lbx', '(α/r)·BAx', u.o, off, D, 1, lt1));
  const pl = G.R(u.p, u.p + G.Pd, -G.Pd / 2, G.Pd / 2);
  nodes.push({t: 'box', k: 'plus', x: pl.x, y: pl.y, w: pl.w, h: pl.h, rx: G.Pd / 2, label: '+', lcls: 't-ttl', fill: 'o', tint: ph >= 4 && !gOn ? .35 : .08, stroke: 'o', o: lt1});
  nodes.push(vecN(G, 'vh', hVals, u.h, 0, 'o', {name: 'h', vis: () => ph >= 4}), vlab(G, 'lh', 'h', u.h, 0, D, -1));
  // forward arrows
  const fa = (k, d, on, extra) => nodes.push(Object.assign({t: 'path', k, d, cls: 'arr', mk: 'ink2', o: (on ? 1 : .25) * fwdO}, extra || {}));
  fa('a1', curve(G, cs + 2, -2 * cs, u.b0 - 5, -off), ph >= 1);
  fa('a2', curve(G, cs + 2, 2 * cs, u.b0 - 5, off), ph >= 1, {o: (ph >= 1 ? 1 : .25) * fwdO * lt1});
  fa('a3', curve(G, u.b1 + 2, -off, u.o - 5, -off), ph >= 2);
  fa('a4', curve(G, u.b1 + 2, off, u.o - 5, off), ph >= 3, {o: (ph >= 3 ? 1 : .25) * fwdO * lt1});
  if (mg >= 1) fa('a5', curve(G, u.o + cs + 2, -off, u.h - 5, -2 * cs), true);
  else fa('a5', curve(G, u.o + cs + 2, -off, u.p - 4, 0), ph >= 4);
  fa('a6', curve(G, u.o + cs + 2, off, u.p - 4, 0), ph >= 4, {o: (ph >= 4 ? 1 : .25) * fwdO * lt1});
  fa('a7', `M${f2(G.S(u.p + G.Pd + 2, 0))}L${f2(G.S(u.h - 5, 0))}`, ph >= 4, {o: (ph >= 4 ? 1 : .25) * fwdO * lt1});
  // gradient arrows (backward)
  if (gOn) {
    const gr = o.grad, ga = (k, d, a) => nodes.push({t: 'path', k, d, cls: 'pth', stroke: 'accent', sw: 2.6, mk: 'accent', o: a});
    ga('g1', `M${f2(G.S(u.h - 3, 0))}L${f2(G.S(u.p + G.Pd + 5, 0))}`, seg(gr, 0, .2) > 0 ? 1 : 0);
    ga('g2', curve(G, u.p - 2, 0, u.o + cs + 6, off), gr >= .25 ? 1 : 0);
    ga('g3', curve(G, u.o - 3, off, u.b1 + 5, off), gr >= .5 ? 1 : 0);
    ga('g4', curve(G, u.p - 2, 0, u.o + cs + 6, -off), gr >= .25 ? .9 : 0);
    nodes.push({t: 'path', k: 'g5', d: curve(G, u.o - 3, -off, u.b1 + 5, -off), cls: 'pth', stroke: 'ink2', sw: 1.6, dash: true, o: gr >= .5 ? .8 : 0});
    const xg = G.S(u.h + cs / 2, 0);
    ga('g6', `M${f2(G.S(u.bb - 2, off))}L${f2(G.S(u.a1 + 5, off))}`, gr >= .75 ? .5 : 0);
    nodes.push({t: 'text', k: 'gl', x: G.nar ? L.W - L.padX : xg[0] + 4 * cs + 12, y: G.nar ? xg[1] + 4 * cs + 22 : xg[1] + 6, s: 'g = ∂L/∂h', cls: G.nar ? 't-sm t-e' : 't-sm', fill: 'accent', o: gr > .02 ? 1 : 0});
  }
  return {nodes, G};
}

/* horizontal bar rows: [{label, sub, val, max, tone, vtxt}] */
function hbars(L, k, rows, x, y, w, rowH, t, o) {
  const nodes = [], lw = o.lw, bw = w - lw - (o.vw || 56);
  rows.forEach((r, i) => {
    const yy = y + i * rowH, e = ease(seg(t, i * .08, i * .08 + .5));
    nodes.push({t: 'text', k: `${k}l${i}`, x: x + lw - 10, y: yy + (r.sub ? 15 : 22), s: r.label, cls: 't-mid t-e'});
    if (r.sub) nodes.push({t: 'text', k: `${k}s${i}`, x: x + lw - 10, y: yy + 33, s: r.sub, cls: 't-sm t-e'});
    nodes.push({t: 'box', k: `${k}t${i}`, x: x + lw, y: yy + 8, w: bw, h: 22, rx: 5, fill: 'line', tint: .25, stroke: 'line', sw: 1});
    const bwid = Math.max(3, bw * Math.min(1, r.val / r.max) * e);
    nodes.push({t: 'box', k: `${k}b${i}`, x: x + lw, y: yy + 8, w: bwid, h: 22, rx: 5, fill: r.tone || 'accent', tint: r.tint || .75, stroke: r.tone || 'accent', sw: 1});
    nodes.push({t: 'text', k: `${k}v${i}`, x: x + lw + bwid + 8, y: yy + 24, s: r.vtxt, cls: 't-mid', o: e > .6 ? 1 : 0});
  });
  return nodes;
}

/* ---------- steps ---------- */
const steps = [
{title: '全参微调：整块 W 都要更新', dur: 4200, hold: 2000,
 body: '<p>先看不用 LoRA 时怎么微调：在预训练权重 <b>W</b> 上加一个更新量 <span class="s">ΔW</span>。反向传播给 W 的<b>每一个</b>元素都算梯度，优化器把它们全部改一遍，64 个数都在动。</p><p>真实 MiniMind 的一个 <b>q_proj</b> 是 768×768 = <b>589,824</b> 个参数。每个可训练参数还要额外存 fp32 主权重、梯度和 AdamW 的 m、v，约 <b>16 字节</b>。64M 的模型全参微调，光这部分就 ≈ 1 GB；7B 模型就要 ≈ 112 GB。</p>',
 f: 'W ← W + ΔW，&nbsp;ΔW ∈ ℝ<sup>d×d</sup>',
 shapes: [['W', '[8, 8]（官方 q_proj [768, 768]）'], ['ΔW', '[8, 8]，64 个数各自独立']],
 code: '<span class="c"># 教程 4.2 的 train()：全参微调的分支</span>\nif rank is None:\n    params = list(model.parameters())   <span class="c"># 所有参数都训练</span>\noptimizer = torch.optim.AdamW(params, lr=lr)',
 draw(L, t) {
  const total = 64, rev = t >= 1 ? total : Math.floor(t * total), idx = Math.min(63, rev), i = idx >> 3, j = idx & 7, on = t < 1;
  const Wc = W0.map((rw, a) => rw.map((v, b) => a * 8 + b < rev ? WF[a][b] : v));
  let cs, p1, p2;
  if (!L.nar) {
    cs = Math.min(46, (L.W - 2 * L.padX - 110) / 16, (L.H - 130) / 8);
    const tw = 16 * cs + 110, ox = (L.W - tw) / 2, oy = (L.H - 8 * cs) / 2 - 8;
    p1 = {x: ox, y: oy}; p2 = {x: ox + 8 * cs + 110, y: oy};
  } else {
    cs = Math.min(40, (L.W - 2 * L.padX) / 8, (L.H - 170) / 16);
    const ox = (L.W - 8 * cs) / 2; p1 = {x: ox, y: 40}; p2 = {x: ox, y: 40 + 8 * cs + 92};
  }
  const nodes = [
    {t: 'mat', k: 'DWF', x: p1.x, y: p1.y, data: DWF, cs, kind: 's', name: 'ΔW', label: 'ΔW（梯度给出的更新）', shape: '[8, 8]  rank = 8', reveal: rev, boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]},
    {t: 'mat', k: 'W', x: p2.x, y: p2.y, data: Wc, cs, kind: 'x', name: 'W', label: 'W ← W + ΔW', shape: '[8, 8]', vmax: 1.6, boxes: [on ? {r: i, c: j, h: 1, w: 1, a: true} : null]}];
  if (!L.nar) nodes.push({t: 'path', k: 'ar', d: `M${p1.x + 8 * cs + 18} ${p1.y + 4 * cs}L${p2.x - 18} ${p1.y + 4 * cs}`, cls: 'arr', mk: 'ink2'},
    {t: 'text', k: 'art', x: (p1.x + 8 * cs + p2.x) / 2, y: p1.y + 4 * cs - 12, s: '加到 W 上', cls: 't-sm t-c'});
  else nodes.push({t: 'path', k: 'ar', d: `M${L.W / 2} ${p1.y + 8 * cs + 32}L${L.W / 2} ${p2.y - 30}`, cls: 'arr', mk: 'ink2'});
  return {nodes, ro: `已更新 <b>${Math.min(rev, 64)}</b> / 64 个参数。真实 q_proj 有 <b>589,824</b> 个，每一个都要梯度 + Adam 状态。`};
 }},
{title: '假设：ΔW 其实是低秩的', dur: 2600, hold: 2600,
 body: '<p>LoRA（Hu et al., 2021）的核心假设：微调只是在预训练模型上做<b>幅度小、方向集中</b>的调整。ΔW 虽然是 d×d，信息却只集中在少数几个方向上，也就是<b>秩很低</b>。</p><p>检验方法是对 ΔW 做 SVD，看奇异值 σ 衰减多快。右边是一个玩具 ΔW 的 8 个奇异值：前 2 个就占了几乎全部能量（σ² 之和），后面只剩噪声。</p><p>教程 4.4 节对真实训练出的 ΔW 做了同样的事：玩具模型 q_proj 的 ΔW 是 128×128，<b>前 6 个奇异值</b>就占了 90% 的能量。</p>',
 f: '能量占比(k) = Σ<sub>i≤k</sub> σ<sub>i</sub>² / Σ<sub>i</sub> σ<sub>i</sub>²',
 shapes: [['ΔW', '[8, 8]'], ['σ', '8 个奇异值，从大到小']],
 code: 'S = torch.linalg.svdvals((w1[key] - w0[key]).float())\ne = S.pow(2).cumsum(0) / S.pow(2).sum()   <span class="c"># 累计能量</span>\n<span class="c"># 教程输出：达到 90% 能量需要的秩 = 6 / 128</span>',
 draw(L, t) {
  const nodes = [];
  let cs, mx, my, cx0, cy0, cw, ch;
  if (!L.nar) {
    cs = Math.min(42, (L.W - 2 * L.padX - 420) / 8, (L.H - 140) / 8);
    const tw = 8 * cs + 60 + 380; mx = (L.W - tw) / 2; my = (L.H - 8 * cs) / 2 - 6;
    cx0 = mx + 8 * cs + 80; cw = 360; cy0 = my + 8 * cs - 6; ch = 8 * cs - 70;
  } else {
    cs = Math.min(30, (L.W - 2 * L.padX) / 8, (L.H - 320) / 8);
    mx = (L.W - 8 * cs) / 2; my = 36; cx0 = L.padX + 8; cw = L.W - 2 * L.padX - 16; cy0 = L.H - 66; ch = L.H - 66 - (my + 8 * cs + 90);
  }
  nodes.push({t: 'mat', k: 'OBS', x: mx, y: my, data: OBS, cs, kind: 's', name: 'ΔW', label: 'ΔW（某次微调的更新）', shape: '[8, 8]'});
  const bw = cw / 8, e = ease(t);
  nodes.push({t: 'path', k: 'ax', d: `M${cx0} ${cy0}L${cx0 + cw} ${cy0}`, cls: 'pth', stroke: 'line', sw: 1.5});
  SV.forEach((s, k) => {
    const hgt = Math.max(2, ch * s / SV[0] * e), x = cx0 + k * bw + bw * .18;
    nodes.push({t: 'box', k: 'sv' + k, x, y: cy0 - hgt, w: bw * .64, h: hgt, rx: 4, fill: k < 2 ? 'accent' : 'ink2', tint: k < 2 ? .8 : .3, stroke: k < 2 ? 'accent' : 'ink2', sw: 1});
    nodes.push({t: 'text', k: 'svl' + k, x: x + bw * .32, y: cy0 + 22, s: `σ_{${k + 1}}`, cls: 't-mid t-c'});
    nodes.push({t: 'text', k: 'svv' + k, x: x + bw * .32, y: cy0 - hgt - 8, s: SV[k] >= 1 ? SV[k].toFixed(1) : SV[k].toFixed(2), cls: 't-sm t-c', o: seg(t, .6, 1)});
  });
  nodes.push({t: 'text', k: 'cap', x: cx0 + cw / 2, y: cy0 - ch - 34, s: `前 2 个奇异值占 ${(CUM[1] * 100).toFixed(1)}% 能量`, cls: 't-mid t-c', fill: 'accent', o: seg(t, .7, 1)});
  return {nodes, ro: `奇异值：${SV.map(s => s.toFixed(2)).join('、')}。累计能量：k=1 → ${pct(CUM[0])}，k=2 → <b>${(CUM[1] * 100).toFixed(1)}%</b>，k=3 → ${(CUM[2] * 100).toFixed(1)}%。用秩 2 近似几乎不丢信息。`};
 }},
{title: 'ΔW = B · A：两个瘦矩阵相乘', dur: 7000, hold: 2000,
 body: '<p>既然 ΔW 的秩很低，就不去学 d×d 个数，改学两个小矩阵：<span class="k">A</span> 形状 r×d，把 d 维压到 r 维；<span class="v">B</span> 形状 d×r，再升回 d 维。用乘积 <span class="s">B·A</span> 代替 ΔW。</p><p>这里 d = 8、r = 2。看动画：ΔW 的 (i, j) 格 = B 的第 i 行 · A 的第 j 列，<b>只有 r = 2 项</b>相加。不管 d 多大，乘出来的矩阵秩最多是 r。</p><p>参数量从 d² 变成 2dr：这里 64 → 32；d = 768、r = 16 时 589,824 → 24,576，只剩 <b>4.2%</b>。</p>',
 f: 'ΔW<sub>ij</sub> = Σ<sub>k=1</sub><sup>r</sup> B<sub>ik</sub> A<sub>kj</sub>',
 shapes: [['A', '[r, d] = [2, 8]，即 nn.Linear(d, r).weight'], ['B', '[d, r] = [8, 2]，即 nn.Linear(r, d).weight'], ['ΔW = BA', '[8, 8]，rank ≤ 2']],
 code: 'self.A = nn.Linear(in_features, rank, bias=False)   <span class="c"># 降维</span>\nself.B = nn.Linear(rank, out_features, bias=False)  <span class="c"># 升维</span>',
 draw(L, t) {
  const s = prodScene(L, t, {A: Am, B: Bm, P: DW, vA: 1.6, vB: 2, vP: 2.6, sweep: true, lP: 'ΔW', f1: 'ΔW = B · A', f2: '每格只有 r = 2 项乘加'});
  const b = Bm[s.i], a = [Am[0][s.j], Am[1][s.j]];
  return {nodes: s.nodes, ro: `ΔW[${s.i}, ${s.j}] = B[${s.i}, :] · A[:, ${s.j}] = ${F(b[0])}×${a[0] < 0 ? '(' + F(a[0]) + ')' : F(a[0])} + ${F(b[1])}×${a[1] < 0 ? '(' + F(a[1]) + ')' : F(a[1])} = <b>${F(DW[s.i][s.j])}</b>　（参数：A 16 个 + B 16 个 = 32，ΔW 本身 64 个）`};
 }},
{title: '秩 2 = 两张「格子布」叠加', dur: 2400, hold: 2800,
 body: '<p>换个角度看矩阵乘法：B·A 等于 <b>r 个外积之和</b>。B 的第 k 列（竖条）乘 A 的第 k 行（横条），得到一张 8×8 矩阵：每一行都和横条成比例，每一列都和竖条成比例，像格子布，秩为 1。</p><p>ΔW 就是 2 张格子布叠加。所以 ΔW 的 64 个数并不自由：每一行都只是 A 两行的某种组合。<b>r 就是允许的独立方向个数</b>，r 越大，ΔW 能表达的更新越丰富。</p>',
 f: 'BA = B<sub>:,1</sub> A<sub>1,:</sub> + B<sub>:,2</sub> A<sub>2,:</sub>',
 shapes: [['B<sub>:,k</sub> A<sub>k,:</sub>', '[8, 1] × [1, 8] → [8, 8]，rank 1'], ['ΔW', '两者之和，rank 2']],
 code: 'delta = lora.B.weight @ lora.A.weight   <span class="c"># [d, r] @ [r, d] → [d, d]</span>',
 draw(L, t) {
  const nodes = [], vm = 1.5, e2 = seg(t, .45, 1);
  let cs1, cs2, P1, P2, PD, opx;
  if (!L.nar) {
    cs1 = Math.min(30, (L.W - 2 * L.padX - 110) / 26); cs2 = cs1;
    const tw = 2 * 9 * cs1 + 8 * cs2 + 110, ox = (L.W - tw) / 2, oy = (L.H - 9 * cs1) / 2 + 4;
    P1 = {x: ox + cs1, y: oy + cs1}; P2 = {x: ox + 9 * cs1 + 55 + cs1, y: oy + cs1}; PD = {x: ox + 18 * cs1 + 110, y: oy + cs1};
    opx = [[ox + 9 * cs1 + 27, oy + 5 * cs1 + 8, '+'], [ox + 18 * cs1 + 82, oy + 5 * cs1 + 8, '=']];
  } else {
    cs1 = Math.min(19, (L.W - 2 * L.padX - 30) / 18); cs2 = Math.min(32, (L.W - 2 * L.padX) / 8, (L.H - 9 * cs1 - 150) / 8);
    const tw = 18 * cs1 + 30, ox = (L.W - tw) / 2, oy = 40;
    P1 = {x: ox + cs1, y: oy + cs1}; P2 = {x: ox + 9 * cs1 + 30 + cs1, y: oy + cs1}; PD = {x: (L.W - 8 * cs2) / 2, y: oy + 9 * cs1 + 74};
    opx = [[ox + 9 * cs1 + 15, oy + 5 * cs1 + 8, '+'], [L.W / 2, oy + 9 * cs1 + 38, '=']];
  }
  [P1, P2].forEach((P, k) => {
    const op = k === 0 ? 1 : .25 + .75 * e2;
    nodes.push({t: 'mat', k: 'bc' + k, x: P.x - cs1 - 4, y: P.y, data: Bm.map(r => [r[k]]), cs: cs1, kind: 'v', name: `B[:, ${k}]`, label: '', shape: '', vmax: 2, op: () => op});
    nodes.push({t: 'mat', k: 'ar' + k, x: P.x, y: P.y - cs1 - 4, data: [Am[k]], cs: cs1, kind: 'k', name: `A[${k}, :]`, label: '', shape: '', vmax: 1.6, op: () => op});
    nodes.push({t: 'mat', k: 'op' + k, x: P.x, y: P.y, data: OUT[k], cs: cs1, kind: 's', name: `外积 ${k + 1}`, label: '', shape: `第 ${k + 1} 个外积 · rank 1`, vmax: vm, op: () => op});
  });
  opx.forEach(([x, y, s], k) => nodes.push({t: 'text', k: 'op_' + k, x, y, s, cls: 't-big t-c'}));
  const Dm = DW.map((r, i) => r.map((v, j) => OUT[0][i][j] + e2 * OUT[1][i][j]));
  nodes.push({t: 'mat', k: 'P', x: PD.x, y: PD.y, data: Dm, cs: cs2, kind: 's', name: 'ΔW', label: '', shape: e2 >= 1 ? 'ΔW = B·A · rank 2' : '', vmax: vm, live: true});
  return {nodes, ro: `第 0 行：外积 1 给出 ${F(Bm[0][0])} × A[0, :]，外积 2 给出 ${F(Bm[0][1])} × A[1, :]；ΔW 第 0 行 = 两者相加 = ${vec(DW[0], 1)}`};
 }},
{title: '前向：主路 + 旁路，两路相加', dur: 5200, hold: 2600,
 body: '<p>LoRA 不改 W₀，而是在它旁边<b>并联一条小路</b>。输入 x 同时走两条路：主路是冻结的原权重 W₀x；旁路先经 <span class="k">A</span> 压成 r 维的 z = Ax，再经 <span class="v">B</span> 升回 d 维，最后两路相加。</p><p>MiniMind 的实现很直接：给这个 Linear 挂一个 lora 子模块，再把它的 forward 换成 original(x) + lora(x)。旁路还乘缩放 α/r，MiniMind 默认 α = r，即乘 1。</p><p>代码里 x 是行向量，nn.Linear 算的是 x·Wᵀ，和图里的 Wx 是同一件事。</p>',
 f: 'h = W<sub>0</sub>x + (α/r)·B(Ax)',
 shapes: [['x', '[d] = [8]（官方 768）'], ['z = Ax', '[r] = [2]（官方 16）'], ['h', '[d] = [8]']],
 code: 'def forward(self, x):                 <span class="c"># class LoRA</span>\n    return self.B(self.A(x)) * self.scaling\n\n<span class="c"># apply_lora 里：</span>\ndef forward_with_lora(x, layer1=original_forward, layer2=lora):\n    return layer1(x) + layer2(x)\nmodule.forward = forward_with_lora',
 draw(L, t) {
  const ph = t >= 1 ? 4 : Math.floor(t * 5.2);
  const b = branch(L, {ph});
  const ro = ['x = ' + vec(XV), 'x 同时送进两条路', `W₀x = ${vec(W0X)}；z = Ax = <b>${vec(ZV)}</b>（只有 2 维）`, `B z = ${vec(BAX)}`, `h = W₀x + BAx = <b>${vec(HV)}</b>`][Math.min(4, ph)];
  return {nodes: b.nodes, ro};
 }},
{title: '初始化：B = 0，起点就是原模型', dur: 2400, hold: 2600,
 body: '<p><span class="k">A</span> 用均值 0、标准差 0.02 的正态分布初始化，<span class="v">B</span> 全部置 0。于是一开始 ΔW = B·A = 0，旁路输出恒为 0，<b>挂上 LoRA 的模型和原模型逐位一致</b>，教程实测 logits 最大差异 0.0。</p><p>面试常问：为什么不让 A、B 都为 0？那样两个梯度都是 0（下一步看公式），永远学不动。一个随机、一个为 0，就同时满足「从原模型出发」和「有梯度」。反过来 A = 0、B 随机理论上也行，原论文选了 B = 0。</p>',
 f: 'ΔW<sub>init</sub> = 0 · A = 0 &nbsp;⇒&nbsp; h = W<sub>0</sub>x',
 shapes: [['A', '[2, 8] ~ N(0, 0.02²)'], ['B', '[8, 2] = 0']],
 code: 'self.A.weight.data.normal_(mean=0.0, std=0.02)\nself.B.weight.data.zero_()',
 draw(L, t) {
  const P0 = Array.from({length: 8}, () => Array(8).fill(0));
  const s = prodScene(L, t, {A: A0, B: B0, P: P0, vA: .05, vB: 1, vP: 1, sweep: true, lP: 'ΔW = 0', f1: 'B = 0 ⇒ ΔW = 0', f2: 'h = W₀x，与原模型完全相同'});
  return {nodes: s.nodes, ro: `A 的数都很小（std 0.02），例如 A[0, :] = ${vec(A0[0])}。B 全是 0，所以 ΔW 的每一格都是 0。教程：「挂上 LoRA（B=0）后 logits 最大差异: 0.0」`};
 }},
{title: '反向：只有 A、B 拿到梯度', dur: 3600, hold: 3000,
 body: '<p>训练时 W₀ 被冻结（requires_grad = False），反向传播的梯度 g = ∂L/∂h 只流进旁路，优化器也只拿 LoRA 参数。显存里只为这 2dr 个数存梯度和 Adam 状态。</p><p>看<b>第一步</b>：B = 0，所以 ∂L/∂A = Bᵀg xᵀ = 0，只有 B 在动；∂L/∂B = g(Ax)ᵀ 不为 0，因为 A 是随机的。B 一离开 0，A 的梯度也出现了，两者开始一起学。如果 A、B 都是 0，这两个梯度永远是 0。</p>',
 f: '∂L/∂B = (α/r)·g (Ax)<sup>T</sup>， ∂L/∂A = (α/r)·B<sup>T</sup> g x<sup>T</sup>',
 shapes: [['g = ∂L/∂h', '[d]'], ['∂L/∂B', '[d, r]'], ['∂L/∂A', '[r, d]，B = 0 时为 0']],
 code: '<span class="c"># train_lora.py：按名字冻结</span>\nfor name, param in model.named_parameters():\n    param.requires_grad = \'lora\' in name\nlora_params = [p for n, p in model.named_parameters() if \'lora\' in n]\noptimizer = optim.AdamW(lora_params, lr=args.learning_rate)',
 draw(L, t) {
  const b = branch(L, {ph: 4, grad: t, init: true});
  return {nodes: b.nodes, ro: '第 1 步：B = 0 ⇒ <b>∂L/∂A = 0</b>，A 不动；∂L/∂B = g·(Ax)ᵀ ≠ 0，B 先动。W₀ 没有梯度（虚线）。'};
 }},
{title: 'MiniMind 把 LoRA 挂在哪、省多少', dur: 2200, hold: 3200,
 body: '<p>MiniMind 的 apply_lora 只挑 <b>in_features == out_features 的方阵</b>。每个 Block 里只有 q_proj 和 o_proj 是 768→768；k_proj、v_proj 因为 GQA 是 768→384，FFN 是 768↔2432，lm_head 是 768→6400，都不挂。</p><p>一个方阵挂 rank 16：2 × 768 × 16 = <b>24,576</b> 个参数，是 589,824 的 4.2%。8 层 × 2 个方阵，整个模型的 LoRA 只有 <b>0.393M</b>，占 64.31M 的 0.61%。可训练状态从 ≈ 1 GB 降到 ≈ 6 MB。</p>',
 f: '参数量：d<sub>out</sub>·d<sub>in</sub> → r·(d<sub>in</sub> + d<sub>out</sub>)',
 shapes: [['q_proj, o_proj', '768 → 768（挂 LoRA）'], ['k_proj, v_proj', '768 → 384（不挂）'], ['gate / up / down', '768 ↔ 2432（不挂）'], ['默认 rank', 'apply_lora(rank=16)，train_lora.py --lora_rank 16']],
 code: 'for name, module in model.named_modules():\n    if isinstance(module, nn.Linear) and \\\n       module.in_features == module.out_features:   <span class="c"># 只挂方阵</span>\n        lora = LoRA(module.in_features, module.out_features, rank=rank)\n        setattr(module, "lora", lora)',
 draw(L, t) {
  const nodes = [];
  const LIN = [['q_proj', '768 → 768', 1], ['k_proj', '768 → 384', 0], ['v_proj', '768 → 384', 0], ['o_proj', '768 → 768', 1], ['gate_proj', '768 → 2432', 0], ['up_proj', '768 → 2432', 0], ['down_proj', '2432 → 768', 0]];
  let lx, ly, lw, bx, by, bwid, pit, bh, rh, by2;
  const one = !L.nar && L.W < 860;
  if (one) {
    pit = 50; bh = 42; rh = 52; lw = 168; lx = L.padX + 6; bx = lx + lw + 40; bwid = L.W - L.padX - bx;
    const top = Math.max(26, (L.H - 7 * pit - 30) / 2); ly = top + 30; by = ly + 20; by2 = by + 3 * rh + 56;
  } else if (!L.nar) {
    pit = 56; bh = 46; rh = 52; lw = Math.min(176, (L.W - 2 * L.padX - 470) / 2); lx = L.padX + 10; bx = lx + 2 * lw + 50; bwid = L.W - L.padX - bx;
    const top = Math.max(30, (L.H - 360) / 2); ly = top + 34; by = top + 34; by2 = by + 3 * rh + 56;
  } else {
    pit = 48; bh = 42; rh = 38; lw = (L.W - 2 * L.padX - 12) / 2; lx = L.padX; bx = L.padX; bwid = L.W - 2 * L.padX;
    ly = 62; by = ly + 4 * pit + 44; by2 = by + 3 * rh + 42;
  }
  nodes.push({t: 'text', k: 'h1', x: lx, y: ly - 34, s: '每层 Block 里的 Linear', cls: 't-ttl'});
  if (!one) {
    nodes.push({t: 'text', k: 'cA', x: lx + lw / 2, y: ly - 10, s: 'Attention', cls: 't-sm t-c'});
    nodes.push({t: 'text', k: 'cF', x: lx + lw * 1.5 + 12, y: ly - 10, s: 'FFN', cls: 't-sm t-c'});
  }
  LIN.forEach(([nm, sh, ok], k) => {
    const col = one ? 0 : (k < 4 ? 0 : 1), row = one ? k : (k < 4 ? k : k - 4), a = seg(t, k * .06, k * .06 + .3);
    nodes.push({t: 'box', k: 'ln' + k, x: lx + col * (lw + 12), y: ly + row * pit, w: lw, h: bh, rx: 9, label: nm, sub: sh + (ok ? ' · 挂 LoRA' : ''), lcls: 't-mid',
      fill: ok ? 'k' : 'x', tint: ok ? .1 + .12 * a : .04, stroke: ok ? 'k' : 'line', sw: ok ? 2 : 1.2, o: ok ? 1 : 1 - .5 * a});
  });
  nodes.push({t: 'text', k: 'h2', x: bx, y: by - 14, s: '一个 768×768 方阵的可训练参数', cls: 't-ttl'});
  nodes.push(...hbars(L, 'pb', [
    {label: '全参', val: 589824, max: 589824, vtxt: '589,824', tone: 'x', tint: .55},
    {label: 'r = 16', val: 24576, max: 589824, vtxt: '24,576 · 4.2%', tone: 'k', tint: .8},
    {label: 'r = 8', val: 12288, max: 589824, vtxt: '12,288 · 2.1%', tone: 'k', tint: .8}],
    bx, by, bwid, rh, t, {lw: L.nar ? 64 : 76, vw: L.nar ? 116 : 130}));
  nodes.push({t: 'text', k: 'h3', x: bx, y: by2 - 14, s: '整个模型（rank 16，8 层 × q、o）', cls: 't-ttl'});
  nodes.push(...hbars(L, 'pm', [
    {label: '全参', val: 64.31, max: 64.31, vtxt: '64.31M', tone: 'x', tint: .55},
    {label: 'LoRA', val: .393, max: 64.31, vtxt: '0.393M · 0.61%', tone: 'k', tint: .8}],
    bx, by2, bwid, rh, seg(t, .3, 1), {lw: L.nar ? 64 : 76, vw: L.nar ? 116 : 130}));
  return {nodes, ro: '整模型（rank 16）：总参数 64.31M，LoRA 0.393M，占 0.61%（教程与 train_lora.py 打印的一致）。可训练状态 64M × 16 B ≈ 1 GB → 0.4M × 16 B ≈ 6 MB。'};
 }},
{title: 'rank 怎么选？α / r 是什么', dur: 2400, hold: 3200,
 body: '<p>教程 4.2 节用 110 条减法对话，在只会加法的模型上训练。右边是减法正确率。<b>r = 1 不够</b>；r = 4 已经 84%，r = 16 反而 69%：小数据下收益很快饱和，几个百分点的差距里有不少随机性。</p><p><b>挂在哪些层比 rank 更重要</b>：同样 r = 4，挂到所有 Linear 后到 96%，参数只多了 1/4。</p><p>缩放 α/r：旁路输出乘 α/r，改 rank 时更新的量级不变，不用重调学习率。MiniMind 默认 lora_alpha = None，即 α = r，缩放就是 1。</p>',
 f: 'scaling = α / r &nbsp;<span class="n">（MiniMind：α = r → 1）</span>',
 shapes: [['r = 1 / 4 / 16', '只挂 q_proj、o_proj（官方）'], ['全部 Linear', '教程加的对照（除 lm_head）']],
 code: 'scaling = (rank if lora_alpha is None else lora_alpha) / rank\nself.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))',
 draw(L, t) {
  const rows = [
    {label: 'r = 1', sub: '2,048 参数', val: .20, vtxt: '20%'},
    {label: 'r = 4', sub: '8,192 参数', val: .84, vtxt: '84%'},
    {label: 'r = 16', sub: '32,768 参数', val: .69, vtxt: '69%'},
    {label: 'r = 4 全部 Linear', sub: '41,984 参数', val: .96, vtxt: '96%', tone: 'v'},
    {label: '全参微调', sub: '1,705,344 参数', val: 1, vtxt: '100%', tone: 'x', tint: .55}].map(r => Object.assign({max: 1, tone: 'k', tint: .8}, r));
  const x = L.padX + (L.nar ? 0 : 20), w = L.W - 2 * L.padX - (L.nar ? 0 : 40), rowH = L.nar ? 58 : 64, y0 = L.nar ? 70 : Math.max(70, (L.H - 5 * rowH) / 2 + 10);
  const nodes = [{t: 'text', k: 'h', x: x, y: y0 - 26, s: '减法正确率（新任务）', cls: 't-ttl'}];
  nodes.push(...hbars(L, 'rb', rows, x, y0, w, rowH, t, {lw: L.nar ? 136 : 200, vw: 56}));
  return {nodes, ro: '面试答法：数据少、任务离预训练分布近 → 小 rank（4~16）够用；学全新领域知识 → 大 rank、挂更多层或全参。rank 过大在小数据上容易过拟合，也失去参数效率。'};
 }},
{title: '合并：W′ = W₀ + BA，推理零开销', dur: 3000, hold: 3000,
 body: '<p>训练完，旁路就是一个固定的 d×d 矩阵 (α/r)·BA。把它直接加进主权重：W′ = W₀ + (α/r)·BA，再删掉旁路。结果是一个普通 Linear，<b>推理速度和原模型完全一样</b>。</p><p>看右边：合并后的单条路径算出的 W′x，和原来两路相加的 h 数值相同。教程实测「存 → 读 → 合并」前后 logits 最大差异 4.3×10⁻⁶，来自存盘转 fp16 的舍入。代价：合并后就不能按需切换 adapter 了。</p>',
 f: 'W′ = W<sub>0</sub> + (α/r)·BA &nbsp;⇒&nbsp; W′x = W<sub>0</sub>x + (α/r)·BAx',
 shapes: [['W′', '[d, d]，和 W₀ 同形状'], ['推理', '只剩一次矩阵乘']],
 code: 'delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) \\\n        * module.lora.scaling.float()\nstate_dict[f\'{name}.weight\'] += delta.cpu()   <span class="c"># W = W0 + scaling · B @ A</span>',
 draw(L, t) {
  const mg = t < .3 ? 0 : (t < .62 ? 1 : 2);
  const b = branch(L, {ph: 4, merge: mg});
  return {nodes: b.nodes, ro: mg < 2 ? `合并前：h = W₀x + BAx = ${vec(HV)}` : `合并后：W′x = <b>${vec(HV)}</b>，与合并前一致`};
 }},
{title: '插拔 adapter：一个基座，多种技能', dur: 5400, hold: 2400,
 body: '<p>基座权重一个数都没动过，所以 adapter 可以插拔。教程在只会加法的 full_sft 模型上训了一个减法 LoRA：插上后减法 69%，但加法掉到 0%，因为训练数据里只有减法，这叫<b>灾难性遗忘</b>；拔掉（scaling 置 0）后，加法<b>精确地</b>回到 66%。</p><p>LoRA 文件只有 72 KB，整个玩具模型 6676 KB。同一个基座可以配多个 adapter（MiniMind 示例里的 lora_identity、lora_medical）按任务切换；全参微调的遗忘则是永久的。</p>',
 f: '拔掉：scaling = 0 ⇒ h = W<sub>0</sub>x',
 shapes: [['基座', 'full_sft_toy.pth，6676 KB'], ['减法 adapter', 'lora_sub_toy.pth，r = 16，72 KB']],
 code: 'def set_lora_scale(model, s):\n    for mod in model.modules():\n        if isinstance(mod, LoRA): mod.scaling.fill_(s)\nset_lora_scale(lm, 0.0)   <span class="c"># 拔掉：加法 66%，减法 0%</span>\nset_lora_scale(lm, 1.0)   <span class="c"># 插上：加法 0%，减法 69%</span>',
 draw(L, t) {
  const plug = t >= .25 && t < .72, nodes = [];
  const acc = plug ? [0, .69] : [.66, 0];
  let bx, by, bw, bh, ax, ay, aw, ah, gy, slotX, slotY, slotW;
  if (!L.nar) {
    aw = 190; ah = 70; bw = Math.min(300, L.W * .34, L.W - 2 * L.padX - 2 * aw - 60); bh = 150; by = Math.max(40, (L.H - 400) / 2); bx = (L.W - (bw + 8 + aw + 40 + aw)) / 2;
    slotX = bx + bw + 8; slotY = by + (bh - ah) / 2; slotW = aw; ax = slotX + aw + 40; ay = slotY; gy = by + bh + 92;
  } else {
    bw = L.W - 2 * L.padX - 120; bh = 110; aw = 150; ah = 60; by = Math.max(40, (L.H - 420) / 2); bx = L.padX;
    slotX = bx + bw + 8; slotY = by + (bh - ah) / 2; slotW = L.W - L.padX - slotX; ax = L.W - L.padX - aw; ay = by + bh + 26; gy = ay + ah + 74;
  }
  nodes.push({t: 'box', k: 'base', x: bx, y: by, w: bw, h: bh, rx: 14, fill: 'x', tint: .08, stroke: 'x', label: '基座 full_sft', sub: '冻结 · 只学过加法', lcls: 't-ttl'});
  nodes.push({t: 'box', k: 'slot', x: slotX, y: slotY, w: slotW, h: ah, rx: 10, dash: true, stroke: 'line', label: plug ? '' : '空槽', lcls: 't-sm', tc: 'ink2'});
  nodes.push({t: 'box', k: 'adp', x: plug ? slotX : ax, y: plug ? slotY : ay, w: plug ? slotW : aw, h: ah, rx: 10, fill: 'k', tint: plug ? .3 : .12, stroke: 'k', sw: plug ? 2.4 : 1.5,
    label: '减法 LoRA', sub: plug ? '已插上' : 'r=16 · 72 KB', lcls: 't-mid'});
  nodes.push({t: 'text', k: 'st', x: L.W / 2, y: gy - 30, s: plug ? '插上 adapter（scaling = 1）' : (t < .25 ? '基座本身' : '拔掉 adapter（scaling = 0）'), cls: 't-ttl t-c', fill: plug ? 'k' : 'ink'});
  const rows = [{label: '加法（旧任务）', val: acc[0], vtxt: pct(acc[0]), tone: 'x', tint: .6}, {label: '减法（新任务）', val: acc[1], vtxt: pct(acc[1]), tone: 'k', tint: .8}].map(r => Object.assign({max: 1}, r));
  const hx = L.nar ? L.padX : L.W / 2 - 280, hw = L.nar ? L.W - 2 * L.padX : 560;
  nodes.push(...hbars(L, 'ab', rows, hx, gy, hw, 54, 1, {lw: L.nar ? 124 : 150, vw: 56}));
  return {nodes, ro: plug ? '插上：加法 0%，减法 69%（只训了减法，旧能力被盖住）' : '拔掉：加法 66%，减法 0%，与基座一模一样。全参微调没有这个选项。'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
