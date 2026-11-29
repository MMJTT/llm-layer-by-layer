/* ---------- data: one real forward pass of a tiny 2-head attention ---------- */
const TOK = ['我', '爱', '吃', '苹果'], IDS = [463, 2043, 4177, 5504];
const n = 4, d = 8, H2 = 2, dh = 4;
const r = RNG(20261128);
const X = randM(r, n, d, 0.8), WQ = randM(r, d, d, 0.45), WK = randM(r, d, d, 0.45), WV = randM(r, d, d, 0.45), WO = randM(r, d, d, 0.4);
const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV);
const HD = [0, 1].map(h => {
  const q = sub(Q, h * dh, h * dh + dh), k = sub(K, h * dh, h * dh + dh), v = sub(V, h * dh, h * dh + dh);
  const S = matmul(q, T(k)), Ss = S.map(rw => rw.map(x => x / Math.sqrt(dh)));
  const A = Ss.map((rw, i) => { const m = Math.max(...rw.slice(0, i + 1)); const e = rw.map((x, j) => j <= i ? Math.exp(x - m) : 0); const z = e.reduce((a, b) => a + b, 0); return e.map(x => x / z); });
  return {q, k, v, S, Ss, A, O: matmul(A, v)};
});
const OC = HD[0].O.map((rw, i) => rw.concat(HD[1].O[i]));
const Y = matmul(OC, WO);
const nul = (a, b) => Array.from({length: a}, () => Array(b).fill(null));

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(500, Math.min(600, W * 1.42))) : Math.round(Math.max(470, Math.min(590, W * 0.62)));
  const padX = nar ? 10 : 24, RL = nar ? 38 : 50, RR = nar ? 46 : 64, gap = nar ? 12 : 22, padT = 30, padB = 50;
  function sys(lc, rc, tr, br) {
    const cs = Math.min(58, (W - 2 * padX - RL - RR - gap) / (lc + rc), (H - padT - padB - gap) / (tr + br));
    const tw = RL + (lc + rc) * cs + gap + RR, th = padT + (tr + br) * cs + gap + padB;
    const ox = (W - tw) / 2 + RL, oy = Math.max(0, (H - th) / 2) + padT;
    const A = {x: ox, y: oy + tr * cs + gap}, B = {x: ox + lc * cs + gap, y: oy};
    return {cs, A, B, C: {x: B.x, y: A.y}, Q: {x: ox - RL, y: oy, w: lc * cs + RL - 6, h: tr * cs}};
  }
  return {W, H, nar, padX, RL, gap, sys};
}

/* ---------- small builders ---------- */
const tokRL = TOK.slice();
function formula(L, g, s, sub2) {
  const out = [{t: 'text', k: 'fx', x: g.Q.x + 4, y: g.Q.y + Math.min(46, g.Q.h * 0.42), s, cls: g.Q.w < 220 ? 't-big sm' : 't-big'}];
  if (sub2 && g.Q.w >= 220) out.push({t: 'text', k: 'fx2', x: g.Q.x + 4, y: g.Q.y + Math.min(46, g.Q.h * 0.42) + 26, s: sub2, cls: 't-sm'});
  return out;
}
const terms = (a, b, k = 4) => a.slice(0, k).map((x, t) => `${F(x)}×${b[t] < 0 ? '(' + F(b[t]) + ')' : F(b[t])}`).join(' + ') + (a.length > k ? ' + …' : '');
function sweep(t, rows, cols) {
  const total = rows * cols, rev = t >= 1 ? total : Math.floor(t * total);
  const idx = Math.min(total - 1, rev), i = Math.floor(idx / cols), j = idx % cols;
  return {rev, i, j, on: t < 1};
}
function projScene(L, t, o) {
  const sw = sweep(t, 4, 8), A = o.A, Wm = o.Wm, R = o.R;
  let g, cs, nodes;
  const hb = sw.on ? {r: sw.i, c: 0, h: 1, w: 8} : null;
  if (!L.nar) {
    g = L.sys(8, 8, 8, 4); cs = g.cs;
    nodes = [{t: 'mat', k: o.kA, x: g.A.x, y: g.A.y, data: A, cs, kind: o.cA, name: o.nA, label: o.nA, shape: '[4, 8]', lpos: 'bottom', rl: tokRL, boxes: [hb]}];
    nodes.push(...formula(L, g, o.f1, o.f2));
  } else {
    const gv = 10, RR = 44;
    cs = Math.min(40, (L.W - 2 * L.padX - L.RL - RR - gv) / 9, (L.H - 30 - 140 - L.gap) / 12);
    const ox = (L.W - (L.RL + 9 * cs + gv + RR)) / 2 + L.RL, oy = 34;
    g = {cs, A: {x: ox, y: oy}, B: {x: ox + cs + gv, y: oy}, C: {x: ox + cs + gv, y: oy + 8 * cs + L.gap + 6}};
    nodes = [{t: 'mat', k: o.kA, x: g.A.x, y: g.A.y, data: A, cs, kind: o.cA, name: o.nA, label: `${o.nA.toLowerCase()}_{${TOK[sw.i]}}`, shape: '', live: true,
      pos: (i, j) => [0, j], op: (i) => i === sw.i ? 1 : 0}];
    nodes.push({t: 'text', k: 'fx', x: L.W / 2, y: g.C.y + 4 * cs + 70, s: o.f1, cls: 't-big sm t-c'});
  }
  nodes.push(
    {t: 'mat', k: o.kW, x: g.B.x, y: g.B.y, data: Wm, cs, kind: o.cW, name: o.nW, label: o.lW, shape: '', vmax: o.vmW,
      boxes: [sw.on ? {r: 0, c: sw.j, h: 8, w: 1} : null]},
    {t: 'text', k: 'wshape', x: g.B.x + 8 * cs + 8, y: g.B.y + 4 * cs + 5, s: '[8, 8]', cls: 't-sm'},
    {t: 'mat', k: o.kR, x: g.C.x, y: g.C.y, data: R, cs, kind: o.cR, name: o.nR, label: o.nR, shape: '[4, 8]', lpos: 'bottom', reveal: sw.rev, rl: L.nar ? tokRL : null,
      boxes: [sw.on ? {r: sw.i, c: sw.j, h: 1, w: 1, a: true} : null]});
  const xi = A[sw.i], wc = Wm.map(rw => rw[sw.j]);
  const ro = `<b>${o.nR}</b>[${TOK[sw.i]}, 第 ${sw.j} 列] = <span class="m">${o.nA.toLowerCase()}</span><sub>${TOK[sw.i]}</sub> · <span class="m">W</span><sub>${o.sW}</sub>[:, ${sw.j}] = ${terms(xi, wc)}（8 项相乘再求和）= <b>${F(R[sw.i][sw.j])}</b>`;
  return {nodes, ro};
}
function proj(L, t, which) {
  const nm = which.toUpperCase();
  return projScene(L, t, {A: X, kA: 'X', cA: 'x', nA: 'X', Wm: {q: WQ, k: WK, v: WV}[which], kW: 'W' + nm, cW: which, nW: 'W_' + nm, lW: `W_{${nm}}`, sW: nm, vmW: 1.2,
    R: {q: Q, k: K, v: V}[which], kR: nm, cR: which, nR: nm, f1: `${nm} = X · W_{${nm}}`, f2: 'nn.Linear(8, 8, bias=False)'});
}
function headSplit(L, t) {
  const e = ease(t), sg = 0.6 * e, nodes = [];
  if (!L.nar) {
    const cs = Math.min(40, (L.W - 2 * L.padX - L.RL - 2 * 30) / (3 * (8 + 0.6)));
    const mw = (8 + 0.6) * cs, tot = L.RL + 3 * mw + 60, ox = (L.W - tot) / 2 + L.RL, y = L.H / 2 - 2 * cs;
    [['Q', Q, 'q'], ['K', K, 'k'], ['V', V, 'v']].forEach(([nm, M, kd], m) => {
      const x = ox + m * (mw + 30);
      nodes.push({t: 'mat', k: nm, x, y, data: M, cs, kind: kd, name: nm, label: nm, shape: '[4, 2, 4]', lpos: 'bottom', rl: m === 0 ? tokRL : null,
        pos: (i, j) => [j + (j >= 4 ? sg : 0), i]});
      [0, 1].forEach(h => nodes.push({t: 'text', k: `hl${m}${h}`, x: x + (h * (4 + sg) + 2) * cs, y: y - 12, s: `头 ${h + 1}`, cls: 't-sm t-c', o: e}));
    });
  } else {
    const cs = Math.min(38, (L.W - 2 * L.padX - L.RL) / 8.6, (L.H - 3 * 62 - 30) / 12), bh = 4 * cs + 62, oy = Math.max(26, (L.H - 3 * bh) / 2 + 20);
    const ox = (L.W - (L.RL + 8.6 * cs)) / 2 + L.RL;
    [['Q', Q, 'q'], ['K', K, 'k'], ['V', V, 'v']].forEach(([nm, M, kd], m) => {
      const y = oy + m * bh;
      nodes.push({t: 'mat', k: nm, x: ox, y, data: M, cs, kind: kd, name: nm, label: nm + '  [4, 2, 4]', shape: '', lpos: 'bottom', rl: tokRL,
        pos: (i, j) => [j + (j >= 4 ? sg : 0), i]});
      [0, 1].forEach(h => nodes.push({t: 'text', k: `hl${m}${h}`, x: ox + (h * (4 + sg) + 2) * cs, y: y - 10, s: `头 ${h + 1}`, cls: 't-sm t-c', o: e}));
    });
  }
  nodes.forEach(nd => { if (nd.t === 'mat') nd.live = true; });
  return nodes;
}
/* the per-head scene: Q_h at A, K_h^T at B, S at C */
function headScene(L, extra) {
  const g = L.sys(4, 4, 4, 4), cs = g.cs, hq = HD[0];
  const nodes = [
    {t: 'mat', k: 'Q', x: g.A.x, y: g.A.y, data: Q, cs, kind: 'q', name: 'Q₁', label: 'Q_{1}', shape: '[4, 4]', lpos: 'bottom', rl: tokRL,
      pos: (i, j) => [j, i], op: (i, j) => j < 4 ? 1 : 0, boxes: [extra.qb || null]},
    {t: 'mat', k: 'K', x: g.B.x, y: g.B.y, data: K, cs, kind: 'k', name: 'K₁ᵀ', label: '', shape: '', pos: (i, j) => [i, j], op: (i, j) => j < 4 ? 1 : 0,
      boxes: [extra.kb || null]},
    ...TOK.map((tk, j) => ({t: 'text', k: 'kt' + j, x: g.B.x + (j + .5) * cs, y: g.B.y - 10, s: tk, cls: 't-sm t-c'})),
    {t: 'text', k: 'kname', x: g.B.x + 4 * cs + 8, y: g.B.y + 2 * cs - 4, s: 'K_{1}^{T}', cls: 't-big sm'},
    {t: 'text', k: 'kshape', x: g.B.x + 4 * cs + 8, y: g.B.y + 2 * cs + 16, s: '[4, 4]', cls: 't-sm'}
  ];
  return {g, cs, hq, nodes};
}

/* ---------- steps ---------- */
const steps = [
{title: '一句话先变成 token', dur: 1600,
 body: '<p>模型看不到汉字，只看到整数。tokenizer 用 BPE 词表把「我爱吃苹果」切成 4 个 token，每个 token 对应词表里的一个编号。</p><p>MiniMind 的词表有 <b>6400</b> 个 token，所以编号都在 0 到 6399 之间。「苹果」是常见词，被合成了一个 token。</p>',
 f: 'input_ids = [463, 2043, 4177, 5504]',
 shapes: [['input_ids', '[1, 4]（batch=1，长度 4）']],
 code: 'ids = tokenizer("我爱吃苹果")["input_ids"]\n<span class="c"># 第 0 章：BPE 分词与 chat template</span>',
 draw(L, t) {
  const cw = TOK.map(s => s.length > 1 ? 76 : 58), gapc = L.nar ? 12 : 22;
  const tw = cw.reduce((a, b) => a + b, 0) + gapc * 3, x0 = (L.W - tw) / 2, y = L.H * 0.42;
  let x = x0; const nodes = [{t: 'text', k: 'sent', x: L.W / 2, y: L.H * 0.2, s: '「我爱吃苹果」', cls: 't-ttl t-c'},
    {t: 'path', k: 'sa', d: `M${L.W / 2} ${L.H * 0.2 + 14}L${L.W / 2} ${y - 18}`, cls: 'arr', mk: 'ink2'},
    {t: 'text', k: 'enc', x: L.W / 2 + 10, y: (L.H * 0.2 + y) / 2 + 2, s: 'tokenizer.encode', cls: 't-sm'}];
  TOK.forEach((s, i) => {
    nodes.push({t: 'box', k: 'tok' + i, x, y, w: cw[i], h: 48, label: s, lcls: 't-ttl', from: [L.W / 2 - cw[i] / 2, L.H * 0.2 - 24]});
    nodes.push({t: 'text', k: 'id' + i, x: x + cw[i] / 2, y: y + 76, s: String(IDS[i]), cls: 't-mid t-c', o: seg(t, .35, .9), fill: 'accent'});
    x += cw[i] + gapc;
  });
  nodes.push({t: 'text', k: 'vocab', x: L.W / 2, y: y + 116, s: '词表大小 vocab_size = 6400', cls: 't-sm t-c', o: seg(t, .6, 1)});
  return nodes;
 }},
{title: '查 embedding 表，得到 X', dur: 2000,
 body: '<p><b>embed_tokens</b> 是一张 6400 行的表，每行是一个 token 的向量。查表就是按编号取出那一行，没有任何乘法。</p><p>真实 MiniMind 每行 768 维；这里缩到 <b>8 维</b>，方便把每个数都画出来。4 个 token 叠起来就是输入矩阵 <b>X</b>，形状 [4, 8]。灰色深浅表示数值大小，负数偏暖灰。</p>',
 f: 'X = E[input_ids]',
 shapes: [['E', '[6400, 8]（官方 [6400, 768]）'], ['X', '[4, 8]（官方 [4, 768]）']],
 code: 'self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)\nhidden_states = self.dropout(self.embed_tokens(input_ids))',
 draw(L, t) {
  const nodes = [], showT = !L.nar;
  const chipW = L.nar ? 60 : 76, tabW = showT ? 54 : 0, gE = L.nar ? 14 : 46;
  const cs = Math.min(52, (L.W - 2 * L.padX - chipW - tabW - (showT ? 2 : 1) * gE) / 8);
  const tw = chipW + tabW + (showT ? 2 : 1) * gE + 8 * cs, x0 = (L.W - tw) / 2;
  const my = (L.H - 4 * cs) / 2 - 10, xX = x0 + chipW + tabW + (showT ? 2 : 1) * gE;
  TOK.forEach((s, i) => {
    const cy = my + (i + .5) * cs;
    const ch = L.nar ? Math.min(40, cs - 4) : 46;
    nodes.push({t: 'box', k: 'tok' + i, x: x0, y: cy - ch / 2, w: chipW, h: ch, label: s, sub: L.nar ? '' : String(IDS[i]), lcls: 't-ttl'});
    nodes.push({t: 'text', k: 'id' + i, x: x0 + chipW / 2, y: cy + 36, s: '', cls: 't-sm t-c'});
  });
  if (showT) {
    const tx = x0 + chipW + gE, ty = 26, th = L.H - 80;
    nodes.push({t: 'box', k: 'etab', x: tx, y: ty, w: tabW, h: th, rx: 6, fill: 'x', tint: .1, label: '', sub: ''});
    nodes.push({t: 'text', k: 'etl', x: tx + tabW / 2, y: ty + th + 22, s: 'E  [6400, 8]', cls: 't-sm t-c'});
    IDS.forEach((id, i) => {
      const sy = ty + 4 + id / 6400 * (th - 8), cy = my + (i + .5) * cs, a = seg(t, i * .18, i * .18 + .4);
      nodes.push({t: 'box', k: 'stripe' + i, x: tx - 3, y: sy - 3, w: tabW + 6, h: 6, rx: 2, fill: 'x', label: '', o: .25 + .75 * a});
      nodes.push({t: 'path', k: 'l1' + i, d: `M${x0 + chipW} ${cy}C${tx - 18} ${cy},${tx - 22} ${sy},${tx - 4} ${sy}`, cls: 'arr', o: a});
      nodes.push({t: 'path', k: 'l2' + i, d: `M${tx + tabW + 4} ${sy}C${xX - 24} ${sy},${xX - 30} ${cy},${xX - 6} ${cy}`, cls: 'arr', mk: 'ink2', o: a});
    });
  } else {
    TOK.forEach((s, i) => { const cy = my + (i + .5) * cs; nodes.push({t: 'path', k: 'l2' + i, d: `M${x0 + chipW + 2} ${cy}L${xX - 6} ${cy}`, cls: 'arr', mk: 'ink2', o: seg(t, i * .18, i * .18 + .4)}); });
  }
  nodes.push({t: 'mat', k: 'X', x: xX, y: my, data: X, cs, kind: 'x', name: 'X', label: 'X', shape: '[4, 8]', lpos: 'bottom', vis: (i) => t >= 1 || t > i * .18 + .25});
  return nodes;
 }},
{title: 'Q = X · W<sub>Q</sub>：逐格算出 Query', dur: 7000, hold: 2000,
 body: '<p>三个线性层把同一份 X 变成三种角色：<span class="q">Q（Query，我要找什么）</span>、<span class="k">K（Key，我能提供什么）</span>、<span class="v">V（Value，我真正的内容）</span>。</p><p>看动画：<b>X 的第 i 行</b> 和 <b>W<sub>Q</sub> 的第 j 列</b> 逐项相乘再相加，就落在 Q 的 (i, j) 格。这个摆法里，行和列正好在结果格交汇。</p><p>点或悬停任意格子可以看到具体数值。</p>',
 f: 'q<sub>ij</sub> = Σ<sub>k</sub> x<sub>ik</sub> · W<sub>Q</sub>[k, j]',
 shapes: [['X', '[4, 8]'], ['W<sub>Q</sub>', '[8, 8]（官方 [768, 8×96]）'], ['Q', '[4, 8]']],
 code: 'self.q_proj = nn.Linear(config.hidden_size,\n    config.num_attention_heads * self.head_dim, bias=False)\nxq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)',
 draw: (L, t) => proj(L, t, 'q')},
{title: 'K = X · W<sub>K</sub>', dur: 3200, hold: 1400,
 body: '<p>同样的 X，换一组权重 W<sub>K</sub>，得到 <span class="k">K</span>。Q 和 K 的作用是配对：后面每个 token 的 Q 会去和所有 token 的 K 做点积，点积越大越「对得上」。</p><p>三个投影共用输入、各学各的权重，所以同一个词可以「问」一件事、「被找」时又展示另一面。</p>',
 f: 'K = X · W<sub>K</sub>',
 shapes: [['W<sub>K</sub>', '[8, 8]（官方 [768, 4×96]，见最后一步 GQA）'], ['K', '[4, 8]']],
 code: 'self.k_proj = nn.Linear(config.hidden_size,\n    self.num_key_value_heads * self.head_dim, bias=False)',
 draw: (L, t) => proj(L, t, 'k')},
{title: 'V = X · W<sub>V</sub>', dur: 3200, hold: 1400,
 body: '<p><span class="v">V</span> 是每个 token 真正要「交出去」的内容。注意力权重算出来以后，输出就是各个 V 行的加权平均。</p><p>到这里只是三次普通矩阵乘法，时间复杂度和序列长度成正比；真正的「注意力」从下一步的拆头开始。</p>',
 f: 'V = X · W<sub>V</sub>',
 shapes: [['W<sub>V</sub>', '[8, 8]'], ['V', '[4, 8]']],
 code: 'self.v_proj = nn.Linear(config.hidden_size,\n    self.num_key_value_heads * self.head_dim, bias=False)',
 draw: (L, t) => proj(L, t, 'v')},
{title: '拆成 2 个头', dur: 1400,
 body: '<p>8 维的 Q、K、V 各自按列切成 <b>2 个头，每头 4 维</b>（head_dim = d / heads）。每个头独立做一遍注意力，可以学到不同的关系，比如一个头看语法搭配、另一个头看指代。</p><p>代码里只是 <b>view + transpose</b>，数据本身一个数都没变，只是换了看法。</p>',
 f: '[4, 8] → [4, 2, 4] → [2, 4, 4]',
 shapes: [['Q, K, V', '[batch, seq, heads, head_dim] = [1, 4, 2, 4]'], ['transpose 后', '[1, 2, 4, 4]']],
 code: 'xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)\nxk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)\n<span class="c"># ……之后 transpose(1, 2)：把 heads 放到前面</span>',
 draw: (L, t) => headSplit(L, t)},
{title: '只看头 1：把 K 转置', dur: 0, hold: 2200,
 body: '<p>接下来几步只跟踪<b>头 1</b>，头 2 完全一样、并行计算。</p><p>为了让「每个 Q 和每个 K 都做一次点积」变成一次矩阵乘法，把 K<sub>1</sub> 转置成 K<sub>1</sub><sup>T</sup>：原来每行是一个 token，现在<b>每列是一个 token</b>。看格子是怎么沿对角线翻过去的。</p>',
 f: 'K<sub>1</sub> [4, 4] → K<sub>1</sub><sup>T</sup> [4, 4]',
 shapes: [['Q<sub>1</sub>', '[4, 4]  行 = 查询 token'], ['K<sub>1</sub><sup>T</sup>', '[4, 4]  列 = 被查 token']],
 code: 'xk.transpose(-2, -1)',
 draw(L, t) {
  const h = headScene(L, {}), g = h.g;
  return [...h.nodes, {t: 'mat', k: 'S', x: g.C.x, y: g.C.y, data: nul(4, 4), cs: h.cs, kind: 's', name: 'S', label: 'S', shape: '[4, 4]', lpos: 'bottom'},
    ...formula(L, g, 'S = Q_{1} · K_{1}^{T}', '每格 = 一对 token 的相似度')];
 }},
{title: 'S = Q · K<sup>T</sup>：每对 token 打分', dur: 5200, hold: 1800,
 body: '<p>S 的第 i 行第 j 列，就是 <span class="q">token i 的 query</span> 和 <span class="k">token j 的 key</span> 的点积：方向越一致，分数越高。</p><p>4 个 token 两两配对，一共 4×4 = 16 个分数。序列长度为 n 时是 n² 个，这就是注意力计算量随长度平方增长的来源。</p>',
 f: 's<sub>ij</sub> = q<sub>i</sub> · k<sub>j</sub> = Σ<sub>c</sub> q<sub>ic</sub> k<sub>jc</sub>',
 shapes: [['S', '[4, 4]（官方 [batch, 8, n, n]）']],
 code: 'scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)\n<span class="c"># 这一步先只看 @ 的部分</span>',
 draw(L, t) {
  const sw = sweep(t, 4, 4);
  const h = headScene(L, {qb: sw.on ? {r: sw.i, c: 0, h: 1, w: 4} : null, kb: sw.on ? {r: 0, c: sw.j, h: 4, w: 1} : null}), g = h.g;
  const nodes = [...h.nodes, {t: 'mat', k: 'S', x: g.C.x, y: g.C.y, data: h.hq.S, cs: h.cs, kind: 's', name: 'S', label: 'S', shape: '[4, 4]', lpos: 'bottom', reveal: sw.rev,
    boxes: [sw.on ? {r: sw.i, c: sw.j, h: 1, w: 1, a: true} : null]}, ...formula(L, g, 'S = Q_{1} · K_{1}^{T}', '每格 = 一对 token 的相似度')];
  const qi = h.hq.q[sw.i], kj = h.hq.k[sw.j];
  return {nodes, ro: `<b>S</b>[${TOK[sw.i]}, ${TOK[sw.j]}] = <span class="m">q</span><sub>${TOK[sw.i]}</sub> · <span class="m">k</span><sub>${TOK[sw.j]}</sub> = ${terms(qi, kj)} = <b>${F(h.hq.S[sw.i][sw.j])}</b>`};
 }},
{title: '除以 √d<sub>k</sub>', dur: 1600, hold: 2400,
 body: '<p>如果 q、k 的每一维都是均值 0、方差 1，那么 d<sub>k</sub> 维点积的方差约等于 <b>d<sub>k</sub></b>。维度一大，分数就很大，softmax 会几乎变成 one-hot，梯度接近 0，训练不动。</p><p>除以 √d<sub>k</sub> 把方差拉回 1 左右。这里 d<sub>k</sub> = 4，所以每个分数除以 2；MiniMind 的 head_dim = 96，除以 √96 ≈ 9.8。</p>',
 f: 'S′ = S / √d<sub>k</sub> <span class="n">（d<sub>k</sub> = 4 → 除以 2）</span>',
 shapes: [['S′', '[4, 4]']],
 code: 'scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)',
 draw(L, t) {
  const h = headScene(L, {}), g = h.g, e = ease(t), hq = h.hq;
  const D = hq.S.map((rw, i) => rw.map((v, j) => lerp(v, hq.Ss[i][j], e)));
  return {nodes: [...h.nodes, {t: 'mat', k: 'S', x: g.C.x, y: g.C.y, data: D, cs: h.cs, kind: 's', name: 'S′', label: t < .5 ? 'S' : 'S / √d_{k}', shape: '[4, 4]', lpos: 'bottom', vmax: 2.2},
    ...formula(L, g, 'S / √4 = S / 2', '防止 softmax 过尖')],
   ro: `例：S[${TOK[3]}, ${TOK[0]}] = ${F(hq.S[3][0])} → ${F(hq.S[3][0])} / 2 = <b>${F(hq.Ss[3][0])}</b>`};
 }},
{title: '因果掩码：不许偷看后文', dur: 1500, hold: 2400,
 body: '<p>语言模型是从左往右逐字生成的，第 i 个 token 只能看见位置 ≤ i 的 token。所以把 S 的<b>右上三角</b>（j &gt; i）全部加上 −∞。</p><p>softmax 里 e<sup>−∞</sup> = 0，这些位置的权重会变成 0。训练时整句一起并行算，靠这个掩码保证和逐字生成时看到的东西一致。</p>',
 f: 'S′<sub>ij</sub> = −∞ <span class="n">当 j &gt; i</span>',
 shapes: [['mask', '上三角 triu(1)，[4, 4]']],
 code: 'if self.is_causal:\n    scores[:, :, :, -seq_len:] += torch.full(\n        (seq_len, seq_len), float("-inf")).triu(1)',
 draw(L, t) {
  const h = headScene(L, {}), g = h.g, hq = h.hq;
  const order = [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]], k = Math.floor(t * 6.01);
  const m = new Set(order.slice(0, k).map(([a, b]) => a * 4 + b));
  return [...h.nodes, {t: 'mat', k: 'S', x: g.C.x, y: g.C.y, data: hq.Ss, cs: h.cs, kind: 's', name: 'S′', label: 'S / √d_{k} + mask', shape: '[4, 4]', lpos: 'bottom', vmax: 2.2,
    mask: (i, j) => m.has(i * 4 + j)}, ...formula(L, g, 'mask：j > i → −∞', '「我」只看得到自己')];
 }},
{title: 'softmax：每行变成概率', dur: 2200, hold: 2600,
 body: '<p>对每一<b>行</b>做 softmax：先取 e 的指数，再除以这一行的总和。负数也变成正数，大的更大，并且每行加起来正好等于 <b>1</b>。</p><p>这一行就是「这个 token 应该把多少注意力分给前面每个 token」。第一行只有自己，所以「我」对「我」的权重一定是 1。</p>',
 f: 'a<sub>ij</sub> = e<sup>s′<sub>ij</sub></sup> / Σ<sub>j′≤i</sub> e<sup>s′<sub>ij′</sub></sup>',
 shapes: [['A', '[4, 4]，每行和为 1']],
 code: 'F.softmax(scores, dim=-1)   <span class="c"># dim=-1：沿最后一维（每行）归一化</span>',
 draw(L, t) {
  const h = headScene(L, {}), g = h.g, hq = h.hq, e = ease(t);
  const D = hq.Ss.map((rw, i) => rw.map((v, j) => j > i ? (e > .5 ? 0 : null) : lerp(v, hq.A[i][j], e)));
  const nodes = [...h.nodes, {t: 'mat', k: 'S', x: g.C.x, y: g.C.y, data: D, cs: h.cs, kind: e > .5 ? 'p' : 's', name: 'A', label: e > .5 ? 'A = softmax(S′)' : 'S / √d_{k} + mask', shape: '[4, 4]', lpos: 'bottom', vmax: e > .5 ? 1 : 2.2,
    mask: (i, j) => j > i && e <= .5}, ...formula(L, g, 'softmax(·)', '按行归一化')];
  TOK.forEach((_, i) => nodes.push({t: 'text', k: 'sum' + i, x: g.C.x + 4 * h.cs + 8, y: g.C.y + (i + .5) * h.cs + 5, s: 'Σ=1', cls: 't-sm', o: seg(t, .7, 1)}));
  const rw = hq.Ss[3];
  return {nodes, ro: `「苹果」这一行：[${rw.map(x => F(x)).join(', ')}] → e<sup>x</sup> 再归一化 → <b>[${hq.A[3].map(x => F(x)).join(', ')}]</b>，加起来 = 1`};
 }},
{title: '看懂注意力：谁在看谁', dur: 4400, hold: 3000,
 body: '<p>把 A 画成连线：下排是<b>查询 token</b>，上排是<b>被看的 token</b>，线越粗权重越大。动画会依次换查询 token；点下排任意 token 可以固定它。</p><p>两个头的权重不一样，这就是多头的意义。这里的权重是随机初始化算出来的，所以图案本身没有语言学含义；训练后的模型会学出有规律的头。</p>',
 f: '每个查询 token 的线加起来 = 1',
 shapes: [['A<sub>1</sub>, A<sub>2</sub>', '各 [4, 4]']],
 code: '<span class="c"># 第 2 章里画过训练后模型的注意力热力图</span>',
 draw(L, t, st) {
  const sel = st.sel != null ? st.sel : (t >= 1 ? 3 : Math.min(3, Math.floor(t * 4)));
  const nodes = [], pan = L.nar ? [[0, 0], [0, 1]] : [[0, 0], [1, 0]];
  const pw = L.nar ? L.W - 2 * L.padX : (L.W - 2 * L.padX - 30) / 2, ph = L.nar ? (L.H - 40) / 2 : L.H - 70;
  [0, 1].forEach(hh => {
    const px = L.padX + pan[hh][0] * (pw + 30), py = 24 + pan[hh][1] * (ph + 20);
    const cw = Math.min(70, (pw - 20) / 4 - 8), step = (pw - 20) / 4;
    const yTop = py + 34, yBot = py + ph - 50;
    nodes.push({t: 'text', k: 'ph' + hh, x: px + pw / 2, y: py + 12, s: `头 ${hh + 1}`, cls: 't-ttl t-c'});
    const A = HD[hh].A;
    TOK.forEach((tk, j) => {
      const cx = px + 10 + step * (j + .5);
      nodes.push({t: 'box', k: `kt${hh}${j}`, x: cx - cw / 2, y: yTop, w: cw, h: 36, label: tk, fill: 'k', tint: j <= sel ? .14 + .5 * A[sel][j] : .04, stroke: j <= sel ? 'k' : null, o: j <= sel ? 1 : .45});
      nodes.push({t: 'text', k: `pc${hh}${j}`, x: cx, y: yTop - 8, s: j <= sel ? Math.round(A[sel][j] * 100) + '%' : '', cls: 't-sm t-c'});
      nodes.push({t: 'box', k: `qt${hh}${j}`, x: cx - cw / 2, y: yBot, w: cw, h: 36, label: tk, fill: 'q', tint: j === sel ? .9 : .08, tc: j === sel ? 'lt' : null, stroke: j === sel ? 'q' : null,
        click: () => { st.sel = j; P.render(); }});
    });
    TOK.forEach((_, j) => {
      const xq = px + 10 + step * (sel + .5), xk = px + 10 + step * (j + .5), w = j <= sel ? A[sel][j] : 0;
      nodes.push({t: 'path', k: `ln${hh}${j}`, d: `M${xq} ${yBot - 4}C${xq} ${(yTop + yBot) / 2},${xk} ${(yTop + yBot) / 2},${xk} ${yTop + 40}`, cls: 'pth', stroke: 's', sw: 1 + 16 * w, o: w > 0 ? .25 + .75 * w : 0});
    });
    nodes.push({t: 'text', k: 'ql' + hh, x: px + pw / 2, y: yBot + 58, s: L.nar && hh === 0 ? '' : '查询 token（点我切换）', cls: 't-sm t-c'});
  });
  return {nodes, ro: `查询「${TOK[sel]}」：头 1 → [${HD[0].A[sel].slice(0, sel + 1).map(x => Math.round(x * 100) + '%').join(', ')}]，头 2 → [${HD[1].A[sel].slice(0, sel + 1).map(x => Math.round(x * 100) + '%').join(', ')}]`};
 }},
{title: 'O = A · V：按权重混合内容', dur: 5200, hold: 1800,
 body: '<p>有了权重，输出就是 <span class="v">V</span> 各行的加权和：每个 token 的输出向量 = 它看向的那些 token 的 value 的加权平均。</p><p>看 A 的第 i 行和 V 的第 j 列相乘：「吃」这一行的输出，主要由它权重最大的那几个 token 的 value 组成。</p>',
 f: 'o<sub>i</sub> = Σ<sub>j</sub> a<sub>ij</sub> · v<sub>j</sub>',
 shapes: [['A<sub>1</sub>', '[4, 4]'], ['V<sub>1</sub>', '[4, 4]'], ['O<sub>1</sub>', '[4, 4]']],
 code: 'output = F.softmax(scores, dim=-1).type_as(xq) @ xv',
 draw(L, t) {
  const g = L.sys(4, 4, 4, 4), cs = g.cs, hq = HD[0], sw = sweep(t, 4, 4);
  const nodes = [
    {t: 'mat', k: 'S', x: g.A.x, y: g.A.y, data: hq.A, cs, kind: 'p', name: 'A', label: 'A_{1}', shape: '[4, 4]', lpos: 'bottom', vmax: 1, rl: tokRL,
      boxes: [sw.on ? {r: sw.i, c: 0, h: 1, w: 4} : null]},
    {t: 'mat', k: 'V', x: g.B.x, y: g.B.y, data: V, cs, kind: 'v', name: 'V₁', label: 'V_{1}', shape: '', rl: tokRL, op: (i, j) => j < 4 ? 1 : 0,
      boxes: [sw.on ? {r: 0, c: sw.j, h: 4, w: 1} : null]},
    {t: 'text', k: 'vshape', x: g.B.x + 4 * cs + 8, y: g.B.y + 2 * cs + 5, s: '[4, 4]', cls: 't-sm'},
    {t: 'mat', k: 'O', x: g.C.x, y: g.C.y, data: hq.O, cs, kind: 'o', name: 'O₁', label: 'O_{1}', shape: '[4, 4]', lpos: 'bottom', reveal: sw.rev,
      boxes: [sw.on ? {r: sw.i, c: sw.j, h: 1, w: 1, a: true} : null]},
    {t: 'text', k: 'fx', x: g.Q.x + 4, y: g.Q.y + 24, s: 'O_{1} = A_{1} · V_{1}', cls: 't-big'}];
  const a = hq.A[sw.i];
  const parts = a.map((w, j) => w > 0 ? `${F(w)}×v<sub>${TOK[j]}</sub>` : null).filter(Boolean).join(' + ');
  return {nodes, ro: `<span class="m">o</span><sub>${TOK[sw.i]}</sub> = ${parts}；第 ${sw.j} 维 = <b>${F(hq.O[sw.i][sw.j])}</b>`};
 }},
{title: '两个头的输出拼起来', dur: 1800, hold: 2000,
 body: '<p>头 2 同时算出了自己的 <span class="o">O<sub>2</sub></span>。把两个 [4, 4] 沿最后一维拼接，又回到 [4, 8]，和输入 X 的形状一样。</p><p>代码里就是先 transpose 回 [batch, seq, heads, head_dim]，再 reshape 把最后两维合并。</p>',
 f: 'concat(O<sub>1</sub>, O<sub>2</sub>) → [4, 8]',
 shapes: [['O<sub>1</sub>, O<sub>2</sub>', '各 [4, 4]'], ['O', '[4, 8]']],
 code: 'output = output.transpose(1, 2).reshape(bsz, seq_len, -1)',
 draw(L, t) {
  const e = ease(t), cs = Math.min(50, (L.W - 2 * L.padX - L.RL) / 8.4);
  const ox = (L.W - (L.RL + 8 * cs)) / 2 + L.RL, oy = L.H / 2 - 4.5 * cs;
  return [{t: 'mat', k: 'O', x: ox, y: oy, data: OC, cs, kind: 'o', name: 'O', label: e > .6 ? 'O = concat(O_{1}, O_{2})' : '', shape: '', lpos: 'bottom', rl: tokRL, live: true,
      pos: (i, j) => j < 4 ? [j, i] : [j + lerp(.6, 0, e), lerp(i + 5, i, e)]},
    {t: 'text', k: 'h1t', x: ox + 2 * cs, y: oy - 12, s: '头 1 输出', cls: 't-sm t-c'},
    {t: 'text', k: 'h2t', x: ox + (6 + lerp(.6, 0, e)) * cs, y: oy + lerp(5, 0, e) * cs - 12, s: '头 2 输出', cls: 't-sm t-c'},
    {t: 'text', k: 'oshape', x: ox + 4 * cs, y: oy + lerp(9, 4, e) * cs + 44, s: e > .6 ? '[4, 8]' : '', cls: 't-sm t-c'}];
 }},
{title: '输出投影 W<sub>O</sub>，再加回残差', dur: 3200, hold: 2600,
 body: '<p>拼接只是把两个头并排放，头和头之间还没交流。最后乘一个 <span class="o">W<sub>O</sub></span> [8, 8]，把各头的信息混合起来。</p><p>得到的 Y 形状仍是 [4, 8]，在 MiniMindBlock 里会<b>加回输入</b>（残差连接）：h = x + Attention(RMSNorm(x))。这就是一个注意力子层的全部计算。</p>',
 f: 'Y = O · W<sub>O</sub>, &nbsp; h = x + Y',
 shapes: [['W<sub>O</sub>', '[8, 8]（官方 [768, 768]）'], ['Y', '[4, 8]']],
 code: 'output = self.resid_dropout(self.o_proj(output))\n<span class="c"># MiniMindBlock.forward：</span>\nhidden_states += residual',
 draw(L, t) {
  return projScene(L, t, {A: OC, kA: 'O', cA: 'o', nA: 'O', Wm: WO, kW: 'WO', cW: 'o', nW: 'W_O', lW: 'W_{O}', sW: 'O', vmW: 1.1,
    R: Y, kR: 'Y', cR: 'x', nR: 'Y', f1: 'Y = O · W_{O}', f2: 'o_proj，之后 h = x + Y'});
 }},
{title: 'MiniMind 真实规模：GQA', dur: 3000, hold: 4000,
 body: '<p>真实 MiniMind：hidden = 768，<span class="q">8 个 Q 头</span>，但只有 <span class="k">4 个 K</span>/<span class="v">V</span> 头，每头 96 维。每 2 个 Q 头共用一组 K、V（<b>GQA，分组查询注意力</b>），repeat_kv 把 K、V 复制一份对齐。</p><p>好处：k_proj、v_proj 各从 768×768 缩到 768×384，推理时 <b>KV cache 减半</b>。另外 MiniMind 在打分前还对 q、k 做了 RMSNorm（QK-Norm），并加上 RoPE 旋转位置编码。</p>',
 f: 'n_rep = 8 / 4 = 2',
 shapes: [['q_proj', '768 → 8×96 = 768'], ['k_proj, v_proj', '768 → 4×96 = 384'], ['scores', '[batch, 8, n, n]'], ['o_proj', '768 → 768']],
 code: 'xq, xk = self.q_norm(xq), self.k_norm(xk)\nxq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)\nxk = repeat_kv(xk, self.n_rep)  <span class="c"># 4 头 → 8 头</span>\noutput = F.scaled_dot_product_attention(\n    xq, xk, xv, is_causal=True)',
 draw(L, t) {
  const nodes = [], pw = L.W - 2 * L.padX, qw = Math.min(70, (pw - 7 * 8) / 8), gq = (pw - 8 * qw) / 7;
  const yQ = L.H * 0.13, yKV = L.H * 0.45, kvw = Math.min(150, (pw - 3 * 16) / 4), gkv = (pw - 4 * kvw) / 3;
  nodes.push({t: 'text', k: 'gt1', x: L.padX, y: yQ - 22, s: '8 个 Query 头（每头 96 维）', cls: 't-mid'});
  nodes.push({t: 'text', k: 'gt2', x: L.padX, y: yKV + 78, s: '4 组 Key / Value 头，每组服务 2 个 Q 头', cls: 't-mid'});
  for (let h = 0; h < 8; h++) {
    const x = L.padX + h * (qw + gq);
    nodes.push({t: 'box', k: 'qh' + h, x, y: yQ, w: qw, h: 46, label: L.nar ? 'Q' + (h + 1) : 'Q 头' + (h + 1), lcls: 't-sm', fill: 'q', tint: .18, stroke: 'q'});
    const g = h >> 1, kx = L.padX + g * (kvw + gkv) + kvw / 2, a = seg(t, g * .2, g * .2 + .35);
    nodes.push({t: 'path', k: 'gl' + h, d: `M${x + qw / 2} ${yQ + 48}C${x + qw / 2} ${(yQ + yKV) / 2},${kx} ${(yQ + yKV) / 2},${kx} ${yKV - 4}`, cls: 'pth', stroke: 'accent', sw: 2.5, o: a});
  }
  for (let g = 0; g < 4; g++) {
    const x = L.padX + g * (kvw + gkv), hw = kvw / 2 - 3;
    nodes.push({t: 'box', k: 'kh' + g, x, y: yKV, w: hw, h: 50, label: 'K' + (g + 1), lcls: 't-sm', fill: 'k', tint: .2, stroke: 'k'});
    nodes.push({t: 'box', k: 'vh' + g, x: x + hw + 6, y: yKV, w: hw, h: 50, label: 'V' + (g + 1), lcls: 't-sm', fill: 'v', tint: .2, stroke: 'v'});
  }
  const flow = L.nar ? ['X', 'qkv 投影', 'QK-Norm', 'RoPE', 'repeat_kv', '注意力', 'o_proj'] : ['X [n, 768]', 'q/k/v_proj', 'QK-Norm', 'RoPE', 'repeat_kv ×2', 'SDPA 注意力', 'o_proj'];
  const perRow = L.nar ? 4 : 7, fw = (pw - (perRow - 1) * 14) / perRow, fy = yKV + 112;
  flow.forEach((s, k) => {
    const r = Math.floor(k / perRow), c = k % perRow, x = L.padX + c * (fw + 14), y = fy + r * 58;
    nodes.push({t: 'box', k: 'fl' + k, x, y, w: fw, h: 40, rx: 8, label: s, lcls: 't-sm', fill: 'accent', tint: .07, o: seg(t, .5 + k * .06, .62 + k * .06)});
    if (c > 0) nodes.push({t: 'path', k: 'fa' + k, d: `M${x - 13} ${y + 20}L${x - 2} ${y + 20}`, cls: 'arr', mk: 'ink2', o: seg(t, .5 + k * .06, .62 + k * .06)});
  });
  return {nodes, ro: '参数对比（每层）：MHA 的 K、V 投影共 2×768×768 ≈ 118 万；GQA 只要 2×768×384 ≈ 59 万。KV cache 同样减半，这是面试常问点。'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
