/* ---------- data: 6 tokens, hidden d = 4, vocab = the 6 tokens; one MTP depth (D = 1) ---------- */
const TOK = ['我', '爱', '吃', '苹', '果', '。'];       /* t1..t6 ; token id = index */
const NT = 5, D4 = 4, LAM = 0.3;
const r = RNG(2024);
const EMB = randM(r, 6, D4, 0.8);                   /* Emb：每个 token 一行 [V, d] */
const H0 = randM(r, NT, D4, 1.4);                    /* 主模型最后一层输出 h^0：[T, d]（固定种子随机） */
const M1 = randM(r, D4, 2 * D4, 0.45);              /* M_1 ∈ R^{d×2d} */
const WQ = randM(r, D4, D4, 0.5), WK = randM(r, D4, D4, 0.5), WV = randM(r, D4, D4, 0.5), WO = randM(r, D4, D4, 0.5);
const W1 = randM(r, D4, 8, 0.4), W2 = randM(r, 8, D4, 0.4);
const WH = randM(r, 6, D4, 0.5);                    /* 共享输出头 [V, d] */
const rms = v => { const s = Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length + 1e-6); return v.map(x => x / s); };
const softmax = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), z = e.reduce((p, c) => p + c, 0); return e.map(x => x / z); };
const gelu = x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
const add = (A, B) => A.map((row, i) => row.map((v, j) => v + B[i][j]));
const rd = (A, d = 2) => A.map(row => row.map(v => +v.toFixed(d)));
/* depth-1 pipeline, exactly the notebook's MTPModule.forward + shared head */
const HN = H0.slice(0, NT - 1).map(rms);             /* RMSNorm(h^0_i), i = 1..4 */
const EI = [1, 2, 3, 4];                            /* t_{i+1} 的 id */
const EF = EI.map(id => EMB[id]);                   /* Emb(t_{i+1}) */
const EN = EF.map(rms);
const CAT = HN.map((h, i) => h.concat(EN[i]));       /* [4, 8] */
const HP = matmul(CAT, T_(M1));                     /* h'^1 = cat · M_1^T：[4, 4] */
function T_(A) { return A[0].map((_, j) => A.map(row => row[j])); }
const AN = HP.map(rms), Qb = matmul(AN, WQ), Kb = matmul(AN, WK), Vb = matmul(AN, WV);
const SC = Qb.map((q, i) => Kb.map((k, j) => j > i ? -Infinity : q.reduce((s, x, c) => s + x * k[c], 0) / 2));
const ATT = SC.map(softmax);
const X2 = add(HP, matmul(matmul(ATT, Vb), WO));
const H1 = add(X2, matmul(matmul(X2.map(rms), W1).map(row => row.map(gelu)), W2));
const P1 = H1.map(h => softmax(matmul([rms(h)], T_(WH))[0]));      /* [4, 6] */
const P0 = H0.map(h => softmax(matmul([rms(h)], T_(WH))[0]));      /* 主头 [5, 6] */
const LAB0 = [1, 2, 3, 4, 5], LAB1 = [2, 3, 4, 5];
const CE0 = P0.map((p, i) => -Math.log(p[LAB0[i]])), CE1 = P1.map((p, i) => -Math.log(p[LAB1[i]]));
const LMAIN = CE0.reduce((a, b) => a + b, 0) / NT, L1 = CE1.reduce((a, b) => a + b, 0) / NT, LTOT = LMAIN + LAM / 1 * L1;
/* column-major views (位置在横轴) */
const cols = A => T_(A);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(600, Math.min(700, W * 1.75))) : Math.round(Math.max(500, Math.min(600, W * 0.64)));
  return {W, H, nar, pad: nar ? 10 : 24};
}
const fx = v => (+v).toFixed(1);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const ln = (k, x0, y0, x1, y1, o = {}) => ({t: 'path', k, d: `M${fx(x0)} ${fx(y0)}L${fx(x1)} ${fx(y1)}`, cls: o.cls || 'arr', mk: o.mk === undefined ? 'ink2' : o.mk, stroke: o.c, o: o.o, dash: o.dash, sw: o.sw});
const vec = a => '[' + a.map(x => F(x)).join(', ') + ']';
const decOf = cs => cs >= 40 ? 2 : 1;
/* a grid of `n` position columns centred on the stage */
function grid(L, n, extraCols = 0, csMax = 46) {
  const RLw = L.nar ? 56 : 64;
  const cs = Math.min(csMax, (L.W - 2 * L.pad - RLw) / (n + extraCols));
  const ox = Math.round((L.W - (n + extraCols) * cs - RLw) / 2 + RLw);
  return {cs, ox, cx: j => ox + j * cs + cs / 2};
}
const chip = (k, x, y, w, h, s, o = {}) => ({t: 'box', k, x, y, w, h, label: s, lcls: o.lcls || 't-mid', fill: o.fill || 'x', tint: o.tint == null ? .1 : o.tint,
  stroke: o.stroke || null, sw: o.sw, dash: o.dash, o: o.o, sub: o.sub, tc: o.tc, rx: o.rx});
const mat = (k, x, y, data, cs, kind, o = {}) => Object.assign({t: 'mat', k, x, y, data, cs, kind, dec: decOf(cs), num: cs >= 30, name: o.name || '', label: o.label || '', shape: o.shape || ''}, o);

/* ---------- shared scene pieces ---------- */
/* main-model column view: chips t1..t5 on top, h^0 under them */
function h0Scene(L, t, o = {}) {
  const g = grid(L, NT, 0, L.nar ? 50 : 54), nodes = [], cs = g.cs;
  const yc = L.nar ? 40 : 34, ch = 36;
  TOK.slice(0, NT).forEach((s, j) => nodes.push(chip('in' + j, g.ox + j * cs + 3, yc, cs - 6, ch, s, {fill: 'x', tint: .1})));
  const ym = yc + ch + 22, mh = 46;
  nodes.push(chip('mm', g.ox, ym, NT * cs, mh, '主模型：Embedding → Block × L', {fill: 'accent', tint: .1, stroke: 'accent', lcls: L.nar ? 't-sm' : 't-mid'}));
  nodes.push(ln('mma', g.ox + NT * cs / 2, yc + ch + 3, g.ox + NT * cs / 2, ym - 4));
  const yh = ym + mh + 74;
  nodes.push(ln('mmb', g.ox + NT * cs / 2, ym + mh + 3, g.ox + NT * cs / 2, yh - 50));
  nodes.push(mat('H0', g.ox, yh, cols(H0), cs, 'x', {name: 'h⁰', label: '每列一个位置：h^{0}', shape: L.nar ? '[T, d] 的转置' : '[T, d] = [5, 4]，图里转置显示', cl: TOK.slice(0, NT).map((s, j) => 'i=' + (j + 1)),
    rl: L.nar ? null : ['d1', 'd2', 'd3', 'd4'], reveal: o.reveal == null ? 20 : o.reveal, op: o.op}));
  return {nodes, g, yh};
}

/* ---------- steps ---------- */
const steps = [
{title: '标准 next-token：每个位置只预测下一个', dur: 3000, hold: 2600,
 body: '<p>预训练的目标是「错一位」：序列 t<sub>1</sub>…t<sub>6</sub>，主模型输入 t<sub>1</sub>…t<sub>5</sub>，位置 i 的标签是 t<sub>i+1</sub>（MiniMind 第 2 章）。</p><p>MTP 的想法：让位置 i <b>再多预测一步</b>，比如 t<sub>i+2</sub>。这样同一条序列多出一份监督信号，推理时这份预测还能当草稿。</p><p>注意第三行比第二行<b>短一格</b>：位置 5 要预测 t<sub>7</sub>，序列里没有。</p>',
 f: 'ℒ<sub>Main</sub> = −<span class="n">1/T</span> Σ<sub>i</sub> log P(t<sub>i+1</sub> | t<sub>1:i</sub>)',
 shapes: [['输入', 't₁..t₅（T = 5）'], ['next-token 标签', 't₂..t₆，5 个'], ['t+2 标签', 't₃..t₆，4 个']],
 code: 'L_main = F.cross_entropy(logits0.flatten(0, 1),\n                         ids[:, 1:].flatten())   <span class="c"># 错一位</span>',
 draw(L, t) {
  const nodes = [], g = grid(L, 6, 0, L.nar ? 52 : 72), cs = g.cs, ch = 40, w = cs - 8;
  const rows = L.nar ? [70, 210, 350] : [60, 190, 320];
  const lab = L.nar ? ['输入', 't+1', 't+2'] : ['输入', '标签 t_{i+1}', '再多一步 t_{i+2}'];
  lab.forEach((s, r) => nodes.push(tx('rl' + r, g.ox - 10, rows[r] + ch / 2 + 5, s, L.nar ? 't-sm t-e' : 't-mid t-e')));
  const e1 = seg(t, .15, .55), e2 = seg(t, .55, .95);
  for (let j = 0; j < NT; j++) {
    nodes.push(chip('a' + j, g.ox + j * cs + 4, rows[0], w, ch, TOK[j], {fill: 'x', tint: .1, sub: L.nar ? '' : ''}));
    nodes.push(chip('b' + j, g.ox + j * cs + 4, rows[1], w, ch, TOK[j + 1], {fill: 'o', tint: .22, o: e1}));
    nodes.push(ln('ab' + j, g.cx(j), rows[0] + ch + 4, g.cx(j), rows[1] - 6, {o: e1}));
    if (j < NT - 1) {
      nodes.push(chip('c' + j, g.ox + j * cs + 4, rows[2], w, ch, TOK[j + 2], {fill: 'v', tint: .22, o: e2}));
      nodes.push(ln('bc' + j, g.cx(j), rows[1] + ch + 4, g.cx(j), rows[2] - 6, {o: e2, dash: true}));
    } else nodes.push(chip('c' + j, g.ox + j * cs + 4, rows[2], w, ch, '无', {fill: 'x', tint: .02, dash: true, o: e2 * .7, tc: 'ink2'}));
  }
  nodes.push(tx('pi', g.cx(0), rows[0] - 12, '位置 i = 1', 't-sm t-c'));
  nodes.push(tx('pi5', g.cx(4), rows[0] - 12, 'i = 5', 't-sm t-c'));
  nodes.push(tx('nt', L.W / 2, rows[2] + ch + 48, '每多预测一步，有标签的位置就少一个：T − k', 't-sm t-c', null, e2));
  return {nodes, ro: e2 > 0 ? `next-token：<b>5</b> 个目标；加上深度 1 的 MTP：再多 <b>4</b> 个（t₃..t₆）。` : '位置 i 看到 t₁..t<sub>i</sub>，预测 t<sub>i+1</sub>。'};
 }},
{title: '主模型照常前向，得到隐状态 h⁰', dur: 2400, hold: 2600,
 body: '<p>MTP 不改主模型：t<sub>1</sub>…t<sub>5</sub> 照常过 Embedding 和全部 Block，得到最后一层的表示 <b>h<sup>0</sup></b>，主模型自己的输出头用它算 ℒ<sub>Main</sub>。</p><p>MTP 模块从这里接出去：第 1 个深度的输入之一就是 h<sup>0</sup>。图里<b>每一列是一个位置</b>（代码里是 [T, d]，这里转置显示，方便和 token 对齐）。</p><p>h<sup>0</sup> 的数是固定种子随机的「示意主模型输出」，后面每一步都由它真实算出来。</p>',
 f: 'h<sup>0</sup> = Block<sub>L</sub>(…Block<sub>1</sub>(Emb(t) + pos))',
 shapes: [['h⁰', '[B, T, d]，这里 [5, 4]'], ['logits0', '[B, T, V]']],
 code: 'h = main.hidden(ids[:, :T])        <span class="c"># h^0: [B, T, d]</span>\nlogits0 = main.logits(h)           <span class="c"># 主模型输出头</span>',
 draw(L, t) {
  const sc = h0Scene(L, t, {reveal: Math.floor(seg(t, .2, 1) * 20.99)});
  return {nodes: sc.nodes, ro: `h<sup>0</sup><sub>1</sub>（位置 1，「我」）= ${vec(H0[0])}；…；h<sup>0</sup><sub>5</sub>（「果」）= ${vec(H0[4])}`};
 }},
{title: '另一路输入：未来 token 的 Emb(t<sub>i+1</sub>)', dur: 3000, hold: 2600,
 body: '<p>式 (21) 的第二路是<b>真实的未来 token</b> t<sub>i+k</sub> 的 embedding。深度 k = 1 时，位置 i 拿的是 Emb(t<sub>i+1</sub>)：位置 1 配「爱」，位置 2 配「吃」……</p><p>这张 Embedding 表就是<b>主模型自己那张</b>（共享），MTP 模块没有自己的 embedding。</p><p>位置 5 被划掉：它的伙伴是 t<sub>6</sub>，要预测的 t<sub>7</sub> 不存在。所以深度 1 只有 <b>T − 1 = 4</b> 个位置。</p>',
 f: 'e<sub>i</sub> = Emb(t<sub>i+k</sub>), &nbsp; i = 1 … T − k',
 shapes: [['h⁰[:, :T−k]', '[B, 4, d]'], ['Emb(ids[:, k:T])', '[B, 4, d]']],
 code: 'e = main.emb(ids[:, k:T])          <span class="c"># Emb(t_{i+k}): [B, T-k, d]</span>\nh_prev = h[:, :T - k]              <span class="c"># 只要前 T-k 个位置</span>',
 draw(L, t) {
  const g = grid(L, NT, 0, L.nar ? 50 : 52), cs = g.cs, nodes = [];
  const y1 = L.nar ? 60 : 54;
  nodes.push(mat('H0', g.ox, y1, cols(H0), cs, 'x', {name: 'h⁰', label: 'h^{0}', cl: TOK.slice(0, NT).map((s, j) => 'i=' + (j + 1)), rl: L.nar ? null : ['d1', 'd2', 'd3', 'd4'],
    op: (i, j) => j === 4 ? lerp(1, .22, seg(t, .6, .9)) : 1}));
  const e = ease(seg(t, .1, .55)), y2 = y1 + 4 * cs + (L.nar ? 120 : 96);
  const yc = y2 - 62;
  for (let j = 0; j < 4; j++) {
    nodes.push(chip('fc' + j, g.ox + j * cs + 3, yc, cs - 6, 34, TOK[j + 1], {fill: 'v', tint: .18, o: e}));
  }
  if (!L.nar) nodes.push(tx('fcl', g.ox - 10, yc + 23, 't_{i+1}', 't-mid t-e', null, e));
  nodes.push(mat('EM', g.ox, y2, cols(EF), cs, 'v', {name: 'Emb', label: '', rl: L.nar ? null : ['d1', 'd2', 'd3', 'd4'], op: () => e,
    shape: ''}));
  if (L.nar) nodes.push(tx('eml', g.ox + 2 * cs, y2 + 4 * cs + 22, 'Emb(t_{i+1})', 't-mid t-c', null, e));
  else nodes.push(tx('eml', g.ox + 4 * cs + 14, y2 + 2 * cs + 5, 'Emb(t_{i+1})', 't-mid', 'v', e));
  const x5 = g.cx(4), xo = seg(t, .6, .9);
  nodes.push(ln('x5a', x5 - 16, y1 + 4 * cs + 8, x5 + 16, y1 + 4 * cs + 40, {mk: null, c: 'k', o: xo, sw: 2.5, cls: 'pth'}));
  nodes.push(ln('x5b', x5 + 16, y1 + 4 * cs + 8, x5 - 16, y1 + 4 * cs + 40, {mk: null, c: 'k', o: xo, sw: 2.5, cls: 'pth'}));
  nodes.push(tx('x5t', x5 + (L.nar ? -4 : 24), y1 + 4 * cs + (L.nar ? 62 : 30), L.nar ? '无 t_{7}' : '无标签 t_{7}', 't-sm' + (L.nar ? ' t-c' : ''), 'k', xo));
  return {nodes, ro: `位置 1 的一对：h<sup>0</sup><sub>1</sub> = ${vec(H0[0])}，Emb(爱) = ${vec(EF[0])}`};
 }},
{title: '两路各自 RMSNorm', dur: 2600, hold: 2600,
 body: '<p>h<sup>0</sup> 是深层残差流，Emb 是一层查表，两者尺度可能差很多（看颜色深浅）。所以式 (21) 先把两路<b>各自</b> RMSNorm，再拼接。</p><p>归一化之后每一列的均方根都是 1。V3 官方权重里这两个 norm 就叫 <b>hnorm</b> 和 <b>enorm</b>。</p>',
 f: 'RMSNorm(x) = x / √(mean(x²) + ε) · w',
 shapes: [['RMSNorm(h⁰)', '[B, 4, d]'], ['RMSNorm(Emb)', '[B, 4, d]']],
 code: 'self.hnorm, self.enorm = RMSNorm(d), RMSNorm(d)\n<span class="c"># forward 里：self.hnorm(h_prev), self.enorm(e_future)</span>',
 draw(L, t) {
  const g = grid(L, 4, 0, L.nar ? 56 : 52), cs = g.cs, nodes = [], e = ease(seg(t, .2, .8));
  const y1 = L.nar ? 60 : 60, y2 = y1 + 4 * cs + (L.nar ? 90 : 80);
  const mix = (A, B) => A.map((row, i) => row.map((v, j) => lerp(v, B[i][j], e)));
  const vmax = Math.max(...H0.flat().map(Math.abs));
  nodes.push(mat('H0', g.ox, y1, cols(mix(H0.slice(0, 4), HN)), cs, 'x', {name: 'h⁰', label: e > .5 ? 'RMSNorm 之后的 h^{0}' : '前 4 列的 h^{0}', cl: ['i=1', 'i=2', 'i=3', 'i=4'], vmax, rl: L.nar ? null : ['d1', 'd2', 'd3', 'd4']}));
  nodes.push(mat('EM', g.ox, y2, cols(mix(EF, EN)), cs, 'v', {name: 'Emb', label: e > .5 ? 'RMSNorm 之后的 Emb' : 'Emb(t_{i+1})', vmax, rl: L.nar ? null : ['d1', 'd2', 'd3', 'd4']}));
  const r0 = Math.sqrt(H0[0].reduce((a, b) => a + b * b, 0) / 4), r1 = Math.sqrt(EF[0].reduce((a, b) => a + b * b, 0) / 4);
  return {nodes, ro: `位置 1：h<sup>0</sup> 的均方根 ${F(r0)}，Emb(爱) 的均方根 ${F(r1)}；归一化后 h<sup>0</sup><sub>1</sub> → <b>${vec(HN[0])}</b>，Emb(爱) → <b>${vec(EN[0])}</b>`};
 }},
{title: '拼接 [·;·]，再乘 M₁ 投影回 d 维', dur: 4200, hold: 2800,
 body: '<p>把两路<b>上下拼接</b>成 2d = 8 维（每列一个位置），再乘投影矩阵 <b>M<sub>1</sub> ∈ ℝ<sup>d×2d</sup></b>，得到 h′<sup>1</sup>，回到 d 维。</p><p>M<sub>k</sub> 是每个深度自己的参数（官方权重里叫 eh_proj）。拼接 + 投影比直接相加更一般：相加相当于 M = [I; I] 的特例。</p>',
 f: 'h′<sup>k</sup><sub>i</sub> = M<sub>k</sub> [RMSNorm(h<sup>k−1</sup><sub>i</sub>); RMSNorm(Emb(t<sub>i+k</sub>))] &nbsp;<span class="n">（式 21）</span>',
 shapes: [['拼接', '[B, 4, 2d]'], ['M₁', '[d, 2d] = nn.Linear(2d, d)'], ['h′¹', '[B, 4, d]']],
 code: 'self.proj = nn.Linear(2 * d, d, bias=False)   <span class="c"># M_k</span>\nx = self.proj(torch.cat([self.hnorm(h_prev),\n                        self.enorm(e_future)], -1))',
 draw(L, t) {
  const nodes = [], rev = Math.floor(seg(t, .45, 1) * 16.99), catC = cols(CAT), hpC = cols(HP);
  const sw = t > .45 && t < 1 ? Math.min(15, Math.floor(seg(t, .45, 1) * 16)) : -1;
  const bi = sw >= 0 ? sw % 4 : -1, bj = sw >= 0 ? Math.floor(sw / 4) : -1;   /* reveal column by column */
  let cs, xM, yM, xC, yC, xH, yH, csM;
  if (!L.nar) {
    const gp = 34; cs = Math.min(42, (L.W - 2 * L.pad - 2 * gp - 20) / 16); csM = cs;
    const tw = 16 * cs + 2 * gp, ox = (L.W - tw) / 2;
    xM = ox; xC = ox + 8 * cs + gp; xH = xC + 4 * cs + gp; yC = Math.max(44, (L.H - 8 * cs) / 2 - 10); yM = yC + 2 * cs; yH = yC + 2 * cs;
  } else {
    cs = Math.min(40, (L.W - 2 * L.pad - 16) / 8); csM = Math.min(30, (L.W - 2 * L.pad) / 8);
    xM = (L.W - 8 * csM) / 2; yM = 46; xC = (L.W - 8 * cs - 16) / 2; yC = yM + 4 * csM + 70; xH = xC + 4 * cs + 16; yH = yC + 2 * cs;
  }
  const hiPos = bj; /* 0-based reveal order: (row i, col j) of h' with i fastest */
  const revF = (i, j) => j * 4 + i < rev || t >= 1;
  nodes.push(mat('M1', xM, yM, M1, csM, 'k', {name: 'M₁', label: 'M_{1}', shape: '[4, 8]', num: csM >= 30, dec: 1,
    boxes: [bi >= 0 ? {r: bi, c: 0, h: 1, w: 8, a: true} : null]}));
  nodes.push(mat('CAT', xC, yC, catC, cs, 'x', {name: '拼接', label: '拼接 [h; e]', shape: '', cl: ['i=1', 'i=2', 'i=3', 'i=4'],
    boxes: [{r: 0, c: 0, h: 4, w: 4, op: 1}, {r: 4, c: 0, h: 4, w: 4, op: 1}, bj >= 0 ? {r: 0, c: bj, h: 8, w: 1, a: true} : null],
    op: (i, j) => i < 4 ? 1 : 1, kind: 'x'}));
  nodes.push(mat('CATE', xC, yC + 4 * cs, catC.slice(4), cs, 'v', {name: 'e', label: '', shape: ''}));
  nodes.push(mat('HP', xH, yH, hpC, cs, 'q', {name: 'h′¹', label: 'h′^{1}', shape: L.nar ? '' : '[4, 4]（转置）', vis: revF,
    boxes: [bi >= 0 ? {r: bi, c: bj, h: 1, w: 1, a: true} : null]}));
  if (!L.nar) {
    nodes.push(tx('dot', xC - 17, yC + 4 * cs + 5, '·', 't-big t-c'));
    nodes.push(tx('eq', xH - 17, yH + 2 * cs + 6, '=', 't-big t-c'));
  } else {
    nodes.push(ln('ma', L.W / 2, yM + 4 * csM + 24, L.W / 2, yC - 34));
    nodes.push(tx('mat', L.W / 2 + 10, yM + 4 * csM + 46, '乘以 M_{1}', 't-sm'));
  }
  nodes.push(tx('hl', xC + 2 * cs, yC + 8 * cs + 22, L.nar ? '上 h，下 e' : '上 4 行来自 h，下 4 行来自 Emb', 't-sm t-c'));
  const ro = sw >= 0 ? `h′<sup>1</sup>[位置 ${bj + 1}, 维 ${bi + 1}] = M₁ 第 ${bi + 1} 行 · 拼接第 ${bj + 1} 列 = <b>${F(HP[bj][bi])}</b>` :
    `位置 1 的拼接向量（8 维）= ${vec(CAT[0])}`;
  return {nodes, ro};
 }},
{title: 'TRM₁：一个带因果掩码的 Transformer block', dur: 3600, hold: 2800,
 body: '<p>h′<sup>1</sup> 再过一个完整的 Transformer block（式 22）：因果自注意力 + FFN，各带残差。它和主模型的 block 同结构（V3 里是 MLA + MoE），但参数是 MTP 自己的。</p><p>注意力权重是<b>下三角</b>：深度 1 的位置 i 只能看位置 ≤ i。位置 i 本身已经「读到」t<sub>i+1</sub>，所以它看到的信息正好是 t<sub>1</sub>…t<sub>i+1</sub>，这就是<b>完整因果链</b>。</p>',
 f: 'h<sup>k</sup><sub>1:T−k</sub> = TRM<sub>k</sub>(h′<sup>k</sup><sub>1:T−k</sub>) &nbsp;<span class="n">（式 22）</span>',
 shapes: [['注意力权重', '[4, 4]，下三角'], ['h¹', '[B, 4, d]']],
 code: 'self.block = Block(d, H)            <span class="c"># TRM_k</span>\nreturn self.block(x)                <span class="c"># h^k: [B, T-k, d]</span>',
 draw(L, t) {
  const nodes = [], e1 = seg(t, .1, .5), e2 = seg(t, .55, 1);
  let cs, pH, pA, pO;
  if (!L.nar) {
    const gp = 44; cs = Math.min(46, (L.W - 2 * L.pad - 2 * gp - 40) / 12);
    const ox = (L.W - 12 * cs - 2 * gp) / 2 + 20, oy = Math.max(70, (L.H - 4 * cs) / 2 - 20);
    pH = [ox, oy]; pA = [ox + 4 * cs + gp, oy]; pO = [pA[0] + 4 * cs + gp, oy];
  } else {
    cs = Math.min(44, (L.W - 2 * L.pad - 30 - 16) / 8);
    const ox = (L.W - 8 * cs - 16) / 2 + 10;
    pH = [ox, 70]; pA = [ox + 4 * cs + 16, 70]; pO = [(L.W - 4 * cs) / 2, 70 + 4 * cs + 110];
  }
  nodes.push(mat('HP', pH[0], pH[1], cols(HP), cs, 'q', {name: 'h′¹', label: 'h′^{1}', cl: ['i=1', 'i=2', 'i=3', 'i=4']}));
  nodes.push(mat('ATT', pA[0], pA[1], ATT.map(row => row.map(v => v)), cs, 'p', {name: 'α', label: '注意力权重', vmax: 1, mask: (i, j) => j > i,
    rl: L.nar ? null : ['i=1', 'i=2', 'i=3', 'i=4'], cl: ['1', '2', '3', '4'], vis: (i, j) => j <= i && (i * 4 + j) < Math.floor(e1 * 16.99) + (t >= 1 ? 99 : 0)}));
  nodes.push(mat('H1', pO[0], pO[1], cols(H1), cs, 'o', {name: 'h¹', label: 'h^{1}', shape: L.nar ? '' : '注意力 + FFN + 残差', vis: (i, j) => e2 > 0 && (j * 4 + i) < Math.floor(e2 * 16.99) + (t >= 1 ? 99 : 0),
    cl: ['i=1', 'i=2', 'i=3', 'i=4']}));
  if (L.nar) nodes.push(ln('na', L.W / 2, pA[1] + 4 * cs + 24, L.W / 2, pO[1] - 54, {o: e2}));
  else nodes.push(ln('na', pA[0] + 4 * cs + 8, pO[1] + 2 * cs, pO[0] - 10, pO[1] + 2 * cs, {o: e2}));
  return {nodes, ro: `第 4 行注意力：[${ATT[3].map(x => F(x)).join(', ')}]，只在位置 ≤ 4 上有权重；h<sup>1</sup><sub>1</sub> = ${vec(H1[0])}`};
 }},
{title: '共享输出头：预测 t<sub>i+2</sub>', dur: 3200, hold: 2800,
 body: '<p>h<sup>1</sup> 经过一个 RMSNorm，再乘<b>主模型的输出矩阵</b>（共享），softmax 得到 P<sup>1</sup>：位置 i 对 t<sub>i+2</sub> 的分布（式 23）。</p><p>框出来的是每一列的<b>正确标签</b>：位置 1 → 吃、位置 2 → 苹 …… 和第 1 步第三行一致，相对输入<b>错两位</b>。权重是随机的，所以概率还很平，训练就是要把框里的概率推高。</p>',
 f: 'P<sup>k</sup><sub>i+k+1</sub> = OutHead(h<sup>k</sup><sub>i</sub>) &nbsp;<span class="n">（式 23）</span>',
 shapes: [['OutHead', '主模型的 head，[d → V]'], ['P¹', '[B, 4, V]，这里 V = 6']],
 code: 'lk = main.head(m.norm(h))         <span class="c"># 共享输出头：[B, T-k, V]</span>\n<span class="c"># 标签：ids[:, k+1:]  → t_{i+k+1}</span>',
 draw(L, t) {
  const nodes = [], e = seg(t, .15, .7), cs = Math.min(L.nar ? 46 : 48, (L.H - 200) / 6.6), w4 = 4 * cs;
  const ox = L.nar ? (L.W - w4) / 2 + 16 : L.W / 2 + 10, oy = L.nar ? 160 : Math.max(60, (L.H - 6 * cs) / 2);
  nodes.push(mat('P1', ox, oy, cols(P1), cs, 'p', {name: 'P¹', label: 'P^{1}', vmax: 1, rl: TOK, cl: ['i=1', 'i=2', 'i=3', 'i=4'],
    vis: (i, j) => (j * 6 + i) < Math.floor(e * 24.99) + (t >= 1 ? 99 : 0),
    boxes: LAB1.map((id, j) => ({r: id, c: j, h: 1, w: 1, a: true, op: seg(t, .7, .9)}))}));
  const yl = oy + 6 * cs + 14;
  LAB1.forEach((id, j) => nodes.push(chip('lb' + j, ox + j * cs + 3, yl, cs - 6, 32, TOK[id], {fill: 'v', tint: .22, o: seg(t, .7, .9)})));
  nodes.push(tx('lbl', ox - 12, yl + 21, '标签', 't-sm t-e', null, seg(t, .7, .9)));
  if (!L.nar) {
    const bx = L.pad + 30, bw = ox - bx - 90, by = oy + 3 * cs - 60;
    nodes.push(chip('h1b', bx, by, bw, 44, '4 个位置的 h^{1}', {fill: 'o', tint: .15, stroke: 'o'}));
    nodes.push(chip('ohb', bx, by + 76, bw, 52, 'RMSNorm → 输出头', {fill: 'accent', tint: .1, stroke: 'accent', sub: '与主模型共享'}));
    nodes.push(ln('h1a', bx + bw / 2, by + 46, bx + bw / 2, by + 72));
    nodes.push(ln('oha', bx + bw + 6, by + 102, ox - 44, by + 102));
  } else {
    nodes.push(chip('ohb', L.pad + 10, 40, L.W - 2 * L.pad - 20, 44, 'RMSNorm → 共享输出头', {fill: 'accent', tint: .1, stroke: 'accent'}));
    nodes.push(ln('oha', L.W / 2, 88, L.W / 2, oy - 34));
  }
  return {nodes, ro: `标签概率：P(吃) = ${F(P1[0][2])}，P(苹) = ${F(P1[1][3])}，P(果) = ${F(P1[2][4])}，P(。) = ${F(P1[3][5])}（均匀分布是 0.17）`};
 }},
{title: '损失：ℒ<sub>Main</sub> 和 ℒ<sup>1</sup> 两排，λ 加权', dur: 3200, hold: 3200,
 body: '<p>每个位置一个交叉熵 −log P[标签]。主模型 5 个位置，深度 1 只有 4 个，<b>长度差 1</b>。</p><p>V3 式 (24) 的 ℒ<sup>k</sup> 是 4 个加起来<b>除以 T = 5</b>（不是除以 4）；式 (25) 再对 D 个深度取平均、乘 λ。V3 前 10T token 用 λ = 0.3，后 4.8T token 用 0.1，D = 1。</p>',
 f: 'ℒ = ℒ<sub>Main</sub> + <span class="n">λ/D</span> Σ<sub>k</sub> ℒ<sup>k</sup><sub>MTP</sub>, &nbsp; ℒ<sup>k</sup> = −<span class="n">1/T</span> Σ log P<sup>k</sup><sub>i</sub>[t<sub>i</sub>]',
 shapes: [['ℒ_Main', '5 个 CE 的平均'], ['ℒ¹', '4 个 CE 之和 / 5'], ['λ, D', '0.3, 1']],
 code: 'Ls.append(F.cross_entropy(lk.flatten(0, 1), ids[:, k + 1:].flatten(),\n                          reduction="sum") / (B * T))\nloss = L_main + lam / D * sum(Ls)        <span class="c"># 式 25</span>',
 draw(L, t) {
  const g = grid(L, NT, 0, L.nar ? 52 : 64), cs = g.cs, nodes = [], e1 = seg(t, .05, .4), e2 = seg(t, .35, .7), e3 = seg(t, .7, 1);
  const y0 = L.nar ? 70 : 60, y1 = y0 + cs + (L.nar ? 100 : 70);
  nodes.push(mat('CE0', g.ox, y0, [CE0], cs, 's', {name: 'CE', label: '主模型：每个位置的 CE（预测 t+1）', cl: TOK.slice(1).map(s => '→' + s), vmax: 3, reveal: Math.floor(e1 * 5.99) + (t >= 1 ? 9 : 0)}));
  nodes.push(mat('CE1', g.ox, y1, [CE1.concat([null])], cs, 's', {name: 'CE', label: 'MTP 深度 1：每个位置的 CE（预测 t+2）', cl: TOK.slice(2).map(s => '→' + s).concat(['']), vmax: 3,
    vis: (i, j) => j < 4 && j < Math.floor(e2 * 4.99) + (t >= 1 ? 9 : 0), op: (i, j) => j === 4 ? .35 : 1}));
  if (!L.nar) {
    nodes.push(tx('s0', g.ox + 5 * cs + 18, y0 + cs / 2 + 5, `平均 → L_main = ${F(LMAIN, 3)}`, 't-mid', 's', e1));
    nodes.push(tx('s1', g.ox + 5 * cs + 18, y1 + cs / 2 + 5, `和 / 5 → L1 = ${F(L1, 3)}`, 't-mid', 's', e2));
  } else {
    nodes.push(tx('s0', L.W / 2, y0 + cs + 22, `L_main = 平均 = ${F(LMAIN, 3)}`, 't-sm t-c', 's', e1));
    nodes.push(tx('s1', L.W / 2, y1 + cs + 22, `L1 = 和 / 5 = ${F(L1, 3)}`, 't-sm t-c', 's', e2));
  }
  const yt = y1 + cs + (L.nar ? 90 : 80);
  nodes.push(chip('tot', L.W / 2 - Math.min(210, L.W / 2 - L.pad), yt, Math.min(420, L.W - 2 * L.pad), 56,
    `L = ${F(LMAIN, 3)} + 0.3 × ${F(L1, 3)} = ${F(LTOT, 3)}`, {fill: 'accent', tint: .1, stroke: 'accent', lcls: L.nar ? 't-mid' : 't-ttl', o: e3, sub: L.nar ? '' : 'λ = 0.3，D = 1'}));
  return {nodes, ro: `ℒ<sup>1</sup> = (${CE1.map(x => F(x)).join(' + ')}) / 5 = <b>${F(L1, 3)}</b>；ℒ = ${F(LMAIN, 3)} + 0.3 × ${F(L1, 3)} = <b>${F(LTOT, 3)}</b>`};
 }},
{title: '对比：Gloeckle 的并行独立头', dur: 2600, hold: 3600,
 body: '<p><b>左：Gloeckle et al. 2024</b>。共享主干给出 z<sub>i</sub>，n 个<b>独立</b>的头（各是一个 Transformer 层）并行地预测 t<sub>i+1</sub>…t<sub>i+n</sub>，共享 unembedding。第 3 个头预测 t<sub>i+3</sub> 时<b>不知道</b> t<sub>i+2</sub> 是什么。</p><p><b>右：DeepSeek-V3</b>。模块<b>顺序</b>连接：第 k 个模块接上一深度的表示，再拼上<b>真实的</b> t<sub>i+k</sub>，每个深度都是条件完整的预测。代价是必须一个接一个算。</p>',
 f: 'Gloeckle: P(t<sub>i+k</sub>) = softmax(f<sub>u</sub>(f<sub>h<sub>k</sub></sub>(z<sub>i</sub>))) &nbsp; <span class="n">vs</span> &nbsp; V3: h<sup>k</sup> ← (h<sup>k−1</sup>, Emb(t<sub>i+k</sub>))',
 shapes: [['并行头', '各头独立，可一起算'], ['顺序模块', '第 k 个依赖第 k−1 个']],
 code: '<span class="c"># Gloeckle：从同一个 z 出发</span>\nlogits = [unembed(norm(head(z))) for head in heads]\n<span class="c"># V3：一个接一个</span>\nfor k, m in enumerate(mtps, 1):\n    h = m(h[:, :T - k], main.emb(ids[:, k:T]))',
 draw(L, t) {
  const nodes = [], e = seg(t, .1, .8);
  const pw = L.nar ? L.W - 2 * L.pad : (L.W - 2 * L.pad - 40) / 2, ph = L.nar ? (L.H - 70) / 2 : L.H - 90;
  const P = L.nar ? [[L.pad, 30], [L.pad, 50 + ph]] : [[L.pad, 50], [L.pad + pw + 40, 50]];
  /* left: parallel heads */
  {
    const [px, py] = P[0], bw = Math.min(pw, 300), cx = px + pw / 2, bx = cx - bw / 2, hh = L.nar ? 36 : 44;
    nodes.push(tx('lt', cx, py - 8, 'Gloeckle：并行独立头', 't-ttl t-c'));
    nodes.push(chip('tr', bx, py + 10, bw, hh, '共享主干 → 隐状态 z', {fill: 'x', tint: .12, stroke: 'x'}));
    const hw = (bw - 20) / 3, yh = py + 10 + hh + (L.nar ? 34 : 56), yo = yh + hh + (L.nar ? 26 : 50);
    for (let k = 0; k < 3; k++) {
      const x = bx + k * (hw + 10), o = seg(e, k * .15, k * .15 + .4);
      nodes.push(ln('pa' + k, cx, py + 10 + hh + 4, x + hw / 2, yh - 5, {o}));
      nodes.push(chip('ph' + k, x, yh, hw, hh, `头 ${k + 1}`, {fill: 'q', tint: .15, stroke: 'q', o, lcls: 't-sm'}));
      nodes.push(ln('po' + k, x + hw / 2, yh + hh + 3, x + hw / 2, yo - 5, {o}));
      nodes.push(chip('pt' + k, x, yo, hw, hh, `t_{i+${k + 1}}`, {fill: 'v', tint: .2, o}));
    }
    nodes.push(tx('pn', cx, yo + hh + 24, '三个头只共享 z，互不相见', 't-sm t-c', null, e));
  }
  /* right: sequential modules */
  {
    const [px, py] = P[1], cx = px + pw / 2, hh = L.nar ? 34 : 42, bw = Math.min(pw * .58, 210), gap = L.nar ? 16 : 30;
    nodes.push(tx('rt', cx, py - 8, 'DeepSeek-V3：顺序 MTP 模块', 't-ttl t-c'));
    const tw2 = Math.min(80, pw - bw - 40), lx = cx - (bw + 28 + tw2) / 2, rx = lx + bw + 28;
    const rows = [['主模型', 't_{i+1}', 'x'], ['MTP 1 + Emb(t_{i+1})', 't_{i+2}', 'q'], ['MTP 2 + Emb(t_{i+2})', 't_{i+3}', 'q']];
    rows.forEach(([a, b, c], k) => {
      const y = py + 10 + k * (hh + gap), o = k === 0 ? 1 : seg(e, (k - 1) * .3 + .1, (k - 1) * .3 + .45);
      nodes.push(chip('sm' + k, lx, y, bw, hh, a, {fill: c, tint: .14, stroke: c, o, lcls: 't-sm'}));
      nodes.push(ln('so' + k, lx + bw + 4, y + hh / 2, rx - 4, y + hh / 2, {o}));
      nodes.push(chip('st' + k, rx, y, Math.min(80, pw - bw - 40), hh, b, {fill: 'v', tint: .2, o}));
      if (k) nodes.push(ln('sd' + k, lx + bw / 2, y - gap + 2, lx + bw / 2, y - 4, {o, c: 'accent', mk: 'accent'}));
    });
    nodes.push(tx('sn', cx, py + 10 + 3 * (hh + gap) + 6, '每个深度都拿到真实的中间 token', 't-sm t-c', null, e));
  }
  return {nodes, ro: '并行头：预测 t<sub>i+3</sub> 只靠 z<sub>i</sub>，要对所有可能的 t<sub>i+1</sub>、t<sub>i+2</sub> 求平均。顺序模块：第 k 个深度的输入里有真实的 t<sub>i+k</sub>，是条件完整的 next-token 预测。'};
 }},
{title: '推理 A：直接丢掉 MTP 模块', dur: 3000, hold: 2600,
 body: '<p>主模型的前向从头到尾不依赖 MTP 模块，所以部署时可以<b>只留主模型</b>，像普通 LM 一样一次生成一个 token，推理成本和没用 MTP 训练时完全一样。</p><p>V3 §4.5.1 的消融就是这么比的：推理时丢掉 MTP，两边推理成本相同，加 MTP 训练的模型在多数基准上更好。教程 3.6(a) 节用「只加载主模型权重，生成结果不变」验证了这一点。</p>',
 f: 'x<sub>n+1</sub> = argmax OutHead(h<sup>0</sup><sub>n</sub>)',
 shapes: [['部署参数', '只有主模型'], ['每个 token', '1 次主模型前向']],
 code: 'deploy = main.state_dict()           <span class="c"># 不存 mtps</span>\nfor _ in range(n_new):\n    h = main.hidden(torch.tensor([seq]))\n    seq.append(int(main.logits(h)[0, -1].argmax()))',
 draw(L, t) {
  const nodes = [], k = Math.min(2, Math.floor(t * 3)), n = 3 + k + (t >= 1 ? 1 : 0);
  const mw = L.nar ? L.W - 2 * L.pad - 20 : 320, mh = 60, mx = L.nar ? L.pad + 10 : L.W / 2 - mw - 30, my = L.nar ? 60 : 90;
  nodes.push(chip('mm', mx, my, mw, mh, '主模型', {fill: 'accent', tint: .12, stroke: 'accent', lcls: 't-ttl', sub: `第 ${k + 1} 次前向`}));
  const g = grid(L, 6, 0, L.nar ? 52 : 70), yc = L.nar ? my + mh + 90 : my + mh + 120;
  const tw = L.nar ? mw : 220, tX = L.nar ? mx : L.W / 2 + 30, tY = L.nar ? yc + 42 + 90 : my;
  nodes.push(chip('mtp', tX, tY, tw, mh, 'MTP 模块', {fill: 'x', tint: .03, dash: true, tc: 'ink2', lcls: 't-ttl', sub: '训练完就丢掉', o: .55}));
  if (!L.nar) { nodes.push(ln('xa', tX + 20, tY + 10, tX + tw - 20, tY + mh - 10, {mk: null, c: 'k', sw: 2.5, cls: 'pth', o: .7}));
    nodes.push(ln('xb', tX + tw - 20, tY + 10, tX + 20, tY + mh - 10, {mk: null, c: 'k', sw: 2.5, cls: 'pth', o: .7})); }
  for (let j = 0; j < 6; j++) nodes.push(chip('c' + j, g.ox + j * g.cs + 4, yc, g.cs - 8, 42, TOK[j], {fill: j < 3 ? 'x' : 'o', tint: j < 3 ? .1 : .22, o: j < n ? 1 : 0}));
  nodes.push(ln('out', mx + mw / 2, my + mh + 4, g.cx(Math.min(5, n - 1)), yc - 8, {c: 'accent', mk: 'accent', cls: 'arr a'}));
  nodes.push(tx('cap', L.W / 2, L.nar ? yc + 64 : yc + 72, '灰 = 提示词，黄 = 生成；每次前向只产出 1 个 token', 't-sm t-c'));
  return {nodes, ro: `第 ${k + 1} 次前向产出「${TOK[Math.min(5, n - 1)]}」。和不用 MTP 训练的模型一样：<b>1 次前向 = 1 个 token</b>。`};
 }},
{title: '推理 B：自投机解码，草稿被接受', dur: 5200, hold: 3000,
 body: '<p>把 MTP 模块当<b>草稿头</b>（下面的 token 是示意）。第 k 次前向：主模型对「我爱吃」算出下一个 token「苹」；MTP 模块用 h<sup>0</sup><sub>3</sub> 和 Emb(苹) 草拟再下一个：「果」（虚线框）。</p><p>第 k+1 次前向把「我爱吃苹 + 果」一起喂进去。因果注意力保证「苹」位置的输出不受草稿影响，它说下一个是「果」，<b>和草稿一致 → 接受</b>；「果」位置的输出又白送一个「。」。这一次前向产出 <b>2 个</b> token。</p>',
 f: '接受 ⇔ argmax P<sub>main</sub>(· | t<sub>1:n+1</sub>) = 草稿 t̂<sub>n+2</sub>',
 shapes: [['草拟', 'MTP 1 个 block，很便宜'], ['验证', '主模型 1 次前向，输入多 1 个 token']],
 code: 'draft = mtp_draft(main, mtp, h[:len(seq) - 1], seq)\nh = main.hidden(torch.tensor([seq + [draft]]))\npred = main.logits(h).argmax(-1)\nif int(pred[len(seq) - 1]) == draft:      <span class="c"># 接受</span>\n    seq += [draft, int(pred[len(seq)])]   <span class="c"># + 白送 1 个</span>',
 draw: (L, t) => specScene(L, t, true)},
{title: '推理 B：草稿被拒绝', dur: 5200, hold: 3000,
 body: '<p>另一种情况：MTP 草拟的是「。」，但主模型在「苹」位置说下一个应该是「果」，<b>不一致 → 拒绝</b>。丢掉草稿，用主模型自己的「果」；草稿位置的输出作废。这一次前向产出 <b>1 个</b> token，和普通解码一样，不亏。</p><p>所以贪心下每个留下的 token 都是主模型自己的 argmax，结果和普通解码<b>逐 token 相同</b>（教程 3.6 节用断言验证了 3 × 40 条）。</p>',
 f: '拒绝：t<sub>n+2</sub> ← argmax P<sub>main</sub>(· | t<sub>1:n+1</sub>)，本次只得 1 个',
 shapes: [['每次前向', '1 或 2 个 token'], ['平均', 'E = 1 + p']],
 code: 'else:                                     <span class="c"># 拒绝</span>\n    seq.append(int(pred[len(seq) - 1]))   <span class="c"># 用主模型自己的 token</span>\n<span class="c"># h[:len(seq)-1] 的输入都正确，下一轮直接拿来草拟</span>',
 draw: (L, t) => specScene(L, t, false)},
{title: '接受率 p 与每次前向平均 token 数', dur: 2600, hold: 4000,
 body: '<p>草拟 1 个 token 时，每次主模型前向平均产出 <b>E = 1 + p</b> 个 token（Leviathan et al. 期望接受长度 (1 − p<sup>K+1</sup>)/(1 − p) 在 K = 1 时的值）。草拟更多个时曲线更陡，但每多一个草稿都要再跑一次 MTP、且越往后越难猜中。</p><p>DeepSeek 报告实践中第二个 token 的接受率 80%～90%（阴影），TPS 提升 1.8×；E 是理论上限，真实加速还要扣掉草拟和调度开销。<b>点曲线上的点</b>看具体数值。</p>',
 f: 'E(K, p) = (1 − p<sup>K+1</sup>) / (1 − p), &nbsp; E(1, p) = 1 + p',
 shapes: [['K', '每轮草拟数（V3 的 D = 1）'], ['p', '草稿接受率']],
 code: 'def expected_tokens(p, K):   <span class="c"># 练习 2</span>\n    return (1 - p ** (K + 1)) / (1 - p)',
 draw(L, t, st) {
  const nodes = [], e = ease(t), sel = st.sel == null ? 8 : st.sel;
  const bx = {x: L.pad + (L.nar ? 44 : 64), y: 50, w: L.W - 2 * L.pad - (L.nar ? 64 : 120), h: L.H - (L.nar ? 170 : 140)};
  const X = v => bx.x + v * bx.w, Y = v => bx.y + bx.h - (v - 1) / 3 * bx.h;
  nodes.push({t: 'box', k: 'band', x: X(.8), y: bx.y, w: X(.9) - X(.8), h: bx.h, rx: 0, fill: 'k', tint: .1, stroke: 'line', sw: .5, label: ''});
  nodes.push(tx('bandl', X(.85), Y(1) - 10, L.nar ? 'V3' : 'V3：80%～90%', 't-sm t-c', 'k'));
  nodes.push(ln('ax', bx.x, Y(1), bx.x + bx.w + 8, Y(1)));
  nodes.push(ln('ay', bx.x, Y(1), bx.x, bx.y - 12));
  [0, .2, .4, .6, .8, 1].forEach((v, i) => { nodes.push(tx('xl' + i, X(v), Y(1) + 22, F(v, 1), 't-sm t-c')); });
  [1, 2, 3, 4].forEach((v, i) => { nodes.push(tx('yl' + i, bx.x - 10, Y(v) + 5, String(v), 't-sm t-e')); nodes.push(ln('yg' + i, bx.x, Y(v), bx.x + bx.w, Y(v), {mk: null, cls: 'pth', c: 'line', sw: 1})); });
  nodes.push(tx('xn', bx.x + bx.w, Y(1) + 44, '接受率 p', 't-sm t-e'));
  nodes.push(tx('yn', bx.x + 6, bx.y - 22, L.nar ? '每次前向 token 数' : '每次主模型前向平均产出的 token 数 E', 't-sm'));
  const Ef = (K, p) => p >= 1 ? K + 1 : (1 - Math.pow(p, K + 1)) / (1 - p);
  const cl = ['accent', 'v', 'o'];
  [1, 2, 3].forEach((K, i) => {
    let d = ''; const n = 60;
    for (let s = 0; s <= n; s++) { const p = s / n * e; d += (s ? 'L' : 'M') + fx(X(p)) + ' ' + fx(Y(Ef(K, p))); }
    nodes.push({t: 'path', k: 'cv' + K, d, cls: 'pth', stroke: cl[i], sw: K === 1 ? 3.5 : 2});
    nodes.push(tx('cvl' + K, X(1) - 4, Y(Ef(K, 1)) + (K === 1 ? 20 : -8), `K = ${K}`, 't-sm t-e', cl[i], e));
  });
  const ps = [.2, .3, .4, .5, .6, .7, .8, .85, .9, .95];
  ps.forEach((p, i) => nodes.push({t: 'box', k: 'pt' + i, x: X(p) - 7, y: Y(1 + p) - 7, w: 14, h: 14, rx: 7, fill: 'accent', stroke: i === sel ? 'ink' : 'accent', sw: i === sel ? 3 : 1, label: '', o: e,
    click: () => { st.sel = i; P_.render(); }}));
  const p = ps[sel];
  return {nodes, ro: `p = <b>${F(p)}</b>：K = 1 时 E = 1 + p = <b>${F(1 + p)}</b>；K = 2 时 ${F(Ef(2, p))}；K = 3 时 ${F(Ef(3, p))}。教程玩具模型实测 p ≈ 0.45～0.57，E ≈ 1.42～1.51。`};
 }}
];

/* speculative decoding scene (accept / reject) */
function specScene(L, t, accept) {
  const nodes = [], g = grid(L, 6, 0, L.nar ? 52 : 74), cs = g.cs, ch = 42, w = cs - 8;
  const draftTok = accept ? 4 : 5;         /* 果 (correct) or 。 (wrong) */
  const ph1 = seg(t, 0, .3), ph2 = seg(t, .3, .55), ph3 = seg(t, .55, .8), ph4 = seg(t, .8, 1);
  const y1 = L.nar ? 64 : 56, y2 = y1 + ch + (L.nar ? 112 : 100), y3 = y2 + ch + (L.nar ? 96 : 84);
  nodes.push(tx('r1', g.ox - 10, y1 + 26, L.nar ? '第 k 次' : '第 k 次前向', 't-sm t-e'));
  for (let j = 0; j < 3; j++) nodes.push(chip('a' + j, g.ox + j * cs + 4, y1, w, ch, TOK[j], {fill: 'x', tint: .1}));
  nodes.push(chip('a3', g.ox + 3 * cs + 4, y1, w, ch, TOK[3], {fill: 'o', tint: .25, stroke: 'accent', o: ph1}));
  nodes.push(tx('a3t', g.cx(3), y1 - 10, '主模型', 't-sm t-c', 'accent', ph1));
  nodes.push(chip('a4', g.ox + 4 * cs + 4, y1, w, ch, TOK[draftTok], {fill: 'x', tint: .02, dash: true, stroke: 'q', sw: 2, o: ph2}));
  nodes.push(tx('a4t', g.cx(4) + (L.nar ? 6 : 0), y1 - 10, 'MTP 草稿', 't-sm t-c', 'q', ph2));
  nodes.push(tx('d1', g.cx(4), y1 + ch + 20, L.nar ? '' : '用 h 和 Emb(苹)', 't-sm t-c', 'q', ph2));
  nodes.push(tx('r2', g.ox - 10, y2 + 26, L.nar ? '第 k+1 次' : '第 k+1 次前向', 't-sm t-e', null, ph3));
  for (let j = 0; j < 4; j++) nodes.push(chip('b' + j, g.ox + j * cs + 4, y2, w, ch, TOK[j], {fill: j < 3 ? 'x' : 'o', tint: j < 3 ? .1 : .25, o: ph3}));
  nodes.push(chip('b4', g.ox + 4 * cs + 4, y2, w, ch, TOK[draftTok], {fill: 'x', tint: .02, dash: true, stroke: 'q', sw: 2, o: ph3}));
  nodes.push(ln('dn', g.cx(4), y1 + ch + 30, g.cx(4), y2 - 8, {o: ph3, dash: true}));
  /* main model outputs at positions 苹 (index 3) and draft (index 4) */
  const yo = y2 - 34;
  nodes.push(tx('o3', g.cx(3) + cs / 2, yo + 4, '', 't-sm t-c'));
  const want = 4;   /* main model wants 果 after 苹 */
  nodes.push(ln('v3', g.cx(3) + 4, y2 + ch + 6, g.cx(4) - 4, y3 - 8, {o: ph4, c: accept ? 'v' : 'k', mk: accept ? 'v' : 'k'}));
  nodes.push(tx('vt', g.cx(3) - 6, y2 + ch + 40, L.nar ? '' : `主模型：「苹」后面是「${TOK[want]}」`, 't-sm t-e', accept ? 'v' : 'k', ph4));
  nodes.push(tx('r3', g.ox - 10, y3 + 26, '结果', 't-sm t-e', null, ph4));
  for (let j = 0; j < 4; j++) nodes.push(chip('c' + j, g.ox + j * cs + 4, y3, w, ch, TOK[j], {fill: j < 3 ? 'x' : 'o', tint: j < 3 ? .1 : .25, o: ph4}));
  nodes.push(chip('c4', g.ox + 4 * cs + 4, y3, w, ch, TOK[want], {fill: 'o', tint: .25, stroke: accept ? 'v' : 'k', sw: 2.5, o: ph4}));
  nodes.push(tx('c4t', g.cx(4), y3 + ch + 18, accept ? '草稿 ✓' : '主模型的', 't-sm t-c', accept ? 'v' : 'k', ph4));
  if (accept) {
    nodes.push(chip('c5', g.ox + 5 * cs + 4, y3, w, ch, TOK[5], {fill: 'o', tint: .25, stroke: 'v', sw: 2.5, o: ph4}));
    nodes.push(tx('c5t', g.cx(5), y3 + ch + 18, '白送', 't-sm t-c', 'v', ph4));
    nodes.push(ln('v4', g.cx(4) + 4, y2 + ch + 6, g.cx(5) - 4, y3 - 8, {o: ph4, c: 'v', mk: 'v'}));
  } else {
    nodes.push(ln('xa', g.cx(4) - 14, y2 + 6, g.cx(4) + 14, y2 + ch - 6, {mk: null, c: 'k', sw: 2.5, cls: 'pth', o: ph4}));
    nodes.push(ln('xb', g.cx(4) + 14, y2 + 6, g.cx(4) - 14, y2 + ch - 6, {mk: null, c: 'k', sw: 2.5, cls: 'pth', o: ph4}));
  }
  nodes.push(tx('sum', L.W / 2, y3 + ch + 52, accept ? '本次前向产出 2 个 token（果、。）' : '本次前向产出 1 个 token（果），草稿作废', 't-ttl t-c', accept ? 'v' : 'k', ph4));
  const ro = t < .3 ? '第 k 次前向：主模型给出「苹」。' : t < .55 ? `MTP 用 h<sup>0</sup><sub>3</sub> 和 Emb(苹) 草拟：「${TOK[draftTok]}」。` :
    t < .8 ? '第 k+1 次前向：输入「我爱吃苹」+ 草稿，一次算完所有位置。' :
      (accept ? '「苹」位置的 argmax = 果 = 草稿 → <b>接受</b>；「果」位置的 argmax = 。→ 白送。' : '「苹」位置的 argmax = 果 ≠ 草稿「。」→ <b>拒绝</b>，用「果」。');
  return {nodes, ro};
}

const P_ = VZ.player({steps, layout, state: {}});
