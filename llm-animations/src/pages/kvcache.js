/* ---------- data: a tiny 1-layer, 1-head decoder (d = 4) with RoPE ---------- */
const TOK = ['我', '爱', '吃', '苹果', '，', '你', '呢', '？'];
const NP = 2;                                  /* prompt = 我爱 */
const dk = 4, TH2 = [1, 0.1];                  /* toy RoPE: head_dim 4, base 100 */
const r = RNG(7);
const X = randM(r, 8, dk, 0.8), WQ = randM(r, dk, dk, 0.6), WK = randM(r, dk, dk, 0.6), WV = randM(r, dk, dk, 0.6);
const rope4 = (x, m) => { const rh = [-x[2], -x[3], x[0], x[1]]; return x.map((v, j) => v * Math.cos(m * TH2[j % 2]) + rh[j] * Math.sin(m * TH2[j % 2])); };
const Q = matmul(X, WQ).map(rope4), K = matmul(X, WK).map(rope4), V = matmul(X, WV);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const softmax = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), z = e.reduce((p, c) => p + c, 0); return e.map(x => x / z); };
/* decode with cache: one query row against K[0..p] */
function dec(p) {
  const s = K.slice(0, p + 1).map(k => dot(Q[p], k) / Math.sqrt(dk)), a = softmax(s);
  const o = [0, 1, 2, 3].map(j => a.reduce((acc, w, i) => acc + w * V[i][j], 0));
  return {s, a, o};
}
const DEC = TOK.map((_, p) => dec(p));
/* the same thing without cache: full causal attention over all p+1 rows, take the last row */
function fullLast(p) {
  const S = Q.slice(0, p + 1).map((q, i) => K.slice(0, p + 1).map((k, j) => j > i ? -Infinity : dot(q, k) / Math.sqrt(dk)));
  const A = S.map(softmax), O = matmul(A, V.slice(0, p + 1));
  return O[p];
}
const maxDiff = p => Math.max(...fullLast(p).map((v, j) => Math.abs(v - DEC[p].o[j])));
/* MiniMind numbers */
const MM = {layers: 8, kv: 4, hd: 96, bytes: 2, plin: 2 * (58982400 + 4915200), attn: 2 * 2 * 8 * 96 * 8};
const PER_TOK = 2 * MM.layers * MM.kv * MM.hd * MM.bytes;   /* 12288 bytes */
const TS = [256, 512, 768, 1024, 1280, 1536, 1792, 2048];
const noCache = t => t * MM.plin + MM.attn * t * (t + 1) / 2, withCache = t => MM.plin + MM.attn * t;

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(560, Math.min(640, W * 1.55))) : Math.round(Math.max(480, Math.min(570, W * 0.62)));
  return {W, H, nar, padX: nar ? 10 : 24, RL: nar ? 40 : 52};
}
const fx = v => (+v).toFixed(1);
const lineD = (x0, y0, x1, y1) => `M${fx(x0)} ${fx(y0)}L${fx(x1)} ${fx(y1)}`;
const rowv = a => '[' + a.map(x => F(x)).join(', ') + ']';
const kb = b => b / 1024;

/* chips row of tokens */
function chipRow(L, nodes, y, n, opts = {}) {
  const gap = L.nar ? 6 : 12, cw = Math.min(70, (L.W - 2 * L.padX - 7 * gap) / 8), x0 = (L.W - (8 * cw + 7 * gap)) / 2;
  for (let i = 0; i < n; i++) {
    const x = x0 + i * (cw + gap);
    nodes.push({t: 'box', k: 'c' + i, x, y, w: cw, h: 44, label: TOK[i], lcls: 't-mid', fill: i < NP ? 'x' : 'o', tint: i < NP ? .14 : .22,
      stroke: opts.hi === i ? 'accent' : null, sw: opts.hi === i ? 2.5 : 1.5, from: opts.from && i === opts.hi ? [opts.from[0] - cw / 2, opts.from[1]] : null});
  }
  return {cx: i => x0 + i * (cw + gap) + cw / 2, cw, x0, gap};
}

/* ---------- the decode scene: q against the whole cache ---------- */
function decodeScene(L, n, ph) {
  const p = n - 1, D = DEC[p], nodes = [], two = L.nar && n <= 3, g = L.nar ? 12 : 22, RL = L.RL;
  const soft = ph.soft, sv = D.s.map((s, i) => lerp(s, D.a[i], soft)), smax = Math.max(...D.s.map(Math.abs));
  let cs, xK, xS, xV, xA, yq, yk, yv, total;
  if (!two) {
    cs = Math.min(46, (L.W - 2 * L.padX - RL - 2 * g) / 9, (L.H - 165) / (n + 2));
    total = (n + 2) * cs + 128;
    const ox = (L.W - (RL + 9 * cs + 2 * g)) / 2 + RL;
    yq = Math.max(30, (L.H - total) / 2 + 28); yk = yq + cs + 44; yv = yk;
    xK = ox; xS = ox + 4 * cs + g; xV = xS + cs + g;
  } else {
    cs = Math.min(44, (L.W - 2 * L.padX - RL - g) / 5);
    total = 8 * cs + 172;
    const ox = (L.W - (RL + 5 * cs + g)) / 2 + RL;
    yq = Math.max(30, (L.H - total) / 2 + 28); yk = yq + cs + 44; yv = yk + n * cs + 44;
    xK = ox; xS = ox + 4 * cs + g; xA = ox; xV = ox + cs + g;
  }
  const sw = ph.sw, rowBox = sw >= 0 ? {r: sw, c: 0, h: 1, w: 4} : null;
  const newBox = ph.newHi ? {r: p, c: 0, h: 1, w: 4, a: true} : null;
  nodes.push({t: 'mat', k: 'q', x: xK, y: yq, data: [Q[p]], cs, kind: 'q', name: 'q', label: `q（「${TOK[p]}」，位置 ${p}）`, shape: '', boxes: [sw >= 0 ? {r: 0, c: 0, h: 1, w: 4} : null]});
  nodes.push({t: 'mat', k: 'Kc', x: xK, y: yk, data: K.slice(0, n), cs, kind: 'k', name: 'K', label: 'K cache', shape: '', rl: TOK.slice(0, n),
    op: (i) => i === p ? ph.newOp : 1, boxes: [rowBox, newBox]});
  nodes.push({t: 'mat', k: 'S', x: xS, y: yk, data: sv.map(v => [v]), cs, kind: soft > .5 ? 'p' : 's', name: soft > .5 ? 'a' : 's', label: soft > .5 ? 'a' : 's', shape: '',
    vmax: soft > .5 ? 1 : smax, vis: (i) => i < ph.sRev, boxes: [sw >= 0 ? {r: sw, c: 0, h: 1, w: 1, a: true} : null]});
  if (two) nodes.push({t: 'mat', k: 'A2', x: xA, y: yv, data: D.a.map(v => [v]), cs, kind: 'p', name: 'a', label: 'a', shape: '', vmax: 1, vis: () => soft >= 1});
  nodes.push({t: 'mat', k: 'Vc', x: xV, y: yv, data: V.slice(0, n), cs, kind: 'v', name: 'V', label: 'V cache', shape: '',
    op: (i) => i === p ? ph.newOp : 1, boxes: [newBox]});
  nodes.push({t: 'mat', k: 'o', x: xV, y: yv + n * cs + 14, data: [D.o], cs, kind: 'o', name: 'o', label: 'o = Σ_{j} a_{j} v_{j}', shape: '[1, 4]', lpos: 'bottom', reveal: ph.oRev});
  return {nodes, cs, D, p};
}
function decodePhase(L, n, u, newSlide) {
  const sRev = u >= .55 ? n : Math.floor(seg(u, .12, .5) * n + 1e-9) + (u > .12 ? 1 : 0);
  const sw = u > .12 && u < .5 ? Math.min(n - 1, Math.floor(seg(u, .12, .5) * n)) : -1;
  return decodeScene(L, n, {sw, sRev: Math.min(n, sRev), soft: ease(seg(u, .5, .65)), oRev: u >= 1 ? 4 : Math.floor(seg(u, .68, 1) * 4.999),
    newOp: newSlide ? seg(u, 0, .12) : 1, newHi: newSlide && u < .5});
}
function decodeRo(n, u) {
  const p = n - 1, D = DEC[p];
  if (u < .5) { const j = Math.min(n - 1, Math.floor(seg(u, .12, .5) * n)); return `s<sub>${TOK[j]}</sub> = q<sub>${TOK[p]}</sub> · k<sub>${TOK[j]}</sub> / √4 = ${rowv(Q[p])}·${rowv(K[j])} / 2 = <b>${F(D.s[j])}</b>`; }
  if (u < .66) return `softmax：[${D.s.map(x => F(x)).join(', ')}] → <b>[${D.a.map(x => F(x)).join(', ')}]</b>，只有 1 行，不需要因果掩码`;
  return `o = ${D.a.map((a, i) => `${F(a)}·v<sub>${TOK[i]}</sub>`).join(' + ')} = <b>${rowv(D.o)}</b> → 下一个 token「${TOK[p + 1]}」`;
}

/* ---------- steps ---------- */
const steps = [
{title: '自回归：一次只生成一个 token', dur: 7200, hold: 2400,
 body: '<p>语言模型生成文字是一个循环：把目前的整段 token 喂进模型，只取<b>最后一个位置</b>的 logits，采样出下一个 token，接到末尾，再来一轮。</p><p>这里提示词是「我爱」，模型依次生成「吃、苹果、，、你、呢、？」。每生成一个 token 就要完整跑一次 forward，生成 6 个就要 6 次。</p><p>问题是：第 6 次 forward 时，前面 7 个 token 已经算过很多遍了，<b>还要再算一遍吗？</b></p>',
 f: 'x<sub>t+1</sub> ~ softmax(logits(x<sub>1</sub> … x<sub>t</sub>)[−1])',
 shapes: [['input_ids', '[1, t]，每轮长 1'], ['logits[:, −1]', '[1, 6400]']],
 code: 'for _ in range(max_new_tokens):\n    past_len = past_key_values[0][0].shape[1] if past_key_values else 0\n    outputs = self.forward(input_ids[:, past_len:], attention_mask,\n                           past_key_values, use_cache=use_cache)\n    logits = outputs.logits[:, -1] / temperature\n    <span class="c"># ……top-k / top-p 采样出 next_token</span>\n    input_ids = torch.cat([input_ids, next_token], dim=-1)\n    past_key_values = outputs.past_key_values if use_cache else None',
 draw(L, t) {
  const nodes = [], k = Math.min(5, Math.floor(t * 6)), u = t >= 1 ? 1 : t * 6 - k, nIn = NP + k, shown = nIn + (u > .55 ? 1 : 0);
  const mw = L.nar ? 230 : 300, mh = 64, mx = (L.W - mw) / 2, my = L.nar ? 90 : 56, cy = L.nar ? L.H * 0.6 : L.H * 0.58;
  nodes.push({t: 'box', k: 'model', x: mx, y: my, w: mw, h: mh, label: 'MiniMind（8 层）', sub: `第 ${k + 1} 次 forward`, lcls: 't-ttl', fill: 'accent', tint: .1, stroke: 'accent'});
  const cr = chipRow(L, nodes, cy, shown, {hi: u > .55 ? nIn : -1, from: [L.W / 2, my + mh]});
  const xa = cr.cx(0) - cr.cw / 2, xb = cr.cx(nIn - 1) + cr.cw / 2, yb = cy + 52;
  nodes.push({t: 'path', k: 'brk', d: `M${fx(xa)} ${yb}L${fx(xa)} ${yb + 8}L${fx(xb)} ${yb + 8}L${fx(xb)} ${yb}`, cls: 'pth', stroke: 'ink2', sw: 1.6});
  nodes.push({t: 'text', k: 'brt', x: (xa + xb) / 2, y: yb + 30, s: `输入：${nIn} 个 token`, cls: 't-sm t-c'});
  const xm = (xa + xb) / 2;
  nodes.push({t: 'path', k: 'in', d: `M${fx(xm)} ${cy - 6}C${fx(xm)} ${fx((cy + my + mh) / 2)},${fx(L.W / 2 - 40)} ${fx((cy + my + mh) / 2)},${fx(L.W / 2 - 40)} ${my + mh + 6}`, cls: 'arr', mk: 'ink2'});
  const xn = cr.cx(nIn);
  nodes.push({t: 'path', k: 'out', d: `M${fx(L.W / 2 + 40)} ${my + mh + 6}C${fx(L.W / 2 + 40)} ${fx((cy + my + mh) / 2)},${fx(xn)} ${fx((cy + my + mh) / 2 - 10)},${fx(xn)} ${cy - 8}`, cls: 'arr a', mk: 'accent', o: seg(u, .25, .5)});
  nodes.push({t: 'text', k: 'outt', x: L.W / 2 + 50, y: my + mh + 22, s: '取最后一个位置采样', cls: 't-sm', o: seg(u, .25, .5)});
  nodes.push({t: 'text', k: 'prm', x: L.W / 2, y: L.H - 26, s: '灰色 = 提示词，黄色 = 生成的 token', cls: 't-sm t-c'});
  return {nodes, ro: `第 ${k + 1} 次 forward：输入 ${nIn} 个 token（${TOK.slice(0, nIn).join('')}），输出「<b>${TOK[nIn]}</b>」。`};
 }},
{title: '不用 cache：每一步都从头重算', dur: 6000, hold: 2600,
 body: '<p>最朴素的做法（use_cache=False）：每次 forward 都把整段序列重新过一遍，所有位置的 <span class="k">K</span>、<span class="v">V</span> 全部重新计算。</p><p>下图每行是一次 forward，每格是「算一个位置的 k、v」。<b>深色</b>是第一次算，<b>浅色</b>是重复劳动。重复的部分组成一个越来越大的三角形：生成 n 个 token，K/V 投影要做约 n²/2 次，而真正需要的只有 n 次。</p><p>注意力本身也一样：每次都在重算 t × t 的分数矩阵，而我们只用最后一行。</p>',
 f: '总计算 ≈ Σ<sub>t</sub> t = n(n+1)/2 <span class="n">vs</span> n',
 shapes: [['第 k 次 forward', '输入 [1, k+1]，算 k+1 行 K、V']],
 code: '<span class="c"># use_cache=False 时 past_key_values 恒为 None</span>\npast_len = 0\noutputs = self.forward(input_ids[:, 0:], ...)   <span class="c"># 每次都是整段</span>',
 draw(L, t) {
  const nodes = [], LW = L.nar ? 58 : 80, extra = L.nar ? 0 : 70, cp = Math.min(58, (L.W - 2 * L.padX - LW - extra) / 7);
  const ox = (L.W - (LW + 7 * cp + extra)) / 2 + LW, oy = Math.max(54, (L.H - 6 * cp - 90) / 2 + 20);
  let tot = 0, need = 0;
  for (let j = 0; j < 7; j++) nodes.push({t: 'text', k: 'h' + j, x: ox + (j + .5) * cp, y: oy - 14, s: TOK[j], cls: 't-mid t-c'});
  for (let k = 0; k < 6; k++) {
    const o = t >= 1 ? 1 : seg(t * 6, k, k + .4), y = oy + k * cp;
    nodes.push({t: 'text', k: 'rl' + k, x: ox - 10, y: y + cp / 2 + 5, s: `第 ${k + 1} 次`, cls: 't-sm t-e', o});
    for (let j = 0; j <= k + 1; j++) {
      const isNew = k === 0 || j === k + 1;
      if (o > 0) { tot++; if (isNew) need++; }
      nodes.push({t: 'box', k: `g${k}_${j}`, x: ox + j * cp + 2, y: y + 2, w: cp - 4, h: cp - 4, rx: 6, label: isNew ? '首算' : '重算', lcls: 't-sm',
        fill: isNew ? 'accent' : 'x', tint: isNew ? .8 : .12, tc: isNew ? 'lt' : 'ink2', stroke: isNew ? 'accent' : 'line', o});
    }
    if (!L.nar) nodes.push({t: 'text', k: 'pr' + k, x: ox + 7 * cp + 14, y: y + cp / 2 + 5, s: '→ ' + TOK[k + 2], cls: 't-mid', o, fill: 'o'});
  }
  const yb = oy + 6 * cp + 34;
  nodes.push({t: 'text', k: 'c1', x: L.W / 2, y: yb, s: `K、V 一共算了 ${tot} 行`, cls: 't-ttl t-c'});
  nodes.push({t: 'text', k: 'c2', x: L.W / 2, y: yb + 28, s: `其中真正需要的只有 ${need} 行（每个 token 算一次）`, cls: 't-sm t-c'});
  return {nodes, ro: `6 次 forward 累计计算 2 + 3 + 4 + 5 + 6 + 7 = <b>27</b> 行 K/V，其中 20 行是重算。生成 1000 个 token 时是约 50 万行对 1000 行。`};
 }},
{title: '为什么历史 K、V 可以复用', dur: 1600, hold: 2800,
 body: '<p>把第 2 次和第 3 次 forward 算出的 <span class="k">K</span> 放在一起：前 3 行<b>一个数都不差</b>。</p><p>原因是<b>因果掩码</b>：位置 j 的 hidden 在每一层都只依赖位置 ≤ j 的 token，后面追加多少新 token 都不会改变它；RoPE 用的位置 j 也不变。所以第 j 行的 k、v 一旦算出就永远不变，存起来复用即可。（双向注意力的 BERT 就做不到这一点。）</p><p>那为什么不缓存 <span class="q">Q</span>？因为下一个 token 只由<b>最后一行</b>的 q 决定，历史 q 以后再也用不到。</p>',
 f: 'k<sub>j</sub> = RoPE(h<sub>j</sub> W<sub>K</sub>, j)，h<sub>j</sub> 只依赖 x<sub>≤j</sub>',
 shapes: [['K（第 2 次）', '[3, 4]'], ['K（第 3 次）', '[4, 4]，前 3 行相同']],
 code: '<span class="c"># 面试题：KV cache 为什么只缓存 K、V 不缓存 Q？</span>\n<span class="c"># 生成第 t 个 token 只需要当前位置的 query，</span>\n<span class="c"># 与所有历史 key / value 计算；历史 query 不再被用到。</span>',
 draw(L, t) {
  const nodes = [], g = L.nar ? 16 : 30, RL = L.RL, e = seg(t, .2, .8);
  let cs, pK2, pK3, pQ;
  if (L.nar) {
    cs = Math.min(44, (L.W - 2 * L.padX - RL - g) / 8);
    const ox = (L.W - (RL + 8 * cs + g)) / 2 + RL, oy = Math.max(40, (L.H - (7 * cs + 150)) / 2 + 30);
    pK2 = [ox, oy]; pK3 = [ox, oy + 3 * cs + 64]; pQ = [ox + 4 * cs + g, oy + 3 * cs + 64];
  } else {
    cs = Math.min(48, (L.W - 2 * L.padX - 2 * RL - 3 * g) / 12);
    const tw = 2 * RL + 12 * cs + 2 * g, ox = (L.W - tw) / 2 + RL, oy = (L.H - 4 * cs) / 2 - 20;
    pK2 = [ox, oy]; pK3 = [ox + 4 * cs + g + RL, oy]; pQ = [pK3[0] + 4 * cs + g, oy];
  }
  nodes.push({t: 'mat', k: 'K2', x: pK2[0], y: pK2[1], data: K.slice(0, 3), cs, kind: 'k', name: 'K', label: 'K（第 2 次）', shape: '', rl: TOK.slice(0, 3),
    boxes: [{r: 0, c: 0, h: 3, w: 4, a: true, op: e}]});
  nodes.push({t: 'mat', k: 'K3', x: pK3[0], y: pK3[1], data: K.slice(0, 4), cs, kind: 'k', name: 'K', label: 'K（第 3 次）', shape: '', rl: TOK.slice(0, 4),
    boxes: [{r: 0, c: 0, h: 3, w: 4, a: true, op: e}]});
  nodes.push({t: 'mat', k: 'Q3', x: pQ[0], y: pQ[1], data: Q.slice(0, 4), cs, kind: 'q', name: 'Q', label: 'Q（第 3 次）', shape: '', op: (i) => i === 3 ? 1 : lerp(1, .25, e),
    boxes: [{r: 3, c: 0, h: 1, w: 4, op: e}]});
  const yb = L.nar ? pK3[1] + 4 * cs + 40 : pK2[1] + 4 * cs + 48;
  nodes.push({t: 'text', k: 'n1', x: L.W / 2, y: yb, s: '框住的 3 行完全相同 → 缓存复用', cls: 't-mid t-c', fill: 'accent', o: e});
  nodes.push({t: 'text', k: 'n2', x: L.W / 2, y: yb + 26, s: 'Q 只用最后一行 → 不用缓存', cls: 't-sm t-c', o: e});
  return {nodes, ro: `k<sub>吃</sub>：第 2 次 forward 算出 ${rowv(K[2])}，第 3 次重算还是 <b>${rowv(K[2])}</b>。`};
 }},
{title: 'Prefill：一次性处理整个提示词', dur: 3200, hold: 2400,
 body: '<p>生成分两个阶段。第一阶段叫 <b>prefill（预填充）</b>：把提示词「我爱」整段喂进去，和训练时一样并行算出 <span class="q">Q</span>、<span class="k">K</span>、<span class="v">V</span>，做带因果掩码的注意力，得到第一个新 token「吃」。</p><p>与训练不同的是：每一层把 K、V 原样交出来，组成 <b>past_key_values</b>，这就是 cache 的初始内容。MiniMind 每层一份 (k, v)，形状 [batch, seq, 4 个 KV 头, 96]。</p><p>这一步没有 cache，seq_len &gt; 1，所以走 Flash 路径：F.scaled_dot_product_attention(is_causal=True)。</p>',
 f: 'past_key_values = [(K<sup>(l)</sup>, V<sup>(l)</sup>) for l in 8 层]',
 shapes: [['X', '[2, 4]（官方 [1, 2, 768]）'], ['K, V cache', '[2, 4]（官方每层 [1, 2, 4, 96]）']],
 code: 'start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0\n<span class="c"># prefill：start_pos = 0</span>\npast_kv = (xk, xv) if use_cache else None\nif self.flash and (seq_len &gt; 1) and (not self.is_causal or past_key_value is None) \\\n        and (attention_mask is None or torch.all(attention_mask == 1)):\n    output = F.scaled_dot_product_attention(xq, xk, xv,\n        dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)',
 draw(L, t) {
  const nodes = [], g = L.nar ? 16 : 40, RL = L.RL, cs = Math.min(L.nar ? 44 : 50, (L.W - 2 * L.padX - RL - g) / 8);
  const ox = (L.W - (RL + 8 * cs + g)) / 2 + RL, y1 = L.nar ? 90 : 60, y2 = y1 + 2 * cs + 88;
  const rev = t >= 1 ? 8 : Math.floor(seg(t, 0, .6) * 8.99), cO = seg(t, .6, .8), nO = seg(t, .8, 1);
  nodes.push({t: 'mat', k: 'X', x: ox, y: y1, data: X.slice(0, 2), cs, kind: 'x', name: 'X', label: 'X（提示词）', shape: '', rl: TOK.slice(0, 2)});
  nodes.push({t: 'mat', k: 'Qp', x: ox + 4 * cs + g, y: y1, data: Q.slice(0, 2), cs, kind: 'q', name: 'Q', label: 'Q', shape: '', reveal: rev});
  nodes.push({t: 'box', k: 'cbox', x: ox - RL - 8, y: y2 - 40, w: RL + 8 * cs + g + 16, h: 2 * cs + 52, rx: 12, fill: 'k', tint: .05, stroke: 'k', dash: true, label: '', o: cO});
  nodes.push({t: 'mat', k: 'K', x: ox, y: y2, data: K.slice(0, 2), cs, kind: 'k', name: 'K', label: 'K', shape: '', rl: TOK.slice(0, 2), reveal: rev});
  nodes.push({t: 'mat', k: 'V', x: ox + 4 * cs + g, y: y2, data: V.slice(0, 2), cs, kind: 'v', name: 'V', label: 'V', shape: '', reveal: rev});
  nodes.push({t: 'text', k: 'cl', x: L.W / 2, y: y2 + 2 * cs + 36, s: 'past_key_value（这一层的 cache）', cls: 't-sm t-c', fill: 'k', o: cO});
  const cy = y2 + 2 * cs + 62;
  nodes.push({t: 'box', k: 'nxt', x: L.W / 2 - 80, y: cy, w: 160, h: 46, label: '下一个：吃', lcls: 't-mid', fill: 'o', tint: .22, o: nO});
  return {nodes, ro: rev < 8 ? '并行计算 2 个位置的 q、k、v（k、q 已按位置 0、1 做了 RoPE）。' : `cache 里：k<sub>我</sub> = ${rowv(K[0])}，k<sub>爱</sub> = ${rowv(K[1])}；v 同理。2×2 的因果注意力由 SDPA 一次算完。`};
 }},
{title: 'Decode：只算新 token 的 q、k、v', dur: 3600, hold: 2400,
 body: '<p>第二阶段是 <b>decode（逐 token 解码）</b>。这次 forward 的输入只有 1 个 token「吃」，而不是整段「我爱吃」。</p><p>它只算出自己的 <span class="q">q</span>、<span class="k">k</span>、<span class="v">v</span> 各一行，然后把 k、v <b>拼到 cache 末尾</b>：torch.cat 沿序列维（dim=1）。cache 从 2 行变成 3 行。</p><p>位置也要接着往后数：start_pos = cache 长度 = 2，RoPE 取 freqs_cos[2:3]。如果忘了这一步，新 token 会被当成位置 0，生成就乱了。</p>',
 f: 'K ← cat(K<sub>cache</sub>, k<sub>new</sub>), &nbsp; V ← cat(V<sub>cache</sub>, v<sub>new</sub>)',
 shapes: [['输入', '[1, 1]（只有「吃」）'], ['k<sub>new</sub>, v<sub>new</sub>', '[1, 4]'], ['cache', '[2, 4] → [3, 4]']],
 code: 'position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length],\n                       self.freqs_sin[start_pos:start_pos + seq_length])\n<span class="c"># Attention.forward：</span>\nif past_key_value is not None:\n    xk = torch.cat([past_key_value[0], xk], dim=1)\n    xv = torch.cat([past_key_value[1], xv], dim=1)\npast_kv = (xk, xv) if use_cache else None',
 draw(L, t) {
  const nodes = [], g = L.nar ? 16 : 40, RL = L.RL, cs = Math.min(L.nar ? 44 : 50, (L.W - 2 * L.padX - RL - g) / 8);
  const ox = (L.W - (RL + 8 * cs + g)) / 2 + RL, y1 = L.nar ? 90 : 60, y2 = y1 + 2 * cs + 88;
  const qO = seg(t, 0, .25), e = ease(seg(t, .3, .85)), up = 3.6;
  nodes.push({t: 'box', k: 'chip', x: ox - RL, y: y1, w: RL + 2 * cs - 8, h: cs, label: '吃', sub: L.nar ? '' : '位置 2', lcls: 't-ttl', fill: 'o', tint: .22, stroke: 'accent', sw: 2.5});
  nodes.push({t: 'path', k: 'ca', d: lineD(ox + 2 * cs - 4, y1 + cs / 2, ox + 2 * cs + 14, y1 + cs / 2), cls: 'arr', mk: 'ink2', o: qO});
  nodes.push({t: 'mat', k: 'qn', x: ox + 2 * cs + 22, y: y1, data: [Q[2]], cs: Math.min(cs, (L.W - L.padX - (ox + 2 * cs + 22)) / 4), kind: 'q', name: 'q', label: 'q_{吃}', shape: '', op: () => qO});
  nodes.push({t: 'text', k: 'sp', x: L.W / 2, y: y1 + cs + 26, s: 'start_pos = 2 → RoPE 用位置 2', cls: 't-sm t-c', o: qO});
  nodes.push({t: 'box', k: 'cbox', x: ox - RL - 8, y: y2 - 40, w: RL + 8 * cs + g + 16, h: 3 * cs + 52, rx: 12, fill: 'k', tint: .05, stroke: 'k', dash: true, label: ''});
  const pos = (i, j) => i === 2 ? [j, lerp(up, 2, e)] : [j, i];
  const op = (i) => i === 2 ? seg(t, .05, .3) : 1;
  nodes.push({t: 'mat', k: 'K', x: ox, y: y2, data: K.slice(0, 3), cs, kind: 'k', name: 'K', label: e > .95 ? 'K cache（3 行）' : 'K cache', shape: '', rl: TOK.slice(0, 3), live: true, pos, op,
    boxes: [{r: 2, c: 0, h: 1, w: 4, a: true, op: e > .98 ? 1 : 0}]});
  nodes.push({t: 'mat', k: 'V', x: ox + 4 * cs + g, y: y2, data: V.slice(0, 3), cs, kind: 'v', name: 'V', label: e > .95 ? 'V cache（3 行）' : 'V cache', shape: '', live: true, pos, op,
    boxes: [{r: 2, c: 0, h: 1, w: 4, a: true, op: e > .98 ? 1 : 0}]});
  nodes.push({t: 'text', k: 'cl', x: L.W / 2, y: y2 + 3 * cs + 36, s: '新的一行 torch.cat 到末尾（dim=1）', cls: 't-sm t-c', fill: 'k', o: seg(e, .9, 1)});
  return {nodes, ro: `只为「吃」算了 1 行：k = ${rowv(K[2])}，v = ${rowv(V[2])}。历史的 2 行原封不动。`};
 }},
{title: '新的 q 对整张 cache 打分', dur: 7000, hold: 2600,
 body: '<p>注意力只剩<b>一行</b>：新 token 的 <span class="q">q</span> 和 cache 里每一行 <span class="k">k</span> 做点积，得到 1 × 3 的<span class="s">分数</span>，softmax 后变成权重 a，再对 <span class="v">V cache</span> 的各行加权求和，得到输出 o。</p><p><b>为什么不需要因果掩码？</b>新 token 是序列里最靠后的那个，它本来就可以看见所有历史 token。代码里那行 mask 仍然执行，但 seq_len = 1 时 torch.full((1, 1), −inf).triu(1) 是个 0，加了等于没加。</p><p>这一步每层的代价是 1 × t，而不是 t × t。有 cache 时 MiniMind 走手写路径（Flash 路径要求 past_key_value is None）。</p>',
 f: 'o = softmax(q K<sub>cache</sub><sup>T</sup> / √d) · V<sub>cache</sub>',
 shapes: [['q', '[1, 4]'], ['K, V cache', '[3, 4]'], ['scores', '[1, 3]（官方 [1, 8, 1, t]）']],
 code: 'scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)\nif self.is_causal:\n    scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len),\n        float("-inf"), device=scores.device).triu(1)   <span class="c"># seq_len=1 → 0</span>\noutput = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv',
 draw(L, t) {
  const sc = decodePhase(L, 3, t, false);
  return {nodes: sc.nodes, ro: decodeRo(3, t)};
 }},
{title: 'cache 一行一行长大', dur: 10000, hold: 3000,
 body: '<p>之后每一步都一样：输入 1 个 token → 算 1 行 q、k、v → k、v 追加进 cache → q 对整张 cache 打分 → 输出 → 采样下一个 token。</p><p>看 cache 从 4 行长到 7 行：每步新算的只有<b>高亮的那一行</b>，历史行一直不动。注意力那一列的长度随 cache 增长，所以每步的注意力代价是 O(t)。</p><p>结果与「不用 cache、每次整段重算再取最后一行」<b>完全相同</b>，readout 里给出了逐元素比对。KV cache 是纯粹的计算复用，不是近似。</p>',
 f: 'cache 长度 t → 本步注意力 1 × t',
 shapes: [['K, V cache', '[t, 4]，t = 4 … 7'], ['MiniMind 每层', '[1, t, 4, 96]']],
 code: '<span class="c"># 教程 1.4 节的验证：</span>\nout = toy.generate(prompt, max_new_tokens=100, do_sample=False,\n                   use_cache=use_cache, eos_token_id=None)\nprint("两种方式生成的 100 个 token 完全一致:", torch.equal(outs[0], outs[1]))',
 draw(L, t) {
  const k = Math.min(3, Math.floor(t * 4)), u = t >= 1 ? 1 : t * 4 - k, n = 4 + k;
  const sc = decodePhase(L, n, u, true), p = n - 1;
  const ro = (u < .12 ? `输入「${TOK[p]}」（位置 ${p}）：算出 k、v 各 1 行，追加后 cache 长 ${n} 行。` : decodeRo(n, u)) +
    (u >= 1 ? `<br>与不用 cache 整段重算的最后一行比对：max |差| = <b>${maxDiff(p) === 0 ? '0' : maxDiff(p).toExponential(1).replace('-', '−')}</b>（完全一致）` : '');
  return {nodes: sc.nodes, ro};
 }},
{title: '显存账：每个 token 占多少 cache', dur: 4200, hold: 3000,
 body: '<p>cache 省了计算，但要占显存。每个 token 在每一层都要存一份 k 和一份 v，每份是 KV 头数 × head_dim 个数：</p><p>MiniMind：2（K 和 V）× 8 层 × 4 个 KV 头 × 96 维 × 2 字节（bf16）= <b>12,288 字节 = 12 KB / token</b>。</p><p>它随序列长度和 batch <b>线性增长</b>。上下文开到 32768 时，一条序列的 cache 是 384 MB，已经是模型权重（约 64M 参数，bf16 约 122 MB）的 3 倍。这就是长上下文推理首先卡在显存上的原因。</p>',
 f: 'cache 字节 = 2 × 层数 × KV 头数 × head_dim × seq_len × batch × 字节数',
 shapes: [['每 token', '2×8×4×96×2 = 12288 B'], ['1 KB, 1 MB', '1024 B, 1024 KB']],
 code: '<span class="c"># 每层 past_kv = (xk, xv)，形状 [B, T, n_kv_heads, head_dim]</span>\nprint(tuple(o.past_key_values[0][0].shape))\n<span class="c"># 官方 768×8 模型、长度 T 时：(1, T, 4, 96)</span>',
 draw(L, t) {
  const nodes = [], fac = [['2', 'K 和 V'], ['8', '层'], ['4', 'KV 头'], ['96', '头维度'], ['2', '字节']], val = [2, 8, 4, 96, 2];
  const pw = L.W - 2 * L.padX, gx = L.nar ? 18 : 30, cw = Math.min(110, (pw - 4 * gx) / 5), x0 = (L.W - (5 * cw + 4 * gx)) / 2, y0 = 30;
  const nOn = t >= 1 ? 5 : Math.floor(seg(t, 0, .5) * 5.99);
  let prod = 1;
  fac.forEach(([a, b], k) => {
    const o = k < nOn ? 1 : .15; if (k < nOn) prod *= val[k];
    nodes.push({t: 'box', k: 'f' + k, x: x0 + k * (cw + gx), y: y0, w: cw, h: 60, label: a, sub: b, lcls: 't-ttl', fill: k === 2 ? 'k' : 'accent', tint: .12, stroke: k === 2 ? 'k' : 'accent', o});
    if (k) nodes.push({t: 'text', k: 'x' + k, x: x0 + k * (cw + gx) - gx / 2, y: y0 + 36, s: '×', cls: 't-mid t-c', o});
  });
  nodes.push({t: 'text', k: 'prod', x: L.W / 2, y: y0 + 104, s: nOn >= 5 ? '= 12,288 字节 = 12 KB / token' : `= ${prod.toLocaleString('en-US')}`, cls: 't-ttl t-c', fill: 'accent'});
  const rows = [[512, '512 token'], [2048, '2048 token'], [8192, '8192 token'], [32768, '32768 token']];
  const LW = L.nar ? 96 : 120, VW = L.nar ? 66 : 90, bx = L.padX + LW, bwMax = L.W - L.padX - VW - bx, yb = y0 + 150, rh = Math.min(L.nar ? 64 : 54, (L.H - yb - 50) / 5);
  const e = ease(seg(t, .5, 1)), mb = n => n * PER_TOK / 1048576, maxMB = 384;
  rows.forEach(([n, lab], k) => {
    const y = yb + k * rh, w = Math.max(2, bwMax * mb(n) / maxMB * e);
    nodes.push({t: 'text', k: 'bl' + k, x: bx - 10, y: y + 20, s: lab, cls: 't-sm t-e'});
    nodes.push({t: 'box', k: 'bb' + k, x: bx, y: y + 4, w, h: 24, rx: 4, fill: 'k', tint: .75, stroke: 'k', sw: 1, label: ''});
    nodes.push({t: 'text', k: 'bv' + k, x: bx + w + 8, y: y + 21, s: `${mb(n)} MB`, cls: 't-mid', o: e});
  });
  const y = yb + 4 * rh + 8, w = bwMax * 122 / maxMB * e;
  nodes.push({t: 'text', k: 'wl', x: bx - 10, y: y + 20, s: '模型权重', cls: 't-sm t-e'});
  nodes.push({t: 'box', k: 'wb', x: bx, y: y + 4, w: Math.max(2, w), h: 24, rx: 4, fill: 'x', tint: .35, stroke: 'x', sw: 1, dash: true, label: ''});
  nodes.push({t: 'text', k: 'wv', x: bx + w + 8, y: y + 21, s: '≈ 122 MB', cls: 't-mid', o: e});
  return {nodes, ro: '一条 2048 token 的序列：12 KB × 2048 = <b>24 MB</b>；batch = 16 就是 384 MB。注意存的是 repeat_kv <b>之前</b>的 4 个 KV 头。'};
 }},
{title: 'GQA：KV 头越少，cache 越小', dur: 3000, hold: 3000,
 body: '<p>cache 大小和 <b>KV 头数</b>成正比，和 Q 头数无关。所以减少 KV 头是压缩 cache 最直接的办法：</p><p><b>MHA</b>：8 个 Q 头各有自己的 K、V，24 KB / token。<b>GQA</b>（MiniMind）：每 2 个 Q 头共用一组 K、V，只存 4 组，12 KB / token，<b>减半</b>。<b>MQA</b>：所有 Q 头共用 1 组，只要 3 KB，但效果下降更明显。</p><p>cache 里只存这几组；算注意力时 repeat_kv 才临时复制成 8 份对齐 Q 头。GQA 主要省的是推理显存和带宽，训练计算量节省不多。</p>',
 f: 'cache ∝ n_kv_heads <span class="n">（8 → 4 → 1）</span>',
 shapes: [['MHA', '8 KV 头：24 KB / token'], ['GQA（MiniMind）', '4 KV 头：12 KB / token'], ['MQA', '1 KV 头：3 KB / token']],
 code: 'self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)\n<span class="c"># 存进 cache 的是 repeat_kv 之前的 xk、xv</span>\npast_kv = (xk, xv) if use_cache else None\nxk = repeat_kv(xk, self.n_rep)   <span class="c"># 4 头 → 8 头，只在计算时</span>',
 draw(L, t) {
  const nodes = [], rows = [['MHA', 8], ['GQA · MiniMind', 4], ['MQA', 1]], e = ease(seg(t, .3, 1));
  const qw = L.nar ? 15 : 24, qg = L.nar ? 4 : 6, sw = 8 * qw + 7 * qg, bh = (L.H - 40) / 3;
  const sx = L.padX + (L.nar ? 0 : 20), bx = sx + sw + (L.nar ? 18 : 40), bwMax = L.W - L.padX - bx - (L.nar ? 4 : 120);
  rows.forEach(([nm, g], k) => {
    const y = 24 + k * bh, hl = g === 4;
    nodes.push({t: 'text', k: 'nm' + k, x: sx, y: y + 16, s: `${nm}：${g} 个 KV 头`, cls: 't-mid', fill: hl ? 'accent' : null});
    for (let h = 0; h < 8; h++) {
      nodes.push({t: 'box', k: `q${k}_${h}`, x: sx + h * (qw + qg), y: y + 32, w: qw, h: qw, rx: 3, fill: 'q', tint: .5, stroke: 'q', sw: 1, label: ''});
    }
    const per = 8 / g;
    for (let c = 0; c < g; c++) {
      const xa = sx + c * per * (qw + qg), w = per * (qw + qg) - qg;
      nodes.push({t: 'box', k: `k${k}_${c}`, x: xa, y: y + 32 + qw + 8, w, h: qw, rx: 3, fill: 'k', tint: .6, stroke: 'k', sw: 1, label: ''});
      nodes.push({t: 'box', k: `v${k}_${c}`, x: xa, y: y + 32 + 2 * qw + 12, w, h: qw, rx: 3, fill: 'v', tint: .6, stroke: 'v', sw: 1, label: ''});
    }
    const kbt = 2 * 8 * g * 96 * 2 / 1024, w = Math.max(2, bwMax * kbt / 24 * e), yb = y + 32 + qw;
    nodes.push({t: 'box', k: 'bar' + k, x: bx, y: yb, w, h: 22, rx: 4, fill: hl ? 'accent' : 'k', tint: hl ? .8 : .55, stroke: hl ? 'accent' : 'k', sw: 1, label: ''});
    nodes.push({t: 'text', k: 'bv' + k, x: bx, y: yb - 10, s: `${kbt} KB / token`, cls: 't-mid', o: e});
    nodes.push({t: 'text', k: 'bm' + k, x: bx, y: yb + 44, s: `32K 上下文：${kbt * 32} MB`, cls: 't-sm', o: e});
  });
  return {nodes, ro: '蓝 = Q 头，红 = K 头，绿 = V 头；横向对齐表示哪些 Q 头共用同一组 K、V。MHA → GQA 每 token 从 24 KB 降到 <b>12 KB</b>。'};
 }},
{title: '每个 token 的计算量：O(t²) 对 O(t)', dur: 3200, hold: 3200,
 body: '<p>按 MiniMind 的真实尺寸估算生成第 t 个 token 的 FLOPs（约 64M 参数，线性层每 token 约 2 × 参数量 ≈ 128 MFLOPs）：</p><p><b>不用 cache</b>：整段 t 个 token 全部重算。线性层 t × 128M 随 t 线性增长，注意力 ∝ t² 二次增长，序列越长越占主导，所以每 token 是 O(t²)。2048 时约 313 GFLOPs。<br><b>用 cache</b>：线性层只算 1 个 token（固定 128M），注意力是 1 × t，每 token 是 O(t)，而且主要是那个常数项。2048 时约 178 MFLOPs，<b>相差约 1760 倍</b>。</p><p>注意两个面板的单位不同（G 和 M）。实际 decode 速度还受显存带宽限制：每步都要读一遍全部权重和整个 cache，cache 越大越慢。点柱子看具体数。</p>',
 f: 'no cache: t·P + c·t(t+1)/2 &nbsp; vs &nbsp; cache: P + c·t',
 shapes: [['P', '2 × 63.9M ≈ 128 MFLOPs'], ['c', '每层 4×768 × 8 层 = 24576 FLOPs / 个 key']],
 code: '<span class="c"># use_cache=True：每次 forward 只喂新 token</span>\noutputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=True)',
 draw(L, t, st) {
  const nodes = [], e = ease(t), sel = st.sel10 != null ? st.sel10 : 7;
  const x0 = L.padX + (L.nar ? 6 : 30), x1 = L.W - L.padX - (L.nar ? 0 : 20), slot = (x1 - x0) / 8, bw = Math.min(44, slot * .62);
  const panels = [{k: 'a', ttl: '不用 cache（GFLOPs / token）', f: noCache, unit: 1e9, col: 'k'}, {k: 'b', ttl: '用 cache（MFLOPs / token）', f: withCache, unit: 1e6, col: 'v'}];
  const ph = (L.H - 70) / 2;
  panels.forEach((pn, pi) => {
    const yT = 16 + pi * (ph + 18), yA = yT + 46, yB = yT + ph - 34, mx = pn.f(2048) / pn.unit;
    nodes.push({t: 'text', k: 'tt' + pn.k, x: x0, y: yT + 14, s: pn.ttl, cls: 't-mid', fill: pn.col});
    nodes.push({t: 'path', k: 'ax' + pn.k, d: lineD(x0, yB, x1, yB), cls: 'pth', stroke: 'ink2', sw: 1.2});
    TS.forEach((T0, i) => {
      const v = pn.f(T0) / pn.unit, h = Math.max(2, (yB - yA) * v / mx * e), x = x0 + i * slot + (slot - bw) / 2, on = i === sel;
      nodes.push({t: 'box', k: `b${pn.k}${i}`, x, y: yB - h, w: bw, h, rx: 3, fill: pn.col, tint: on ? .95 : .55, stroke: on ? 'accent' : pn.col, sw: on ? 2.5 : 1, label: '',
        click: () => { st.sel10 = i; P.render(); }});
      nodes.push({t: 'text', k: `v${pn.k}${i}`, x: x + bw / 2, y: yB - h - 7, s: String(Math.round(v)), cls: 't-sm t-c', o: e});
      nodes.push({t: 'text', k: `x${pn.k}${i}`, x: x + bw / 2, y: yB + 20, s: String(T0), cls: 't-sm t-c'});
    });
  });
  nodes.push({t: 'text', k: 'xl', x: (x0 + x1) / 2, y: L.H - 12, s: '当前上下文长度 t', cls: 't-sm t-c'});
  const T0 = TS[sel], a = noCache(T0), b = withCache(T0);
  return {nodes, ro: `t = ${T0}：不用 cache ≈ <b>${(a / 1e9).toFixed(1)} GFLOPs</b>（线性层 ${(T0 * MM.plin / 1e9).toFixed(1)} G + 注意力 ${(MM.attn * T0 * (T0 + 1) / 2 / 1e9).toFixed(1)} G）；用 cache ≈ <b>${(b / 1e6).toFixed(0)} MFLOPs</b>；相差 ${Math.round(a / b)} 倍。`};
 }}
];
const P = VZ.player({steps, layout, state: {}});
