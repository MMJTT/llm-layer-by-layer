/* ---------- data: one MLA layer, d = 8, 2 heads, d_h = 4, d_c = 3, d_c' = 4, d_h^R = 2, 4 tokens ---------- */
const TOK = ['我', '爱', '吃', '苹果'];
const nT = 4, d = 8, NH = 2, dh = 4, dc = 3, dcq = 4, dhR = 2, CUR = 3;   /* the current query = 「苹果」, position 3 */
const r = RNG(20261128);
const Hm = randM(r, nT, d, 1.0);
const WDKV = randM(r, d, dc, 0.5), WUK = randM(r, dc, NH * dh, 0.6), WUV = randM(r, dc, NH * dh, 0.6);
const WDQ = randM(r, d, dcq, 0.5), WUQ = randM(r, dcq, NH * dh, 0.6), WQR = randM(r, dcq, NH * dhR, 0.8), WKR = randM(r, d, dhR, 0.6);
const WO = randM(r, NH * dh, d, 0.4);
const WK_mha = randM(r, d, NH * dh, 0.45), WV_mha = randM(r, d, NH * dh, 0.45);   /* only for step 1: what MHA would cache */
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const softmax = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), z = e.reduce((p, c) => p + c, 0); return e.map(x => x / z); };
/* RoPE, rotate_half style. d = 2: one pair, angle = m (base^0 = 1). d = 4 (step 8 counter-example): freqs [1, 0.1] (base 100) */
const rope2 = (x, m) => [x[0] * Math.cos(m) - x[1] * Math.sin(m), x[1] * Math.cos(m) + x[0] * Math.sin(m)];
const TH4 = [1, 0.1];
const rope4 = (x, m) => { const rh = [-x[2], -x[3], x[0], x[1]]; return x.map((v, j) => v * Math.cos(m * TH4[j % 2]) + rh[j] * Math.sin(m * TH4[j % 2])); };
const C = matmul(Hm, WDKV);                       /* c^KV  [4, 3]  — the only content that is cached */
const KC = matmul(C, WUK), VC = matmul(C, WUV);   /* k^C, v^C  [4, 8] = 2 heads × 4 */
const CQ = matmul(Hm, WDQ), QC = matmul(CQ, WUQ); /* c^Q [4, 4], q^C [4, 8] */
const QRraw = matmul(CQ, WQR), KRraw = matmul(Hm, WKR);
const QR = QRraw.map((rw, t) => [0, 1].flatMap(h => rope2(rw.slice(h * dhR, h * dhR + dhR), t)));   /* q^R [4, 2 heads × 2] */
const KR = KRraw.map((rw, t) => rope2(rw, t));    /* k^R [4, 2], shared by both heads */
const K_mha = matmul(Hm, WK_mha), V_mha = matmul(Hm, WV_mha);
const SC = 1 / Math.sqrt(dh + dhR);
const HD = [0, 1].map(h => {
  const kC = sub(KC, h * dh, h * dh + dh), vC = sub(VC, h * dh, h * dh + dh);
  const Wk = WUK.map(rw => rw.slice(h * dh, h * dh + dh)), Wv = WUV.map(rw => rw.slice(h * dh, h * dh + dh));   /* [3, 4] */
  const q = QC[CUR].slice(h * dh, h * dh + dh), qr = QR[CUR].slice(h * dhR, h * dhR + dhR);
  const qlat = Wk.map(rw => dot(rw, q));          /* q_lat = q^C W^{UK T}_h  [3] */
  const sC = kC.map(k => dot(q, k)), sCabs = C.map(c => dot(qlat, c)), sR = KR.map(k => dot(qr, k));
  const s = sC.map((x, j) => (x + sR[j]) * SC), a = softmax(s);
  const o = [0, 1, 2, 3].map(e => a.reduce((acc, w, j) => acc + w * vC[j][e], 0));
  const obar = [0, 1, 2].map(e => a.reduce((acc, w, j) => acc + w * C[j][e], 0));
  const oabs = [0, 1, 2, 3].map(e => obar.reduce((acc, x, c) => acc + x * Wv[c][e], 0));
  /* step 8 counter-example: RoPE applied directly to q^C and k^C (d_h = 4) → the absorbed query depends on j */
  const qlatJ = [0, 1, 2, 3].map(j => { const qq = rope4(q, CUR - j); return Wk.map(rw => dot(rw, qq)); });
  return {kC, vC, Wk, Wv, q, qr, qlat, sC, sCabs, sR, s, a, o, obar, oabs, qlatJ};
});
const U = matmul([HD[0].o.concat(HD[1].o)], WO)[0];
const maxAbsDiff = (a, b) => Math.max(...a.map((x, i) => Math.abs(x - b[i])));
const h0 = HD[0];
/* real DeepSeek-V3 numbers (V3 §4.2): n_h = 128, d_h = 128, d_c = 512, d_h^R = 64 — elements per token per layer */
const BARS = [['MHA（128 头）', 2 * 128 * 128, 'k'], ['GQA 8 组', 2 * 8 * 128, 'k'], ['GQA 2 组', 2 * 2 * 128, 'k'], ['MLA（512 + 64）', 512 + 64, 'o'], ['MQA', 2 * 128, 'k']];

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(640, Math.min(780, W * 1.95))) : Math.round(Math.max(500, Math.min(580, W * 0.62)));
  return {W, H, nar, pad: nar ? 10 : 24, RL: nar ? 42 : 52, gap: nar ? 12 : 26, OPW: nar ? 22 : 32};
}
const fx = v => (+v).toFixed(1);
const rowv = a => '[' + a.map(x => F(x)).join(', ') + ']';
const col = a => a.map(x => [x]);
/* dashed rounded outline (a path, so it never covers the matrices drawn before it) */
const rrect = (k, x, y, w, h, stroke, o = 1, rr = 10) => ({t: 'path', k, cls: 'pth', stroke, sw: 1.6, dash: true, o,
  d: `M${fx(x + rr)} ${fx(y)}H${fx(x + w - rr)}Q${fx(x + w)} ${fx(y)} ${fx(x + w)} ${fx(y + rr)}V${fx(y + h - rr)}Q${fx(x + w)} ${fx(y + h)} ${fx(x + w - rr)} ${fx(y + h)}H${fx(x + rr)}Q${fx(x)} ${fx(y + h)} ${fx(x)} ${fx(y + h - rr)}V${fx(y + rr)}Q${fx(x)} ${fx(y)} ${fx(x + rr)} ${fx(y)}Z`});

/* flow layout: rows of items {k, c, r, rl} or operators {op}. One cell size for the whole figure. */
function flow(L, rows, o = {}) {
  const TOP = 34, BOT = o.bot == null ? 26 : o.bot, VG = o.vg == null ? 8 : o.vg, foot = o.foot || 0, maxCs = o.maxCs || 46;
  let cs = maxCs;
  rows.forEach(row => {
    let fixed = 0, cols = 0;
    row.forEach((it, n) => { if (it.op) fixed += L.OPW; else { cols += it.c; if (it.rl) fixed += L.RL; } if (n) fixed += L.gap * (it.op || row[n - 1].op ? 0.35 : 1); });
    cs = Math.min(cs, (L.W - 2 * L.pad - fixed) / cols);
  });
  const sumR = rows.reduce((s, row) => s + Math.max(...row.filter(it => !it.op).map(it => it.r)), 0);
  const vfix = rows.length * (TOP + BOT) + (rows.length - 1) * VG + foot + 16;
  cs = Math.min(cs, (L.H - vfix) / sumR);
  const totalH = sumR * cs + vfix - 16;
  let y = Math.max(8, (L.H - totalH) / 2);
  const P = {}, ops = [], rowsY = [];
  rows.forEach((row, ri) => {
    const mr = Math.max(...row.filter(it => !it.op).map(it => it.r));
    let w = 0;
    row.forEach((it, n) => { if (n) w += L.gap * (it.op || row[n - 1].op ? 0.35 : 1); w += it.op ? L.OPW : it.c * cs + (it.rl ? L.RL : 0); });
    let x = (L.W - w) / 2;
    const top = y + TOP;
    row.forEach((it, n) => {
      if (n) x += L.gap * (it.op || row[n - 1].op ? 0.35 : 1);
      if (it.op) { ops.push({t: 'text', k: 'op' + ri + '_' + n, x: x + L.OPW / 2, y: top + mr * cs / 2 + 7, s: it.op, cls: 't-big t-c'}); x += L.OPW; return; }
      if (it.rl) x += L.RL;
      P[it.k] = {x, y: top + (it.va === 'top' ? 0 : (mr - it.r) * cs / 2), w: it.c * cs, h: it.r * cs};
      x += it.c * cs;
    });
    rowsY.push({top, bot: top + mr * cs});
    y = top + mr * cs + BOT + VG;
  });
  return {cs, P, ops, rowsY, footY: y};
}
function mat(k, p, data, cs, kind, label, o = {}) {
  return Object.assign({t: 'mat', k, x: p.x, y: p.y, data, cs, kind, name: o.name || label.replace(/[_^{}]/g, ''), label, shape: '', num: cs >= 24, dec: cs >= 37 ? 2 : 1}, o);
}
const caption = (L, y, s, o = {}) => ({t: 'text', k: o.k || 'cap', x: L.W / 2, y, s, cls: o.cls || 't-sm t-c', fill: o.fill, o: o.o});
const revRows = (t, a, b, n) => t >= 1 ? n : Math.min(n, Math.floor(seg(t, a, b) * n + 1e-9) + (t > a ? 1 : 0));
const rowBox = (i, w, on) => on ? {r: i, c: 0, h: 1, w, a: true} : null;

/* ---------- steps ---------- */
const steps = [
{title: '出发点：MHA 每个 token 要缓存什么', dur: 2600, hold: 2800,
 body: '<p>先看普通的多头注意力（MHA）。4 个 token 的输入 h（每行 d = 8 维）经过 <span class="k">W<sup>K</sup></span>、<span class="v">W<sup>V</sup></span> 得到 K、V，每个头各 4 维、共 2 个头。</p><p>生成时这些 K、V 都要放进 KV cache：每个 token 每层 <b>2 × n<sub>h</sub> × d<sub>h</sub> = 16</b> 个数。DeepSeek-V3 的尺寸（128 头 × 128 维）下这是 32768 个数，128K 上下文一条序列要 488 GiB。</p><p>MLA 要做的事：<b>cache 里不放 K、V，只放一个很短的向量</b>。</p>',
 f: 'K = h W<sup>K</sup>, &nbsp; V = h W<sup>V</sup> &nbsp;<span class="n">→ cache 存 K、V</span>',
 shapes: [['h', '[4, 8]'], ['K, V', '[4, 8] = 2 头 × 4'], ['cache / token / 层', '2 · n_h · d_h = 16']],
 code: '<span class="c"># 2.1 节：每 token 在所有层里要缓存的元素数</span>\nif kind == "MHA": per_layer = 2 * n_h * d_h\nelif kind == "GQA": per_layer = 2 * n_g * d_h\nelif kind == "MLA": per_layer = d_c + d_hR',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}], [{k: 'K', c: 8, r: 4, rl: 1}], [{k: 'V', c: 8, r: 4, rl: 1}]], {foot: 30, maxCs: 38})
                  : flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}], [{k: 'K', c: 8, r: 4, rl: 1}, {k: 'V', c: 8, r: 4}]], {foot: 30, maxCs: 42});
  const e = seg(t, .15, .8), cs = g.cs, rev = Math.floor(e * 32.99);
  const nodes = [mat('h', g.P.h, Hm, cs, 'x', 'h（输入）', {rl: TOK}),
    mat('K', g.P.K, K_mha, cs, 'k', 'K（2 头）', {rl: TOK, reveal: t >= 1 ? 32 : rev, boxes: [{r: 0, c: 0, h: 4, w: 4, op: .35}, {r: 0, c: 4, h: 4, w: 4, op: .35}]}),
    mat('V', g.P.V, V_mha, cs, 'v', 'V（2 头）', {rl: L.nar ? TOK : null, reveal: t >= 1 ? 32 : rev})];
  nodes.push(caption(L, g.footY + 8, `KV cache：4 个 token × 16 = ${t >= .8 ? 64 : Math.round(rev * 2)} 个数`, {cls: 't-ttl t-c', fill: 'k'}));
  return {nodes, ro: `每个 token 每层缓存 k（8 个数）+ v（8 个数）= <b>16</b> 个数。例如 k<sub>苹果</sub> = ${rowv(K_mha[3])}。`};
 }},
{title: '下投影：h → 潜向量 c<sup>KV</sup>', dur: 4200, hold: 2600,
 body: '<p>MLA 先把每个 token 的 h 乘一个窄矩阵 <b>W<sup>DKV</sup></b>（D = down），压成一个只有 <b>d<sub>c</sub> = 3</b> 维的<span class="o">潜向量 c<sup>KV</sup></span>。</p><p>K 和 V <b>共用</b>这一个向量，所以叫「低秩 KV <b>联合</b>压缩」。V3 里 h 是 7168 维，c<sup>KV</sup> 只有 512 维。</p><p>（论文用列向量写 c = W<sup>DKV</sup>h；这里按行向量画，矩阵是它的转置，形状 [d, d<sub>c</sub>]。）</p>',
 f: 'c<sub>t</sub><sup>KV</sup> = W<sup>DKV</sup> h<sub>t</sub> &nbsp;<span class="n">（V2 式 9）</span>',
 shapes: [['h', '[4, 8]'], ['W<sup>DKV<sup>T</sup>', '[8, 3]'], ['c<sup>KV</sup>', '[4, 3]']],
 code: 'self.W_DKV = nn.Linear(d, d_c, bias=False)        <span class="c"># 式(9)</span>\nc_kv = self.W_DKV(h)                               <span class="c"># [B, T, d_c]</span>',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}], [{k: 'W', c: 3, r: 8}, {op: '→'}, {k: 'C', c: 3, r: 4, rl: 1}]], {foot: 10, maxCs: 38})
                  : flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}, {op: '×'}, {k: 'W', c: 3, r: 8}, {op: '='}, {k: 'C', c: 3, r: 4, rl: 1}]], {foot: 10, maxCs: 42});
  const cs = g.cs, n = revRows(t, .1, .9, 4), cur = t < 1 && t > .1 ? n - 1 : -1;
  const nodes = [...g.ops, mat('h', g.P.h, Hm, cs, 'x', 'h', {rl: TOK, boxes: [rowBox(cur, 8, cur >= 0)]}),
    mat('W', g.P.W, WDKV, cs, 'x', 'W^{DKV}'),
    mat('C', g.P.C, C, cs, 'o', 'c^{KV}', {rl: TOK, vis: i => i < n, boxes: [rowBox(cur, 3, cur >= 0)]})];
  const i = Math.max(0, cur >= 0 ? cur : 3);
  return {nodes, ro: `c<sup>KV</sup><sub>${TOK[i]}</sub> = h<sub>${TOK[i]}</sub> W<sup>DKV<sup>T</sup> = <b>${rowv(C[i])}</b>：8 个数压成 3 个。`};
 }},
{title: '只把 c<sup>KV</sup> 放进 cache', dur: 2400, hold: 3000,
 body: '<p>推理时 cache 里<b>只存 c<sup>KV</sup></b>：每个 token 每层 d<sub>c</sub> = 3 个数，而 MHA 要存 K、V 共 16 个。4 个 token 一共 12 个数对 64 个。</p><p>真实尺寸下差距更大：V3 的 d<sub>c</sub> = 512，对比 128 头 MHA 的 32768（后面还要加 64 维的 k<sup>R</sup>，见第 9 步）。</p><p>问题来了：注意力要的是每个头的 k、v，只存了 c<sup>KV</sup> 怎么算？</p>',
 f: 'cache：16 个数 / token &nbsp;→&nbsp; d<sub>c</sub> = 3 个数 / token',
 shapes: [['MHA cache', '[4, 16]（K、V）'], ['MLA cache', '[4, 3]（c<sup>KV</sup>）']],
 code: 'if cache is not None:                              <span class="c"># 只缓存 c^KV（和 k^R）</span>\n    c_kv = torch.cat([cache[0], c_kv], 1)\nnew_cache = (c_kv, k_r)',
 draw(L, t) {
  const KV = K_mha.map((rw, i) => rw.concat(V_mha[i]));
  const g = L.nar ? flow(L, [[{k: 'K', c: 8, r: 4, rl: 1}], [{k: 'V', c: 8, r: 4, rl: 1}], [{k: 'C', c: 3, r: 4, rl: 1}]], {foot: 30, maxCs: 34, vg: 26})
                  : flow(L, [[{k: 'kv', c: 16, r: 4, rl: 1}], [{k: 'C', c: 3, r: 4, rl: 1}]], {foot: 30, maxCs: 40, vg: 34});
  const e = seg(t, .2, .8), cs = g.cs, dim = {op: () => lerp(1, .3, e)};
  const mha = L.nar ? [mat('K', g.P.K, K_mha, cs, 'k', 'MHA 的 cache：K', Object.assign({rl: TOK}, dim)), mat('V', g.P.V, V_mha, cs, 'v', 'MHA 的 cache：V', Object.assign({rl: TOK}, dim))]
                    : [mat('kv', g.P.kv, KV, cs, 'k', 'MHA 的 cache：K | V', {rl: TOK, op: () => lerp(1, .3, e), num: cs >= 30})];
  const nodes = [rrect('cbox', g.P.C.x - L.RL - 6, g.P.C.y - 40, L.RL + 3 * cs + 12, 4 * cs + 48, 'o', e), ...mha,
    mat('C', g.P.C, C, cs, 'o', 'MLA 的 cache：c^{KV}', {rl: TOK, boxes: [{r: 0, c: 0, h: 4, w: 3, a: true, op: e}]})];
  nodes.push(caption(L, g.rowsY[L.nar ? 1 : 0].bot + 22, '4 × 16 = 64 个数', {k: 'c1', fill: 'k'}));
  nodes.push(caption(L, g.footY + 10, `4 × 3 = 12 个数（少 ${Math.round(64 / 12 * 10) / 10} 倍）`, {k: 'c2', cls: 't-ttl t-c', fill: 'o', o: e}));
  return {nodes, ro: 'cache 只有 c<sup>KV</sup> 这 12 个数。K、V 在需要时可以由它<b>上投影</b>出来（下一步），甚至可以完全不算出来（第 7、12 步）。'};
 }},
{title: '上投影：从 c<sup>KV</sup> 还原每个头的 k、v', dur: 3600, hold: 2600,
 body: '<p>需要 K、V 时，用 <span class="k">W<sup>UK</sup></span>、<span class="v">W<sup>UV</sup></span>（U = up）把 c<sup>KV</sup> 投影回 n<sub>h</sub>d<sub>h</sub> = 8 维，再拆成 2 个头。</p><p>关键：两个头用的是 W<sup>UK</sup> 的<b>不同列块</b>，所以<b>每个头的 key 都不一样</b>。这和 GQA/MQA 不同：GQA 里共享一组 KV 的头看到的 k、v 完全相同。MLA 只要求所有头的 k、v 落在同一个 3 维子空间里。</p>',
 f: 'k<sub>t</sub><sup>C</sup> = W<sup>UK</sup> c<sub>t</sub><sup>KV</sup>, &nbsp; v<sub>t</sub><sup>C</sup> = W<sup>UV</sup> c<sub>t</sub><sup>KV</sup> <span class="n">（式 10、11）</span>',
 shapes: [['W<sup>UK<sup>T</sup>, W<sup>UV<sup>T</sup>', '[3, 8]'], ['k<sup>C</sup>, v<sup>C</sup>', '[4, 8] = 2 头 × 4']],
 code: 'kC = self.W_UK(c_kv).view(B, Tk, H, self.d_h).transpose(1, 2)   <span class="c"># 展开每头 k^C</span>\nv = self.W_UV(c_kv).view(B, Tk, H, self.d_h).transpose(1, 2)    <span class="c"># 展开每头 v^C</span>',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'C', c: 3, r: 4, rl: 1}], [{k: 'W', c: 8, r: 3, rl: 1}], [{k: 'K', c: 8, r: 4, rl: 1}]], {foot: 26, maxCs: 36, vg: 2})
                  : flow(L, [[{k: 'C', c: 3, r: 4, rl: 1}, {op: '×'}, {k: 'W', c: 8, r: 3}, {op: '='}, {k: 'K', c: 8, r: 4, rl: 1}],
                             [{k: 'C2', c: 3, r: 4, rl: 1}, {op: '×'}, {k: 'W2', c: 8, r: 3}, {op: '='}, {k: 'V', c: 8, r: 4, rl: 1}]], {maxCs: 40});
  const cs = g.cs, n = revRows(t, .1, .55, 4), n2 = revRows(t, .55, .95, 4);
  const hb = [{r: 0, c: 0, h: 4, w: 4, op: .9}, {r: 0, c: 4, h: 4, w: 4, a: true, op: .9}];
  const nodes = [...g.ops, mat('C', g.P.C, C, cs, 'o', 'c^{KV}', {rl: TOK}), mat('W', g.P.W, WUK, cs, 'k', 'W^{UK}'),
    mat('K', g.P.K, KC, cs, 'k', '头 1 | 头 2：k^{C}', {rl: TOK, vis: i => i < n, boxes: hb})];
  if (!L.nar) nodes.push(mat('C2', g.P.C2, C, cs, 'o', 'c^{KV}', {rl: TOK}), mat('W2', g.P.W2, WUV, cs, 'v', 'W^{UV}'),
    mat('V', g.P.V, VC, cs, 'v', '头 1 | 头 2：v^{C}', {rl: TOK, vis: i => i < n2, boxes: hb}));
  else nodes.push(caption(L, g.footY + 2, 'v^C 由 W^UV 同理得到（形状一样）', {k: 'nv'}));
  return {nodes, ro: `k<sup>C</sup><sub>苹果</sub>：头 1 = ${rowv(KC[3].slice(0, 4))}，头 2 = ${rowv(KC[3].slice(4))}，两个头<b>不同</b>，但都由同一个 c<sup>KV</sup><sub>苹果</sub> = ${rowv(C[3])} 算出。`};
 }},
{title: '查询也压缩：c<sup>Q</sup> → q<sup>C</sup>', dur: 3000, hold: 2600,
 body: '<p>查询走同样的「先压后展」：<span class="q">c<sup>Q</sup> = W<sup>DQ</sup>h</span>（V3 是 1536 维），再 <span class="q">q<sup>C</sup> = W<sup>UQ</sup>c<sup>Q</sup></span> 展开成每头的 query。</p><p>查询<b>不进 cache</b>，所以这一步和 KV cache 无关。论文的原因是<b>减少训练时的激活显存</b>（V2 §2.1.2）。</p><p>下面只看最后一个 token「苹果」（位置 3）的 query：它是 decode 时唯一要算的那一行。</p>',
 f: 'c<sub>t</sub><sup>Q</sup> = W<sup>DQ</sup> h<sub>t</sub>, &nbsp; q<sub>t</sub><sup>C</sup> = W<sup>UQ</sup> c<sub>t</sub><sup>Q</sup> <span class="n">（式 12、13）</span>',
 shapes: [['c<sup>Q</sup>', '[4, 4]（d<sub>c</sub>′ = 4）'], ['q<sup>C</sup>', '[4, 8] = 2 头 × 4']],
 code: 'cQ = self.W_DQ(h)                                               <span class="c"># [B, Tq, d_c\']</span>\nqC = self.W_UQ(cQ).view(B, Tq, self.n_h, self.d_h).transpose(1, 2)',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}], [{k: 'cq', c: 4, r: 4, rl: 1}], [{k: 'q', c: 8, r: 4, rl: 1}]], {maxCs: 36})
                  : flow(L, [[{k: 'h', c: 8, r: 4, rl: 1}, {op: '→'}, {k: 'cq', c: 4, r: 4}, {op: '→'}, {k: 'q', c: 8, r: 4}]], {maxCs: 40, foot: 20});
  const cs = g.cs, a = seg(t, .1, .45), b = seg(t, .5, .85), hi = t > .85;
  const nodes = [...g.ops, mat('h', g.P.h, Hm, cs, 'x', 'h', {rl: TOK, boxes: [rowBox(3, 8, hi)]}),
    mat('cq', g.P.cq, CQ, cs, 'q', 'c^{Q}', {rl: L.nar ? TOK : null, op: () => a, boxes: [rowBox(3, 4, hi)]}),
    mat('q', g.P.q, QC, cs, 'q', '头 1 | 头 2：q^{C}', {rl: L.nar ? TOK : null, op: (i) => b * (hi && i !== 3 ? .35 : 1), boxes: [rowBox(3, 8, hi)]})];
  return {nodes, ro: `当前 query「苹果」：q<sup>C</sup> 头 1 = <b>${rowv(h0.q)}</b>，头 2 = ${rowv(HD[1].q)}。`};
 }},
{title: '朴素打分：q<sup>C</sup> · k<sup>C</sup>', dur: 4000, hold: 2600,
 body: '<p>先按最直接的方法算头 1 的打分（暂时不管位置编码）：把 cache 里每个 c<sup>KV</sup> 上投影成 <span class="k">k<sup>C</sup></span>，再和当前的 <span class="q">q<sup>C</sup></span> 点积。</p><p>这样做是对的，但很贵：<b>每生成一个 token，都要把全部历史 c<sup>KV</sup> 重新上投影一遍</b>。V3 尺寸下每个历史 token 约 3355 万 FLOPs（教程 2.3 节）。</p>',
 f: 's<sub>j</sub><sup>C</sup> = q<sub>3</sub><sup>C⊤</sup> k<sub>j</sub><sup>C</sup> = q<sub>3</sub><sup>C⊤</sup> (W<sup>UK</sup><sub>1</sub> c<sub>j</sub><sup>KV</sup>)',
 shapes: [['q<sup>C</sup>（头 1）', '[1, 4]'], ['k<sup>C</sup>（头 1）', '[4, 4]'], ['s<sup>C</sup>', '[4, 1]']],
 code: 'kC = self.W_UK(c_kv).view(B, Tk, H, self.d_h).transpose(1, 2)   <span class="c"># 每步都展开</span>\ns = q @ k.transpose(-2, -1) * self.scale',
 draw(L, t) {
  const g = flow(L, [[{k: 'q', c: 4, r: 1}], [{k: 'K', c: 4, r: 4, rl: 1}, {k: 's', c: 1, r: 4}]], {maxCs: 48, foot: 10});
  const cs = g.cs, n = revRows(t, .15, .9, 4), cur = t > .15 && t < 1 ? n - 1 : -1;
  const nodes = [mat('q', g.P.q, [h0.q], cs, 'q', '头 1：q^{C}_{苹果}', {boxes: [cur >= 0 ? {r: 0, c: 0, h: 1, w: 4} : null]}),
    mat('K', g.P.K, h0.kC, cs, 'k', '头 1：k^{C}', {rl: TOK, boxes: [rowBox(cur, 4, cur >= 0)]}),
    mat('s', g.P.s, col(h0.sC), cs, 's', 's^{C}', {vis: i => i < n, boxes: [rowBox(cur, 1, cur >= 0)]})];
  const j = cur >= 0 ? cur : 3;
  return {nodes, ro: `s<sup>C</sup><sub>${TOK[j]}</sub> = ${rowv(h0.q)} · ${rowv(h0.kC[j])} = <b>${F(h0.sC[j])}</b>`};
 }},
{title: '矩阵吸收：W<sup>UK</sup> 并进查询', dur: 4600, hold: 3200,
 body: '<p>换个结合顺序：<b>q<sup>C⊤</sup>(W<sup>UK</sup><sub>1</sub>c<sub>j</sub>) = (W<sup>UK⊤</sup><sub>1</sub>q<sup>C</sup>)<sup>⊤</sup>c<sub>j</sub></b>。先把当前 query 乘 W<sup>UK⊤</sup> 变成 3 维的 q<sub>lat</sub>（每步只算一次），再<b>直接和 cache 里的 c<sup>KV</sup> 点积</b>。</p><p>两条路径得到的分数一模一样（右边对照），但吸收版根本没有算出 K。这就是 V2 说的「W<sup>UK</sup> 可以被吸收」。</p>',
 f: 'q<sub>lat</sub> = W<sup>UK⊤</sup><sub>i</sub> q<sup>C</sup>, &nbsp; s<sub>j</sub><sup>C</sup> = q<sub>lat</sub><sup>⊤</sup> c<sub>j</sub><sup>KV</sup>',
 shapes: [['q<sub>lat</sub>', '[1, 3]（d<sub>c</sub> 维）'], ['c<sup>KV</sup>', '[4, 3]（cache 原样）'], ['s<sup>C</sup>', '[4, 1]']],
 code: 'W_UK = self.W_UK.weight.view(self.n_h, self.d_h, self.d_c)\nq_lat = torch.einsum("bhtd,hdc->bhtc", qC, W_UK)   <span class="c"># q̃ = W^UK_i^T q^C</span>\ns = q_lat @ c_kv[:, None].transpose(-2, -1)        <span class="c"># 直接和潜向量点积</span>',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'q', c: 4, r: 1}], [{k: 'K', c: 4, r: 4, rl: 1}, {k: 's', c: 1, r: 4}], [{k: 'ql', c: 3, r: 1}], [{k: 'C', c: 3, r: 4, rl: 1}, {k: 's2', c: 1, r: 4}]], {maxCs: 40, bot: 18, vg: 4})
                  : flow(L, [[{k: 'q', c: 4, r: 1}, {k: 'ql', c: 3, r: 1}], [{k: 'K', c: 4, r: 4, rl: 1}, {k: 's', c: 1, r: 4}, {op: '='}, {k: 'C', c: 3, r: 4, rl: 1}, {k: 's2', c: 1, r: 4}]], {maxCs: 46, foot: 30});
  const cs = g.cs;
  if (!L.nar) { g.P.q.x = g.P.K.x; g.P.ql.x = g.P.C.x; }
  const a = seg(t, .1, .4), n = revRows(t, .4, .9, 4), cur = t > .4 && t < 1 ? n - 1 : -1;
  const nodes = [...(L.nar ? [] : g.ops),
    mat('q', g.P.q, [h0.q], cs, 'q', '朴素（头 1）：q^{C}'), mat('K', g.P.K, h0.kC, cs, 'k', '', {rl: TOK, boxes: [rowBox(cur, 4, cur >= 0)]}),
    mat('s', g.P.s, col(h0.sC), cs, 's', '', {boxes: [rowBox(cur, 1, cur >= 0)]}),
    mat('ql', g.P.ql, [h0.qlat], cs, 'q', '吸收：q_{lat}', {op: () => a}),
    mat('C', g.P.C, C, cs, 'o', '', {rl: TOK, boxes: [rowBox(cur, 3, cur >= 0)]}),
    mat('s2', g.P.s2, col(h0.sCabs), cs, 's', '', {vis: i => i < n, boxes: [rowBox(cur, 1, cur >= 0)]})];
  if (!L.nar) nodes.push(caption(L, g.footY + 4, '左：展开 K 再点积（4 维）   右：q_lat 直接点 c^KV（3 维），分数相同', {k: 'cmp'}));
  const j = cur >= 0 ? cur : 3;
  return {nodes, ro: `q<sub>lat</sub> = W<sup>UK⊤</sup><sub>1</sub> q<sup>C</sup> = ${rowv(h0.qlat)}；s<sub>${TOK[j]}</sub>：吸收 ${rowv(h0.qlat)} · ${rowv(C[j])} = <b>${F(h0.sCabs[j], 3)}</b>，朴素 = <b>${F(h0.sC[j], 3)}</b>（最大差 ${maxAbsDiff(h0.sC, h0.sCabs).toExponential(0).replace('-', '−')}）`};
 }},
{title: '如果直接给 k<sup>C</sup> 加 RoPE，吸收就失效', dur: 3600, hold: 3200,
 body: '<p>反例：假设像普通注意力那样对 q<sup>C</sup>、k<sup>C</sup> 直接做 RoPE（这里 d<sub>h</sub> = 4，base = 100）。打分变成 q<sup>⊤</sup>R<sub>3</sub>R<sub>j</sub><sup>⊤</sup>W<sup>UK</sup>c<sub>j</sub>，<b>旋转矩阵夹在 q 和 W<sup>UK</sup> 中间，而且随 key 的位置 j 变</b>。</p><p>于是吸收后的 q<sub>lat</sub> 不再只有一个：对每个历史位置 j 都要一个不同的 q<sub>lat,j</sub>（右边 4 行各不相同），等于每步把全部前缀重算一遍。V2 §2.1.3：RoPE is incompatible with low-rank KV compression。</p>',
 f: 'q<sub>lat,j</sub> = W<sup>UK⊤</sup> R<sub>j</sub> R<sub>3</sub><sup>⊤</sup> q<sup>C</sup> &nbsp;<span class="n">随 j 变</span>',
 shapes: [['不加 RoPE', '4 行相同 = 一个 q_lat'], ['加 RoPE', '4 行不同（j = 3 时 Δ = 0 才相同）']],
 code: '<span class="c"># 2.4 节：夹在中间的「吸收矩阵」依赖相对位置</span>\nM = lambda t, j: WUQ_i.T @ A(t) @ A(j).T @ WUK_i\ncheck("M 只依赖相对位置：M(9,4) = M(25,20)", M(9, 4), M(25, 20))',
 draw(L, t) {
  const g = flow(L, [[{k: 'a', c: 3, r: 4, rl: 1}, {k: 'b', c: 3, r: 4, rl: 1}]], {maxCs: 52, foot: 60});
  const cs = g.cs, e = seg(t, .25, .75), rl = TOK.map(s => '对' + s);
  const nodes = [mat('a', g.P.a, [0, 1, 2, 3].map(() => h0.qlat), cs, 'q', '不加 RoPE：q_{lat}', {rl}),
    mat('b', g.P.b, h0.qlatJ, cs, 'q', '直接加 RoPE：q_{lat,j}', {rl, op: () => e, boxes: [{r: 3, c: 0, h: 1, w: 3, a: true, op: e}]})];
  nodes.push(caption(L, g.footY + 4, '左：一个向量对所有 key 通用；右：每个历史位置各要一个', {k: 'c1'}));
  nodes.push(caption(L, g.footY + 30, '→ 不能预先吸收，只能每步为全部前缀重算 key', {k: 'c2', cls: 't-mid t-c', fill: 'k', o: e}));
  return {nodes, ro: `加了 RoPE 后：对「我」(Δ = 3) 是 ${rowv(h0.qlatJ[0])}，对「吃」(Δ = 1) 是 ${rowv(h0.qlatJ[2])}，只有对自己 (Δ = 0) 才等于 ${rowv(h0.qlat)}。`};
 }},
{title: '解耦 RoPE：k<sup>R</sup> 单独一路、所有头共享', dur: 3600, hold: 3000,
 body: '<p>解决办法：<b>内容部分 q<sup>C</sup>、k<sup>C</sup> 不加 RoPE</b>（照样吸收），另开一路小维度的 <span class="q">q<sup>R</sup></span>、<span class="k">k<sup>R</sup></span> 专门携带位置。</p><p><span class="k">k<sup>R</sup> = RoPE(W<sup>KR</sup>h)</span>：<b>所有头共享一份</b>，要进 cache（存旋转好的）。<span class="q">q<sup>R</sup> = RoPE(W<sup>QR</sup>c<sup>Q</sup>)</span>：<b>每个头一份</b>，不进 cache。</p><p>cache 现在是 c<sup>KV</sup>（3）+ k<sup>R</sup>（2）= 每 token 5 个数，V3 是 512 + 64 = 576。</p>',
 f: 'k<sub>t</sub><sup>R</sup> = RoPE(W<sup>KR</sup>h<sub>t</sub>), &nbsp; q<sub>t</sub><sup>R</sup> = RoPE(W<sup>QR</sup>c<sub>t</sub><sup>Q</sup>) <span class="n">（式 14、15）</span>',
 shapes: [['k<sup>R</sup>', '[4, 2]（共享，缓存）'], ['q<sup>R</sup>', '[1, 2] × 2 头（不缓存）'], ['cache / token', 'd_c + d_h^R = 5']],
 code: 'cos, sin = rope_cos_sin(Tq, self.d_hR, self.base, offset=pos0)\nqR = apply_rope(self.W_QR(cQ).view(B, Tq, self.n_h, self.d_hR).transpose(1, 2), cos, sin)\nk_r = apply_rope(self.W_KR(h), cos, sin)        <span class="c"># [B, Tq, d_h^R] 所有头共享</span>',
 draw(L, t) {
  const g = L.nar ? flow(L, [[{k: 'q1', c: 2, r: 1}, {k: 'q2', c: 2, r: 1}], [{k: 'C', c: 3, r: 4, rl: 1}, {k: 'kr', c: 2, r: 4}]], {maxCs: 46, foot: 30, vg: 30})
                  : flow(L, [[{k: 'q1', c: 2, r: 1}, {k: 'q2', c: 2, r: 1}], [{k: 'C', c: 3, r: 4, rl: 1}, {k: 'kr', c: 2, r: 4}]], {maxCs: 50, foot: 30, vg: 30});
  const cs = g.cs, a = seg(t, .1, .45), b = seg(t, .5, .85);
  g.P.kr.x = g.P.C.x + 3 * cs + 8;
  const nodes = [rrect('cbox9', g.P.C.x - L.RL - 6, g.P.C.y - 42, L.RL + 5 * cs + 26, 4 * cs + 50, 'o'),
    mat('q1', g.P.q1, [h0.qr], cs, 'q', '头 1：q^{R}', {op: () => b}), mat('q2', g.P.q2, [HD[1].qr], cs, 'q', '头 2：q^{R}', {op: () => b}),
    mat('C', g.P.C, C, cs, 'o', 'c^{KV}', {rl: TOK}), mat('kr', g.P.kr, KR, cs, 'k', 'k^{R}', {op: () => a})];
  nodes.push(caption(L, g.footY + 10, `cache：每 token ${dc} + ${dhR} = ${dc + dhR} 个数（两个头共用）`, {k: 'c1', cls: 't-mid t-c', fill: 'o'}));
  return {nodes, ro: `k<sup>R</sup><sub>苹果</sub> = RoPE(${rowv(KRraw[3])}, 位置 3) = <b>${rowv(KR[3])}</b>；q<sup>R</sup> 每头各一份：头 1 ${rowv(h0.qr)}，头 2 ${rowv(HD[1].qr)}。`};
 }},
{title: '拼接后打分：内容分 + 位置分', dur: 4200, hold: 3000,
 body: '<p>每个头的 query、key 是拼接起来的：<span class="q">q = [q<sup>C</sup>; q<sup>R</sup>]</span>，<span class="k">k = [k<sup>C</sup>; k<sup>R</sup>]</span>（6 维）。点积自然拆成两部分：<b>内容分</b> q<sup>C</sup>·k<sup>C</sup>（可以吸收，第 7 步）+ <b>位置分</b> q<sup>R</sup>·k<sup>R</sup>（维度很小，直接算）。</p><p>注意缩放：除以 <b>√(d<sub>h</sub> + d<sub>h</sub><sup>R</sup>) = √6</b>，按拼接后的维度算（V3 是 √192）。</p>',
 f: 's<sub>j</sub> = (q<sup>C⊤</sup>k<sub>j</sub><sup>C</sup> + q<sup>R⊤</sup>k<sub>j</sub><sup>R</sup>) / √(d<sub>h</sub>+d<sub>h</sub><sup>R</sup>) <span class="n">（式 16～18）</span>',
 shapes: [['k（头 1）', '[4, 6] = [k^C | k^R]'], ['s<sup>C</sup>, s<sup>R</sup>, s', '[4, 1]']],
 code: 'q = torch.cat([qC, qR], -1)                     <span class="c"># [B, H, Tq, d_h + d_h^R]</span>\nk = torch.cat([kC, k_r[:, None].expand(-1, H, -1, -1)], -1)\ns = (q @ k.transpose(-2, -1) * self.scale)       <span class="c"># scale = 1/√(d_h + d_h^R)</span>',
 draw(L, t) {
  const kcat = h0.kC.map((rw, j) => rw.concat(KR[j])), qcat = h0.q.concat(h0.qr);
  const g = L.nar ? flow(L, [[{k: 'q', c: 6, r: 1}], [{k: 'K', c: 6, r: 4, rl: 1}], [{k: 'sc', c: 1, r: 4}, {op: '+'}, {k: 'sr', c: 1, r: 4}, {op: '→'}, {k: 's', c: 1, r: 4}]], {maxCs: 42})
                  : flow(L, [[{k: 'q', c: 6, r: 1}], [{k: 'K', c: 6, r: 4, rl: 1}, {k: 'sc', c: 1, r: 4}, {op: '+'}, {k: 'sr', c: 1, r: 4}, {op: '→'}, {k: 's', c: 1, r: 4}]], {maxCs: 48});
  const cs = g.cs, a = seg(t, .1, .4), b = seg(t, .4, .7), c2 = seg(t, .72, .95);
  if (!L.nar) g.P.q.x = g.P.K.x;
  const split = [{r: 0, c: 0, h: 4, w: 4, op: .8}, {r: 0, c: 4, h: 4, w: 2, a: true, op: .8}];
  const nodes = [...g.ops, mat('q', g.P.q, [qcat], cs, 'q', '头 1 的 q：内容 4 维 | 位置 2 维', {boxes: [{r: 0, c: 0, h: 1, w: 4, op: .8}, {r: 0, c: 4, h: 1, w: 2, a: true, op: .8}]}),
    mat('K', g.P.K, kcat, cs, 'k', 'k：内容 4 维 | 位置 2 维', {rl: TOK, boxes: split}),
    mat('sc', g.P.sc, col(h0.sC), cs, 's', 's^{C}', {op: () => a}), mat('sr', g.P.sr, col(h0.sR), cs, 's', 's^{R}', {op: () => b}),
    mat('s', g.P.s, col(h0.s), cs, 's', 's / √6', {op: () => c2})];
  return {nodes, ro: `对「我」：(${F(h0.sC[0])} + ${F(h0.sR[0])}) / √6 = <b>${F(h0.s[0])}</b>；对「苹果」自己：(${F(h0.sC[3])} + (${F(h0.sR[3])})) / √6 = <b>${F(h0.s[3])}</b>`};
 }},
{title: 'softmax，再对 v<sup>C</sup> 加权', dur: 4000, hold: 2800,
 body: '<p>剩下的和普通注意力一样：分数做 <span class="s">softmax</span> 得到权重 a，再对头 1 的 <span class="v">v<sup>C</sup></span> 各行加权求和，得到这个头的输出 o。</p><p>注意 value <b>只有内容部分</b> v<sup>C</sup>（4 维），没有 RoPE 部分；位置信息只参与打分。</p><p>当前 token 是序列最后一个，能看到所有 4 个位置，不需要因果掩码。</p>',
 f: 'o<sub>t,i</sub> = Σ<sub>j</sub> softmax<sub>j</sub>(s<sub>j</sub>) v<sub>j,i</sub><sup>C</sup> <span class="n">（式 18）</span>',
 shapes: [['a', '[4, 1]'], ['v<sup>C</sup>（头 1）', '[4, 4]'], ['o（头 1）', '[1, 4]']],
 code: 's = (q @ k.transpose(-2, -1) * self.scale).masked_fill(~mask, float("-inf"))\nreturn torch.softmax(s, -1) @ v                 <span class="c"># [B, H, Tq, d_h]</span>',
 draw(L, t) {
  const g = flow(L, [[{k: 's', c: 1, r: 4, rl: 1}, {op: '→'}, {k: 'a', c: 1, r: 4}, {k: 'V', c: 4, r: 4}], [{k: 'o', c: 4, r: 1}]], {maxCs: 50});
  const cs = g.cs, sm = ease(seg(t, .1, .35)), n = revRows(t, .4, .9, 4);
  g.P.o.x = g.P.V.x;
  const nodes = [...g.ops, mat('s', g.P.s, col(h0.s), cs, 's', 's', {rl: TOK}), mat('a', g.P.a, col(h0.a.map((p, j) => lerp(0, p, sm))), cs, 'p', 'a', {vmax: 1, op: () => sm}),
    mat('V', g.P.V, h0.vC, cs, 'v', '头 1：v^{C}'), mat('o', g.P.o, [h0.o], cs, 'v', '头 1：o = Σ_{j} a_{j} v_{j}', {reveal: t >= 1 ? 4 : Math.floor(seg(t, .4, .95) * 4.99), lpos: 'bottom'})];
  void n;
  return {nodes, ro: `a = softmax(${rowv(h0.s)}) = <b>${rowv(h0.a)}</b>；o = ${h0.a.map((p, j) => F(p) + '·v<sub>' + TOK[j] + '</sub>').join(' + ')} = <b>${rowv(h0.o)}</b>`};
 }},
{title: 'W<sup>UV</sup> 吸收进 W<sup>O</sup>：也不用算出 V', dur: 4600, hold: 3200,
 body: '<p>value 侧同样可以换结合顺序：<b>Σ<sub>j</sub> a<sub>j</sub> W<sup>UV</sup>c<sub>j</sub> = W<sup>UV</sup>(Σ<sub>j</sub> a<sub>j</sub>c<sub>j</sub>)</b>。先在 3 维潜空间里加权得到 ō，再乘 W<sup>UV</sup><sub>1</sub>，结果和上一步的 o 完全一样。</p><p>W<sup>UV</sup><sub>i</sub> 还能和输出投影 W<sup>O</sup> 合并（W<sup>O</sup><sub>i</sub>W<sup>UV</sup><sub>i</sub>），这就是「W<sup>UV</sup> 被吸收进 W<sup>O</sup>」。吸收之后 decode 就像一个 <b>MQA</b>：所有头共用同一个 key [c<sup>KV</sup>; k<sup>R</sup>] 和 value c<sup>KV</sup>。</p>',
 f: 'ō = Σ<sub>j</sub> a<sub>j</sub> c<sub>j</sub><sup>KV</sup>, &nbsp; u = Σ<sub>i</sub> (W<sup>O</sup><sub>i</sub>W<sup>UV</sup><sub>i</sub>) ō<sub>i</sub> <span class="n">（式 19）</span>',
 shapes: [['ō（头 1）', '[1, 3]（潜空间）'], ['o = ō W<sup>UV</sup><sub>1</sub><sup>T</sup>', '[1, 4]'], ['u = [o<sub>1</sub>; o<sub>2</sub>] W<sup>O T</sup>', '[1, 8]']],
 code: 'o_lat = torch.softmax(s, -1) @ c_kv[:, None]    <span class="c"># ō：在潜空间加权 [B, H, Tq, d_c]</span>\nreturn torch.einsum("bhtc,hdc->bhtd", o_lat, W_UV)   <span class="c"># 再乘 W^UV_i（之后进 W^O）</span>',
 draw(L, t) {
  const g = flow(L, [[{k: 'a', c: 1, r: 4, rl: 1}, {k: 'C', c: 3, r: 4}], [{k: 'ob', c: 3, r: 1}, {op: '→'}, {k: 'o', c: 4, r: 1}], [{k: 'u', c: 8, r: 1}]], {maxCs: 46, vg: 6});
  const cs = g.cs, a = seg(t, .1, .4), b = seg(t, .45, .7), c2 = seg(t, .75, .95);
  const nodes = [...g.ops, mat('a', g.P.a, col(h0.a), cs, 'p', 'a', {vmax: 1, rl: TOK}), mat('C', g.P.C, C, cs, 'o', 'cache 原样：c^{KV}'),
    mat('ob', g.P.ob, [h0.obar], cs, 'o', 'ō = Σ_{j} a_{j} c_{j}', {op: () => a}), mat('o', g.P.o, [h0.oabs], cs, 'v', 'o = ō W^{UV}', {op: () => b}),
    mat('u', g.P.u, [U], cs, 'x', '层输出 u = concat(o) · W^{O}', {op: () => c2})];
  return {nodes, ro: `吸收版 o = ${rowv(h0.oabs)}，上一步朴素版 o = ${rowv(h0.o)}，最大差 <b>${maxAbsDiff(h0.o, h0.oabs).toExponential(0).replace('-', '−')}</b>。全程没有算出 K、V。`};
 }},
{title: '真实配置：每 token 每层缓存多少个数', dur: 2400, hold: 3600,
 body: '<p>用 DeepSeek-V3 的真实尺寸（n<sub>h</sub> = 128，d<sub>h</sub> = 128，d<sub>c</sub> = 512，d<sub>h</sub><sup>R</sup> = 64，V3 §4.2）比较每个 token 每层要缓存的元素数：</p><p><b>MLA 576</b>，是 128 头 MHA（32768）的 1/57，相当于约 <b>2.25 组的 GQA</b>（V2 表 1）。但 GQA 只有 2 组时 128 个头只能看到 2 种 K、V，而 MLA 每个头的 K、V 仍各不相同。</p><p>乘上 61 层、BF16、128K 上下文：MLA 一条序列 8.58 GiB，MHA 488 GiB。</p>',
 f: 'MLA：(d<sub>c</sub> + d<sub>h</sub><sup>R</sup>) l ≈ 9/2 · d<sub>h</sub> l &nbsp; <span class="n">vs</span> &nbsp; MHA：2 n<sub>h</sub> d<sub>h</sub> l',
 shapes: [['MHA', '2 × 128 × 128 = 32768'], ['GQA n_g 组', '2 × n_g × 128'], ['MLA', '512 + 64 = 576'], ['MQA', '2 × 128 = 256']],
 code: 'mla_e = c["d_c"] + c["d_hR"]                    <span class="c"># 576</span>\nmha_e = 2 * c["n_h"] * c["d_h"]                 <span class="c"># 32768</span>\nper_tok = e * c["n_layers"] * bytes_per         <span class="c"># × 61 层 × 2 字节</span>',
 draw(L, t) {
  const nodes = [], e = ease(seg(t, .1, .9));
  const LW = L.nar ? 108 : 150, VW = L.nar ? 54 : 70, bx = L.pad + LW, bw = L.W - L.pad - VW - bx;
  const top = L.nar ? 40 : 30, panels = [{ttl: '全部（按 MHA 的长度画）', max: 32768, list: BARS}, {ttl: '放大 16 倍（按 2048 画）', max: 2048, list: BARS.slice(1)}];
  const rh = Math.min(L.nar ? 40 : 34, (L.H - top - 110) / 9.5);
  let y = top;
  panels.forEach((pn, pi) => {
    nodes.push({t: 'text', k: 'pt' + pi, x: bx, y: y + 4, s: pn.ttl, cls: 't-mid'});
    y += 16;
    pn.list.forEach(([nm, v, kc], k) => {
      const w = Math.max(2, Math.min(bw, bw * v / pn.max) * e), mla = kc === 'o';
      nodes.push({t: 'text', k: `bl${pi}_${k}`, x: bx - 10, y: y + rh / 2 + 5, s: nm, cls: 't-sm t-e', fill: mla ? 'o' : null});
      nodes.push({t: 'box', k: `bb${pi}_${k}`, x: bx, y: y + 4, w, h: rh - 10, rx: 4, fill: kc, tint: mla ? .9 : .55, stroke: kc, sw: 1, label: ''});
      nodes.push({t: 'text', k: `bv${pi}_${k}`, x: bx + w + 8, y: y + rh / 2 + 5, s: v > pn.max ? '' : String(v), cls: 't-mid', o: e, fill: mla ? 'o' : null});
      y += rh;
    });
    y += 30;
  });
  nodes.push(caption(L, L.H - 20, '单位：每 token 每层的元素数；再 × 61 层 × 2 字节（BF16）', {k: 'unit'}));
  return {nodes, ro: '128K 上下文、61 层、BF16，一条序列的 KV cache：MHA <b>488 GiB</b>，GQA 8 组 30.5 GiB，GQA 2 组 7.62 GiB，<b>MLA 8.58 GiB</b>，MQA 3.81 GiB。'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
