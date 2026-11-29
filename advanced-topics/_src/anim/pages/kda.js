/* ---------- data: d_k = d_v = 4，所有数都由固定种子算出 ---------- */
const DK = 4;
const rnd = RNG(20251030);
const unit = a => { const n = Math.hypot(...a); return a.map(x => x / n); };
const rv = (n, sd) => Array.from({length: n}, () => gauss(rnd) * sd);
const outer = (a, b) => a.map(x => b.map(y => x * y));
const addM = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
const scaleM = (A, s) => A.map(r => r.map(v => v * s));
const rowScale = (A, a) => A.map((r, i) => r.map(v => v * a[i]));
const vecM = (v, M) => M[0].map((_, j) => v.reduce((s, x, i) => s + x * M[i][j], 0));   /* v<sup>T</sup> M（= M<sup>T</sup> v） */
const vsub = (a, b) => a.map((x, i) => x - b[i]);
const vadd = (a, b) => a.map((x, i) => x + b[i]);
const Z4 = () => Array.from({length: DK}, () => Array(DK).fill(0));
const col = v => v.map(x => [x]), row = v => [v];
const lerpM = (A, B, t) => A.map((r, i) => r.map((v, j) => lerp(v, B[i][j], t)));

/* 线性注意力：3 个 token 依次写入 */
const KL = [0, 1, 2].map(() => unit(rv(DK, 1))), VL = [0, 1, 2].map(() => rv(DK, 0.6));
const S1 = outer(KL[0], VL[0]), S2 = addM(S1, outer(KL[1], VL[1]));
const OUT3 = outer(KL[2], VL[2]), S3 = addM(S2, OUT3);
const QL = unit(rv(DK, 1)), OL = vecM(QL, S3);
/* 同一个 key 写两次：k_a → v1，k_b → v_m，k_a → v2 */
const KA = unit(rv(DK, 1)), KB = unit(rv(DK, 1));
const V1 = rv(DK, 0.6), VM = rv(DK, 0.6), V2 = rv(DK, 0.6);
const SLIN = addM(addM(outer(KA, V1), outer(KB, VM)), outer(KA, V2));
const RLIN = vecM(KA, SLIN);
/* delta rule（β = 1）*/
const dstep = (S, k, v, b) => addM(S, outer(k, vsub(v, vecM(k, S)).map(x => x * b)));
const SD = dstep(dstep(Z4(), KA, V1, 1), KB, VM, 1);          /* 写完 (k_a,v1)、(k_b,v_m) 后的状态 */
const VOLD = vecM(KA, SD), ERR = vsub(V2, VOLD), DOUT = outer(KA, ERR);
const SNEW = addM(SD, DOUT), RNEW = vecM(KA, SNEW);
/* 门控 */
const AG = 0.6, SG = scaleM(SNEW, AG);
const AK = [0.95, 0.4, 0.8, 0.15], SKD = rowScale(SNEW, AK);
/* 完整一步 KDA：新 token (q, k, v)，β = 0.7 */
const KN = unit(rv(DK, 1)), VN = rv(DK, 0.6), QN = unit(rv(DK, 1)), BN = 0.7, AN = [0.9, 0.5, 0.97, 0.3];
const F1 = rowScale(SNEW, AN), FOLD = vecM(KN, F1), FERR = vsub(VN, FOLD), FW = outer(KN, FERR.map(x => x * BN));
const F2 = addM(F1, FW), FO = vecM(QN, F2);
/* Kimi Linear 真实配置（HF config.json）*/
const FULL = [4, 8, 12, 16, 20, 24, 27], NL = 27;
const MLA_TOK = 512 + 64, KDA_ST = 32 * 128 * 128 + 3 * 4096 * 3;
const cacheFull = T => NL * MLA_TOK * T * 2, cacheHyb = T => (7 * MLA_TOK * T + 20 * KDA_ST) * 2;
const VMX = 1.1;
const vec = (v, d = 2) => '[' + v.map(x => F(x, d)).join(', ') + ']';
const fmtB = b => b >= 2 ** 30 ? (b / 2 ** 30).toFixed(2) + ' GiB' : (b / 2 ** 20).toFixed(1) + ' MiB';

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(600, Math.min(690, W * 1.75))) : Math.round(Math.max(470, Math.min(560, W * 0.6)));
  return {W, H, nar, padX: nar ? 10 : 24};
}
const OPW = 30, LT = 36, LB = 30;   /* 运算符宽度、矩阵上方标签空间、下方形状空间 */
/* lines: [[item | {op}]]；item = {k, data, kind, label, shape, ...}；自动定 cs 并居中 */
function eqn(L, lines, o = {}) {
  const avW = L.W - 2 * L.padX, csMax = o.csMax || (L.nar ? 40 : 50);
  let cs = csMax;
  for (const ln of lines) {
    const cols = ln.reduce((s, it) => s + (it.op != null ? 0 : it.data[0].length), 0), ops = ln.filter(it => it.op != null).length;
    cs = Math.min(cs, (avW - ops * OPW - (o.extraW || 0)) / cols);
  }
  const rowsOf = ln => Math.max(...ln.filter(it => it.op == null).map(it => it.data.length));
  const avH = L.H - (o.top || 20) - (o.bot || 20);
  const hNeed = cs0 => lines.reduce((s, ln) => s + rowsOf(ln) * cs0 + LT + LB, 0);
  if (hNeed(cs) > avH) cs = Math.min(cs, (avH - lines.length * (LT + LB)) / lines.reduce((s, ln) => s + rowsOf(ln), 0));
  const nodes = [], pos = {};
  let y = (o.top || 20) + Math.max(0, (avH - hNeed(cs)) / 2) + LT;
  const dec = cs < 37 ? 1 : 2;
  for (const ln of lines) {
    const R = rowsOf(ln), w = ln.reduce((s, it) => s + (it.op != null ? OPW : it.data[0].length * cs), 0);
    let x = (L.W - w) / 2;
    for (const it of ln) {
      if (it.op != null) {
        nodes.push({t: 'text', k: it.k, x: x + OPW / 2, y: y + R * cs / 2 + 7, s: it.op, cls: 't-big t-c', o: it.o});
        x += OPW; continue;
      }
      const yy = y + (R - it.data.length) * cs / 2;
      nodes.push(Object.assign({t: 'mat', x, y: yy, cs, num: true, dec, vmax: VMX, shape: ''}, it));
      pos[it.k] = {x, y: yy, w: it.data[0].length * cs, h: it.data.length * cs};
      x += it.data[0].length * cs;
    }
    y += R * cs + LT + LB;
  }
  return {nodes, cs, pos};
}
const svgL = s => s.replace(/<sup>(.*?)<\/sup>/g, '^{$1}').replace(/<sub>(.*?)<\/sub>/g, '_{$1}');
const M = (k, data, kind, label, extra) => { const l = svgL(label); return Object.assign({k, data, kind, label: l, name: l.replace(/[_{}^]/g, '')}, extra || {}); };
const OP = (k, s, o) => ({k, op: s, o});

/* ---------- steps ---------- */
const steps = [
{title: 'softmax 注意力：KV cache 一列列变长', dur: 5200, hold: 2400,
 body: '<p>softmax 注意力的归一化把所有 <span class="q">q</span>·<span class="k">k</span> 绑在一起，解码第 t 步时必须拿新的 q 和<b>全部</b>历史 k、v 计算，所以 K、V 都得存下来。</p><p>下图每来一个 token，<span class="k">K</span> 和 <span class="v">V</span> cache 各多一列：要存的数随长度线性增长，每步的计算和读显存也是 O(t)。浅色的 4×4 矩阵是后面要讲的线性注意力：不管来多少 token，只存一个 4×4 的状态 S。</p>',
 f: 'cache = 2 · t · d <span class="n">个数 / 头</span>',
 shapes: [['K<sup>T</sup>, V<sup>T</sup> cache', '[4, t]，t = 1 … 8'], ['线性注意力的 S', '[4, 4]，固定']],
 code: '<span class="c"># softmax：每个 token 都要进 cache</span>\nk_cache = torch.cat([k_cache, k_t], dim=-2)\nv_cache = torch.cat([v_cache, v_t], dim=-2)\n<span class="c"># 线性注意力：只更新一个固定大小的状态</span>\nS = S + k_t[:, None] * v_t[None, :]',
 draw(L, t) {
  const n = t >= 1 ? 8 : Math.max(1, Math.ceil(t * 8 - 1e-9));
  const KT = Array.from({length: DK}, (_, i) => Array.from({length: 8}, (_, j) => j < 3 ? KL[j][i] : [KA, KB, KN, QL, QN][j - 3][i]));
  const VT = Array.from({length: DK}, (_, i) => Array.from({length: 8}, (_, j) => j < 3 ? VL[j][i] : [V1, VM, V2, VN, V1][j - 3][i]));
  const cl = Array.from({length: 8}, (_, j) => `t_{${j + 1}}`);
  const vis = (i, j) => j < n;
  const kM = M('Kc', KT, 'k', 'K cache（转置）', {cl, vis}), vM = M('Vc', VT, 'v', 'V cache（转置）', {vis});
  const sM = M('S', S3, 's', '线性注意力：S（4×4）', {o: 0.55});
  const lines = L.nar ? [[kM], [vM], [sM]] : [[kM, OP('g1', ''), sM], [vM]];
  const e = eqn(L, lines, {csMax: L.nar ? 38 : 46, extraW: L.nar ? 0 : 40});
  return {nodes: e.nodes, ro: `已生成 <b>${n}</b> 个 token：K、V cache 共存 2 × 4 × ${n} = <b>${8 * n}</b> 个数；线性注意力的状态始终是 <b>16</b> 个数。`};
 }},
{title: '线性注意力：写入 = 加一个外积', dur: 3600, hold: 2600,
 body: '<p>去掉 softmax 后，o<sub>t</sub> = Σ<sub>i≤t</sub>(q<sub>t</sub>·k<sub>i</sub>) v<sub>i</sub> = (Σ k<sub>i</sub>v<sub>i</sub><sup>T</sup>)<sup>T</sup> q<sub>t</sub>。括号里的和可以一步步累加，这就是一个 RNN。</p><p>每来一个 token，把<span class="k">列向量 k</span> 乘<span class="v">行向量 v<sup>T</sup></span>，得到 4×4 的外积，加到状态 <span class="s">S</span> 上。图里是第 3 个 token 的写入：S 已经存了前两个 token。</p>',
 f: 'S<sub>t</sub> = S<sub>t−1</sub> + k<sub>t</sub> v<sub>t</sub><sup>T</sup>',
 shapes: [['k_t', '[4, 1]（L2 归一化）'], ['v_t<sup>T</sup>', '[1, 4]'], ['S', '[d_k, d_v] = [4, 4]']],
 code: 'S = S + k[:, :, t, :, None] * v[:, :, t, None, :]   <span class="c"># 外积</span>',
 draw(L, t) {
  const e1 = seg(t, 0, .45), e2 = seg(t, .5, 1);
  const kM = M('k', col(KL[2]), 'k', 'k_{3}'), vM = M('v', row(VL[2]), 'v', 'v_{3}');
  const oM = M('kv', OUT3, 's', '外积', {reveal: Math.floor(e1 * 16.99)});
  const sPrev = M('Sp', S2, 's', 'S_{2}'), sNew = M('S', S3, 's', 'S_{3}', {reveal: Math.floor(e2 * 16.99)});
  const lines = L.nar ? [[kM, OP('x1', '×'), vM, OP('e1', '='), oM], [sPrev, OP('p1', '+'), M('kv2', OUT3, 's', '外积', {o: e2 > 0 ? 1 : 0.3})], [OP('e2', '='), sNew]]
    : [[kM, OP('x1', '×'), vM, OP('e1', '='), oM], [sPrev, OP('p1', '+'), M('kv2', OUT3, 's', '外积', {o: e2 > 0 ? 1 : 0.3}), OP('e2', '='), sNew]];
  const ex = eqn(L, lines);
  const i = Math.min(3, Math.floor(e1 * 4)), j = Math.min(3, Math.floor((e1 * 16) % 4));
  return {nodes: ex.nodes, ro: e2 <= 0 ? `外积第 ${i + 1} 行第 ${j + 1} 列 = k[${i + 1}] × v[${j + 1}] = ${F(KL[2][i])} × ${F(VL[2][j])} = <b>${F(OUT3[i][j])}</b>` : `S<sub>3</sub> = S<sub>2</sub> + k<sub>3</sub>v<sub>3</sub><sup>T</sup>：状态还是 4×4，大小不随 token 数变化。`};
 }},
{title: '读出：o = S<sup>T</sup>q', dur: 2400, hold: 2600,
 body: '<p>读出时用 query 去「查」这张键→值关联表：o = S<sup>T</sup>q，写成行向量就是 q<sup>T</sup>S。</p><p>展开看：q<sup>T</sup>S = Σ<sub>i</sub>(q·k<sub>i</sub>) v<sub>i</sub><sup>T</sup>，和不带 softmax 的注意力加权求和完全一样，只是先把 k、v 压进了 S。每步计算 O(d<sub>k</sub>d<sub>v</sub>)，和序列长度无关。</p>',
 f: 'o<sub>t</sub> = S<sub>t</sub><sup>T</sup> q<sub>t</sub> = Σ<sub>i≤t</sub> (q<sub>t</sub><sup>T</sup>k<sub>i</sub>) v<sub>i</sub>',
 shapes: [['q', '[1, 4]'], ['S', '[4, 4]'], ['o<sup>T</sup>', '[1, 4]']],
 code: 'o_t = torch.einsum("bhk,bhkv->bhv", q[:, :, t], S)   <span class="c"># S^T q</span>',
 draw(L, t) {
  const rev = t >= 1 ? 4 : Math.floor(seg(t, .2, 1) * 4.99), j = Math.min(3, rev);
  const qM = M('q', row(QL), 'q', 'q'), sM = M('S', S3, 's', 'S_{3}', {boxes: [t < 1 && t > .2 ? {r: 0, c: j, h: 4, w: 1, a: true} : null]});
  const oM = M('o', row(OL), 'o', '读出 o', {reveal: rev});
  const lines = L.nar ? [[qM, OP('x1', '·'), sM], [OP('e1', '='), oM]] : [[qM, OP('x1', '·'), sM, OP('e1', '='), oM]];
  const ex = eqn(L, lines);
  const S = S3, jj = Math.min(3, j);
  return {nodes: ex.nodes, ro: `o[${jj + 1}] = q · S 的第 ${jj + 1} 列 = ${QL.map((q, i) => `${F(q)}×${F(S[i][jj])}`).join(' + ')} = <b>${F(OL[jj])}</b>`};
 }},
{title: '同一个 key 写两次：值被混在一起', dur: 2600, hold: 3000,
 body: '<p>线性注意力只会<b>加</b>。同一个 <span class="k">k<sub>a</sub></span> 先存 v<sub>1</sub>，中间写一个别的 k<sub>b</sub>，再存 v<sub>2</sub>。用 k<sub>a</sub> 查询，得到的不是新值 v<sub>2</sub>，而是 v<sub>1</sub> + v<sub>2</sub> 再加上 k<sub>b</sub> 带来的串扰。</p><p>这就是纯累加的两个问题：<b>无法覆写</b>，以及 key 不正交时的<b>互相干扰</b>。状态只有 d<sub>k</sub> 个方向，写得越多越乱。</p>',
 f: 'k<sub>a</sub><sup>T</sup>S = v<sub>1</sub><sup>T</sup> + (k<sub>a</sub>·k<sub>b</sub>) v<sub>m</sub><sup>T</sup> + v<sub>2</sub><sup>T</sup>',
 shapes: [['S', 'k_a v₁<sup>T</sup> + k_b v_m<sup>T</sup> + k_a v₂<sup>T</sup>'], ['k_a·k_b', F(KA.reduce((s, x, i) => s + x * KB[i], 0), 3)]],
 code: '<span class="c"># 教程 5.4 节：用 k 查询</span>\nS_lin[0, 0].T @ k1   <span class="c"># ≈ v1 + v2</span>',
 draw(L, t) {
  const e = seg(t, .3, 1);
  const kM = M('ka', row(KA), 'k', 'k_{a}'), sM = M('S', SLIN, 's', 'S（写了 3 次）');
  const rM = M('o', row(RLIN), 'o', '读出', {reveal: Math.floor(e * 4.99)});
  const v1 = M('v1', row(V1), 'v', '旧值 v_{1}', {o: .9}), v2 = M('v2', row(V2), 'v', '新值 v_{2}', {o: .9});
  const lines = L.nar ? [[kM, OP('x1', '·'), sM], [OP('e1', '='), rM], [v1], [v2]] : [[kM, OP('x1', '·'), sM, OP('e1', '='), rM], [v1, OP('g', ''), v2]];
  const ex = eqn(L, lines);
  return {nodes: ex.nodes, ro: `读出 ${vec(RLIN)}，而 v<sub>1</sub> + v<sub>2</sub> = ${vec(vadd(V1, V2))}：<b>不是</b>新值 v<sub>2</sub> = ${vec(V2)}。`};
 }},
{title: 'Delta rule ①：先读出旧值（预测）', dur: 2400, hold: 2800,
 body: '<p>DeltaNet 换一种写法：写入前<b>先用 k 读一下</b>状态里现在存的是什么，得到预测 <span class="o">v<sub>old</sub> = S<sup>T</sup>k</span>。</p><p>这里的状态 S 已经用 delta rule 写过 (k<sub>a</sub>, v<sub>1</sub>) 和 (k<sub>b</sub>, v<sub>m</sub>)，β = 1。因为 k<sub>a</sub>、k<sub>b</sub> 不正交，v<sub>old</sub> 不完全等于 v<sub>1</sub>，但很接近。</p><p>把 S 当成一个线性回归的权重，v<sub>old</sub> 就是它对 k<sub>a</sub> 的「预测」。</p>',
 f: 'v<sub>old</sub><sub>t</sub> = S<sub>t−1</sub><sup>T</sup> k<sub>t</sub>',
 shapes: [['k_a<sup>T</sup>', '[1, 4]'], ['S_{t-1}', '[4, 4]'], ['v<sub>old</sub><sup>T</sup>', '[1, 4]']],
 code: 'v_old = torch.einsum("bhk,bhkv->bhv", kt, S)   <span class="c"># 1) 读旧值 S^T k</span>',
 draw(L, t) {
  const e = seg(t, .2, 1);
  const kM = M('ka', row(KA), 'k', 'k_{a}'), sM = M('S', SD, 's', 'S_{t-1}');
  const rM = M('vold', row(VOLD), 'o', '预测 v_{old}', {reveal: Math.floor(e * 4.99)});
  const v1 = M('v1', row(V1), 'v', '之前存的 v_{1}', {o: .9});
  const lines = L.nar ? [[kM, OP('x1', '·'), sM], [OP('e1', '='), rM], [v1]] : [[kM, OP('x1', '·'), sM, OP('e1', '='), rM], [v1]];
  return {nodes: eqn(L, lines).nodes, ro: `v<sub>old</sub> = ${vec(VOLD)}，之前存的 v<sub>1</sub> = ${vec(V1)}（差别来自 k<sub>b</sub> 的写入）。`};
 }},
{title: 'Delta rule ②：误差 = 新值 − 预测', dur: 2000, hold: 2600,
 body: '<p>我们想让 k<sub>a</sub> 以后读出新值 <span class="v">v<sub>2</sub></span>。现在读出的是 v<sub>old</sub>，差了多少就补多少：误差 e = v<sub>2</sub> − v<sub>old</sub>。</p><p>这正是损失 ½‖S<sup>T</sup>k − v‖² 对 S 的梯度里那一项：∇<sub>S</sub> = k (S<sup>T</sup>k − v)<sup>T</sup> = −k e<sup>T</sup>。</p>',
 f: 'e<sub>t</sub> = v<sub>t</sub> − S<sub>t−1</sub><sup>T</sup>k<sub>t</sub>',
 shapes: [['v₂<sup>T</sup>, v<sub>old</sub><sup>T</sup>, e<sup>T</sup>', '[1, 4]']],
 code: 'err = vt - v_old',
 draw(L, t) {
  const e = seg(t, .2, 1);
  const a = M('v2', row(V2), 'v', '新值 v_{2}'), b = M('vold', row(VOLD), 'o', '预测 v_{old}');
  const c = M('err', row(ERR), 'v', '误差 e', {reveal: Math.floor(e * 4.99)});
  const lines = L.nar ? [[a], [OP('m1', '−'), b], [OP('e1', '='), c]] : [[a, OP('m1', '−'), b, OP('e1', '='), c]];
  return {nodes: eqn(L, lines, {csMax: L.nar ? 44 : 50}).nodes, ro: `e = ${vec(V2)} − ${vec(VOLD)} = <b>${vec(ERR)}</b>`};
 }},
{title: 'Delta rule ③：按 β 写回误差的外积', dur: 3600, hold: 2600,
 body: '<p>把误差沿 k<sub>a</sub> 方向写回：S ← S + β k e<sup>T</sup>。这是学习率为 β 的一步 SGD，等价于 S ← (I − βkk<sup>T</sup>) S + βkv<sup>T</sup>：先擦掉 k 方向上的旧内容，再写新的。</p><p>这里 β = 1、‖k‖ = 1，I − kk<sup>T</sup> 是投影矩阵，k 方向被<b>精确</b>擦掉，和 k 正交的方向一点不动。训练时 β = sigmoid(W<sub>β</sub>x) ∈ (0, 1)，每头一个。</p>',
 f: 'S<sub>t</sub> = S<sub>t−1</sub> + β<sub>t</sub> k<sub>t</sub> e<sub>t</sub><sup>T</sup> = (I − β<sub>t</sub>k<sub>t</sub>k<sub>t</sub><sup>T</sup>)S<sub>t−1</sub> + β<sub>t</sub>k<sub>t</sub>v<sub>t</sub><sup>T</sup>',
 shapes: [['β', '1（演示），一般 ∈ (0, 1)'], ['k e<sup>T</sup>', '[4, 4]']],
 code: 'S = S + kt[..., None] * (bt * (vt - v_old))[..., None, :]   <span class="c"># 去旧 + 写新</span>',
 draw(L, t) {
  const e1 = seg(t, 0, .45), e2 = seg(t, .5, 1);
  const kM = M('k', col(KA), 'k', 'β k_{a}'), eM = M('err', row(ERR), 'v', 'e'), oM = M('kv', DOUT, 's', '误差外积（β = 1）', {reveal: Math.floor(e1 * 16.99)});
  const sP = M('S', SD, 's', 'S_{t-1}'), sN = M('Snew', SNEW, 's', 'S_{t}', {reveal: Math.floor(e2 * 16.99)});
  const kv2 = M('kv2', DOUT, 's', '误差外积（β = 1）', {o: e2 > 0 ? 1 : .3});
  const lines = L.nar ? [[kM, OP('x1', '×'), eM, OP('e1', '='), oM], [sP, OP('p1', '+'), kv2], [OP('e2', '='), sN]]
    : [[kM, OP('x1', '×'), eM, OP('e1', '='), oM], [sP, OP('p1', '+'), kv2, OP('e2', '='), sN]];
  return {nodes: eqn(L, lines).nodes, ro: e2 <= 0 ? `外积 β k<sub>a</sub>e<sup>T</sup>：第 i 行 = k<sub>a</sub>[i] × e，β = 1。` : `更新后的 S<sub>t</sub>：只在 k<sub>a</sub> 方向上被修改了。`};
 }},
{title: '再读一次：得到新值', dur: 2400, hold: 3000,
 body: '<p>用 k<sub>a</sub> 再查询一次更新后的状态：读出<b>恰好是 v<sub>2</sub></b>。旧值 v<sub>1</sub> 被替换掉了，而不是像线性注意力那样被加在一起。</p><p>原因：k<sub>a</sub><sup>T</sup>(S + k<sub>a</sub>e<sup>T</sup>) = v<sub>old</sub><sup>T</sup> + ‖k<sub>a</sub>‖²e<sup>T</sup> = v<sub>old</sub><sup>T</sup> + (v<sub>2</sub> − v<sub>old</sub>)<sup>T</sup> = v<sub>2</sub><sup>T</sup>。这就是 DeltaNet 在联想回忆任务上远强于线性注意力的原因。</p>',
 f: 'k<sub>a</sub><sup>T</sup>S<sub>t</sub> = v<sub>2</sub><sup>T</sup> <span class="n">（β = 1，‖k‖ = 1）</span>',
 shapes: [['k_a<sup>T</sup> S_t', '[1, 4]']],
 code: '<span class="c"># 教程 5.4 节：用 k 查询，delta rule → 只剩 v2</span>\nS_del[0, 0].T @ k1',
 draw(L, t) {
  const e = seg(t, .2, 1);
  const kM = M('ka', row(KA), 'k', 'k_{a}'), sM = M('Snew', SNEW, 's', 'S_{t}');
  const rM = M('o', row(RNEW), 'o', '读出', {reveal: Math.floor(e * 4.99)});
  const v2 = M('v2', row(V2), 'v', '新值 v_{2}', {o: .9}), lin = M('rl', row(RLIN), 'o', '对照：线性注意力的读出', {o: .55});
  const lines = L.nar ? [[kM, OP('x1', '·'), sM], [OP('e1', '='), rM], [v2], [lin]] : [[kM, OP('x1', '·'), sM, OP('e1', '='), rM], [v2, OP('g', ''), lin]];
  return {nodes: eqn(L, lines).nodes, ro: `delta rule 读出 ${vec(RNEW)} = v<sub>2</sub> = ${vec(V2)} ✓；线性注意力读出 ${vec(RLIN)} ✗`};
 }},
{title: 'Gated DeltaNet：整张 S 乘一个标量 α', dur: 3000, hold: 2600,
 body: '<p>delta rule 只能沿当前 k 的方向擦写，清不掉和 k 无关的旧内容。Gated DeltaNet 在每步先把整个状态乘一个<b>每头一个的标量</b> α<sub>t</sub> ∈ [0, 1]：α → 0 时一步清空，α → 1 时退回 DeltaNet。</p><p>下图 α = 0.6：所有 16 个格子<b>一起</b>按同一比例变淡。GDN 论文的话：门控负责快速清除，delta rule 负责精准改写。</p>',
 f: 'S<sub>t</sub> = α<sub>t</sub>(I − β<sub>t</sub>k<sub>t</sub>k<sub>t</sub><sup>T</sup>)S<sub>t−1</sub> + β<sub>t</sub>k<sub>t</sub>v<sub>t</sub><sup>T</sup>',
 shapes: [['α_t', '标量，每头一个'], ['S', '[4, 4]']],
 code: '<span class="c"># GDN：d_k 个通道用同一个 log 衰减</span>\ng = log_alpha[..., None].expand(B, H, T, dk)\nS = g[:, :, t].exp()[..., None] * S',
 draw(L, t) {
  const e = ease(seg(t, .15, .85)), a = lerp(1, AG, e);
  const aM = M('al', [[a]], 'x', 'α', {vmax: 1}), sM = M('Snew', scaleM(SNEW, a), 's', 'α · S', {vmax: VMX});
  const lines = [[aM, OP('x1', '×'), sM]];
  return {nodes: eqn(L, lines, {csMax: L.nar ? 52 : 62}).nodes, ro: `α = <b>${a.toFixed(2)}</b>：每个格子都乘 ${a.toFixed(2)}，例如 S[1,1] = ${F(SNEW[0][0])} → ${F(SNEW[0][0] * a)}。`};
 }},
{title: 'KDA：Diag(α) 让每一行衰减得不一样', dur: 3000, hold: 3000,
 body: '<p>KDA 把标量 α 换成一个 <b>d<sub>k</sub> 维向量</b>：Diag(α<sub>t</sub>)S 的效果是<b>第 i 行乘 α<sub>t</sub>[i]</b>。状态的每一行对应一个 key 通道，于是每个通道有自己的遗忘速度。</p><p>下图 α = [0.95, 0.40, 0.80, 0.15]：第 1 行几乎不变（长期记忆），第 4 行很快消失（短期记忆）。标量门控只能让所有记忆以同一个速度遗忘。</p>',
 f: 'Diag(α<sub>t</sub>) S<sub>t−1</sub>, &nbsp; α<sub>t</sub> ∈ [0, 1]<sup>d<sub>k</sub></sup>',
 shapes: [['α_t', '[d_k] = [4]，逐通道'], ['Diag(α) S', '第 i 行 × α[i]']],
 code: 'S = g[:, :, t].exp()[..., None] * S   <span class="c"># 1) 衰减：第 i 行乘 α_t[i]</span>',
 draw(L, t) {
  const e = ease(seg(t, .15, .85)), a = AK.map(x => lerp(1, x, e));
  const aM = M('al', col(a), 'x', 'α', {vmax: 1}), sM = M('Snew', rowScale(SNEW, a), 's', 'Diag(α) S', {vmax: VMX, rl: L.nar ? null : ['通道 1', '通道 2', '通道 3', '通道 4'].map(() => '')});
  const lines = [[aM, OP('x1', '⊙'), sM]];
  return {nodes: eqn(L, lines, {csMax: L.nar ? 52 : 62}).nodes, ro: `每行的衰减：${a.map((x, i) => `第 ${i + 1} 行 × ${x.toFixed(2)}`).join('，')}`};
 }},
{title: '完整一步 KDA：衰减 → 去旧 → 写新 → 读出', dur: 8000, hold: 3200,
 body: '<p>把前面几步按 KDA 的顺序拼起来（Kimi Linear 论文式 1）：</p><p>① <b>衰减</b>：S ← Diag(α)S；② <b>读旧值</b>：v<sub>old</sub> = S<sup>T</sup>k（在衰减之后读）；③ <b>去旧写新</b>：S ← S + βk(v − v<sub>old</sub>)<sup>T</sup>；④ <b>读出</b>：o = S<sup>T</sup>q。</p><p>这里 β = 0.7、α = [0.90, 0.50, 0.97, 0.30]，新 token 的 q、k、v 是另外随机生成的。α 全相同时就是 GDN，α ≡ 1 时就是 DeltaNet。</p>',
 f: 'S<sub>t</sub> = (I − β<sub>t</sub>k<sub>t</sub>k<sub>t</sub><sup>T</sup>) Diag(α<sub>t</sub>) S<sub>t−1</sub> + β<sub>t</sub>k<sub>t</sub>v<sub>t</sub><sup>T</sup>, &nbsp; o<sub>t</sub> = S<sub>t</sub><sup>T</sup>q<sub>t</sub>',
 shapes: [['α_t', '[4]'], ['β_t', '0.7'], ['q, k, v', '[4]']],
 code: 'S = g[:, :, t].exp()[..., None] * S                          <span class="c"># ① 衰减</span>\nv_old = torch.einsum("bhk,bhkv->bhv", kt, S)                 <span class="c"># ② 读旧值</span>\nS = S + kt[..., None] * (bt * (vt - v_old))[..., None, :]    <span class="c"># ③ 去旧 + 写新</span>\no_t = torch.einsum("bhk,bhkv->bhv", q[:, :, t], S)           <span class="c"># ④ 读出</span>',
 draw(L, t) {
  const ph = t >= 1 ? 4 : Math.floor(t * 4), u = t >= 1 ? 1 : t * 4 - ph;
  let S = SNEW, lab = 'S_{t-1}';
  if (ph === 0) { S = lerpM(SNEW, F1, ease(seg(u, .2, .9))); lab = '① Diag(α) S'; }
  else if (ph === 1) { S = F1; lab = 'Diag(α) S'; }
  else if (ph === 2) { S = lerpM(F1, F2, ease(seg(u, .2, .9))); lab = '③ 去旧写新后'; }
  else { S = F2; lab = 'S_{t}'; }
  const aM = M('al', col(AN), 'x', 'α', {vmax: 1, o: ph === 0 ? 1 : .45});
  const kc = M('kc', col(KN), 'k', 'k', {o: ph === 1 || ph === 2 ? 1 : .35});
  const sM = M('Snew', S, 's', lab);
  const vh = M('vold', row(FOLD), 'o', '② 预测 v_{old}', {o: ph >= 1 ? 1 : .15, reveal: ph >= 1 ? 4 : 0});
  const vv = M('vn', row(VN), 'v', 'v', {o: ph >= 1 ? 1 : .35});
  const oo = M('o', row(FO), 'o', '④ 读出 o', {o: ph >= 3 ? 1 : .15, reveal: ph >= 3 ? Math.floor(seg(u, .1, .9) * 4.99) + (t >= 1 ? 4 : 0) : 0});
  const qq = M('qn', row(QN), 'q', 'q', {o: ph >= 3 ? 1 : .35});
  const lines = L.nar ? [[aM, OP('x1', '⊙'), sM, OP('g1', ''), kc], [vv, OP('g2', ''), vh], [qq, OP('g3', ''), oo]]
    : [[aM, OP('x1', '⊙'), sM, OP('g1', ''), kc], [vv, OP('g2', ''), vh], [qq, OP('g3', ''), oo]];
  const ro = ['① 衰减：第 i 行乘 α[i] = ' + vec(AN), `② 读旧值 v<sub>old</sub> = ${vec(FOLD)}；误差 v − v<sub>old</sub> = ${vec(FERR)}`, `③ 写入 β k (v − v<sub>old</sub>)<sup>T</sup>，β = ${BN}`, `④ 读出 o = <b>${vec(FO)}</b>`][Math.min(3, ph)];
  return {nodes: eqn(L, lines, {csMax: L.nar ? 34 : 44}).nodes, ro};
 }},
{title: 'Kimi Linear：20 层 KDA + 7 层全局 MLA', dur: 2600, hold: 3200,
 body: '<p>固定大小的状态容量有限，长上下文里的精确检索还是要靠全局注意力。Kimi Linear 按 <b>3 层 KDA : 1 层 MLA</b> 逐层交错（论文第 4 节）。HF config：27 层，全注意力在第 4、8、12、16、20、24、27 层，其余 20 层是 KDA。</p><p>27 层里 7 层 MLA，比例是 20:7，<b>严格说不是精确的 3:1</b>（第 27 层也是 MLA）。MLA 层用 NoPE（不加位置编码），位置信息交给 KDA；FFN 是 MoE（256 专家选 8 + 1 共享）。</p>',
 f: 'KDA : MLA = 20 : 7 <span class="n">（≈ 3 : 1）</span>',
 shapes: [['KDA 层', '32 头 × d_k = d_v = 128'], ['MLA 层', 'kv_lora_rank 512 + rope 64，NoPE']],
 code: '<span class="c"># config.json → linear_attn_config</span>\n"full_attn_layers": [4, 8, 12, 16, 20, 24, 27],\n"kda_layers": [1, 2, 3, 5, …, 25, 26],   <span class="c"># 20 层</span>\n"num_heads": 32, "head_dim": 128, "short_conv_kernel_size": 4,\n"mla_use_nope": true',
 draw(L, t) {
  const nodes = [], perRow = L.nar ? 9 : 27, rows = Math.ceil(NL / perRow);
  const gap = L.nar ? 5 : 4, bw = Math.min(L.nar ? 34 : 30, (L.W - 2 * L.padX - (perRow - 1) * gap) / perRow), bh = L.nar ? 56 : 120;
  const x0 = (L.W - (perRow * bw + (perRow - 1) * gap)) / 2, y0 = L.nar ? 70 : Math.max(60, (L.H - bh - 140) / 2);
  const shown = t >= 1 ? NL : Math.floor(seg(t, 0, .85) * NL + 1e-9);
  for (let l = 1; l <= NL; l++) {
    const r = Math.floor((l - 1) / perRow), c = (l - 1) % perRow, mla = FULL.includes(l);
    const x = x0 + c * (bw + gap), y = y0 + r * (bh + 44);
    nodes.push({t: 'box', k: 'ly' + l, x, y, w: bw, h: bh, rx: 5, label: mla ? 'M' : 'K', lcls: 't-mid', fill: mla ? 'k' : 'v', tint: mla ? .55 : .25, stroke: mla ? 'k' : 'v', sw: 1.2, o: l <= shown ? 1 : .12});
    nodes.push({t: 'text', k: 'ln' + l, x: x + bw / 2, y: y + bh + 18, s: String(l), cls: 't-sm t-c', o: l <= shown ? 1 : .2});
  }
  const yb = y0 + rows * (bh + 44) + 16;
  nodes.push({t: 'box', k: 'lgK', x: L.W / 2 - (L.nar ? 175 : 230), y: yb, w: L.nar ? 168 : 220, h: 40, label: 'K：KDA（固定状态）', lcls: 't-sm', fill: 'v', tint: .25, stroke: 'v', sw: 1.2});
  nodes.push({t: 'box', k: 'lgM', x: L.W / 2 + (L.nar ? 7 : 10), y: yb, w: L.nar ? 168 : 220, h: 40, label: 'M：MLA（随 T 增长）', lcls: 't-sm', fill: 'k', tint: .55, stroke: 'k', sw: 1.2});
  const nK = Array.from({length: shown}, (_, i) => i + 1).filter(l => !FULL.includes(l)).length;
  return {nodes, ro: `已显示 ${shown} 层：KDA <b>${nK}</b> 层，MLA <b>${shown - nK}</b> 层。`};
 }},
{title: '缓存量：KDA 固定，MLA 随长度增长', dur: 9000, hold: 3600,
 body: '<p>每层 KDA 的缓存是固定的：32 个头的状态 32×128×128 = 524,288 个数，加上 3 个短卷积缓存 3×4096×3 = 36,864 个数。每层 MLA 每个 token 缓存 512 + 64 = 576 个数（压缩 latent + RoPE 部分）。</p><p>T 越长，KDA 的固定项越可以忽略，混合架构的缓存趋于全 MLA 的 7/27，减少约 <b>74%</b>；论文摘要报告「KV cache 最多减少 75%」（按 3:1 计）。短上下文时固定项不小：一层 KDA 的状态约等于一层 MLA 存 974 个 token。</p>',
 f: '缓存 = 7 · 576 · T + 20 · 561,152 <span class="n">vs</span> 27 · 576 · T',
 shapes: [['bf16', '2 字节 / 数，batch = 1'], ['T', '1K → 1M（对数刻度）']],
 code: 'full = n_layers * mla_tok * T * bytes_per\nhyb  = (n_mla * mla_tok * T + n_kda * kda_state) * bytes_per',
 draw(L, t) {
  const nodes = [], lg = lerp(10, 20, ease(t)), T0 = Math.round(Math.pow(2, lg));
  const cf = cacheFull(T0), ch = cacheHyb(T0), kdaPart = 20 * KDA_ST * 2, maxB = cacheFull(2 ** 20);
  const x0 = L.padX + (L.nar ? 0 : 40), bwMax = L.W - L.padX - x0 - (L.nar ? 0 : 120);
  const y0 = L.nar ? 120 : 120, bh = L.nar ? 34 : 40, gapY = L.nar ? 96 : 92;
  const sc = b => Math.max(2, bwMax * Math.sqrt(b / maxB));      /* 用平方根刻度，短上下文时也看得见 */
  nodes.push({t: 'text', k: 'tT', x: L.W / 2, y: y0 - 60, s: `上下文长度 T = ${T0.toLocaleString('en-US')} token`, cls: 't-ttl t-c'});
  const rowsDef = [['全 MLA（27 层）', cf, null], ['Kimi Linear（7 MLA + 20 KDA）', ch, kdaPart]];
  rowsDef.forEach(([nm, b, kp], i) => {
    const y = y0 + i * gapY;
    nodes.push({t: 'text', k: 'nm' + i, x: x0, y: y - 10, s: nm, cls: 't-sm'});
    const w = sc(b);
    if (kp == null) nodes.push({t: 'box', k: 'b' + i, x: x0, y, w, h: bh, rx: 4, label: '', fill: 'k', tint: .6, stroke: 'k', sw: 1});
    else {
      const wk = Math.min(w, sc(b) * (kp / b));
      nodes.push({t: 'box', k: 'b' + i, x: x0, y, w, h: bh, rx: 4, label: '', fill: 'k', tint: .6, stroke: 'k', sw: 1});
      nodes.push({t: 'box', k: 'bk' + i, x: x0, y, w: Math.max(2, wk), h: bh, rx: 4, label: '', fill: 'v', tint: .5, stroke: 'v', sw: 1});
    }
    nodes.push({t: 'text', k: 'vv' + i, x: L.nar ? L.W - L.padX : x0 + w + 8, y: L.nar ? y - 10 : y + bh / 2 + 5, s: fmtB(b), cls: L.nar ? 't-mid t-e' : 't-mid'});
  });
  const yl = y0 + 2 * gapY + 10;
  nodes.push({t: 'box', k: 'lgv', x: L.W / 2 - (L.nar ? 170 : 200), y: yl, w: 18, h: 18, rx: 3, label: '', fill: 'v', tint: .5, stroke: 'v', sw: 1});
  nodes.push({t: 'text', k: 'lgvt', x: L.W / 2 - (L.nar ? 146 : 176), y: yl + 14, s: 'KDA 固定状态', cls: 't-sm'});
  nodes.push({t: 'box', k: 'lgk', x: L.W / 2 + (L.nar ? 4 : 20), y: yl, w: 18, h: 18, rx: 3, label: '', fill: 'k', tint: .6, stroke: 'k', sw: 1});
  nodes.push({t: 'text', k: 'lgkt', x: L.W / 2 + (L.nar ? 28 : 44), y: yl + 14, s: 'MLA cache（∝ T）', cls: 't-sm'});
  nodes.push({t: 'text', k: 'red', x: L.W / 2, y: yl + 70, s: `减少 ${((1 - ch / cf) * 100).toFixed(1)}%`, cls: 't-ttl t-c', fill: 'accent'});
  nodes.push({t: 'text', k: 'nt', x: L.W / 2, y: yl + 98, s: '条长按平方根刻度画；极限 1 − 7/27 ≈ 74.1%', cls: 't-sm t-c'});
  return {nodes, ro: `T = ${T0.toLocaleString('en-US')}：全 MLA ${fmtB(cf)}，Kimi Linear ${fmtB(ch)}（其中 KDA 固定部分 ${fmtB(kdaPart)}），减少 <b>${((1 - ch / cf) * 100).toFixed(1)}%</b>。`};
 }}
];
VZ.player({steps, layout, state: {}});
