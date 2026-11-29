/* ---------- data: toy head (d = 8, base = 100) + real MiniMind RoPE tables ---------- */
const TK = ['猫', '追', '狗'];
const d = 8, half = 4, BASE = 100;
const TH = [0, 1, 2, 3].map(i => Math.pow(BASE, -2 * i / d));            // 1, 0.316, 0.1, 0.0316
const r = RNG(12);
const EM = randM(r, 3, d, 0.8), WQ = randM(r, d, d, 0.45), WK = randM(r, d, d, 0.45), WV = randM(r, d, d, 0.45);
const Qt = matmul(EM, WQ), Kt = matmul(EM, WK), Vt = matmul(EM, WV);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const softmax = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), z = e.reduce((p, c) => p + c, 0); return e.map(x => x / z); };
const rotHalf = x => x.slice(half).map(v => -v).concat(x.slice(0, half));
function rope(x, m) { /* exactly q*cos + rotate_half(q)*sin */
  const rh = rotHalf(x);
  return x.map((v, j) => v * Math.cos(m * TH[j % half]) + rh[j] * Math.sin(m * TH[j % half]));
}
/* two sentences, query = 狗 at position 2 */
const ORD = {A: [0, 1, 2], B: [1, 0, 2]};
function sent(key, useRope) {
  const o = ORD[key];
  const q = useRope ? rope(Qt[2], 2) : Qt[2];
  const s = o.map((tk, p) => dot(q, useRope ? rope(Kt[tk], p) : Kt[tk]) / Math.sqrt(d));
  const a = softmax(s);
  const out = Array(d).fill(0); o.forEach((tk, p) => Vt[tk].forEach((v, j) => { out[j] += a[p] * v; }));
  return {o, s, a, out};
}
const SENT = {A0: sent('A', false), B0: sent('B', false), A1: sent('A', true), B1: sent('B', true)};
/* real MiniMind numbers */
const MM = {dim: 96, base: 1e6};
const thMM = i => Math.pow(MM.base, -2 * i / MM.dim);
const DIALS = [0, 4, 8, 16, 24, 47];
const yarnScale = i => { const low = 8, high = 21; const ramp = Math.min(1, Math.max(0, (i - low) / (high - low))); return 1 - ramp + ramp / 16; };
const decay = (D, b) => { let s = 0; for (let i = 0; i < 48; i++) s += Math.cos(D * Math.pow(b, -i / 48)); return s / 48; };
const DEC_X = (() => { const out = []; let last = -1; for (let k = 0; k <= 320; k++) { const D = Math.round(Math.pow(32768, k / 320)); if (D !== last) out.push(D); last = D; } return out; })();
const DEC = {a: DEC_X.map(D => decay(D, 1e6)), b: DEC_X.map(D => decay(D, 1e4))};
/* cos table: rows m = 0..23, cols = dims 0,4,…,92 (24 of 96) */
const CROWS = 24, CCOLS = Array.from({length: 24}, (_, c) => c * 4);
const COS = Array.from({length: CROWS}, (_, m) => CCOLS.map(j => Math.cos(m * thMM(j % 48))));
const SIN = Array.from({length: CROWS}, (_, m) => CCOLS.map(j => Math.sin(m * thMM(j % 48))));

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(540, Math.min(620, W * 1.5))) : Math.round(Math.max(480, Math.min(560, W * 0.6)));
  return {W, H, nar, padX: nar ? 10 : 24};
}

/* ---------- geometry helpers ---------- */
const PI2 = Math.PI * 2;
const fx = v => (+v).toFixed(1);
const pt = (cx, cy, R, a) => [cx + R * Math.cos(a), cy - R * Math.sin(a)];
const circD = (cx, cy, R) => `M${fx(cx - R)} ${fx(cy)}a${fx(R)} ${fx(R)} 0 1 0 ${fx(2 * R)} 0a${fx(R)} ${fx(R)} 0 1 0 ${fx(-2 * R)} 0`;
const lineD = (x0, y0, x1, y1) => `M${fx(x0)} ${fx(y0)}L${fx(x1)} ${fx(y1)}`;
const rayD = (cx, cy, R, a) => { const [x, y] = pt(cx, cy, R, a); return lineD(cx, cy, x, y); };
function arcD(cx, cy, R, a0, a1) { /* counter-clockwise (maths sense) from a0 to a1 */
  let lo = Math.min(a0, a1), hi = Math.max(a0, a1); if (hi - lo > PI2 - 1e-3) hi = lo + PI2 - 1e-3;
  const [x0, y0] = pt(cx, cy, R, lo), [x1, y1] = pt(cx, cy, R, hi);
  return `M${fx(x0)} ${fx(y0)}A${fx(R)} ${fx(R)} 0 ${hi - lo > Math.PI ? 1 : 0} 0 ${fx(x1)} ${fx(y1)}`;
}
const dotN = (k, x, y, rr, col, o) => ({t: 'path', k, d: circD(x, y, rr), cls: 'pth', stroke: col, fillc: col, sw: 1, o: o == null ? 1 : o});
const pct = x => Math.round(x * 100) + '%';
const vec = a => '(' + a.map(x => F(x)).join(', ') + ')';
function fmtSmall(v) {
  if (v >= 0.1) return v.toFixed(v >= 1 ? 0 : 2).replace(/\.?0+$/, '') || '0';
  const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
  return (m.toFixed(1).replace(/\.0$/, '')) + 'e−' + (-e);
}
function turnsTxt(x) { return x === 0 ? '0' : x < 0.001 ? fmtSmall(x) : x < 0.01 ? x.toFixed(4) : x < 10 ? x.toFixed(2) : x.toFixed(1); }

/* ---------- step 1 / step 5: two sentences, query 狗 ---------- */
function sentPanel(nodes, pre, x, y, w, key, useRope, t) {
  const S = SENT[key + (useRope ? 1 : 0)], toks = S.o.map(i => TK[i]);
  const cw = Math.min(80, w / 3 - 18), ch = 48, arcH = 66, yC = y + 34 + arcH;
  nodes.push({t: 'text', k: pre + 'ttl', x: x + w / 2, y: y + 16, s: (key === 'A' ? '句子 A：' : '句子 B：') + toks.join(' '), cls: 't-ttl t-c'});
  const cx = p => x + w * (p + .5) / 3;
  const e = seg(t, .1, .7);
  toks.forEach((tk, p) => {
    nodes.push({t: 'box', k: pre + 'c' + p, x: cx(p) - cw / 2, y: yC, w: cw, h: ch, label: tk, lcls: 't-ttl', sub: useRope ? 'm = ' + p : '',
      fill: p === 2 ? 'q' : 'k', tint: p === 2 ? .22 : .1, stroke: p === 2 ? 'q' : null});
    nodes.push({t: 'text', k: pre + 'w' + p, x: cx(p), y: yC + ch + 22, s: pct(S.a[p]), cls: 't-mid t-c', fill: 's', o: e});
  });
  [0, 1].forEach(p => {
    const h = p === 0 ? arcH - 4 : arcH * 0.56, x0 = cx(2) - 8, x1 = cx(p) + (p === 0 ? 0 : 6), yt = yC - 3;
    nodes.push({t: 'path', k: pre + 'arc' + p, d: `M${fx(x0)} ${yt}C${fx(x0)} ${fx(yt - h * 1.3)},${fx(x1)} ${fx(yt - h * 1.3)},${fx(x1)} ${yt - 4}`,
      cls: 'pth', stroke: 's', sw: 1.5 + 9 * S.a[p], o: e * (.35 + .65 * S.a[p])});
    nodes.push(dotN(pre + 'ad' + p, x1, yt - 4, 4.5, 's', e));
  });
  const cs = Math.min(40, (w - 16) / 8), ox = x + (w - 8 * cs) / 2, oy = yC + ch + 40;
  nodes.push({t: 'mat', k: pre + 'o', x: ox, y: oy, data: [S.out], cs, kind: 'o', name: 'o', label: '「狗」的输出 o', shape: '', lpos: 'bottom', vis: () => t > .55});
  return S;
}
function twoSent(L, t, useRope) {
  const nodes = [], ph = 262;
  let SA, SB;
  if (L.nar) {
    const w = L.W - 2 * L.padX, y0 = Math.max(6, (L.H - 2 * ph - 16) / 2);
    SA = sentPanel(nodes, 'A', L.padX, y0, w, 'A', useRope, t);
    SB = sentPanel(nodes, 'B', L.padX, y0 + ph + 16, w, 'B', useRope, t);
  } else {
    const w = (L.W - 2 * L.padX - 40) / 2, y0 = (L.H - ph) / 2 - 12;
    SA = sentPanel(nodes, 'A', L.padX, y0, w, 'A', useRope, t);
    SB = sentPanel(nodes, 'B', L.padX + w + 40, y0, w, 'B', useRope, t);
    nodes.push({t: 'path', k: 'mid', d: lineD(L.W / 2, y0 + 10, L.W / 2, y0 + ph), cls: 'pth', stroke: 'line', sw: 1.5});
    nodes.push({t: 'text', k: 'verdict', x: L.W / 2, y: y0 + ph + 44, s: useRope ? '位置不同 → 分数不同 → 输出不同' : '两句话里「狗」的输出一模一样', cls: 't-mid t-c', fill: useRope ? 'accent' : 's', o: seg(t, .6, 1)});
  }
  return {SA, SB, nodes};
}
const wtxt = (S) => S.o.map((tk, p) => `${TK[tk]} ${pct(S.a[p])}`).join('，');

/* ---------- steps ---------- */
const steps = [
{title: '注意力本身分不清词序', dur: 1800, hold: 2600,
 body: '<p>先做个实验：同样三个词，摆成「猫 追 狗」和「追 猫 狗」，看最后一个词<b>「狗」</b>的注意力。</p><p><span class="s">打分</span> s = q<sub>狗</sub>·k<sub>j</sub> 只取决于两个词各自的向量，和它们站在哪里无关。所以两句话里「狗」给「猫」「追」的权重<b>一模一样</b>，只是顺序换了；输出又是加权<b>求和</b>，求和不在乎顺序，于是输出 o 完全相同。</p><p>这叫注意力的<b>置换不变性</b>：不额外告诉它位置，模型就分不清谁追谁。（因果掩码会泄露一点点顺序，但远远不够。）</p>',
 f: 's<sub>j</sub> = q<sub>狗</sub> · k<sub>j</sub> / √d <span class="n">与位置无关</span>',
 shapes: [['q, k, v', '每个 [8]（玩具 head_dim = 8）'], ['o', '[8]']],
 code: '<span class="c"># 没有位置编码时，打分只看向量本身</span>\nscores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)',
 draw(L, t) {
  const {SA, SB, nodes} = twoSent(L, t, false);
  return {nodes, ro: `A 中「狗」的权重：${wtxt(SA)}；B 中：${wtxt(SB)}。同一个词拿到同样的权重 → o 的第 0 维都是 <b>${F(SA.out[0])}</b>、${F(SB.out[0])}。`};
 }},
{title: '想法：按位置把向量转一个角度', dur: 6000, hold: 2400,
 body: '<p>RoPE 的做法很干脆：在 q、k 进入打分之前，把位置 <b>m</b> 上的向量<b>旋转 m·θ 角</b>。位置 0 不转，位置 1 转 θ，位置 2 转 2θ……</p><p>先只看两个维度组成的一对数 (x, y)，它就是平面上的一支箭头。动画里位置 m 从 0 走到 6，箭头每走一个位置就逆时针多转 θ = 1 弧度（约 57°）。</p><p>旋转<b>只改方向、不改长度</b>，所以向量的「内容」还在，位置信息藏进了方向里。</p>',
 f: 'x′ = x cos mθ − y sin mθ, &nbsp; y′ = x sin mθ + y cos mθ',
 shapes: [['(x, y)', '一对维度，这里取 (q<sub>0</sub>, q<sub>4</sub>)'], ['θ', '这一对的转速（弧度 / 位置）']],
 code: '<span class="c"># 二维旋转矩阵 R(mθ) 乘在 (x, y) 上</span>\n[[cos mθ, −sin mθ],\n [sin mθ,  cos mθ]] @ [x, y]',
 draw(L, t) {
  const nodes = [], th = 1, mc = 6 * t, v0 = [Qt[2][0], Qt[2][4]], ph0 = Math.atan2(v0[1], v0[0]);
  let cx, cy, R, tx, ty, tc;
  if (L.nar) { R = Math.min(118, L.W / 2 - 70); cx = L.W / 2; cy = Math.max(46, (L.H - 2 * R - 160) / 2 + 10) + R; tx = L.W / 2; ty = cy + R + 62; tc = ' t-c'; }
  else { R = Math.min(170, L.H / 2 - 64); cx = L.W * 0.3; cy = L.H / 2; tx = L.W * 0.56; ty = L.H / 2 - 50; tc = ''; }
  nodes.push({t: 'path', k: 'ax1', d: lineD(cx - R - 10, cy, cx + R + 10, cy), cls: 'pth', stroke: 'line', sw: 1});
  nodes.push({t: 'path', k: 'ax2', d: lineD(cx, cy - R - 10, cx, cy + R + 10), cls: 'pth', stroke: 'line', sw: 1});
  nodes.push({t: 'path', k: 'circ', d: circD(cx, cy, R), cls: 'pth', stroke: 'ink2', sw: 1.2, o: .55});
  for (let m = 0; m <= 6; m++) {
    const a = ph0 + m * th, on = mc >= m - 1e-6, [px, py] = pt(cx, cy, R, a), [lx, ly] = pt(cx, cy, R + 24, a);
    nodes.push(dotN('dot' + m, px, py, 4.5, 'q', on ? (m === Math.round(mc) ? 1 : .45) : 0));
    nodes.push({t: 'text', k: 'dl' + m, x: lx, y: ly + 5, s: 'm=' + m, cls: 't-sm t-c', o: on ? 1 : 0});
  }
  nodes.push({t: 'path', k: 'sweep', d: arcD(cx, cy, R * 0.3, ph0, ph0 + mc * th), cls: 'pth', stroke: 'accent', sw: 2.5, o: mc > .05 ? 1 : 0});
  nodes.push({t: 'path', k: 'v0', d: rayD(cx, cy, R * 0.84, ph0), cls: 'pth', stroke: 'ink2', sw: 2, dash: true, o: .6});
  nodes.push({t: 'path', k: 'vm', d: rayD(cx, cy, R * 0.84, ph0 + mc * th), cls: 'pth', stroke: 'q', sw: 3.5, mk: 'q'});
  nodes.push(dotN('ctr', cx, cy, 3.5, 'ink'));
  nodes.push({t: 'text', k: 'f1', x: tx, y: ty, s: 'x′ = x·cos mθ − y·sin mθ', cls: 't-big sm' + tc});
  nodes.push({t: 'text', k: 'f2', x: tx, y: ty + 32, s: 'y′ = x·sin mθ + y·cos mθ', cls: 't-big sm' + tc});
  nodes.push({t: 'text', k: 'f3', x: tx, y: ty + 64, s: '这一对：θ = 1 弧度 / 位置', cls: 't-sm' + tc});
  nodes.push({t: 'text', k: 'f4', x: tx, y: ty + 86, s: '虚线 = 位置 0 的原始方向', cls: 't-sm' + tc});
  const m = Math.round(mc), a = m * th, rv = [v0[0] * Math.cos(a) - v0[1] * Math.sin(a), v0[0] * Math.sin(a) + v0[1] * Math.cos(a)];
  return {nodes, ro: `位置 m = <b>${m}</b>：转角 mθ = ${a.toFixed(2)} 弧度（${Math.round(a * 180 / Math.PI)}°）；(q<sub>0</sub>, q<sub>4</sub>) = ${vec(v0)} → <b>${vec(rv)}</b>，长度始终 ${F(Math.hypot(...v0))}`};
 }},
{title: '多对维度，转速从快到慢', dur: 7000, hold: 2600,
 body: '<p>head_dim = 96 的向量被拆成 <b>48 对</b>，每对有自己的转速：θ<sub>i</sub> = base<sup>−2i/d</sup>。MiniMind 的 base（rope_theta）是 <b>1e6</b>。</p><p>第 0 对每个位置转 1 弧度，6 个位置就一圈，像秒针；第 47 对每个位置只转 1.3×10<sup>−6</sup> 弧度，要 470 万个位置才转一圈，像时针。快的维度分辨「隔壁还是隔两个」，慢的维度分辨「近处还是几千个 token 以外」。</p><p>点上方的位置可以直接跳过去看。下面 6 个表盘是真实 MiniMind 的第 0、4、8、16、24、47 对。</p>',
 f: 'θ<sub>i</sub> = 10<sup>6</sup> <sup>· (−2i / 96)</sup>, &nbsp; i = 0 … 47',
 shapes: [['freqs', '[48]，θ<sub>0</sub> = 1 … θ<sub>47</sub> ≈ 1.3e−6']],
 code: 'freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))\n<span class="c"># dim = head_dim = 96, rope_base = rope_theta = 1e6</span>',
 draw(L, t, st) {
  const nodes = [], picks = [0, 1, 10, 100, 1000, 2047], mc = st.m3 != null ? st.m3 : 64 * t;
  const pw = L.W - 2 * L.padX, cw = Math.min(72, (pw - 5 * 8) / 6), gx = Math.min(14, (pw - 6 * cw) / 5), cx0 = (L.W - 6 * cw - 5 * gx) / 2;
  picks.forEach((m, k) => nodes.push({t: 'box', k: 'pk' + k, x: cx0 + k * (cw + gx), y: 8, w: cw, h: 36, rx: 18, label: String(m), lcls: 't-mid',
    fill: 'accent', tint: st.m3 === m ? .85 : .08, tc: st.m3 === m ? 'lt' : null, stroke: st.m3 === m ? 'accent' : null, click: () => { st.m3 = m; P.render(); }}));
  nodes.push({t: 'text', k: 'mt', x: L.W / 2, y: 76, s: '位置 m = ' + Math.round(mc), cls: 't-ttl t-c'});
  const colW = pw / 3, rowH = (L.H - 96) / 2, R = Math.min(72, colW / 2 - 12, (rowH - 78) / 2);
  DIALS.forEach((i, k) => {
    const c = k % 3, rw = Math.floor(k / 3), cx = L.padX + colW * (c + .5), cy = 96 + rw * rowH + Math.max(6, (rowH - 2 * R - 62) / 2) + R;
    const th = thMM(i), a = mc * th;
    nodes.push({t: 'path', k: 'dc' + k, d: circD(cx, cy, R), cls: 'pth', stroke: 'ink2', sw: 1.2, o: .5});
    nodes.push({t: 'path', k: 'dt' + k, d: lineD(cx + R - 6, cy, cx + R + 6, cy), cls: 'pth', stroke: 'ink2', sw: 2});
    nodes.push({t: 'path', k: 'da' + k, d: rayD(cx, cy, R * 0.82, a), cls: 'pth', stroke: 'q', sw: 3, mk: 'q'});
    nodes.push(dotN('dd' + k, cx, cy, 3, 'ink'));
    nodes.push({t: 'text', k: 'di' + k, x: cx, y: cy + R + 22, s: 'i = ' + i, cls: 't-mid t-c'});
    nodes.push({t: 'text', k: 'dh' + k, x: cx, y: cy + R + 41, s: 'θ = ' + fmtSmall(th), cls: 't-sm t-c'});
    nodes.push({t: 'text', k: 'dn' + k, x: cx, y: cy + R + 59, s: '转了 ' + turnsTxt(a / PI2) + ' 圈', cls: 't-sm t-c'});
  });
  const m = Math.round(mc);
  return {nodes, ro: `位置 ${m}：第 0 对转了 ${(m / PI2).toFixed(1)} 圈；第 8 对周期 ≈ 63 个位置；第 16 对周期 ≈ 628；第 47 对周期 ≈ 470 万。<b>每对维度就是一根转速不同的指针</b>，合起来像一个多指针的时钟，位置 m 被编码成所有指针的角度组合。`};
 }},
{title: '关键性质：分数只看相对距离', dur: 6000, hold: 2600,
 body: '<p>把 <span class="q">q</span> 放在位置 m、<span class="k">k</span> 放在位置 n，各自旋转。点积等于两支箭头长度相乘再乘夹角的余弦。</p><p>动画里 m 和 n <b>一起往后挪</b>（3→1、4→2、5→3……）：两支箭头都在转，但<b>夹角不变</b>，所以点积不变。分数只取决于距离 m − n。</p><p>推导只有一行：旋转矩阵满足 R<sub>m</sub><sup>T</sup>R<sub>n</sub> = R<sub>n−m</sub>。RoPE 用「绝对位置的旋转」实现了「相对位置的打分」，这是面试最常问的一点。</p>',
 f: '(R<sub>m</sub> q)<sup>T</sup>(R<sub>n</sub> k) = q<sup>T</sup> R<sub>n−m</sub> k',
 shapes: [['q, k', '一对维度的二维向量（示意，θ = 0.5）']],
 code: '<span class="c"># 同一个 apply_rotary_pos_emb，q 和 k 用各自位置的 cos / sin</span>\nq_embed = (q * cos) + (rotate_half(q) * sin)\nk_embed = (k * cos) + (rotate_half(k) * sin)',
 draw(L, t) {
  const nodes = [], th = 0.5, sc = 4 * t, q0 = [0.8, 0.6], k0 = [0.74, 0.67];
  const aq0 = Math.atan2(q0[1], q0[0]), ak0 = Math.atan2(k0[1], k0[0]);
  const dotAt = (m, n) => Math.cos((aq0 + m * th) - (ak0 + n * th));
  let cx, cy, R, lx, ly, tc;
  if (L.nar) { R = Math.min(104, L.W / 2 - 60); cx = L.W / 2; cy = Math.max(30, (L.H - 2 * R - 230) / 2) + R; lx = L.W / 2; ly = cy + R + 50; tc = ' t-c'; }
  else { R = Math.min(165, L.H / 2 - 60); cx = L.W * 0.28; cy = L.H / 2; lx = L.W * 0.54; ly = L.H / 2 - 110; tc = ''; }
  const m = 3 + sc, n = 1 + sc, aq = aq0 + m * th, ak = ak0 + n * th;
  nodes.push({t: 'path', k: 'circ', d: circD(cx, cy, R), cls: 'pth', stroke: 'ink2', sw: 1.2, o: .5});
  nodes.push({t: 'path', k: 'ang', d: arcD(cx, cy, R * 0.32, ak, aq), cls: 'pth', stroke: 's', sw: 3});
  nodes.push({t: 'path', k: 'vq', d: rayD(cx, cy, R * 0.84, aq), cls: 'pth', stroke: 'q', sw: 3.5, mk: 'q'});
  nodes.push({t: 'path', k: 'vk', d: rayD(cx, cy, R * 0.84, ak), cls: 'pth', stroke: 'k', sw: 3.5, mk: 'k'});
  nodes.push(dotN('ctr', cx, cy, 3.5, 'ink'));
  const [qx, qy] = pt(cx, cy, R + 20, aq), [kx, ky] = pt(cx, cy, R + 20, ak);
  nodes.push({t: 'text', k: 'lq', x: qx, y: qy + 6, s: 'q_{m}', cls: 't-big sm t-c', fill: 'q'});
  nodes.push({t: 'text', k: 'lk', x: kx, y: ky + 6, s: 'k_{n}', cls: 't-big sm t-c', fill: 'k'});
  const cur = Math.min(4, Math.floor(sc + 1e-6));
  for (let s = 0; s <= 4; s++) {
    nodes.push({t: 'text', k: 'row' + s, x: lx, y: ly + s * 26, s: `m = ${3 + s}, n = ${1 + s}  →  q·k = ${F(dotAt(3 + s, 1 + s))}`, cls: 't-mid' + tc, o: s <= cur ? (s === cur ? 1 : .55) : 0});
  }
  nodes.push({t: 'text', k: 'rowx', x: lx, y: ly + 5 * 26 + 10, s: `对照：m = 3, n = 0（距离 3）→ ${F(dotAt(3, 0))}`, cls: 't-sm' + tc, fill: 's', o: seg(t, .85, 1)});
  return {nodes, ro: `当前 m = ${m.toFixed(1)}，n = ${n.toFixed(1)}：两支箭头各转了 ${(m * th).toFixed(2)} 和 ${(n * th).toFixed(2)} 弧度，夹角始终是 ${((aq0 - ak0) + 2 * th).toFixed(2)} 弧度，所以 q·k 始终 = <b>${F(dotAt(3, 1))}</b>。`};
 }},
{title: '加上 RoPE 后，词序有了区别', dur: 1800, hold: 2600,
 body: '<p>回到第 1 步的两句话。现在每个词的 q、k 都按自己的位置 m 旋转后再打分。</p><p>在 A 里「猫」离「狗」2 个位置，在 B 里只差 1 个位置。距离变了，<span class="s">分数</span>就变了，权重和输出也跟着变：模型终于能分辨「猫追狗」和「追猫狗」。</p><p>注意整个过程<b>没有任何可学习参数</b>，也没有往 embedding 上加东西，只是旋转。</p>',
 f: 's<sub>j</sub> = (R<sub>2</sub> q<sub>狗</sub>) · (R<sub>j</sub> k<sub>j</sub>) / √d',
 shapes: [['位置', 'A：猫 0、追 1、狗 2；B：追 0、猫 1、狗 2']],
 code: 'cos, sin = position_embeddings\nxq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)',
 draw(L, t) {
  const {SA, SB, nodes} = twoSent(L, t, true);
  return {nodes, ro: `加 RoPE 后 A：${wtxt(SA)}；B：${wtxt(SB)}。o 的第 0 维：A = <b>${F(SA.out[0])}</b>，B = <b>${F(SB.out[0])}</b>，不再相同。`};
 }},
{title: '96 维怎么配对：rotate_half 的坑', dur: 2400, hold: 2600,
 body: '<p>高维向量的旋转，就是把维度两两配对，每对在自己的平面里转。问题是<b>怎么配对</b>。</p><p>MiniMind（以及 HuggingFace 的 LLaMA / Qwen 实现）用 <b>rotate_half</b> 排布：第 i 维和第 <b>i + d/2</b> 维是一对，前半是各对的 x，后半是各对的 y。RoFormer 论文和 Meta 原版 LLaMA（复数实现）则是<b>相邻两维</b>一对。</p><p>两种排布只差一个固定的维度置换，训练出来效果一样；但<b>权重和代码的排布必须一致</b>，否则加载别家权重会悄悄出错。这是经典面试坑。</p>',
 f: '第 i 对 = (x<sub>i</sub>, x<sub>i+d/2</sub>)，转速 θ<sub>i</sub> <span class="n">（i &lt; d/2）</span>',
 shapes: [['玩具', 'd = 8：(0,4) (1,5) (2,6) (3,7)'], ['MiniMind', 'd = 96：(0,48) (1,49) … (47,95)']],
 code: 'def rotate_half(x):\n    return torch.cat((-x[..., x.shape[-1] // 2:],\n                      x[..., : x.shape[-1] // 2]), dim=-1)',
 draw(L, t) {
  const nodes = [], cs = Math.min(50, (L.W - 2 * L.padX) / 8.3), ox = (L.W - 8 * cs) / 2;
  const blk = cs + 140, y0 = Math.max(10, (L.H - 2 * blk - 30) / 2);
  const rows = [{k: 'A', ttl: 'MiniMind / HF：前半 ↔ 后半', pair: i => [i, i + 4], th: j => j % 4, n: 4},
                {k: 'B', ttl: 'RoFormer 论文：相邻两维', pair: i => [2 * i, 2 * i + 1], th: j => j >> 1, n: 4}];
  rows.forEach((rw, b) => {
    const yb = y0 + b * (blk + 30), ym = yb + 100;
    nodes.push({t: 'text', k: 'tt' + rw.k, x: L.W / 2, y: yb + 16, s: rw.ttl, cls: 't-mid t-c'});
    nodes.push({t: 'mat', k: 'q' + rw.k, x: ox, y: ym, data: [Qt[2]], cs, kind: 'q', name: 'q', label: '', shape: '', cl: Array.from({length: 8}, (_, j) => String(j))});
    for (let i = 0; i < rw.n; i++) {
      const [a, c] = rw.pair(i), xa = ox + (a + .5) * cs, xc = ox + (c + .5) * cs, yt = ym - 26;
      const h = b === 0 ? 26 + 11 * i : 30, o = seg(t, i * .2, i * .2 + .3);
      nodes.push({t: 'path', k: `ar${rw.k}${i}`, d: `M${fx(xa)} ${yt}C${fx(xa)} ${fx(yt - h)},${fx(xc)} ${fx(yt - h)},${fx(xc)} ${yt}`, cls: 'pth', stroke: 'accent', sw: 2.2, o});
    }
    for (let j = 0; j < 8; j++) nodes.push({t: 'text', k: `th${rw.k}${j}`, x: ox + (j + .5) * cs, y: ym + cs + 22, s: `θ_{${rw.th(j)}}`, cls: 't-mid t-c', o: seg(t, .2, .6)});
  });
  return {nodes, ro: '同一个 q 向量（玩具 8 维），上下只是配对方式不同。上排第 0 维和第 4 维一起转 θ<sub>0</sub>，下排第 0 维和第 1 维一起转 θ<sub>0</sub>。从论文实现迁移到 HF 排布时，要对 W<sub>Q</sub>、W<sub>K</sub> 的输出维度做同一个置换。'};
 }},
{title: 'q·cos + rotate_half(q)·sin 逐格算', dur: 7000, hold: 2400,
 body: '<p>代码没有真的去乘 2×2 旋转矩阵，而是用两次逐元素乘法加一次加法完成所有对的旋转：</p><p>① <b>rotate_half</b>：前后两半交换，后半取负，得到 [−q<sub>4</sub>, −q<sub>5</sub>, −q<sub>6</sub>, −q<sub>7</sub>, q<sub>0</sub>, q<sub>1</sub>, q<sub>2</sub>, q<sub>3</sub>]。② 乘上 cos、sin 表里位置 m 的那一行。③ 相加。</p><p>看第 0 格：q<sub>0</sub>cos − q<sub>4</sub>sin；第 4 格：q<sub>4</sub>cos + q<sub>0</sub>sin，正好就是二维旋转公式。这里是「狗」在位置 m = 2 的 q（玩具 base = 100）。</p>',
 f: 'q_embed = q ⊙ cos[m] + rotate_half(q) ⊙ sin[m]',
 shapes: [['q, cos[m], sin[m]', '[8]（官方 [batch, seq, 8 头, 96]）'], ['cos 的前后半', '完全相同']],
 code: 'q_embed = ((q * cos.unsqueeze(unsqueeze_dim))\n           + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)',
 draw(L, t) {
  const nodes = [], m = 2, q = Qt[2], rh = rotHalf(q);
  const cosR = Array.from({length: 8}, (_, j) => Math.cos(m * TH[j % 4])), sinR = Array.from({length: 8}, (_, j) => Math.sin(m * TH[j % 4]));
  const out = rope(q, m);
  const cs = Math.min(46, (L.W - 2 * L.padX) / 8.4), pitch = cs + 46, ox = (L.W - 8 * cs) / 2, y0 = Math.max(36, (L.H - 5 * pitch) / 2 + 30);
  const e = ease(seg(t, 0, .32)), cO = seg(t, .32, .5), rev = t >= 1 ? 8 : Math.floor(seg(t, .5, 1) * 8.999);
  const j = Math.min(7, rev), on = t < 1 && t > .5;
  const bx = on ? [{r: 0, c: j, h: 1, w: 1}] : [null];
  const Y = k => y0 + k * pitch;
  nodes.push({t: 'mat', k: 'q', x: ox, y: Y(0), data: [q], cs, kind: 'q', name: 'q', label: 'q（「狗」，m = 2）', shape: '', boxes: bx});
  const srcI = jj => (jj + 4) % 8;
  nodes.push({t: 'mat', k: 'rh', x: ox, y: Y(1), data: [e > .5 ? rh : rh.map((_, jj) => q[srcI(jj)])], cs, kind: 'q', name: 'rotate_half(q)', label: 'rotate_half(q)', shape: '', live: true,
    pos: (i, jj) => [lerp(srcI(jj), jj, e), (jj < 4 ? -1 : 1) * 0.55 * Math.sin(Math.PI * e)], boxes: bx});
  nodes.push({t: 'mat', k: 'cos', x: ox, y: Y(2), data: [cosR], cs, kind: 'x', name: 'cos', label: cO > .05 ? 'cos[m = 2]' : '', shape: '', op: () => cO, boxes: bx, vmax: 1});
  nodes.push({t: 'mat', k: 'sin', x: ox, y: Y(3), data: [sinR], cs, kind: 'x', name: 'sin', label: cO > .05 ? 'sin[m = 2]' : '', shape: '', op: () => cO, boxes: bx, vmax: 1});
  nodes.push({t: 'mat', k: 'qe', x: ox, y: Y(4), data: [out], cs, kind: 'q', name: 'q_embed', label: 'q_embed', shape: '', reveal: rev, boxes: [on ? {r: 0, c: j, h: 1, w: 1, a: true} : null]});
  let ro;
  if (t <= .5) ro = '先把 q 复制一份，前后两半交换位置，后半（交换到前面的那 4 个）取负号。';
  else if (t < 1) ro = `q_embed[${j}] = q[${j}]·cos + rotate_half(q)[${j}]·sin = ${F(q[j])}×${F(cosR[j])} + ${F(rh[j])}×${F(sinR[j])} = <b>${F(out[j])}</b>`;
  else ro = `第 0 对：(${F(q[0])}, ${F(q[4])}) → (<b>${F(out[0])}</b>, <b>${F(out[4])}</b>)，即转了 2θ<sub>0</sub> = 2 弧度；第 3 对 θ<sub>3</sub> ≈ 0.03，几乎没动：(${F(q[3])}, ${F(q[7])}) → (${F(out[3])}, ${F(out[7])})。`;
  return {nodes, ro};
 }},
{title: 'cos / sin 表：一次算好 32768 行', dur: 3600, hold: 2600,
 body: '<p>每个位置每一维的 cos、sin 在建模型时就算好，存成 buffer：<b>freqs_cos / freqs_sin，形状 [32768, 96]</b>（max_position_embeddings × head_dim）。persistent=False，不进 checkpoint。</p><p>看图（真实 MiniMind 数值，前 24 个位置、每 4 维取 1 列）：左边的快维度沿位置剧烈振荡，右边的慢维度几乎恒为 cos = 1。<b>后 48 维是前 48 维的复制</b>，因为 rotate_half 排布下每对的 x、y 用同一个角。</p><p>前向时按 start_pos 切片：整句预填充取 [0 : seq_len]，带 KV cache 逐字生成时只取新 token 那一行。</p>',
 f: 'freqs_cos[m, j] = cos(m · θ<sub>j mod 48</sub>)',
 shapes: [['freqs_cos / sin', '[32768, 96]，float32 各 12 MB'], ['切片后', '[seq_len, 96] → unsqueeze → 广播到每个头']],
 code: 'freqs = torch.outer(t, freqs).float()          <span class="c"># [end, 48]</span>\nfreqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)\nfreqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)\n<span class="c"># MiniMindModel.forward：</span>\nposition_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length],\n                       self.freqs_sin[start_pos:start_pos + seq_length])',
 draw(L, t) {
  const nodes = [], two = !L.nar, RLm = 46, gapT = 30;
  const cs = two ? Math.min(16, (L.W - 2 * L.padX - 2 * RLm - gapT) / 48, (L.H - 150) / CROWS) : Math.min(15, (L.W - 2 * L.padX - RLm) / 24, (L.H - 170) / CROWS);
  const tw = RLm + (two ? 48 * cs + gapT + RLm : 24 * cs), ox = (L.W - tw) / 2 + RLm, oy = 78;
  const band = t < .5 ? {r: 0, h: 5} : {r: 5, h: 1};
  const tabs = two ? [['cos', COS, ox], ['sin', SIN, ox + 24 * cs + gapT + RLm]] : [['cos', COS, ox]];
  tabs.forEach(([nm, D, x]) => {
    nodes.push({t: 'mat', k: 'T' + nm, x, y: oy, data: D, cs, kind: 'x', name: 'freqs_' + nm, label: '', shape: '', vmax: 1,
      boxes: [{r: band.r, c: 0, h: band.h, w: 24, a: true}]});
    nodes.push({t: 'text', k: 'h1' + nm, x: x + 6 * cs, y: oy - 12, s: '前 48 维', cls: 't-sm t-c'});
    nodes.push({t: 'text', k: 'h2' + nm, x: x + 18 * cs, y: oy - 12, s: '后 48 维（复制）', cls: 't-sm t-c'});
    nodes.push({t: 'path', k: 'sep' + nm, d: lineD(x + 12 * cs, oy - 6, x + 12 * cs, oy + CROWS * cs + 6), cls: 'pth', stroke: 'ink', sw: 2});
    nodes.push({t: 'text', k: 'nm' + nm, x: x + 12 * cs, y: oy - 40, s: `freqs_${nm}  [32768, 96]`, cls: 't-mid t-c'});
    [0, 8, 16].forEach(m => nodes.push({t: 'text', k: `ml${nm}${m}`, x: x - 8, y: oy + (m + .5) * cs + 5, s: 'm=' + m, cls: 't-sm t-e'}));
    nodes.push({t: 'text', k: 'fd' + nm, x: x + 2 * cs, y: oy + CROWS * cs + 22, s: '快', cls: 't-sm t-c'});
    nodes.push({t: 'text', k: 'sd' + nm, x: x + 10 * cs, y: oy + CROWS * cs + 22, s: '慢', cls: 't-sm t-c'});
  });
  nodes.push({t: 'text', k: 'slice', x: L.W / 2, y: oy + CROWS * cs + 52, s: t < .5 ? '预填充 5 个 token：freqs_cos[0 : 5]' : '有 KV cache，生成第 6 个：freqs_cos[5 : 6]', cls: 't-mid t-c', fill: 'accent'});
  return {nodes, ro: `freqs_cos[3, 0] = cos(3 × 1) = <b>${F(Math.cos(3))}</b>；freqs_cos[3, 48] 与之相同；freqs_cos[3, 92] = cos(3 × θ<sub>44</sub>) = ${Math.cos(3 * thMM(44)).toFixed(4)}。整张表只依赖 m 和维度，与 token 内容无关。`};
 }},
{title: 'RoPE 在 Attention 里的位置', dur: 3000, hold: 2600,
 body: '<p>MiniMind 的顺序是：q_proj / k_proj / v_proj → 拆头 → <b>QK-Norm</b>（对每个头的 q、k 做 RMSNorm）→ <b>RoPE</b> → 打分。</p><p><b>只转 q 和 k，不转 v。</b>位置只应该影响「谁看谁」（分数），不应该改动被搬运的内容（value）。</p><p>RoPE 放在 QK-Norm <b>之后</b>：旋转不改长度，归一化的效果原样保留。另外 k 是<b>转完再存进 KV cache</b> 的，所以历史 k 以后再也不用重新旋转，新 token 只需用 start_pos 取自己那一行 cos / sin。</p>',
 f: '‖R<sub>m</sub> q‖ = ‖q‖',
 shapes: [['xq', '[batch, seq, 8, 96]'], ['xk', '[batch, seq, 4, 96]'], ['cos, sin', '[seq, 96] → unsqueeze(1) → [seq, 1, 96]']],
 code: 'xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)\n<span class="c"># ……view 成多头</span>\nxq, xk = self.q_norm(xq), self.k_norm(xk)\ncos, sin = position_embeddings\nxq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)\nif past_key_value is not None:\n    xk = torch.cat([past_key_value[0], xk], dim=1)\n    xv = torch.cat([past_key_value[1], xv], dim=1)',
 draw(L, t) {
  const nodes = [], pw = L.W - 2 * L.padX, g = L.nar ? 12 : 28, cw = Math.min(170, (pw - 2 * g) / 3);
  const tw = 3 * cw + 2 * g, ox = (L.W - tw) / 2, bh = 42, rp = L.nar ? 66 : 64, y0 = Math.max(12, (L.H - 7 * rp) / 2 + 10);
  const X = c => ox + c * (cw + g), Y = r => y0 + r * rp;
  const A = r => seg(t, r * .12, r * .12 + .2);
  const box = (k, r, c0, c1, label, fill, tint, extra) => nodes.push(Object.assign({t: 'box', k, x: X(c0), y: Y(r), w: X(c1) + cw - X(c0), h: bh, rx: 9, label, lcls: 't-sm', fill, tint, stroke: fill, o: A(r)}, extra || {}));
  const ar = (k, c, r0, r1) => nodes.push({t: 'path', k, d: lineD(X(c) + cw / 2, Y(r0) + bh + 2, X(c) + cw / 2, Y(r1) - 4), cls: 'arr', mk: 'ink2', o: A(r1)});
  box('x', 0, 0, 2, 'x：RMSNorm 之后的 hidden', 'x', .08);
  ['q', 'k', 'v'].forEach((nm, c) => {
    box('p' + nm, 1, c, c, nm + '_proj', nm, .1); ar('a0' + nm, c, 0, 1);
    if (nm !== 'v') { box('n' + nm, 2, c, c, nm + '_norm', nm, .1); ar('a1' + nm, c, 1, 2); box('r' + nm, 3, c, c, `RoPE(${nm}, ${nm === 'q' ? 'm' : 'n'})`, 'accent', .22, {sw: 2.5}); ar('a2' + nm, c, 2, 3); }
    else { box('n' + nm, 2, c, c, '无 norm', 'line', .0, {dash: true, tc: 'ink2'}); box('r' + nm, 3, c, c, '不旋转', 'line', .0, {dash: true, tc: 'ink2'}); ar('a1v', c, 1, 2); ar('a2v', c, 2, 3); }
  });
  box('cache', 4, 1, 2, 'KV cache（k 存旋转后的）', 'k', .08); ar('a3k', 1, 3, 4); ar('a3v', 2, 3, 4);
  box('sc', 5, 0, 1, 'scores = q·k^{T} / √96', 's', .12); ar('a4q', 0, 3, 5); ar('a4k', 1, 4, 5);
  box('av', 6, 0, 2, 'softmax(scores) · v → o_proj', 'o', .12); ar('a5', 0, 5, 6); ar('a5v', 2, 4, 6);
  const q = Qt[2], qr = rope(q, 2), nrm = a => Math.sqrt(dot(a, a));
  return {nodes, ro: `玩具验证：‖q<sub>狗</sub>‖ = ${F(nrm(q), 3)}，转到位置 2 后 ‖R<sub>2</sub>q‖ = <b>${F(nrm(qr), 3)}</b>，长度不变。`};
 }},
{title: '远程衰减：越远的词分数越低', dur: 4000, hold: 2800,
 body: '<p>令 q = k = 全 1 向量，看相距 Δ 个位置时的分数（除以 Δ = 0 时的值）。48 对维度各转各的角度，Δ 一大，各对的 cos 就开始互相抵消：曲线一边震荡一边<b>往下走</b>。</p><p>这给了模型一个「近处更重要」的先验。<b>base 越大，所有指针转得越慢，衰减越慢</b>：MiniMind 的 1e6（蓝线）在几千个位置外仍有明显分数；LLaMA-1 的 1e4（灰线）衰减快得多。长上下文模型普遍调大 rope_theta 就是这个原因。</p><p>横轴是对数刻度。</p>',
 f: 'score(Δ) = (1/48) Σ<sub>i</sub> cos(Δ · θ<sub>i</sub>)',
 shapes: [['q = k', '全 1，[96]'], ['Δ', '1 … 32768（对数轴）']],
 code: '<span class="c"># 第 1 章 1.2 节「实验：远程衰减」</span>\nscore = (R(0) @ q) · (R(Δ) @ k)   <span class="c"># q = k = 1</span>',
 draw(L, t) {
  const nodes = [], x0 = L.padX + (L.nar ? 36 : 48), x1 = L.W - L.padX - 10, yT = 70, yB = L.H - (L.nar ? 90 : 76);
  const ymin = -0.3, ymax = 1, X = D => x0 + (x1 - x0) * Math.log(D) / Math.log(32768), Yv = v => yB - (yB - yT) * (v - ymin) / (ymax - ymin);
  [-0.25, 0, 0.5, 1].forEach(v => {
    nodes.push({t: 'path', k: 'gy' + v, d: lineD(x0, Yv(v), x1, Yv(v)), cls: 'pth', stroke: 'line', sw: v === 0 ? 1.6 : 1});
    nodes.push({t: 'text', k: 'ty' + v, x: x0 - 8, y: Yv(v) + 5, s: v === -0.25 ? '−0.25' : String(v), cls: 't-sm t-e'});
  });
  const xt = L.nar ? [1, 10, 100, 1000, 32768] : [1, 10, 100, 1000, 10000, 32768];
  xt.forEach(D => {
    nodes.push({t: 'path', k: 'gx' + D, d: lineD(X(D), yB, X(D), yB + 6), cls: 'pth', stroke: 'ink2', sw: 1.2});
    nodes.push({t: 'text', k: 'tx' + D, x: X(D), y: yB + 24, s: D === 32768 ? '32768' : String(D), cls: 't-sm t-c'});
  });
  nodes.push({t: 'text', k: 'xl', x: (x0 + x1) / 2, y: yB + 50, s: '相对距离 Δ（对数刻度）', cls: 't-sm t-c'});
  nodes.push({t: 'path', k: 'g2k', d: lineD(X(2048), yT, X(2048), yB), cls: 'pth', stroke: 'ink2', sw: 1.2, dash: true, o: .7});
  nodes.push({t: 'text', k: 'g2kt', x: X(2048) - 6, y: yT + 16, s: '2048', cls: 't-sm t-e'});
  const nshow = Math.max(2, Math.round(DEC_X.length * ease(t)));
  const path = arr => DEC_X.slice(0, nshow).map((D, i) => (i ? 'L' : 'M') + fx(X(D)) + ' ' + fx(Yv(arr[i]))).join('');
  nodes.push({t: 'path', k: 'cb', d: path(DEC.b), cls: 'pth', stroke: 'ink2', sw: 1.6, o: .8});
  nodes.push({t: 'path', k: 'ca', d: path(DEC.a), cls: 'pth', stroke: 'q', sw: 2.2});
  const lgx = L.nar ? x0 : x0 + 10;
  nodes.push({t: 'path', k: 'lga', d: lineD(lgx, 24, lgx + 26, 24), cls: 'pth', stroke: 'q', sw: 3});
  nodes.push({t: 'text', k: 'lgat', x: lgx + 34, y: 29, s: 'base = 1e6（MiniMind）', cls: 't-sm'});
  nodes.push({t: 'path', k: 'lgb', d: lineD(lgx, 48, lgx + 26, 48), cls: 'pth', stroke: 'ink2', sw: 3});
  nodes.push({t: 'text', k: 'lgbt', x: lgx + 34, y: 53, s: 'base = 1e4（LLaMA-1）', cls: 't-sm'});
  const at = D => `${F(decay(D, 1e6))} / ${F(decay(D, 1e4))}`;
  return {nodes, ro: `（1e6 / 1e4）Δ = 1：${at(1)}；Δ = 64：${at(64)}；Δ = 1024：<b>${at(1024)}</b>；Δ = 16384：${at(16384)}。`};
 }},
{title: 'YaRN：把 2K 外推到 32K', dur: 3600, hold: 3200,
 body: '<p>如果训练只见过 2048 以内的位置，推理时直接用到 32K，慢维度会转到训练时<b>从没见过的角度</b>，注意力就乱了。YaRN 的思路是按维度区别对待：</p><p><span class="q">高频维度</span>（i ≤ 8，2048 内已经转了 30 圈以上）保持不变，负责局部顺序；<span class="k">低频维度</span>（i ≥ 21，2048 内一圈都没转完）的频率<b>除以 factor = 16</b>，等于把 32K 的位置压回训练见过的角度范围；中间 <span class="o">9 … 20</span> 用线性 ramp 过渡。</p><p>MiniMind 里由 inference_rope_scaling=True 打开（默认关闭），参数 factor 16、original 2048、beta_fast 32、beta_slow 1、attention_factor 1.0。</p>',
 f: 'θ′<sub>i</sub> = θ<sub>i</sub> · (1 − ramp<sub>i</sub> + ramp<sub>i</sub> / 16)',
 shapes: [['low, high', '8, 21（由 beta_fast = 32、beta_slow = 1 算出）'], ['缩放系数', '[48]：1 … 1/16']],
 code: 'inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))\nlow, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)\nramp = torch.clamp((torch.arange(dim // 2).float() - low) / max(high - low, 0.001), 0, 1)\nfreqs = freqs * (1 - ramp + ramp / factor)',
 draw(L, t) {
  const nodes = [], x0 = L.padX + (L.nar ? 34 : 44), x1 = L.W - L.padX - 6, yT = L.nar ? 96 : 90, yB = L.H - (L.nar ? 110 : 96);
  const bw = (x1 - x0) / 48, e = ease(t), Yv = v => yB - (yB - yT) * v;
  [1, 1 / 16].forEach((v, k) => {
    nodes.push({t: 'path', k: 'gy' + k, d: lineD(x0, Yv(v), x1, Yv(v)), cls: 'pth', stroke: 'line', sw: 1, dash: k === 1});
    nodes.push({t: 'text', k: 'ty' + k, x: x0 - 6, y: Yv(v) + 5, s: k ? '1/16' : '1', cls: 't-sm t-e'});
  });
  nodes.push({t: 'path', k: 'base', d: lineD(x0, yB, x1, yB), cls: 'pth', stroke: 'ink2', sw: 1.2});
  for (let i = 0; i < 48; i++) {
    const s = lerp(1, yarnScale(i), e), h = Math.max(2, (yB - yT) * s), col = i <= 8 ? 'q' : i < 21 ? 'o' : 'k';
    nodes.push({t: 'box', k: 'b' + i, x: x0 + i * bw + bw * .12, y: yB - h, w: bw * .76, h, rx: 2, fill: col, stroke: col, sw: .5, label: ''});
  }
  [[0, 8, 'q', L.nar ? '保持' : '高频：保持'], [9, 20, 'o', L.nar ? '过渡' : '线性过渡'], [21, 47, 'k', '低频：频率 ÷ 16']].forEach(([a, b, c, s], k) => {
    const xa = x0 + a * bw + 2, xb = x0 + (b + 1) * bw - 2, yy = yT - 30;
    nodes.push({t: 'path', k: 'br' + k, d: `M${fx(xa)} ${yy + 8}L${fx(xa)} ${yy}L${fx(xb)} ${yy}L${fx(xb)} ${yy + 8}`, cls: 'pth', stroke: c, sw: 2});
    nodes.push({t: 'text', k: 'bt' + k, x: (xa + xb) / 2, y: yy - 9, s, cls: 't-sm t-c', fill: c});
  });
  [0, 8, 21, 47].forEach(i => nodes.push({t: 'text', k: 'xi' + i, x: x0 + (i + .5) * bw, y: yB + 22, s: String(i), cls: 't-sm t-c'}));
  nodes.push({t: 'text', k: 'xl', x: (x0 + x1) / 2, y: yB + 48, s: '维度对 i（0 = 最快，47 = 最慢）', cls: 't-sm t-c'});
  nodes.push({t: 'text', k: 'yl', x: x0, y: yT - 62, s: '每对频率的缩放系数', cls: 't-mid'});
  return {nodes, ro: '周期 = 2π / θ<sub>i</sub>：i = 8 约 63 个位置（2048 内转 33 圈）；i = 21 约 2650 个位置（2048 内不到一圈）。i = 14 的缩放系数 = <b>0.567</b>（ramp = 6/13）。'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
