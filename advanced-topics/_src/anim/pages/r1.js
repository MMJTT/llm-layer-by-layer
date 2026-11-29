/* ---------- data: the real GRPO step printed in 04_DeepSeek-R1推理强化学习.ipynb §5.4 ---------- */
/* strong base (600 pretraining steps), question 00111001= (seed 10), G = 6, temperature 1 */
const PROMPT = '00111001', GT = '0', G = 6;
const THINK = ['', '', 'b 1 1 a b 0 0 a', '1 1 1 0 1 a 0 a', '', ''];      /* null-like '' = empty think */
const ANSW = ['0', null, '0', '0', '1', null];                             /* null = bare answer, no tags */
const BARE = [null, '0', null, null, null, '0'];
const STYLE = ['直接答', '裸答案', '带步骤', '带步骤', '直接答', '裸答案'];
const FMT = ANSW.map(a => a == null ? 0 : 1);
const ACC = ANSW.map(a => a === GT ? 1 : 0);
const RW = FMT.map((f, i) => f + ACC[i]);
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const stdP = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) * (v - m)))); };   /* unbiased=False */
const MU = mean(RW), SD = stdP(RW), ADV = RW.map(r => (r - MU) / (SD + 1e-4));
/* second inner update (lr 1e-3): per-response mean ratio, clipped tokens, k3 KL, log π(o) before / after */
const SRAT = [1.057, 0.637, 1.015, 1.016, 0.938, 0.637];
const NCLIP = [1, 1, 1, 0, 1, 1], NTOK = [6, 2, 21, 21, 6, 2];
const KLR = [0.0076, 0.6808, 0.0018, 0.0018, 0.0175, 0.6808];
const LPB = [-1.585, -2.082, -7.491, -5.929, -1.511, -2.082], LPA = [-1.129, -4.052, -6.985, -5.198, -2.533, -4.052];
/* token-level ratio of o3 before the 2nd update */
const TOK3 = ['<think>', 'b', '␣', '1', '␣', '1', '␣', 'a', '␣', 'b', '␣', '0', '␣', '0', '␣', 'a', '</think>', '<answer>', '0', '</answer>', '<eos>'];
const RAT3 = [1.004, 1.023, 1.0, 1.032, 1.0, 1.040, 1.0, 1.203, 1.0, 0.993, 1.0, 0.917, 1.0, 0.932, 1.0, 1.181, 0.999, 1.0, 1.0, 1.0, 1.0];
const EPS = 0.2;
/* §5.5 toy R1-Zero curves (5-step moving average, every 5th step) */
const CUR = {
  sa: [0.581, 0.772, 0.883, 0.895, 0.877, 0.9, 0.95, 0.931, 0.967, 0.97, 0.953, 0.972, 0.967, 0.964, 0.961, 0.931, 0.956, 0.977, 0.956, 0.961],
  sl: [8.56, 13.29, 16.44, 17.08, 17.04, 16.38, 16.88, 17.07, 16.42, 16.79, 16.57, 16.43, 17.2, 16.5, 16.69, 16.97, 17.23, 17.05, 16.73, 17.03],
  wa: [0.445, 0.481, 0.533, 0.55, 0.555, 0.575, 0.65, 0.637, 0.502, 0.688, 0.672, 0.709, 0.681, 0.731, 0.719, 0.703, 0.731, 0.772, 0.783, 0.689],
  wl: [7.08, 7.54, 8.37, 9.31, 10.51, 11.34, 13.24, 14.93, 14.53, 15.38, 15.96, 15.45, 16.29, 16.07, 16.1, 16.34, 16.43, 16.48, 16.25, 16.84]
};
/* DeepSeek-R1 v1 table 5: AIME 2024 pass@1 */
const DIST = [['Qwen-1.5B', 28.9], ['Qwen-7B', 55.5], ['Llama-8B', 50.4], ['Qwen-14B', 69.7], ['Qwen-32B', 72.6], ['Llama-70B', 70.0]];
const P1 = (v, d = 2) => (v > 0 ? '+' : '') + F(v, d);
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(560, Math.min(640, W * 1.55))) : Math.round(Math.max(480, Math.min(580, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- small builders (same style as llm-animations/grpo.js) ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arrowD = (k, d, c, o) => ({t: 'path', k, d, cls: 'pth', stroke: c || 'ink2', sw: 2, mk: c || 'ink2', o});
const curveD = (f, a, b, X, Y, n = 140) => { let d = ''; for (let i = 0; i <= n; i++) { const v = a + (b - a) * i / n; d += (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(f(v)).toFixed(1); } return d; };
const polyD = (xs, ys) => xs.map((x, i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + ys[i].toFixed(1)).join('');
function plot(k, bx, xr, yr, o = {}) {
  const X = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const ya = o.xAxisAt != null ? o.xAxisAt : yr[0];
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${Y(ya)}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${Y(yr[0])}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${Y(ya)}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, X(v), Y(ya) + 20, o.xf ? o.xf(v) : F(v, 1), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 5, o.yf ? o.yf(v) : F(v, 1), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, Y(ya) - 10, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 4, o.yn, 't-sm'));
  return {X, Y, n};
}
/* response card geometry: one row per output o_i */
function cards(L) {
  const nar = L.nar, ch = nar ? 44 : 46, gy = nar ? 7 : 9;
  const listH = G * ch + (G - 1) * gy;
  const rw = nar ? 64 : 104;                                  /* reward chip width */
  const lx = nar ? L.pad + 30 : Math.round(L.W * 0.5 - 40);
  const cw = nar ? L.W - 2 * L.pad - rw - 8 - 30 : Math.min(330, L.W - lx - rw - 8 - L.pad);
  const ly = nar ? 92 : Math.round((L.H - listH) / 2) + 6;
  return {ch, gy, cw, lx, ly, rw, rx: lx + cw + 8, row: i => ly + i * (ch + gy)};
}
function cardText(i) {
  if (ANSW[i] == null) return {label: BARE[i], sub: '（没有标签）'};
  return {label: `<think>${THINK[i]}</think>`, sub: `<answer>${ANSW[i]}</answer>`};
}
function promptBox(L, o) {
  const nar = L.nar, pw = nar ? Math.min(300, L.W - 2 * L.pad) : Math.min(250, L.W * 0.3);
  const x = nar ? (L.W - pw) / 2 : L.pad + 10, y = nar ? 14 : L.H / 2 - 40;
  return {x, y, w: pw, node: {t: 'box', k: 'pr', x, y, w: pw, h: 62, label: PROMPT + ' =', lcls: 't-ttl', sub: '1 的个数是奇是偶？标准答案 0', fill: 'x', tint: .07, stroke: 'x', o}};
}
/* bar chart over the 6 outputs (steps 4, 5, 7, 9) */
function barBox(L) {
  const nar = L.nar;
  return {x: L.pad + (nar ? 34 : 70), y: nar ? 70 : 72, w: L.W - 2 * L.pad - (nar ? 44 : 140), h: L.H - (nar ? 70 : 72) - (nar ? 110 : 100)};
}
function outLabels(n, L, bx, y) {
  const cw = bx.w / G;
  for (let i = 0; i < G; i++) {
    const cx = bx.x + (i + .5) * cw;
    n.push(tx('ol' + i, cx, y, 'o_{' + (i + 1) + '}', 't-mid t-c'));
    n.push(tx('os' + i, cx, y + 20, STYLE[i], 't-sm t-c'));
  }
}

/* ---------- steps ---------- */
const steps = [
{title: '一道题，一个模板', dur: 2600, hold: 2600,
 body: '<p>R1-Zero 不做 SFT，只给 base 模型一个模板：先在 <b>&lt;think&gt;</b> 里写推理，再在 <b>&lt;answer&gt;</b> 里写答案。模板只约束结构，不约束怎么想。</p><p>玩具任务是奇偶校验：8 个比特里 1 的个数是奇数（答 1）还是偶数（答 0）。直接答等于猜；从右往左写出「到目前为止的奇偶」再答就很容易。</p><p>GRPO 的第一步：对同一道题用当前策略采样 <b>G = 6</b> 个回答（notebook 5.4 节的真实采样）。</p>',
 f: '{o<sub>1</sub>, …, o<sub>G</sub>} ∼ π<sub>θ<sub>old</sub></sub>(· | q), &nbsp; G = 6',
 shapes: [['prompt', '9 个 token（左补 _ 到 8 位 + "="）'], ['回答', '最长 22 个 token']],
 code: 'P = torch.tensor([enc(prompt_str(q))] * 6)\nR = generate(strong_base, P.tolist())   <span class="c"># temperature = 1</span>',
 draw(L, t) {
  const n = [], nar = L.nar, pb = promptBox(L, 1);
  n.push(pb.node);
  const tw = nar ? L.W - 2 * L.pad : Math.min(460, L.W * 0.55), tx0 = nar ? L.pad : L.W - L.pad - tw;
  const ty = nar ? 150 : L.H / 2 - 92;
  n.push({t: 'box', k: 'tpl', x: tx0, y: ty, w: tw, h: 70, label: '<think> 推理过程 </think>', lcls: 't-ttl', sub: '<answer> 答案 </answer>', fill: 'q', tint: .08, stroke: 'q', dash: true, o: seg(t, .15, .5)});
  n.push(tx('tplh', tx0 + tw / 2, ty - 12, '训练模板（v1 表 1 的结构）', 't-sm t-c', 'q', seg(t, .15, .5)));
  const ey = ty + 110;
  n.push({t: 'box', k: 'ex', x: tx0, y: ey, w: tw, h: 62, label: '<think>0 0 0 1 0 1 1 1</think>', lcls: 't-mid', sub: '<answer>0</answer>', fill: 'v', tint: .07, stroke: 'v', o: seg(t, .5, .9)});
  n.push(tx('exh', tx0 + tw / 2, ey - 12, '一个理想的回答：从右往左写奇偶，最后一位就是答案', 't-sm t-c', 'v', seg(t, .5, .9)));
  if (!nar) n.push(arrowD('a1', `M${pb.x + pb.w + 8} ${pb.y + 31}L${tx0 - 10} ${ty + 35}`, 'ink2', seg(t, .15, .5)));
  else n.push(arrowD('a1', `M${L.W / 2} ${pb.y + 66}L${L.W / 2} ${ty - 26}`, 'ink2', seg(t, .15, .5)));
  n.push(tx('g6', nar ? L.W / 2 : L.W / 2, L.H - (nar ? 60 : 46), '接下来：用当前策略对这道题采样 6 次', 't-mid t-c', 'accent', seg(t, .8, 1)));
  return {nodes: n, ro: '题目 <b>00111001</b>：1 的个数是 4，偶数，标准答案 <b>0</b>。从右往左的奇偶序列是 1 1 1 0 1 0 0 0，最后一位 0 就是答案。'};
 }},
{title: '采样 G = 6 个回答', dur: 3000, hold: 2800,
 body: '<p>同一道题采样 6 次（temperature = 1）。base 模型在混合语料上预训练过，所以三种「说话方式」都会出现：<b>写中间步骤</b>（o<sub>3</sub>、o<sub>4</sub>）、<b>带标签直接答</b>（o<sub>1</sub>、o<sub>5</sub>）、<b>不带标签的裸答案</b>（o<sub>2</sub>、o<sub>6</sub>）。</p><p>o<sub>3</sub>、o<sub>4</sub> 的步骤里夹着 a、b：这是玩具里的「另一种语言」（a = 0，b = 1），模拟 R1-Zero 思维链的中英文混杂。</p>',
 f: 'o<sub>i</sub> ∼ π<sub>θ<sub>old</sub></sub>(· | q), &nbsp; i = 1…6',
 shapes: [['R6', '[6, 22]'], ['mask6', '[6, 22]，到第一个 &lt;eos&gt; 为止']],
 code: 'S6 = [dec(r.tolist()) for r in R6]\n<span class="c"># 每条回答在第一个 &lt;eos&gt; 处截止</span>\nmask6 = resp_mask(R6)',
 draw(L, t) {
  const n = [], nar = L.nar, C = cards(L), pb = promptBox(L, 1);
  n.push(pb.node);
  for (let i = 0; i < G; i++) {
    const y = C.row(i), a = seg(t, i * .1, i * .1 + .3), ct = cardText(i);
    if (!nar) n.push({t: 'path', k: 'f' + i, d: `M${pb.x + pb.w + 4} ${pb.y + 31}C${(pb.x + pb.w + C.lx) / 2 - 10} ${pb.y + 31},${(pb.x + pb.w + C.lx) / 2 - 10} ${y + C.ch / 2},${C.lx - 30} ${y + C.ch / 2}`, cls: 'arr', mk: 'ink2', o: a});
    n.push({t: 'box', k: 'c' + i, x: C.lx, y, w: C.cw, h: C.ch, label: ct.label, lcls: 't-sm', sub: ct.sub, fill: 'q', tint: .08, stroke: 'q', o: a, from: [pb.x, pb.y]});
    n.push(tx('ci' + i, C.lx - 8, y + C.ch / 2 + 5, 'o_{' + (i + 1) + '}', 't-mid t-e', null, a));
    n.push(tx('cs' + i, C.rx + 4, y + C.ch / 2 + 5, STYLE[i], 't-sm', null, a));
  }
  if (nar) n.push(arrowD('fa', `M${L.W / 2} ${pb.y + 66}L${L.W / 2} ${C.ly - 8}`, 'ink2', seg(t, 0, .2)));
  return {nodes: n, ro: t >= 1 ? '6 个回答：2 个写了步骤，2 个带标签直接答，2 个裸答案「0」（答案碰巧是对的，但没有标签）。' : ''};
 }},
{title: '规则奖励：格式分 + 准确分', dur: 3600, hold: 3000,
 body: '<p>R1-Zero 的奖励是两条规则，<b>等权相加</b>（v2 式 4），不用任何神经奖励模型：</p><p><b>格式分</b>：恰好是 &lt;think&gt;…&lt;/think&gt;&lt;answer&gt;…&lt;/answer&gt; 得 1。<b>准确分</b>：从唯一的 &lt;answer&gt; 块里抽出答案，和标准答案相同得 1。</p><p>注意 o<sub>2</sub>、o<sub>6</sub>：裸答案「0」其实答对了，但抽不出 &lt;answer&gt;，两项都是 0。o<sub>5</sub> 格式对、答案错，得 1。</p>',
 f: 'r<sub>i</sub> = r<sub>格式</sub>(o<sub>i</sub>) + r<sub>准确</sub>(o<sub>i</sub>, 标准答案) &nbsp;∈ {0, 1, 2}',
 shapes: [['rew6', '[6]']],
 code: 'def rule_reward(resp, gt):\n    return accuracy_reward(resp, gt) + format_reward(resp)\nrew6 = torch.tensor([rule_reward(s, gt(q)) for s in S6])',
 draw(L, t) {
  const n = [], nar = L.nar, C = cards(L), pb = promptBox(L, nar ? 0 : 1);
  if (!nar) n.push(pb.node);
  for (let i = 0; i < G; i++) {
    const y = C.row(i), ct = cardText(i), a = seg(t, .1 + i * .12, .3 + i * .12);
    n.push({t: 'box', k: 'c' + i, x: C.lx, y, w: C.cw, h: C.ch, label: ct.label, lcls: 't-sm', sub: ct.sub, fill: 'q', tint: .08, stroke: 'q'});
    n.push(tx('ci' + i, C.lx - 8, y + C.ch / 2 + 5, 'o_{' + (i + 1) + '}', 't-mid t-e'));
    n.push({t: 'box', k: 'rw' + i, x: C.rx, y: y + 2, w: C.rw, h: C.ch - 4, label: 'r = ' + RW[i], lcls: 't-mid', sub: nar ? `${FMT[i]} + ${ACC[i]}` : `格式 ${FMT[i]} + 准确 ${ACC[i]}`, fill: 'o', tint: RW[i] === 2 ? .45 : RW[i] === 1 ? .22 : .05, stroke: 'o', o: a});
  }
  n.push(tx('rh', C.rx + C.rw / 2, C.ly - 12, '规则奖励', 't-sm t-c', 'o', seg(t, .05, .2)));
  if (nar) n.push(tx('nt', L.W / 2, 40, `题目 ${PROMPT} =，标准答案 ${GT}`, 't-mid t-c'));
  return {nodes: n, ro: `奖励 r = [${RW.join(', ')}]。只看结果对不对、格式对不对，规则几乎骗不了，这正是 R1 不用神经奖励模型的原因（防 reward hacking）。`};
 }},
{title: '组内均值与标准差', dur: 3000, hold: 2800,
 body: '<p>GRPO 不训练 critic，<b>基线就是这一组 6 个奖励的均值</b>：mean = 7/6 ≈ 1.17。标准差用除以 G 的版本（unbiased=False），std ≈ 0.90。</p><p>橙色虚线是均值，阴影是均值 ± 1 个标准差。比均值高的回答会被鼓励，比均值低的会被压低。</p>',
 f: 'mean = (1/G) Σ r<sub>i</sub> = 1.167, &nbsp; std = √( (1/G) Σ (r<sub>i</sub> − mean)<sup>2</sup> ) = 0.898',
 shapes: [['grouped', 'rewards.view(-1, G) → [1, 6]']],
 code: 'g = r.view(-1, G)\nmean = g.mean(1, keepdim=True)\nstd = g.std(1, unbiased=False, keepdim=True)',
 draw(L, t) {
  const n = [], bx = barBox(L), yr = [-1.6, 2.4], Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h, cw = bx.w / G, bw = Math.min(54, cw * .55);
  const e = ease(seg(t, .3, .8));
  n.push(fp('band', `M${bx.x} ${Y(MU + SD * e)}H${bx.x + bx.w}V${Y(MU - SD * e)}H${bx.x}Z`, 'o', .12 * e));
  n.push(line('z', `M${bx.x} ${Y(0)}H${bx.x + bx.w}`, 'ink2', 1.4));
  n.push(tx('zl', bx.x - 8, Y(0) + 5, '0', 't-sm t-e'));
  n.push(tx('yl2', bx.x - 8, Y(2) + 5, '2', 't-sm t-e'));
  n.push(line('mu', `M${bx.x} ${Y(MU)}H${bx.x + bx.w}`, 'o', 2, seg(t, .1, .3), true));
  n.push(tx('mul', bx.x + bx.w, Y(MU) - 8, 'mean = ' + F(MU, 3), 't-sm t-e', 'o', seg(t, .1, .3)));
  n.push(tx('sdl', bx.x + bx.w, Y(MU + SD) - 8, 'mean ± std（std = ' + F(SD, 3) + '）', 't-sm t-e', 'o', seg(t, .6, .9)));
  for (let i = 0; i < G; i++) {
    const cx = bx.x + (i + .5) * cw;
    n.push(fp('b' + i, rp(cx - bw / 2, Y(0), bw, Y(RW[i]) - Y(0), 4), 'o', .85));
    n.push(tx('bv' + i, cx, Y(0) + 20, 'r = ' + RW[i], 't-sm t-c', 'o'));
  }
  outLabels(n, L, bx, L.H - (L.nar ? 64 : 58));
  n.push(tx('ttl', L.W / 2, L.nar ? 32 : 36, '这一组的奖励 r', 't-big sm t-c', 'o'));
  return {nodes: n, ro: `mean = 7/6 = <b>${F(MU, 4)}</b>，std = <b>${F(SD, 4)}</b>（和 notebook 打印的一致）`};
 }},
{title: '优势：A = (r − mean) / std', dur: 3400, hold: 3000,
 body: '<p>每个奖励减去组均值、除以组标准差，得到<b>优势 A<sub>i</sub></b>。三个奖励 2 的回答各 <span class="v">+0.93</span>；奖励 1 的 o<sub>5</sub> 是 <span class="k">−0.19</span>（格式对但答错，比平均差一点）；两个裸答案 <span class="k">−1.30</span>。</p><p>注意：在这一组里，<b>直接答对的 o<sub>1</sub> 和写步骤答对的 o<sub>3</sub>、o<sub>4</sub> 优势一样</b>。规则奖励不关心怎么想出来的，「写步骤」的优势要靠很多组的统计才显现：直接答只有约一半的组能答对。</p>',
 f: 'A<sub>i</sub> = ( r<sub>i</sub> − mean ) / ( std + 10<sup>−4</sup> )',
 shapes: [['adv6', '[6]']],
 code: 'adv6 = group_advantage(rew6, G=6)\n<span class="c"># = ((g - mean) / (std + 1e-4)).view(-1)</span>',
 draw(L, t) {
  const n = [], bx = barBox(L), yr = [-1.6, 2.4], Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h, cw = bx.w / G, bw = Math.min(54, cw * .55);
  const e = ease(seg(t, .15, .85));
  n.push(line('z', `M${bx.x} ${Y(0)}H${bx.x + bx.w}`, 'ink2', 1.4));
  n.push(tx('zl', bx.x - 8, Y(0) + 5, '0', 't-sm t-e'));
  n.push(line('mu', `M${bx.x} ${Y(MU * (1 - e))}H${bx.x + bx.w}`, 'o', 2, 1 - e, true));
  for (let i = 0; i < G; i++) {
    const cx = bx.x + (i + .5) * cw, v = lerp(RW[i], ADV[i], e), col = e < .5 ? 'o' : v >= 0 ? 'v' : 'k';
    n.push(fp('b' + i, rp(cx - bw / 2, Y(0), bw, Y(v) - Y(0), 4), col, .88));
    n.push(tx('bv' + i, cx, v >= 0 ? Y(v) - 8 : Y(v) + 20, e < .5 ? 'r = ' + RW[i] : P1(ADV[i]), 't-sm t-c', col));
  }
  outLabels(n, L, bx, L.H - (L.nar ? 64 : 58));
  n.push(tx('ttl', L.W / 2, L.nar ? 32 : 36, e < .5 ? '奖励 r' : '优势 A = (r − mean) / std', 't-big sm t-c', e < .5 ? 'o' : 'accent'));
  return {nodes: n, ro: `A = [${ADV.map(v => P1(v, 3)).join(', ')}]。同一个回答的每个 token 共享这个 A。`};
 }},
{title: '重要性采样比 ratio（逐 token）', dur: 3200, hold: 3200,
 body: '<p>notebook 在这一组上连续更新 2 次。第 1 次更新时 π<sub>θ</sub> 就是 π<sub>old</sub>，ratio ≡ 1；<b>第 2 次更新前</b>，π<sub>θ</sub> 已经被改过，ratio 才偏离 1。</p><p>这里是 o<sub>3</sub> 的 21 个 token 的 ratio。空格（␣）、标签这些「几乎确定」的 token 概率本来就接近 1，ratio 几乎不变；真正变化的是步骤里的数字和 a/b。</p><p>两个「a」的 ratio 是 1.203 和 1.181：第一个已经超出 1 + ε = 1.2。</p>',
 f: 'ρ<sub>i,t</sub> = π<sub>θ</sub>(o<sub>i,t</sub> | q, o<sub>i,&lt;t</sub>) / π<sub>old</sub>(o<sub>i,t</sub> | q, o<sub>i,&lt;t</sub>)',
 shapes: [['ratio6', '[6, 22]'], ['ε', '0.2']],
 code: 'lp6 = token_logps(demo, full6, PLEN)\nratio = torch.exp(lp6 - old6)   <span class="c"># 第 2 次更新前</span>',
 draw(L, t) {
  const n = [], nar = L.nar, NT = TOK3.length;
  const perRow = nar ? 7 : NT, rows = Math.ceil(NT / perRow);
  const cs = Math.min(nar ? 46 : 40, (L.W - 2 * L.pad - (nar ? 10 : 30)) / perRow);
  const gw = perRow * cs, x0 = (L.W - gw) / 2, rowGap = nar ? 50 : 0, y0 = nar ? 110 : Math.round(L.H / 2 - 30);
  const pos = (i, j) => [j % perRow, Math.floor(j / perRow) * (1 + rowGap / cs)];
  const rev = Math.floor(seg(t, .05, .8) * NT + .001);
  n.push({t: 'mat', k: 'rm', x: x0, y: y0, cs, data: [RAT3.map(v => v - 1)], kind: 's', vmax: .25, dec: 2, num: false, pos, vis: (i, j) => j < rev, name: 'ρ − 1'});
  for (let j = 0; j < NT; j++) {
    const p = pos(0, j), cx = x0 + (p[0] + .5) * cs, cy = y0 + p[1] * cs, hot = Math.abs(RAT3[j] - 1) > EPS + 1e-9;
    let s = TOK3[j]; if (s.length > 2) s = s === '<think>' ? '<t>' : s === '</think>' ? '</t>' : s === '<answer>' ? '<a>' : s === '</answer>' ? '</a>' : 'eos';
    n.push(tx('tk' + j, cx, cy - 8, s, 't-sm t-c', null, 1));
    n.push(tx('rv' + j, cx, cy + cs / 2 + 5, j < rev ? F(RAT3[j], 2).replace(/^1\.00$/, '1') : '', 't-sm t-c', Math.abs(RAT3[j] - 1) > .12 ? 'lt' : 'ink'));
    if (hot) n.push({t: 'path', k: 'hot' + j, d: rp(cx - cs / 2 - 1, cy - 1, cs + 2, cs + 2, 6), cls: 'pth', stroke: 'k', sw: 2.5, o: j < rev ? 1 : 0});
  }
  const ly = y0 + rows * cs + (rows - 1) * rowGap + (nar ? 40 : 52);
  if (nar) {
    n.push(tx('leg', L.W / 2, ly, '格子颜色 = ρ − 1，越深偏离 1 越多', 't-sm t-c'));
    n.push(tx('leg1', L.W / 2, ly + 20, '红框 = 超出 [1 − ε, 1 + ε] = [0.8, 1.2]', 't-sm t-c', 'k'));
    n.push(tx('leg2', L.W / 2, ly + 40, '<t> = <think>，<a> = <answer>，␣ = 空格', 't-sm t-c'));
  } else {
    n.push(tx('leg', L.W / 2, ly, '格子颜色 = ρ − 1（越深偏离 1 越多）；红框 = 超出 [1 − ε, 1 + ε] = [0.8, 1.2]；␣ = 空格', 't-sm t-c'));
  }
  n.push(tx('ttl', L.W / 2, nar ? 36 : y0 - 64, '回答 o3（A = +0.93，每个 token 共享）', 't-mid t-c', 'q'));
  n.push(tx('ttl2', L.W / 2, nar ? 58 : y0 - 40, nar ? '21 个 token 的 ratio' : '<think>b 1 1 a b 0 0 a</think><answer>0</answer><eos>：21 个 token 的 ratio', 't-sm t-c'));
  return {nodes: n, ro: `o<sub>3</sub> 的 ratio：${RAT3.slice(0, 9).map(v => F(v, 3)).join('，')}，…；最大 <b>1.203</b>（第 8 个 token「a」）`};
 }},
{title: '裁剪：超出 [1 − ε, 1 + ε] 不再推', dur: 3000, hold: 3000,
 body: '<p>目标是 min(ρA, clip(ρ, 0.8, 1.2)·A)。<span class="v">A &gt; 0</span> 的 token 一旦 ρ &gt; 1.2 就被裁平，<b>梯度为 0，不再继续推高</b>；<span class="k">A &lt; 0</span> 的 token ρ &lt; 0.8 后不再继续压低。</p><p>柱子是每个回答所有 token 的平均 ratio。两个裸答案已经被压到 0.64（2 个 token 里 1 个超出下界），o<sub>1</sub> 被推到 1.06。整组 58 个有效 token 里有 9% 被裁。</p><p>R1-Zero（v2）每次 rollout 切成 16 个 mini-batch 依次更新，后面的 mini-batch 就是这种情况。</p>',
 f: 'min( ρ<sub>i,t</sub> A<sub>i</sub>, clip(ρ<sub>i,t</sub>, 1 − ε, 1 + ε) A<sub>i</sub> )',
 shapes: [['clip_frac', '0.09（notebook 输出）']],
 code: 'surr = torch.min(ratio * A,\n                 torch.clamp(ratio, 1 - eps, 1 + eps) * A)',
 draw(L, t) {
  const n = [], bx = barBox(L), yr = [0.4, 1.3], Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h, cw = bx.w / G, bw = Math.min(50, cw * .5);
  const e = ease(seg(t, .1, .7));
  n.push(fp('band', `M${bx.x} ${Y(1 + EPS)}H${bx.x + bx.w}V${Y(1 - EPS)}H${bx.x}Z`, 'accent', .08));
  n.push(tx('bh', bx.x + 6, Y(1 + EPS) - 8, '[1 − ε, 1 + ε]', 't-sm', 'accent'));
  n.push(line('one', `M${bx.x} ${Y(1)}H${bx.x + bx.w}`, 'ink2', 1.4));
  [0.6, 0.8, 1, 1.2].forEach((v, k) => n.push(tx('yt' + k, bx.x - 8, Y(v) + 5, F(v, 1), 't-sm t-e')));
  for (let i = 0; i < G; i++) {
    const cx = bx.x + (i + .5) * cw, v = lerp(1, SRAT[i], e), col = ADV[i] >= 0 ? 'v' : 'k';
    n.push(fp('b' + i, rp(cx - bw / 2, Y(1), bw, Y(v) - Y(1), 4), col, .85));
    n.push(tx('bv' + i, cx, v >= 1 ? Y(v) - 8 : Y(v) + 18, F(v, 3), 't-sm t-c', col));
    n.push(tx('bc' + i, cx, bx.y + bx.h + 16, `裁 ${NCLIP[i]}/${NTOK[i]}`, 't-sm t-c', null, seg(t, .7, 1)));
  }
  outLabels(n, L, bx, L.H - (L.nar ? 64 : 58));
  n.push(tx('ttl', L.W / 2, L.nar ? 32 : 36, '每个回答的平均 ratio（第 2 次更新前）', 't-mid t-c'));
  return {nodes: n, ro: `平均 ratio = [${SRAT.map(v => F(v, 3)).join(', ')}]；被裁的 token 数 = [${NCLIP.join(', ')}]，clip 比例 0.09`};
 }},
{title: 'KL 惩罚：k3 估计', dur: 3600, hold: 3000,
 body: '<p>GRPO 把 KL 直接加在损失上（不是加在奖励里）。R1 用的是 <b>k3 估计</b>：x − log x − 1，x = π<sub>ref</sub>/π<sub>θ</sub>，逐 token 计算。它总是 ≥ 0，在 x = 1 时为 0，且在 π<sub>θ</sub> 的样本上期望等于真实 KL。</p><p>右边是每个回答的平均 k3：被压得最狠的两个裸答案离参考模型最远（0.68），其余都在 0.02 以下。β 控制这项的权重：R1-Zero 用 β = 0.001（v2），这里演示用 0.04。</p>',
 f: 'D<sub>KL</sub> = π<sub>ref</sub>/π<sub>θ</sub> − log(π<sub>ref</sub>/π<sub>θ</sub>) − 1 &nbsp;≥ 0',
 shapes: [['kl6', '[6]（逐回答平均）'], ['β', 'R1-Zero 0.001；演示 0.04']],
 code: 'def k3_kl(logp, ref_logp):\n    log_x = ref_logp - logp\n    return torch.exp(log_x) - log_x - 1',
 draw(L, t) {
  const n = [], nar = L.nar;
  const b1 = nar ? {x: L.pad + 44, y: 50, w: L.W - 2 * L.pad - 60, h: (L.H - 190) / 2} : {x: L.pad + 50, y: 70, w: (L.W - 2 * L.pad - 140) * .48, h: L.H - 160};
  const b2 = nar ? {x: L.pad + 44, y: b1.y + b1.h + 92, w: b1.w, h: b1.h} : {x: b1.x + b1.w + 90, y: 70, w: (L.W - 2 * L.pad - 140) * .52, h: L.H - 160};
  const P = plot('p', b1, [-2.2, 2.2], [0, 4], {xt: [-2, -1, 0, 1, 2], xf: v => F(v, 0), yt: [1, 2, 3, 4], yf: v => F(v, 0), xn: 'log x'});
  n.push(...P.n);
  const f = u => Math.exp(u) - u - 1, e = seg(t, 0, .6);
  n.push(line('cv', curveD(f, -2.2, -2.2 + 3.95 * e, P.X, P.Y), 's', 3));
  n.push(tx('ct', b1.x + b1.w / 2, b1.y - 18, 'k3(x) = x − log x − 1', 't-mid t-c', 's'));
  const u = lerp(-2, 1.5, seg(t, .2, .9));
  n.push(dotN('pt', P.X(u), P.Y(f(u)), 7, 's', e > .2 ? 1 : 0));
  const sc = b2.h / 0.8, bw = Math.min(36, b2.w / G * .55);
  n.push(line('kb', `M${b2.x} ${b2.y + b2.h}H${b2.x + b2.w}`, 'ink2', 1.4));
  n.push(tx('kt', b2.x + b2.w / 2, b2.y - 18, '每个回答的平均 KL', 't-mid t-c'));
  for (let i = 0; i < G; i++) {
    const cx = b2.x + (i + .5) * b2.w / G, h = KLR[i] * sc * seg(t, .5, 1);
    n.push(fp('k' + i, rp(cx - bw / 2, b2.y + b2.h, bw, -Math.max(2, h), 3), 's', .85));
    n.push(tx('kv' + i, cx, b2.y + b2.h - Math.max(2, h) - 8, F(KLR[i], KLR[i] < .1 ? 3 : 2), 't-sm t-c', 's', seg(t, .7, 1)));
    n.push(tx('kl' + i, cx, b2.y + b2.h + 20, 'o_{' + (i + 1) + '}', 't-sm t-c'));
  }
  return {nodes: n, ro: `log x = ${F(u, 2)} 时 k3 = <b>${F(f(u), 3)}</b>。逐回答 KL = [${KLR.map(v => F(v, 4)).join(', ')}]，整组平均 0.051`};
 }},
{title: '更新后：好回答上升，坏回答下降', dur: 3200, hold: 3200,
 body: '<p>两次更新后，比较每个回答的 <b>log π(o<sub>i</sub>)</b>（所有 token 的 log 概率之和）。优势为正的 o<sub>1</sub>、o<sub>3</sub>、o<sub>4</sub> 上升（+0.46、+0.51、+0.73），两个裸答案下降最多（−1.97）。</p><p>o<sub>5</sub> 的优势只有 −0.19，却下降了 1.02：它和 o<sub>1</sub> 前面完全相同，只差答案那一个 token。推高 o<sub>1</sub> 的「0」就等于压低 o<sub>5</sub> 的「1」。<b>同一组里的回答通过共享前缀互相影响</b>。</p>',
 f: 'Δ log π(o<sub>i</sub>) = Σ<sub>t</sub> log π<sub>new</sub>(o<sub>i,t</sub>) − Σ<sub>t</sub> log π<sub>old</sub>(o<sub>i,t</sub>)',
 shapes: [['before / after', '[6]']],
 code: 'before = (old6 * mask6).sum(1)\nafter  = (new6 * mask6).sum(1)',
 draw(L, t) {
  const n = [], bx = barBox(L), yr = [-2.4, 1.2], Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h, cw = bx.w / G, bw = Math.min(26, cw * .3);
  const e = ease(seg(t, .15, .8));
  n.push(line('z', `M${bx.x} ${Y(0)}H${bx.x + bx.w}`, 'ink2', 1.4));
  [-2, -1, 0, 1].forEach((v, k) => n.push(tx('yt' + k, bx.x - 8, Y(v) + 5, F(v, 0), 't-sm t-e')));
  for (let i = 0; i < G; i++) {
    const cx = bx.x + (i + .5) * cw, d = (LPA[i] - LPB[i]) * e, col = d >= 0 ? 'v' : 'k';
    n.push(fp('a' + i, rp(cx - bw - 3, Y(0), bw, Y(ADV[i]) - Y(0), 3), 'accent', .25));
    n.push(fp('d' + i, rp(cx + 3, Y(0), bw, Y(d) - Y(0), 3), col, .9));
    n.push(tx('dv' + i, cx + 3 + bw / 2, d >= 0 ? Y(d) - 8 : Y(d) + 18, P1(d, 2), 't-sm t-c', col, seg(t, .6, 1)));
  }
  const lx = L.nar ? L.pad + 40 : bx.x + 10, ly = L.nar ? 52 : 60;
  n.push(fp('lg1', rp(lx, ly - 10, 12, 12, 2), 'accent', .25)); n.push(tx('lg1t', lx + 18, ly, '优势 A', 't-sm'));
  n.push(fp('lg2', rp(lx + 90, ly - 10, 12, 12, 2), 'v', .9)); n.push(tx('lg2t', lx + 108, ly, 'Δ log π(o)', 't-sm'));
  outLabels(n, L, bx, L.H - (L.nar ? 64 : 58));
  n.push(tx('ttl', L.W / 2, L.nar ? 28 : 32, '两次更新后每个回答 log 概率的变化', 't-mid t-c'));
  return {nodes: n, ro: LPB.map((b, i) => `o<sub>${i + 1}</sub> ${F(b, 2)}→${F(LPA[i], 2)}`).join('，')};
 }},
{title: '玩具 R1-Zero：真实训练曲线', dur: 3600, hold: 3400,
 body: '<p>把上面这一步重复 100 次（每步 16 道题 × 8 个回答）。蓝线是强 base（预训练 600 步），橙线是弱 base（300 步），都是 notebook 5.5 节的实际输出（5 步滑动平均）。</p><p><b>回答长度确实变长了</b>：RL 把模型推向了 base 本来就会、但只占约 1/4 的「写步骤」模式。强 base 二十来步就完成切换；弱 base 写步骤也常算错，长度慢慢涨，最终准确率也低得多。</p>',
 f: '每步：rollout → 规则奖励 → 组内优势 → μ = 2 次更新',
 shapes: [['Q × G', '16 × 8 = 128 条/步'], ['lr / β / ε', '5e-4 / 0.02 / 0.2']],
 code: 'hist = grpo_train(zero_strong, frozen(strong_base), 100)\n<span class="c"># 每步记录 reward / fmt / acc / length / cot / lang</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const b1 = nar ? {x: L.pad + 44, y: 54, w: L.W - 2 * L.pad - 60, h: (L.H - 200) / 2} : {x: L.pad + 50, y: 74, w: (L.W - 2 * L.pad - 150) / 2, h: L.H - 170};
  const b2 = nar ? {x: b1.x, y: b1.y + b1.h + 96, w: b1.w, h: b1.h} : {x: b1.x + b1.w + 100, y: 74, w: b1.w, h: b1.h};
  const e = seg(t, .05, .95), npt = CUR.sa.length, m = Math.max(2, Math.ceil(e * npt));
  const xs = Array.from({length: npt}, (_, i) => i * 5);
  const P1p = plot('a', b1, [0, 100], [0.4, 1.0], {xt: [0, 50, 100], xf: v => F(v, 0), yt: [0.5, 0.75, 1], yf: v => F(v * 100, 0) + '%', xn: 'step'});
  const P2p = plot('l', b2, [0, 100], [6, 18], {xt: [0, 50, 100], xf: v => F(v, 0), yt: [8, 12, 16], yf: v => F(v, 0), xn: 'step'});
  n.push(...P1p.n, ...P2p.n);
  n.push(tx('t1', b1.x + b1.w / 2, b1.y - 22, '准确率（格式正确且答对）', 't-mid t-c'));
  n.push(tx('t2', b2.x + b2.w / 2, b2.y - 22, '平均回答长度（token）', 't-mid t-c'));
  [['sa', 'q', P1p], ['wa', 'o', P1p], ['sl', 'q', P2p], ['wl', 'o', P2p]].forEach(([key, c, P]) => {
    const v = CUR[key].slice(0, m);
    n.push(line('c' + key, polyD(xs.slice(0, m).map(P.X), v.map(P.Y)), c, 3));
  });
  n.push(tx('lgS', b1.x + b1.w, P1p.Y(CUR.sa[npt - 1]) - 12, '强 base', 't-sm t-e', 'q', seg(t, .9, 1)));
  n.push(tx('lgW', b1.x + b1.w, P1p.Y(CUR.wa[npt - 1]) + 22, '弱 base', 't-sm t-e', 'o', seg(t, .9, 1)));
  const k = m - 1;
  return {nodes: n, ro: `step ${xs[k]}：强 base 准确率 ${F(CUR.sa[k] * 100, 1)}%、长度 ${F(CUR.sl[k], 1)}；弱 base 准确率 ${F(CUR.wa[k] * 100, 1)}%、长度 ${F(CUR.wl[k], 1)}`};
 }},
{title: '论文：R1-Zero 的 AIME 与回答长度', dur: 3600, hold: 3400,
 body: '<p>同样的配方放到 DeepSeek-V3-Base 上（每步 32 题 × 16 个输出，共 10,400 步，v2）：AIME 2024 pass@1 从 <b>15.6%</b> 涨到 <b>71.0%</b>（v1）/ <b>77.9%</b>（v2），多数投票 86.7%。</p><p>回答长度随训练稳步上升，模型自发学会反思、验证；v2 把「aha moment」描述为反思时「wait」一词使用量的突增。</p><p><b>曲线形状是示意</b>，只有端点数字来自论文。</p>',
 f: 'AIME 2024 pass@1：15.6% → 71.0%（v1） / 77.9%（v2）',
 shapes: [['G / β / lr', '16 / 0.001 / 3e-6（v2）'], ['最大长度', '32,768 → 65,536（8.2k 步后，v2）']],
 code: '<span class="c"># 论文图 2 / 图 3 的曲线形状为示意</span>\n<span class="c"># 端点：15.6 → 71.0 (v1) / 77.9 (v2)</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const b1 = nar ? {x: L.pad + 44, y: 54, w: L.W - 2 * L.pad - 64, h: (L.H - 200) / 2} : {x: L.pad + 50, y: 74, w: (L.W - 2 * L.pad - 150) / 2, h: L.H - 170};
  const b2 = nar ? {x: b1.x, y: b1.y + b1.h + 96, w: b1.w, h: b1.h} : {x: b1.x + b1.w + 100, y: 74, w: b1.w, h: b1.h};
  const e = seg(t, .05, .9);
  const P1p = plot('a', b1, [0, 1], [0, 100], {xt: [0, 1], xf: v => v ? '训练结束' : '开始', yt: [20, 40, 60, 80], yf: v => F(v, 0) + '%', xn: ''});
  const P2p = plot('l', b2, [0, 1], [0, 1], {xt: [0, 1], xf: v => v ? '训练结束' : '开始', yt: [], xn: ''});
  n.push(...P1p.n, ...P2p.n);
  const acc = u => 15.6 + (71.0 - 15.6) * (1 - Math.exp(-3.2 * u)) / (1 - Math.exp(-3.2));
  const len = u => .08 + .8 * u + .05 * Math.sin(9 * u) * u;
  n.push(line('ca', curveD(acc, 0, Math.max(.01, e), P1p.X, P1p.Y), 'q', 3, 1, true));
  n.push(line('cl', curveD(len, 0, Math.max(.01, e), P2p.X, P2p.Y), 'o', 3, 1, true));
  n.push(dotN('p0', P1p.X(0), P1p.Y(15.6), 6, 'q'));
  n.push(tx('p0t', P1p.X(0) + 10, P1p.Y(15.6) + 20, '15.6%', 't-sm', 'q'));
  n.push(dotN('p1', P1p.X(1), P1p.Y(71.0), 6, 'q', seg(t, .85, 1)));
  n.push(tx('p1t', P1p.X(1) - 12, P1p.Y(71.0) + 22, '71.0%（v1）', 't-sm t-e', 'q', seg(t, .85, 1)));
  n.push(dotN('p2', P1p.X(1), P1p.Y(77.9), 6, 'v', seg(t, .9, 1)));
  n.push(tx('p2t', P1p.X(1) - 12, P1p.Y(77.9) + 4, '77.9%（v2）', 't-sm t-e', 'v', seg(t, .9, 1)));
  n.push(line('mv', `M${P1p.X(0)} ${P1p.Y(86.7)}H${P1p.X(1)}`, 'ink2', 1.2, seg(t, .9, 1), true));
  n.push(tx('mvt', P1p.X(0) + 6, P1p.Y(86.7) - 8, '多数投票 86.7%', 't-sm', null, seg(t, .9, 1)));
  n.push(tx('t1', b1.x + b1.w / 2, b1.y - 22, 'AIME 2024 pass@1（示意曲线）', 't-mid t-c'));
  n.push(tx('t2', b2.x + b2.w / 2, b2.y - 22, '平均回答长度（示意，持续上升）', 't-mid t-c'));
  n.push(tx('wt', P2p.X(.5), P2p.Y(len(.5)) + 30, '「wait」突增（aha moment）', 't-sm t-c', 'o', seg(t, .55, .8)));
  return {nodes: n, ro: '端点数字：v1 图 2 / v2 正文。R1-Zero 的问题：可读性差、语言混杂 → 正式版 R1 的四阶段流程。'};
 }},
{title: 'R1 的四阶段流水线', dur: 4200, hold: 3800,
 body: '<p>R1-Zero 推理强但不好读、语言混杂。正式的 R1 分四步：<b>① 冷启动 SFT</b>（数千条可读长 CoT）→ <b>② 推理 RL</b>（规则奖励 + 语言一致性奖励）→ <b>③ 拒绝采样 + SFT</b>（约 60 万推理 + 20 万非推理，回到 V3-Base 重新训）→ <b>④ 全场景 RL</b>（推理用规则，通用用偏好奖励模型）。</p><p>每一步都在修上一步的问题：① 让 RL 起步稳、输出可读；② 解决语言混杂（代价：性能略降）；③ 补通用能力；④ 对齐有用性和无害性。</p>',
 f: 'V3-Base → ① SFT → ② RL → ③ 拒绝采样 + SFT → ④ RL → R1',
 shapes: [['冷启动', '数千条（v1）'], ['拒绝采样', '≈ 60 万推理 + 20 万非推理'], ['偏好 RM', '只在最后 400 步加入（v2）']],
 code: '<span class="c"># notebook 6.1：玩具版 ① → ② → ③</span>\ncold = sft(weak_base, cold_data)          <span class="c"># 200 条</span>\nstage2 = grpo_train(cold, ..., lang_w=1.0)\ndistill_data, _ = rejection_sample(stage2)',
 draw(L, t) {
  const n = [], nar = L.nar;
  const S = [['V3-Base', '671B MoE', 'x'], ['① 冷启动 SFT', '数千条长 CoT', 'q'], ['② 推理 RL', '+ 语言一致性奖励', 's'], ['③ 拒绝采样+SFT', '60万+20万 ≈ 80万', 'o'], ['④ 全场景 RL', '规则 + 偏好 RM', 's'], ['DeepSeek-R1', 'AIME 79.8', 'v']];
  if (nar) {
    const bw = Math.min(260, L.W - 2 * L.pad - 40), bh = 50, gap = 26, x = (L.W - bw) / 2 + 16, y0 = 66;
    S.forEach(([a, b, c], i) => {
      const y = y0 + i * (bh + gap), o = seg(t, i * .13, i * .13 + .2);
      n.push({t: 'box', k: 's' + i, x, y, w: bw, h: bh, label: a, lcls: 't-mid', sub: b, fill: c, tint: i === 0 || i === 5 ? .2 : .1, stroke: c, o});
      if (i) n.push(arrowD('ar' + i, `M${x + bw / 2} ${y - gap + 2}L${x + bw / 2} ${y - 4}`, 'ink2', o));
    });
    const zy = y0 - 46;
    n.push({t: 'box', k: 'z', x: x, y: zy, w: bw, h: 34, label: 'R1-Zero：V3-Base 直接纯 RL', lcls: 't-sm', fill: 'x', tint: .05, stroke: 'x', dash: true, o: seg(t, .85, 1)});
    n.push({t: 'path', k: 'zl', d: `M${x - 6} ${zy + 17}H${x - 18}V${y0 + bh / 2}H${x - 6}`, cls: 'pth', stroke: 'ink2', sw: 1.4, dash: true, o: seg(t, .85, 1)});
    const y3 = y0 + 3 * (bh + gap) + bh / 2;
    n.push({t: 'path', k: 'back', d: `M${x + bw + 6} ${y3}H${x + bw + 18}V${y0 + bh / 2}H${x + bw + 6}`, cls: 'pth', stroke: 'o', sw: 1.6, mk: 'o', o: seg(t, .6, .8)});
    n.push(tx('backt', L.W / 2, y0 + 6 * (bh + gap) + 10, '右侧箭头：③ 的 80 万条数据回到 V3-Base 重新 SFT', 't-sm t-c', 'o', seg(t, .6, .8)));
  } else if (L.W < 900) {
    const bw = Math.min(180, (L.W - 2 * L.pad - 2 * 50) / 3), bh = 60, gap = (L.W - 2 * L.pad - 3 * bw) / 2;
    const yA = L.H / 2 - 60, yB = L.H / 2 + 50, X = c => L.pad + c * (bw + gap);
    S.forEach(([a, b, c], i) => {
      const col = i % 3, y = i < 3 ? yA : yB, x = X(col), o = seg(t, i * .13, i * .13 + .2);
      n.push({t: 'box', k: 's' + i, x, y, w: bw, h: bh, label: a, lcls: 't-mid', sub: b, fill: c, tint: i === 0 || i === 5 ? .2 : .1, stroke: c, o});
      if (col) n.push(arrowD('ar' + i, `M${x - gap + 4} ${y + bh / 2}L${x - 6} ${y + bh / 2}`, 'ink2', o));
    });
    const mid = (yA + bh + yB) / 2;
    n.push({t: 'path', k: 'ar3', d: `M${X(2) + bw / 2} ${yA + bh + 4}V${mid}H${X(0) + bw * .7}V${yB - 6}`, cls: 'pth', stroke: 'ink2', sw: 2, mk: 'ink2', o: seg(t, .39, .59)});
    n.push({t: 'path', k: 'back', d: `M${X(0) - 4} ${yB + bh / 2}H${X(0) - 16}V${yA + bh / 2}H${X(0) - 6}`, cls: 'pth', stroke: 'o', sw: 1.6, mk: 'o', o: seg(t, .6, .8)});
    n.push(tx('backt', L.W / 2, yB + bh + 34, '左侧箭头：③ 的 80 万条数据回到 V3-Base 重新 SFT（2 个 epoch，v1）', 't-sm t-c', 'o', seg(t, .6, .8)));
    const zy = yA - 84, zw = Math.min(400, L.W - 2 * L.pad - bw - 30);
    n.push({t: 'box', k: 'z', x: X(0) + bw + 24, y: zy, w: zw, h: 46, label: 'R1-Zero：V3-Base 直接纯 RL', lcls: 't-mid', sub: 'AIME 71.0%，但可读性差、语言混杂', fill: 'x', tint: .05, stroke: 'x', dash: true, o: seg(t, .85, 1)});
    n.push({t: 'path', k: 'zl', d: `M${X(0) + bw / 2} ${yA - 6}V${zy + 23}H${X(0) + bw + 18}`, cls: 'pth', stroke: 'ink2', sw: 1.4, mk: 'ink2', dash: true, o: seg(t, .85, 1)});
  } else {
    const bw = Math.min(150, (L.W - 2 * L.pad - 5 * 30) / 6), bh = 64, gap = (L.W - 2 * L.pad - 6 * bw) / 5, y = L.H / 2 - 10;
    S.forEach(([a, b, c], i) => {
      const x = L.pad + i * (bw + gap), o = seg(t, i * .13, i * .13 + .2);
      n.push({t: 'box', k: 's' + i, x, y, w: bw, h: bh, label: a, lcls: bw < 130 ? 't-mid' : 't-ttl', sub: b, fill: c, tint: i === 0 || i === 5 ? .2 : .1, stroke: c, o});
      if (i) n.push(arrowD('ar' + i, `M${x - gap + 4} ${y + bh / 2}L${x - 6} ${y + bh / 2}`, 'ink2', o));
    });
    const x0 = L.pad, x3 = L.pad + 3 * (bw + gap);
    n.push({t: 'path', k: 'back', d: `M${x3 + bw / 2} ${y + bh + 6}V${y + bh + 46}H${x0 + bw / 2}V${y + bh + 8}`, cls: 'pth', stroke: 'o', sw: 1.6, mk: 'o', o: seg(t, .6, .8)});
    n.push(tx('backt', (x0 + x3 + bw) / 2, y + bh + 66, '③ 的 80 万条数据回到 V3-Base 重新 SFT（2 个 epoch，v1）', 't-sm t-c', 'o', seg(t, .6, .8)));
    const zw = Math.min(380, L.W * .42), zx = L.pad, zy = y - 110;
    n.push({t: 'box', k: 'z', x: zx + bw + 30, y: zy, w: zw, h: 46, label: 'R1-Zero：V3-Base 直接纯 RL（规则奖励）', lcls: 't-mid', sub: 'AIME 71.0%，但可读性差、语言混杂', fill: 'x', tint: .05, stroke: 'x', dash: true, o: seg(t, .85, 1)});
    n.push({t: 'path', k: 'zl', d: `M${zx + bw / 2} ${y - 6}V${zy + 23}H${zx + bw + 24}`, cls: 'pth', stroke: 'ink2', sw: 1.4, mk: 'ink2', dash: true, o: seg(t, .85, 1)});
    n.push(tx('note', L.W / 2, L.H - 30, '每一阶段修上一阶段的问题：起步不稳 / 语言混杂 / 通用能力 / 对齐', 't-sm t-c', null, seg(t, .9, 1)));
  }
  return {nodes: n, ro: 'R1（v1 表 4）：AIME 2024 pass@1 79.8，MATH-500 97.3；对比 OpenAI-o1-1217 的 79.2 和 96.4。'};
 }},
{title: '蒸馏：只 SFT，不做 RL', dur: 3800, hold: 4200,
 body: '<p>用 ③ 的约 80 万条样本直接 SFT 六个开源模型（2～3 个 epoch，<b>不做 RL</b>）。柱子是 v1 表 5 的 AIME 2024 pass@1：7B 已经到 55.5，14B 以上超过 o1-mini 的 63.6。</p><p>关键对比是表 6：同一个 Qwen2.5-32B-Base，<b>直接大规模 RL 只有 47.0，蒸馏是 72.6</b>。弱模型很少采到长而正确的推理，RL 探索代价大；蒸馏直接继承老师探索好的轨迹。notebook 第 7 节的玩具版：弱 base 直接 RL 71.0%，蒸馏 92.6%。</p>',
 f: '学生 = Base + SFT(80 万条 R1 数据)，&nbsp; 无 RL',
 shapes: [['基座', 'Qwen2.5-Math-1.5B/7B、Qwen2.5-14B/32B、Llama-3.1-8B、Llama-3.3-70B-Instruct']],
 code: '<span class="c"># notebook 7.1：同一个弱 base</span>\nfor _ in range(100):\n    sft_step(student, opt_s, batch_of(distill_data))',
 draw(L, t) {
  const n = [], nar = L.nar || L.W < 900;
  const bx = nar ? {x: L.pad + 92, y: 48, w: L.W - 2 * L.pad - 130, h: L.H * .5} : {x: L.pad + 100, y: 56, w: (L.W - 2 * L.pad) * .5, h: L.H - 130};
  const rh = bx.h / DIST.length, bh = Math.min(30, rh * .62), X = v => bx.x + v / 100 * bx.w;
  n.push(line('ax', `M${bx.x} ${bx.y - 6}V${bx.y + bx.h}`, 'ink2', 1.4));
  [['o1-mini 63.6', 63.6, 'k'], ['GPT-4o 9.3', 9.3, 'ink2']].forEach(([s, v, c], k) => {
    n.push(line('rf' + k, `M${X(v)} ${bx.y - 6}V${bx.y + bx.h}`, c, 1.4, seg(t, .6, .9), true));
    n.push(tx('rft' + k, X(v) + (k ? 4 : -4), bx.y + bx.h + (nar && k ? 38 : 20), s, k ? 't-sm' : 't-sm t-e', c, seg(t, .6, .9)));
  });
  DIST.forEach(([nm, v], i) => {
    const y = bx.y + i * rh + (rh - bh) / 2, e = ease(seg(t, i * .08, i * .08 + .4));
    n.push(fp('b' + i, rp(bx.x, y, Math.max(1, (X(v) - bx.x) * e), bh, 4), nm.startsWith('Qwen') ? 'q' : 'v', .85));
    n.push(tx('bn' + i, bx.x - 8, y + bh / 2 + 5, nm, 't-sm t-e'));
    n.push(tx('bv' + i, X(v * e) + 6, y + bh / 2 + 5, F(v * e, 1), 't-sm', null, seg(t, i * .08 + .3, i * .08 + .4)));
  });
  n.push(tx('tt', bx.x + bx.w / 2, bx.y - 22, 'R1-Distill 系列：AIME 2024 pass@1（v1 表 5）', 't-mid t-c'));
  const cb = nar ? {x: L.pad + 92, y: bx.y + bx.h + 92, w: L.W - 2 * L.pad - 130} : {x: bx.x + bx.w + 90, y: bx.y + 40, w: L.W - L.pad - (bx.x + bx.w + 90)};
  const cmp = [['直接 RL', 47.0, 'o'], ['蒸馏', 72.6, 'q']], ch = 30, a = seg(t, .55, .9);
  n.push(tx('ct', cb.x + cb.w / 2 - (nar ? 40 : 0), cb.y - 18, '同一个 Qwen2.5-32B-Base（表 6）', 't-mid t-c', null, a));
  cmp.forEach(([s, v, c], i) => {
    const y = cb.y + i * (ch + 14), w = cb.w * v / 100 * ease(a);
    n.push(fp('cm' + i, rp(cb.x, y, Math.max(1, w), ch, 4), c, .85));
    n.push(tx('cmn' + i, cb.x - 8, y + ch / 2 + 5, s, 't-sm t-e', null, a));
    n.push(tx('cmv' + i, cb.x + w + 6, y + ch / 2 + 5, F(v, 1), 't-mid', c, a));
  });
  return {nodes: n, ro: '表 6：R1-Zero-Qwen-32B（直接 RL 1 万多步）AIME 47.0 / MATH-500 91.6；R1-Distill-Qwen-32B 72.6 / 94.3。'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
