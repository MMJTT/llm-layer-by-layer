/* ---------- data: the 06 notebook's toy task, 3+4 -> "3+4=7" ---------- */
const TK = ['3', '+', '4', '=', '7', '</s>'];
const PI = [0.62, 0.97, 0.55, 0.98, 0.71, 0.95];          /* illustrative π_old(a_t|s_t) of the answer 3+4=7 */
const PN = [0.70, 0.97, 0.74, 0.98, 0.80, 0.95];          /* illustrative π_θ after one update */
const TKB = ['4', '+', '3', '=', '8', '</s>'], PB = [0.30, 0.96, 0.52, 0.97, 0.20, 0.94];
/* the real rollout printed in the notebook (G = 6, torch.manual_seed(3)) */
const ANS = ['3+4=7', '3+4=6', '3+4=6', '4+3=7', '4+3=7', '4+3=8'], RW = [1, 0, 0, 0, 0, 0], G = 6;
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const stdP = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) * (v - m)))); };  /* unbiased=False */
const advOf = r => { const m = mean(r), s = stdP(r); return r.map(v => (v - m) / (s + 1e-4)); };
const MU = mean(RW), SD = stdP(RW), ADVS = advOf(RW);
/* GAE example from the notebook: values of a hypothetical critic, reward 1 on the last token */
const GV = [0.2, 0.3, 0.3, 0.8, 0.9, 0.9], GR = [0, 0, 0, 0, 0, 1], GAM = 1.0, LAM = 0.95;
const DEL = GV.map((v, t) => GR[t] + GAM * (t < GV.length - 1 ? GV[t + 1] : 0) - v);
const GAE = (() => { const a = []; let l = 0; for (let t = GV.length - 1; t >= 0; t--) { l = DEL[t] + GAM * LAM * l; a[t] = l; } return a; })();
/* bandit from the notebook: true rewards + 10 */
const BR = [1.0, 2.0, 3.0, 2.5, 0.5].map(v => v + 10), BM = mean(BR);
const EPS = 0.2;
const P1 = (v, d = 2) => (v > 0 ? '+' : '') + F(v, d);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(520, Math.min(610, W * 1.45))) : Math.round(Math.max(460, Math.min(560, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}

/* ---------- small builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const ring = (k, x, y, w, h, o, c = 'accent') => ({t: 'path', k, d: rp(x, y, w, h, 7), cls: 'pth', stroke: c, sw: 2.5, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
const arrow = (k, x, y0, y1, c, o) => ({t: 'path', k, d: `M${x} ${y0}L${x} ${y1}`, cls: 'pth', stroke: c, sw: 3.5, mk: c, o});
const curveD = (f, a, b, X, Y, n = 140) => { let d = ''; for (let i = 0; i <= n; i++) { const v = a + (b - a) * i / n; d += (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(f(v)).toFixed(1); } return d; };
function plot(k, bx, xr, yr, o = {}) {
  const X = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const ya = o.xAxisAt != null ? o.xAxisAt : yr[0];
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${Y(ya)}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${Y(yr[0])}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${Y(ya)}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, X(v), Y(ya) + 21, o.xf ? o.xf(v) : F(v, 1), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 5, o.yf ? o.yf(v) : F(v, 1), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, Y(ya) - 10, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 2, o.yn, 't-sm'));
  return {X, Y, n};
}
const chipsRow = (L, n) => { const g = L.nar ? 6 : 10, w = Math.min(L.nar ? 56 : 72, (L.W - 2 * L.pad - (n - 1) * g) / n); return {w, g, x0: Math.round((L.W - n * w - (n - 1) * g) / 2)}; };

/* probability bars for one answer (step 2) */
function probPanel(k, L, bx, toks, p0, r, e, ttl, col) {
  const n = [], cr = {w: 0}, gap = L.nar ? 6 : 12, w = (bx.w - (toks.length - 1) * gap) / toks.length, bh = bx.h - 76;
  n.push(tx(k + 'tt', bx.x, bx.y + 14, ttl, 't-mid', col));
  const base = bx.y + 46 + bh;
  n.push(line(k + 'b', `M${bx.x - 4} ${base}H${bx.x + bx.w + 4}`, 'line', 1.2));
  toks.forEach((s, i) => {
    const p = p0[i] + 0.45 * (1 - p0[i]) * r * e, x = bx.x + i * (w + gap), bw = Math.min(40, w * .7), cx = x + w / 2;
    n.push(fp(`${k}g${i}`, rp(cx - bw / 2, base, bw, -p0[i] * bh, 3), 'x', .18));
    n.push(fp(`${k}p${i}`, rp(cx - bw / 2, base, bw, -p * bh, 3), r ? 'q' : 'x', r ? .85 : .5));
    n.push(tx(`${k}v${i}`, cx, base - p * bh - 7, F(p), 't-sm t-c', r ? 'q' : null));
    n.push(tx(`${k}t${i}`, cx, base + 20, s, 't-mid t-c'));
  });
  return n;
}

/* ---------- steps ---------- */
const steps = [
{title: '把生成看成强化学习', dur: 3200, hold: 2400,
 body: '<p>SFT 和 DPO 都在<b>固定数据</b>上学；RL 让<b>模型自己生成回答</b>，再按奖励调整自己。对应关系：</p><p><b>状态 s<sub>t</sub></b> = prompt + 已生成的前 t 个 token；<b>动作 a<sub>t</sub></b> = 下一个 token（6400 选 1）；<b>策略 π<sub>θ</sub></b> = 语言模型本身；<span class="o">奖励 r</span> 通常只在回答结束时给一次（稀疏奖励）。</p><p>本章的奖励是规则：回答去掉首尾空白后恰好等于「a+b=c」得 1，否则 0，不给部分分（RLVR，可验证奖励）。每个 token 下的概率是示意数字。</p>',
 f: 'J(θ) = E<sub>y∼π<sub>θ</sub>(·|x)</sub> [ r(x, y) ]',
 shapes: [['动作空间', 'vocab_size = 6400'], ['奖励', '每条回答 1 个标量']],
 code: 'def rule_reward(ab, response):\n    a, b = ab\n    return 1.0 if response.strip() == f"{a}+{b}={a + b}" else 0.0',
 draw(L, t) {
  const n = [], nar = L.nar, C = chipsRow(L, 6), ch = nar ? 46 : 54;
  const top = Math.round((L.H - (nar ? 400 : 360)) / 2), pw = Math.min(330, L.W - 2 * L.pad);
  n.push({t: 'box', k: 'pr', x: (L.W - pw) / 2, y: top, w: pw, h: 54, label: '3+4等于多少？', lcls: 't-ttl', sub: 'prompt x', fill: 'x', tint: .07, stroke: 'x'});
  const yc = top + 54 + (nar ? 92 : 86), cur = Math.min(5, Math.floor(t * 6 * 1.05));
  TK.forEach((s, i) => {
    const x = C.x0 + i * (C.w + C.g), a = seg(t, i / 6.3, i / 6.3 + .1);
    n.push({t: 'box', k: 'a' + i, x, y: yc, w: C.w, h: ch, label: s, lcls: nar ? 't-mid' : 't-ttl', fill: 'q', tint: i === cur && t < 1 ? .35 : .12, stroke: 'q', o: a, from: [L.W / 2 - C.w / 2, top + 20]});
    n.push(tx('al' + i, x + C.w / 2, yc + ch + 20, 'a_{' + (i + 1) + '}', 't-sm t-c', null, a));
    n.push(tx('ap' + i, x + C.w / 2, yc + ch + 42, F(PI[i]), 't-sm t-c', 'q', a));
  });
  const sx = C.x0 - 6, sw = Math.max(0, cur) * (C.w + C.g) - C.g + 12;
  n.push(ring('st', sx, yc - 8, cur > 0 ? sw : 12, ch + 16, t < 1 && cur > 0 ? 1 : 0, 'ink2'));
  n.push(tx('stl', L.W / 2, yc - 22, t < 1 ? `状态 s_{${cur + 1}} = prompt + 前 ${cur} 个 token` : '每一步：看状态，选一个 token', 't-sm t-c'));
  n.push(tx('pl', C.x0 - 8, yc + ch + 42, nar ? '' : 'π(a_{t}|s_{t})', 't-sm t-e', 'q'));
  const ry = yc + ch + (nar ? 84 : 82), rw = nar ? 150 : 170;
  n.push({t: 'box', k: 'rw', x: (L.W - rw) / 2, y: ry, w: rw, h: 50, label: 'r = 1', lcls: 't-big sm', sub: '规则判分：完全正确', fill: 'o', tint: .16, stroke: 'o', o: seg(t, .88, 1)});
  n.push(tx('rwl', L.W / 2, ry + 78, '奖励只在回答结束时给一次', 't-sm t-c', null, seg(t, .88, 1)));
  return {nodes: n, ro: t < 1 ? `第 ${cur + 1} 步：策略在 6400 个 token 里选了「${TK[cur].replace('<', '&lt;').replace('>', '&gt;')}」，概率 ${F(PI[cur])}` : '整条回答「3+4=7」生成完毕，规则判为正确：<b>r = 1</b>。中间每一步的奖励都是 0。'};
 }},
{title: '策略梯度：奖励高就推高它的 token', dur: 2600, hold: 2600,
 body: '<p>奖励 r 是个打分器，对 θ 不可导。<b>log-derivative trick</b>（∇π = π∇log π）把梯度变成：采样一个回答，用奖励给它每个 token 的 log 概率加权。</p><p>直觉：<b>奖励高就提高这条回答每个 token 的概率，奖励低就不提高</b>。写成 loss 是 −r·log π(y)，和 SFT 的交叉熵只差一个权重 r，所以说 SFT 是「奖励恒为 1、在专家数据上的策略梯度」。</p><p>问题也在这里：<span class="k">r = 0</span> 的错误回答梯度为 0，既不推高也不压低。下一步的基线解决这个问题。柱高是示意数字。</p>',
 f: '∇<sub>θ</sub>J = E<sub>y∼π<sub>θ</sub></sub> [ r · Σ<sub>t</sub> ∇<sub>θ</sub> log π<sub>θ</sub>(y<sub>t</sub> | x, y<sub>&lt;t</sub>) ]',
 shapes: [['loss', '−r · log π(y)']],
 code: '<span class="c"># notebook 的老虎机例子</span>\ndist = torch.distributions.Categorical(logits=logits)\na = dist.sample((16,))\nadv = r   <span class="c"># use_baseline=False</span>\nloss = -(adv * dist.log_prob(a)).mean()',
 draw(L, t) {
  const e = ease(t), nar = L.nar, n = [];
  const pw = nar ? L.W - 2 * L.pad - 8 : (L.W - 2 * L.pad - 70) / 2, ph = nar ? (L.H - 90) / 2 : L.H - 150;
  const b1 = nar ? {x: L.pad + 4, y: 26, w: pw, h: ph} : {x: L.pad, y: 60, w: pw, h: ph};
  const b2 = nar ? {x: L.pad + 4, y: 26 + ph + 30, w: pw, h: ph} : {x: L.pad + pw + 70, y: 60, w: pw, h: ph};
  n.push(...probPanel('A', L, b1, TK, PI, 1, e, 'y₁ = 3+4=7    r = 1', 'v'));
  n.push(...probPanel('B', L, b2, TKB, PB, 0, e, 'y₂ = 4+3=8    r = 0', 'k'));
  n.push(tx('na', b1.x + b1.w, b1.y + 14, '−r·log π：推高', 't-sm t-e', 'v', seg(t, .2, .6)));
  n.push(tx('nb', b2.x + b2.w, b2.y + 14, 'r = 0：梯度为 0', 't-sm t-e', 'k', seg(t, .2, .6)));
  return {nodes: n, ro: `更新后「3+4=7」的 token 概率：${PI.map((p, i) => F(p + .45 * (1 - p) * e)).join('，')}；「4+3=8」不变。`};
 }},
{title: '基线：减去平均奖励', dur: 3200, hold: 2800,
 body: '<p>notebook 的老虎机：5 个选项，真实奖励整体偏移 +10。没有基线时每次采样都会「提高被选中选项的概率」，只是提高多少不同，梯度又大又吵（梯度范数大约大一个数量级）。</p><p>把 r 换成 <b>A = r − b</b>（b 与动作无关）不改变梯度的期望，但方差小得多。<b>A 叫优势（advantage）</b>：比平均水平好多少。减去均值后，只有比平均好的被提高，比平均差的被压低。</p><p>PPO 用一个 Critic 网络估计 b；<b>GRPO 用同一个 prompt 下多条回答的平均奖励当 b</b>，就是这个思路。</p>',
 f: 'A = r − b, &nbsp; b = mean(r) <span class="n">（这里 = 11.8）</span>',
 shapes: [['true_r', '[1, 2, 3, 2.5, 0.5] + 10'], ['batch', '每步采样 16 次']],
 code: 'r = true_r[a] + torch.randn(16, generator=g)\nadv = r - r.mean() if use_baseline else r   <span class="c"># ★ 唯一区别</span>\nloss = -(adv * dist.log_prob(a)).mean()',
 draw(L, t) {
  const e = ease(t), nar = L.nar, n = [];
  const bx = {x: L.pad + (nar ? 8 : 60), y: nar ? 70 : 64, w: L.W - 2 * L.pad - (nar ? 16 : 120), h: L.H - (nar ? 70 : 64) - (nar ? 110 : 100)};
  const y0 = lerp(bx.y + bx.h, bx.y + bx.h / 2, e), vs = BR.map(r => r - e * BM), mp = Math.max(...vs), mn = Math.min(0, ...vs);
  const k = Math.min(lerp((bx.h - 30) / 14, (bx.h / 2 - 34) / 1.5, e), (y0 - bx.y - 40) / mp, mn < 0 ? (bx.y + bx.h - y0 - 40) / -mn : 1e9);
  n.push(tx('ttl', L.W / 2, nar ? 30 : 32, e < .5 ? '无基线：A = r（全部 > 10）' : '有基线：A = r − mean(r)', 't-mid t-c', e < .5 ? null : 'accent'));
  n.push(line('zl', `M${bx.x} ${y0}H${bx.x + bx.w}`, 'ink2', 1.4));
  n.push(tx('zt', bx.x + bx.w, y0 - 8, 'A = 0', 't-sm t-e', null, seg(e, .6, 1)));
  const cw = bx.w / 5, bw = Math.min(56, cw * .5);
  BR.forEach((r, i) => {
    const v = r - e * BM, cx = bx.x + (i + .5) * cw, top = y0 - v * k, up = v >= 0, col = up ? 'v' : 'k';
    n.push(fp('b' + i, rp(cx - bw / 2, y0, bw, -v * k, 4), e < .5 ? 'x' : col, e < .5 ? .55 : .9));
    n.push(arrow('ar' + i, cx, up ? top - 6 : top + 6, up ? top - 30 : top + 30, col));
    n.push(tx('vl' + i, cx + bw / 2 + 4, up ? top + 14 : top - 6, F(v, 1), 't-sm', null));
    n.push(tx('nm' + i, cx, L.H - (nar ? 62 : 56), '选项 ' + (i + 1), 't-sm t-c'));
    n.push(tx('ad' + i, cx, L.H - (nar ? 40 : 34), (up ? '↑' : '↓'), 't-mid t-c', col));
  });
  return {nodes: n, ro: `mean(r) = ${F(BM, 1)}；A = [${BR.map(r => F(r - e * BM, 1)).join(', ')}]${e > .5 ? '：选项 3（奖励最高）被提高最多，选项 1、5 被压低' : '：全部为正，每个被选中的选项都会被提高'}`};
 }},
{title: 'PPO：重要性采样比 ρ', dur: 2800, hold: 2600,
 body: '<p>生成（rollout）很贵，PPO 希望<b>同一批数据更新多次</b>（官方 ppo_update_iters = 2）。但更新一次后策略就变了，数据不再是当前策略采的。</p><p>用<b>重要性采样</b>修正：每个 token 乘上 <b>ρ = π<sub>θ</sub> / π<sub>old</sub></b>，代码里写成 exp(新 log 概率 − 旧 log 概率)。灰柱是采样时的 π<sub>old</sub>，蓝柱是更新后的 π<sub>θ</sub>（示意数字）。</p><p>ρ 离 1 越远，这个修正越不可靠。图里「4」这个 token 的 ρ 已经超过 1 + ε = 1.2，下一步的 clip 就是为它准备的。</p>',
 f: 'ρ<sub>t</sub> = π<sub>θ</sub>(a<sub>t</sub>|s<sub>t</sub>) / π<sub>old</sub>(a<sub>t</sub>|s<sub>t</sub>) = exp(log π<sub>θ</sub> − log π<sub>old</sub>)',
 shapes: [['old_resp_logp', '[B, R]，rollout 时记下，no_grad'], ['ratio', '[B, R]']],
 code: '<span class="c"># train_ppo.py 的更新逻辑（按教程描述整理）</span>\nlog_ratio = new_logp - old_logp\nratio = torch.exp(log_ratio)\napprox_kl = 0.5 * (log_ratio ** 2).mean()\n<span class="c"># 超过 early_stop_kl = 0.25 就提前停止本轮更新</span>',
 draw(L, t) {
  const e = ease(t), nar = L.nar, n = [];
  const bx = {x: L.pad + (nar ? 4 : 40), y: nar ? 60 : 56, w: L.W - 2 * L.pad - (nar ? 8 : 80), h: L.H - (nar ? 60 : 56) - (nar ? 130 : 110)};
  const gap = nar ? 6 : 16, w = (bx.w - 5 * gap) / 6, base = bx.y + bx.h, sc = bx.h - 30;
  n.push(tx('ttl', L.W / 2, nar ? 26 : 30, '回答「3+4=7」每个 token 的概率', 't-mid t-c'));
  n.push(dotN('lg1', L.W / 2 - (nar ? 110 : 130), nar ? 44 : 48, 6, 'x', .45));
  n.push(tx('lg1t', L.W / 2 - (nar ? 100 : 120), nar ? 49 : 53, 'π_{old}（采样时）', 't-sm'));
  n.push(dotN('lg2', L.W / 2 + (nar ? 18 : 30), nar ? 44 : 48, 6, 'q'));
  n.push(tx('lg2t', L.W / 2 + (nar ? 28 : 40), nar ? 49 : 53, 'π_{θ}（更新后）', 't-sm'));
  n.push(line('bl', `M${bx.x - 4} ${base}H${bx.x + bx.w + 4}`, 'line', 1.2));
  TK.forEach((s, i) => {
    const x = bx.x + i * (w + gap), bw = Math.min(30, w * .4), pn = lerp(PI[i], PN[i], e), rho = pn / PI[i], hot = rho > 1 + EPS + 1e-9;
    n.push(fp('o' + i, rp(x + w / 2 - bw - 2, base, bw, -PI[i] * sc, 3), 'x', .45));
    n.push(fp('n' + i, rp(x + w / 2 + 2, base, bw, -pn * sc, 3), 'q'));
    n.push(tx('t' + i, x + w / 2, base + 22, s, 't-mid t-c'));
    n.push(tx('r' + i, x + w / 2, base + 50, F(rho), 't-mid t-c', hot ? 'k' : 'ink2'));
  });
  n.push(tx('rl', bx.x + bx.w / 2, base + 78, 'ρ = π_{θ} / π_{old}（红色 = 超出 [0.8, 1.2]）', 't-sm t-c'));
  return {nodes: n, ro: `「4」：ρ = ${F(lerp(PI[2], PN[2], e))} / ${F(PI[2])} = <b>${F(lerp(PI[2], PN[2], e) / PI[2])}</b>；「7」：ρ = ${F(lerp(PI[4], PN[4], e) / PI[4])}`};
 }},
{title: 'PPO clip：取 min 的悲观下界', dur: 5200, hold: 2600,
 body: '<p>PPO 的目标是 <b>min(ρA, clip(ρ, 1−ε, 1+ε)·A)</b>，ε = 0.2。两张图是 A &gt; 0 和 A &lt; 0 时它随 ρ 的变化，点在沿 ρ 移动。</p><p><span class="v">A &gt; 0（好动作）</span>：概率提高到 1.2 倍后目标变平，<b>梯度为 0，不再继续提高</b>。<span class="k">A &lt; 0（坏动作）</span>：概率降到 0.8 倍后不再继续降。取 min 是悲观估计：只裁掉对自己有利的部分，对自己不利的照常惩罚。</p><p>面试加分点：MiniMind 的 GRPO 每批 rollout <b>只更新一次</b>，old_per_token_logps 就是同一份权重算的，所以 ratio ≡ 1，clip 从不触发（notebook 实测偏离 1 的最大值为 0）。</p>',
 f: 'L<sup>CLIP</sup> = E[ min( ρ<sub>t</sub>A<sub>t</sub>, clip(ρ<sub>t</sub>, 1−ε, 1+ε)·A<sub>t</sub> ) ]',
 shapes: [['clip_epsilon', '0.2（PPO 官方默认）'], ['GRPO epsilon', '0.2（教程实验，loss_type=grpo 时用）']],
 code: '<span class="c"># train_grpo.py，loss_type == "grpo"</span>\nclipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)\nper_token_loss = -(torch.min(ratio * advantages.unsqueeze(1),\n                  clipped_ratio * advantages.unsqueeze(1))\n                  - args.beta * per_token_kl)',
 draw(L, t) {
  const nar = L.nar, n = [], rho = lerp(.4, 1.7, t < 1 ? t : 1);
  const clip = r => Math.max(1 - EPS, Math.min(1 + EPS, r));
  const pw = nar ? L.W - 2 * L.pad - 52 : (L.W - 2 * L.pad - 150) / 2, ph = nar ? (L.H - 150) / 2 : L.H - 160;
  [[1, 'v', 'A > 0：好动作'], [-1, 'k', 'A < 0：坏动作']].forEach(([A, col, ttl], i) => {
    const bx = nar ? {x: L.pad + 40, y: 44 + i * (ph + 66), w: pw, h: ph} : {x: L.pad + 40 + i * (pw + 90), y: 70, w: pw, h: ph};
    const yr = A > 0 ? [0, 2] : [-2, 0];
    const P = plot('p' + i, bx, [.3, 1.8], yr, {xt: [.5, .8, 1, 1.2, 1.5], xf: v => F(v, 1), yt: A > 0 ? [1, 2] : [-2, -1], yf: v => F(v, 0), xn: 'ρ'});
    n.push(fp('band' + i, `M${P.X(.8)} ${bx.y}H${P.X(1.2)}V${bx.y + bx.h}H${P.X(.8)}Z`, 'accent', .07));
    n.push(...P.n);
    n.push(tx('tt' + i, bx.x + bx.w / 2, bx.y - 14, ttl, 't-mid t-c', col));
    const f1 = r => r * A, f2 = r => Math.min(r * A, clip(r) * A);
    n.push(line('d' + i, curveD(f1, .3, 1.8, P.X, P.Y, 2), 'ink2', 1.6, 1, true));
    n.push(line('c' + i, curveD(f2, .3, 1.8, P.X, P.Y, 150), col, 3.5));
    const flat = A > 0 ? rho > 1 + EPS : rho < 1 - EPS;
    n.push(dotN('pt' + i, P.X(rho), P.Y(f2(rho)), 8, flat ? 'ink2' : col));
    if (A > 0) n.push(tx('fl' + i, P.X(1.21), P.Y(1.2) + 22, '> 1+ε：梯度 0', 't-sm', col));
    else n.push(tx('fl' + i, P.X(.33), P.Y(-.8) + 22, '< 1−ε：梯度 0', 't-sm', col));
    if (i === 0) {
      n.push(line('lgd', `M${P.X(.36)} ${P.Y(1.85)}h22`, 'ink2', 1.6, 1, true));
      n.push(tx('lgdt', P.X(.36) + 28, P.Y(1.85) + 5, 'ρ·A（不裁剪）', 't-sm'));
      n.push(line('lgc', `M${P.X(.36)} ${P.Y(1.6)}h22`, 'v', 3.5));
      n.push(tx('lgct', P.X(.36) + 28, P.Y(1.6) + 5, 'min(ρA, clip(ρ)·A)', 't-sm'));
    }
  });
  const c = Math.max(.8, Math.min(1.2, rho));
  return {nodes: n, ro: `ρ = <b>${F(rho)}</b>：A = +1 时目标 = min(${F(rho)}, ${F(c)}) = ${F(Math.min(rho, c))}${rho > 1.2 ? '（被裁，梯度 0）' : ''}；A = −1 时 = min(${F(-rho)}, ${F(-c)}) = ${F(Math.min(-rho, -c))}${rho < .8 ? '（被裁，梯度 0）' : ''}`};
 }},
{title: 'Critic 与 GAE：把奖励分到每个 token', dur: 5000, hold: 2600,
 body: '<p>PPO 的优势来自一个 <span class="o">Critic（价值网络）</span>：MiniMind 主干 + 一个输出 1 维的 value_head，给每个位置预测 V(s<sub>t</sub>)，即「从这里开始最终能拿多少奖励」。</p><p>奖励只放在最后一个 token 上。TD 误差 <b>δ<sub>t</sub> = r<sub>t</sub> + γV(s<sub>t+1</sub>) − V(s<sub>t</sub>)</b>，GAE 从后往前累加：A<sub>t</sub> = δ<sub>t</sub> + γλ·A<sub>t+1</sub>。MiniMind 用 γ = 1.0、λ = 0.95。</p><p>V 是 notebook 里那个假想的 Critic：抄对第二个加数「4」之后它觉得「稳了」（0.3 → 0.8），所以「4」的 δ 最大，这就是 <b>credit assignment（功劳分配）</b>。λ = 0 只看一步、依赖 Critic；λ = 1 等于「最终回报 − V」。</p>',
 f: 'δ<sub>t</sub> = r<sub>t</sub> + γV<sub>t+1</sub> − V<sub>t</sub>, &nbsp; A<sub>t</sub> = Σ<sub>l</sub> (γλ)<sup>l</sup> δ<sub>t+l</sub>',
 shapes: [['old_resp_values', '[B, R]'], ['advantages', '[B, R]，之后再白化'], ['returns', 'advantages + values（Critic 的回归目标）']],
 code: 'for t in reversed(range(gen_len)):\n    nv = old_resp_values[:, t + 1] if t &lt; gen_len - 1 else 0.0\n    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]\n    lastgaelam = delta + args.gamma * args.lam * lastgaelam\n    advs_rev.append(lastgaelam)\nadvantages = torch.stack(advs_rev[::-1], dim=1)\nreturns = advantages + old_resp_values',
 draw(L, t) {
  const nar = L.nar, n = [], lw = nar ? 50 : 90, gap = nar ? 6 : 14;
  const x0 = L.pad + lw, w = (L.W - 2 * L.pad - lw - 5 * gap) / 6;
  const done = t >= 1 ? 6 : Math.floor(t * 6), cur = 5 - Math.min(5, done);
  const rowsH = L.H - (nar ? 150 : 130), top = nar ? 44 : 40;
  const rV = {y: top, h: rowsH * .3}, rR = {y: top + rowsH * .34, h: 24}, rD = {y: top + rowsH * .44, h: rowsH * .22}, rA = {y: top + rowsH * .72, h: rowsH * .26};
  const rows = [['V(s_{t})', rV, 'o'], ['δ_{t}', rD, 's'], ['A_{t}', rA, 'q']];
  rows.forEach(([nm, R, c], ri) => {
    n.push(tx('rn' + ri, L.pad, R.y + R.h / 2 + 6, nm, 't-big sm', c));
    n.push(line('rb' + ri, `M${x0 - 4} ${R.y + R.h}H${L.W - L.pad}`, 'line', 1.2));
  });
  n.push(tx('rnr', L.pad, rR.y + 17, 'r_{t}', 't-big sm', 'o'));
  const sc = Math.max(rV.h, rA.h);
  TK.forEach((s, i) => {
    const x = x0 + i * (w + gap), cx = x + w / 2, bw = Math.min(44, w * .62), on = i >= 6 - done;
    n.push(fp('v' + i, rp(cx - bw / 2, rV.y + rV.h, bw, -GV[i] * rV.h, 3), 'o', .85));
    n.push(tx('vv' + i, cx, rV.y + rV.h - GV[i] * rV.h - 6, F(GV[i], 1), 't-sm t-c'));
    n.push(tx('rr' + i, cx, rR.y + 17, String(GR[i]), 't-mid t-c', GR[i] ? 'o' : 'ink2'));
    n.push(fp('d' + i, rp(cx - bw / 2, rD.y + rD.h, bw, -(on ? DEL[i] : 0) / .72 * rD.h, 3), 's', on ? .85 : 0));
    n.push(tx('dv' + i, cx, rD.y + rD.h - (on ? DEL[i] : 0) / .72 * rD.h - 6, on ? F(DEL[i], 2) : '', 't-sm t-c', 's'));
    n.push(fp('a' + i, rp(cx - bw / 2, rA.y + rA.h, bw, -(on ? GAE[i] : 0) / .75 * (rA.h - 16), 3), 'q', on ? .85 : 0));
    n.push(tx('av' + i, cx, rA.y + rA.h - (on ? GAE[i] : 0) / .75 * (rA.h - 16) - 6, on ? F(GAE[i], 2) : '', 't-sm t-c', 'q'));
    n.push(tx('tk' + i, cx, rA.y + rA.h + 22, s, 't-mid t-c'));
  });
  const hx = x0 + cur * (w + gap);
  n.push(ring('hl', hx - 4, rD.y - 22, w + 8, rA.y + rA.h - rD.y + 26, t < 1 ? 1 : 0));
  n.push(tx('dir', L.W / 2, L.H - (nar ? 34 : 30), '← GAE 从最后一个 token 往前算（γ = 1, λ = 0.95）', 't-sm t-c'));
  const i = cur, nv = i < 5 ? GV[i + 1] : 0;
  return {nodes: n, ro: t >= 1 ? `A = [${GAE.map(v => F(v)).join(', ')}]。对照 notebook：λ = 0 时 A = δ = [${DEL.map(v => F(v, 1)).join(', ')}]，λ = 1 时 A = 1 − V。`
    : `t = ${i + 1}「${TK[i].replace('<', '&lt;').replace('>', '&gt;')}」：δ = ${GR[i]} + ${F(nv, 1)} − ${F(GV[i], 1)} = <b>${F(DEL[i])}</b>；A = δ + 0.95 × ${i < 5 ? F(GAE[i + 1], 3) : '0'} = <b>${F(GAE[i], 3)}</b>`};
 }},
{title: 'GRPO：一个问题采样 G = 6 个回答', dur: 3200, hold: 2600,
 body: '<p>GRPO（DeepSeekMath 提出）的观察：Critic 难训、占显存，而 LLM 的奖励本来就只在最后给一次。那就<b>对同一个 prompt 采样 G 条回答，让它们互相比较</b>。</p><p>MiniMind 默认 <b>num_generations = 6</b>，temperature = 0.8。rollout 引擎用 <b>repeat_interleave</b> 把每个 prompt 复制 G 份，同一 prompt 的回答相邻，之后 view(-1, G) 正好一行一组。</p><p>右边 6 条回答是 notebook 里 SFT 模型对「3+4等于多少？」的真实采样：只有 1 条完全正确，「4+3=7」虽然结果对，但没照抄题目，规则判 0 分。</p>',
 f: 'prompt [B, P] → repeat_interleave(G) → [B·G, P] → 采样 → B·G 条回答',
 shapes: [['num_generations G', '6'], ['completions', '[B·G, R]'], ['rewards', '[B·G]']],
 code: 'output_ids = model.generate(\n    input_ids=prompt_ids.repeat_interleave(num_generations, dim=0),\n    attention_mask=attention_mask.repeat_interleave(num_generations, dim=0),\n    max_new_tokens=max_new_tokens, do_sample=True,\n    temperature=temperature, ...).clone()',
 draw(L, t) {
  const nar = L.nar, n = [];
  const rh = nar ? 48 : 52, gy = nar ? 10 : 12, aw = nar ? 130 : 150, bw = nar ? 92 : 110;
  const listH = 6 * rh + 5 * gy;
  let px, py, pw = nar ? Math.min(300, L.W - 2 * L.pad) : Math.min(240, L.W * .28), lx, ly;
  if (nar) { py = Math.round((L.H - listH - 140) / 2); px = (L.W - pw) / 2; ly = py + 130; lx = (L.W - aw - bw - 16) / 2; }
  else { lx = L.W * .52; ly = (L.H - listH) / 2; px = L.pad + 20; py = L.H / 2 - 32; }
  n.push({t: 'box', k: 'pr', x: px, y: py, w: pw, h: 64, label: '3+4等于多少？', lcls: 't-ttl', sub: 'prompt × 6（repeat_interleave）', fill: 'x', tint: .07, stroke: 'x'});
  ANS.forEach((a, i) => {
    const y = ly + i * (rh + gy), ap = seg(t, i * .1, i * .1 + .25), rp2 = seg(t, .6 + i * .05, .75 + i * .05);
    const d = nar ? `M${L.W / 2} ${py + 68}L${L.W / 2} ${ly - 12}` : `M${px + pw + 4} ${py + 32}C${lx - 60} ${py + 32},${lx - 70} ${y + rh / 2},${lx - 8} ${y + rh / 2}`;
    if (!nar) n.push({t: 'path', k: 'f' + i, d, cls: 'arr', mk: 'ink2', o: ap});
    n.push({t: 'box', k: 'an' + i, x: lx, y, w: aw, h: rh, label: a, lcls: 't-ttl', fill: 'q', tint: .1, stroke: 'q', o: ap, from: [px + pw / 2 - aw / 2, py]});
    n.push({t: 'box', k: 'rw' + i, x: lx + aw + 16, y: y + 6, w: bw, h: rh - 12, label: 'r = ' + RW[i], lcls: 't-mid', fill: 'o', tint: RW[i] ? .4 : .06, stroke: 'o', o: rp2});
  });
  if (nar) {
    n.push({t: 'path', k: 'f0', d: `M${L.W / 2} ${py + 68}L${L.W / 2} ${ly - 30}`, cls: 'arr', mk: 'ink2', o: seg(t, 0, .2)});
    n.push(tx('fl', L.W / 2 + 8, py + 90, '采样 6 次，temperature = 0.8', 't-sm', null, seg(t, 0, .2)));
  } else n.push(tx('fl', px + pw / 2, py + 96, '采样 6 次，temperature = 0.8', 't-sm t-c', null, seg(t, 0, .2)));
  n.push(tx('rh', lx + aw + 16 + bw / 2, ly - 12, '规则奖励', 't-sm t-c', 'o', seg(t, .6, .8)));
  return {nodes: n, ro: t >= 1 ? '6 条回答的奖励：[1, 0, 0, 0, 0, 0]。「4+3=7」结果正确但抄错了题，严格规则下得 0 分。' : ''};
 }},
{title: '组内标准化：奖励 → 优势', dur: 5200, hold: 2800,
 body: '<p>同一组的 6 个奖励先减组内均值，再除以组内标准差：<b>A<sub>i</sub> = (r<sub>i</sub> − mean) / (std + 1e-4)</b>。均值就是基线，不需要 Critic。</p><p>这组只有 1 条答对：mean = 1/6 ≈ 0.17，std ≈ 0.37（<b>unbiased=False</b>，即除以 G 而不是 G − 1）。答对的那条优势 <b>+2.24</b>，其余 5 条各 <b>−0.45</b>，和 notebook 打印的完全一致。</p><p>除以 std 让不同难度的 prompt 优势尺度一致：越稀有的正确答案拿到越大的正优势。</p>',
 f: 'A<sub>i</sub> = ( r<sub>i</sub> − mean(r<sub>1..G</sub>) ) / ( std(r<sub>1..G</sub>) + 10<sup>−4</sup> )',
 shapes: [['grouped_rewards', '[B, G]'], ['advantages', '[B·G]']],
 code: 'grouped_rewards = rewards.view(-1, args.num_generations)\nmean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)\nstd_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)\nadvantages = (rewards - mean_r) / (std_r + 1e-4)',
 draw(L, t) {
  const nar = L.nar, n = [], ph1 = ease(seg(t, .3, .55)), ph2 = ease(seg(t, .65, .9));
  const bx = {x: L.pad + (nar ? 4 : 40), y: nar ? 66 : 70, w: L.W - 2 * L.pad - (nar ? 8 : 80), h: L.H - (nar ? 66 : 70) - (nar ? 96 : 90)};
  const yr = [-.8, 2.5], Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h, cw = bx.w / G, bw = Math.min(50, cw * .58);
  const val = RW.map((r, i) => { const c = r - ph1 * MU; return ph2 > 0 ? lerp(c, ADVS[i], ph2) : c; });
  const stage = ph2 > .5 ? 2 : ph1 > .5 ? 1 : 0;
  n.push(tx('ttl', L.W / 2, nar ? 30 : 34, ['奖励 r', 'r − mean', '(r − mean) / (std + 1e-4)'][stage], 't-big sm t-c', ['o', 'ink', 'accent'][stage]));
  n.push(line('z', `M${bx.x} ${Y(0)}H${bx.x + bx.w}`, 'ink2', 1.4));
  n.push(tx('zl', bx.x + bx.w, Y(0) - 8, '0', 't-sm t-e'));
  const my = Y(MU * (1 - ph1));
  n.push(line('mu', `M${bx.x} ${my}H${bx.x + bx.w}`, 'o', 1.6, 1 - seg(t, .45, .6), true));
  n.push(tx('mul', bx.x + bx.w, my - 8, 'mean = ' + F(MU), 't-sm t-e', 'o', stage === 0 && t > .1 ? 1 : 0));
  ANS.forEach((a, i) => {
    const v = val[i], cx = bx.x + (i + .5) * cw, col = stage === 0 ? 'o' : v >= 0 ? 'v' : 'k';
    n.push(fp('b' + i, rp(cx - bw / 2, Y(0), bw, Y(v) - Y(0), 4), col, .9));
    n.push(tx('bv' + i, cx, v >= 0 ? Y(v) - 8 : Y(v) + 20, stage === 0 ? String(RW[i]) : P1(v), 't-sm t-c', col));
    n.push(tx('ba' + i, cx, L.H - (nar ? 56 : 50), a, nar ? 't-sm t-c' : 't-mid t-c'));
  });
  n.push(tx('ft', L.W / 2, L.H - (nar ? 24 : 18), stage === 2 ? 'std = ' + F(SD, 3) + '（unbiased=False）' : '', 't-sm t-c'));
  return {nodes: n, ro: `mean = ${F(MU, 3)}，std = ${F(SD, 4)}；A = [${ADVS.map(v => P1(v)).join(', ')}]`};
 }},
{title: '优势广播到每个 token', dur: 2600, hold: 2800,
 body: '<p>GRPO 没有逐 token 的价值估计：<b>一条回答的每个 token 都用同一个 A<sub>i</sub></b>（advantages.unsqueeze(1) 广播成 [B·G, R]）。答对的那行全是 +2.24，其余行全是 −0.45。</p><p>回答在第一个 &lt;|im_end|&gt; 处截止，completion_mask 把之后的 token 排除。loss 先在每条回答内<b>按 token 平均</b>，再对 batch 平均（原版 GRPO 的做法；Dr.GRPO、DAPO 指出这会带来长度偏置）。</p><p>MiniMind 默认 <b>loss_type = cispo</b>：把重要性权重截断后 detach，乘在 A·log π 上，被截断的 token 仍有梯度。因为 ratio ≡ 1，这里 GRPO 和 CISPO 的梯度完全一样，都是 A·∇log π。</p>',
 f: 'L = −(1/G) Σ<sub>i</sub> (1/|y<sub>i</sub>|) Σ<sub>t</sub> [ min(ρA<sub>i</sub>, clip(ρ)A<sub>i</sub>) − β·KL<sub>t</sub> ]',
 shapes: [['advantages.unsqueeze(1)', '[B·G, 1] → 广播到 [B·G, R]'], ['completion_mask', '[B·G, R]，到第一个 eos 为止']],
 code: 'if args.loss_type == "cispo":\n    clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()\n    per_token_loss = -(clamped_ratio * advantages.unsqueeze(1)\n                       * per_token_logps - args.beta * per_token_kl)\npolicy_loss = ((per_token_loss * completion_mask).sum(dim=1)\n               / completion_mask.sum(dim=1).clamp(min=1)).mean()',
 draw(L, t) {
  const nar = L.nar, n = [], RL = nar ? 56 : 76;
  const cs = Math.min(nar ? 48 : 58, (L.W - 2 * L.pad - RL - (nar ? 8 : 120)) / 6, (L.H - 170) / 6);
  const x0 = Math.round((L.W - (RL + 6 * cs + (nar ? 0 : 110))) / 2) + RL, y0 = Math.round((L.H - 6 * cs - 110) / 2) + 40;
  const cols = t >= 1 ? 6 : Math.floor(t * 6.5);
  const D = ADVS.map(a => Array(6).fill(a));
  n.push({t: 'mat', k: 'A', x: x0, y: y0, data: D, cs, kind: 'v', name: 'A', label: '', shape: '', rl: ANS, cl: TK, vmax: 2.3, vis: (i, j) => j < cols});
  n.push(tx('ct', x0 + 3 * cs, y0 - 36, '每列 = 回答里的一个 token 位置', 't-sm t-c'));
  if (!nar) {
    ANS.forEach((a, i) => n.push(tx('ra' + i, x0 + 6 * cs + 16, y0 + (i + .5) * cs + 5, 'A = ' + P1(ADVS[i]), 't-sm', ADVS[i] > 0 ? 'v' : 'k', seg(t, .1, .3))));
  }
  n.push(tx('nt', L.W / 2, y0 + 6 * cs + 34, 'advantages.unsqueeze(1)：一行一个值，广播到整条回答', 't-sm t-c'));
  n.push(tx('nt2', L.W / 2, y0 + 6 * cs + 58, '绿 = 正优势（推高）  灰 = 负优势（压低）', 't-sm t-c'));
  return {nodes: n, ro: `per_token_loss = −(A<sub>i</sub> · log π<sub>θ</sub>(y<sub>i,t</sub>) − β·KL<sub>t</sub>)；「3+4=7」6 个位置都乘 +2.24，其余 5 条都乘 −0.45`};
 }},
{title: 'KL 惩罚：k3 估计器', dur: 4000, hold: 2600,
 body: '<p>和 DPO 推导里一样，RL 目标带一个 KL 项，把模型拴在 SFT 参考模型附近。逐 token 的 KL(π<sub>θ</sub>‖π<sub>ref</sub>) 只能用采样估计，记 log r = log π<sub>ref</sub> − log π<sub>θ</sub>：</p><p><b>k1 = −log r</b> 无偏但方差大，单个值可能为负；<span class="s"><b>k3 = r − 1 − log r</b></span> 无偏、<b>恒 ≥ 0</b>、方差小。MiniMind 的 PPO 和 GRPO 都用 k3。右边是 notebook 用 2 万个样本验证的结果。</p><p>系数：GRPO 的 <b>beta = 0.1</b> 直接加在 loss 上；PPO 是 kl_coef = 0.02。InstructGPT 式 PPO 则把 KL 加进每个 token 的奖励里，经 GAE 传播。</p>',
 f: 'k3 = e<sup>log r</sup> − 1 − log r, &nbsp; log r = log π<sub>ref</sub> − log π<sub>θ</sub>',
 shapes: [['per_token_kl', '[B·G, R]'], ['beta（GRPO）', '0.1'], ['kl_coef（PPO）', '0.02']],
 code: 'kl_div = ref_per_token_logps - per_token_logps\nper_token_kl = torch.exp(kl_div) - kl_div - 1   <span class="c"># k3</span>',
 draw(L, t) {
  const nar = L.nar, n = [], u = lerp(-1.6, 1.6, ease(t));
  const k1 = v => -v, k3 = v => Math.exp(v) - 1 - v;
  const bx = nar ? {x: L.pad + 36, y: 42, w: L.W - 2 * L.pad - 48, h: L.H * .5} : {x: L.pad + 40, y: 50, w: L.W * .5, h: L.H - 130};
  const P = plot('kl', bx, [-2, 2], [-2, 4.5], {xt: [-2, -1, 0, 1, 2], xf: v => F(v, 0), yt: [-2, 0, 2, 4], yf: v => F(v, 0), xn: 'log r', xAxisAt: 0});
  n.push(...P.n);
  n.push(line('c1', curveD(k1, -2, 2, P.X, P.Y, 2), 'x', 2.2, 1, true));
  n.push(line('c3', curveD(k3, -2, 2, P.X, P.Y), 's', 3.5));
  n.push(dotN('d3', P.X(u), P.Y(k3(u)), 8, 's'));
  n.push(dotN('d1', P.X(u), P.Y(k1(u)), 6, 'x', .8));
  n.push(tx('l3', P.X(-.3), P.Y(3.7), 'k3 = r − 1 − log r（恒 ≥ 0）', 't-sm', 's'));
  n.push(tx('l1', P.X(-1.9), P.Y(-1.2), 'k1 = −log r', 't-sm', 'x'));
  n.push(tx('l1b', P.X(-1.9), P.Y(-1.2) + 18, '右半边为负', 't-sm', 'x'));
  /* stats table from the notebook */
  const rows = [['', '均值', '标准差', '最小值'], ['k1', '0.0475', '0.310', '−0.41'], ['k2', '0.0492', '0.026', '0.00'], ['k3', '0.0506', '0.032', '0.00']];
  const tw = nar ? L.W - 2 * L.pad : L.W * .36, tx0 = nar ? L.pad : L.W - L.pad - tw, ty = nar ? bx.y + bx.h + 60 : L.H / 2 - 70, cw = tw / 4, rh = nar ? 26 : 30;
  n.push(tx('tt', tx0 + tw / 2, ty - 14, '真实 KL = 0.0504（2 万个样本）', 't-sm t-c'));
  rows.forEach((r, i) => r.forEach((c, j) => n.push(tx(`tb${i}${j}`, tx0 + (j + .5) * cw, ty + 18 + i * rh, c, i === 0 ? 't-sm t-c' : 't-mid t-c', i === 3 ? 's' : i === 1 && j === 3 ? 'k' : null))));
  n.push(line('tl', `M${tx0} ${ty + 26}H${tx0 + tw}`, 'line', 1));
  n.push(ring('th', tx0 - 2, ty + 2 + 3 * rh - 4, tw + 4, rh + 2, 1, 's'));
  return {nodes: n, ro: `log r = ${F(u)}：k3 = e<sup>${F(u)}</sup> − 1 − (${F(u)}) = <b>${F(k3(u), 3)}</b> ≥ 0；k1 = ${F(k1(u), 2)}`};
 }},
{title: '全对或全错：优势为 0，没有梯度', dur: 3200, hold: 3200,
 body: '<p>如果一组 G 条回答<b>奖励完全相同</b>（全对或全错），std = 0，每个优势都是 0 / (0 + 1e-4) = 0。这组 prompt 白白生成了 6 条回答，<b>对训练毫无贡献</b>。</p><p>notebook 记录的「奖励不全相同的组的比例」在 50 步时约 0.61，300 步时约 0.84：一直有一部分组没有梯度。学习率放大到 1e-3 时更糟：模型开始系统性抄错题，采样奖励几乎全是 0，<b>绝大多数组优势为 0，梯度消失</b>，150 步内没能爬回来。</p><p>对策：DAPO 的<b>动态采样</b>（过滤这些组、补采新 prompt）、让数据难度匹配模型能力、增大 G、或给部分分。下面三组里后两组是示意。</p>',
 f: 'std(r<sub>1..G</sub>) = 0 &nbsp;⇒&nbsp; A<sub>i</sub> = 0 &nbsp;⇒&nbsp; 梯度 = 0',
 shapes: [['有效组比例', 'notebook：0.61（第 50 步）→ 0.84（第 300 步）']],
 code: '<span class="c"># 教程记录的指标</span>\nlog["nonzero_groups"].append(\n    (grouped_rewards.std(dim=1) &gt; 0).float().mean().item())',
 draw(L, t) {
  const nar = L.nar, n = [];
  const GS = [['3+4等于多少？', RW, '有梯度'], ['0+1等于多少？', [0, 0, 0, 0, 0, 0], '全错'], ['5+2等于多少？', [1, 1, 1, 1, 1, 1], '全对']];
  const pw = nar ? L.W - 2 * L.pad : (L.W - 2 * L.pad - 40) / 3, ph = nar ? (L.H - 40) / 3 - 8 : Math.min(L.H - 70, 400);
  GS.forEach(([q, r, tag], gi) => {
    const px = nar ? L.pad : L.pad + gi * (pw + 20), py = nar ? 16 + gi * (ph + 12) : Math.round((L.H - ph) / 2), a = seg(t, gi * .2, gi * .2 + .4);
    const A = advOf(r), dead = A.every(v => Math.abs(v) < 1e-9);
    n.push({t: 'box', k: 'g' + gi, x: px, y: py, w: pw, h: ph, rx: 12, label: '', fill: dead ? 'x' : 'v', tint: dead ? .03 : .05, stroke: dead ? null : 'v', o: .3 + .7 * a});
    n.push(tx('q' + gi, px + 12, py + 24, q, 't-mid', null, .3 + .7 * a));
    n.push(tx('tg' + gi, px + pw - 12, py + 24, dead ? 'std = 0' : 'std = ' + F(stdP(r), 2), 't-sm t-e', dead ? 'k' : 'v', a));
    const dy = py + (nar ? 46 : 58), dw = (pw - 24) / 6;
    r.forEach((v, i) => n.push(dotN(`rd${gi}${i}`, px + 12 + (i + .5) * dw, dy, nar ? 8 : 10, v ? 'o' : 'line', a)));
    n.push(tx('rl' + gi, px + 12, dy + (nar ? 26 : 32), '奖励：' + r.join(' '), 't-sm', null, a));
    const by = py + (nar ? 84 : 118), bh = ph - (nar ? 84 : 118) - (nar ? 12 : 60), z = by + bh * (2.3 / 2.8);
    n.push(line('z' + gi, `M${px + 12} ${z}H${px + pw - 12}`, 'ink2', 1.2, a));
    const b = seg(t, .55, .85);
    A.forEach((v, i) => {
      const cx = px + 12 + (i + .5) * dw, bw = Math.min(26, dw * .55), hh = v * b * bh / 2.8;
      n.push(fp(`ab${gi}${i}`, rp(cx - bw / 2, z, bw, -hh, 3), v >= 0 ? 'v' : 'k', a));
    });
    if (dead) n.push(tx('dd' + gi, px + pw / 2, z - (nar ? 14 : 30), 'A 全为 0 → 无梯度', 't-mid t-c', 'k', b));
    else n.push(tx('dd' + gi, px + pw - 14, z - (nar ? 26 : 60), 'A = +2.24 / −0.45', 't-sm t-e', 'v', b));
  });
  return {nodes: n, ro: '只有第一组产生梯度。notebook：lr = 1e-3 时「3+4」被答成「4+3=8」，采样奖励几乎全为 0，组组优势为 0，模型再也学不回来。'};
 }},
{title: '显存账：PPO 4 个模型 vs GRPO', dur: 2200, hold: 4000,
 body: '<p><b>PPO</b> 一次迭代要 4 个模型：<span class="q">Actor</span>（训练）、<span class="o">Critic</span>（训练，同样是一个 MiniMind 主干）、Reference（冻结）、<span class="s">Reward Model</span>（冻结）。两个要训练的模型还各带一份 AdamW 优化器状态。</p><p><b>GRPO</b> 扔掉了 Critic：Policy + Reference + 奖励。奖励可以是奖励模型（官方用 InternLM2-1.8B-Reward），也可以是规则；本章玩具实验用规则，<b>只需要 2 个模型</b>。代价是每个 prompt 要多采样 G 条回答。</p><p>notebook 全流程对比（训练用的问法）：SFT <b>66%</b> → DPO <b>84%</b> → GRPO <b>92%</b>。换一种 RL 没见过的问法，GRPO 是 67%，DPO 是 75%：RL 只在它采样到的 prompt 分布上优化。</p>',
 f: 'PPO：Actor + Critic + Ref + RM &nbsp; vs &nbsp; GRPO：Policy + Ref (+ RM 或规则)',
 shapes: [['PPO lr / critic lr', '3e-7 / 5e-7'], ['GRPO lr', '3e-7'], ['GRPO G / beta', '6 / 0.1']],
 code: 'class CriticModel(MiniMindForCausalLM):\n    def __init__(self, params):\n        super().__init__(params)\n        self.value_head = nn.Linear(params.hidden_size, 1)',
 draw(L, t) {
  const nar = L.nar, n = [];
  const cw = nar ? (L.W - 2 * L.pad - 16) / 2 : Math.min(320, (L.W - 2 * L.pad - 80) / 2), gx = nar ? 16 : 80;
  const x0 = Math.round((L.W - 2 * cw - gx) / 2), top = nar ? 40 : 44, gy = nar ? 12 : 14, ry = L.H - (nar ? 60 : 54), bh = Math.max(46, Math.min(nar ? 58 : 64, Math.floor((ry - 28 - top - 42 - 60 - 3 * gy) / 4)));
  const cols = [['PPO', [['Actor', '策略 · 训练', 'q', 1], ['Critic', '价值 · 训练', 'o', 1], ['Reference', '冻结', 'x', 0], ['Reward Model', '冻结', 's', 0]]],
    ['GRPO', [['Policy', '策略 · 训练', 'q', 1], ['Reference', '冻结', 'x', 0], ['奖励模型 或 规则', '冻结 / 无参数', 's', 0]]]];
  cols.forEach(([ttl, ms], ci) => {
    const x = x0 + ci * (cw + gx);
    n.push(tx('ct' + ci, x + cw / 2, top, ttl, 't-ttl t-c', ci ? 'accent' : null));
    n.push(tx('cc' + ci, x + cw / 2, top + 22, ci ? '玩具实验：2 个模型' : '4 个模型', 't-sm t-c'));
    let y = top + 42;
    ms.forEach(([nm, sb, c, tr], mi) => {
      const a = seg(t, (ci * 4 + mi) * .08, (ci * 4 + mi) * .08 + .3), h = tr ? bh + 30 : bh;
      n.push({t: 'box', k: `m${ci}${mi}`, x, y, w: cw, h: bh, label: nm, lcls: nar ? 't-mid' : 't-ttl', sub: sb, fill: c, tint: tr ? .16 : .07, stroke: c, dash: !tr, o: a});
      if (tr) n.push({t: 'box', k: `op${ci}${mi}`, x: x + 10, y: y + bh, w: cw - 20, h: 24, rx: 0, label: nar ? '+ AdamW 状态' : '+ AdamW 状态（≈ 2 倍参数）', lcls: 't-sm', fill: c, tint: .05, o: a});
      y += h + gy;
    });
  });
  n.push(tx('res', L.W / 2, ry, 'notebook：SFT 66% → DPO 84% → GRPO 92%', 't-mid t-c', 'accent', seg(t, .7, 1)));
  n.push(tx('res2', L.W / 2, ry + 24, '（训练用的问法；换问法 70% / 75% / 67%）', 't-sm t-c', null, seg(t, .7, 1)));
  return n;
 }}
];
const P = VZ.player({steps, layout, state: {}});
