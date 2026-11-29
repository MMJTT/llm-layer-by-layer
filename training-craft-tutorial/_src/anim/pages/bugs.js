/* ---------- data: the real SFT sample used in 10_数据与实现bug_显存_DDP排查清单.ipynb (X1[0], max_len 26) ---------- */
/* token ids come from the tutorial tokenizer: 「请计算2加7」 → 「2+7=9」, right-padded to 26 */
const FULL = [['im_s', 1, 'sp'], ['us', 832, 'tpl'], ['er', 311, 'tpl'], ['\\n', 234, 'tpl'], ['请', 960, 'usr'], ['计算', 895, 'usr'], ['2', 53, 'usr'], ['加', 595, 'usr'], ['7', 58, 'usr'], ['im_e', 2, 'sp'], ['\\n', 234, 'tpl'],
  ['im_s', 1, 'sp'], ['ass', 1388, 'tpl'], ['ist', 570, 'tpl'], ['ant', 811, 'tpl'], ['\\n', 234, 'tpl'], ['2', 53, 'ans'], ['+', 46, 'ans'], ['7', 58, 'ans'], ['=', 64, 'ans'], ['9', 60, 'ans'], ['im_e', 2, 'sp'], ['\\n', 234, 'tpl'],
  ['pad', 0, 'pad'], ['pad', 0, 'pad'], ['pad', 0, 'pad']];
const LAB = FULL.map((t, i) => i >= 16 && i <= 22 ? t[1] : -100);          /* generate_labels: reply + <|im_end|>\n */
const W0 = 11, NW = 14;                                                    /* zoom window: positions 11..24 */
const WIN = FULL.slice(W0, W0 + NW);
const lab = (i, bug) => {                                                  /* label at absolute position i under each bug */
  if (bug === 'mask_off') return (i >= 17 && i <= 23) ? FULL[i][1] : -100;
  if (bug === 'pad') return FULL[i][2] === 'pad' ? 0 : LAB[i];
  return LAB[i];
};
/* §10.1 overfit curves (loss every 5 steps + step 200) and greedy generations, copied from this notebook run */
const CUR = {
  ok: [8.8023, 6.8606, 5.2242, 3.624, 2.4363, 1.7252, 1.2525, 0.9106],
  no_shift: [7.7816, 6.5323, 5.2297, 3.7571, 2.2444, 1.0303, 0.3998, 0.1657]
};
const TAB = [   /* name, step-0 loss, step-200 loss, greedy generations correct (of 6), caught by overfit */
  ['正确实现', 8.802, 0.0065, 6, null], ['① 没 shift', 7.782, 0.0054, 0, false], ['② shift 两次', 8.752, 0.0059, 0, false],
  ['③ mask 错位一格', 8.792, 0.0064, 0, false], ['④ pad 进了 loss', 8.589, 0.0061, 6, false], ['⑤ 因果 mask 关掉', 8.795, 0.0067, 5, false],
  ['⑥ 忘了 zero_grad', 8.802, 4.8767, 0, true], ['⑦ 优化器缺参数', 8.802, 7.4963, 6, true], ['⑧ scheduler 每 epoch', 8.802, 6.7553, 4, true],
  ['⑨ 忘了 opt.step()', 8.802, 8.8023, 0, true], ['⑩ 输入标签错配', 8.639, 0.0062, 0, false]];
const GEN = {ok: '2+7=9⟨im_e⟩', no_shift: '\\n\\n\\n\\n\\n\\n\\n\\n…', double: '+=⟨im_e⟩', mask_off: 'pad pad pad pad …'};
const LNV = Math.log(6400);
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ---------- a real single-head attention on the 8 reply tokens (positions 15..22), fixed seed ---------- */
const ATOK = [15, 16, 17, 18, 19, 20, 21, 22].map(i => FULL[i]);
const VOC = [234, 53, 46, 58, 64, 60, 2, 61];               /* \n 2 + 7 = 9 im_e and '8' (id 61) for the perturbation */
const VNAME = ['\\n', '2', '+', '7', '=', '9', 'im_e', '8'];
const rA = RNG(2026), DM = 6;
const EMB = randM(rA, VOC.length, DM, 1.0, 3);
const WQ = randM(rA, DM, DM, 0.6, 3), WK = randM(rA, DM, DM, 0.6, 3), WV = randM(rA, DM, DM, 0.6, 3), WO = randM(rA, DM, VOC.length, 0.6, 3);
const posE = n => Array.from({length: n}, (_, p) => Array.from({length: DM}, (_, d) => d % 2 ? Math.cos(p / Math.pow(10, d / DM)) : Math.sin(p / Math.pow(10, (d - 0) / DM))));
function attnFwd(ids, causal) {
  const n = ids.length, PE = posE(n);
  const X = ids.map((id, p) => EMB[VOC.indexOf(id)].map((v, d) => v + 0.5 * PE[p][d]));
  const Q = matmul(X, WQ), K = matmul(X, WK), Vv = matmul(X, WV);
  const S = matmul(Q, T(K)).map(r => r.map(v => v / Math.sqrt(DM)));
  const P = S.map((r, i) => { const rr = r.map((v, j) => causal && j > i ? -Infinity : v), m = Math.max(...rr), e = rr.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); });
  const O = matmul(matmul(P, Vv), WO);
  return {S, P, O};
}
const IDS = ATOK.map(t => t[1]), IDS2 = IDS.slice(); IDS2[5] = 61;          /* change「9」(position 20) to「8」 */
const AC = attnFwd(IDS, true), AL = attnFwd(IDS, false);
const AC2 = attnFwd(IDS2, true), AL2 = attnFwd(IDS2, false);
const dmax = (A, B) => A.map((r, i) => Math.max(...r.map((v, j) => Math.abs(v - B[i][j]))));
const DC = dmax(AC.O, AC2.O), DL = dmax(AL.O, AL2.O);
const LEAK = AL.P.map((r, i) => r.reduce((s, v, j) => s + (j > i ? v : 0), 0));   /* probability mass on the future */

/* ---------- zero_grad bug: real SGD on a tiny linear regression ---------- */
const rZ = RNG(7), NZ = 32, DZ = 4;
const XZ = randM(rZ, NZ, DZ, 1, 3), WT = [1.5, -2, 0.7, 1.1], YZ = XZ.map(r => r.reduce((s, v, j) => s + v * WT[j], 0) + 0.1 * gauss(rZ));
function sgd(zero, steps = 12, lr = 0.15) {
  let w = [0, 0, 0, 0], G = [0, 0, 0, 0]; const out = [];
  for (let s = 0; s <= steps; s++) {
    const res = XZ.map((r, n) => r.reduce((a, v, j) => a + v * w[j], 0) - YZ[n]);
    const loss = res.reduce((a, v) => a + v * v, 0) / NZ;
    const g = w.map((_, j) => 2 * res.reduce((a, v, n) => a + v * XZ[n][j], 0) / NZ);
    G = zero ? g : G.map((v, j) => v + g[j]);                             /* .grad += new gradient when never zeroed */
    out.push({loss, G: G.slice()});
    w = w.map((v, j) => v - lr * G[j]);
  }
  return out;
}
const ZOK = sgd(true), ZBAD = sgd(false);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? 760 : Math.round(Math.max(500, Math.min(600, W * 0.6)));
  return {W, H, nar, pad: nar ? 10 : 24};
}
/* chip style by token role (same palette as llm-animations/sft.js) */
function chip(k, x, y, w, h, tok, o = {}) {
  const st = {sp: ['accent', .12, 'accent'], tpl: ['x', .05, 'line'], usr: ['x', .16, 'x'], ans: ['v', .2, 'v'], pad: ['bg', 0, 'line']}[tok[2]];
  const n = {t: 'box', k, x, y, w, h, rx: 7, label: tok[0], lcls: o.lcls || 't-mid', fill: st[0], tint: st[1], stroke: st[2], sw: 1.3, dash: tok[2] === 'pad', tc: tok[2] === 'pad' ? 'ink2' : 'ink'};
  return Object.assign(n, o.ex || {});
}
/* label chip: −100 = dashed grey; valid = amber; bad = vermilion */
function labChip(k, x, y, w, h, v, state, o = {}) {
  const ign = v === -100, bad = state === 'bad';
  const name = ign ? '−100' : (FULL.find(t => t[1] === v) || ['?'])[0];
  return Object.assign({t: 'box', k, x, y, w, h, rx: 7, label: v === 0 ? 'pad' : name, lcls: 't-mid',
    fill: ign ? 'bg' : (bad ? 'k' : 'o'), tint: ign ? 0 : (bad ? .22 : .25), stroke: ign ? 'line' : (bad ? 'k' : 'o'), sw: ign ? 1.2 : 2, dash: ign, tc: ign ? 'ink2' : 'ink'}, o.ex || {});
}
/* window geometry: slot −1 is the collapsed "user turn" chip; slots 0..13 are positions 11..24 */
function geo(L, o) {
  if (!L.nar) {
    const RL = 92, CW = 74, gap = 10, p = Math.min(60, (L.W - 2 * L.pad - RL - CW - gap) / NW);
    const x0 = (L.W - (RL + CW + gap + NW * p)) / 2 + RL + CW + gap;
    const ch = o.ch || 38;
    return {nar: false, p, cw: p - 6, ch, CW, at: (i, l) => i < 0 ? [x0 - gap - CW, o.ys[l]] : [x0 + i * p + 3, o.ys[l]],
      wOf: i => i < 0 ? CW : p - 6, lab: l => [x0 - gap - CW - 12, o.ys[l] + ch / 2 + 5, 't-mid t-e'], ix: i => [x0 + i * p + p / 2, o.ys[0] - 10]};
  }
  const p = o.pN || 30, y0 = o.top, cw = o.cw || 76;
  return {nar: true, p, cw, ch: p - 5, CW: cw, at: (i, l) => [o.xs[l], i < 0 ? y0 : y0 + (i + 1) * p + 6],
    wOf: () => cw, lab: l => [o.xs[l] + cw / 2, y0 - 12, 't-sm t-c'], ix: i => [o.xs[0] - 8, y0 + (i + 1) * p + 6 + (p - 5) / 2 + 5]};
}
/* edge-to-edge arrow between lane a slot i and lane b slot j */
function link(G, i, a, j, b) {
  const p = G.at(i, a), q = G.at(j, b);
  if (!G.nar) { const x1 = p[0] + G.wOf(i) / 2, x2 = q[0] + G.wOf(j) / 2; return `M${x1} ${p[1] + G.ch + 3}L${x2} ${q[1] - 5}`; }
  return `M${p[0] + G.cw + 3} ${p[1] + G.ch / 2}L${q[0] - 5} ${q[1] + G.ch / 2}`;
}
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
function laneTitles(G, names) { return names.map((s, l) => { const a = G.lab(l); return tx('lt' + l, a[0], a[1], s, a[2]); }); }
function idx(G) { return WIN.map((_, i) => { const a = G.ix(i); return tx('ix' + i, a[0], a[1], String(W0 + i), G.nar ? 't-sm t-e' : 't-sm t-c'); }); }
/* the collapsed user-turn chip */
const userChip = (G, l, txt) => { const a = G.at(-1, l); return {t: 'box', k: 'uc' + l, x: a[0], y: a[1], w: G.CW, h: G.ch, rx: 7, label: txt, lcls: 't-sm', fill: 'x', tint: .08, stroke: 'line', dash: true, tc: 'ink2'}; };
/* small line chart */
function chart(k, bx, series, o) {
  const X = v => bx.x + v / o.xmax * bx.w, Y = v => bx.y + bx.h - (Math.log10(v) - o.ylo) / (o.yhi - o.ylo) * bx.h;
  const n = [line(k + 'ax', `M${bx.x} ${bx.y + bx.h}H${bx.x + bx.w}`, 'ink2', 1.2), line(k + 'ay', `M${bx.x} ${bx.y + bx.h}V${bx.y - 4}`, 'ink2', 1.2)];
  o.yt.forEach((v, i) => { n.push(line(k + 'yt' + i, `M${bx.x - 4} ${Y(v)}H${bx.x}`, 'ink2', 1)); n.push(tx(k + 'yl' + i, bx.x - 7, Y(v) + 4, String(v), 't-sm t-e')); });
  o.xt.forEach((v, i) => n.push(tx(k + 'xl' + i, X(v), bx.y + bx.h + 17, String(v), 't-sm t-c')));
  n.push(tx(k + 'xn', bx.x + bx.w + 8, bx.y + bx.h + 17, o.xn, 't-sm'));
  n.push(tx(k + 'yn', bx.x + 6, bx.y - 8, o.yn, 't-sm'));
  series.forEach((s, si) => {
    const m = Math.max(2, Math.round(s.ys.length * o.prog));
    n.push({t: 'path', k: k + 's' + si, d: s.ys.slice(0, m).map((v, i) => (i ? 'L' : 'M') + X(i * o.dx).toFixed(1) + ' ' + Y(v).toFixed(1)).join(''), cls: 'pth', stroke: s.c, sw: s.sw || 2.4, dash: s.dash});
    const last = s.ys[m - 1];
    n.push(tx(k + 'sl' + si, X((m - 1) * o.dx) + 6, Y(last) + (s.dy || 4), s.name, 't-sm', s.c));
  });
  return n;
}
const lanesY = (L, n) => { const top = L.nar ? 0 : 70, gap = 112; return Array.from({length: n}, (_, l) => top + l * gap); };

/* ---------- steps ---------- */
const steps = [
{title: '一条真实的 SFT 样本', dur: 2400, hold: 2600,
 body: '<p>notebook 10.1 节用来做实验的第 1 条样本：用户问「请计算2加7」，助手答「2+7=9」。套上 chat template（去掉空 think 块）、用 MiniMind 分词器切开，一共 <b>23 个 token</b>，右侧补 3 个 pad 到 max_len = 26。</p><p>颜色是 token 的角色：<span class="q">特殊 token</span>、模板、用户内容、<span class="v">助手回答</span>、虚线框的 pad。芯片下面是 token id。</p><p>后面每一步放大最后 14 个位置（11–24，assistant 轮和 pad），把本章的 bug 一个个植入进去。</p>',
 f: 'chat 文本 → 23 个 token + 3 个 pad',
 shapes: [['input_ids', '[26]'], ['im_s / im_e', '&lt;|im_start|&gt; = 1，&lt;|im_end|&gt; = 2'], ['pad', '&lt;|endoftext|&gt; = 0']],
 code: 'ids = tok(chat_text(conv)).input_ids[:max_len]\nids = ids + [tok.pad_token_id] * (max_len - len(ids))',
 draw(L, t) {
  const per = L.nar ? 7 : 13, avail = L.W - 2 * L.pad, cw = Math.min(64, (avail - (per - 1) * 6) / per), ch = 36, pitch = ch + 30;
  const rows = Math.ceil(26 / per), gw = per * cw + (per - 1) * 6, x0 = (L.W - gw) / 2, top = L.nar ? 60 : Math.max(40, (L.H - rows * pitch) / 2 - 20);
  const k = t >= 1 ? 26 : Math.floor(t * 26.99), nodes = [];
  FULL.forEach((tk, i) => {
    const r = Math.floor(i / per), c = i % per, x = x0 + c * (cw + 6), y = top + r * pitch;
    nodes.push(chip('c' + i, x, y, cw, ch, tk, {ex: {o: i < k ? 1 : 0}}));
    nodes.push(tx('id' + i, x + cw / 2, y + ch + 16, String(tk[1]), 't-sm t-c', null, i < k ? 1 : 0));
  });
  const yb = top + rows * pitch + 10;
  nodes.push(tx('cap', L.W / 2, yb + 14, '后面几步放大位置 11–24（assistant 轮 + pad）', 't-sm t-c', null, seg(t, .8, 1)));
  return {nodes, ro: `input_ids = [${FULL.map(x => x[1]).join(', ')}]`};
 }},
{title: 'labels：只有回答和结尾计 loss', dur: 2600, hold: 2600,
 body: '<p><code>generate_labels</code> 先把 labels 全设成 −100，再找 &lt;|im_start|&gt;assistant\\n，从它<b>后面</b>到 &lt;|im_end|&gt;\\n（含）为止，把 label 设成真实 token id。</p><p>注意 labels 和 input_ids <b>对齐、不错位</b>：有效位置上 label 就等于同位置的 input。26 个位置里只有 <b>7 个</b>有效（2 + 7 = 9 和结尾两个），user 轮的 11 个、模板、pad 都是 −100。</p>',
 f: 'labels[j] = input_ids[j] &nbsp;<span class="n">仅当 j 在回复内（含结尾）</span>',
 shapes: [['labels', '[26]，有效 7 个'], ['有效位置', '16 … 22']],
 code: 'labels = [-100] * len(ids)\n<span class="c"># 找到 bos_id = &lt;|im_start|&gt;assistant\\n 之后 … 到 eos_id = &lt;|im_end|&gt;\\n（含）</span>\nfor j in range(start, min(end + len(EOS_ID), max_len)):\n    labels[j] = ids[j]',
 draw(L, t) {
  const G = geo(L, {ys: [L.H * .3, L.H * .3 + 96], top: 40, xs: [L.W / 2 - 100, L.W / 2 + 14], cw: 86});
  const nodes = laneTitles(G, ['input_ids', 'labels']).concat(idx(G));
  nodes.push(userChip(G, 0, '0–10 user'), userChip(G, 1, '−100 ×11'));
  const k = t >= 1 ? NW : Math.floor(seg(t, .1, .9) * (NW + .99));
  WIN.forEach((tk, i) => {
    const a = G.at(i, 0), b = G.at(i, 1), v = lab(W0 + i);
    nodes.push(chip('a' + i, a[0], a[1], G.cw, G.ch, tk));
    nodes.push(labChip('b' + i, b[0], b[1], G.cw, G.ch, v, 'ok', {ex: {o: i < k ? 1 : 0}}));
  });
  const done = WIN.slice(0, k).filter((_, i) => lab(W0 + i) !== -100).length;
  return {nodes, ro: `有效 label：<b>${done}</b> / 7。labels[16..22] = [${LAB.slice(16, 23).join(', ')}]，其余全是 −100。`};
 }},
{title: '正确的 shift：z<sub>t</sub> 对准 label<sub>t+1</sub>', dur: 3600, hold: 2600,
 body: '<p>移位发生在 MiniMind 的 forward 里：去掉最后一个 logits、去掉第一个 label，剩下的一一对应。<b>位置 t 的输出 z<sub>t</sub> 要预测的是 token t+1</b>。</p><p>看动画：label 这一排整体左移一格。位置 15（assistant 后面的 \\n）的输出对准「2」，位置 20（「9」）的输出对准 &lt;|im_end|&gt;。虚线箭头是 −100，被 cross_entropy 跳过。</p><p>所以 Dataset 里<b>绝对不要</b>再自己 shift。</p>',
 f: 'loss = CE(logits[:, :−1], labels[:, 1:], ignore_index = −100)',
 shapes: [['logits', '[B, 26, 6400] → [B, 25, 6400]'], ['labels', '[B, 26] → [B, 25]']],
 code: '<span class="c"># mm_lite.MiniMindForCausalLM.forward（与官方一致）</span>\nx, y = logits[..., :-1, :], labels[..., 1:]\nloss = F.cross_entropy(x.reshape(-1, V), y.reshape(-1),\n                       ignore_index=-100)',
 draw(L, t) {
  const G = geo(L, {ys: [L.H * .16, L.H * .16 + 100, L.H * .16 + 214], top: 40, xs: [L.pad + 30, L.pad + 30 + 104, L.pad + 30 + 208], cw: 88});
  const e = ease(seg(t, .25, .65)), ar = seg(t, .7, 1), nodes = laneTitles(G, ['input', 'logits z', 'labels']).concat(idx(G));
  WIN.forEach((tk, i) => {
    const a = G.at(i, 0), z = G.at(i, 1);
    nodes.push(chip('a' + i, a[0], a[1], G.cw, G.ch, tk));
    nodes.push({t: 'box', k: 'z' + i, x: z[0], y: z[1], w: G.cw, h: G.ch, rx: 7, fill: 's', tint: i === NW - 1 ? .04 : .2, stroke: i === NW - 1 ? 'line' : 's', dash: i === NW - 1, label: `z_{${W0 + i}}`, lcls: G.nar ? 't-sm' : 't-sm', tc: 'ink'});
    const b0 = G.at(0, 2), slot = i - e, bx = G.nar ? b0[0] : b0[0] + slot * G.p, by = G.nar ? b0[1] + slot * G.p : b0[1];
    nodes.push(labChip('b' + i, bx, by, G.cw, G.ch, lab(W0 + i), 'ok', {ex: {o: i === 0 ? 1 - e : 1}}));
  });
  for (let i = 0; i < NW - 1; i++) {
    const v = lab(W0 + i + 1), ign = v === -100;
    nodes.push({t: 'path', k: 'ln' + i, d: link(G, i, 1, i, 2), cls: 'pth', stroke: ign ? 'line' : 'o', sw: 2, mk: ign ? 'ink2' : 'o', dash: ign, o: ar});
  }
  return {nodes, ro: ar < 1 ? 'labels 左移一格，和 logits 对齐……' : 'z<sub>15</sub>（\\n）→「2」，z<sub>16</sub>（2）→「+」…… z<sub>21</sub>（im_e）→「\\n」：<b>7 对</b>有效，其余是 −100。'};
 }},
{title: 'bug ①：没 shift，目标就是自己', dur: 3600, hold: 3000,
 body: '<p>如果在 forward 外面自己算 loss、忘了 shift：<code>CE(logits, labels)</code>。位置 t 的目标变成 token t <b>本身</b>，而它就在输入里，模型学会「复制当前 token」就行。</p><p>右边（手机上是下面）是 notebook 10.1 节的真实曲线（前 35 步）：红线的<b>初始 loss 是 7.78，低于 ln 6400 = 8.76</b>（lm_head 和 embedding 共享权重，「预测自己」天然占便宜），而且比正确实现降得更快。200 步后两者都到 0.005 左右，<b>只看 loss 分不出来</b>；在这 6 条训练样本上贪心生成，正确实现 6/6，它 0/6，只会输出一串 \\n。</p>',
 f: 'ℓ<sub>t</sub> = −log p(x<sub>t</sub> | x<sub>≤t</sub>) &nbsp;<span class="n">← 答案就在条件里</span>',
 shapes: [['初始 loss', '7.78（正确实现 8.80，ln V = 8.76）'], ['生成', `正确 ${esc(GEN.ok)}　① ${GEN.no_shift}`]],
 code: 'logits = model(X).logits\nloss = F.cross_entropy(logits.reshape(-1, V),   <span class="c"># ✘ 没有 [:, :-1]</span>\n                       Y.reshape(-1), ignore_index=-100)',
 draw(L, t) {
  const sub = [3, 4, 5, 6, 7, 8, 9, 10], nodes = [];
  const G = L.nar ? geo(L, {top: 40, xs: [L.pad + 30, L.pad + 30 + 104], cw: 88, pN: 26}) : geo(L, {ys: [44, 150]});
  nodes.push(...laneTitles(G, ['logits z', 'labels']));
  const e = ease(seg(t, .15, .5));
  WIN.forEach((tk, i) => {
    const z = G.at(i, 0), b = G.at(i, 1), v = lab(W0 + i);
    nodes.push({t: 'box', k: 'z' + i, x: z[0], y: z[1], w: G.cw, h: G.ch, rx: 7, fill: 's', tint: .2, stroke: 's', label: `z_{${W0 + i}}`, lcls: 't-sm', tc: 'ink'});
    nodes.push(labChip('b' + i, b[0], b[1], G.cw, G.ch, v, v === -100 ? 'ok' : 'bad'));
    if (v !== -100) nodes.push({t: 'path', k: 'ln' + i, d: link(G, i, 0, i, 1), cls: 'pth', stroke: 'k', sw: 2.2, mk: 'k', o: e});
  });
  const bx = L.nar ? {x: L.pad + 44, y: 40 + 15 * 26 + 70, w: L.W - 2 * L.pad - 110, h: L.H - (40 + 15 * 26 + 70) - 60} : {x: L.W * .5 - 150, y: 300, w: 300, h: L.H - 370};
  nodes.push(...chart('ch', bx, [{ys: CUR.ok, c: 'ink', name: '正确实现', dy: -6}, {ys: CUR.no_shift, c: 'k', name: '① 没 shift', dy: 12}],
    {xmax: 35, dx: 5, ylo: -1, yhi: 1, yt: [0.1, 1, 10], xt: [0, 10, 20, 30], xn: '训练步', yn: 'loss（对数轴）', prog: seg(t, .45, 1)}));
  return {nodes, ro: '箭头竖直向下：z<sub>t</sub> 对准的是 label<sub>t</sub>，也就是输入里已经有的那个 token。第 35 步：正确实现 0.91，没 shift 0.17。'};
 }},
{title: 'bug ②：shift 两次，预测 t+2', dur: 3400, hold: 3000,
 body: '<p>另一个方向的错：Dataset 里已经返回了 <code>labels = ids[1:]</code>（很多自写 GPT 脚本的习惯），forward 里又 shift 一次。于是 <b>z<sub>t</sub> 对准的是 token t+2</b>。</p><p>模型照样能把 6 条样本背下来（10.1 表里 200 步 loss 0.0059），但它学的是「跳一个预测」，生成时只会吐出 <code>+=</code>。在训好的正确模型上换成 shift 两次的 labels 算 loss，是 6.6。</p><p>检测：<code>audit_sft_labels</code> 的第一条规则，有效 label 必须等于<b>同位置</b>的 input。</p>',
 f: 'z<sub>t</sub> → x<sub>t+2</sub> &nbsp;<span class="n">（labels 在外面先左移了一格）</span>',
 shapes: [['200 步 loss', '0.0059（正确 0.0065）'], ['生成', `${esc(GEN.double)}（正确 ${esc(GEN.ok)}）`]],
 code: '<span class="c"># ✘ Dataset 里</span>\nreturn ids[:-1], ids[1:]\n<span class="c"># forward 里又一次</span>\nx, y = logits[..., :-1, :], labels[..., 1:]',
 draw(L, t) {
  const G = geo(L, {ys: [L.H * .22, L.H * .22 + 110, L.H * .22 + 220], top: 40, xs: [L.pad + 30, L.pad + 30 + 104, L.pad + 30 + 208], cw: 88});
  const nodes = laneTitles(G, ['input', 'logits z', 'labels']).concat(idx(G)), e = ease(seg(t, .15, .6)), ar = seg(t, .65, 1);
  WIN.forEach((tk, i) => {
    const a = G.at(i, 0), z = G.at(i, 1);
    nodes.push(chip('a' + i, a[0], a[1], G.cw, G.ch, tk));
    nodes.push({t: 'box', k: 'z' + i, x: z[0], y: z[1], w: G.cw, h: G.ch, rx: 7, fill: 's', tint: .2, stroke: 's', label: `z_{${W0 + i}}`, lcls: 't-sm', tc: 'ink'});
    const b0 = G.at(0, 2), slot = i - 2 * e, bx = G.nar ? b0[0] : b0[0] + slot * G.p, by = G.nar ? b0[1] + slot * G.p : b0[1];
    const v = lab(W0 + i);
    nodes.push(labChip('b' + i, bx, by, G.cw, G.ch, v, v === -100 ? 'ok' : 'bad', {ex: {o: i < 2 ? 1 - e : 1}}));
  });
  for (let i = 0; i < NW - 2; i++) {
    const v = lab(W0 + i + 2), ign = v === -100;
    nodes.push({t: 'path', k: 'ln' + i, d: link(G, i, 1, i, 2), cls: 'pth', stroke: ign ? 'line' : 'k', sw: 2, mk: ign ? 'ink2' : 'k', dash: ign, o: ar});
  }
  return {nodes, ro: 'z<sub>14</sub>（ant）对准的是「2」，z<sub>15</sub>（\\n）对准的是「+」：每个目标都跳过了一个 token。'};
 }},
{title: 'bug ③：mask 错位一格', dur: 3000, hold: 3000,
 body: '<p><code>generate_labels</code> 的 start 多加了 1：有效区间整体右移一格。上排是正确的 labels，下排是错位的。</p><p>两个后果：答案的<b>第一个 token「2」没有被学</b>（它的 label 变成了 −100），而结尾后面的一个 <b>pad 被当成了目标</b>。loss 照样到 0.0064；生成时第一个 token 没学过，模型直接输出 pad，6 条全错。</p><p>这种错没有任何「红色」：label 的值都对，只是位置错了。只有把 token 和 label 画出来对齐看才看得出来。</p>',
 f: '有效区间 [16, 22] → [17, 23]',
 shapes: [['正确有效位置', '16 … 22'], ['错位后', '17 … 23（含 1 个 pad）'], ['生成', esc(GEN.mask_off)]],
 code: 'start = i + len(BOS_ID) + 1          <span class="c"># ✘ 多了 + 1</span>\nfor j in range(start, min(end + len(EOS_ID) + 1, max_len)):\n    labels[j] = ids[j]',
 draw(L, t) {
  const G = geo(L, {ys: [L.H * .2, L.H * .2 + 100, L.H * .2 + 200], top: 40, xs: [L.pad + 30, L.pad + 30 + 104, L.pad + 30 + 208], cw: 88});
  const nodes = laneTitles(G, ['input', '正确 labels', '错位 labels']).concat(idx(G)), e = seg(t, .2, .8);
  WIN.forEach((tk, i) => {
    const a = G.at(i, 0), b = G.at(i, 1), c = G.at(i, 2), p = W0 + i, vb = lab(p, 'mask_off');
    nodes.push(chip('a' + i, a[0], a[1], G.cw, G.ch, tk));
    nodes.push(labChip('b' + i, b[0], b[1], G.cw, G.ch, lab(p), 'ok'));
    const isPad = tk[2] === 'pad' && vb !== -100, miss = p === 16;
    nodes.push(labChip('c' + i, c[0], c[1], G.cw, G.ch, vb, isPad ? 'bad' : 'ok', {ex: {o: e > (i / NW) ? 1 : 0.15}}));
    if (miss) nodes.push({t: 'box', k: 'miss', x: c[0] - 3, y: c[1] - 3, w: G.cw + 6, h: G.ch + 6, rx: 9, fill: 'bg', tint: 0, stroke: 'k', sw: 2.4, dash: true, label: '', o: seg(t, .8, 1)});
  });
  const c16 = G.at(5, 2), cl = G.at(NW - 1, 2), note = G.nar ? [cl[0] + G.cw / 2 - 10, cl[1] + G.ch + 24, 't-sm t-c', '位置 16 的「2」没学到'] : [c16[0] + G.cw / 2, c16[1] + G.ch + 22, 't-sm t-c', '「2」没学到'];
  nodes.push(tx('nt', note[0], note[1], note[3], note[2], 'k', seg(t, .8, 1)));
  return {nodes, ro: '下排：位置 16 的「2」变成 −100（虚线红框），位置 23 的 pad 变成了目标（红色）。'};
 }},
{title: 'bug ④：pad 进了 loss', dur: 2600, hold: 2800,
 body: '<p>pad 的 label 应该是 −100（cross_entropy 的默认 <code>ignore_index</code>），有人写成了 pad 的 id 0。于是「pad 后面接 pad」这种毫无信息的预测也进了 loss。</p><p>这条样本有效 label 从 7 个变成 10 个：<b>loss 的分母变大</b>，答案 token 的梯度被稀释。预训练里 pad 一多，模型甚至会学会「多输出 pad」。在 10.1 的 6 条样本上它的 loss 和生成都看不出问题（6/6），只有数据断言能抓到：<b>有效 label 里不能出现 pad</b>。</p>',
 f: 'mean over 10 tokens（应为 7）',
 shapes: [['pad 的 label', '0（应为 −100）'], ['有效 label', '7 → 10']],
 code: 'labels = ids.clone()\nlabels[ids == pad_id] = 0       <span class="c"># ✘ 应为 -100</span>\nF.cross_entropy(..., ignore_index=-100)',
 draw(L, t) {
  const G = geo(L, {ys: [L.H * .3, L.H * .3 + 100], top: 40, xs: [L.W / 2 - 100, L.W / 2 + 14], cw: 86});
  const nodes = laneTitles(G, ['input', 'labels']).concat(idx(G)), e = seg(t, .3, .7);
  WIN.forEach((tk, i) => {
    const a = G.at(i, 0), b = G.at(i, 1), p = W0 + i, pad = tk[2] === 'pad';
    nodes.push(chip('a' + i, a[0], a[1], G.cw, G.ch, tk));
    nodes.push(labChip('b' + i, b[0], b[1], G.cw, G.ch, pad && e > .5 ? 0 : lab(p), pad && e > .5 ? 'bad' : 'ok'));
  });
  const cnt = e > .5 ? 9 : 7;
  const pos = L.nar ? [L.W / 2, L.H - 40] : [L.W / 2, L.H * .3 + 200];
  nodes.push(tx('cnt', pos[0], pos[1], `窗口里计 loss 的 label：${cnt} 个${e > .5 ? '（整条序列 10 个）' : ''}`, 't-mid t-c', e > .5 ? 'k' : 'o'));
  return {nodes, ro: e > .5 ? '最后 3 个位置的 label 是 0（红色）；位置 23、24 在窗口里，位置 25 在窗口外。' : '正确：pad 位置是 −100。'};
 }},
{title: '注意力 mask：因果三角', dur: 2600, hold: 2600,
 body: '<p>换到模型内部。取回复区的 8 个 token（位置 15–22），用一个<b>真的单头注意力</b>（固定种子的随机权重，JS 里现算）算注意力概率。</p><p>因果 mask 把 <b>j &gt; i</b> 的分数设成 −∞（斜线格），softmax 之后这些位置的概率是 0：第 i 行（查询）只能看第 0…i 列（键）。每一行加起来是 1。</p>',
 f: 'P = softmax(QK<sup>⊤</sup>/√d + M)，M<sub>ij</sub> = −∞ (j &gt; i)',
 shapes: [['Q, K', '[8, 6]'], ['P', '[8, 8]，下三角']],
 code: 'scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)\nscores += torch.full((T, T), float("-inf")).triu(1)\np = F.softmax(scores, dim=-1)',
 draw(L, t) {
  const cs = L.nar ? Math.min(40, (L.W - 2 * L.pad - 50) / 8) : 44, x = (L.W - 8 * cs) / 2 + (L.nar ? 20 : 0), y = L.nar ? 110 : 90;
  const r = Math.floor(seg(t, .1, .9) * 8.99);
  return {nodes: [{t: 'mat', k: 'P', x, y, data: AC.P, cs, kind: 'p', name: 'P', label: 'P（因果）', shape: '[8, 8]', dec: 2, rl: ATOK.map(a => a[0]), cl: ATOK.map(a => a[0]),
    mask: (i, j) => j > i, vis: (i) => i < r || t >= 1, vmax: 1}],
   ro: `第 4 行（查询 = 「7」）：${AC.P[3].slice(0, 4).map(v => F(v, 2)).join(' + ')} = 1，后 4 列被遮住。`};
 }},
{title: 'bug ⑤：mask 全 1，偷看未来', dur: 2600, hold: 3000,
 body: '<p>如果 mask 写错（<code>is_causal=False</code>、上下三角弄反、自定义 mask 广播错），同一组 Q、K 算出来的概率矩阵<b>右上三角有了值</b>（红框）。</p><p>右边的柱子是每一行分给<b>未来</b>的概率：位置 15（\\n）的输出有一大半注意力放在它要预测的「2」以及更后面的 token 上。训练时这是作弊；推理时未来还不存在，模型从没练过只看过去。notebook 里这样训出来的模型：能看未来时 loss 0.0066，看不到未来时 0.14。</p>',
 f: 'Σ<sub>j&gt;i</sub> P<sub>ij</sub> 应当 = 0',
 shapes: [['P', '[8, 8]，满矩阵'], ['泄漏', '每行 Σ_{j&gt;i} P_ij']],
 code: '<span class="c"># ✘ 等价于 mm_lite 里 attn.is_causal = False</span>\noutput = F.scaled_dot_product_attention(q, k, v, is_causal=False)',
 draw(L, t) {
  const cs = L.nar ? Math.min(38, (L.W - 2 * L.pad - 50) / 8) : 44, x = L.nar ? (L.W - 8 * cs) / 2 + 20 : L.W / 2 - 8 * cs + 20, y = L.nar ? 100 : 90;
  const boxes = []; for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) boxes.push({r: i, c: j, w: 1, h: 1, op: seg(t, .3, .6)});
  const nodes = [{t: 'mat', k: 'P', x, y, data: AL.P, cs, kind: 'p', name: 'P', label: 'P（mask 全 1）', shape: '[8, 8]', dec: 2, rl: ATOK.map(a => a[0]), cl: ATOK.map(a => a[0]), vmax: 1, boxes}];
  const bw = L.nar ? L.W - 2 * L.pad - 90 : Math.min(220, L.W - (x + 8 * cs) - 80), bx = L.nar ? L.pad + 70 : x + 8 * cs + 40, by = L.nar ? y + 8 * cs + 64 : y, rh = L.nar ? 26 : cs;
  nodes.push(tx('bh', bx, by - 12, '分给未来的概率', 't-sm'));
  LEAK.forEach((v, i) => {
    const yy = by + i * rh, w = Math.max(2, bw * v * seg(t, .5, 1));
    if (L.nar) nodes.push(tx('bl' + i, bx - 8, yy + rh / 2 + 4, ATOK[i][0], 't-sm t-e'));
    nodes.push({t: 'box', k: 'bb' + i, x: bx, y: yy + rh * .2, w, h: rh * .6, rx: 4, fill: 'k', tint: .75, stroke: 'k', sw: 1});
    nodes.push(tx('bv' + i, bx + w + 6, yy + rh / 2 + 4, F(v, 2), 't-sm', null, seg(t, .8, 1)));
  });
  return {nodes, ro: `位置 15 的输出把 ${F(LEAK[0] * 100, 0)}% 的注意力给了未来；只有最后一行（没有未来）是 0。`};
 }},
{title: '因果性检查：改掉未来，过去不许变', dur: 3200, hold: 3200,
 body: '<p>怎么在不读代码的情况下发现 bug ⑤？把位置 20 的「9」换成「8」，<b>重新前向</b>，比较每个位置输出 logits 的最大变化。</p><p>正确的因果模型：位置 15–19 的变化是<b>精确的 0</b>，只有 20 及以后变了。mask 写错的模型：所有位置都变了。notebook 里的 <code>causality_check</code> / <code>causality_matrix</code> 就是这个思路，可以直接写进单元测试。</p>',
 f: 'max |z<sub>t</sub>(x) − z<sub>t</sub>(x′)| = 0 &nbsp;<span class="n">∀ t &lt; s（x′ 只改了位置 s）</span>',
 shapes: [['改动位置 s', '20（「9」→「8」）'], ['Δ', '每个位置 logits 的最大变化']],
 code: 'x2 = x.clone(); x2[0, t + 1:] = torch.randint(3, V, ...)\ndelta = (model(x).logits[0, :t + 1]\n         - model(x2).logits[0, :t + 1]).abs().max()\nassert delta &lt; 1e-4',
 draw(L, t) {
  const nodes = [], cw = L.nar ? Math.min(40, (L.W - 2 * L.pad - 70) / 8) : 58, gap = 4, x0 = (L.W - 8 * (cw + gap)) / 2 + (L.nar ? 30 : 0), y0 = L.nar ? 50 : 56;
  ATOK.forEach((tk, i) => {
    const ch = i === 5 && t > .2;
    nodes.push(chip('a' + i, x0 + i * (cw + gap), y0, cw, 34, ch ? ['8', 61, 'ans'] : tk, {ex: ch ? {stroke: 'k', sw: 2.6} : {}}));
    nodes.push(tx('p' + i, x0 + i * (cw + gap) + cw / 2, y0 - 8, String(15 + i), 't-sm t-c'));
  });
  const mx = Math.max(...DL, ...DC), bh = L.nar ? 120 : Math.min(150, (L.H - 200) / 2 - 30);
  [['正确的因果 mask', DC, 'v', y0 + 70], ['mask 全 1', DL, 'k', y0 + 70 + bh + 60]].forEach(([name, D, c, yb], r) => {
    const base = yb + bh;
    nodes.push(tx('h' + r, x0 - (L.nar ? 6 : 12), yb + 6, name, L.nar ? 't-sm' : 't-mid', null));
    nodes.push(line('ax' + r, `M${x0 - 4} ${base}H${x0 + 8 * (cw + gap)}`, 'ink2', 1.2));
    D.forEach((v, i) => {
      const h = Math.max(1, (bh - 30) * v / mx * seg(t, .35 + .25 * r, .7 + .25 * r)), xx = x0 + i * (cw + gap) + cw * .15;
      nodes.push({t: 'box', k: `b${r}${i}`, x: xx, y: base - h, w: cw * .7, h, rx: 3, fill: v < 1e-9 ? 'line' : c, tint: .8, stroke: v < 1e-9 ? 'line' : c, sw: 1});
      nodes.push(tx(`v${r}${i}`, xx + cw * .35, base - h - 6, v < 1e-9 ? '0' : F(v, 2), 't-sm t-c', null, seg(t, .55 + .25 * r, .75 + .25 * r)));
    });
  });
  const ar = x0 + 5 * (cw + gap) - gap / 2;
  nodes.push(line('cut', `M${ar} ${y0 + 44}V${y0 + 70 + 2 * bh + 64}`, 'k', 1.4, seg(t, .2, .4), true));
  return {nodes, ro: `正确模型：位置 15–19 的 Δ 全是 0；mask 全 1：位置 15–19 的 Δ 为 ${DL.slice(0, 5).map(v => F(v, 2)).join('、')}。`};
 }},
{title: 'bug ⑥：zero_grad 放错位置', dur: 4200, hold: 3000,
 body: '<p>PyTorch 的 <code>backward()</code> 做的是 <b>grad += 新梯度</b>。忘了清零，<code>.grad</code> 就是从第一步到现在所有梯度的和：相当于一个越来越大的动量。</p><p>一个真的 4 维线性回归（32 个样本，SGD lr 0.15，JS 里现跑 12 步）：左边每步清零，梯度越来越小、loss 收敛；右边不清零，梯度柱越堆越高，loss 来回震荡。10.1 的 TINY MiniMind 上同样的 bug：.grad 范数从 3.8 涨到 128，loss 停在 4.9。</p>',
 f: 'grad<sub>k</sub> = Σ<sub>s≤k</sub> ∇L(w<sub>s</sub>) &nbsp;<span class="n">（应为 ∇L(w<sub>k</sub>)）</span>',
 shapes: [['w', '[4]'], ['X', '[32, 4]']],
 code: 'for x, y in loader:\n    loss = model(x, labels=y).loss\n    loss.backward()\n    opt.step()\nopt.zero_grad()        <span class="c"># ✘ 写在了循环外</span>',
 draw(L, t) {
  const k = Math.min(12, Math.floor(t * 12.99)), nodes = [];
  const pw = L.nar ? L.W - 2 * L.pad - 40 : (L.W - 2 * L.pad - 80) / 2, ph = L.nar ? 230 : L.H - 190;
  const gmax = Math.max(...ZBAD.map(s => Math.max(...s.G.map(Math.abs))));
  [['每步 zero_grad（正确）', ZOK, 'v'], ['忘了 zero_grad', ZBAD, 'k']].forEach(([name, S, c], r) => {
    const px = L.nar ? L.pad + 30 : L.pad + 40 + r * (pw + 40), py = L.nar ? 60 + r * (ph + 80) : 70, base = py + ph - 40;
    nodes.push(tx('h' + r, px + pw / 2, py - 18, name, 't-mid t-c'));
    nodes.push(line('ax' + r, `M${px} ${base}H${px + pw}`, 'ink2', 1.2));
    const s = S[k], bw = pw / 4;
    s.G.forEach((g, j) => {
      const h = Math.max(1.5, (ph - 70) * Math.abs(g) / gmax), x = px + j * bw + bw * .2;
      nodes.push({t: 'box', k: `g${r}${j}`, x, y: base - h, w: bw * .6, h, rx: 4, fill: c, tint: .75, stroke: c, sw: 1});
      nodes.push(tx(`gl${r}${j}`, x + bw * .3, base + 18, `grad_{${j}}`, 't-sm t-c'));
      nodes.push(tx(`gv${r}${j}`, x + bw * .3, base - h - 6, F(g, 2), 't-sm t-c'));
    });
    nodes.push(tx('ls' + r, px + pw / 2, base + 44, `第 ${k} 步  loss = ${F(s.loss, 3)}`, 't-mid t-c', c));
  });
  return {nodes, ro: `第 ${k} 步：正确实现 |grad| 最大 ${F(Math.max(...ZOK[k].G.map(Math.abs)), 3)}，忘了清零 ${F(Math.max(...ZBAD[k].G.map(Math.abs)), 2)}。`};
 }},
{title: 'overfit 一个 batch：能抓什么，不能抓什么', dur: 3600, hold: 4000,
 body: '<p>notebook 10.1 节的核心结果：同 6 条样本、TINY MiniMind 训 200 步，正确实现和 10 个植入 bug 各跑一遍。柱子是第 200 步的 loss（对数轴），虚线是 0.1。</p><p><b>红色</b>：loss 压不下去，overfit 抓到了，全是「学不动」类（⑥⑦⑧⑨）。<b>蓝色</b>：loss 和正确实现一样到 0.006，抓不到，全是「学错了」类。右边一列是在这 6 条训练样本上贪心生成对了几条：它把 ①②③⑩ 揪了出来；而 ⑦⑧ 的 loss 还有 6～7，生成却对了不少，说明两个信号要一起看。</p>',
 f: 'overfit 抓「学不动」，生成 / 断言 / 因果检查抓「学错了」',
 shapes: [['样本', '6 条，max_len 26'], ['模型', 'hidden 64、2 层，0.53M 参数'], ['优化', 'AdamW lr 3e-3，200 步']],
 code: 'for bug in BUGS:\n    m, hist, _ = run_overfit(bug)          <span class="c"># 200 步</span>\n    ok, outs = batch_gen_check(m)          <span class="c"># 在训练样本上贪心生成</span>',
 draw(L, t) {
  const nodes = [], n = TAB.length, rh = L.nar ? 44 : Math.min(38, (L.H - 90) / n), y0 = L.nar ? 64 : 48;
  const lw = L.nar ? 128 : 170, gw = L.nar ? 40 : 80, bw = L.W - 2 * L.pad - lw - gw - (L.nar ? 44 : 60), x0 = L.pad + lw;
  const X = v => x0 + (Math.log10(v) + 3) / 4.2 * bw;
  nodes.push(tx('hg', x0 + bw + gw / 2 + (L.nar ? 44 : 60), y0 - 14, '生成对', 't-sm t-c'));
  nodes.push(tx('hl', x0, y0 - 14, '第 200 步 loss（对数轴）', 't-sm'));
  [0.001, 0.01, 0.1, 1, 10].forEach((v, i) => nodes.push(tx('xt' + i, X(v), y0 + n * rh + 16, String(v), 't-sm t-c')));
  nodes.push(line('thr', `M${X(0.1)} ${y0 - 4}V${y0 + n * rh}`, 'ink2', 1.2, 1, true));
  TAB.forEach(([name, l0, lf, g, caught], i) => {
    const y = y0 + i * rh, e = ease(seg(t, i * .05, i * .05 + .4)), c = caught === null ? 'ink' : (caught ? 'k' : 'q');
    nodes.push(tx('n' + i, x0 - 10, y + rh / 2 + 5, name, L.nar ? 't-sm t-e' : 't-mid t-e'));
    const w = Math.max(3, (X(lf) - x0) * e);
    nodes.push({t: 'box', k: 'b' + i, x: x0, y: y + rh * .18, w, h: rh * .64, rx: 4, fill: c, tint: caught === null ? .55 : .7, stroke: c, sw: 1});
    nodes.push(tx('v' + i, x0 + w + 6, y + rh / 2 + 5, lf < 0.1 ? F(lf, 4) : F(lf, 2), 't-sm', null, e > .7 ? 1 : 0));
    nodes.push(tx('g' + i, x0 + bw + gw / 2 + (L.nar ? 44 : 60), y + rh / 2 + 5, `${g}/6`, 't-mid t-c', g === 6 ? 'v' : (g === 0 ? 'k' : 'o'), e > .7 ? 1 : 0));
  });
  return {nodes, ro: '10 个 bug 里 overfit 只抓到 4 个（红）。①②③④⑤⑩ 的 loss 都在 0.0054–0.0067，和正确实现的 0.0065 分不出来。'};
 }},
{title: 'debug checklist', dur: 4400, hold: 4000,
 body: '<p>把整章压成一张清单，按「什么时候查」分四组，逐条亮起。每条都对应 notebook 里的一个工具或一节：</p><p><b>训练前</b>查数据和配置，<b>刚开始训练</b>查链路，<b>训练中</b>看异常信号，<b>训练后</b>先怀疑评测脚本。完整的表（含检查方法）在 notebook 10.9 节，第一次上 8 卡 H20 前的 5 个冒烟测试也在那里。</p>',
 f: '先断言数据，再过拟合一个 batch，最后才上 8 卡',
 shapes: [],
 code: 'assert not audit_sft_labels(ids, labels)\nassert abs(first_loss - math.log(V)) &lt; 0.5\nassert causality_check(model, ids, t) &lt; 1e-4\nassert batch_generate(prompts) == [generate(p) for p in prompts]',
 draw(L, t) {
  const groups = [['训练前', [['labels 对齐', 'audit_sft_labels'], ['mask 只盖回复', '画 token / label'], ['模板一致', '推理是训练前缀'], ['数据体检', '重复 泄漏 截断']]],
    ['刚开始训练', [['初始 loss ≈ ln V', '8.76'], ['过拟合 1 个 batch', 'loss + 生成'], ['因果性', '改未来看过去']]],
    ['训练中', [['grad norm', '单调涨 = 没清零'], ['显存每步涨', '攥着计算图']]],
    ['训练后', [['评测脚本', 'eval / 贪心 / skip']]]];
  const nodes = []; let idx2 = 0; const total = 10;
  if (!L.nar) {
    const cw = (L.W - 2 * L.pad - 3 * 14) / 4, chh = 62;
    groups.forEach(([g, items], c) => {
      const x = L.pad + c * (cw + 14);
      nodes.push(tx('g' + c, x + cw / 2, 60, g, 't-ttl t-c'));
      items.forEach(([a, b], r) => {
        const on = seg(t, idx2 / total * .9, idx2 / total * .9 + .1); idx2++;
        nodes.push({t: 'box', k: `c${c}${r}`, x, y: 80 + r * (chh + 12), w: cw, h: chh, rx: 10, label: a, sub: b, lcls: 't-mid', fill: on > .5 ? 'v' : 'bg', tint: on > .5 ? .18 : 0, stroke: on > .5 ? 'v' : 'line', sw: on > .5 ? 2 : 1.2, o: .35 + .65 * on});
      });
    });
  } else {
    const cw = L.W - 2 * L.pad - 80, chh = 50; let y = 40;
    groups.forEach(([g, items], c) => {
      nodes.push(tx('g' + c, L.pad, y + 14, g, 't-sm'));
      items.forEach(([a, b], r) => {
        const on = seg(t, idx2 / total * .9, idx2 / total * .9 + .1); idx2++;
        nodes.push({t: 'box', k: `c${c}${r}`, x: L.pad + 74, y, w: cw, h: chh, rx: 10, label: a, sub: b, lcls: 't-mid', fill: on > .5 ? 'v' : 'bg', tint: on > .5 ? .18 : 0, stroke: on > .5 ? 'v' : 'line', sw: on > .5 ? 2 : 1.2, o: .35 + .65 * on});
        y += chh + 10;
      });
      y += 14;
    });
  }
  return {nodes, ro: '训练前 4 条 → 刚开始训练 3 条 → 训练中 2 条 → 训练后 1 条。'};
 }}
];

const P = VZ.player({steps, layout, state: {}});
