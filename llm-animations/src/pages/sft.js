/* ---------- data: real MiniMind token ids (tokenizer.json of the tutorial) ---------- */
// pretraining-style sentence, max_length = 10: <|im_start|> 3 加 4 等于 7 。 <|im_end|> pad pad
const PRE = [['<|im_start|>', 1, 'sp'], ['3', 54, 'txt'], ['加', 595, 'txt'], ['4', 55, 'txt'], ['等于', 4502, 'txt'], ['7', 58, 'txt'], ['。', 302, 'txt'], ['<|im_end|>', 2, 'sp'], ['pad', 0, 'pad'], ['pad', 0, 'pad']];
const PRE_LAB = PRE.map(p => p[2] === 'pad' ? -100 : p[1]);
const PRE_LOSS = [2.30, 0.92, 2.30, 0.69, 0.78, 0.05, 0.61];   // −log p for the 7 valid (input t → target t+1) pairs, illustrative
const PRE_MEAN = PRE_LOSS.reduce((a, b) => a + b, 0) / PRE_LOSS.length;
// SFT sample through apply_chat_template (empty think block removed), padded to max_length = 28
const SFT = [['<|im_start|>', 1, 'sp'], ['us', 832, 'tpl'], ['er', 311, 'tpl'], ['\n', 234, 'tpl'], ['3', 54, 'usr'], ['+', 46, 'usr'], ['4', 55, 'usr'], ['等于', 4502, 'usr'], ['多少', 4467, 'usr'], ['？', 776, 'usr'], ['<|im_end|>', 2, 'sp'], ['\n', 234, 'tpl'],
  ['<|im_start|>', 1, 'sp'], ['ass', 1388, 'tpl'], ['ist', 570, 'tpl'], ['ant', 811, 'tpl'], ['\n', 234, 'tpl'], ['3', 54, 'ans'], ['+', 46, 'ans'], ['4', 55, 'ans'], ['=', 64, 'ans'], ['7', 58, 'ans'], ['<|im_end|>', 2, 'sp'], ['\n', 234, 'tpl'],
  ['pad', 0, 'pad'], ['pad', 0, 'pad'], ['pad', 0, 'pad'], ['pad', 0, 'pad']];
const BOS_ID = [1, 1388, 570, 811, 234], EOS_ID = [2, 234];
function genLabels(ids, maxLen) {      // line-by-line port of SFTDataset.generate_labels
  const labels = ids.map(() => -100); let i = 0;
  const eq = (a, k, b) => b.every((v, m) => a[k + m] === v);
  while (i < ids.length) {
    if (eq(ids, i, BOS_ID)) {
      const start = i + BOS_ID.length; let end = start;
      while (end < ids.length) { if (eq(ids, end, EOS_ID)) break; end++; }
      for (let j = start; j < Math.min(end + EOS_ID.length, maxLen); j++) labels[j] = ids[j];
      i = end < ids.length ? end + EOS_ID.length : ids.length;
    } else i++;
  }
  return labels;
}
const SFT_LAB = genLabels(SFT.map(s => s[1]), 28);
const TRUNC = SFT.slice(0, 21).concat(Array.from({length: 7}, () => ['pad', 0, 'pad']));   // cut 3 tokens from the answer, then pad
const TRUNC_LAB = genLabels(TRUNC.map(s => s[1]), 28);
const NVALID = SFT_LAB.filter(l => l !== -100).length;                   // 7
const SFT_LOSS = [0.12, 0.03, 0.10, 0.02, 0.78, 0.05, 0.01];               // illustrative −log p at positions 16..22
const SFT_SUM = SFT_LOSS.reduce((a, b) => a + b, 0);
const PROB = [['7', .46], ['8', .17], ['6', .12], ['9', .08], ['1', .05], ['其余', .12]];
const disp = s => s === '<|im_start|>' ? 'im_start' : s === '<|im_end|>' ? 'im_end' : s === '\n' ? '\\n' : s;
const esc = s => disp(s).replace(/</g, '&lt;');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(520, Math.min(620, W * 1.45))) : Math.round(Math.max(470, Math.min(590, W * 0.62)));
  return {W, H, nar, padX: nar ? 10 : 24};
}
/* chip style by token role; on = counts in the loss */
function chip(k, x, y, w, h, tok, o) {
  const kind = tok[2], st = {sp: ['accent', .1, 'accent'], tpl: ['x', .05, 'line'], usr: ['x', .16, 'x'], ans: ['v', .2, 'v'], txt: ['x', .12, 'x'], pad: ['bg', 0, 'line']}[kind];
  const n = {t: 'box', k, x, y, w, h, rx: 8, label: disp(tok[0]), lcls: 't-mid', fill: st[0], tint: st[1], stroke: st[2], sw: 1.4, dash: kind === 'pad', tc: kind === 'pad' ? 'ink2' : 'ink'};
  if (o && o.on) { n.stroke = o.bad ? 'k' : 'o'; n.sw = 2.6; }
  if (o && o.lab) { n.label = o.lab; n.tc = 'ink2'; n.dash = true; n.fill = 'bg'; n.tint = 0; n.stroke = 'line'; }
  return Object.assign(n, o && o.ex || {});
}
/* one strip per lane; wide: positions run left→right, lanes stack vertically; phones: positions run top→bottom, lanes are columns */
function lanes(L, n, o) {
  if (!L.nar) {
    const RL = o.RL || 120, p = Math.min(o.pmax || 76, (L.W - 2 * L.padX - RL) / n), x0 = (L.W - (RL + n * p)) / 2 + RL;
    return {p, cw: p - 8, ch: o.ch || 42, at: (i, l) => [x0 + i * p + 4, o.ys[l]], x0, lab: l => [x0 - 14, o.ys[l] + (o.ch || 42) / 2 + 5, 't-mid t-e']};
  }
  const p = Math.min(o.pmaxN || 46, (L.H - o.top - o.bot) / n), y0 = o.top;
  return {p, cw: o.cw, ch: p - 8, at: (i, l) => [o.xs[l], y0 + i * p + 4], y0, lab: l => [o.xs[l] + o.cw / 2, y0 - 14, 't-mid t-c']};
}
const ctr = (S, i, l) => { const a = S.at(i, l); return [a[0] + S.cw / 2, a[1] + S.ch / 2]; };
/* arrow from lane a slot i to lane b slot j (edge to edge) */
function link(L, S, i, a, j, b) {
  const p = S.at(i, a), q = S.at(j, b);
  if (!L.nar) { const x1 = p[0] + S.cw / 2, x2 = q[0] + S.cw / 2, y1 = p[1] + S.ch + 4, y2 = q[1] - 6; return `M${x1} ${y1}L${x2} ${y2}`; }
  const y1 = p[1] + S.ch / 2, y2 = q[1] + S.ch / 2, x1 = p[0] + S.cw + 4, x2 = q[0] - 6; return `M${x1} ${y1}L${x2} ${y2}`;
}
/* the 28-token SFT grid, grouped by turn */
function grid(L) {
  const RL = L.nar ? 0 : 104, avail = L.W - 2 * L.padX - RL;
  const per = [12, 6, 4].find(m => (avail - (m - 1) * 6) / m >= 64) || 4;
  const cw = Math.min(84, (avail - (per - 1) * 6) / per), ch = L.nar ? 32 : 38, pitch = ch + (L.nar ? 26 : 32), hd = L.nar ? 24 : 0;
  const groups = [[0, 12, 'user 轮'], [12, 24, 'assistant 轮'], [24, 28, 'padding']];
  const rows = groups.map(g => Math.ceil((g[1] - g[0]) / per)), totalH = rows.reduce((a, b) => a + b, 0) * pitch + groups.length * hd;
  const gw = RL + per * cw + (per - 1) * 6, x0 = (L.W - gw) / 2 + RL, top = Math.max(L.nar ? 30 : 40, (L.H - totalH - (L.nar ? 40 : 60)) / 2);
  const pos = [], heads = []; let y = top;
  groups.forEach((g, gi) => {
    if (L.nar) { heads.push([L.W / 2, y + 14, g[2], 't-sm t-c']); y += hd; } else heads.push([x0 - 14, y + ch / 2 + 5, g[2], 't-mid t-e']);
    for (let i = g[0]; i < g[1]; i++) { const r = Math.floor((i - g[0]) / per), c = (i - g[0]) % per; pos[i] = [x0 + c * (cw + 6), y + r * pitch]; }
    y += rows[gi] * pitch;
  });
  return {pos, heads, cw, ch, pitch, bottom: y, x0, per};
}
function gridNodes(G, toks, under, style) {
  const nodes = G.heads.map((h, k) => ({t: 'text', k: 'gh' + k, x: h[0], y: h[1], s: h[2], cls: h[3]}));
  toks.forEach((tk, i) => {
    const [x, y] = G.pos[i], st = style ? style(i) : {};
    nodes.push(chip('c' + i, x, y, G.cw, G.ch, tk, st));
    const u = under(i);
    nodes.push({t: 'text', k: 'u' + i, x: x + G.cw / 2, y: y + G.ch + 17, s: u ? u[0] : '', cls: 't-sm t-c', fill: u ? u[1] : null});
  });
  return nodes;
}
function hbars(k, rows, x, y, w, rowH, t, o) {
  const nodes = [], lw = o.lw, bw = w - lw - (o.vw || 56);
  rows.forEach((r, i) => {
    const yy = y + i * rowH, e = ease(seg(t, i * .08, i * .08 + .5));
    nodes.push({t: 'text', k: `${k}l${i}`, x: x + lw - 10, y: yy + (r.sub ? 15 : 24), s: r.label, cls: 't-mid t-e'});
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
{title: '目标：用前文预测下一个 token', dur: 2600, hold: 2200,
 body: '<p>预训练和 SFT 的目标是同一个：在每个位置 t，根据前面的 token x<sub>≤t</sub>，预测下一个 token x<sub>t+1</sub>。所以「标签」不用人标，就是文本自己<b>往后挪一位</b>。</p><p>上排（手机上是左列）是输入，下排是每个位置要猜的答案。看动画：答案这一排就是输入整体平移一格。第一个 token 没有谁去预测它；最后一个位置之后没有答案。</p><p>例子是第 2 章预训练语料风格的一句话：前后包着 bos = &lt;|im_start|&gt;（id 1）和 eos = &lt;|im_end|&gt;（id 2），再右侧补 pad 到 max_length = 10。</p>',
 f: '𝓛 = −(1/N) Σ<sub>t</sub> log p<sub>θ</sub>(x<sub>t+1</sub> | x<sub>≤t</sub>)',
 shapes: [['input_ids', '[1, 10] = [1, 54, 595, 55, 4502, 58, 302, 2, 0, 0]']],
 code: 'tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]\ninput_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))',
 draw(L, t) {
  const S = lanes(L, 10, {ys: [L.H * .36, L.H * .36 + 130], top: 62, bot: 30, xs: [L.W / 2 - 126, L.W / 2 + 26], cw: 100});
  const e = ease(seg(t, .12, .6)), nodes = [];
  [['输入 x_{t}', 0], ['目标 x_{t+1}', 1]].forEach(([s, l]) => { const a = S.lab(l); nodes.push({t: 'text', k: 'lane' + l, x: a[0], y: a[1], s, cls: a[2]}); });
  PRE.forEach((tk, i) => {
    const a = S.at(i, 0);
    nodes.push(chip('a' + i, a[0], a[1], S.cw, S.ch, tk));
    const ix = L.nar ? {x: a[0] - 10, y: a[1] + S.ch / 2 + 5, cls: 't-sm t-e'} : {x: a[0] + S.cw / 2, y: a[1] - 10, cls: 't-sm t-c'};
    nodes.push(Object.assign({t: 'text', k: 'ix' + i, s: String(i)}, ix));
    const b = S.at(i, 1), slot = i - e, bx = L.nar ? b[0] : S.at(0, 1)[0] + slot * S.p, by = L.nar ? S.at(0, 1)[1] + slot * S.p : b[1];
    nodes.push(chip('b' + i, bx, by, S.cw, S.ch, tk, {ex: {o: i === 0 ? 1 - seg(e, 0, .35) : 1}}));
  });
  const z = S.at(9, 1);
  nodes.push({t: 'box', k: 'none', x: z[0], y: z[1], w: S.cw, h: S.ch, rx: 8, dash: true, stroke: 'line', label: '无', lcls: 't-sm', tc: 'ink2', o: e});
  for (let i = 0; i < 9; i++) nodes.push({t: 'path', k: 'ln' + i, d: link(L, S, i, 0, i, 1), cls: 'arr', mk: 'ink2', o: seg(t, .65, .95)});
  return {nodes, ro: e < 1 ? '把输入复制一份，整体平移一格……' : `位置 4 的输入是「等于」，它要预测的是位置 5 的「7」；位置 0 的 &lt;|im_start|&gt; 要预测「3」。`};
 }},
{title: '代码里的错位：logits[:-1] 对 labels[1:]', dur: 4200, hold: 2600,
 body: '<p>Dataset 返回的 labels 和 input_ids <b>完全对齐、没有错位</b>：labels = input_ids.clone()，只把 pad 改成 −100。错位发生在模型 forward 里。</p><p>模型对每个位置都输出一个 logits 向量（这里 10 个）。去掉<b>最后一个</b> logits（它要预测的 token 不在序列里），去掉<b>第一个</b> label（没有谁预测它），剩下 9 对一一对应。label 为 −100 的那几对会被 cross_entropy 直接跳过。</p>',
 f: 'loss = CE(logits[:, :-1], labels[:, 1:], ignore_index = −100)',
 shapes: [['logits', '[1, 10, 6400] → [1, 9, 6400]'], ['labels', '[1, 10] → [1, 9]']],
 code: 'labels = input_ids.clone()\nlabels[input_ids == self.tokenizer.pad_token_id] = -100   <span class="c"># Dataset</span>\n\n<span class="c"># MiniMindForCausalLM.forward</span>\nx, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()\nloss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)',
 draw(L, t) {
  const S = lanes(L, 10, {ys: [L.H * .22, L.H * .22 + 110, L.H * .22 + 230], ch: 40, top: 62, bot: 30, xs: [L.padX + 26, L.padX + 26 + 112, L.padX + 26 + 112 + 92], cw: L.nar ? 80 : 0});
  if (L.nar) { S.cw = Math.min(80, (L.W - 2 * L.padX - 26 - 50) / 3); }
  const xs = L.nar ? [L.padX + 24, L.padX + 24 + S.cw + 26, L.padX + 24 + 2 * S.cw + 52] : null;
  if (L.nar) S.at = (i, l) => [xs[l], S.y0 + i * S.p + 4];
  if (L.nar) S.lab = l => [xs[l] + S.cw / 2, S.y0 - 14, 't-mid t-c'];
  const drop = seg(t, .25, .5), e = ease(seg(t, .5, .8)), ar = seg(t, .82, 1), nodes = [];
  [['input_ids', 0], ['logits', 1], ['labels', 2]].forEach(([s, l]) => { const a = S.lab(l); nodes.push({t: 'text', k: 'lane' + l, x: a[0], y: a[1], s, cls: a[2]}); });
  PRE.forEach((tk, i) => {
    const a = S.at(i, 0);
    nodes.push(chip('a' + i, a[0], a[1], S.cw, S.ch, tk));
    const ix = L.nar ? {x: a[0] - 8, y: a[1] + S.ch / 2 + 5, cls: 't-sm t-e'} : {x: a[0] + S.cw / 2, y: a[1] - 10, cls: 't-sm t-c'};
    nodes.push(Object.assign({t: 'text', k: 'ix' + i, s: String(i)}, ix));
    const g = S.at(i, 1), dead = i === 9 && drop > .5;
    nodes.push({t: 'box', k: 'g' + i, x: g[0], y: g[1], w: S.cw, h: S.ch, rx: 8, fill: 's', tint: dead ? .04 : .22, stroke: dead ? 'line' : 's', dash: dead, label: `z_{${i}}`, lcls: 't-mid', tc: dead ? 'ink2' : 'ink'});
    const lab = PRE_LAB[i], slot = i - e, b0 = S.at(0, 2), bx = L.nar ? b0[0] : b0[0] + slot * S.p, by = L.nar ? b0[1] + slot * S.p : b0[1];
    const gone = i === 0 && drop > .5;
    nodes.push({t: 'box', k: 'b' + i, x: bx, y: by, w: S.cw, h: S.ch, rx: 8, label: lab === -100 ? '−100' : String(lab), lcls: 't-mid',
      fill: lab === -100 ? 'bg' : 'o', tint: lab === -100 ? 0 : .2, stroke: lab === -100 ? 'line' : 'o', dash: lab === -100, tc: lab === -100 ? 'ink2' : 'ink', o: gone ? .2 * (1 - e) : 1});
  });
  for (let i = 0; i < 9; i++) {
    const ign = PRE_LAB[i + 1] === -100;
    nodes.push({t: 'path', k: 'ln' + i, d: link(L, S, i, 1, i, 2), cls: 'pth', stroke: ign ? 'line' : 'o', sw: 2, mk: ign ? 'ink2' : 'o', dash: ign, o: ar});
  }
  const ro = t < .25 ? 'labels 与 input_ids 对齐：pad 位置是 −100，其余就是 token id 本身。' : (t < .5 ? '去掉最后一个 logits（z<sub>9</sub>）和第一个 label。' : (ar < 1 ? 'labels 左移一格，与 logits 对齐……' : '9 对：z<sub>0</sub>→54（「3」）、z<sub>1</sub>→595（「加」）……z<sub>6</sub>→2（&lt;|im_end|&gt;）；最后两对的 label 是 −100，被忽略。'));
  return {nodes, ro};
 }},
{title: '每个位置：一次 6400 选 1 的交叉熵', dur: 3200, hold: 2600,
 body: '<p>放大一个位置：输入到「等于」为止，模型输出 6400 个 logits，softmax 后得到词表上的概率分布。正确答案是「7」，这个位置的 loss 就是 <b>−log p(7)</b>。（概率是示意值。）</p><p>p(7) = 0.46 → loss = 0.78。模型越确定（p → 1），loss → 0；完全随机时 p = 1/6400，loss = ln 6400 ≈ 8.76。这正是训练刚开始时 loss 的数值，教程第 2 章第 1 步打印的就是 8.84。</p>',
 f: 'ℓ<sub>t</sub> = −log softmax(z<sub>t</sub>)[y<sub>t</sub>]',
 shapes: [['z<sub>t</sub>', '[6400]，一个位置的 logits'], ['y<sub>t</sub>', '标量，正确 token 的 id（58 = 「7」）']],
 code: 'loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)\n<span class="c"># 等价于：-F.log_softmax(x, -1).gather(-1, y[:, None]) 再对有效位置求平均</span>',
 draw(L, t) {
  const nodes = [], ctx = PRE.slice(1, 5), cw = L.nar ? 52 : 70, ch = L.nar ? 38 : 42, gap = L.nar ? 6 : 10;
  const tw = 5 * cw + 4 * gap + (L.nar ? 26 : 50), x0 = (L.W - tw) / 2, y0 = L.nar ? 38 : 50;
  ctx.forEach((tk, i) => nodes.push(chip('a' + i, x0 + i * (cw + gap), y0, cw, ch, tk)));
  const qx = x0 + 4 * (cw + gap) + (L.nar ? 26 : 50);
  nodes.push({t: 'path', k: 'qa', d: `M${x0 + 4 * (cw + gap) - gap + 4} ${y0 + ch / 2}L${qx - 6} ${y0 + ch / 2}`, cls: 'arr', mk: 'ink2'});
  const hit = t >= .55;
  nodes.push({t: 'box', k: 'q', x: qx, y: y0, w: cw, h: ch, rx: 8, label: hit ? '7' : '?', lcls: 't-ttl', fill: hit ? 'o' : 'bg', tint: hit ? .25 : 0, stroke: hit ? 'o' : 'line', dash: !hit, sw: 1.6});
  const cX = L.nar ? L.padX + 8 : L.W / 2 - 250, cW = L.nar ? L.W - 2 * L.padX - 16 : 500, base = L.H - (L.nar ? 150 : 140), top = y0 + ch + 80, bw = cW / PROB.length, e = ease(seg(t, 0, .5));
  nodes.push({t: 'text', k: 'cap', x: L.W / 2, y: top - 40, s: 'softmax 之后：下一个 token 的概率', cls: 't-mid t-c'});
  nodes.push({t: 'path', k: 'ax', d: `M${cX} ${base}L${cX + cW} ${base}`, cls: 'pth', stroke: 'line', sw: 1.5});
  PROB.forEach(([tk, p], i) => {
    const hgt = Math.max(2, (base - top) * p / .5 * e), x = cX + i * bw + bw * .16, tru = i === 0;
    nodes.push({t: 'box', k: 'pb' + i, x, y: base - hgt, w: bw * .68, h: hgt, rx: 4, fill: 's', tint: tru && hit ? .95 : .45, stroke: tru && hit ? 'accent' : 's', sw: tru && hit ? 2.6 : 1});
    nodes.push({t: 'text', k: 'pl' + i, x: x + bw * .34, y: base + 22, s: tk, cls: 't-mid t-c'});
    nodes.push({t: 'text', k: 'pv' + i, x: x + bw * .34, y: base - hgt - 8, s: p.toFixed(2), cls: 't-sm t-c', o: seg(t, .4, .55)});
  });
  nodes.push({t: 'text', k: 'pl6', x: cX + 5.5 * bw, y: base + 40, s: '6395 个', cls: 't-sm t-c'});
  nodes.push({t: 'text', k: 'loss', x: L.W / 2, y: base + (L.nar ? 82 : 86), s: 'loss = −log 0.46 = 0.78', cls: 't-big sm t-c', o: seg(t, .7, .9)});
  return {nodes, ro: hit ? '正确答案「7」的概率 p = 0.46，ℓ = −ln 0.46 = <b>0.78</b>。其余 0.54 的概率分给了错误的 token，梯度会把它们往下压、把 p(7) 往上推。' : '模型只看到「3 加 4 等于」，要在 6400 个 token 里给出下一个的概率……'};
 }},
{title: '预训练：除了 pad，每个位置都算', dur: 3200, hold: 2600,
 body: '<p>预训练的 labels 只屏蔽 pad，其余每个位置都是学习目标。把每一对（输入 → 目标）的 −log p 画成柱子：「3」「4」这种要靠上下文猜的数字 loss 大，「。」这种格式性的 token 几乎为 0。（数值是示意。）</p><p>最终 loss 是<b>有效位置</b>的平均：label = −100 的位置既不进分子也不进分母。这里 9 对里有 7 对有效。</p>',
 f: 'loss = Σ<sub>有效 t</sub> ℓ<sub>t</sub> / #有效',
 shapes: [['有效位置', '7 / 9']],
 code: 'labels[input_ids == self.tokenizer.pad_token_id] = -100   <span class="c"># 只屏蔽 pad</span>\n<span class="c"># cross_entropy 默认 reduction="mean"：只对 label != -100 的位置求平均</span>',
 draw(L, t) {
  const nodes = [], n = 9;
  let S, bar;
  if (!L.nar) {
    S = lanes(L, n, {ys: [L.H * .52, L.H * .52 + 64], ch: 40, RL: 110, pmax: 82});
    const base = L.H * .52 - 22, top = 60;
    bar = (i, v) => { const x = S.at(i, 0)[0] + S.cw * .2, h = (base - top - 22) * v / 2.4; return {x, y: base - h, w: S.cw * .6, h, tx: x + S.cw * .3, ty: base - h - 8, tc: 't-sm t-c'}; };
  } else {
    const cw = 68, xs = [L.padX + 22, L.padX + 22 + cw + 14];
    S = lanes(L, n, {top: 64, bot: 90, xs, cw, pmaxN: 46});
    const bx0 = xs[1] + cw + 12, bwm = L.W - L.padX - bx0 - 40;
    bar = (i, v) => { const y = S.at(i, 0)[1] + S.ch * .2, w = bwm * v / 2.4; return {x: bx0, y, w, h: S.ch * .6, tx: bx0 + w + 6, ty: y + S.ch * .3 + 5, tc: 't-sm'}; };
  }
  [['输入', 0], ['目标', 1]].forEach(([s, l]) => { const a = S.lab(l); nodes.push({t: 'text', k: 'lane' + l, x: a[0], y: a[1], s, cls: a[2]}); });
  for (let i = 0; i < n; i++) {
    const a = S.at(i, 0), b = S.at(i, 1), tgt = PRE[i + 1], valid = PRE_LAB[i + 1] !== -100, e = ease(seg(t, i * .06, i * .06 + .45));
    nodes.push(chip('a' + i, a[0], a[1], S.cw, S.ch, PRE[i]));
    nodes.push(chip('b' + i, b[0], b[1], S.cw, S.ch, tgt, valid ? {on: true} : {lab: '−100'}));
    if (valid) {
      const v = PRE_LOSS[i], g = bar(i, v * e);
      nodes.push({t: 'box', k: 'bar' + i, x: g.x, y: g.y, w: Math.max(2, g.w), h: Math.max(2, g.h), rx: 4, fill: 'o', tint: .75, stroke: 'o', sw: 1});
      nodes.push({t: 'text', k: 'bv' + i, x: g.tx, y: g.ty, s: v.toFixed(2), cls: g.tc, o: e > .7 ? 1 : 0});
    } else {
      const g = bar(i, 0);
      nodes.push({t: 'box', k: 'bar' + i, x: g.x, y: g.y, w: 2, h: 2, rx: 1, fill: 'line', o: 0});
      nodes.push({t: 'text', k: 'bv' + i, x: g.tx, y: g.ty, s: '忽略', cls: g.tc, o: 1});
    }
  }
  const m = seg(t, .8, 1);
  nodes.push({t: 'text', k: 'mean', x: L.W / 2, y: L.H - (L.nar ? 48 : 40), s: `loss = ${PRE_LOSS.reduce((a, b) => a + b, 0).toFixed(2)} / 7 = ${PRE_MEAN.toFixed(2)}`, cls: 't-big sm t-c', o: m});
  if (L.nar) nodes.push({t: 'text', k: 'bh', x: L.padX + 22 + 2 * 68 + 26, y: 50, s: '−log p', cls: 't-mid'});
  return {nodes, ro: `7 个有效位置：${PRE_LOSS.map(v => v.toFixed(2)).join(' + ')} = ${PRE_LOSS.reduce((a, b) => a + b, 0).toFixed(2)}，除以 7 得 <b>${PRE_MEAN.toFixed(2)}</b>。两个 −100 位置不参与。`};
 }},
{title: 'SFT：先套上 chat template', dur: 2400, hold: 2600,
 body: '<p>SFT 的数据是对话：user「3+4等于多少？」，assistant「3+4=7」。apply_chat_template 把它包成带特殊 token 的文本，再分词：</p><p>&lt;|im_start|&gt;user\\n3+4等于多少？&lt;|im_end|&gt;\\n&lt;|im_start|&gt;assistant\\n3+4=7&lt;|im_end|&gt;\\n</p><p>一共 <b>24 个 token</b>，右侧补 pad 到 max_length（这里 28）。「user」「assistant」被 BPE 切成了 us/er、ass/ist/ant。模板默认还会给回复加一个空的 &lt;think&gt; 块，SFTDataset 有 80% 的概率把它删掉，这里画的是删掉后的版本。</p>',
 f: 'chat 文本 → 24 个 token + 4 个 pad',
 shapes: [['input_ids', '[28]'], ['im_start / im_end', '&lt;|im_start|&gt; = 1，&lt;|im_end|&gt; = 2'], ['pad', '&lt;|endoftext|&gt; = 0']],
 code: 'prompt = self.tokenizer.apply_chat_template(conversations, tokenize=False,\n                                            add_generation_prompt=False)\nprompt = post_processing_chat(prompt)        <span class="c"># 80% 删掉空 think 块</span>\ninput_ids = self.tokenizer(prompt).input_ids[:self.max_length]\ninput_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))',
 draw(L, t) {
  const G = grid(L), k = t >= 1 ? 28 : Math.floor(t * 28.99);
  const nodes = gridNodes(G, SFT, i => [String(SFT[i][1]), 'ink2'], i => ({ex: {o: i < k ? 1 : 0}}));
  nodes.forEach(nd => { if (nd.k && nd.k[0] === 'u') nd.o = +nd.k.slice(1) < k ? 1 : 0; });
  nodes.push({t: 'text', k: 'foot', x: L.W / 2, y: G.bottom + (L.nar ? 18 : 24), s: '芯片下方的数字是 token id', cls: 't-sm t-c'});
  return {nodes, ro: `input_ids = [${SFT.slice(0, 24).map(s => s[1]).join(', ')}, 0, 0, 0, 0]`};
 }},
{title: 'labels：只有助手的回答是目标', dur: 4200, hold: 2800,
 body: '<p>generate_labels 先把 labels 全部设成 −100，然后找 &lt;|im_start|&gt;assistant\\n 这 5 个 token（bos_id），从它<b>后面</b>开始，一直到 &lt;|im_end|&gt;\\n（eos_id）为止，<b>连结尾一起</b>，把 label 设成真实 token id。</p><p>结果 28 个位置里只有 <b>7 个</b>有效：3 + 4 = 7 和结尾的 &lt;|im_end|&gt; \\n。用户的问题、模板、pad 全是 −100。结尾必须学：模型要学会「答完就输出 &lt;|im_end|&gt;」，推理时 generate 看到它（id 2）才会停。</p>',
 f: 'labels[j] = input_ids[j] &nbsp;<span class="n">仅当 j 在 assistant 回复内（含结尾）</span>',
 shapes: [['bos_id', '[1, 1388, 570, 811, 234]'], ['eos_id', '[2, 234]'], ['有效 label', '7 / 28']],
 code: 'labels = [-100] * len(input_ids)\nif input_ids[i:i + len(self.bos_id)] == self.bos_id:   <span class="c"># ① 回复开头</span>\n    start = i + len(self.bos_id); end = start\n    while end &lt; len(input_ids):                         <span class="c"># ② 找结尾</span>\n        if input_ids[end:end + len(self.eos_id)] == self.eos_id: break\n        end += 1\n    for j in range(start, min(end + len(self.eos_id), self.max_length)):\n        labels[j] = input_ids[j]                          <span class="c"># ③ 回复 + 结尾</span>',
 draw(L, t) {
  const G = grid(L), k = t >= 1 ? 28 : Math.floor(seg(t, .1, .95) * 28.99);
  const nodes = gridNodes(G, SFT, i => i < k ? (SFT_LAB[i] === -100 ? ['−100', 'ink2'] : [String(SFT_LAB[i]), 'o']) : null,
    i => ({on: i < k && SFT_LAB[i] !== -100, ex: {o: i < k && SFT_LAB[i] === -100 ? .5 : 1}}));
  const done = SFT_LAB.slice(0, k).filter(l => l !== -100).length;
  nodes.push({t: 'text', k: 'foot', x: L.W / 2, y: G.bottom + (L.nar ? 18 : 24), s: `有效 label：${done} / ${k}`, cls: 't-mid t-c', fill: 'o'});
  return {nodes, ro: `labels = [−100 × 17, ${SFT_LAB.slice(17, 24).join(', ')}, −100 × 4]`};
 }},
{title: 'loss 只在这 7 个位置上平均', dur: 3000, hold: 2800,
 body: '<p>再叠上第 2 步的错位：label 在位置 j 有效，意思是「用位置 j−1 的输出预测 token j」。所以真正产生 loss 的，是位置 16（assistant 后面的 \\n）到位置 22 的 7 个输出。（每个 −log p 是示意值。）</p><p>cross_entropy 的 mean 只除以<b>有效 label 的个数</b>。一个 batch 里是所有样本的有效 token 放在一起平均，回答越长的样本权重越大。面试常问：这是 token 级平均，不是先对每条样本平均再平均。</p>',
 f: 'loss = Σ<sub>j∈回复</sub> −log p(x<sub>j</sub> | x<sub>&lt;j</sub>) / 7',
 shapes: [['有效对数', '7（位置 16→17 … 22→23）']],
 code: 'x, y = logits[..., :-1, :], labels[..., 1:]\nloss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1),\n                       ignore_index=-100)   <span class="c"># mean 的分母 = 有效 label 数</span>',
 draw(L, t) {
  const rows = SFT_LOSS.map((v, i) => ({label: `${disp(SFT[16 + i][0])} → ${disp(SFT[17 + i][0])}`, sub: `位置 ${16 + i} 预测 ${17 + i}`, val: v, max: .9, vtxt: v.toFixed(2), tone: 'o', tint: .75}));
  const rowH = L.nar ? Math.min(60, (L.H - 170) / 7) : 54, x = L.padX + (L.nar ? 0 : 60), w = L.W - 2 * L.padX - (L.nar ? 0 : 120), y0 = L.nar ? 60 : Math.max(56, (L.H - 7 * rowH - 80) / 2 + 20);
  const nodes = [{t: 'text', k: 'h', x: L.W / 2, y: y0 - 22, s: '每个有效位置的 −log p', cls: 't-ttl t-c'}];
  nodes.push(...hbars('lb', rows, x, y0, w, rowH, t, {lw: L.nar ? 150 : 210, vw: 50}));
  const m = seg(t, .75, 1), yb = y0 + 7 * rowH + 18;
  nodes.push({t: 'text', k: 'sum', x: L.W / 2, y: yb, s: `Σ = ${SFT_SUM.toFixed(2)}`, cls: 't-mid t-c', o: m});
  nodes.push({t: 'text', k: 'mean', x: L.W / 2, y: yb + 30, s: `loss = ${SFT_SUM.toFixed(2)} / 7 = ${(SFT_SUM / 7).toFixed(3)}`, cls: 't-big sm t-c', o: m});
  return {nodes, ro: `(${SFT_LOSS.map(v => v.toFixed(2)).join(' + ')}) / 7 = <b>${(SFT_SUM / 7).toFixed(3)}</b>。难的只有「=」后面那个「7」（0.78），其余都是照抄题目或格式。`};
 }},
{title: '为什么不训用户的话：A/B 对照', dur: 2600, hold: 3000,
 body: '<p>教程 3.4 节做了对照：A 组只对 assistant 算 loss（官方做法），B 组对整条序列（除 pad）都算。同样 160 步、同样学习率：A 组问答正确率 <b>66%</b>，B 组 <b>0%</b>。</p><p>原因：B 组的 loss 里混进大量极易预测的模板 token，平均 loss 看起来更低，却稀释了答案 token 的梯度占比；模型还会学着「替用户提问」。SFT 要学的是条件分布 p(回答 | 问题)，问题只是条件，不是目标。</p>',
 f: '目标：max log p<sub>θ</sub>(回答 | 问题)',
 shapes: [['A 组', '7 个有效 label / 样本'], ['B 组', '24 个有效 label / 样本']],
 code: 'class FullSeqSFT(SFTDataset):   <span class="c"># 教程的 B 组：所有非 pad 都算 loss</span>\n    def generate_labels(self, input_ids):\n        return [t if t != self.tokenizer.pad_token_id else -100\n                for t in input_ids]',
 draw(L, t) {
  const nodes = [], mA = SFT_LAB.map(l => l === -100 ? 0 : 1), mB = SFT.map(s => s[2] === 'pad' ? 0 : 1);
  const blocks = [['SFT 之前（预训练模型）', null, 0, '还不会对话格式'], ['A 组：只对回答算 loss', mA, .66, ''], ['B 组：整条序列都算', mB, 0, '']];
  const bh = L.nar ? 136 : 118, y0 = Math.max(L.nar ? 34 : 50, (L.H - 3 * bh) / 2 + 10);
  const cs = L.nar ? Math.min(12.5, (L.W - 2 * L.padX) / 28) : Math.min(17, (L.W - 2 * L.padX - 330) / 28);
  const sx = L.nar ? (L.W - 28 * cs) / 2 : L.padX + 10, bx = L.nar ? L.padX : sx + 28 * cs + 30, bw = L.nar ? L.W - 2 * L.padX : L.W - L.padX - bx;
  blocks.forEach(([ttl, m, acc, note], k) => {
    const y = y0 + k * bh;
    nodes.push({t: 'text', k: 'tt' + k, x: L.nar ? L.W / 2 : sx, y, s: ttl, cls: L.nar ? 't-ttl t-c' : 't-ttl'});
    if (m) nodes.push({t: 'mat', k: 'm' + k, x: sx, y: y + 14, data: [m], cs, kind: 'o', name: k === 1 ? 'A 组 label 有效' : 'B 组 label 有效', label: '', shape: '', vmax: 1, num: false,
      vis: (i, j) => j < Math.floor(seg(t, 0, .5) * 28.99) || t >= 1});
    else nodes.push({t: 'text', k: 'nt' + k, x: L.nar ? L.W / 2 : sx, y: y + 34, s: note, cls: L.nar ? 't-sm t-c' : 't-sm'});
    if (m) nodes.push({t: 'text', k: 'mc' + k, x: L.nar ? L.W / 2 : sx, y: y + 14 + cs + 18, s: `橙色 = 参与 loss（${m.reduce((a, b) => a + b, 0)} / 28）`, cls: L.nar ? 't-sm t-c' : 't-sm'});
    const by = L.nar ? y + 14 + cs + 30 : y + 8;
    nodes.push(...hbars('ac' + k, [{label: '正确率', val: acc, max: 1, vtxt: Math.round(acc * 100) + '%', tone: k === 1 ? 'v' : 'x', tint: .7}], bx, by, bw, 40, seg(t, .4, 1), {lw: 70, vw: 56}));
  });
  return {nodes, ro: '教程原始输出：预训练模型问答正确率 0%；A 组只训 assistant：66%；B 组整条序列都训：0%。'};
 }},
{title: '一个常见的坑：截断切掉了结尾', dur: 4600, hold: 3000,
 body: '<p>如果回复在中间被截断，序列里就找不到结尾的 &lt;|im_end|&gt;\\n。generate_labels 里 <b>while end &lt; len(input_ids)</b> 会一路扫到末尾，把回复之后的所有位置都标成有效，<b>连 pad（id 0）也成了训练目标</b>。</p><p>这是教程 3.2 节的演示：截掉最后 3 个 token 再补 pad，结果 pad 全被当成要学的 token。就算后面没有 pad，被截断的回复也没有结尾，模型学不到何时停。所以要控制 SFT 数据长度（README 推荐 sft_t2t_mini 用 max_seq_len ≈ 768），或先检查并过滤被截断的样本。</p>',
 f: '找不到 eos_id ⇒ end = len(input_ids) ⇒ 回复之后全部有效',
 shapes: [['截断后', '21 个 token + 7 个 pad'], ['有效 label', '11 个，其中 7 个是 pad']],
 code: 'input_ids = self.tokenizer(prompt).input_ids[:self.max_length]   <span class="c"># 截断</span>\n...\nwhile end &lt; len(input_ids):        <span class="c"># 找不到 eos，一直走到末尾</span>\n    if input_ids[end:end + len(self.eos_id)] == self.eos_id: break\n    end += 1',
 draw(L, t) {
  const G = grid(L), cut = t >= .22, toks = cut ? TRUNC : SFT, k = t >= 1 ? 28 : Math.floor(seg(t, .32, .95) * 28.99);
  const nodes = gridNodes(G, toks, i => i < k ? (TRUNC_LAB[i] === -100 ? ['−100', 'ink2'] : (TRUNC[i][2] === 'pad' ? ['0 (pad)', 'k'] : [String(TRUNC_LAB[i]), 'o'])) : null,
    i => ({on: i < k && TRUNC_LAB[i] !== -100, bad: TRUNC[i][2] === 'pad', ex: {o: i < k && TRUNC_LAB[i] === -100 ? .5 : 1}}));
  const p = G.pos[21];
  nodes.push({t: 'path', k: 'cut', d: `M${p[0] - 3} ${p[1] - 4}L${p[0] - 3} ${p[1] + G.ch + 4}`, cls: 'pth', stroke: 'k', sw: 2.5, dash: true, o: seg(t, .05, .2)});
  const bad = TRUNC_LAB.slice(0, k).filter((l, i) => l !== -100 && TRUNC[i][2] === 'pad').length;
  nodes.push({t: 'text', k: 'foot', x: L.W / 2, y: G.bottom + (L.nar ? 18 : 24), s: k ? `被当成训练目标的 pad：${bad} 个` : '回复在「=」后被截断（红色虚线），再补 pad', cls: 't-mid t-c', fill: 'k'});
  return {nodes, ro: k >= 28 ? `labels[17:] = [${TRUNC_LAB.slice(17).join(', ')}]：「3 + 4 =」之后的 7 个 pad 都成了目标，模型会学到「答到一半接着输出 pad」。教程多轮例子里是 8 个。` : '回复「3+4=7」被切成「3+4=」，&lt;|im_end|&gt;\\n 丢了……'};
 }}
];
const P = VZ.player({steps, layout, state: {}});
