/* MiniMind decoder: the whole forward pass, then zoom into the parts */
const TOK = ['我', '爱', '吃', '苹果'], IDS = [463, 2043, 4177, 5504];
const ATT_URL = 'attention.html';
const r = RNG(77);
const xv = Array.from({length: 8}, () => +(gauss(r) * 1.6).toFixed(2));
const rms = Math.sqrt(xv.reduce((a, b) => a + b * b, 0) / 8 + 1e-6);
const gam = Array.from({length: 8}, () => +(1 + gauss(r) * 0.18).toFixed(2));
const xn = xv.map(v => v / rms), xg = xn.map((v, i) => v * gam[i]);
const CAND = [['，', 3.1], ['了', 2.6], ['和', 2.2], ['的', 1.9], ['。', 1.5], ['吗', 0.9], ['香', 0.6], ['派', 0.2]];
const softT = T0 => { const e = CAND.map(c => Math.exp(c[1] / T0)), z = e.reduce((a, b) => a + b, 0); return e.map(x => x / z); };

function layout(W) {
  const nar = W < 640, H = nar ? Math.round(Math.max(560, Math.min(640, W * 1.6))) : Math.round(Math.max(500, Math.min(600, W * 0.62)));
  return {W, H, nar, pad: nar ? 12 : 26};
}
const dot = (k, x, y, o = 1, c = 'accent') => ({t: 'box', k, x: x - 8, y: y - 8, w: 16, h: 16, rx: 8, fill: c, stroke: c, label: '', o});
const go = k => () => P.go(k);

/* overview pipeline, shared keys with later steps */
const PIPE = [
  ['文本「我爱吃苹果」', '', 1, 'x'], ['tokenizer', 'input_ids [1, 4]', 1, 'x'], ['embed_tokens', '[6400, 768] 查表 → [1, 4, 768]', 2, 'x'],
  ['MiniMindBlock × 8', 'RMSNorm → 注意力 → RMSNorm → SwiGLU', 3, 'accent'], ['RMSNorm', '最后一层归一化', 4, 'x'],
  ['lm_head', '[768 → 6400]，与 embed 共享权重', 9, 'o'], ['softmax + 采样', '下一个 token', 10, 's']];
function pipe(L, t, hiIdx) {
  const n = PIPE.length, bw = Math.min(L.nar ? L.W - 2 * L.pad : 430, L.W - 2 * L.pad), gapv = 14;
  const bh = Math.min(58, (L.H - 40 - gapv * (n - 1)) / n), x = (L.W - bw) / 2, y0 = (L.H - (n * bh + (n - 1) * gapv)) / 2;
  const nodes = [];
  PIPE.forEach(([lab, sb, stp, c], i) => {
    const y = y0 + i * (bh + gapv);
    nodes.push({t: 'box', k: 'pp' + i, x, y, w: bw, h: bh, label: lab, sub: sb, lcls: 't-mid', fill: c, tint: i === hiIdx ? .3 : (i === 3 ? .14 : .06), stroke: i === hiIdx || i === 3 ? c : null, sw: i === 3 ? 2 : 1.5, click: go(stp)});
    if (i) nodes.push({t: 'path', k: 'pa' + i, d: `M${L.W / 2} ${y - gapv + 1}L${L.W / 2} ${y - 2}`, cls: 'arr', mk: 'ink2'});
  });
  const yy = y0 + bh / 2 + t * (n - 1) * (bh + gapv);
  nodes.push(dot('dot', x + bw - 18, yy, t > 0 && t < 1 ? 1 : 0));
  return nodes;
}

/* residual stream with 8 blocks */
function stream(L, t, opts = {}) {
  const nodes = [], nb = 8, top = 50, bot = L.H - 40, bandX = L.nar ? L.pad + 26 : L.W * 0.3;
  const bw = Math.min(L.nar ? L.W - bandX - L.pad - 46 : 320, L.W - bandX - 120), gh = (bot - top) / nb, bh = gh - 12;
  nodes.push({t: 'box', k: 'band', x: bandX - 9, y: top - 20, w: 18, h: bot - top + 30, rx: 9, fill: 'x', tint: .22, stroke: 'x', label: ''});
  nodes.push({t: 'text', k: 'bandl', x: bandX, y: top - 28, s: '残差流 hidden_states [1, 4, 768]', cls: L.nar ? 't-sm' : 't-mid', fill: 'ink'});
  const cur = Math.min(nb - 1, Math.floor(t * nb));
  for (let b = 0; b < nb; b++) {
    const y = top + b * gh, bx = bandX + 44, on = t > 0 && t < 1 && b === cur;
    nodes.push({t: 'box', k: 'blk' + b, x: bx, y, w: bw, h: bh, rx: 8, label: `第 ${b + 1} 层 Block`, sub: L.nar ? '' : 'h ← h + Attn(Norm(h))；h ← h + FFN(Norm(h))', lcls: 't-sm', fill: 'accent', tint: on ? .3 : .08, stroke: on ? 'accent' : null, click: go(4)});
    nodes.push({t: 'path', k: 'bo' + b, d: `M${bandX + 9} ${y + bh * .3}L${bx - 3} ${y + bh * .3}`, cls: 'arr', mk: 'ink2'});
    nodes.push({t: 'path', k: 'bi' + b, d: `M${bx - 3} ${y + bh * .75}L${bandX + 12} ${y + bh * .75}`, cls: 'arr', mk: 'ink2'});
    nodes.push({t: 'text', k: 'pl' + b, x: bandX + 20, y: y + bh * .75 - 5, s: '+', cls: 't-mid', fill: 'accent'});
  }
  nodes.push(dot('dot', bandX, top - 10 + t * (bot - top + 10), t > 0 && t < 1 ? 1 : 0));
  return nodes;
}

const steps = [
{title: '全景：一个 token 从进到出', dur: 3600, hold: 2400,
 body: '<p>MiniMind 是标准的 <b>decoder-only Transformer</b>。一句话进来，先切成 token、查表变成向量，然后穿过 8 个结构完全相同的 Block，最后经过 RMSNorm 和 lm_head 变成 6400 个词的打分，取最后一个位置采样出下一个字。</p><p>蓝点就是数据的路线。<b>点任意一个方框</b>可以直接跳到对应的放大讲解。</p>',
 f: 'logits = lm_head(Norm(Block<sub>8</sub>(…Block<sub>1</sub>(E[ids]))))',
 shapes: [['input_ids', '[1, 4]'], ['hidden_states', '[1, 4, 768]，每层都不变'], ['logits', '[1, 4, 6400]']],
 code: 'hidden_states = self.embed_tokens(input_ids)\nfor layer in self.layers:\n    hidden_states, present = layer(hidden_states, position_embeddings, ...)\nhidden_states = self.norm(hidden_states)\nlogits = self.lm_head(hidden_states)',
 draw: (L, t) => pipe(L, t, -1)},
{title: 'Tokenizer：字变成编号', dur: 1200, hold: 2000,
 body: '<p>BPE tokenizer 把文本切成词表里存在的片段。MiniMind 的词表只有 <b>6400</b> 个 token，所以常用汉字多半是单字，「苹果」这种高频词才会合成一个。</p><p>词表小是 MiniMind 能做到 64M 参数的关键之一：embedding 只占 6400×768 ≈ 4.9M。</p>',
 f: '「我爱吃苹果」→ [463, 2043, 4177, 5504]',
 shapes: [['input_ids', '[1, 4]'], ['vocab_size', '6400']],
 code: 'self.vocab_size = kwargs.get("vocab_size", 6400)',
 draw(L, t) {
  const n = pipe(L, 0, 1).filter(x => x.k !== 'dot' && x.k !== 'pp1' && x.k !== 'pp0' && x.k !== 'pa1');
  const nodes = n.map(x => ({...x, o: 0}));
  const cw = L.nar ? 64 : 84, gp = 14, tw = 4 * cw + 3 * gp, x0 = (L.W - tw) / 2, y = Math.max(L.H * .45, 200);
  TOK.forEach((s, i) => {
    nodes.push({t: 'box', k: 'tk' + i, x: x0 + i * (cw + gp), y, w: cw, h: 56, label: s, sub: String(IDS[i]), lcls: 't-ttl', fill: 'x', tint: .06, from: [L.W / 2 - cw / 2, y - 40]});
  });
  nodes.push({t: 'box', k: 'pp1', x: (L.W - 220) / 2, y: y - 90, w: 220, h: 46, label: 'tokenizer.encode', lcls: 't-mid', fill: 'x', tint: .14, stroke: 'x'});
  nodes.push({t: 'path', k: 'tka', d: `M${L.W / 2} ${y - 42}L${L.W / 2} ${y - 6}`, cls: 'arr', mk: 'ink2'});
  const tw0 = Math.min(260, L.W - 2 * L.pad);
  nodes.push({t: 'box', k: 'pp0', x: (L.W - tw0) / 2, y: y - 176, w: tw0, h: 46, label: '文本「我爱吃苹果」', lcls: 't-mid', fill: 'x', tint: .06});
  nodes.push({t: 'path', k: 'pa1', d: `M${L.W / 2} ${y - 128}L${L.W / 2} ${y - 92}`, cls: 'arr', mk: 'ink2'});
  return nodes;
 }},
{title: 'Embedding：编号变成 768 维向量', dur: 1800, hold: 2200,
 body: '<p><b>embed_tokens</b> 是一张 [6400, 768] 的表，按编号取行。4 个 token 得到 [1, 4, 768] 的 hidden_states，这就是后面所有层读写的「残差流」的起点。</p><p>注意这里<b>没有加位置向量</b>：MiniMind 的位置信息由每层注意力里的 RoPE 提供。</p>',
 f: 'h<sub>0</sub> = E[input_ids]',
 shapes: [['E', '[6400, 768] ≈ 4.92M 参数'], ['h<sub>0</sub>', '[1, 4, 768]']],
 code: 'self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)\nhidden_states = self.dropout(self.embed_tokens(input_ids))',
 draw(L, t) {
  const nodes = [], cw = L.nar ? 58 : 76, tabX = L.nar ? L.pad + cw + 30 : L.W * .38, tabW = 46, ty = 34, th = L.H - 90;
  const outX = tabX + tabW + (L.nar ? 34 : 70), outW = Math.min(L.W - outX - L.pad, L.nar ? 160 : 300), rh = Math.min(46, th / 6);
  const oy = (L.H - 4 * rh - 3 * 10) / 2;
  nodes.push({t: 'box', k: 'tab', x: tabX, y: ty, w: tabW, h: th, rx: 6, fill: 'x', tint: .1, label: ''});
  nodes.push({t: 'text', k: 'tabl', x: tabX + tabW / 2, y: ty + th + 24, s: 'E [6400, 768]', cls: 't-sm t-c'});
  TOK.forEach((s, i) => {
    const sy = ty + 4 + IDS[i] / 6400 * (th - 8), cy = oy + i * (rh + 10) + rh / 2, a = seg(t, i * .2, i * .2 + .4);
    nodes.push({t: 'box', k: 'tk' + i, x: tabX - cw - 26, y: sy - 20, w: cw, h: 40, label: s, sub: '', lcls: 't-ttl', fill: 'x', tint: .06});
    nodes.push({t: 'box', k: 'st' + i, x: tabX - 3, y: sy - 3, w: tabW + 6, h: 6, rx: 2, fill: 'x', label: '', o: .3 + .7 * a});
    nodes.push({t: 'path', k: 'sl' + i, d: `M${tabX + tabW + 4} ${sy}C${outX - 30} ${sy},${outX - 34} ${cy},${outX - 6} ${cy}`, cls: 'arr', mk: 'ink2', o: a});
    nodes.push({t: 'box', k: 'hr' + i, x: outX, y: cy - rh / 2, w: outW, h: rh, rx: 6, fill: 'x', tint: .12 + .1 * i, label: `${s} 的 768 维向量`, lcls: 't-sm', o: a});
  });
  nodes.push({t: 'text', k: 'hl', x: outX + outW / 2, y: oy + 4 * rh + 3 * 10 + 26, s: 'h_{0}  [1, 4, 768]', cls: 't-big sm t-c'});
  return nodes;
 }},
{title: '残差流：8 层轮流读写同一条「主干」', dur: 4200, hold: 2400,
 body: '<p>理解整个模型最好的图：hidden_states 像一条从上到下的<b>主干道</b>。每个 Block 从主干读一份拷贝，算出一个增量，再<b>加回</b>主干（h ← h + f(h)），主干本身从不被替换。</p><p>好处：梯度可以沿着加法直通到底层，几十层也训得动；每层只需学「补充什么」。点任意一层可以看 Block 内部。</p>',
 f: 'h<sub>l+1</sub> = h<sub>l</sub> + f<sub>l</sub>(h<sub>l</sub>)',
 shapes: [['每层输入输出', '[1, 4, 768]'], ['层数', 'num_hidden_layers = 8']],
 code: 'self.layers = nn.ModuleList(\n    [MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])',
 draw: (L, t) => stream(L, t)},
{title: '放大一个 Block：Pre-Norm 两个子层', dur: 4200, hold: 2400,
 body: '<p>每个 MiniMindBlock 有两个子层，各自带残差：先 <b>RMSNorm → 注意力</b>，加回；再 <b>RMSNorm → SwiGLU 前馈</b>，加回。</p><p>归一化放在子层<b>之前</b>（Pre-Norm），残差那条线上没有任何归一化，这比原版 Transformer 的 Post-Norm 稳定得多，是现代 LLM 的标准做法。点方框看细节。</p>',
 f: 'h = x + Attn(Norm<sub>1</sub>(x));&nbsp; out = h + FFN(Norm<sub>2</sub>(h))',
 shapes: [['input_layernorm', 'RMSNorm(768)'], ['self_attn', '见注意力动画'], ['post_attention_layernorm', 'RMSNorm(768)'], ['mlp', 'SwiGLU 768 → 2432 → 768']],
 code: 'residual = hidden_states\nhidden_states, present = self.self_attn(\n    self.input_layernorm(hidden_states), position_embeddings, ...)\nhidden_states += residual\nhidden_states = hidden_states + self.mlp(\n    self.post_attention_layernorm(hidden_states))',
 draw(L, t) {
  const nodes = [], bw = Math.min(L.nar ? L.W - 2 * L.pad - 60 : 320, 320), cx = L.nar ? L.pad + 60 + bw / 2 : L.W / 2 + 40, x = cx - bw / 2;
  const items = [['x（来自残差流）', 'x', 3, 1], ['RMSNorm', 'x', 5, 0], ['注意力 self_attn', 'q', 6, 0], ['⊕', 'accent', -1, 2], ['RMSNorm', 'x', 5, 0], ['SwiGLU 前馈 mlp', 'o', 7, 0], ['⊕', 'accent', -1, 2], ['输出 → 下一层', 'x', 3, 1]];
  const gp = 12, bh = Math.min(50, (L.H - 30 - gp * 7) / 8), y0 = (L.H - (8 * bh + 7 * gp)) / 2, ys = [];
  items.forEach(([lab, c, stp, kind], i) => {
    const y = y0 + i * (bh + gp); ys.push(y);
    const w = kind === 2 ? bh : bw;
    nodes.push({t: 'box', k: 'bz' + i, x: cx - w / 2, y, w, h: bh, rx: kind === 2 ? bh / 2 : 10, label: lab, lcls: kind === 2 ? 't-ttl' : 't-mid', fill: c, tint: kind === 1 ? .06 : .16, stroke: kind ? c : null, click: stp >= 0 ? go(stp) : null});
    if (i) nodes.push({t: 'path', k: 'bza' + i, d: `M${cx} ${y - gp + 1}L${cx} ${y - 2}`, cls: 'arr', mk: 'ink2'});
  });
  const lx = x - 34;
  [[0, 3], [3, 6]].forEach(([a, b], k) => nodes.push({t: 'path', k: 'rs' + k, d: `M${x} ${ys[a] + bh / 2}L${lx} ${ys[a] + bh / 2}L${lx} ${ys[b] + bh / 2}L${cx - bh / 2 - 3} ${ys[b] + bh / 2}`, cls: 'arr a', mk: 'accent'}));
  nodes.push({t: 'text', k: 'rsl', x: lx - 8, y: (ys[1] + ys[2]) / 2 + bh / 2, s: L.nar ? '残差' : '残差（原样直通）', cls: 't-sm t-e', fill: 'accent'});
  const route = [0, 1, 2, 3, 4, 5, 6, 7], f = t * 7, i0 = Math.min(6, Math.floor(f)), fr = f - i0;
  nodes.push(dot('dot', cx + bw / 2 - 16, ys[route[i0]] + bh / 2 + fr * (bh + gp), t > 0 && t < 1 ? 1 : 0));
  return nodes;
 }},
{title: 'RMSNorm：只缩放，不平移', dur: 2600, hold: 2600,
 body: '<p>RMSNorm 先算向量的<b>均方根</b> RMS = √(mean(x²) + ε)，把每一维除以它，让向量的「大小」回到 1 左右；再乘一个可学习的逐维权重 γ。</p><p>和 LayerNorm 比，它<b>不减均值、没有偏置</b>，少一次统计量、更快，效果几乎一样，所以 LLaMA 系模型都用它。下面是一个 8 维的真实例子。</p>',
 f: 'y = x / √(mean(x²) + ε) ⊙ γ',
 shapes: [['x, y', '[…, 768]'], ['γ (weight)', '[768]，初始化为 1'], ['ε', 'rms_norm_eps = 1e-6']],
 code: 'def norm(self, x):\n    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)\ndef forward(self, x):\n    return (self.weight * self.norm(x.float())).type_as(x)',
 draw(L, t) {
  const nodes = [], a = ease(seg(t, .1, .5)), b = ease(seg(t, .6, 1));
  const vals = xv.map((v, i) => lerp(lerp(v, xn[i], a), xg[i], b));
  const pw = L.W - 2 * L.pad, bwid = Math.min(54, (pw - 7 * 10) / 8), tot = 8 * bwid + 7 * 10, x0 = (L.W - tot) / 2;
  const base = L.H * .48, sc = (L.H * .34) / Math.max(...xv.map(Math.abs));
  nodes.push({t: 'path', k: 'axis', d: `M${x0 - 10} ${base}L${x0 + tot + 10} ${base}`, cls: 'pth', stroke: 'line', sw: 1.5});
  vals.forEach((v, i) => {
    const h = Math.max(2, Math.abs(v) * sc), x = x0 + i * (bwid + 10);
    nodes.push({t: 'box', k: 'rb' + i, x, y: v >= 0 ? base - h : base, w: bwid, h, rx: 4, fill: v >= 0 ? 'x' : '#c08a3e', label: '', o: .9});
    nodes.push({t: 'text', k: 'rv' + i, x: x + bwid / 2, y: v >= 0 ? base - h - 8 : base + h + 18, s: F(v), cls: 't-sm t-c'});
  });
  const stage = b > 0 ? '⊙ γ 之后' : (a > 0 ? '除以 RMS 之后' : '原始 x');
  nodes.push({t: 'text', k: 'rst', x: L.W / 2, y: 34, s: stage, cls: 't-ttl t-c'});
  return {nodes, ro: `RMS = √(mean(x²)) = √(${(xv.reduce((s, v) => s + v * v, 0) / 8).toFixed(2)}) = <b>${rms.toFixed(2)}</b>；除完以后向量的 RMS = 1.00。γ = [${gam.map(g => g.toFixed(2)).join(', ')}]（这里给了一组示例值，训练前全是 1）`};
 }},
{title: '注意力子层（GQA）', dur: 2000, hold: 2600,
 body: `<p>这一步在<a href="${ATT_URL}">注意力 QKV 动画</a>里有 16 步逐格演示。这里只看它在 Block 中的规模：<span class="q">q_proj 768 → 768</span>（8 头 × 96），<span class="k">k_proj</span>、<span class="v">v_proj</span> 各 768 → 384（4 头 × 96），打分前做 QK-Norm 和 RoPE，最后 o_proj 768 → 768。</p><p>注意力是 Block 里<b>唯一让不同位置交换信息</b>的地方；其余部分都是逐 token 独立计算。</p>`,
 f: 'Attn(x) = softmax(QK<sup>T</sup>/√96 + mask)·V·W<sub>O</sub>',
 shapes: [['q_proj, o_proj', '768×768 = 589,824'], ['k_proj, v_proj', '768×384 = 294,912'], ['每层合计', '1,769,472']],
 code: 'xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)\n...\noutput = self.o_proj(output)',
 draw(L, t) {
  const nodes = [], pw = L.W - 2 * L.pad, cx = L.W / 2;
  const rows = [['q_proj', 'q', 768, '[1, 4, 8, 96]'], ['k_proj', 'k', 384, '[1, 4, 4, 96]'], ['v_proj', 'v', 384, '[1, 4, 4, 96]']];
  const maxW = Math.min(pw - (L.nar ? 0 : 160), 520), y0 = 60, rh = 44;
  nodes.push({t: 'box', k: 'ain', x: cx - maxW / 2, y: 14, w: maxW, h: 34, rx: 8, label: 'Norm(x)  [1, 4, 768]', lcls: 't-sm', fill: 'x', tint: .1});
  rows.forEach(([nm, c, d, sh], i) => {
    const w = maxW * d / 768, y = y0 + 20 + i * (rh + 14), a = seg(t, i * .15, i * .15 + .4);
    nodes.push({t: 'box', k: 'ap' + i, x: cx - maxW / 2, y, w, h: rh, rx: 8, label: `${nm}  768 → ${d}`, lcls: 't-sm', fill: c, tint: .22, stroke: c, o: .2 + .8 * a});
    if (!L.nar) nodes.push({t: 'text', k: 'as' + i, x: cx - maxW / 2 + w + 12, y: y + rh / 2 + 5, s: sh, cls: 't-sm', o: a});
  });
  const y2 = y0 + 20 + 3 * (rh + 14) + 10;
  const mid = [['QK-Norm + RoPE（只作用于 q、k）', 'accent'], ['repeat_kv：4 组 KV → 8 头', 'k'], ['softmax(QKᵀ/√96 + 因果 mask) · V', 's'], ['o_proj  768 → 768', 'o']];
  mid.forEach(([s, c], i) => {
    const y = y2 + i * 52, a = seg(t, .45 + i * .12, .6 + i * .12);
    nodes.push({t: 'box', k: 'am' + i, x: cx - maxW / 2, y, w: maxW, h: 40, rx: 8, label: s, lcls: 't-sm', fill: c, tint: .12, o: .15 + .85 * a});
  });
  return nodes;
 }},
{title: 'SwiGLU 前馈：先变宽、门控、再变窄', dur: 3600, hold: 2600,
 body: '<p>前馈层对每个 token 单独做：用 <b>gate_proj</b> 和 <b>up_proj</b> 把 768 维各自升到 2432 维；gate 过 SiLU 激活后<b>逐元素乘</b> up，相当于让一路决定另一路「放行多少」；最后 <b>down_proj</b> 压回 768。</p><p>2432 = ⌈768·π/64⌉·64（约 3.17 倍）。SwiGLU 有三个矩阵，所以中间层比经典 4 倍 FFN 窄，参数量相近。FFN 占了整个模型约 <b>70%</b> 的参数，一般认为知识主要存在这里。</p>',
 f: 'FFN(x) = W<sub>down</sub>( SiLU(W<sub>gate</sub>x) ⊙ W<sub>up</sub>x ),&nbsp; SiLU(z) = z·σ(z)',
 shapes: [['gate_proj, up_proj', '768 → 2432'], ['down_proj', '2432 → 768'], ['每层合计', '3 × 768 × 2432 = 5,603,328']],
 code: 'self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)\nself.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)\nself.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)\nreturn self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))',
 draw(L, t) {
  const nodes = [], pw = L.W - 2 * L.pad, cx = L.W / 2, maxW = Math.min(pw, L.nar ? pw : 560), u = maxW / 2432;
  const st = [['x', 768, 'x', 0], ['gate_proj(x)  2432', 2432, 'o', 1], ['up_proj(x)  2432', 2432, 'v', 1], ['SiLU(gate) ⊙ up  2432', 2432, 's', 2], ['down_proj → 768', 768, 'x', 3]];
  const bh = 40, gp = L.nar ? 30 : 34; let y = 30;
  st.forEach(([lab, d, c, ph], i) => {
    const a = seg(t, ph * .22, ph * .22 + .3), w = d * u;
    const yy = i === 2 ? y - bh - 8 + bh + 8 : y;
    nodes.push({t: 'box', k: 'fb' + i, x: cx - w / 2, y: yy, w, h: bh, rx: 8, label: lab, lcls: 't-sm', fill: c, tint: .2, stroke: c, o: .12 + .88 * a});
    if (i === 1) { y += bh + 8; return; }
    y += bh + gp;
  });
  const ys = [30, 30 + bh + gp, 30 + 2 * bh + gp + 8, 30 + 3 * bh + 2 * gp + 8, 30 + 4 * bh + 3 * gp + 8];
  [[0, 1], [2, 3], [3, 4]].forEach(([a, b], k) => nodes.push({t: 'path', k: 'fa' + k, d: `M${cx} ${ys[a] + bh + 2}L${cx} ${ys[b] - 3}`, cls: 'arr', mk: 'ink2', o: seg(t, k * .25, k * .25 + .2)}));
  // SiLU inset
  const iw = Math.min(200, pw * .5), ih = 90, ix = L.nar ? L.pad : L.W - L.pad - iw, iy = L.H - ih - 34;
  const fx = z => z / (1 + Math.exp(-z)); let d = '';
  for (let k = 0; k <= 60; k++) { const z = -6 + k * .2, px = ix + (z + 6) / 12 * iw, py = iy + ih * .78 - fx(z) / 6 * ih * .75; d += (k ? 'L' : 'M') + px.toFixed(1) + ' ' + py.toFixed(1); }
  nodes.push({t: 'path', k: 'six', d: `M${ix} ${iy + ih * .78}L${ix + iw} ${iy + ih * .78}M${ix + iw / 2} ${iy}L${ix + iw / 2} ${iy + ih}`, cls: 'pth', stroke: 'line', sw: 1, o: seg(t, .4, .7)});
  nodes.push({t: 'path', k: 'sic', d, cls: 'pth', stroke: 's', sw: 2.5, o: seg(t, .4, .7)});
  nodes.push({t: 'text', k: 'sil', x: ix, y: iy - 8, s: 'SiLU(z) = z·σ(z)：负半轴不完全截断', cls: 't-sm', o: seg(t, .4, .7)});
  return nodes;
 }},
{title: '叠 8 层，形状始终不变', dur: 4800, hold: 2200,
 body: '<p>同一个 Block 结构重复 8 次（参数各自独立）。每层的输入输出都是 [1, 4, 768]，所以层可以任意堆叠；越往上，每个位置的向量里混入了越多上下文信息。</p><p>MiniMind 默认 8 层 × 768 维；想要更大模型，就加宽 hidden_size 或加深层数（MoE 版本则把 FFN 换成多个专家）。</p>',
 f: 'h<sub>8</sub> = Block<sub>8</sub> ∘ … ∘ Block<sub>1</sub>(h<sub>0</sub>)',
 shapes: [['每层参数', '≈ 7.37M'], ['8 层合计', '≈ 59.0M']],
 code: 'for layer, past_key_value in zip(self.layers, past_key_values):\n    hidden_states, present = layer(hidden_states, position_embeddings, ...)',
 draw: (L, t) => stream(L, t)},
{title: 'lm_head：变回 6400 个词的打分', dur: 2400, hold: 2600,
 body: '<p>最后一层输出再过一次 RMSNorm，然后 <b>lm_head</b> 把每个位置的 768 维向量投影成 6400 维 <b>logits</b>，每一维是一个候选 token 的分数。</p><p>MiniMind 设置了 <b>tie_word_embeddings</b>：lm_head 的权重就是 embed_tokens 的那张表（转置使用），省下 4.9M 参数，约占总量的 7.7%。生成时只需要<b>最后一个位置</b>的 logits。</p>',
 f: 'logits = Norm(h<sub>8</sub>) · E<sup>T</sup>',
 shapes: [['E（共享）', '[6400, 768]'], ['logits', '[1, 4, 6400]，生成时取 [:, -1, :]']],
 code: 'self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)\nif self.config.tie_word_embeddings:\n    self.model.embed_tokens.weight = self.lm_head.weight',
 draw(L, t) {
  const nodes = [], pw = L.W - 2 * L.pad, x0 = L.pad;
  const hy = 40, hw = Math.min(pw, 380), hx = (L.W - hw) / 2;
  nodes.push({t: 'box', k: 'pp4', x: hx, y: hy, w: hw, h: 44, label: 'RMSNorm(h_{8})  取「苹果」位置', lcls: 't-sm', fill: 'x', tint: .1});
  nodes.push({t: 'box', k: 'pp5', x: hx, y: hy + 74, w: hw, h: 50, label: 'lm_head  768 → 6400', sub: '权重 = E（共享）', lcls: 't-mid', fill: 'o', tint: .2, stroke: 'o'});
  nodes.push({t: 'path', k: 'la1', d: `M${L.W / 2} ${hy + 46}L${L.W / 2} ${hy + 71}`, cls: 'arr', mk: 'ink2'});
  const by = hy + 180, bh = L.H - by - 60, nb = L.nar ? 48 : 96, bw = pw / nb;
  const rr = RNG(5); const lg = Array.from({length: nb}, () => gauss(rr) * .8);
  [7, 19, 33, 41].forEach((k, i) => { if (k < nb) lg[k] = 2.4 + i * .3; });
  const a = ease(t), mx = Math.max(...lg);
  lg.forEach((v, k) => {
    const h = Math.max(2, (v + 2.4) / (mx + 2.4) * bh * a);
    nodes.push({t: 'box', k: 'lb' + k, x: x0 + k * bw + .5, y: by + bh - h, w: Math.max(1.5, bw - 1.5), h, rx: 1, fill: v > 2 ? 's' : 'x', label: '', o: v > 2 ? 1 : .35, sw: 0, stroke: v > 2 ? 's' : 'bg'});
  });
  nodes.push({t: 'path', k: 'la2', d: `M${L.W / 2} ${hy + 126}L${L.W / 2} ${by - 8}`, cls: 'arr', mk: 'ink2'});
  nodes.push({t: 'text', k: 'lbt', x: L.W / 2, y: by + bh + 26, s: `logits：6400 个分数（这里只画了 ${nb} 个示意）`, cls: 't-sm t-c'});
  return nodes;
 }},
{title: '采样：温度与 top-p', dur: 1800, hold: 3000,
 body: '<p>logits 经过 softmax 变成概率，再从中<b>采样</b>一个 token。<b>温度 T</b> 先把 logits 除以 T：T 小分布更尖、回答更保守；T 大更平、更有创造性。</p><p><b>top-p</b> 只保留累计概率达到 p 的最少候选，其余清零后再采样。MiniMind 的 generate 默认 temperature = 0.85、top_p = 0.85。点下面的温度试试。候选词和分数是示意值。</p>',
 f: 'p<sub>i</sub> = softmax(z / T)<sub>i</sub>',
 shapes: [['temperature', '默认 0.85'], ['top_p', '默认 0.85'], ['top_k', '默认 50']],
 code: 'def generate(self, inputs=None, ..., temperature=0.85, top_p=0.85, top_k=50, ...)',
 draw(L, t, st) {
  const T0 = st.temp || 0.85, p = softT(T0), nodes = [], pw = L.W - 2 * L.pad;
  const chips = [0.5, 0.85, 1.5], cw = 92;
  chips.forEach((c, i) => nodes.push({t: 'box', k: 'tc' + i, x: L.W / 2 - (3 * cw + 20) / 2 + i * (cw + 10), y: 16, w: cw, h: 38, label: 'T = ' + c, lcls: 't-sm', fill: 'accent', tint: c === T0 ? .9 : .06, tc: c === T0 ? 'lt' : null, click: () => { st.temp = c; P.render(); }}));
  const lw = L.nar ? 36 : 54, bx = L.pad + lw, bwMax = pw - lw - 60, rh = Math.min(40, (L.H - 120) / 8 - 8), y0 = 80;
  let cum = 0, cut = false;
  CAND.forEach(([s], i) => {
    const kept = !cut; cum += p[i]; if (cum >= 0.85) cut = true;
    const y = y0 + i * (rh + 8), w = Math.max(3, p[i] * bwMax / Math.max(...p) * ease(t));
    nodes.push({t: 'text', k: 'cl' + i, x: bx - 12, y: y + rh / 2 + 6, s, cls: 't-ttl t-e'});
    nodes.push({t: 'box', k: 'cb' + i, x: bx, y, w, h: rh, rx: 5, fill: 's', tint: kept ? .75 : .12, stroke: kept ? 's' : null, label: ''});
    nodes.push({t: 'text', k: 'cp' + i, x: bx + w + 8, y: y + rh / 2 + 5, s: (p[i] * 100).toFixed(1) + '%', cls: 't-sm'});
  });
  const kept = (() => { let c = 0, n = 0; for (const v of p) { n++; c += v; if (c >= .85) break; } return n; })();
  return {nodes, ro: `T = ${T0}：top-p = 0.85 保留前 <b>${kept}</b> 个候选（深色），在它们之间重新归一化后随机抽一个。T 越大，被保留的候选越多。`};
 }},
{title: '自回归：采出来的字接回输入', dur: 4800, hold: 2400,
 body: '<p>采样得到的新 token 拼到序列末尾，再整个送进模型预测下一个，直到生成结束符 <b>&lt;|im_end|&gt;</b>（eos_token_id = 2）或达到长度上限。</p><p>每一步如果都从头重算前面所有 token 会很浪费，所以实际用 <b>KV Cache</b> 只算新 token，见 KV Cache 动画。下面的续写只是示意。</p>',
 f: 'x<sub>t+1</sub> ~ p(· | x<sub>1</sub>, …, x<sub>t</sub>)',
 shapes: [['每步输入', '[1, t]（用 KV cache 时只有 [1, 1]）']],
 code: 'next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)\ninput_ids = torch.cat((input_ids, next_token), dim=-1)',
 draw(L, t) {
  const seq = ['我', '爱', '吃', '苹果', '，', '因为', '很', '甜', '<|im_end|>'], n = 4 + Math.min(5, Math.floor(t * 5.01));
  const nodes = [], cw = L.nar ? 52 : 66, gp = 8, perRow = Math.max(3, Math.floor((L.W - 2 * L.pad + gp) / (cw + gp)));
  const rows = Math.ceil(seq.length / perRow), x0 = (L.W - Math.min(seq.length, perRow) * (cw + gp) + gp) / 2;
  seq.forEach((s, i) => {
    const r = Math.floor(i / perRow), c = i % perRow, x = x0 + c * (cw + gp), y = L.H * .55 + r * 58;
    const w = s.length > 3 ? cw + 0 : cw;
    nodes.push({t: 'box', k: 'sq' + i, x, y, w, h: 46, label: s.length > 3 ? 'eos' : s, lcls: 't-ttl', fill: i < 4 ? 'x' : 's', tint: i < 4 ? .06 : .25, stroke: i === n - 1 && i >= 4 ? 's' : null, o: i < n ? 1 : 0, from: i >= 4 ? [L.W / 2 - cw / 2, L.H * .2] : null});
  });
  const mw = Math.min(260, L.W - 2 * L.pad);
  nodes.push({t: 'box', k: 'mdl', x: (L.W - mw) / 2, y: L.H * .14, w: mw, h: 56, label: 'MiniMind', sub: '输入当前整段序列 → 下一个 token', lcls: 't-ttl', fill: 'accent', tint: .12, stroke: 'accent'});
  nodes.push({t: 'path', k: 'lp1', d: `M${L.W / 2 - 40} ${L.H * .55 - 10}C${L.W / 2 - 40} ${L.H * .4},${L.W / 2 - 40} ${L.H * .32},${L.W / 2 - 40} ${L.H * .14 + 60}`, cls: 'arr', mk: 'ink2'});
  nodes.push({t: 'path', k: 'lp2', d: `M${L.W / 2 + 40} ${L.H * .14 + 60}C${L.W / 2 + 40} ${L.H * .32},${L.W / 2 + 40} ${L.H * .4},${L.W / 2 + 40} ${L.H * .55 - 10}`, cls: 'arr a', mk: 'accent'});
  nodes.push({t: 'text', k: 'lpt', x: L.W / 2 + 50, y: L.H * .4, s: '采样一个，接到末尾', cls: 't-sm', fill: 'accent'});
  nodes.push({t: 'text', k: 'lpt2', x: L.W / 2 - 50, y: L.H * .4, s: '整段送回', cls: 't-sm t-e'});
  return {nodes, ro: `第 ${Math.max(0, n - 4)} 步：序列长度 ${n}` + (n === 9 ? '，生成了结束符，停止。' : '')};
 }},
{title: '参数都在哪：约 63.9M', dur: 2200, hold: 4000,
 body: '<p>把官方 768 × 8 配置的参数逐项加起来：FFN 占大头，其次是注意力，embedding（与 lm_head 共享）只算一次。合计 <b>63,912,192 ≈ 63.9M</b>，和第 1 章里数出来的一致。</p><p>面试常问「7B 模型的参数主要在哪」：答案同样是 FFN 和注意力的投影矩阵，embedding 占比随词表大小变化。</p>',
 f: '4.92M + 8 × (1.77M + 5.60M + 1728) + 768 ≈ 63.9M',
 shapes: [['embedding（共享）', '4,915,200'], ['注意力 × 8', '14,155,776'], ['FFN × 8', '44,826,624'], ['RMSNorm 全部', '14,592']],
 code: '<span class="c"># 第 1 章：sum(p.numel() for p in model.parameters())</span>',
 draw(L, t) {
  const items = [['FFN（SwiGLU）× 8', 44826624, 'o'], ['注意力 × 8', 14155776, 'q'], ['embedding / lm_head', 4915200, 'x'], ['RMSNorm', 14592, 'accent']];
  const nodes = [], pw = L.W - 2 * L.pad, rh = 46, y0 = (L.H - items.length * (rh + 40)) / 2 + 10, tot = items.reduce((s, x) => s + x[1], 0);
  items.forEach(([lab, v, c], i) => {
    const y = y0 + i * (rh + 40), w = Math.max(4, v / items[0][1] * (pw - 90) * ease(seg(t, i * .15, i * .15 + .5)));
    nodes.push({t: 'text', k: 'pl' + i, x: L.pad, y: y - 8, s: lab, cls: 't-mid'});
    nodes.push({t: 'box', k: 'pb' + i, x: L.pad, y, w, h: rh, rx: 6, fill: c, tint: .7, stroke: c, label: ''});
    nodes.push({t: 'text', k: 'pv' + i, x: L.pad + w + 10, y: y + rh / 2 + 5, s: (v / 1e6).toFixed(2) + 'M · ' + (v / tot * 100).toFixed(1) + '%', cls: 't-sm'});
  });
  return nodes;
 }}
];
const P = VZ.player({steps, layout, state: {temp: 0.85}});
