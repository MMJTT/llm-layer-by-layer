/* ---------- data: one toy preference pair from the 05 notebook's task ---------- */
const BETA = 0.15;
/* the real token sequence of the chosen sample (MiniTokenizer, empty think block removed) */
const SEQ = ['<s>', 'us', 'er', '\\n', '3', '+', '4', '等于', '多少', '？', '</s>', '\\n', '<s>', 'ass', 'ist', 'ant', '\\n', '3', '+', '4', '=', '7', '</s>', '\\n'];
const MSK = SEQ.map((_, j) => j >= 17 ? 1 : 0);
/* illustrative per-token log-probs of the answer tokens (SFT model, so policy = ref at the start) */
const LPC = [-0.04, -0.02, -0.09, -0.01, -0.51, -0.03, -0.01];
const LPR = LPC.map((v, i) => i === 4 ? -1.39 : v);
const sum = a => a.reduce((x, y) => x + y, 0);
const REF = {c: +sum(LPC).toFixed(2), r: +sum(LPR).toFixed(2)};
const polH = s => ({c: REF.c + 0.45 * s, r: REF.r - 9.5 * s});   /* healthy: chosen a bit up, rejected down */
const polX = s => ({c: REF.c - 5.0 * s, r: REF.r - 15 * s});      /* too-big lr: both go down */
const marg = p => (p.c - REF.c) - (p.r - REF.r);
const sig = x => 1 / (1 + Math.exp(-x));
const lossOf = h => Math.log1p(Math.exp(-BETA * h));
const wOf = h => BETA * sig(-BETA * h);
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
const curveD = (f, a, b, X, Y, n = 140) => { let d = ''; for (let i = 0; i <= n; i++) { const v = a + (b - a) * i / n; d += (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(f(v)).toFixed(1); } return d; };
function plot(k, bx, xr, yr, o = {}) {
  const X = v => bx.x + (v - xr[0]) / (xr[1] - xr[0]) * bx.w;
  const Y = v => bx.y + bx.h - (v - yr[0]) / (yr[1] - yr[0]) * bx.h;
  const n = [{t: 'path', k: k + 'ax', d: `M${bx.x} ${Y(yr[0])}H${bx.x + bx.w + 6}`, cls: 'arr', mk: 'ink2'},
    {t: 'path', k: k + 'ay', d: `M${bx.x} ${Y(yr[0])}V${bx.y - 8}`, cls: 'arr', mk: 'ink2'}];
  (o.xt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'xt' + i, d: `M${X(v)} ${Y(yr[0])}v5`, cls: 'arr'});
    n.push(tx(k + 'xl' + i, X(v), Y(yr[0]) + 21, o.xf ? o.xf(v) : F(v, 0), 't-sm t-c'));
  });
  (o.yt || []).forEach((v, i) => {
    n.push({t: 'path', k: k + 'yt' + i, d: `M${bx.x - 5} ${Y(v)}h5`, cls: 'arr'});
    n.push(tx(k + 'yl' + i, bx.x - 8, Y(v) + 5, o.yf ? o.yf(v) : F(v, 2), 't-sm t-e'));
  });
  if (o.xn) n.push(tx(k + 'xn', bx.x + bx.w, Y(yr[0]) - 10, o.xn, 't-sm t-e'));
  if (o.yn) n.push(tx(k + 'yn', bx.x + 8, bx.y - 2, o.yn, 't-sm'));
  return {X, Y, n};
}

/* the 2×2 (or 2×3) table of sequence log-probs, shared by steps 4 and 5 */
function grid(L, s, ratio) {
  const nar = L.nar, hw = nar ? 82 : 140, cw = nar ? (ratio ? 88 : 120) : Math.min(170, (L.W - 2 * L.pad - 140 - 28) / 3), chh = nar ? 60 : 76, g = nar ? 6 : 14;
  const nc = ratio ? 3 : 2, tw = hw + nc * cw + (nc - 1) * g, x0 = Math.round((L.W - tw) / 2);
  const blockH = 52 + 2 * chh + g + (ratio ? 170 : 110), y0 = Math.max(18, Math.round((L.H - blockH) / 2)) + 44;
  const p = polH(s), val = [[p.c, REF.c, p.c - REF.c], [p.r, REF.r, p.r - REF.r]];
  const nodes = [];
  const heads = [['π_{θ}', 'q', '训练中'], ['π_{ref}', 'x', '冻结'], ['r', 'o', '对数比']];
  for (let c = 0; c < nc; c++) {
    const cx = x0 + hw + c * (cw + g) + cw / 2;
    nodes.push(tx('gh' + c, cx, y0 - 24, heads[c][0], 't-big sm t-c', heads[c][1]));
    nodes.push(tx('ghs' + c, cx, y0 - 6, heads[c][2], 't-sm t-c'));
  }
  [['chosen', 'v', 'y_{c}：3+4=7'], ['rejected', 'k', 'y_{r}：3+4=8']].forEach(([nm, col, sb], r) => {
    const y = y0 + 4 + r * (chh + g);
    nodes.push(tx('gr' + r, x0, y + chh / 2 - 3, nm, 't-mid', col));
    nodes.push(tx('grs' + r, x0, y + chh / 2 + 16, sb, 't-sm'));
    for (let c = 0; c < nc; c++) {
      const v = val[r][c];
      nodes.push({t: 'box', k: `gc${r}${c}`, x: x0 + hw + c * (cw + g), y, w: cw, h: chh, rx: 8, label: c === 2 ? P1(v) : F(v), lcls: nar ? 't-big sm' : 't-big',
        fill: c === 2 ? 'o' : col, tint: c === 2 ? .14 : .1, stroke: ['q', 'x', 'o'][c]});
    }
  });
  return {nodes, x0, y0, bottom: y0 + 4 + 2 * chh + g, val, p};
}

/* derivation cards (steps 8–9) */
function cards(L) {
  const nar = L.nar;
  return [
    {ttl: '① RLHF 的目标', ln: ['max_{π} E[ r(x,y) ] − β·KL( π ‖ π_{ref} )'], note: '奖励要高，又不能离 SFT 模型太远'},
    {ttl: '② 这个问题有闭式最优解', ln: ['π^{*}(y|x) = π_{ref}(y|x)·exp( r(x,y) / β ) / Z(x)'], note: nar ? 'Z(x) 要对所有回答求和，算不出来' : 'Z(x) = Σ_{y} π_{ref}(y|x)·exp(r/β)：要对所有可能回答求和，算不出来'},
    {ttl: '③ 取对数、移项：用策略表示奖励', ln: ['r(x,y) = β·log π^{*}(y|x) / π_{ref}(y|x)'], z: '+ β·log Z(x)'},
    {ttl: '④ Bradley–Terry：只看奖励之差', ln: ['P(y_{w} ≻ y_{l} | x) = σ( r(x,y_{w}) − r(x,y_{l}) )'], note: '同一个 x，两边的 β·log Z(x) 一减就没了'},
    {ttl: '⑤ 极大似然，π^{*} 换成 π_{θ} = DPO loss', ln: nar ? ['L = −log σ( β·log π_{θ}(y_{w})/π_{ref}(y_{w})', ['− β·log π_{θ}(y_{l})/π_{ref}(y_{l}) )', 30]] : ['L_{DPO} = −log σ( β·log π_{θ}(y_{w})/π_{ref}(y_{w}) − β·log π_{θ}(y_{l})/π_{ref}(y_{l}) )']}
  ];
}
function deriv(L, win, t, strike) {
  const C = cards(L), nodes = [], w = Math.min(L.W - 2 * L.pad, 700), x = Math.round((L.W - w) / 2), lh = L.nar ? 25 : 28, g = L.nar ? 9 : 12;
  const hs = C.map(c => 34 + (c.ln.length + (c.z ? 1 : 0)) * lh + (c.note ? 20 : 0) + 4);
  const tot = hs.reduce((a, b) => a + b, 0) + g * (C.length - 1);
  let y = Math.max(10, Math.round((L.H - tot) / 2));
  const sp = strike ? seg(t, strike[0], strike[1]) : 0;
  C.forEach((c, i) => {
    const wi = win[i], a = wi === 'on' ? 1 : wi ? seg(t, wi[0], wi[1]) : 0, cur = Array.isArray(wi);
    const op = .22 + .78 * a;
    nodes.push({t: 'box', k: 'cd' + i, x, y, w, h: hs[i], rx: 10, label: '', fill: 'accent', tint: cur ? .07 : .02, stroke: cur ? 'accent' : null, o: op});
    nodes.push(tx('ct' + i, x + 14, y + 22, c.ttl, 't-sm', 'accent', .4 + .6 * a));
    c.ln.forEach((s, j) => nodes.push(tx(`cl${i}${j}`, x + 14 + (Array.isArray(s) ? s[1] : 0), y + 34 + (j + .72) * lh, Array.isArray(s) ? s[0] : s, 't-big sm', null, a)));
    let yy = y + 34 + c.ln.length * lh;
    if (c.z) {
      const zx = x + 14 + (L.nar ? 66 : 140), zy = yy + .72 * lh, zw = 92;
      nodes.push(tx('cz', zx, zy, c.z, 't-big sm', 's', a));
      nodes.push({t: 'path', k: 'czs', d: `M${zx - 4} ${zy - 6}L${zx - 4 + (zw + 8) * Math.max(.001, sp)} ${zy - 6}`, cls: 'pth', stroke: 's', sw: 2.5, o: sp > 0 ? a : 0});
      nodes.push(tx('czl', zx + zw + 14, zy - 1, sp > .5 ? '相减时抵消' : '只和 x 有关', 't-sm', 's', a));
      yy += lh;
    }
    if (c.note) nodes.push(tx('cn' + i, x + 14, yy + 14, c.note, 't-sm', null, a));
    y += hs[i] + g;
  });
  return nodes;
}

/* ---------- steps ---------- */
const steps = [
{title: '偏好数据：同一个问题，一好一坏', dur: 1600, hold: 2600,
 body: '<p>SFT 要标准答案；DPO 只要知道<b>两个回答里哪个更好</b>。每条数据是同一个 prompt 下的一对回答：<span class="v">chosen（好）</span>和 <span class="k">rejected（差）</span>。</p><p>沿用第 5 章的玩具任务：个位数加法。教程的 <b>dpo_toy.jsonl</b> 有 100 对，rejected 是把结果故意改错 1～2，所以这里「3+4=8」是按这个规则举的例子。</p><p>注意两条回答<b>只差一个 token</b>。后面算 log 概率之差时，其余 token 会正好抵消，梯度几乎全落在这一格上。</p>',
 f: '(x, y<sub>c</sub>, y<sub>r</sub>) = (「3+4等于多少？」, 「3+4=7」, 「3+4=8」)',
 shapes: [['一行 jsonl', '{"chosen": [user, assistant], "rejected": [user, assistant]}']],
 code: '{"chosen":   [{"role": "user", "content": "0+0等于多少？"},\n              {"role": "assistant", "content": "0+0=0"}],\n "rejected": [{"role": "user", "content": "0+0等于多少？"},\n              {"role": "assistant", "content": "0+0=2"}]}\n<span class="c"># dpo_toy.jsonl 的第一行，格式和官方 dpo.jsonl 一样</span>',
 draw(L, t) {
  const n = [], nar = L.nar, cw = nar ? 44 : 60, g = nar ? 6 : 10, lw = nar ? 86 : 120, ch = nar ? 44 : 50;
  const tot = lw + 5 * cw + 4 * g, x0 = Math.round((L.W - tot) / 2), xs = x0 + lw;
  const pw = Math.min(330, L.W - 2 * L.pad), py = Math.round((L.H - (nar ? 360 : 330)) / 2);
  n.push({t: 'box', k: 'pr', x: (L.W - pw) / 2, y: py, w: pw, h: 62, label: '3+4等于多少？', lcls: 't-ttl', sub: 'prompt x：两条回答共用', fill: 'x', tint: .07, stroke: 'x'});
  const yc = py + 62 + (nar ? 70 : 62), yr = yc + ch + (nar ? 34 : 30);
  n.push({t: 'path', k: 'pa', d: `M${L.W / 2} ${py + 66}L${L.W / 2} ${yc - 14}`, cls: 'arr', mk: 'ink2'});
  n.push(tx('pal', L.W / 2 + 8, (py + 66 + yc - 14) / 2 + 4, '两种回答', 't-sm'));
  [['chosen', 'v', '好回答', ['3', '+', '4', '=', '7'], yc], ['rejected', 'k', '差回答', ['3', '+', '4', '=', '8'], yr]].forEach(([nm, col, sb, tk, y], r) => {
    n.push(tx('rl' + r, x0, y + ch / 2 - 3, nm, 't-mid', col, seg(t, r * .25, r * .25 + .3)));
    n.push(tx('rs' + r, x0, y + ch / 2 + 16, sb, 't-sm', null, seg(t, r * .25, r * .25 + .3)));
    tk.forEach((s, j) => n.push({t: 'box', k: `ch${r}${j}`, x: xs + j * (cw + g), y, w: cw, h: ch, label: s, lcls: 't-ttl', fill: col, tint: j === 4 ? .22 : .1, stroke: col,
      o: seg(t, r * .25 + j * .05, r * .25 + j * .05 + .25), from: [L.W / 2 - cw / 2, py + 10]}));
  });
  const rx = xs + 4 * (cw + g) - 6;
  n.push(ring('diff', rx, yc - 6, cw + 12, yr + ch - yc + 12, seg(t, .75, 1)));
  n.push(tx('dl', L.W / 2, yr + ch + 40, '框里：两条回答只差「结果」这一个 token', 't-sm t-c', 'accent', seg(t, .75, 1)));
  n.push(tx('nt', L.W / 2, Math.min(L.H - 24, yr + ch + 90), '教程数据 dpo_toy.jsonl：100 对；官方 dpo.jsonl 约 53MB', 't-sm t-c', null, seg(t, .8, 1)));
  return n;
 }},
{title: '两个模型：π<sub>θ</sub> 训练，π<sub>ref</sub> 冻结', dur: 1800, hold: 2800,
 body: '<p>DPO 要<b>两个模型</b>：<span class="q">policy π<sub>θ</sub></span> 是要训练的模型；<b>reference π<sub>ref</sub></b> 是同一份 SFT 权重再加载一次，冻结不动，当作「出发点」。</p><p>chosen 和 rejected 拼成一个 batch 一起前向：<b>前一半是 chosen，后一半是 rejected</b>。batch_size=4 实际要算 8 条序列。</p><p>显存账：两个模型 + 两倍序列，所以同样显存下 batch 比 SFT 小。工业界常把 ref 的 log 概率提前离线算好存下来，训练时就不用加载 ref。</p>',
 f: 'x = cat([x<sub>chosen</sub>, x<sub>rejected</sub>]) <span class="n">→ 两个模型各前向一次</span>',
 shapes: [['x', '[2B, T]（前 B 条 chosen，后 B 条 rejected）'], ['policy_log_probs', '[2B, T]，有梯度'], ['ref_log_probs', '[2B, T]，torch.no_grad()']],
 code: 'model, tokenizer = init_model(lm_config, args.from_weight)  <span class="c"># full_sft</span>\nref_model, _ = init_model(lm_config, args.from_weight)\nref_model.eval(); ref_model.requires_grad_(False)\n...\nx = torch.cat([x_chosen, x_rejected], dim=0)\nwith torch.no_grad():\n    ref_logits = ref_model(x).logits\nref_log_probs = logits_to_log_probs(ref_logits, y)\nlogits = model(x).logits\npolicy_log_probs = logits_to_log_probs(logits, y)',
 draw(L, t) {
  const n = [], nar = L.nar, lab = ['chosen 1', 'chosen 2', 'rejected 1', 'rejected 2'], col = ['v', 'v', 'k', 'k'];
  const M = [['pol', 'π_{θ}', 'policy · 可训练', 'q', false], ['ref', 'π_{ref}', 'reference · 冻结', 'x', true]];
  const O = ['policy_log_probs', 'ref_log_probs'];
  if (nar) {
    const dy = Math.max(0, Math.round((L.H - 480) / 2)), bw = (L.W - 2 * L.pad - 18) / 4, by = 58 + dy;
    n.push(tx('ttl', L.W / 2, 30 + dy, '同一份 full_sft 权重加载两次', 't-mid t-c'));
    lab.forEach((s, i) => n.push({t: 'box', k: 'b' + i, x: L.pad + i * (bw + 6), y: by, w: bw, h: 40, label: s, lcls: 't-sm', fill: col[i], tint: .12, stroke: col[i]}));
    n.push(tx('bl', L.W / 2, by + 62, 'batch = 2B 条：前一半 chosen，后一半 rejected', 't-sm t-c'));
    const mw = (L.W - 2 * L.pad - 14) / 2, my = by + 120, mh = 84, oy = my + mh + 66;
    M.forEach(([k, lb, sb, c, fr], i) => {
      const x = L.pad + i * (mw + 14), a = seg(t, .15 + i * .15, .5 + i * .15);
      n.push({t: 'path', k: 'in' + i, d: `M${L.W / 2} ${by + 72}C${L.W / 2} ${my - 20},${x + mw / 2} ${my - 30},${x + mw / 2} ${my - 6}`, cls: 'arr', mk: 'ink2', o: a});
      n.push({t: 'box', k: k, x, y: my, w: mw, h: mh, label: lb, lcls: 't-big', sub: sb, fill: c, tint: fr ? .07 : .14, stroke: c, dash: fr, sw: 2});
      n.push({t: 'path', k: 'ou' + i, d: `M${x + mw / 2} ${my + mh + 4}L${x + mw / 2} ${oy - 6}`, cls: 'arr', mk: 'ink2', o: seg(t, .5 + i * .15, .8 + i * .15)});
      n.push({t: 'box', k: 'o' + i, x, y: oy, w: mw, h: 52, label: O[i], lcls: 't-sm', sub: '[2B, T]', fill: c, tint: .05, o: seg(t, .5 + i * .15, .8 + i * .15)});
      n.push(tx('gr' + i, x + mw / 2 + 8, my + mh + 36, fr ? 'no_grad' : '有梯度', 't-sm', fr ? null : 'q', a));
    });
    n.push(tx('mem', L.W / 2, oy + 96, '显存：2 个模型 + 2 倍序列', 't-sm t-c', null, seg(t, .8, 1)));
    n.push(tx('mem2', L.W / 2, oy + 118, '常见优化：提前离线算好 ref 的 log 概率', 't-sm t-c', null, seg(t, .8, 1)));
  } else {
    const aw = L.W - 2 * L.pad, cA = aw * .2, cB = aw * .3, cC = aw * .26, gp = (aw - cA - cB - cC) / 2;
    const xA = L.pad, xB = xA + cA + gp, xC = xB + cB + gp, cy = L.H / 2 - 10;
    n.push(tx('ttl', L.W / 2, 34, '同一份 full_sft 权重加载两次：一个训练，一个冻结', 't-mid t-c'));
    lab.forEach((s, i) => n.push({t: 'box', k: 'b' + i, x: xA, y: cy - 98 + i * 50, w: cA, h: 42, label: s, lcls: 't-mid', fill: col[i], tint: .12, stroke: col[i]}));
    n.push(tx('bl', xA + cA / 2, cy + 128, 'batch = 2B 条序列', 't-sm t-c'));
    M.forEach(([k, lb, sb, c, fr], i) => {
      const y = cy - 104 + i * 128, a = seg(t, .15 + i * .15, .5 + i * .15);
      n.push({t: 'path', k: 'in' + i, d: `M${xA + cA + 6} ${cy}C${xB - gp * .4} ${cy},${xB - gp * .6} ${y + 40},${xB - 6} ${y + 40}`, cls: 'arr', mk: 'ink2', o: a});
      n.push({t: 'box', k: k, x: xB, y, w: cB, h: 80, label: lb, lcls: 't-big', sub: sb, fill: c, tint: fr ? .07 : .14, stroke: c, dash: fr, sw: 2});
      n.push(tx('gr' + i, xB + cB / 2, y + 102, fr ? 'eval() · requires_grad_(False)' : '有梯度 · AdamW 更新', 't-sm t-c', fr ? null : 'q', a));
      n.push({t: 'path', k: 'ou' + i, d: `M${xB + cB + 6} ${y + 40}L${xC - 6} ${y + 40}`, cls: 'arr', mk: 'ink2', o: seg(t, .5 + i * .15, .8 + i * .15)});
      n.push({t: 'box', k: 'o' + i, x: xC, y: y + 14, w: cC, h: 52, label: O[i], lcls: 't-sm', sub: '[2B, T]', fill: c, tint: .05, o: seg(t, .5 + i * .15, .8 + i * .15)});
    });
    n.push(tx('mem', L.W / 2, L.H - 26, '显存：2 个模型 + 2 倍序列 → batch 比 SFT 小；常见优化是提前离线算好 ref 的 log 概率', 't-sm t-c', null, seg(t, .8, 1)));
  }
  return n;
 }},
{title: '序列 log 概率：只累加回答部分', dur: 6000, hold: 2200,
 body: '<p>一条回答的概率是每个 token 条件概率的乘积，取 log 就变成<b>求和</b>：log π(y|x) = Σ<sub>t</sub> log π(y<sub>t</sub> | x, y<sub>&lt;t</sub>)。</p><p>但 prompt 不是模型写的，不该算进来。Dataset 生成 <b>loss_mask</b>：从 <code>&lt;|im_start|&gt;assistant\\n</code> 之后一直标到 <code>&lt;|im_end|&gt;\\n</code>，只有这些位置是 1（这条样本按 80% 的情况去掉了空 think 块）。图里 &lt;s&gt; 表示 &lt;|im_start|&gt;，&lt;/s&gt; 表示 &lt;|im_end|&gt;。</p><p>注意是<b>求和不是平均</b>：长回答的 log 概率天然更小，chosen、rejected 长度差很多时会引入长度偏置（SimPO 改用平均）。每格的 log p 是示意数字。</p>',
 f: 'log π(y|x) = Σ<sub>t</sub> mask<sub>t</sub> · log p<sub>t</sub>',
 shapes: [['log_probs', '[2B, T, V] → gather → [2B, T]'], ['mask', '[2B, T]，回答部分为 1'], ['序列 log 概率', '[2B]']],
 code: 'def logits_to_log_probs(logits, labels):\n    log_probs = F.log_softmax(logits, dim=2)\n    log_probs_per_token = torch.gather(log_probs, dim=2,\n        index=labels.unsqueeze(2)).squeeze(-1)\n    return log_probs_per_token\n<span class="c"># dpo_loss 的第一行：</span>\npolicy_log_probs = (policy_log_probs * mask).sum(dim=1)',
 draw(L, t) {
  const n = [], nar = L.nar, cols = nar ? 8 : 12, gx = nar ? 4 : 6;
  const cw = Math.min(62, (L.W - 2 * L.pad - (cols - 1) * gx) / cols), ch = 34, rowH = ch + 58, rows = Math.ceil(SEQ.length / cols);
  const tw = cols * cw + (cols - 1) * gx, x0 = Math.round((L.W - tw) / 2);
  const blockH = 52 + rows * rowH + (nar ? 120 : 96), y0 = Math.round((L.H - blockH) / 2) + 52;
  const rev = t >= 1 ? SEQ.length : Math.floor(t * SEQ.length), hi = Math.min(SEQ.length - 1, rev);
  n.push(tx('ttl', L.W / 2, y0 - 34, 'chosen 序列：π_{θ} 给每个 token 的 log p', 't-mid t-c'));
  n.push(tx('leg', L.W / 2, y0 - 12, '每一列：token / mask / log p', 't-sm t-c'));
  let acc = 0, k = 0;
  SEQ.forEach((s, j) => {
    const r = Math.floor(j / cols), c = j % cols, x = x0 + c * (cw + gx), y = y0 + r * rowH, m = MSK[j];
    const lp = m ? LPC[k++] : null;
    if (m && j < rev) acc += lp;
    n.push({t: 'box', k: 'tk' + j, x, y, w: cw, h: ch, rx: 7, label: s, lcls: nar ? 't-sm' : 't-mid', fill: m ? 'v' : 'x', tint: m ? .16 : .05, stroke: m ? 'v' : null, o: m ? 1 : .7});
    n.push(tx('mk' + j, x + cw / 2, y + ch + 19, String(m), 't-sm t-c', m ? 'v' : null, m ? 1 : .8));
    n.push(tx('lp' + j, x + cw / 2, y + ch + 40, m && j < rev ? F(lp) : '', 't-sm t-c', 'q'));
  });
  const hr = Math.floor(hi / cols), hc = hi % cols;
  n.push(ring('hl', x0 + hc * (cw + gx) - 3, y0 + hr * rowH - 3, cw + 6, ch + 52, t < 1 ? 1 : 0));
  const ys = y0 + rows * rowH + 18;
  if (nar) {
    n.push(tx('sm1', L.W / 2, ys + 10, 'log π_{θ}(y_{c}|x) = Σ mask · log p', 't-big sm t-c'));
    n.push(tx('sm2', L.W / 2, ys + 44, '= ' + F(acc), 't-big t-c', 'q'));
    n.push(tx('sm3', L.W / 2, ys + 82, 'rejected 同理，只有「8」那格不同：' + F(REF.r), 't-sm t-c', null, t >= 1 ? 1 : 0));
  } else {
    n.push(tx('sm1', L.W / 2 - 20, ys + 16, 'log π_{θ}(y_{c}|x) = Σ mask · log p =', 't-big t-e'));
    n.push(tx('sm2', L.W / 2 - 8, ys + 16, F(acc), 't-big', 'q'));
    n.push(tx('sm3', L.W / 2, ys + 56, 'rejected 同理，只有「8」那一格不同：log π_{θ}(y_{r}|x) = ' + F(REF.r), 't-sm t-c', null, t >= 1 ? 1 : 0));
  }
  const s = SEQ[hi], m = MSK[hi];
  const ro = m ? `位置 ${hi}「${s.replace('<', '&lt;').replace('>', '&gt;')}」：mask = 1，log p = <b>${F(LPC[hi - 17])}</b>，累计 = <b>${F(acc)}</b>`
    : `位置 ${hi}「${s.replace('<', '&lt;').replace('>', '&gt;')}」：属于 prompt，mask = 0，不计入（累计仍为 ${F(acc)}）`;
  return {nodes: n, ro: t >= 1 ? `7 个回答 token 相加：${LPC.map(v => F(v)).join(' + ')} = <b>${F(REF.c)}</b>。prompt 的 17 个位置全部乘 0。` : ro};
 }},
{title: '四个 log 概率', dur: 1400, hold: 2600,
 body: '<p>两个模型 × 两条回答，得到 4 个序列 log 概率。<span class="v">chosen</span> 的 log 概率更大（−0.71 &gt; −1.59），说明 SFT 模型本来就更偏向正确答案，只是还不够确定。</p><p>训练一开始 π<sub>θ</sub> 和 π<sub>ref</sub> 是同一份权重，所以<b>两列完全相同</b>。代码按 batch 的前后两半把它们切出来。</p><p>notebook 实测：初始 DPO loss = 0.6931 = log 2，正好对应「两列相同」。</p>',
 f: 'log π<sub>θ</sub>(y<sub>c</sub>), log π<sub>θ</sub>(y<sub>r</sub>), log π<sub>ref</sub>(y<sub>c</sub>), log π<sub>ref</sub>(y<sub>r</sub>)',
 shapes: [['每个量', '[B]（B 个偏好对）']],
 code: 'batch_size = ref_log_probs.shape[0]\nchosen_ref_log_probs = ref_log_probs[:batch_size // 2]\nreject_ref_log_probs = ref_log_probs[batch_size // 2:]\nchosen_policy_log_probs = policy_log_probs[:batch_size // 2]\nreject_policy_log_probs = policy_log_probs[batch_size // 2:]',
 draw(L, t) {
  const G = grid(L, 0, false), n = G.nodes;
  n.forEach((nd, i) => { if (nd.k.startsWith('gc')) nd.o = seg(t, (+nd.k[2] * 2 + +nd.k[3]) * .15, (+nd.k[2] * 2 + +nd.k[3]) * .15 + .4); });
  const y = G.bottom + 34;
  n.push(tx('n1', L.W / 2, y, '初始 π_{θ} = π_{ref}：两列完全相同', 't-sm t-c', 'accent', seg(t, .7, 1)));
  n.push(tx('n2', L.W / 2, y + 26, 'policy_log_probs[:B] → chosen 行', 't-sm t-c', null, seg(t, .7, 1)));
  n.push(tx('n3', L.W / 2, y + 48, 'policy_log_probs[B:] → rejected 行', 't-sm t-c', null, seg(t, .7, 1)));
  return n;
 }},
{title: '对数比 r = 隐式奖励', dur: 4200, hold: 2600,
 body: '<p>每条回答各算一个<b>对数比</b>：<span class="o">r = log π<sub>θ</sub>(y) − log π<sub>ref</sub>(y)</span>，即「训练让这条回答的概率变了多少」。乘上 β 就是 DPO 的<b>隐式奖励</b>：DPO 训出来的模型本身就是一个奖励模型。</p><p>动画模拟训练过程（示意数字）：<span class="v">chosen</span> 的 log 概率略升，<span class="k">rejected</span> 的大幅下降。π<sub>ref</sub> 一列始终不动，它定义了奖励的零点。</p><p>notebook 训练时盯的正是这两个量：chosen 应该涨、rejected 应该跌；batch 里 r<sub>c</sub> &gt; r<sub>r</sub> 的比例叫 <b>reward accuracy</b>。</p>',
 f: 'r̂(y) = β · ( log π<sub>θ</sub>(y) − log π<sub>ref</sub>(y) ) <span class="n">（β = 0.15）</span>',
 shapes: [['r<sub>c</sub>, r<sub>r</sub>', '[B]']],
 code: '<span class="c"># 教程 train_dpo 里记录的指标</span>\npol = (policy_log_probs * mask).sum(1)\nrefs = (ref_log_probs * mask).sum(1)\nr = beta * (pol - refs)\nreward_acc = (r[:bs] > r[bs:]).float().mean()',
 draw(L, t) {
  const s = ease(t), G = grid(L, s, true), n = G.nodes, p = G.p;
  const rc = BETA * (p.c - REF.c), rr = BETA * (p.r - REF.r);
  const cx = L.W / 2, half = Math.min(260, L.W / 2 - L.pad - 64), sc = half / 1.5, y = G.bottom + 50, bh = L.nar ? 26 : 30;
  n.push(tx('bt', cx, y - 14, '隐式奖励 β · r', 't-sm t-c'));
  n.push({t: 'path', k: 'b0', d: `M${cx} ${y - 4}V${y + 2 * bh + 18}`, cls: 'arr'});
  n.push(fp('bc', rp(cx, y, Math.max(.5, rc * sc), bh, 4), 'v'));
  n.push(fp('br', rp(cx, y + bh + 10, Math.min(-.5, rr * sc), bh, 4), 'k'));
  n.push(tx('bcl', cx - 8, y + bh / 2 + 5, 'chosen', 't-sm t-e', 'v'));
  n.push(tx('bcv', cx + rc * sc + 8, y + bh / 2 + 5, P1(rc), 't-sm', 'v'));
  n.push(tx('brl', cx + 8, y + bh * 1.5 + 15, 'rejected', 't-sm', 'k'));
  n.push(tx('brv', cx + rr * sc - 8, y + bh * 1.5 + 15, P1(rr), 't-sm t-e', 'k'));
  return {nodes: n, ro: `r<sub>c</sub> = ${F(p.c)} − (${F(REF.c)}) = <b>${P1(p.c - REF.c)}</b>；r<sub>r</sub> = ${F(p.r)} − (${F(REF.r)}) = <b>${P1(p.r - REF.r)}</b>；r<sub>c</sub> &gt; r<sub>r</sub>，这一对「排对了」`};
 }},
{title: 'margin 与 loss = −log σ(β·h)', dur: 4200, hold: 2600,
 body: '<p>把两个对数比相减得到 <b>margin h = r<sub>c</sub> − r<sub>r</sub></b>。代码里写成 pi_logratios − ref_logratios，只是把四项换了个分组，数值完全一样。</p><p>loss = <span class="s">−log σ(β·h)</span>：起点 h = 0，loss = log 2 ≈ 0.693；h 越大，loss 越接近 0。图上的点就是上一步那段（示意的）训练。</p><p>β 是 sigmoid 的「温度」：β 小，曲线平缓，要把 h 推得很大才满意，模型会离参考模型更远。MiniMind 默认 <b>β = 0.15</b>。用 <b>F.logsigmoid</b> 而不是 log(sigmoid())：后者在 x 很负时下溢成 −inf。</p>',
 f: 'L = −log σ( β · [ (log π<sub>θ</sub>(y<sub>c</sub>) − log π<sub>θ</sub>(y<sub>r</sub>)) − (log π<sub>ref</sub>(y<sub>c</sub>) − log π<sub>ref</sub>(y<sub>r</sub>)) ] )',
 shapes: [['logits = h', '[B]'], ['loss', '标量（对 B 取 mean）']],
 code: 'pi_logratios = chosen_policy_log_probs - reject_policy_log_probs\nref_logratios = chosen_ref_log_probs - reject_ref_log_probs\nlogits = pi_logratios - ref_logratios\nloss = -F.logsigmoid(beta * logits)\nreturn loss.mean()',
 draw(L, t) {
  const s = ease(t), p = polH(s), h = marg(p), ls = lossOf(h), n = [], nar = L.nar;
  let bx;
  if (nar) {
    n.push(tx('e1', L.pad + 6, 36, 'h = r_{c} − r_{r} = ' + F(h), 't-big sm', 'o'));
    n.push(tx('e2', L.pad + 6, 58, '代码：logits = pi_logratios − ref_logratios', 't-sm'));
    n.push(tx('e3', L.pad + 6, 92, 'loss = −log σ(β·h) = ' + F(ls, 3), 't-big sm', 's'));
    bx = {x: L.pad + 40, y: 146, w: L.W - 2 * L.pad - 56, h: L.H - 146 - 64};
  } else {
    const lw = Math.min(320, L.W * .34);
    n.push(tx('e1', L.pad, L.H * .3, 'h = r_{c} − r_{r}', 't-big', 'o'));
    n.push(tx('e1v', L.pad, L.H * .3 + 32, '= ' + F(h), 't-big', 'o'));
    n.push(tx('e2', L.pad, L.H * .3 + 62, 'logits = pi_logratios − ref_logratios', 't-sm'));
    n.push(tx('e3', L.pad, L.H * .3 + 116, 'loss = −log σ(β·h)', 't-big', 's'));
    n.push(tx('e3v', L.pad, L.H * .3 + 148, '= ' + F(ls, 3), 't-big', 's'));
    n.push(tx('e4', L.pad, L.H * .3 + 178, 'β = 0.15', 't-sm'));
    bx = {x: L.pad + lw + 50, y: 40, w: L.W - L.pad - lw - 50 - L.pad - 10, h: L.H - 40 - 70};
  }
  const P = plot('pl', bx, [-30, 30], [0, 5], {xt: [-30, -15, 0, 15, 30], yt: [1, 2, 3, 4], yf: v => F(v, 0), xn: 'h', yn: '−log σ(β·h)'});
  n.push(...P.n);
  n.push({t: 'path', k: 'z0', d: `M${P.X(0)} ${P.Y(0)}V${P.Y(5)}`, cls: 'pth', stroke: 'line', sw: 1.2, dash: true});
  n.push({t: 'path', k: 'cv', d: curveD(lossOf, -30, 30, P.X, P.Y), cls: 'pth', stroke: 's', sw: 3});
  n.push(dotN('p0', P.X(0), P.Y(Math.LN2), 5, 'ink2'));
  n.push(tx('p0l', P.X(0) + 10, P.Y(Math.LN2) - 34, '起点 h = 0', 't-sm'));
  n.push(tx('p0m', P.X(0) + 10, P.Y(Math.LN2) - 14, 'loss = log 2 ≈ 0.693', 't-sm'));
  n.push(dotN('pd', P.X(h), P.Y(ls), 8, 's'));
  n.push(tx('lft', P.X(-22), P.Y(4.5), 'h < 0：排错了，loss 大', 't-sm'));
  return {nodes: n, ro: `h = (${F(p.c)} − (${F(p.r)})) − (${F(REF.c)} − (${F(REF.r)})) = <b>${F(h)}</b>；β·h = ${F(BETA * h)}；loss = −log σ(${F(BETA * h)}) = <b>${F(ls, 3)}</b>`};
 }},
{title: '梯度：排错的样本权重大', dur: 5000, hold: 2400,
 body: '<p>对 θ 求导，梯度只有两个方向：<span class="v">推高 log π<sub>θ</sub>(y<sub>c</sub>)</span>、<span class="k">压低 log π<sub>θ</sub>(y<sub>r</sub>)</span>，前面乘一个权重 <b>β·σ(−β·h)</b>。</p><p>看曲线：h &lt; 0（模型把差回答排在前面）时权重接近 β；h 很大（已经排对）时权重趋近 0。DPO <b>自带难例挖掘</b>，排对了的样本几乎不再更新。</p><p>面试常问的一个推论：loss 只看<b>差值</b>。把两个 log 概率都压低、只要 rejected 掉得更多，loss 照样下降，这埋下了最后一步的失败模式。</p>',
 f: '∇<sub>θ</sub>L = −β · σ(−β·h) · [ ∇log π<sub>θ</sub>(y<sub>c</sub>) − ∇log π<sub>θ</sub>(y<sub>r</sub>) ]',
 shapes: [['权重 β·σ(−β·h)', '每个偏好对一个标量，∈ (0, β)']],
 code: '<span class="c"># loss = -logsigmoid(beta * logits) 自动求导后：</span>\n<span class="c"># d loss / d logits = -beta * sigmoid(-beta * logits)</span>\nloss = -F.logsigmoid(beta * logits)\nloss.mean().backward()',
 draw(L, t) {
  const h = lerp(-20, 25, ease(t)), w = wOf(h), n = [], nar = L.nar;
  let bx, pan;
  if (nar) { pan = {x: L.pad, y: 18, w: L.W - 2 * L.pad, h: 196}; bx = {x: L.pad + 48, y: 262, w: L.W - 2 * L.pad - 62, h: L.H - 262 - 64}; }
  else { const pw = Math.min(300, L.W * .32); pan = {x: L.W - L.pad - pw, y: 30, w: pw, h: L.H - 60}; bx = {x: L.pad + 50, y: 40, w: L.W - 2 * L.pad - pw - 110, h: L.H - 40 - 70}; }
  const P = plot('wl', bx, [-30, 30], [0, .16], {xt: [-30, -15, 0, 15, 30], yt: [.05, .1, .15], xn: 'h', yn: '权重 β·σ(−β·h)'});
  n.push(...P.n);
  n.push({t: 'path', k: 'z0', d: `M${P.X(0)} ${P.Y(0)}V${P.Y(.16)}`, cls: 'pth', stroke: 'line', sw: 1.2, dash: true});
  n.push({t: 'path', k: 'cv', d: curveD(wOf, -30, 30, P.X, P.Y), cls: 'pth', stroke: 's', sw: 3});
  n.push(dotN('pd', P.X(h), P.Y(w), 8, 's'));
  n.push(tx('l1', P.X(-29), P.Y(.06), 'h < 0：排错了', 't-sm'));
  n.push(tx('l2', P.X(-29), P.Y(.06) + 20, '权重 ≈ β', 't-sm'));
  n.push(tx('r1', P.X(nar ? 3 : 6), P.Y(.135), 'h ≫ 0：已排对', 't-sm'));
  n.push(tx('r2', P.X(nar ? 3 : 6), P.Y(.135) + 20, '权重 → 0，几乎不更新', 't-sm'));
  /* push-up / push-down panel */
  const cA = pan.x + pan.w * .28, cB = pan.x + pan.w * .72, bw = Math.min(96, pan.w * .36), my = pan.y + pan.h / 2, bh = 40, len = 18 + 360 * w;
  n.push(tx('ph', pan.x + pan.w / 2, pan.y + 14, 'β·σ(−β·h) = ' + F(w, 3), 't-mid t-c', 's'));
  [['c', cA, 'v', '3+4=7', '推高 chosen', -1], ['r', cB, 'k', '3+4=8', '压低 rejected', 1]].forEach(([k, cx, col, lb, cap, dir]) => {
    n.push({t: 'box', k: 'pb' + k, x: cx - bw / 2, y: my - bh / 2, w: bw, h: bh, label: lb, lcls: 't-ttl', fill: col, tint: .12, stroke: col});
    const y0 = dir < 0 ? my - bh / 2 - 4 : my + bh / 2 + 4;
    n.push({t: 'path', k: 'pa' + k, d: `M${cx} ${y0}L${cx} ${y0 + dir * len}`, cls: 'pth', stroke: col, sw: 4, mk: col});
    n.push(tx('pc' + k, cx, dir < 0 ? my + bh / 2 + 24 : my - bh / 2 - 12, cap, 't-sm t-c', col));
  });
  return {nodes: n, ro: `h = ${F(h)}：权重 β·σ(−β·h) = 0.15 × σ(${F(-BETA * h)}) = <b>${F(w, 3)}</b>${h < 0 ? '，模型把差回答排在前面，更新力度最大' : h > 12 ? '，已经排得很对，几乎不再更新' : ''}`};
 }},
{title: '推导 ①：RLHF 目标有闭式解', dur: 1600, hold: 3200,
 body: '<p>DPO 不是拍脑袋设计的 loss，而是从 RLHF 的目标<b>推</b>出来的。RLHF 想要：奖励 r(x,y) 尽量高，同时用 <b>β·KL</b> 拴住策略，别离参考模型太远。</p><p>把 KL 展开、对每个 x 配方，可以证明最优策略就是「在 π<sub>ref</sub> 的基础上，按奖励的指数重新加权」。问题是归一化常数 <b>Z(x)</b> 要对所有可能的回答求和，根本算不出来。</p>',
 f: 'π<sup>*</sup>(y|x) = π<sub>ref</sub>(y|x) · exp(r(x,y)/β) / Z(x)',
 shapes: [['β', '既是 KL 系数，也是 DPO loss 里的 β']],
 code: '<span class="c"># 练习 4：证明闭式解。提示：把目标改写成</span>\n<span class="c">#   −β·KL(π ‖ π*) + β·log Z(x)</span>\n<span class="c"># KL ≥ 0，当 π = π* 时取等号</span>',
 draw: (L, t) => deriv(L, [[0, .3], [.35, .75], null, null, null], t, null)},
{title: '推导 ②：Bradley–Terry 消掉 Z(x)', dur: 3600, hold: 3600,
 body: '<p>把闭式解<b>反过来写</b>：奖励 = β·log(策略 / 参考) + β·log Z(x)。人类偏好用 <b>Bradley–Terry</b> 模型：y<sub>w</sub> 胜过 y<sub>l</sub> 的概率 = σ(两者奖励之差)。</p><p>关键一步：两条回答的 prompt 相同，<span class="s">β·log Z(x)</span> 一加一减<b>正好抵消</b>。剩下的只有四个能算的 log 概率，再对偏好数据做极大似然，就是 DPO loss。</p><p>面试答法一句话：<b>DPO = 用策略的对数比表示奖励，代入 BT 偏好模型，配分函数相消。</b></p>',
 f: 'P(y<sub>w</sub> ≻ y<sub>l</sub>) = σ( β log π<sub>θ</sub>(y<sub>w</sub>)/π<sub>ref</sub>(y<sub>w</sub>) − β log π<sub>θ</sub>(y<sub>l</sub>)/π<sub>ref</sub>(y<sub>l</sub>) )',
 shapes: [['y<sub>w</sub>, y<sub>l</sub>', '= chosen, rejected（论文记号）']],
 code: 'pi_logratios = chosen_policy_log_probs - reject_policy_log_probs\nref_logratios = chosen_ref_log_probs - reject_ref_log_probs\nlogits = pi_logratios - ref_logratios   <span class="c"># 没有 Z(x)</span>\nloss = -F.logsigmoid(beta * logits)',
 draw: (L, t) => deriv(L, ['on', 'on', [0, .3], [.3, .55], [.65, .95]], t, [.45, .7])},
{title: 'rejected 要是模型自己会犯的错', dur: 2400, hold: 3200,
 body: '<p>notebook 的实验 A：用离线偏好对（rejected = 结果改错 1～2）训练，lr=1e-6 时正确率只从 66% 到 68%，lr=1e-5 反而掉到 52%。</p><p>原因：SFT 模型实际答错 34 题，其中 <b>18 题连「抄题」都抄错</b>，比如「0+1等于多少？」答成「0+0=0」。离线 rejected 的等号左边永远是对的，它描述的错误和模型真实会犯的错不一样（<b>off-policy / 分布偏移</b>）。</p><p>实验 B 改用 SFT 模型<b>自己贪心生成的错答</b>当 rejected（on-policy DPO），同样 lr=1e-6，正确率 66% → <b>84%</b>，换一种问法也从 70% 到 75%。</p>',
 f: 'rejected ← 当前模型自己的错误输出 <span class="n">（on-policy / iterative DPO）</span>',
 shapes: [['离线偏好对', '100 对'], ['on-policy 偏好对', '34 对（SFT 模型答错的题）']],
 code: 'onpolicy = [{"chosen":   [user(q), assistant(good)],\n             "rejected": [user(q), assistant(ans)]}\n            for q, ans, good in wrong]   <span class="c"># ans = 模型自己的错答</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const rows = [['chosen', 'v', '0+1=1', '正确答案'], ['离线 rejected', 'k', '0+1=2', '数据集规则：结果差 1～2'], ['on-policy rejected', 'k', '0+0=0', 'SFT 模型自己的贪心输出']];
  const aw = nar ? L.W - 2 * L.pad : Math.min(L.W * .46, 440), ax = nar ? L.pad : L.pad, cw = nar ? 92 : 110;
  let y = nar ? 64 : L.H / 2 - 150;
  n.push({t: 'box', k: 'q', x: ax, y: y - 46, w: aw, h: 36, label: '0+1等于多少？', lcls: 't-ttl', fill: 'x', tint: .07, stroke: 'x'});
  rows.forEach(([nm, col, ans, note], i) => {
    const yy = y + 10 + i * (nar ? 60 : 70), a = seg(t, i * .18, i * .18 + .3);
    n.push(tx('rn' + i, ax, yy + 16, nm, 't-mid', col, a));
    n.push(tx('rs' + i, ax, yy + 38, note, 't-sm', null, a));
    n.push({t: 'box', k: 'ra' + i, x: ax + aw - cw, y: yy, w: cw, h: 42, label: ans, lcls: 't-ttl', fill: col, tint: .12, stroke: col, o: a, dash: i === 1});
  });
  /* result bars */
  const R = [['SFT 起点', .66, 'x'], ['离线 DPO', .68, 'k'], ['on-policy DPO', .84, 'v']];
  let bx;
  if (nar) bx = {x: L.pad + 36, y: y + 10 + 3 * 60 + 52, w: L.W - 2 * L.pad - 46, h: L.H - (y + 10 + 3 * 60 + 52) - 58};
  else bx = {x: ax + aw + 80, y: 56, w: L.W - L.pad - (ax + aw + 80), h: L.H - 56 - 76};
  const P = plot('rb', bx, [0, 3], [0, 1], {yt: [.5, 1], yf: v => Math.round(v * 100) + '%'});
  n.push(...P.n);
  n.push(tx('rbt', bx.x + bx.w / 2, bx.y - 14, '加法严格正确率（lr = 1e-6）', 't-sm t-c'));
  const bw = bx.w / 3 * .56;
  R.forEach(([nm, v, col], i) => {
    const cx = P.X(i + .5), a = seg(t, .5 + i * .14, .8 + i * .14), vv = v * a;
    n.push(fp('rbb' + i, rp(cx - bw / 2, P.Y(0), bw, P.Y(vv) - P.Y(0), 5), col, i === 0 ? .55 : 1));
    n.push(tx('rbv' + i, cx, P.Y(vv) - 8, Math.round(v * 100) + '%', 't-mid t-c', col, a));
    n.push(tx('rbn' + i, cx, P.Y(0) + 20, nm, 't-sm t-c'));
  });
  return {nodes: n, ro: 'notebook 实测：SFT 模型 100 题答错 34 题，其中 18 题等号左边就不对。离线 DPO lr=1e-6 → 68%，on-policy DPO lr=1e-6 → <b>84%</b>。'};
 }},
{title: '失败模式：chosen 和 rejected 一起掉', dur: 4400, hold: 3600,
 body: '<p>同样的 on-policy 数据，只把学习率调大：lr=3e-6 正确率掉到 <b>33%</b>，lr=1e-5 掉到 <b>2%</b>，「3+4等于多少？」答成「4+4=7」。但它们的 loss 降得更快、reward accuracy 更早到 1。</p><p>notebook 的隐式奖励曲线解释了原因：rejected 一路往下掉，<b>chosen 基本不涨甚至也往下走</b>。loss 只要求差值变大，最省事的办法是把 rejected 压到极低，模型被推离参考模型很远，生成能力被破坏。下图两种情况 margin 一样、loss 一样（柱高是示意数字）。</p><p>对策：学习率要非常小（官方默认 <b>4e-8</b>，注释写「建议 &lt;=5e-8 避免遗忘」）、看生成结果而不是 loss、保存多个 checkpoint；或在 chosen 上加 SFT 项（RPO），notebook 里 lr=1e-5 从 2% 回到 79%。</p>',
 f: 'loss 只依赖 r<sub>c</sub> − r<sub>r</sub> <span class="n">→ 两个都掉、rejected 掉得更多，loss 也会下降</span>',
 shapes: [['官方 --learning_rate', '4e-8'], ['官方 --beta', '0.15'], ['教程实验', 'lr 1e-6 / 3e-6 / 1e-5，150 步']],
 code: '<span class="c"># 官方 train_dpo.py 默认：--learning_rate 4e-8（注释：建议 &lt;=5e-8 避免遗忘），--beta 0.15</span>\n<span class="c"># 教程对照组 RPO / DPO+NLL：在 chosen 上加 SFT 项</span>\nlp_c = (policy_log_probs * mask).sum(1)[:bs] / mask[:bs].sum(1)\nloss = loss - sft_weight * lp_c.mean()',
 draw(L, t) {
  const s = ease(t), n = [], nar = L.nar;
  const pw = nar ? (L.W - 2 * L.pad - 14) / 2 : Math.min(360, (L.W - 2 * L.pad - 60) / 2), gap = nar ? 14 : 60;
  const x0 = Math.round((L.W - 2 * pw - gap) / 2), top = nar ? 30 : 34, ph = L.H - top - (nar ? 170 : 150);
  const yr = [-16, 3.5];
  [['ok', '学习率小（健康）', polH, '66% → 84%', 'v'], ['bad', '学习率过大（崩溃）', polX, '66% → 2%', 'k']].forEach(([k, ttl, fn, res, rc], i) => {
    const px = x0 + i * (pw + gap), p = fn(s), r1 = p.c - REF.c, r2 = p.r - REF.r, h = r1 - r2;
    n.push(tx(k + 't', px + pw / 2, top, ttl, 't-mid t-c', i ? 'k' : null));
    const bx = {x: px + 8, y: top + 26, w: pw - 16, h: ph};
    const Y = v => bx.y + (yr[1] - v) / (yr[1] - yr[0]) * bx.h;
    n.push({t: 'path', k: k + 'z', d: `M${bx.x} ${Y(0)}H${bx.x + bx.w}`, cls: 'arr'});
    n.push(tx(k + 'zl', bx.x + bx.w, Y(0) - 8, nar ? '' : 'r = 0', 't-sm t-e'));
    const bw = Math.min(64, bx.w * .3), c1 = bx.x + bx.w * .28, c2 = bx.x + bx.w * .72;
    n.push(fp(k + 'b1', rp(c1 - bw / 2, Y(0), bw, Y(r1) - Y(0), 4), 'v'));
    n.push(fp(k + 'b2', rp(c2 - bw / 2, Y(0), bw, Y(r2) - Y(0), 4), 'k'));
    n.push(tx(k + 'v1', c1, r1 >= 0 ? Y(r1) - 8 : Y(r1) + 20, P1(r1, 1), 't-sm t-c', 'v'));
    n.push(tx(k + 'v2', c2, Y(r2) + 20, P1(r2, 1), 't-sm t-c', 'k'));
    n.push(tx(k + 'n1', c1, bx.y + 14, 'r_{c}', 't-big sm t-c', 'v'));
    n.push(tx(k + 'n2', c2, bx.y + 14, 'r_{r}', 't-big sm t-c', 'k'));
    const yb = Y(yr[0]) + 40;
    n.push(tx(k + 'm', px + pw / 2, yb, `h = ${F(h, 1)} · loss = ${F(lossOf(h), 2)}`, 't-sm t-c'));
    n.push(tx(k + 'r', px + pw / 2, yb + 24, '正确率 ' + res, 't-mid t-c', rc, seg(t, .7, 1)));
  });
  n.push(tx('ax', L.W / 2, L.H - (nar ? 22 : 14), nar ? '柱高为示意；正确率为 notebook 实测' : '柱 = log π_{θ}(y) − log π_{ref}(y)，柱高为示意；正确率为 notebook 实测', 't-sm t-c'));
  return {nodes: n, ro: `两边 margin h 都 ≈ ${F(marg(polH(s)), 1)}，loss 都是 ${F(lossOf(marg(polH(s))), 3)}。<b>loss 和 reward accuracy 看不出区别，只能看生成结果。</b>`};
 }}
];
const P = VZ.player({steps, layout, state: {}});
