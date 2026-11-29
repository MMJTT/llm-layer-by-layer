/* ---------- data: everything below is computed here with fixed seeds ---------- */
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const stdP = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) * (v - m)))); };     /* unbiased=False */
const lse = z => { const m = Math.max(...z); return m + Math.log(z.reduce((s, a) => s + Math.exp(a - m), 0)); };
const smaxT = (z, T) => { const zz = z.map(v => v / T), L = lse(zz); return zz.map(v => Math.exp(v - L)); };
const sigm = z => 1 / (1 + Math.exp(-z));

/* 1) SFT epochs: degree-9 Chebyshev regression on 10 noisy points, trained with Adam (full batch = 1 epoch) */
const OF = (() => {
  const r = RNG(5), N = 10, D = 9, E = 200, lr = 0.03;
  const xs = Array.from({length: N}, (_, i) => -1 + 2 * (i + 0.5) / N), ys = xs.map(x => Math.sin(Math.PI * x) + 0.35 * gauss(r));
  const xv = Array.from({length: 80}, (_, i) => -1 + 2 * (i + 0.5) / 80), yv = xv.map(x => Math.sin(Math.PI * x));
  const ph = x => { const T_ = [1, x]; for (let k = 2; k <= D; k++) T_.push(2 * x * T_[k - 1] - T_[k - 2]); return T_; };
  const P = xs.map(ph), PV = xv.map(ph), C = D + 1, th = Array(C).fill(0), m = Array(C).fill(0), v = Array(C).fill(0);
  const pred = (f, t) => f.reduce((s, a, j) => s + a * t[j], 0);
  const tr = [], va = [], TH = [];
  for (let e = 0; e <= E; e++) {
    TH.push(th.slice());
    tr.push(mean(P.map((f, i) => (pred(f, th) - ys[i]) ** 2))); va.push(mean(PV.map((f, i) => (pred(f, th) - yv[i]) ** 2)));
    const g = Array(C).fill(0); P.forEach((f, i) => { const d = 2 * (pred(f, th) - ys[i]) / N; f.forEach((a, j) => g[j] += d * a); });
    for (let j = 0; j < C; j++) {
      m[j] = .9 * m[j] + .1 * g[j]; v[j] = .999 * v[j] + .001 * g[j] * g[j];
      th[j] -= lr * (m[j] / (1 - .9 ** (e + 1))) / (Math.sqrt(v[j] / (1 - .999 ** (e + 1))) + 1e-8);
    }
  }
  let best = 1; for (let e = 1; e <= E; e++) if (va[e] < va[best]) best = e;
  const fit = (e, x) => pred(ph(x), TH[e]);
  return {xs, ys, tr, va, E, best, fit};
})();

/* 2) LoRA: ΔW = s·B·A, d = 6, r = 2; first Adam step on B (B starts at 0) */
const LR_ = (() => {
  const r = RNG(20261128), d = 6, rk = 2, alpha = 4, s = alpha / rk, eta = 0.1;
  const A = randM(r, rk, d, 0.6), G = randM(r, d, d, 1.0);                  /* A ~ N(0, σ²)；G = ∂L/∂ΔW */
  const gB = matmul(G, T(A)).map(row => row.map(v => s * v));                /* ∂L/∂B = s·G·Aᵀ  [d, r] */
  const B1 = gB.map(row => row.map(v => -eta * Math.sign(v)));               /* Adam 第一步 = −η·sign(g) */
  const dW = matmul(B1, A).map(row => row.map(v => s * v));
  const B0 = B1.map(row => row.map(() => 0)), dW0 = dW.map(row => row.map(() => 0));
  const gain = -G.reduce((a, row, i) => a + row.reduce((b, gij, j) => b + gij * dW[i][j], 0), 0);
  return {A, B0, B1, dW, dW0, s, alpha, rk, eta, gain};
})();
/* first-step loss decrease vs r for 3 scaling rules × SGD / Adam (same formula as notebook §2.2) */
const RS = [1, 2, 4, 8, 16, 32, 64];
const RULES = [['固定 α=8：s = 8/r', r => 8 / r, 'k'], ['固定 α/r：s = 2', () => 2, 'v'], ['rsLoRA：s = 4/√r', r => 4 / Math.sqrt(r), 'q']];
const FS = (() => {
  const d = 32, trials = 12, out = {sgd: [], adam: []};
  for (const opt of ['sgd', 'adam']) for (const [, f] of RULES) {
    const row = RS.map(rk => {
      const r = RNG(7 + rk), s = f(rk); let acc = 0;
      for (let t = 0; t < trials; t++) {
        const A = randM(r, rk, d, 0.02, 6), G = randM(r, d, d, 1.0, 4);
        const gB = matmul(G, T(A)).map(row => row.map(v => s * v));
        const B1 = gB.map(row => row.map(v => -(opt === 'adam' ? Math.sign(v) : v)));
        const dW = matmul(B1, A);
        acc += -G.reduce((a, row, i) => a + row.reduce((b, gij, j) => b + gij * s * dW[i][j], 0), 0);
      }
      return acc / trials;
    });
    const r4 = row[RS.indexOf(4)]; out[opt].push(row.map(v => v / r4));
  }
  return out;
})();

/* 3) DPO: loss and gradient weight; a 2-parameter policy over 6 answers trained with Adam */
const BETAS = [0.05, 0.1, 0.15, 0.5];
const PHI = [[1, 0.3], [1, -0.3], [0, 0.9], [0, 0.9], [0.3, 0], [0.3, 0]];  /* y_w, y_l, 其它 4 个回答 */
const DS = (() => {
  const logp = th => { const z = PHI.map(f => f[0] * th[0] + f[1] * th[1]); const L = lse(z); return z.map(a => a - L); };
  const run = beta => {
    const th0 = [2, 0], th = th0.slice(), m = [0, 0], v = [0, 0], lp0 = logp(th0), out = [];
    for (let s = 0; s <= 150; s++) {
      const lp = logp(th), h = (lp[0] - lp0[0]) - (lp[1] - lp0[1]);
      out.push({lw: lp[0], ll: lp[1], m: beta * h, loss: -Math.log(sigm(beta * h)), p: lp.map(Math.exp)});
      const c = -beta * sigm(-beta * h), g = [c * (PHI[0][0] - PHI[1][0]), c * (PHI[0][1] - PHI[1][1])];
      for (let j = 0; j < 2; j++) {
        m[j] = .9 * m[j] + .1 * g[j]; v[j] = .999 * v[j] + .001 * g[j] * g[j];
        th[j] -= 0.05 * (m[j] / (1 - .9 ** (s + 1))) / (Math.sqrt(v[j] / (1 - .999 ** (s + 1))) + 1e-8);
      }
    }
    return out;
  };
  return {b: [0.1, 0.5, 2], runs: [0.1, 0.5, 2].map(run)};
})();

/* 4) GRPO: one group of G = 6 answers to "3+4等于多少？", p = 0.4 */
const GG = 6, Q = '3+4等于多少？';
const WRONGS = ['4+3=7', '3+4=6', '3+3=6', '3+4=8', '4+4=8'];
const GRP = (() => {
  let rw = [];
  for (let seed = 1; seed < 500; seed++) {               /* first seed whose group has exactly 2 correct answers (≈ p·G) */
    const r = RNG(seed); rw = Array.from({length: GG}, () => +(r() < 0.4));
    if (rw.reduce((a, b) => a + b, 0) === 2 && rw[0] === 0) break;
  }
  const txt = rw.map((v, i) => v ? '3+4=7' : WRONGS[i % WRONGS.length]);
  const mu = mean(rw), sd = stdP(rw), adv = rw.map(v => (v - mu) / (sd + 1e-4));
  return {rw, txt, mu, sd, adv};
})();
/* three sampled groups: an easy prompt (p = 0.95), a hard one (p = 0.05), a medium one (p = 0.5) */
const G3 = (() => {
  const ps = [0.95, 0.05, 0.5];
  for (let seed = 1; seed < 500; seed++) {
    const r = RNG(seed), R = ps.map(p => Array.from({length: GG}, () => +(r() < p)));
    const s = R.map(x => x.reduce((a, b) => a + b, 0));
    if (s[0] === GG && s[1] === 0 && s[2] > 1 && s[2] < GG - 1) {
      const A = R.map(x => { const m = mean(x), sd = stdP(x); return x.map(v => (v - m) / (sd + 1e-4)); });
      return {ps, R, A, seed};
    }
  }
})();
const zv = (p, G) => Math.pow(p, G) + Math.pow(1 - p, G);
const GS_ = [2, 4, 6, 8, 16];

/* 5) temperature: 12 candidate answers, candidate 0 is correct and is the argmax */
const CAND = ['3+4=7', '4+3=7', '3+4=6', '3+4=8', '3+3=6', '4+4=8', '3+5=8', '2+4=6', '3+4=1', '7', '3+4=', '34=7'];
const ZL = [2.0, 1.7, 1.2, 0.9, 0.5, 0.3, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4];
const TS = Array.from({length: 61}, (_, i) => 0.05 + i * 0.025);
const TZ = TS.map(T => { const p = smaxT(ZL, T)[0]; return zv(p, GG); });
const TBEST = TS[TZ.indexOf(Math.min(...TZ))];
const ent = p => -p.reduce((a, q) => a + (q > 0 ? q * Math.log(q) : 0), 0);

/* 6) KL coefficient: π* ∝ π_ref · exp(r/β)  (same numbers as notebook §4.4) */
const PREF = [0.40, 0.25, 0.15, 0.10, 0.06, 0.04], REW = [0, 1, 0, 0, 1, 0.2];
const piStar = b => { const w = PREF.map((p, i) => p * Math.exp(REW[i] / b)), s = w.reduce((a, c) => a + c, 0); return w.map(v => v / s); };
const KLB = [10, 1, 0.3, 0.1, 0.03];
const klOf = p => p.reduce((a, q, i) => a + q * Math.log(q / PREF[i]), 0);
const erOf = p => p.reduce((a, q, i) => a + q * REW[i], 0);

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  const H = nar ? Math.round(Math.max(620, Math.min(720, W * 1.8))) : Math.round(Math.max(500, Math.min(590, W * 0.62)));
  const pad = nar ? 10 : 24;
  const kp = nar ? {x: pad, y: 8, w: W - 2 * pad} : {x: pad, y: 40, w: Math.min(230, W * 0.25)};
  const pa = nar ? {x: pad, y: 0, w: W - 2 * pad, h: 0} : {x: kp.x + kp.w + 34, y: 30, w: W - pad - (kp.x + kp.w + 34), h: H - 40};
  return {W, H, nar, pad, kp, pa};
}

/* ---------- small builders (same style as advanced-topics/r1.js) ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const fp = (k, d, fill, o) => ({t: 'path', k, d, cls: 'fp', fillc: fill, stroke: 'none', o});
const dotN = (k, x, y, r, fill, o) => fp(k, `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`, fill, o);
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const line = (k, d, c, sw, o, dash) => ({t: 'path', k, d, cls: 'pth', stroke: c, sw, o, dash});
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
/* knob panel: a card with sliders. items: {name, vals (labels), pos (float index), c (colour), note} */
function knobs(L, items, title = '旋钮') {
  const n = [], K = L.kp, nar = L.nar, rowH = nar ? 50 : 82, top = nar ? 26 : 34;
  const h = top + items.length * rowH + (nar ? 2 : 6);
  n.push({t: 'box', k: 'kpc', x: K.x, y: K.y, w: K.w, h, label: '', fill: 'x', tint: .04, stroke: 'line'});
  n.push(tx('kpt', K.x + 14, K.y + (nar ? 18 : 22), title, 't-sm'));
  items.forEach((it, q) => {
    const y0 = K.y + top + q * rowH, x0 = K.x + 16, x1 = K.x + K.w - 16, nv = it.vals.length;
    const X = i => nv === 1 ? (x0 + x1) / 2 : x0 + (x1 - x0) * i / (nv - 1);
    const ty = y0 + (nar ? 28 : 34), c = it.c || 'accent';
    n.push(tx('kn' + q, x0, y0 + 10, it.name, 't-sm'));
    const cur = it.vals[Math.max(0, Math.min(nv - 1, Math.round(it.pos)))];
    n.push(tx('kv' + q, x1, y0 + 10, it.show || cur, 't-mid t-e', c));
    n.push(line('ktr' + q, `M${x0} ${ty}H${x1}`, 'line', 6));
    n.push(line('kfi' + q, `M${x0} ${ty}H${X(it.pos)}`, c, 6));
    it.vals.forEach((v, i) => {
      n.push(dotN('ktk' + q + '_' + i, X(i), ty, 2.2, 'ink2', .6));
      if (!nar || nv <= 7) n.push(tx('ktl' + q + '_' + i, X(i), ty + (nar ? 17 : 20), v, 't-sm t-c', null, Math.abs(i - it.pos) < .5 ? 1 : .55));
    });
    n.push(dotN('kth' + q, X(it.pos), ty, 9, c));
    n.push(dotN('ktc' + q, X(it.pos), ty, 4, 'bg'));
    if (it.note && !nar) n.push(tx('kno' + q, x0, ty + 40, it.note, 't-sm', it.c || null));
  });
  return {n, h};
}
/* plot area below / right of the knob panel */
function area(L, kh) {
  if (L.nar) { const y = L.kp.y + kh + 16; return {x: L.pad, y, w: L.W - 2 * L.pad, h: L.H - y - 6}; }
  return L.pa;
}
const legendRow = (n, k, x, y, items, nar) => {
  let cx = x;
  items.forEach(([s, c, dash], i) => {
    n.push(line(k + 'l' + i, `M${cx} ${y - 4}h22`, c, 3, 1, dash));
    n.push(tx(k + 't' + i, cx + 28, y + 1, s, 't-sm'));
    cx += 34 + s.length * (nar ? 11.5 : 12.5);
  });
};
const pct = v => F(v * 100, 0) + '%';
const SF = v => F(v, 3);

/* ---------- steps ---------- */
const STAGES = [['SFT', 'q', ['学习率（1e-5）', 'epoch 数', 'loss mask', 'max_seq_len / 模板']],
  ['LoRA', 'v', ['秩 r', 'α（缩放 s）', '学习率（×10）', 'target modules']],
  ['DPO', 's', ['β', '学习率（4e-8）', '监控 chosen logp', '数据 on-policy？']],
  ['GRPO', 'o', ['组大小 G', '温度 T', 'KL 系数 β', '学习率（3e-7）']]];

const steps = [
{title: '旋钮面板：四个阶段、十几个旋钮', dur: 2600, hold: 3000,
 body: '<p>后训练的四个阶段各有几个关键旋钮。这一章对每个旋钮回答三件事：<b>它管什么、怎么调、调坏了是什么症状</b>。</p><p>括号里是 MiniMind 官方脚本的默认值：越往后学习率越小，LoRA 比全参大 10 倍。接下来每一步拨动一个旋钮，右边的曲线都是页面里用固定种子真实算出来的。</p>',
 f: 'SFT 1e-5 · LoRA 1e-4 · DPO 4e-8 · GRPO 3e-7',
 shapes: [['顺序', 'SFT epoch → LoRA r、α → DPO β → GRPO G、T、β']],
 code: '<span class="c"># notebook 1.1 节的表：MiniMind 官方默认学习率</span>\ntrain_full_sft.py  --learning_rate 1e-5\ntrain_lora.py      --learning_rate 1e-4  --lora_rank 16\ntrain_dpo.py       --learning_rate 4e-8  --beta 0.15\ntrain_grpo.py      --learning_rate 3e-7  --beta 0.1',
 draw(L, t) {
  const n = [], nar = L.nar, cols = nar ? 2 : 4, gap = nar ? 10 : 16;
  const top = nar ? 40 : 70, cw = (L.W - 2 * L.pad - (cols - 1) * gap) / cols;
  const rowsH = nar ? (L.H - top - 30) / 2 : L.H - top - 60;
  n.push(tx('ttl', L.W / 2, nar ? 24 : 40, '后训练的旋钮（括号里是 MiniMind 官方默认值）', nar ? 't-mid t-c' : 't-ttl t-c'));
  STAGES.forEach(([nm, c, ks], i) => {
    const col = i % cols, row = Math.floor(i / cols), x = L.pad + col * (cw + gap), y = top + row * (rowsH + (nar ? 10 : 0));
    const a = seg(t, i * .15, i * .15 + .35), hh = nar ? 36 : 50;
    n.push({t: 'box', k: 'st' + i, x, y, w: cw, h: hh, label: nm, lcls: 't-ttl', fill: c, tint: .2, stroke: c, o: a});
    const kh = nar ? 44 : 58, ky0 = y + hh + (nar ? 10 : 16);
    ks.forEach((kn, j) => {
      const ky = ky0 + j * (kh + (nar ? 8 : 12)), b = seg(t, i * .15 + .1 + j * .05, i * .15 + .35 + j * .05);
      n.push({t: 'box', k: 'kb' + i + j, x: x + 6, y: ky, w: cw - 12, h: kh, label: kn, lcls: nar ? 't-sm' : 't-mid', fill: c, tint: .05, stroke: c, dash: true, o: b});
      const kx = x + 6 + (cw - 12) / 2, sy = ky + kh - (nar ? 9 : 13), sw = Math.min(70, cw * .4);
      n.push(line('ks' + i + j, `M${kx - sw / 2} ${sy}H${kx + sw / 2}`, 'line', 4, b));
      n.push(dotN('kd' + i + j, kx - sw / 2 + sw * (0.25 + 0.5 * ((i * 4 + j) % 3) / 2), sy, nar ? 4.5 : 6, c, b));
    });
  });
  return {nodes: n, ro: '每个旋钮的「症状 → 原因 → 先调哪个」汇总在最后一步和 notebook 第 5 节的速查表。'};
 }},
{title: 'SFT：epoch 越多，训练 loss 越低', dur: 3600, hold: 2600,
 body: '<p>一个可以精确算的小例子：10 个带噪声的点、9 次多项式、Adam 全批量训练（1 步 = 1 个 epoch）。<span class="q">训练 loss</span> 一路下降，<span class="o">验证 loss</span>（真实曲线上的 80 个点）也在下降：前期模型先学到数据里的大结构。</p><p>拨动 epoch 旋钮，右下角是当前 epoch 的拟合曲线。</p>',
 f: 'epoch ↑ → 训练 loss ↓（前期：验证 loss 也 ↓）',
 shapes: [['训练集', '10 个点，噪声 σ = 0.35'], ['模型', '10 个 Chebyshev 系数'], ['优化', 'Adam lr 0.03，全批量']],
 code: '<span class="c"># notebook 1.2 节：每个 epoch 结束测一次</span>\nev.append(dict(ep=ep, trl=eval_loss(m, TRX, TRY),\n               hol=eval_loss(m, HOX, HOY), ...))',
 draw(L, t, S) { return sftDraw(L, lerp(0, OF.best, ease(t)), false); }},
{title: 'SFT：验证 loss 先降后升（过拟合）', dur: 4200, hold: 3200,
 body: '<p>继续往后训：训练 loss 降到接近 0，<b>验证 loss 在第 ' + OF.best + ' 个 epoch 见底后回升</b>，拟合曲线开始在数据点之间乱扭：模型在记噪声。</p><p>真实 SFT 一样：按<b>留出集 loss</b> 选 epoch（早停），而不是看训练 loss。notebook 1.2 节的减法实验里，第 1 个 epoch 后旧任务（加法）就从 66% 掉到 0%：遗忘比过拟合来得更早。</p>',
 f: '选 epoch：argmin<sub>e</sub> L<sub>验证</sub>(e)，不是 argmin L<sub>训练</sub>',
 shapes: [['早停点', 'epoch ' + OF.best], ['验证 loss', F(OF.va[OF.best], 3) + ' → ' + F(OF.va[OF.E], 3)]],
 code: 'best = min(EV[1:], key=lambda e: e["hol"])   <span class="c"># 按留出 loss 选检查点</span>',
 draw(L, t, S) { return sftDraw(L, lerp(OF.best, OF.E, ease(t)), true); }},
{title: 'LoRA：ΔW = s·B·A，B 从 0 开始', dur: 4200, hold: 3400,
 body: '<p>LoRA 冻结 W<sub>0</sub>，只训练 <span class="v">B</span>（d×r）和 <span class="q">A</span>（r×d）。A 是高斯随机初始化，<b>B 全 0</b>，所以一开始 ΔW = 0，模型输出不变。</p><p>Adam 第一步对 B 的更新是 −η·sign(∂L/∂B)（每个元素都正好是 ±η），于是 ΔW 变成一个<b>秩为 r 的矩阵</b>，再乘上缩放 s = α/r。α 和学习率是同一个旋钮的两个把手。</p>',
 f: 'ΔW = s · B A， &nbsp; s = α / r = ' + LR_.alpha + ' / ' + LR_.rk + ' = ' + LR_.s,
 shapes: [['A', `[${LR_.rk}, 6]  ~ N(0, 0.6²)`], ['B', `[6, ${LR_.rk}]  0 → ±η（η = ${LR_.eta}）`], ['ΔW', '[6, 6]，秩 ' + LR_.rk]],
 code: 'self.A.weight.data.normal_(0.0, 0.02)\nself.B.weight.data.zero_()\ndef forward(self, x):\n    return self.B(self.A(x)) * self.scaling   <span class="c"># s</span>',
 draw(L, t) {
  const n = [], nar = L.nar, e = seg(t, .35, .75);
  const kn = knobs(L, [{name: 'r（秩）', vals: ['1', '2', '4', '8'], pos: 1, c: 'v'}, {name: 'α（lora_alpha）', vals: ['1', '2', '4', '8'], pos: 2, c: 'v', show: 'α = 4 → s = 2'}]);
  n.push(...kn.n);
  const A = area(L, kn.h), d = 6, rk = LR_.rk;
  const cs = nar ? Math.min(32, Math.floor((A.w - 30) / (rk + d + 3.2))) : Math.min(42, Math.floor(Math.min((A.w - 60) / (rk + d + 2.5), (A.h - 140) / (rk + d + 1.5))));
  const gx = cs * 1.4, mw = (rk + d) * cs + gx, x0 = A.x + (A.w - mw) / 2 + (nar ? 10 : 0), y0 = A.y + (nar ? 40 : 70);
  const Bm = e > 0 ? LR_.B1 : LR_.B0, Wm = e >= 1 ? LR_.dW : LR_.dW0;
  n.push({t: 'mat', k: 'A', x: x0 + rk * cs + gx, y: y0, data: LR_.A, cs, kind: 'q', label: 'A', shape: `[${rk}, 6]`, dec: 2, vmax: 1.2});
  n.push({t: 'mat', k: 'B', x: x0, y: y0 + rk * cs + gx, data: Bm, cs, kind: 'v', label: 'B', shape: `[6, ${rk}]`, lpos: 'bottom', dec: 1, vmax: 0.12, live: true});
  n.push({t: 'mat', k: 'W', x: x0 + rk * cs + gx, y: y0 + rk * cs + gx, data: Wm, cs, kind: 'o', label: '', shape: '', dec: 2, vmax: 0.5, live: true});
  n.push(tx('Wl', x0 + rk * cs + gx + d * cs / 2, y0 + (rk + d) * cs + gx + 24, 'ΔW = s·B·A  [6, 6]', 't-mid t-c', 'o'));
  n.push(tx('st', x0 + rk * cs + gx + d * cs / 2, y0 + (rk + d) * cs + gx + 46, e >= 1 ? `第一步之后：秩 ${rk}，一阶 loss 下降 ${F(LR_.gain, 2)}` : '初始化：B = 0 ⇒ ΔW = 0，输出和原模型完全一样', 't-sm t-c', e >= 1 ? 'o' : null));
  return {nodes: n, ro: e >= 1 ? `B 的每个元素都是 ±${LR_.eta}（Adam 第一步 = sign），ΔW = ${LR_.s}·B·A 是 6×6、秩 ${rk} 的矩阵。悬停看精确值。` : 'B = 0：挂上 LoRA 的瞬间模型输出不变（notebook 2.3 节用 check() 验证过）。'};
 }},
{title: 'LoRA：拨 r，看三种缩放规则的第一步', dur: 4600, hold: 3600,
 body: '<p>三种规则都校准成 r = 4 时 s = 2。拨动 r，看第一步带来的 loss 下降量（相对 r = 4）：</p><p><b>SGD</b>：下降量 ∝ s²·r，只有 <span class="q">s = 4/√r（rsLoRA）</span>是平的。<b>Adam</b>：第一步是 sign 更新，下降量 ∝ s·r，只有 <span class="k">s = 8/r（LoRA 原文）</span>是平的。</p><p>所以「α/r 还是 α/√r」取决于优化器；实际做法是固定一种规则，换 r 后重扫学习率。</p>',
 f: 'SGD：Δℓ ∝ s<sup>2</sup> r &nbsp; · &nbsp; Adam：Δℓ ∝ s r',
 shapes: [['设置', 'd = 32，A ~ N(0, 0.02²)，G ~ N(0, 1)，12 次平均'], ['纵轴', '相对 r = 4，对数坐标']],
 code: 'gB = s * G @ A.T\nB1 = -(np.sign(gB) if opt == "adam" else gB)\ngain = -(G * (s * B1 @ A)).sum()   <span class="c"># notebook 2.2</span>',
 draw(L, t) {
  const n = [], nar = L.nar, pos = lerp(0, RS.length - 1, ease(seg(t, .1, .9)));
  const kn = knobs(L, [{name: 'r（秩）', vals: RS.map(String), pos, c: 'accent'}]);
  n.push(...kn.n);
  if (!nar) RULES.forEach(([s, , c], i) => { n.push(line('lg' + i, `M${L.kp.x + 14} ${L.kp.y + kn.h + 30 + i * 26}h22`, c, 3)); n.push(tx('lgt' + i, L.kp.x + 42, L.kp.y + kn.h + 35 + i * 26, s, 't-sm')); });
  const A = area(L, kn.h), gap = nar ? 70 : 70;
  const bw = nar ? A.w - 54 : (A.w - 56 - gap) / 2, bh = nar ? (A.h - 2 * gap - (nar ? 30 : 0)) / 2 : A.h - 110;
  const ri = Math.round(pos), lx = v => Math.log2(v);
  ['sgd', 'adam'].forEach((opt, q) => {
    const bx = nar ? {x: A.x + 44, y: A.y + 34 + q * (bh + gap), w: bw, h: bh} : {x: A.x + 46 + q * (bw + gap), y: A.y + 60, w: bw, h: bh};
    const P = plot(opt, bx, [0, 6], [-6, 6], {xt: [0, 2, 4, 6], xf: v => 'r=' + Math.pow(2, v), yt: [-6, -3, 0, 3, 6], yf: v => v === 0 ? '1×' : (v > 0 ? '2^{' + v + '}' : '2^{−' + (-v) + '}')});
    n.push(...P.n);
    n.push(line(opt + 'one', `M${bx.x} ${P.Y(0)}H${bx.x + bx.w}`, 'ink2', 1, .6, true));
    n.push(tx(opt + 'tt', bx.x + bx.w / 2, bx.y - 20, opt === 'sgd' ? 'SGD：第一步 loss 下降量（相对 r=4）' : 'Adam：第一步 loss 下降量（相对 r=4）', 't-mid t-c'));
    FS[opt].forEach((row, j) => {
      const c = RULES[j][2], ys = row.map(v => P.Y(Math.max(-6, Math.min(6, Math.log2(v)))));
      n.push(line(opt + 'c' + j, polyD(RS.map(r => P.X(lx(r))), ys), c, 2.6));
      n.push(dotN(opt + 'd' + j, P.X(lx(RS[ri])), ys[ri], 6, c));
    });
    n.push(line(opt + 'cur', `M${P.X(lx(RS[ri]))} ${bx.y}V${bx.y + bx.h}`, 'accent', 1.2, .5, true));
  });
  if (nar) RULES.forEach(([s, , c], i) => { const yy = L.H - 18; n.push(line('lg' + i, `M${L.pad + i * (L.W - 2 * L.pad) / 3} ${yy - 4}h16`, c, 3)); n.push(tx('lgt' + i, L.pad + 20 + i * (L.W - 2 * L.pad) / 3, yy, s.split('：')[1], 't-sm')); });
  const r = RS[ri], f = j => F(FS.sgd[j][ri], 2) + '× / ' + F(FS.adam[j][ri], 2) + '×';
  return {nodes: n, ro: `r = ${r}（SGD / Adam，相对 r=4）：s=8/r ${f(0)}；s=2 ${f(1)}；s=4/√r ${f(2)}`};
 }},
{title: 'DPO：β 决定 sigmoid 多快饱和', dur: 4200, hold: 3400,
 body: '<p>DPO 的 loss 只看 h（chosen 与 rejected 的 log 比值之差）。<b>β 大</b>：h 稍微变大 loss 就饱和、梯度权重 β·σ(−βh) 很快归零，模型留在参考模型附近；<b>β 小</b>：要把 h 推得很大才满意，模型走得更远。</p><p>拨动 β 旋钮：0.1 是 DPO 原文默认值，0.15 是 MiniMind 默认值。</p>',
 f: 'L = −log σ(β h), &nbsp; ∂L/∂h = −β σ(−β h)',
 shapes: [['h', '(log π<sub>θ</sub>(y<sub>w</sub>) − log π<sub>ref</sub>(y<sub>w</sub>)) − (同上，y<sub>l</sub>)'], ['隐式奖励', 'r̂ = β·(log π<sub>θ</sub> − log π<sub>ref</sub>)']],
 code: 'logits = pi_logratios - ref_logratios   <span class="c"># h</span>\nloss = -F.logsigmoid(beta * logits)',
 draw(L, t) {
  const n = [], nar = L.nar, pos = lerp(0, BETAS.length - 1, ease(seg(t, .1, .85))), bi = Math.round(pos), beta = BETAS[bi];
  const kn = knobs(L, [{name: 'β', vals: BETAS.map(String), pos, c: 's', note: bi === 2 ? 'MiniMind 默认' : bi === 1 ? 'DPO 原文默认' : ''}]);
  n.push(...kn.n);
  const A = area(L, kn.h), gap = 64, bw = nar ? A.w - 54 : (A.w - 50 - gap) / 2, bh = nar ? (A.h - 2 * 60) / 2 : A.h - 110;
  [['loss', 'L = −log σ(βh)', [0, 1.4], h => -Math.log(sigm(beta * h)), b => (h => -Math.log(sigm(b * h)))],
   ['grad', '梯度权重 β·σ(−βh)', [0, 0.52], null, b => (h => b * sigm(-b * h))]].forEach(([k, ttl, yr, , fb], q) => {
    const bx = nar ? {x: A.x + 44, y: A.y + 34 + q * (bh + 60), w: bw, h: bh} : {x: A.x + 46 + q * (bw + gap), y: A.y + 60, w: bw, h: bh};
    const P = plot(k, bx, [-20, 40], yr, {xt: [-20, 0, 20, 40], xf: v => F(v, 0), yt: k === 'loss' ? [0, 0.693, 1.4] : [0, 0.25, 0.5], yf: v => F(v, v === 0.693 ? 3 : 2), xn: 'h'});
    n.push(...P.n);
    n.push(tx(k + 'tt', bx.x + bx.w / 2, bx.y - 20, ttl, 't-mid t-c'));
    BETAS.forEach((b, j) => n.push(line(k + 'c' + j, curveD(h => Math.min(yr[1], fb(b)(h)), -20, 40, P.X, P.Y), 's', j === bi ? 3.4 : 1.4, j === bi ? 1 : .3)));
    BETAS.forEach((b, j) => { const yy = fb(b)(40); if (j === bi) n.push(tx(k + 'bl', P.X(40) - 4, P.Y(Math.min(yr[1], yy)) - 10, 'β = ' + b, 't-sm t-e', 's')); });
    n.push(dotN(k + 'h10', P.X(10), P.Y(Math.min(yr[1], fb(beta)(10))), 6, 's'));
    n.push(line(k + 'v10', `M${P.X(10)} ${bx.y}V${bx.y + bx.h}`, 'ink2', 1, .5, true));
  });
  return {nodes: n, ro: `β = ${beta}：h = 10 时 loss = ${F(-Math.log(sigm(beta * 10)), 3)}，梯度权重 = ${F(beta * sigm(-beta * 10), 3)}；h = 0（训练开始）时 loss = log 2 = 0.693`};
 }},
{title: 'DPO：chosen 的 log 概率也会掉', dur: 4800, hold: 3800,
 body: '<p>一个 2 参数的策略在 6 个回答上做 DPO（Adam 150 步）：chosen 和 rejected 的特征很像，另外有 2 个「其它回答」和 h 的方向同向。DPO 只推大 h，于是<b>概率质量流向了其它回答</b>：<span class="v">chosen</span> 先小涨、随后一起往下掉，<span class="k">rejected</span> 掉得更多。</p><p>β 越小，走得越远，chosen 掉得越多。这就是 Smaug（arXiv 2402.13228）说的失败模式：监控时一定要画 chosen 的绝对 log 概率。</p>',
 f: 'loss ↓ 只要求 Δlog π(y<sub>w</sub>) − Δlog π(y<sub>l</sub>) ↑',
 shapes: [['特征', 'φ(y<sub>w</sub>) = (1, 0.3)，φ(y<sub>l</sub>) = (1, −0.3)，φ(其它) = (0, 0.9)'], ['策略', 'π(y) ∝ exp(θ·φ(y))，θ<sub>0</sub> = (2, 0)']],
 code: '<span class="c"># notebook 3.3：每 10 步在固定评估集上</span>\nd = seq_logp(pol, EVX, EVY, EVM) - REF_EV\ndc, dr = d[:NP].mean(), d[NP:].mean()',
 draw(L, t) {
  const n = [], nar = L.nar, pos = lerp(0, 2, ease(seg(t, .55, .95))), bi = Math.round(pos), st = Math.round(150 * ease(seg(t, 0, .5)));
  const kn = knobs(L, [{name: 'β（这个小模型上的尺度）', vals: DS.b.map(String), pos, c: 's'}, {name: 'step', vals: ['0', '75', '150'], pos: st / 75, c: 'ink2', show: String(st)}]);
  n.push(...kn.n);
  const A = area(L, kn.h), bx = nar ? {x: A.x + 44, y: A.y + 30, w: A.w - 58, h: A.h * .5} : {x: A.x + 46, y: A.y + 50, w: A.w * .56, h: A.h - 110};
  const P = plot('dp', bx, [0, 150], [-8, 0], {xt: [0, 50, 100, 150], xf: v => F(v, 0), yt: [-8, -6, -4, -2, 0], yf: v => F(v, 0), xn: 'step', yn: 'log π'});
  n.push(...P.n);
  n.push(tx('dptt', bx.x + bx.w / 2, bx.y - 16, '实线 chosen，虚线 rejected（淡色：其它 β）', 't-sm t-c'));
  DS.runs.forEach((run, j) => {
    const xs = run.slice(0, st + 1).map((_, s) => P.X(s)), on = j === bi;
    n.push(line('cw' + j, polyD(xs, run.slice(0, st + 1).map(r => P.Y(r.lw))), 'v', on ? 3.2 : 1.4, on ? 1 : .3));
    n.push(line('cl' + j, polyD(xs, run.slice(0, st + 1).map(r => P.Y(r.ll))), 'k', on ? 3.2 : 1.4, on ? 1 : .3, true));
    if (on) n.push(tx('cwl', st > 100 ? P.X(st) - 4 : P.X(st) + 6, P.Y(run[st].lw) - 8, 'chosen', st > 100 ? 't-sm t-e' : 't-sm', 'v'));
  });
  const run = DS.runs[bi], R = run[st];
  /* stacked distribution bar */
  const sb = nar ? {x: A.x + 44, y: bx.y + bx.h + 64, w: A.w - 58, h: 26} : {x: bx.x + bx.w + 60, y: bx.y + 10, w: 34, h: bx.h - 20};
  const names = ['y_{w}', 'y_{l}', '其它', '', '其它\'', ''], cols = ['v', 'k', 'o', 'o', 'x', 'x'];
  let acc = 0;
  R.p.forEach((p, i) => {
    const a0 = acc; acc += p;
    const d = nar ? rp(sb.x + a0 * sb.w, sb.y, Math.max(.5, p * sb.w - 1), sb.h, 3) : rp(sb.x, sb.y + a0 * sb.h, sb.w, Math.max(.5, p * sb.h - 1), 3);
    n.push(fp('pb' + i, d, cols[i], i < 2 ? .9 : .55));
  });
  const pw = R.p[0], pl = R.p[1], po = R.p[2] + R.p[3];
  if (nar) {
    n.push(tx('pbt', sb.x, sb.y - 10, `π：chosen ${pct(pw)} · rejected ${pct(pl)} · 其它(同向) ${pct(po)}`, 't-sm'));
  } else {
    n.push(tx('pbt', sb.x + sb.w / 2, sb.y - 14, '当前 π', 't-sm t-c'));
    [['chosen ' + pct(pw), 'v', pw / 2], ['rejected ' + pct(pl), 'k', pw + pl / 2], ['其它(同向) ' + pct(po), 'o', pw + pl + po / 2]].forEach(([s, c, mid], i) =>
      n.push(tx('pbl' + i, sb.x + sb.w + 8, sb.y + Math.max(12 + i * 18, Math.min(sb.h - 4, mid * sb.h)) + 4, s, 't-sm', c)));
  }
  return {nodes: n, ro: `β = ${DS.b[bi]}，step ${st}：log π(chosen) ${F(run[0].lw, 2)} → ${F(R.lw, 2)}，log π(rejected) ${F(run[0].ll, 2)} → ${F(R.ll, 2)}，margin ${F(R.m, 2)}，loss ${F(R.loss, 3)}`};
 }},
{title: 'GRPO：一组 G = 6 个回答 → 优势', dur: 4200, hold: 3400,
 body: '<p>对同一道题采样 G = 6 个回答（这里每个回答以 p = 0.4 的概率答对），规则奖励：对得 1，错得 0。</p><p>GRPO 不训练 critic，<b>基线就是组内均值</b>，再除以组内标准差：比均值好的回答 <span class="v">优势为正</span>（概率被提高），比均值差的 <span class="k">优势为负</span>。</p>',
 f: 'A<sub>i</sub> = (r<sub>i</sub> − mean(r)) / (std(r) + 10<sup>−4</sup>)',
 shapes: [['rewards', '[B·G] → view(B, G)'], ['std', 'unbiased = False']],
 code: 'g = r.view(B, G)\nadv = ((g - g.mean(1, keepdim=True))\n       / (g.std(1, unbiased=False, keepdim=True) + 1e-4)).view(-1)',
 draw(L, t) {
  const n = [], nar = L.nar, e = ease(seg(t, .45, .85));
  const kn = knobs(L, [{name: 'G（组大小）', vals: ['2', '4', '6', '8', '16'], pos: 2, c: 'o'}, {name: '这道题的 p', vals: ['0.1', '0.4', '0.9'], pos: 1, c: 'o'}]);
  n.push(...kn.n);
  const A = area(L, kn.h), cw = A.w / GG, bw = Math.min(56, cw * .6);
  const cy = A.y + (nar ? 10 : 40), ch = nar ? 40 : 46;
  n.push(tx('q', A.x + A.w / 2, cy - (nar ? 0 : 14) + (nar ? -2 : 0), '题目：' + Q + '（标准答案 3+4=7）', 't-sm t-c'));
  const by = cy + ch + (nar ? 46 : 60), bh = A.y + A.h - by - (nar ? 46 : 60), yr = [-1.6, 1.8], Y = v => by + (yr[1] - v) / (yr[1] - yr[0]) * bh;
  for (let i = 0; i < GG; i++) {
    const cx = A.x + (i + .5) * cw, a = seg(t, i * .06, i * .06 + .25), ok = GRP.rw[i];
    n.push({t: 'box', k: 'c' + i, x: cx - cw / 2 + 3, y: cy + 6, w: cw - 6, h: ch, label: GRP.txt[i], lcls: nar ? 't-sm' : 't-mid', sub: 'r = ' + ok, fill: ok ? 'v' : 'k', tint: ok ? .2 : .08, stroke: ok ? 'v' : 'k', o: a});
    const v = lerp(ok, GRP.adv[i], e), col = e < .5 ? 'o' : v >= 0 ? 'v' : 'k';
    n.push(fp('b' + i, rp(cx - bw / 2, Y(0), bw, Y(v) - Y(0), 4), col, .85));
    n.push(tx('bv' + i, cx, v >= 0 ? Y(v) - 8 : Y(v) + 18, e < .5 ? 'r = ' + ok : F(GRP.adv[i], 2), 't-sm t-c', col));
    n.push(tx('bo' + i, cx, by + bh + 20, 'o_{' + (i + 1) + '}', 't-sm t-c'));
  }
  n.push(line('z', `M${A.x} ${Y(0)}H${A.x + A.w}`, 'ink2', 1.2));
  n.push(line('mu', `M${A.x} ${Y(GRP.mu)}H${A.x + A.w}`, 'o', 1.6, 1 - e, true));
  n.push(tx('mul', A.x + A.w, Y(GRP.mu) - 8, 'mean = ' + F(GRP.mu, 3), 't-sm t-e', 'o', 1 - e));
  return {nodes: n, ro: `奖励 [${GRP.rw.join(', ')}]：mean = ${F(GRP.mu, 3)}，std = ${F(GRP.sd, 3)}；优势 [${GRP.adv.map(v => F(v, 2)).join(', ')}]，加起来是 0。`};
 }},
{title: 'GRPO：全对或全错的组没有梯度', dur: 4200, hold: 3600,
 body: '<p>三道题各采 6 个回答：<b>简单题</b>（p = 0.95）6 个全对，<b>难题</b>（p = 0.05）6 个全错，<b>中等题</b>（p = 0.5）有对有错。</p><p>前两组 std = 0，优势全是 0：<b>这两道题对训练毫无贡献</b>，生成它们的算力白花了。agent-posttraining-tutorial 第 3 章的真实训练里约 80% 的组就是这样（SFT 后几乎全对）。</p>',
 f: 'std(r) = 0 ⇒ A<sub>i</sub> = 0 &nbsp;(∀ i) ⇒ 这道题梯度为 0',
 shapes: [['rewards', '[3, 6]'], ['adv', '[3, 6]']],
 code: 'valid = (g.std(1) > 0).float().mean()   <span class="c"># 有效组比例：必看曲线</span>',
 draw(L, t) {
  const n = [], nar = L.nar, e = seg(t, .4, .7);
  const kn = knobs(L, [{name: 'G（组大小）', vals: ['2', '4', '6', '8', '16'], pos: 2, c: 'o'}]);
  n.push(...kn.n);
  const A = area(L, kn.h), cs = nar ? Math.min(30, Math.floor((A.w - 70) / 13.5)) : Math.min(42, Math.floor((A.w - 170) / 14.5));
  const gx = cs * 1.6, x0 = A.x + (nar ? 62 : 120), y0 = A.y + (nar ? 50 : 90);
  const rl = nar ? ['简单', '难', '中等'] : ['简单 p=0.95', '难 p=0.05', '中等 p=0.5'];
  n.push({t: 'mat', k: 'R', x: x0, y: y0, data: G3.R, cs, kind: 'v', label: '奖励 r', dec: 0, vmax: 1, rl, cl: ['1', '2', '3', '4', '5', '6']});
  const ax = x0 + 6 * cs + gx;
  n.push({t: 'mat', k: 'Av', x: ax, y: y0, data: G3.A.map(r => r.map(v => +v.toFixed(2))), cs, kind: 'v', label: '优势 A', dec: nar ? 1 : 2, vmax: 2, cl: ['1', '2', '3', '4', '5', '6'], vis: (i, j) => e > 0, live: true});
  n.push(arwD('ar', `M${x0 + 6 * cs + 6} ${y0 + 1.5 * cs}L${ax - 8} ${y0 + 1.5 * cs}`, e));
  [0, 1].forEach(i => {
    n.push(fp('zz' + i, rp(ax - 3, y0 + i * cs - 1, 6 * cs + 6, cs + 2, 6), 'ink2', .0));
    n.push({t: 'path', k: 'zr' + i, d: rp(ax - 3, y0 + i * cs - 1, 6 * cs + 6, cs + 2, 6), cls: 'pth', stroke: 'k', sw: 2.4, o: seg(t, .7, .9), dash: true});
  });
  n.push(tx('zt', nar ? A.x + A.w / 2 : ax + 3 * cs, y0 + 3 * cs + 30, nar ? '前两行 std = 0 → 没有梯度' : '前两行 std = 0 → 优势全是 0 → 没有梯度', 't-sm t-c', 'k', seg(t, .7, .9)));
  n.push(tx('vt', ax + 3 * cs, y0 + 3 * cs + 54, '有效组比例 = 1/3', 't-mid t-c', 'o', seg(t, .8, 1)));
  return {nodes: n, ro: `中等题的 6 个回答：[${G3.R[2].join(', ')}] → 优势 [${G3.A[2].map(v => F(v, 2)).join(', ')}]；简单题、难题的优势全为 0。`};
 }},
{title: 'GRPO：拨 G，看零梯度组的比例', dur: 4600, hold: 3600,
 body: '<p>0/1 奖励下，一道题的 G 个回答全对或全错的概率是 <b>p<sup>G</sup> + (1−p)<sup>G</sup></b>，有梯度的概率是 1 减去它。</p><p>拨动 G：G 越大，难题（p 小）和简单题（p 大）都更可能「有对有错」，但生成算力线性增长。MiniMind 默认 6，DeepSeek-R1 用 16，DeepSeekMath 用 64。另一条路是改数据：DAPO 的动态采样直接丢掉 p = 0 或 1 的题。</p>',
 f: 'P(有梯度) = 1 − p<sup>G</sup> − (1−p)<sup>G</sup>',
 shapes: [['G = 6, p = 0.9', pct(1 - zv(0.9, 6))], ['G = 16, p = 0.9', pct(1 - zv(0.9, 16))], ['G = 6, p = 0.98', pct(1 - zv(0.98, 6))]],
 code: 'def zero_var_prob(p, G):\n    return p ** G + (1 - p) ** G   <span class="c"># notebook 4.1，和蒙特卡洛 check 过</span>',
 draw(L, t) {
  const n = [], nar = L.nar, pos = lerp(0, GS_.length - 1, ease(seg(t, .1, .9))), gi = Math.round(pos), G = GS_[gi];
  const kn = knobs(L, [{name: 'G（组大小）', vals: GS_.map(String), pos, c: 'o'}]);
  n.push(...kn.n);
  const A = area(L, kn.h), bx = nar ? {x: A.x + 46, y: A.y + 30, w: A.w - 60, h: A.h - 90} : {x: A.x + 56, y: A.y + 60, w: A.w - 90, h: A.h - 120};
  const P = plot('zg', bx, [0, 1], [0, 1], {xt: [0, .25, .5, .75, 1], xf: v => F(v, 2), yt: [0, .5, 1], yf: v => pct(v), xn: 'p = 单次答对概率'});
  n.push(...P.n);
  n.push(tx('zgt', bx.x + bx.w / 2, bx.y - 16, '每道题有梯度的概率（粗线 = 当前 G）', 't-mid t-c'));
  n.push(fp('easy', rp(P.X(.9), bx.y, P.X(1) - P.X(.9), bx.h, 2), 'k', .07));
  n.push(tx('easyt', P.X(.9) - 4, P.Y(.16), 'SFT 后多数题 →', 't-sm t-e', 'k'));
  GS_.forEach((g, j) => n.push(line('cg' + j, curveD(p => 1 - zv(p, g), 0, 1, P.X, P.Y), 'o', j === gi ? 3.4 : 1.3, j === gi ? 1 : .28)));
  [0.1, 0.5, 0.9].forEach((p, i) => {
    n.push(dotN('pd' + i, P.X(p), P.Y(1 - zv(p, G)), 6, 'o'));
    n.push(tx('pdt' + i, P.X(p), P.Y(1 - zv(p, G)) + (p === .5 ? 22 : -12), pct(1 - zv(p, G)), 't-sm t-c', 'o'));
  });
  return {nodes: n, ro: `G = ${G}：p = 0.1 时 ${pct(1 - zv(.1, G))} 的题有梯度，p = 0.5 时 ${pct(1 - zv(.5, G))}，p = 0.9 时 ${pct(1 - zv(.9, G))}，p = 0.98 时 ${pct(1 - zv(.98, G))}。`};
 }},
{title: '温度：太低全对、太高全错', dur: 5000, hold: 3800,
 body: '<p>温度改的是每道题的 p 和组内多样性。左边：12 个候选回答的采样概率 softmax(z/T)，第一个是正确答案（也是 argmax）。</p><p><b>T 很低</b>：几乎只采到正确答案，6 个全对，没有梯度；<b>T 很高</b>：分布变平，正确答案的概率掉到接近 1/12，6 个经常全错。中间有个最佳温度。notebook 4.2 节在真实 SFT 模型上测到了同样的 U 形。</p>',
 f: 'π<sub>T</sub>(y) = softmax(z / T)， &nbsp; P(零方差) = p<sub>T</sub><sup>6</sup> + (1 − p<sub>T</sub>)<sup>6</sup>',
 shapes: [['候选', '12 个回答，logits z 固定'], ['最佳 T', F(TBEST, 2) + '（零方差概率最小）']],
 code: 'out = model.generate(ids, do_sample=True, temperature=T)\nr = rewards.view(-1, 8)\nzero = ((r.sum(1) == 0) | (r.sum(1) == 8)).float().mean()',
 draw(L, t) {
  const n = [], nar = L.nar, T_ = lerp(0.15, 1.6, ease(seg(t, .05, .95)));
  const tv = ['0.15', '0.5', '1.0', '1.6'], tp = T_ <= 0.5 ? (T_ - 0.15) / 0.35 : T_ <= 1 ? 1 + (T_ - 0.5) / 0.5 : 2 + (T_ - 1) / 0.6;
  const kn = knobs(L, [{name: '温度 T', vals: tv, pos: tp, c: 'o', show: 'T = ' + F(T_, 2)}]);
  n.push(...kn.n);
  const A = area(L, kn.h), pr = smaxT(ZL, T_), p0 = pr[0];
  const b1 = nar ? {x: A.x + 40, y: A.y + 26, w: A.w - 50, h: (A.h - 120) * .5} : {x: A.x + 40, y: A.y + 60, w: A.w * .52, h: A.h - 150};
  const P = plot('tb', b1, [0, 12], [0, 1], {yt: [0, .5, 1], yf: v => pct(v)});
  n.push(...P.n);
  n.push(tx('tbt', b1.x + b1.w / 2, b1.y - 16, '12 个候选回答的采样概率', 't-mid t-c'));
  n.push(tx('tbn', b1.x + b1.w / 2, P.Y(0) + 36, nar ? '✓ = 3+4=7，其余是错答' : '✓ 是正确答案 3+4=7，2～12 是各种错答', 't-sm t-c', 'ink2'));
  const cw = b1.w / 12;
  pr.forEach((p, i) => {
    n.push(fp('tbb' + i, rp(b1.x + i * cw + cw * .15, P.Y(0), cw * .7, P.Y(p) - P.Y(0), 3), i ? 'x' : 'v', i ? .45 : .9));
    n.push(tx('tbl' + i, b1.x + (i + .5) * cw, P.Y(0) + 16, i ? String(i + 1) : '✓', 't-sm t-c', i ? null : 'v'));
  });
  n.push(tx('tbp', b1.x + cw * .5, P.Y(p0) - 8, pct(p0), 't-sm t-c', 'v'));
  const b2 = nar ? {x: A.x + 40, y: b1.y + b1.h + 84, w: A.w - 50, h: A.h - b1.h - 154} : {x: b1.x + b1.w + 70, y: A.y + 60, w: A.w - b1.w - 110, h: A.h - 150};
  const Q2 = plot('tz', b2, [0, 1.6], [0, 1], {xt: [0, .5, 1, 1.5], xf: v => F(v, 1), yt: [0, .5, 1], yf: v => pct(v), xn: 'T'});
  n.push(...Q2.n);
  n.push(tx('tzt', b2.x + b2.w / 2, b2.y - 16, nar ? 'G=6 时零方差组的概率' : 'G = 6 时零方差（没梯度）的概率', 't-mid t-c'));
  n.push(line('tzc', polyD(TS.map(Q2.X), TZ.map(Q2.Y)), 'o', 2.8));
  const z = zv(p0, GG);
  n.push(dotN('tzd', Q2.X(T_), Q2.Y(z), 6.5, 'o'));
  n.push(line('tzb', `M${Q2.X(TBEST)} ${b2.y}V${b2.y + b2.h}`, 'v', 1.2, .7, true));
  n.push(tx('tzbt', Q2.X(TBEST) + 6, b2.y + 14, '最佳 T ≈ ' + F(TBEST, 2), 't-sm', 'v'));
  return {nodes: n, ro: `T = ${F(T_, 2)}：p(正确) = ${pct(p0)}，熵 = ${F(ent(pr), 2)} nats，6 个全对 ${pct(Math.pow(p0, 6))}、全错 ${pct(Math.pow(1 - p0, 6))}，零方差合计 ${pct(z)}`};
 }},
{title: 'KL 系数：把最优策略拴在参考模型附近', dur: 4800, hold: 3800,
 body: '<p>带 KL 的 RL 目标 max E[r] − β·KL(π‖π<sub>ref</sub>) 有精确解：<b>π* ∝ π<sub>ref</sub>·exp(r/β)</b>（DPO 原文式 4）。6 个回答里 y<sub>2</sub>、y<sub>5</sub> 是对的。</p><p>拨动 β：β 大，π* 几乎就是 π<sub>ref</sub>；β 小，概率集中到对的回答上，奖励高、KL 也大，也更容易钻奖励的空子。可验证奖励下 DAPO 去掉了 KL，R1 只用 0.001；有奖励模型时一般要留着。</p>',
 f: 'π*(y) = π<sub>ref</sub>(y) e<sup>r(y)/β</sup> / Z(β)',
 shapes: [['π_ref', '[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]'], ['r', '[0, 1, 0, 0, 1, 0.2]']],
 code: 'def pi_star(beta):\n    w = pi_ref * np.exp(rew / beta)\n    return w / w.sum()   <span class="c"># notebook 4.4</span>',
 draw(L, t) {
  const n = [], nar = L.nar, pos = lerp(0, KLB.length - 1, ease(seg(t, .05, .9)));
  const lb = Math.log(10) + (Math.log(0.03) - Math.log(10)) * pos / (KLB.length - 1), beta = Math.exp(lb);
  const kn = knobs(L, [{name: 'KL 系数 β', vals: KLB.map(String), pos, c: 's', show: 'β = ' + F(beta, beta < 0.1 ? 3 : 2)}]);
  n.push(...kn.n);
  const A = area(L, kn.h), ps = piStar(beta);
  const bx = nar ? {x: A.x + 40, y: A.y + 30, w: A.w - 50, h: A.h - 130} : {x: A.x + 50, y: A.y + 60, w: A.w - 90, h: A.h - 160};
  const P = plot('kb', bx, [0, 6], [0, 1], {yt: [0, .5, 1], yf: v => pct(v)});
  n.push(...P.n);
  n.push(tx('kbt', bx.x + bx.w / 2, bx.y - 16, '灰色：参考模型；彩色：π*（当前 β）', 't-mid t-c'));
  const cw = bx.w / 6, w2 = cw * .34;
  ps.forEach((p, i) => {
    const cx = bx.x + (i + .5) * cw;
    n.push(fp('kr' + i, rp(cx - w2 - 2, P.Y(0), w2, P.Y(PREF[i]) - P.Y(0), 3), 'x', .3));
    n.push(fp('ks' + i, rp(cx + 2, P.Y(0), w2, P.Y(p) - P.Y(0), 3), REW[i] === 1 ? 'v' : 's', .85));
    n.push(tx('kl' + i, cx, P.Y(0) + 18, 'y_{' + (i + 1) + '}', 't-sm t-c'));
    n.push(tx('kw' + i, cx, P.Y(0) + 36, 'r=' + REW[i], 't-sm t-c', REW[i] === 1 ? 'v' : null));
    n.push(tx('kv' + i, cx + 2 + w2 / 2, P.Y(p) - 7, pct(p), 't-sm t-c', REW[i] === 1 ? 'v' : 's', p > 0.015 ? 1 : 0));
  });
  return {nodes: n, ro: `β = ${F(beta, 3)}：E<sub>π*</sub>[r] = ${F(erOf(ps), 3)}（π<sub>ref</sub> 是 ${F(erOf(PREF), 3)}），KL(π*‖π<sub>ref</sub>) = ${F(klOf(ps), 3)} nats`};
 }},
{title: '速查：症状 → 先调哪个旋钮', dur: 3000, hold: 4200,
 body: '<p>调参之前先排除数据和实现问题（mask、截断、模板）：这些错了，调哪个旋钮都没用。</p><p>然后一次只改一个旋钮，改之前把对应的监控曲线打开：SFT 看留出 loss，LoRA 看 loss 动不动，DPO 看 chosen 的绝对 logp，GRPO 看有效组比例和 KL。</p>',
 f: '先查数据 → 再定量级 → 一次只改一个',
 shapes: [['完整版', 'notebook 第 5 节，15 行']],
 code: '<span class="c"># 每次换数据 / 模板 / 框架，先打印 mask</span>\nprint(tok.decode([t for t, l in zip(ids, labels) if l != -100]))',
 draw(L, t) {
  const n = [], nar = L.nar;
  const R = [['q', 'SFT 回答停不下来、复读', '样本被截断 → 加大 max_seq_len / 查 eos'], ['q', 'SFT 训练 loss 低、留出 loss 升', '减 epoch、按留出 loss 早停'],
    ['v', 'LoRA loss 几乎不动', '学习率 ×10；检查可训练参数'], ['s', 'DPO 输出变长变怪、chosen logp 掉', '降 lr、加大 β、加 SFT 项'],
    ['o', 'GRPO reward 不涨', '看有效组比例：筛题、调 T、加大 G'], ['o', 'GRPO KL 暴涨、reward 先升后崩', '降学习率、加大 KL β']];
  const cols = nar ? 1 : 2, gap = nar ? 8 : 16, top = nar ? 34 : 70, cw = (L.W - 2 * L.pad - (cols - 1) * gap) / cols;
  const rh = nar ? (L.H - top - 14) / 6 - gap : (L.H - top - 40) / 3 - gap;
  n.push(tx('ttl', L.W / 2, nar ? 22 : 42, '症状 → 先调哪个旋钮', nar ? 't-mid t-c' : 't-ttl t-c'));
  R.forEach(([c, s, fx], i) => {
    const col = i % cols, row = Math.floor(i / cols), x = L.pad + col * (cw + gap), y = top + row * (rh + gap), a = seg(t, i * .1, i * .1 + .3);
    n.push({t: 'box', k: 'rb' + i, x, y, w: cw, h: rh, label: s, lcls: nar ? 't-sm' : 't-mid', sub: '→ ' + fx, fill: c, tint: .1, stroke: c, o: a});
  });
  return {nodes: n, ro: '「RL 不涨」先看有效组比例；「DPO 变怪」先看 chosen 的绝对 logp；「LoRA 不动」先看学习率是不是照抄了全参。'};
 }}
];

/* shared draw for the two SFT steps */
function sftDraw(L, eF, late) {
  const n = [], nar = L.nar, e = Math.round(eF);
  const kv = ['0', '50', '100', '150', '200'];
  const kn = knobs(L, [{name: 'epoch', vals: kv, pos: eF / 50, c: 'q', show: 'epoch ' + e}]);
  n.push(...kn.n);
  const A = area(L, kn.h);
  const b1 = nar ? {x: A.x + 44, y: A.y + 26, w: A.w - 58, h: (A.h - 120) * .55} : {x: A.x + 50, y: A.y + 54, w: A.w * .55, h: A.h - 120};
  const lg = v => Math.log10(Math.max(1e-3, v));
  const P = plot('lc', b1, [0, OF.E], [-3, 0], {xt: [0, 50, 100, 150, 200], xf: v => F(v, 0), yt: [-3, -2, -1, 0], yf: v => '10^{' + (v < 0 ? '−' + (-v) : v) + '}', xn: 'epoch'});
  n.push(...P.n);
  n.push(tx('lct', b1.x + b1.w / 2, b1.y - 18, 'MSE（对数坐标）', 't-mid t-c'));
  const xs = Array.from({length: e + 1}, (_, i) => P.X(i));
  n.push(line('ctr', polyD(xs, OF.tr.slice(0, e + 1).map(v => P.Y(lg(v)))), 'q', 2.8));
  n.push(line('cva', polyD(xs, OF.va.slice(0, e + 1).map(v => P.Y(lg(v)))), 'o', 2.8));
  n.push(dotN('dtr', P.X(e), P.Y(lg(OF.tr[e])), 5.5, 'q'));
  n.push(dotN('dva', P.X(e), P.Y(lg(OF.va[e])), 5.5, 'o'));
  const rt = e > OF.E * .75, lx = rt ? P.X(e) - 8 : P.X(e) + 8, lc = rt ? 't-sm t-e' : 't-sm';
  n.push(tx('ltr', lx, P.Y(lg(OF.tr[e])) + 18, '训练', lc, 'q'));
  n.push(tx('lva', lx, P.Y(lg(OF.va[e])) - 10, '验证', lc, 'o'));
  n.push(line('best', `M${P.X(OF.best)} ${b1.y}V${b1.y + b1.h}`, 'v', 1.4, late ? 1 : 0, true));
  n.push(tx('bestt', P.X(OF.best) + 6, b1.y + 12, '早停点 epoch ' + OF.best, 't-sm', 'v', late ? 1 : 0));
  /* fit inset */
  const b2 = nar ? {x: A.x + 44, y: b1.y + b1.h + 62, w: A.w - 58, h: A.h - b1.h - 100} : {x: b1.x + b1.w + 50, y: A.y + 54 + (A.h - 120) * .25, w: A.w - b1.w - 80, h: (A.h - 120) * .6};
  const Q = plot('ft', b2, [-1, 1], [-2, 2], {xt: [-1, 0, 1], xf: v => F(v, 0), yt: [-2, 0, 2], yf: v => F(v, 0), xAxisAt: -2});
  n.push(...Q.n);
  n.push(tx('ftt', b2.x + b2.w / 2, b2.y - 16, '当前 epoch 的拟合', 't-sm t-c'));
  n.push(line('fts', curveD(x => Math.sin(Math.PI * x), -1, 1, Q.X, Q.Y, 80), 'ink2', 1.4, .7, true));
  n.push(line('ftf', curveD(x => Math.max(-2, Math.min(2, OF.fit(e, x))), -1, 1, Q.X, Q.Y, 120), 'q', 2.4));
  OF.xs.forEach((x, i) => n.push(dotN('fp' + i, Q.X(x), Q.Y(OF.ys[i]), 4.2, 'k')));
  return {nodes: n, ro: `epoch ${e}：训练 MSE ${F(OF.tr[e], 4)}，验证 MSE ${F(OF.va[e], 4)}` + (late ? `（最低 ${F(OF.va[OF.best], 4)} 在 epoch ${OF.best}）` : '')};
}
const arwD = (k, d, o) => ({t: 'path', k, d, cls: 'pth', stroke: 'ink2', sw: 2, mk: 'ink2', o});

const PL = VZ.player({steps, layout, state: {}});
