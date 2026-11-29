/* 长程 agent 的 harness：初始化 agent 搭环境，编码 agent 逐会话接力。
   上下文窗口画成 32 格、功能清单画成 20 格，都是示意（原文是 200 多项功能）。 */
const NC = 32, COLS = 8, NF = 20;
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/* ---------- layout ---------- */
function layout(W) {
  const nar = W < 640;
  if (nar) {
    const pad = 10, H = 700;
    const win = {x: pad, y: 44, w: W - 2 * pad, logN: 3};
    win.cs = Math.min(30, Math.floor((win.w - 32) / COLS)); win.gw = win.cs * COLS; win.gh = win.cs * 4;
    win.h = 34 + win.gh + 12 + win.logN * 18 + 8;
    const fy = win.y + win.h + 20, cw = (W - 2 * pad - 10) / 2, ch = 118;
    const files = {
      init: {x: pad, y: fy, w: cw, h: ch, row: 0, col: 0},
      prog: {x: pad + cw + 10, y: fy, w: cw, h: ch, row: 0, col: 1},
      feat: {x: pad, y: fy + ch + 10, w: cw, h: ch, row: 1, col: 0},
      git: {x: pad + cw + 10, y: fy + ch + 10, w: cw, h: ch, row: 1, col: 1}
    };
    const ry = fy + 2 * ch + 10 + 16;
    return {W, H, nar, pad, win, files, run: {x: pad, y: ry, w: W - 2 * pad, h: H - ry - 10}, chipY: 8, chipH: 26,
      fa: {x: pad, y: fy, w: W - 2 * pad, h: 2 * ch + 10}, progN: 3, gitN: 3};
  }
  const pad = 20, H = 540;
  const win = {x: pad, y: 56, w: Math.round(W * 0.44), logN: 4};
  win.cs = Math.min(34, Math.floor((win.w - 40) / COLS)); win.gw = win.cs * COLS; win.gh = win.cs * 4;
  win.h = 34 + win.gh + 12 + win.logN * 18 + 8;
  const fx = pad + win.w + 64, fw = W - pad - fx;
  const hs = {init: 58, prog: 108, feat: 112, git: 108}, files = {};
  let y = 56;
  ['init', 'prog', 'feat', 'git'].forEach((k, i) => { files[k] = {x: fx, y, w: fw, h: hs[k], idx: i}; y += hs[k] + 12; });
  const ry = win.y + win.h + 18;
  return {W, H, nar, pad, win, files, run: {x: pad, y: ry, w: win.w, h: H - ry - 14}, chipY: 12, chipH: 28,
    fa: {x: fx, y: 56, w: fw, h: y - 12 - 56}, progN: 4, gitN: 4};
}

/* ---------- builders ---------- */
function rp(x, y, w, h, r = 4) {
  if (h < 0) { y += h; h = -h; } if (w < 0) { x += w; w = -w; }
  r = Math.min(r, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
}
const tx = (k, x, y, s, cls, fill, o) => ({t: 'text', k, x, y, s, cls: cls || 't-mid', fill, o});
const sq = (k, x, y, w, h, fill, stroke, sw, o, r = 4) => ({t: 'path', k, d: rp(x, y, w, h, r), cls: 'fp', fillc: fill, stroke: stroke || 'none', sw: sw || 1, o});
const polyD = pts => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');
function along(pts, u) {
  const segs = []; let tot = 0;
  for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); segs.push(d); tot += d; }
  let r = clamp01(u) * tot;
  for (let i = 0; i < segs.length; i++) {
    if (r <= segs[i] || i === segs.length - 1) { const f = segs[i] ? Math.min(1, r / segs[i]) : 0; return [lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f)]; }
    r -= segs[i];
  }
  return pts[pts.length - 1];
}
/* crude width estimate for wrapping: CJK = 1em, latin ≈ 0.56em */
const cw1 = (c, fs) => /[⺀-￿]/.test(c) ? fs : fs * 0.56;
function wrap(s, px, fs = 13) {
  const toks = s.match(/[A-Za-z0-9_.\-"'/:]+ ?|./g) || [], out = []; let cur = '', w = 0;
  for (const tk of toks) {
    const tw = [...tk].reduce((a, c) => a + cw1(c, fs), 0);
    if (w + tw > px && cur) { out.push(cur.trimEnd()); cur = ''; w = 0; if (tk === ' ') continue; }
    cur += tk; w += tw;
  }
  if (cur) out.push(cur.trimEnd());
  return out;
}
const cells = spec => { const a = []; for (const [c, n] of spec) for (let i = 0; i < Math.floor(n + 1e-6) && a.length < NC; i++) a.push(c); while (a.length < NC) a.push(null); return a; };
const used = a => a.filter(Boolean).length;

/* ---------- session chips (top strip) ---------- */
function chips(L, cur, roles, o = 1) {
  const n = [], nar = L.nar, gap = nar ? 6 : 10, tot = L.W - 2 * L.pad;
  const labs = nar ? ['#1' + (roles ? ' 初始化' : ''), '#2', '#3', '#4', '#5', '…']
    : roles ? ['会话 1 · 初始化', '会话 2 · 编码', '会话 3 · 编码', '会话 4 · 编码', '会话 5 · 编码', '…'] : ['会话 1', '会话 2', '会话 3', '会话 4', '会话 5', '…'];
  const w0 = nar ? (roles ? 84 : 52) : (tot - 5 * gap) / 6, wr = nar ? (tot - w0 - 5 * gap) / 5 : w0;
  let x = L.pad;
  labs.forEach((s, i) => {
    const w = i ? wr : w0, isCur = i === cur, last = i === 5;
    const col = roles ? (i === 0 ? 's' : 'q') : 'x';
    n.push({t: 'box', k: 'ch' + i, x, y: L.chipY, w, h: L.chipH, rx: 8, label: s, lcls: 't-sm', fill: col, tint: isCur ? .22 : (cur > i ? .1 : .02),
      stroke: last ? 'line' : col, sw: isCur ? 2.6 : 1.2, dash: !isCur && cur < i && !last, tc: isCur ? 'ink' : 'ink2', o});
    x += w + gap;
  });
  return n;
}

/* ---------- context window ---------- */
function win(L, S) {
  const n = [], w = L.win, o = S.o == null ? 1 : S.o, role = S.role || 'x';
  const arr = S.cells || cells([]);
  n.push({t: 'box', k: 'wbox', x: w.x, y: w.y, w: w.w, h: w.h, rx: 12, label: '', fill: role, tint: .04, stroke: role, sw: 2, o});
  n.push(tx('wh', w.x + 14, w.y + 23, '上下文窗口 · ' + (S.sess || ''), 't-mid', null, o));
  n.push(tx('wn', w.x + w.w - 12, w.y + 23, used(arr) + '/' + NC, 't-sm t-e', used(arr) > 28 ? 'k' : null, o));
  const gx = w.x + (w.w - w.gw) / 2, gy = w.y + 34;
  for (let i = 0; i < NC; i++) {
    const c = arr[i], cx = gx + (i % COLS) * w.cs, cy = gy + Math.floor(i / COLS) * w.cs;
    n.push(sq('c' + i, cx + 2, cy + 2, w.cs - 4, w.cs - 4, c || 'base', c ? 'none' : 'line', 1, o * (c ? .92 : 1), 5));
  }
  const log = (S.log || []).slice(-w.logN), ly = gy + w.gh + 12 + 13;
  for (let i = 0; i < w.logN; i++) {
    const l = log[i];
    n.push(tx('wl' + i, w.x + 14, ly + i * 18, l ? (Array.isArray(l) ? l[0] : l) : '', 't-sm', l && Array.isArray(l) ? l[1] : (i === log.length - 1 ? 'ink' : null), o * (l && Array.isArray(l) && l[2] != null ? l[2] : 1)));
  }
  if (S.banner) {
    const b = S.banner, bw = Math.min(w.w - 30, b.w || 330), bh = b.sub ? 50 : 36;
    n.push({t: 'box', k: 'wban', x: w.x + (w.w - bw) / 2, y: gy + w.gh / 2 - bh / 2, w: bw, h: bh, rx: 8, label: b.s, lcls: 't-mid', sub: b.sub,
      fill: b.c || 'k', tint: .16, stroke: b.c || 'k', sw: 2, o: b.o == null ? 1 : b.o});
  }
  return n;
}

/* ---------- persisted files ---------- */
const PROG = [['#1 搭好环境；功能清单全部未通过', '#1 环境就绪'], ['#2 完成「新建对话」按钮，已测试', '#2 完成新建对话'],
  ['#3 完成 1 个功能，已端到端测试', '#3 完成第 2 项'], ['#4 完成 1 个功能，已端到端测试', '#4 完成第 3 项'], ['#5 完成 1 个功能，已端到端测试', '#5 完成第 4 项']];
const GIT = [['初始提交：init.sh、进度文件、功能清单', '初始提交'], ['实现「新建对话」按钮', '新建对话按钮'],
  ['实现第 2 个功能', '第 2 个功能'], ['实现第 3 个功能', '第 3 个功能'], ['实现第 4 个功能', '第 4 个功能']];
const FNAME = {init: 'init.sh', prog: 'claude-progress.txt', feat: 'feature_list.json', git: 'git log'};
const featSt = (pass, sel) => Array.from({length: NF}, (_, i) => i < pass ? 1 : i === sel ? 2 : 0);

function files(L, S) {
  const n = [], nar = L.nar, show = S.show || {}, hl = S.hl || {};
  for (const key of ['init', 'prog', 'feat', 'git']) {
    const c = L.files[key], o = show[key] == null ? 1 : show[key], ph = S.ph;
    n.push({t: 'box', k: 'fc_' + key, x: c.x, y: c.y, w: c.w, h: c.h, rx: 10, label: '', fill: 'o', tint: ph ? .02 : .08,
      stroke: hl[key] ? (typeof hl[key] === 'string' ? hl[key] : 'o') : 'o', sw: hl[key] ? 3 : 1.5, dash: !!ph, o});
    n.push(tx('ft_' + key, c.x + 10, c.y + (nar ? 20 : 23), FNAME[key], nar ? 't-sm' : 't-mid', 'ink', o));
    if (ph) { n.push(tx('fp_' + key, c.x + 10, c.y + (nar ? 42 : 45), '（待写）', 't-sm', null, o * .8)); continue; }
    if (key === 'init') {
      n.push(tx('fi0', c.x + 10, c.y + (nar ? 42 : 45), nar ? '启动开发服务器' : '启动开发服务器（dev server）的脚本', 't-sm', null, o));
      if (nar) n.push(tx('fi1', c.x + 10, c.y + 60, '（每个会话先跑）', 't-sm', null, o));
    }
    if (key === 'prog') {
      const ls = S.prog || [], N = L.progN, sh = ls.slice(-N);
      for (let i = 0; i < N; i++) {
        const li = sh[i], isNew = li && ls.length - sh.length + i === ls.length - 1;
        n.push(tx('fpl' + i, c.x + 10, c.y + (nar ? 42 : 45) + i * 18, li ? PROG[li - 1][nar ? 1 : 0] : '', 't-sm', isNew && S.newProg != null ? 'o' : null, o * (isNew && S.newProg != null ? S.newProg : 1)));
      }
    }
    if (key === 'feat') {
      const st = S.feat || featSt(0, -1), np = st.filter(v => v === 1).length;
      n.push(tx('fcnt', nar ? c.x + 10 : c.x + c.w - 10, nar ? c.y + 104 : c.y + 23, `通过 ${np}/${NF}`, nar ? 't-sm' : 't-sm t-e', np ? 'v' : null, o));
      n.push(tx('fsub', c.x + 10, c.y + (nar ? 40 : 44), nar ? '200+ 项（20 格示意）' : '原文 200 多项（这里画 20 格示意）', 't-sm', null, o));
      const s = nar ? 12 : Math.min(22, Math.floor((c.w - 20 - 9 * 5) / 10)), g = nar ? 3 : 5, x0 = c.x + 10, y0 = c.y + (nar ? 52 : 56);
      for (let i = 0; i < NF; i++) {
        const v = st[i], x = x0 + (i % 10) * (s + g), y = y0 + Math.floor(i / 10) * (s + g);
        n.push(sq('fq' + i, x, y, s, s, v === 1 ? 'v' : 'bg', v === 1 ? 'v' : v === 2 ? 'q' : 'ink2', v === 2 ? 2.6 : 1, o * (S.featDim && v === 0 ? .45 : 1), 3));
      }
    }
    if (key === 'git') {
      const ls = S.git || [], N = L.gitN, sh = ls.slice(-N).reverse();
      for (let i = 0; i < N; i++) {
        const li = sh[i], isNew = li && i === 0 && S.newGit != null, oo = o * (isNew ? S.newGit : 1);
        const y = c.y + (nar ? 42 : 45) + i * 18;
        n.push({t: 'path', k: 'fgd' + i, d: `M${c.x + 14} ${y - 4}m-3.5 0a3.5 3.5 0 1 0 7 0a3.5 3.5 0 1 0 -7 0`, cls: 'fp', fillc: isNew ? 'o' : 'ink2', stroke: 'none', o: li ? oo : 0});
        n.push(tx('fgl' + i, c.x + 24, y, li ? GIT[li - 1][nar ? 1 : 0] : '', 't-sm', isNew ? 'o' : null, oo));
      }
    }
  }
  return n;
}

/* route between window and a file card; dir 'w' = window → file, 'r' = file → window */
function route(L, key, dir) {
  const w = L.win, c = L.files[key];
  let pts;
  if (!L.nar) {
    const off = (c.idx - 1.5) * 16, wy = w.y + w.h / 2 + off, mx = w.x + w.w + 18 + c.idx * 9;
    pts = [[w.x + w.w + 3, wy], [mx, wy], [mx, c.y + c.h / 2], [c.x - 4, c.y + c.h / 2]];
  } else if (c.row === 0) {
    const x = c.x + c.w / 2 + (c.col ? -20 : 20);
    pts = [[x, w.y + w.h + 3], [x, c.y - 4]];
  } else {
    const gx = L.W / 2 + (c.col ? 1.5 : -1.5);
    pts = [[gx, w.y + w.h + 3], [gx, c.y + c.h / 2]];
  }
  return dir === 'r' ? pts.slice().reverse() : pts;
}
/* one transfer: an arrow + a few tokens sliding along it during u ∈ (0,1) */
function xfer(L, k, key, dir, col, u, nTok = 3) {
  const n = [], pts = route(L, key, dir), on = u > 0 && u < 1, ao = u <= 0 ? 0 : u >= 1 ? 0.25 : 1;
  n.push({t: 'path', k: 'xa' + k, d: polyD(pts), cls: 'pth', stroke: dir === 'r' ? 'ink2' : 'o', sw: 1.8, mk: dir === 'r' ? 'ink2' : 'o', dash: dir === 'r', o: ao});
  for (let j = 0; j < nTok; j++) {
    const uu = seg(u, j * .18, j * .18 + .64), p = along(pts, ease(uu));
    n.push({t: 'path', k: 'xt' + k + j, d: rp(-6, -6, 12, 12, 3), cls: 'fp', fillc: col, stroke: 'none', x: p[0], y: p[1], o: on && uu > 0 && uu < 1 ? 1 : 0});
  }
  return n;
}

/* ---------- run area: dev server + browser ---------- */
function runArea(L, R) {
  const n = [], r = L.run, nar = L.nar, o = R.o == null ? 1 : R.o;
  n.push(tx('rt', r.x + 2, r.y + 12, '运行与测试', 't-sm', null, o));
  const sw = nar ? 110 : 140, sy = r.y + 22, bh = r.h - 22;
  n.push({t: 'box', k: 'rs', x: r.x, y: sy, w: sw, h: Math.min(70, bh), rx: 10, label: '开发服务器', lcls: 't-mid', sub: R.on ? '运行中（init.sh）' : '未启动',
    fill: R.on ? 'v' : 'x', tint: R.on ? .16 : .03, stroke: R.on ? 'v' : 'line', dash: !R.on, o});
  const bx = r.x + sw + 12, bw = r.w - sw - 12;
  n.push({t: 'box', k: 'rb', x: bx, y: sy, w: bw, h: bh, rx: 10, label: '', fill: 'x', tint: .03, stroke: R.items ? 'x' : 'line', dash: !R.items, o});
  n.push(tx('rbt', bx + 10, sy + 20, nar ? 'Puppeteer MCP 浏览器' : '浏览器自动化（Puppeteer MCP）', 't-sm', 'ink', o));
  const items = R.items || [], N = nar ? 3 : 5;
  for (let i = 0; i < N; i++) {
    const it = items[i], st = it ? it[1] : 0;
    n.push(tx('rbi' + i, bx + 10, sy + (nar ? 44 : 48) + i * (nar ? 22 : 24), it ? (st === 1 ? '✓ ' : st === 2 ? '▶ ' : '· ') + it[0] : '', 't-sm', st === 1 ? 'v' : st === 2 ? 'q' : null, o * (it ? (st ? 1 : .6) : 0)));
  }
  return n;
}
/* free text lines in a region */
function note(k, x, y, arr, cls, o, lh = 20) {
  return arr.map((l, i) => tx(k + i, x, y + i * lh, Array.isArray(l) ? l[0] : l, cls || 't-sm', Array.isArray(l) ? l[1] : null, o));
}

/* ---------- shared session states ---------- */
const S1_END = () => cells([['x', 3], ['o', 26]]);
const S2_BEAR = 7, S2_TEST = 4, S2_IMPL = 12, S2_TEST2 = 4, S2_WR = 2;
const s2cells = (bear, t1, impl, t2, wr) => cells([['x', bear], ['v', t1], ['q', impl], ['v', t2], ['o', wr]]);
const COD = n => `会话 ${n} · 编码 agent`;
const INIT_FILES = {prog: [1], feat: featSt(0, -1), git: [1]};

/* ---------- steps ---------- */
const steps = [
{title: '每个新会话都从零开始', dur: 4200, hold: 2800,
 body: '<p>长任务往往要做好几个小时甚至好几天，一个上下文窗口装不下，只能切成一段段<b>离散的会话（session）</b>。麻烦在于：<b>每个新会话开始时，对之前发生的事没有任何记忆</b>。</p><p>原文的比喻：一个靠轮班工程师推进的软件项目，每个新来的工程师都不记得上一班做了什么。所以 agent 需要一种办法，在两个编码会话之间「搭桥」。</p>',
 f: '一个长任务 = 很多个上下文窗口 &nbsp;·&nbsp; 窗口之间默认什么都不传',
 draw(L, t) {
  const n = [], fill = seg(t, 0, .42), clr = seg(t, .55, .78), s2 = t > .7;
  const nCells = Math.floor(NC * fill * (1 - clr));
  n.push(...chips(L, s2 ? 1 : 0, false));
  n.push(...win(L, {sess: s2 ? '会话 2' : '会话 1', cells: cells([['q', nCells]]),
    log: s2 ? [['新会话：上一班做了什么？', 'k']] : t > .42 ? ['做了很多工作……', ['上下文窗口用完了', 'k']] : ['开始工作：写代码、跑命令……'],
    banner: t > .42 && t < .62 ? {s: '上下文窗口用完', c: 'k', o: seg(t, .42, .48)} : s2 ? {s: '这里没有会话 1 的任何记忆', c: 'x', o: seg(t, .78, .9)} : null}));
  const fa = L.fa;
  n.push({t: 'box', k: 'faph', x: fa.x, y: fa.y, w: fa.w, h: fa.h, rx: 12, label: '（还没有设计任何交接物）', lcls: 't-sm', fill: 'x', tint: .02, stroke: 'line', dash: true});
  n.push(...note('an', L.run.x + 2, L.run.y + 18, L.nar ? ['像轮班的工程师：', '每个新来的人都不记得', '上一班发生了什么。'] : ['像轮班的工程师：', '每个新来的人都不记得上一班发生了什么。', '可一个复杂项目，几乎不可能在一个窗口里做完。'], 't-mid', seg(t, .2, .4), 24));
  return {nodes: n, ro: t < .42 ? '会话 1 在一个上下文窗口里工作，窗口一格格被填满（32 格是示意）。' : t < .7 ? '窗口用完，会话 1 结束；窗口里的内容随之消失。' : '会话 2 拿到一个全新的空窗口：它不知道会话 1 做到了哪里。'};
 }},
{title: '失败模式一：一次做太多', dur: 6000, hold: 3200,
 body: '<p>只给一句高层需求（例如 “build a clone of claude.ai”），即使是 Opus 4.5 跑在 Claude Agent SDK 上、跨多个窗口循环，也做不出生产级的 web 应用。第一种失败：agent 想<b>一口气把整个应用做完</b>（one-shot），结果实现到一半上下文就用完了。</p><p>下一个会话面对的是<b>做了一半、没有记录</b>的功能，只能猜之前发生了什么，再花大量时间把基本功能修好。SDK 自带的<b>压缩（compaction）</b>也不够：摘要并不总能把清晰的指令传给下一个 agent。</p>',
 f: '一次做太多 → 中途耗尽上下文 → 半成品 + 无记录 → 下个会话靠猜',
 draw(L, t) {
  const n = [], nar = L.nar;
  const a = seg(t, 0, .3), cmp = seg(t, .3, .42), b = seg(t, .45, .7), nx = t > .8, c = seg(t, .84, 1);
  let arr, log, ban = null, sess = '会话 1';
  if (t < .3) { arr = cells([['q', NC * a]]); log = ['需求：build a clone of claude.ai', ['一口气实现整个应用（one-shot）', 'q']]; }
  else if (t < .45) { arr = cmp < .5 ? cells([['q', NC * (1 - cmp * 1.6)]]) : cells([['x', 4]]); log = ['一口气实现整个应用（one-shot）', ['压缩（compaction）：历史浓缩成摘要', 'x']]; ban = {s: '压缩（compaction）', sub: '摘要不一定把指令说清楚', c: 'x', o: seg(t, .3, .34) * (1 - seg(t, .42, .45))}; }
  else if (!nx) { arr = cells([['x', 4], ['q', 24 * b], ['k', b > .85 ? 4 : 0]]); log = ['继续实现……', ['上下文又用完：功能做了一半', 'k'], ['没有写下任何记录', 'k']]; ban = t > .7 ? {s: '功能做了一半，也没写记录', c: 'k', o: seg(t, .7, .74)} : null; }
  else { sess = '会话 2'; arr = cells([['k', 14 * c]]); log = ['这个半成品是怎么回事？', ['猜测之前发生了什么', 'k'], ['先花时间把基本功能修好', 'k']]; }
  n.push(...chips(L, nx ? 1 : 0, false));
  n.push(...win(L, {sess, cells: arr, log, banner: ban}));
  const fa = L.fa;
  n.push({t: 'box', k: 'faph', x: fa.x, y: fa.y, w: fa.w, h: fa.h, rx: 12, label: '（没有交接物：只有做了一半的代码）', lcls: 't-sm', fill: 'x', tint: .02, stroke: 'line', dash: true});
  /* app state in run area */
  const r = L.run, bs = nar ? 26 : 30, g = 6, nb = nar ? 10 : 10, x0 = r.x + 2, y0 = r.y + 40;
  n.push(tx('apt', r.x + 2, r.y + 18, '应用的状态（示意）', 't-sm', 'ink'));
  const built = t < .3 ? Math.floor(3 * a) : 3, half = t >= .62 ? 1 : 0;
  for (let i = 0; i < nb; i++) {
    const st = i < built ? 1 : i === built && half ? 2 : 0;
    n.push(sq('apq' + i, x0 + i * (bs + g), y0, bs, bs, st === 1 ? 'q' : 'bg', st === 1 ? 'q' : st === 2 ? 'k' : 'line', st === 2 ? 2.4 : 1, 1, 5));
  }
  n.push(tx('aph', x0 + (built) * (bs + g) + bs / 2, y0 + bs + 20, half ? '↑ 半成品，没有说明' : '', 't-sm t-c', 'k', seg(t, .62, .7)));
  n.push(tx('ap2', r.x + 2, y0 + bs + 44, nx ? '下个会话的预算先花在「搞清状况」上' : '', 't-sm', 'k', c));
  return {nodes: n, ro: t < .3 ? 'agent 试图一次实现所有功能，窗口飞快填满。' : t < .45 ? '压缩把历史缩成几格摘要，腾出空间，但摘要未必说得清「做到哪了」。' : !nx ? '又一次耗尽上下文：一个功能停在半路，也没有任何记录。' : '会话 2 只能先猜、先修，大量 token 花在收拾上一个会话的烂摊子上。'};
 }},
{title: '失败模式二：过早宣布完成', dur: 4200, hold: 3000,
 body: '<p>第二种失败多出现在项目后期：已经做出一些功能之后，新的 agent 实例<b>四处看看，发现已经有进展，就宣布整个任务完成了</b>。</p><p>根源是没有一份「完整功能长什么样」的清单：agent 只能凭眼前看到的代码估计进度，而它看到的只是冰山一角。</p>',
 f: '看到有进展 ≠ 全部做完',
 draw(L, t) {
  const n = [], nar = L.nar, look = seg(t, 0, .35), dec = seg(t, .4, .5), rev = seg(t, .6, .85);
  n.push(...chips(L, 3, false));
  n.push(...win(L, {sess: '会话 4', cells: cells([['x', 8 * look]]),
    log: t < .4 ? ['看看目录、读读代码……', ['已经有好几个功能能用了', 'x']] : ['已经有好几个功能能用了', ['结论：项目完成了', 'k']],
    banner: t > .4 ? {s: '「项目完成了」', c: 'k', o: dec} : null}));
  const fa = L.fa, built = 5;
  n.push({t: 'box', k: 'faph', x: fa.x, y: fa.y, w: fa.w, h: fa.h, rx: 12, label: '', fill: 'k', tint: .03 * rev, stroke: rev > 0 ? 'k' : 'line', dash: true});
  n.push(tx('fat', fa.x + 12, fa.y + 26, nar ? '实际需要的全部功能' : '实际需要的全部功能（agent 手里没有这份清单）', 't-mid', null, seg(t, .55, .7)));
  if (nar) n.push(tx('fat2', fa.x + 12, fa.y + 46, '（agent 手里没有这份清单）', 't-sm', null, seg(t, .55, .7)));
  const s = nar ? 26 : Math.min(30, Math.floor((fa.w - 24 - 9 * 6) / 10)), g = 6, x0 = fa.x + 12, y0 = fa.y + (nar ? 66 : 50);
  for (let i = 0; i < NF; i++) {
    const x = x0 + (i % 10) * (s + g), y = y0 + Math.floor(i / 10) * (s + g), b = i < built;
    n.push(sq('rq' + i, x, y, s, s, b ? 'q' : 'bg', b ? 'q' : 'k', b ? 1 : 1.4, b ? 1 : rev, 4));
  }
  n.push(tx('rqc', x0, y0 + 2 * (s + g) + 22, `已做 ${built}/${NF}（示意），其余 ${NF - built} 项还没开始`, 't-sm', 'k', rev));
  const r = L.run, bs = nar ? 26 : 30, gg = 6;
  n.push(tx('apt', r.x + 2, r.y + 18, 'agent 眼里的应用', 't-sm', 'ink'));
  for (let i = 0; i < built; i++) n.push(sq('apq' + i, r.x + 2 + i * (bs + gg), r.y + 40, bs, bs, 'q', 'q', 1, look > i / built ? 1 : .2, 5));
  n.push(tx('ap2', r.x + 2, r.y + 40 + bs + 26, '能跑起来，看着像完成了', 't-sm', null, seg(t, .3, .4)));
  return {nodes: n, ro: t < .4 ? '后期的某个会话：先四处看看已经做了什么。' : t < .6 ? '看到不少功能已经能用，于是宣布「完成」。' : '可完整需求里大部分功能还没做；没有清单，agent 根本没法知道。'};
 }},
{title: '两段式方案：初始化 agent + 编码 agent', dur: 3600, hold: 3200,
 body: '<p>于是问题拆成两半：先搭一个<b>为全部功能打好地基</b>的初始环境，让 agent 能一步步、一个功能一个功能地做；再要求每个 agent 每次只做<b>增量进展</b>，并在会话结束时把环境留在<b>干净状态（clean state）</b>。</p><p>「干净」指适合合并进 main 分支的代码：没有大 bug、整齐有文档，下一位开发者不用先收拾无关的烂摊子就能开始做新功能。</p>',
 f: '会话 1：初始化 agent（专门的提示词）&nbsp;→&nbsp; 会话 2…N：编码 agent',
 draw(L, t) {
  const n = [], nar = L.nar, w = L.win, a = seg(t, .05, .3), b = seg(t, .3, .55), c = seg(t, .6, .85);
  n.push(...chips(L, -1, true));
  const bh = (w.h - 12) / 2, bxs = [['s', '初始化 agent（initializer agent）', ['只在第一个会话运行，用专门的提示词', '把环境搭好，为后面所有功能打地基'], a],
    ['q', '编码 agent（coding agent）', ['之后的每一个会话', '每次做增量进展，并留下清晰的交接物'], b]];
  bxs.forEach(([col, ttl, ls, o], i) => {
    const y = w.y + i * (bh + 12);
    n.push({t: 'box', k: 'rb' + i, x: w.x, y, w: w.w, h: bh, rx: 12, label: '', fill: col, tint: .1, stroke: col, sw: 2, o});
    n.push(tx('rbt' + i, w.x + 14, y + 30, ttl, 't-ttl', col, o));
    ls.forEach((l, j) => n.push(tx('rbl' + i + j, w.x + 14, y + 58 + j * 22, l, 't-sm', 'ink', o)));
  });
  n.push(...files(L, {ph: true, show: {init: c, prog: c, feat: c, git: c}}));
  if (!nar) n.push(tx('fah', L.fa.x + L.fa.w / 2, L.fa.y + L.fa.h + 24, '↑ 初始化 agent 要写下的交接物', 't-sm t-c', 's', c));
  n.push(...note('cl', L.run.x + 2, L.run.y + 18, [['干净状态（clean state）', 'ink'], '= 可以直接合并进 main 分支的代码', '没有大 bug，整齐、有文档', '下一个会话不用先收拾烂摊子'], 't-sm', seg(t, .8, 1), nar ? 22 : 26));
  return {nodes: n, ro: t < .6 ? '两种角色用的是同一个 agent harness，区别只在于第一个会话的提示词不同。' : '初始化 agent 要写下四样东西，后面的编码 agent 全靠它们接上。'};
 }},
{title: '会话 1：初始化 agent 搭好环境', dur: 6400, hold: 3000,
 body: '<p>第一个会话用专门的提示词，让模型先搭环境，而不是直接写功能：</p><p><b>init.sh</b>：启动开发服务器的脚本；<b>claude-progress.txt</b>：记录各个 agent 做过什么的日志；<b>功能清单</b>（feature_list.json）：把用户的一句需求展开成完整的功能列表；最后是一次<b>初始 git 提交</b>，记录加了哪些文件。</p>',
 shapes: [['init.sh', '启动开发服务器'], ['claude-progress.txt', '进度日志'], ['feature_list.json', '功能清单，全部 "passes": false'], ['git', '初始提交']],
 code: '项目目录/\n├── init.sh\n├── claude-progress.txt\n├── feature_list.json\n└── .git/          <span class="c"># 初始提交</span>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const rd = seg(t, 0, .1), u1 = seg(t, .1, .3), u2 = seg(t, .3, .48), u3 = seg(t, .48, .72), u4 = seg(t, .74, .92);
  const nO = 26 * (u1 * .2 + u2 * .2 + u3 * .4 + u4 * .2);
  const log = ['读需求：build a clone of claude.ai'];
  if (u1 > 0) log.push(['写 init.sh', 'o']); if (u2 > 0) log.push(['写 claude-progress.txt', 'o']);
  if (u3 > 0) log.push(['写 feature_list.json（全部 false）', 'o']); if (u4 > 0) log.push(['git commit：初始提交', 'o']);
  n.push(...chips(L, 0, true));
  n.push(...win(L, {sess: '会话 1 · 初始化 agent', role: 's', cells: cells([['x', 3 * rd], ['o', nO]]), log}));
  const fe = Math.floor(NF * seg(u3, .3, 1) + 1e-6);
  n.push(...files(L, {show: {init: seg(u1, .5, .8), prog: seg(u2, .5, .8), feat: seg(u3, .3, .5), git: seg(u4, .5, .8)},
    prog: u2 > .6 ? [1] : [], git: u4 > .6 ? [1] : [], feat: featSt(0, -1).map((v, i) => i < fe ? 0 : 0), featDim: false,
    hl: {init: u1 > 0 && u1 < 1, prog: u2 > 0 && u2 < 1, feat: u3 > 0 && u3 < 1, git: u4 > 0 && u4 < 1}}));
  n.push(...xfer(L, 'i', 'init', 'w', 'o', u1), ...xfer(L, 'p', 'prog', 'w', 'o', u2), ...xfer(L, 'f', 'feat', 'w', 'o', u3), ...xfer(L, 'g', 'git', 'w', 'o', u4));
  const r = L.run;
  n.push({t: 'box', k: 'up', x: r.x, y: r.y + 22, w: r.w, h: 64, rx: 10, label: 'build a clone of claude.ai', lcls: 't-mid', sub: '一句高层需求（原文的例子）', fill: 'x', tint: .06, stroke: 'x', o: 1});
  n.push(tx('upt', r.x + 2, r.y + 12, '输入', 't-sm'));
  n.push(tx('up2', r.x + 2, r.y + 112, nar ? '初始化 agent 把它展开成完整的功能清单' : '初始化 agent 把这一句展开成完整的功能清单 →', 't-sm', 's', seg(t, .5, .7)));
  return {nodes: n, ro: u4 >= 1 ? '环境就绪：4 样交接物都落在磁盘上，功能清单里每一项都是 <b>"passes": false</b>。' : '初始化 agent 一边消耗上下文，一边把交接物一个个写到磁盘上。'};
 }},
{title: '功能清单：200 多项，全部标为未通过', dur: 4200, hold: 3400,
 body: '<p>在 claude.ai 克隆的例子里，初始化 agent 写出了<b>200 多个功能</b>，例如「用户能新建对话、输入问题、按回车、看到 AI 回复」。它们一开始<b>全部标为 failing</b>，后面的编码 agent 就有了「完整功能长什么样」的清晰轮廓。</p><p>编码 agent 只许改 <b>passes</b> 字段，提示词里还写了重话：删除或修改测试是不可接受的。选 JSON 而不是 Markdown，是因为模型更不容易乱改或覆盖 JSON 文件。</p>',
 f: '"passes": false &nbsp;→&nbsp; 仔细测试之后才能改成 true',
 code: esc('{\n  "category": "functional",\n  "description": "New chat button creates a fresh conversation",\n  "steps": [\n    "Navigate to main interface",\n    "Click the \'New Chat\' button",\n    "Verify a new conversation is created",\n    "Check that chat area shows welcome state",\n    "Verify conversation appears in sidebar"\n  ],\n  "passes": false\n}'),
 draw(L, t) {
  const n = [], nar = L.nar, w = L.win, a = seg(t, 0, .25), hp = seg(t, .35, .55), lk = seg(t, .6, .8);
  n.push(...chips(L, 0, true));
  n.push(...win(L, {sess: '会话 1 · 初始化 agent', role: 's', cells: S1_END(), log: [], o: .12}));
  n.push(...files(L, {...INIT_FILES, hl: {feat: 's'}, show: {init: .35, prog: .35, git: .35}, featDim: false}));
  /* zoomed JSON entry over the window area */
  n.push({t: 'box', k: 'jz', x: w.x, y: w.y, w: w.w, h: w.h, rx: 12, label: '', fill: 'o', tint: .07, stroke: 'o', sw: 2, o: a});
  n.push(tx('jzt', w.x + 14, w.y + 24, 'feature_list.json 里的一条（原文示例）', 't-sm', 'ink', a));
  const J = nar ? ['{', '  "category": "functional",', '  "description": "New chat', '     button creates a fresh', '     conversation",', '  "steps": [ …5 个测试步骤… ],', '  "passes": false', '}']
    : ['{', '  "category": "functional",', '  "description": "New chat button', '     creates a fresh conversation",', '  "steps": [ …5 个测试步骤… ],', '  "passes": false', '}'];
  const lh = nar ? 19 : 22, jy = w.y + 50;
  J.forEach((l, i) => {
    const isP = l.includes('passes');
    const ind = l.length - l.trimStart().length;
    n.push(tx('jl' + i, w.x + 18 + ind * 7, jy + i * lh, l.trim(), 't-sm', isP ? 'k' : 'ink', a));
  });
  const pi = J.findIndex(l => l.includes('passes'));
  n.push({t: 'path', k: 'jph', d: rp(w.x + 10, jy + pi * lh - 15, nar ? 150 : 160, 21, 5), cls: 'fp', fillc: 'none', stroke: 'k', sw: 2, o: hp});
  n.push(tx('jpn', w.x + (nar ? 168 : 182), jy + pi * lh, '← 唯一允许改的字段', 't-sm', 'k', hp));
  n.push(tx('jlk', w.x + 18, w.y + w.h - 14, nar ? '其余字段：禁止删改' : '其余字段：禁止删除或修改（原文提示词）', 't-sm', 's', lk));
  const r = L.run;
  n.push(...note('jn', r.x + 2, r.y + 18, nar ? [['为什么用 JSON？', 'ink'], '和 Markdown 相比，模型更不容易', '乱改或覆盖 JSON 文件。'] : [['为什么用 JSON？', 'ink'], '和 Markdown 相比，模型更不容易', '不恰当地修改或覆盖 JSON 文件。', ['所有项一开始都是 failing：清单 = 「完成」的定义', 'o']], 't-sm', seg(t, .75, .95), 24));
  return {nodes: n, ro: '右边的 20 格代表原文的 200 多项功能，<b>全部未通过</b>。编码 agent 以后只能把某一项的 passes 从 false 改成 true。'};
 }},
{title: '交接：窗口清空，文件留下', dur: 5200, hold: 3200,
 body: '<p>会话 1 结束，上下文窗口里的一切随之消失。下一个会话从一个<b>全新的、空的上下文窗口</b>开始。</p><p>能跨过这道缝的只有磁盘上的东西：init.sh、claude-progress.txt、功能清单和 git 历史。原文说，关键在于让 agent 用全新窗口开工时能<b>快速搞清工作现状</b>，靠的就是进度文件加 git 历史。</p>',
 f: '上下文窗口：清空 &nbsp;·&nbsp; 磁盘上的文件：原样保留',
 draw(L, t) {
  const n = [], nar = L.nar, clr = seg(t, .15, .55), sw = t > .6, gl = seg(t, .2, .4) * (1 - seg(t, .85, 1));
  const left = Math.ceil(29 * (1 - clr));
  const arr = S1_END().map((c, i) => i < left ? c : null);
  n.push(...chips(L, sw ? 1 : 0, true));
  n.push(...win(L, {sess: sw ? COD(2) : '会话 1 · 初始化 agent', role: sw ? 'q' : 's', cells: arr,
    log: sw ? [['新窗口：一片空白', 'ink2']] : t < .15 ? ['git commit：初始提交', ['会话 1 结束', 'k']] : [['会话 1 结束', 'k'], ['上下文清空……', 'k']],
    banner: t < .15 ? {s: '会话 1 结束', c: 's', o: 1} : sw ? {s: '没有记忆，只有磁盘上的文件', c: 'q', o: seg(t, .7, .85)} : null}));
  const hl = gl > .05 ? {init: 'v', prog: 'v', feat: 'v', git: 'v'} : {};
  n.push(...files(L, {...INIT_FILES, hl}));
  const fa = L.fa;
  n.push(tx('keep', nar ? fa.x + fa.w / 2 : fa.x + fa.w / 2, nar ? fa.y - 6 : fa.y + fa.h + 24, '这些文件留在磁盘上', 't-sm t-c', 'v', gl));
  const r = L.run;
  n.push(...note('hn', r.x + 2, r.y + 18, [['清空的：上下文窗口里的一切', 'k'], ['留下的：init.sh · 进度文件', 'v'], ['　　　　功能清单 · git 历史', 'v']], 't-sm', seg(t, .3, .5), 24));
  return {nodes: n, ro: t < .15 ? '会话 1 做完了它的事，窗口里还装着它全部的思考过程。' : !sw ? '上下文窗口被清空：一格格消失。右边的文件不受影响。' : '会话 2 · 编码 agent 拿到的是空窗口，它对会话 1 一无所知，只能去读文件。'};
 }},
{title: '会话 2 开工：先读回现状', dur: 6000, hold: 3200,
 body: '<p>每个编码 agent 开工前都按提示词先「找方向」：运行 <b>pwd</b> 看自己在哪个目录（只能改这个目录里的文件）；读 <b>git 日志和进度文件</b>，了解最近做了什么；读<b>功能清单</b>，准备挑优先级最高、还没完成的功能。</p><p>这几步看着简单，但新窗口里的「记忆」全靠它们读回来。</p>',
 code: esc("[Assistant] I'll start by getting my bearings and understanding\n            the current state of the project.\n[Tool Use] <bash - pwd>\n[Tool Use] <read - claude-progress.txt>\n[Tool Use] <read - feature_list.json>\n[Assistant] Let me check the git log to see recent work.\n[Tool Use] <bash - git log --oneline -20>"),
 draw(L, t) {
  const n = [], p0 = seg(t, 0, .1), u1 = seg(t, .12, .36), u2 = seg(t, .38, .62), u3 = seg(t, .64, .88);
  const nX = 1 * p0 + 2 * u1 + 2 * u2 + 2 * u3;
  const log = [['$ pwd', 'x']];
  if (u1 > 0) log.push(['读 claude-progress.txt', 'x']); if (u2 > 0) log.push(['读 feature_list.json', 'x']); if (u3 > 0) log.push(['$ git log --oneline -20', 'x']);
  n.push(...chips(L, 1, true));
  n.push(...win(L, {sess: COD(2), role: 'q', cells: cells([['x', nX]]), log}));
  n.push(...files(L, {...INIT_FILES, hl: {prog: u1 > 0 && u1 < 1 ? 'x' : 0, feat: u2 > 0 && u2 < 1 ? 'x' : 0, git: u3 > 0 && u3 < 1 ? 'x' : 0}}));
  n.push(...xfer(L, 'p', 'prog', 'r', 'x', u1), ...xfer(L, 'f', 'feat', 'r', 'x', u2), ...xfer(L, 'g', 'git', 'r', 'x', u3));
  const r = L.run, kn = [['它现在知道：', 'ink']];
  if (u1 >= .7) kn.push('· 上个会话只搭了环境'); if (u2 >= .7) kn.push('· 20 项功能，0 项通过'); if (u3 >= .7) kn.push('· 只有 1 次初始提交');
  n.push(...note('kn', r.x + 2, r.y + 18, kn, 't-sm', 1, 24));
  return {nodes: n, ro: '虚线箭头 = 从磁盘读回上下文。几格（示意）的 token 就把「做到哪了」重新装进了新窗口。'};
 }},
{title: '跑 init.sh，先做基本端到端测试', dur: 5600, hold: 3200,
 body: '<p>动手写新功能之前，agent 先用 <b>init.sh</b> 启动开发服务器，再用 Puppeteer MCP 走一遍最基本的端到端流程：新建对话、发送消息、收到回复。</p><p>这样能马上发现上个会话有没有把应用留在坏掉的状态，并先修好已有 bug；要是直接开始做新功能，很可能让问题更糟。有了 init.sh，每个会话也省下了摸索「怎么测试代码」的 token。</p>',
 code: esc("[Assistant] Now let me check if there's an init.sh script\n            to restart the servers.\n<Starts the development server>\n[Assistant] Excellent! Now let me navigate to the application\n            and verify that some fundamental features are\n            still working.\n<Tests basic functionality>"),
 draw(L, t) {
  const n = [], u0 = seg(t, 0, .2), on = t > .25, its = ['新建一个对话', '发送一条消息', '收到 AI 回复'];
  const k = Math.floor(seg(t, .3, .9) * 3 + 1e-6), part = seg(t, .3, .9) * 3 - k;
  const nV = S2_TEST * seg(t, .3, .95);
  n.push(...chips(L, 1, true));
  n.push(...win(L, {sess: COD(2), role: 'q', cells: cells([['x', S2_BEAR], ['v', nV]]),
    log: ['$ git log --oneline -20', ['$ ./init.sh（启动开发服务器）', 'x'], ...(t > .3 ? [['基本端到端测试', 'v']] : [])]}));
  n.push(...files(L, {...INIT_FILES, hl: {init: u0 > 0 && u0 < 1 ? 'x' : 0}}));
  n.push(...xfer(L, 'i', 'init', 'r', 'x', u0));
  n.push(...runArea(L, {on, items: t > .3 ? its.map((s, i) => [s, i < k ? 1 : i === k ? 2 : 0]) : null}));
  return {nodes: n, ro: k >= 3 ? '基础功能正常，应用没被上个会话弄坏，可以开始做新功能了。（如果这里失败，先修好再说。）' : on ? '开发服务器已启动，浏览器像真实用户一样点一遍最核心的流程……' : 'agent 读 init.sh，用它启动开发服务器。'};
 }},
{title: '只挑一个功能，然后实现', dur: 5200, hold: 3200,
 body: '<p>从功能清单里挑<b>一个</b>还没通过的、优先级最高的功能（这里用原文 JSON 示例里的「New chat button creates a fresh conversation」），这个会话只做它。</p><p>原文说，这种「一次只做一个功能」的增量方式，是治「一次做太多」的关键：上下文预算只花在一个功能上，就不会在半路耗尽、留下半成品。</p>',
 f: '每个会话：1 个功能',
 draw(L, t) {
  const n = [], u = seg(t, .05, .25), impl = seg(t, .3, .95);
  n.push(...chips(L, 1, true));
  n.push(...win(L, {sess: COD(2), role: 'q', cells: cells([['x', S2_BEAR], ['v', S2_TEST], ['q', S2_IMPL * impl]]),
    log: [['选中：新建对话按钮', 'q'], ...(t > .3 ? [['只实现这一个功能', 'q']] : [])]}));
  n.push(...files(L, {...INIT_FILES, feat: featSt(0, t > .2 ? 0 : -1), featDim: t > .2, hl: {feat: u > 0 && u < 1 ? 'q' : 0}}));
  n.push(...xfer(L, 'f', 'feat', 'r', 'x', u, 2));
  n.push(...runArea(L, {on: true, items: [['新建一个对话', 1], ['发送一条消息', 1], ['收到 AI 回复', 1]], o: .45}));
  return {nodes: n, ro: t > .2 ? '蓝框 = 这次选中的功能；其余变淡的格子这个会话不碰。窗口里的蓝格是实现它花掉的上下文。' : '从功能清单里找出第一个未通过、优先级最高的功能。'};
 }},
{title: '像真实用户一样测试，再标记通过', dur: 6000, hold: 3400,
 body: '<p>没有明确要求时，Claude 常常改完代码、跑跑单元测试或用 <b>curl</b> 打一下开发服务器，就把功能标成完成，却没发现它<b>端到端并不能用</b>。</p><p>明确要求它用浏览器自动化工具、像人类用户一样测试之后，它大多能做好端到端验证，还能找出光看代码看不出的 bug。测完才把 <b>passes</b> 改成 true。仍有局限：例如 Puppeteer MCP 看不到浏览器原生的 alert 弹窗，依赖这类弹窗的功能更容易有 bug。</p>',
 code: esc('"steps": [\n  "Navigate to main interface",\n  "Click the \'New Chat\' button",\n  "Verify a new conversation is created",\n  "Check that chat area shows welcome state",\n  "Verify conversation appears in sidebar"\n],\n"passes": true        ') + '<span class="c"># 测完才改</span>',
 draw(L, t) {
  const n = [], nar = L.nar, ts = seg(t, .05, .6), u = seg(t, .66, .86), done = t > .8;
  const its = nar ? ['点击 New Chat 按钮', '确认新对话已创建', '侧栏出现该对话'] : ['进入主界面', '点击 New Chat 按钮', '确认新对话已创建', '确认聊天区显示欢迎状态', '确认侧栏出现该对话'];
  const k = Math.floor(ts * its.length + 1e-6);
  n.push(...chips(L, 1, true));
  n.push(...win(L, {sess: COD(2), role: 'q', cells: cells([['x', S2_BEAR], ['v', S2_TEST], ['q', S2_IMPL], ['v', S2_TEST2 * ts]]),
    log: [['只实现这一个功能', 'q'], ['浏览器端到端测试（像用户一样）', 'v'], ...(t > .66 ? [['"passes": false → true', 'o']] : [])]}));
  n.push(...files(L, {...INIT_FILES, feat: featSt(done ? 1 : 0, done ? -1 : 0), hl: {feat: u > 0 && u < 1 ? 'o' : 0}}));
  n.push(...xfer(L, 'f', 'feat', 'w', 'o', u, 2));
  n.push(...runArea(L, {on: true, items: its.map((s, i) => [s, i < k ? 1 : i === k ? 2 : 0])}));
  return {nodes: n, ro: done ? '端到端测试全部通过，这一项在功能清单里变绿：<b>"passes": true</b>。' : '按这条功能自带的 steps，在浏览器里逐步验证（右侧代码是原文 JSON 里的 5 步）。'};
 }},
{title: '收尾：git 提交 + 更新进度', dur: 5200, hold: 3200,
 body: '<p>会话结束前，agent 用<b>描述清楚的提交信息</b>把进展提交到 git，并在 claude-progress.txt 里写一段进度总结。</p><p>这样环境留在干净状态：下一个会话不用再猜发生了什么；万一某次改坏了，也能用 git 回退，找回能用的代码版本。</p>',
 code: 'git commit -m "实现新建对话按钮（已端到端测试）"\n<span class="c"># claude-progress.txt 追加一段：</span>\n<span class="c"># 做了什么、测了什么、下一步建议</span>\n<span class="c"># （提交信息与进度文字为示意）</span>',
 draw(L, t) {
  const n = [], u1 = seg(t, .08, .4), u2 = seg(t, .46, .78);
  n.push(...chips(L, 1, true));
  n.push(...win(L, {sess: COD(2), role: 'q', cells: s2cells(S2_BEAR, S2_TEST, S2_IMPL, S2_TEST2, u1 * 1 + u2 * 1),
    log: [['"passes": false → true', 'o'], ['git commit：实现新建对话按钮', 'o'], ...(t > .46 ? [['更新 claude-progress.txt', 'o']] : [])]}));
  n.push(...files(L, {prog: u2 > .6 ? [1, 2] : [1], git: u1 > .6 ? [1, 2] : [1], feat: featSt(1, -1),
    newGit: u1 > .6 ? seg(u1, .6, 1) : null, newProg: u2 > .6 ? seg(u2, .6, 1) : null, hl: {git: u1 > 0 && u1 < 1 ? 'o' : 0, prog: u2 > 0 && u2 < 1 ? 'o' : 0}}));
  n.push(...xfer(L, 'g', 'git', 'w', 'o', u1), ...xfer(L, 'p', 'prog', 'w', 'o', u2));
  const r = L.run;
  n.push(...note('cn', r.x + 2, r.y + 18, [['会话 2 留下的干净状态', 'ink'], ['· 1 个功能通过，有提交可回退', 'v'], ['· 进度文件写明做了什么', 'v'], ['· 没有做了一半的东西', 'v']], 't-sm', seg(t, .8, 1), 24));
  return {nodes: n, ro: t > .8 ? '会话 2 的工作全部落盘：窗口快满了也没关系，下一个会话能从文件里接上。' : '先提交 git，再在进度文件里追加一段总结。'};
 }},
{title: '循环：每个会话只靠文件接上', dur: 10500, hold: 3400,
 body: '<p>之后每个会话都重复同一套流程：<b>读回 → 基本测试 → 一个功能 → 端到端测试 → 标记通过 → 提交 + 写进度</b>，然后窗口清空，交给下一个会话。</p><p>会话之间没有共享的上下文，进度完全存在磁盘上：功能清单里的绿格一个个变多，git 历史和进度文件一行行变长。</p>',
 f: '会话 k 的起点 = 会话 k − 1 留下的文件',
 draw(L, t) {
  const n = [];
  const c0 = seg(t, 0, .1);
  let sessIdx, arr, log, pass, prog, git, newG = null, newP = null, rds = [0, 0, 0], wr = 0, sel = -1, phase;
  if (t < .1) {
    sessIdx = 2; pass = 1; prog = [1, 2]; git = [1, 2]; phase = 'clear';
    const left = Math.ceil(29 * (1 - c0)); arr = s2cells(S2_BEAR, S2_TEST, S2_IMPL, S2_TEST2, S2_WR).map((c, i) => i < left ? c : null);
    log = [['会话 2 结束', 'k'], ['上下文清空……', 'k']];
  } else {
    const cyc = Math.min(2, Math.floor((t - .1) / .3)), u = (t - .1 - cyc * .3) / .3;
    sessIdx = 3 + cyc; pass = 1 + cyc; prog = Array.from({length: 2 + cyc}, (_, i) => i + 1); git = prog.slice();
    const r = seg(u, 0, .2), b1 = seg(u, .2, .28), im = seg(u, .28, .52), b2 = seg(u, .52, .6), w = seg(u, .6, .78), cl = seg(u, .82, 1);
    rds = [seg(r, 0, .4), seg(r, .3, .7), seg(r, .6, 1)]; wr = w; sel = pass;
    if (w > .5) { pass++; sel = -1; prog = prog.concat(prog.length + 1); git = git.concat(git.length + 1); newG = seg(w, .5, 1); newP = seg(w, .5, 1); }
    const full = cells([['x', 6 * r], ['v', 3 * b1], ['q', 12 * im], ['v', 3 * b2], ['o', 2 * w]]);
    const left = Math.ceil(used(full) * (1 - cl));
    arr = full.map((c, i) => i < left ? c : null);
    phase = cl > 0 ? 'clear' : w > 0 ? 'write' : b2 > 0 ? 'test' : im > 0 ? 'impl' : b1 > 0 ? 'basic' : 'read';
    const LOG = {read: ['读回：进度文件 · 功能清单 · git log', 'x'], basic: ['./init.sh + 基本端到端测试', 'v'], impl: ['只做 1 个未通过的功能', 'q'], test: ['浏览器端到端测试', 'v'], write: ['标记通过 · git commit · 写进度', 'o'], clear: ['会话结束，上下文清空', 'k']};
    const order = ['read', 'basic', 'impl', 'test', 'write', 'clear'];
    log = order.slice(0, order.indexOf(phase) + 1).map(p => LOG[p]);
  }
  n.push(...chips(L, sessIdx - 1, true));
  n.push(...win(L, {sess: COD(sessIdx), role: 'q', cells: arr, log}));
  n.push(...files(L, {prog, git, feat: featSt(pass, sel), newGit: newG, newProg: newP,
    hl: {prog: rds[0] > 0 && rds[0] < 1 ? 'x' : wr > 0 && wr < 1 ? 'o' : 0, feat: rds[1] > 0 && rds[1] < 1 ? 'x' : wr > 0 && wr < 1 ? 'o' : 0, git: rds[2] > 0 && rds[2] < 1 ? 'x' : wr > 0 && wr < 1 ? 'o' : 0}}));
  n.push(...xfer(L, 'rp', 'prog', 'r', 'x', rds[0], 2), ...xfer(L, 'rf', 'feat', 'r', 'x', rds[1], 2), ...xfer(L, 'rg', 'git', 'r', 'x', rds[2], 2));
  n.push(...xfer(L, 'wf', 'feat', 'w', 'o', wr, 1), ...xfer(L, 'wg', 'git', 'w', 'o', seg(wr, .1, 1), 1), ...xfer(L, 'wp', 'prog', 'w', 'o', seg(wr, .2, 1), 1));
  const ph = {read: 0, basic: 1, impl: 2, test: 3, write: 4, clear: 5}[phase];
  const its = [['读回进度、清单、git log', 0], ['跑 init.sh + 基本测试', 0], ['只实现 1 个功能', 0], ['端到端测试', 0], ['标记通过 · 提交 · 写进度', 0]].map((it, i) => [it[0], t < .1 ? 0 : i < ph ? 1 : i === ph ? 2 : 0]);
  n.push(...runAreaLoop(L, its));
  return {nodes: n, ro: t < .1 ? '会话 2 结束，窗口清空；它留下的文件还在。' : `会话 ${sessIdx}：从空窗口开始，读回文件就接上了。目前功能清单通过 <b>${pass}/${NF}</b>（示意，每个会话推进 1 项）。`};
 }},
{title: '失败模式与对策对照表', dur: 4200, hold: 4000,
 body: '<p>原文最后把四种常见失败模式，以及初始化 agent 和编码 agent 各自的对策汇总成一张表。</p><p>每一行都对应前面的某一步：功能清单防止过早宣布完成，git 加进度文件防止留下烂摊子，端到端自测防止过早标记通过，init.sh 省去摸索怎么运行应用。</p>',
 draw(L, t) {
  const n = [], nar = L.nar;
  const ROWS = [
    ['过早宣布整个项目完成', '建功能清单：根据需求写结构化 JSON，列出端到端功能描述', '会话开始先读功能清单，只挑一个功能开始做'],
    ['环境留下 bug 或没记录的进度', '写好初始 git 仓库和进度笔记文件', '开头读进度笔记和 git 提交日志，在开发服务器上跑基本测试，抓出没记录的 bug；结尾写 git 提交和进度更新'],
    ['过早把功能标为完成', '建功能清单文件', '自我验证所有功能，仔细测试后才标为 “passing”'],
    ['要花时间摸索怎么运行应用', '写能启动开发服务器的 init.sh', '会话开始先读 init.sh']];
  const COLC = ['k', 's', 'q'];
  if (!nar) {
    const x0 = L.pad, tw = L.W - 2 * L.pad, cwid = [tw * .28, tw * .32, tw * .40], y0 = 24;
    const hd = ['问题', '初始化 agent 的做法', '编码 agent 的做法'];
    let x = x0;
    hd.forEach((h, j) => { n.push(tx('th' + j, x + 10, y0 + 20, h, 't-ttl', COLC[j])); x += cwid[j]; });
    n.push({t: 'path', k: 'thl', d: `M${x0} ${y0 + 34}H${x0 + tw}`, cls: 'pth', stroke: 'ink2', sw: 1.5});
    let y = y0 + 44;
    ROWS.forEach((row, i) => {
      const o = seg(t, .1 + i * .2, .3 + i * .2);
      const ws = row.map((s, j) => wrap(s, cwid[j] - 22, j === 0 ? 15 : 13));
      const h = Math.max(...ws.map((w, j) => w.length * (j === 0 ? 22 : 20))) + 20;
      n.push({t: 'box', k: 'tr' + i, x: x0, y, w: tw, h: h - 6, rx: 8, label: '', fill: 'x', tint: i % 2 ? .02 : .05, stroke: 'line', sw: 1, o});
      let xx = x0;
      ws.forEach((w, j) => {
        w.forEach((l, m) => n.push(tx(`tc${i}_${j}_${m}`, xx + 10, y + 21 + m * (j === 0 ? 22 : 20), l, j === 0 ? 't-mid' : 't-sm', j === 0 ? 'k' : 'ink', o)));
        xx += cwid[j];
      });
      y += h;
    });
    n.push(tx('tf', x0, Math.min(L.H - 12, y + 18), '原文表注：Summarizing four common failure modes and solutions in long-running AI agents.', 't-sm', null, seg(t, .9, 1)));
  } else {
    const x0 = L.pad, tw = L.W - 2 * L.pad;
    let y = 14;
    ROWS.forEach((row, i) => {
      const o = seg(t, .1 + i * .2, .3 + i * .2);
      const a = wrap(row[1], tw - 24 - 62), b = wrap(row[2], tw - 24 - 62);
      const h = 34 + a.length * 19 + 6 + b.length * 19 + 10;
      n.push({t: 'box', k: 'tr' + i, x: x0, y, w: tw, h, rx: 10, label: '', fill: 'k', tint: .04, stroke: 'line', sw: 1, o});
      n.push(tx('tp' + i, x0 + 12, y + 24, `${i + 1}. ${row[0]}`, 't-mid', 'k', o));
      n.push(tx('tia' + i, x0 + 12, y + 50, '初始化', 't-sm', 's', o));
      a.forEach((l, m) => n.push(tx(`ta${i}_${m}`, x0 + 74, y + 50 + m * 19, l, 't-sm', 'ink', o)));
      const yb = y + 50 + a.length * 19 + 6;
      n.push(tx('tib' + i, x0 + 12, yb, '编码', 't-sm', 'q', o));
      b.forEach((l, m) => n.push(tx(`tb${i}_${m}`, x0 + 74, yb + m * 19, l, 't-sm', 'ink', o)));
      y += h + 10;
    });
  }
  return {nodes: n, ro: '四种失败模式，每一种都由两个角色分工应对：初始化 agent 负责「打地基」，编码 agent 负责「每个会话的纪律」。'};
 }}
];

/* run area for the loop step: a checklist of the fixed session routine */
function runAreaLoop(L, its) {
  const n = [], r = L.run, nar = L.nar;
  n.push(tx('rt', r.x + 2, r.y + 12, '每个编码会话的固定流程', 't-sm'));
  n.push({t: 'box', k: 'rb', x: r.x, y: r.y + 22, w: r.w, h: r.h - 22, rx: 10, label: '', fill: 'x', tint: .03, stroke: 'x'});
  const lh = nar ? 21 : 26;
  its.forEach((it, i) => {
    const st = it[1];
    n.push(tx('rli' + i, r.x + 12, r.y + 22 + (nar ? 22 : 26) + i * lh, (st === 1 ? '✓ ' : st === 2 ? '▶ ' : '· ') + (i + 1) + ' ' + it[0], 't-sm', st === 1 ? 'v' : st === 2 ? 'q' : null, st ? 1 : .6));
  });
  return n;
}

VZ.player({steps, layout, state: {}});
