// usage: node run.js page.html outdir [width] [dark]
const fs = require('fs'), path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');
const [,, file, out, W0, dark] = process.argv; const W = +(W0 || 900);
fs.mkdirSync(out, {recursive: true});
const errs = [];
const vc = new VirtualConsole(); vc.on('jsdomError', e => errs.push(String(e.stack || e))); vc.on('error', e => errs.push('console.error ' + e));
let html = fs.readFileSync(file, 'utf8').replace(/<link[^>]*fonts\.googleapis[^>]*>/g, '');
const dom = new JSDOM(html, {runScripts: 'dangerously', pretendToBeVisual: true, virtualConsole: vc,
  beforeParse(win) {
    win.ResizeObserver = class { constructor(cb) { this.cb = cb; } observe() {} disconnect() {} };
    win.matchMedia = q => ({matches: !!dark && /dark/.test(q), addEventListener() {}, removeEventListener() {}});
    Object.defineProperty(win.HTMLElement.prototype, 'clientWidth', {get() { return W; }});
    Object.defineProperty(win.HTMLElement.prototype, 'offsetWidth', {get() { return 120; }});
    win.SVGElement.prototype.getBBox = () => ({x: 0, y: 0, width: 10, height: 10});
  }});
const win = dom.window;
setTimeout(() => {
  const vz = win.__vz;
  if (!vz) { console.log('NO PLAYER', errs.join('\n')); process.exit(1); }
  const N = vz.steps.length, svg = win.document.getElementById('svg');
  const css = fs.readFileSync(path.join(__dirname, 'svgstyle.css'), 'utf8').replace(/var\(--(\w+)\)/g, (m, k) => (dark ? DARK : LIGHT)[k] || '#888');
  const ts = [];
  for (let k = 0; k < N; k++) {
    for (const t of [0.5, 1]) {
      try { vz.seek(k, t); } catch (e) { errs.push(`step ${k} t=${t}: ${e.stack}`); }
    }
    // export
    const clone = svg.cloneNode(true);
    clone.querySelectorAll('*').forEach(e => {
      const st = e.getAttribute('style') || '';
      const tr = /transform:\s*([^;]+)/.exec(st), op = /opacity:\s*([\d.]+)/.exec(st), fl = /fill:\s*([^;]+)/.exec(st);
      if (tr) e.setAttribute('transform', tr[1].replace(/px/g, ''));
      if (op) e.setAttribute('opacity', op[1]);
      if (fl) e.setAttribute('fill', fl[1]);
      e.removeAttribute('style');
    });
    const vb = svg.getAttribute('viewBox').split(' ');
    let s = clone.outerHTML.replace('<svg', `<svg xmlns="http://www.w3.org/2000/svg" width="${vb[2]}" height="${vb[3]}"`);
    s = s.replace(/(<svg[^>]*>)/, `$1<rect width="100%" height="100%" fill="${dark ? '#0d0e18' : '#ffffff'}"/><style>${css}</style>`);
    fs.writeFileSync(path.join(out, `s${String(k).padStart(2, '0')}.svg`), s);
    const d = win.document;
    ts.push(`${k + 1}. ${d.getElementById('st').textContent} | RO: ${d.getElementById('ro').textContent.slice(0, 160)}`);
  }
  fs.writeFileSync(path.join(out, 'captions.txt'), ts.join('\n'));
  console.log(`steps=${N} errors=${errs.length}`); if (errs.length) console.log(errs.slice(0, 8).join('\n---\n'));
  process.exit(0);
}, 300);
const LIGHT = {ink: '#14110f', ink2: '#5d5a66', accent: '#1d2bd8', line: '#e2e3ea', panel: '#f5f6fa', bg: '#ffffff'};
const DARK = {ink: '#ecebf3', ink2: '#a3a2b6', accent: '#8b96ff', line: '#262940', panel: '#131526', bg: '#0d0e18'};
