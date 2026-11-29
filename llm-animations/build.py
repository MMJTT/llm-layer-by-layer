import json, sys, os
D = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(D, 'src')
PAGES = json.load(open(os.path.join(S, 'pages.json'), encoding='utf-8'))
import glob
for mf in sorted(glob.glob(os.path.join(S, 'pages', '*.meta.json'))):
    PAGES[os.path.basename(mf)[:-10]] = json.load(open(mf, encoding='utf-8'))
core_css = open(os.path.join(S, 'core.css'), encoding='utf-8').read()
core_js = open(os.path.join(S, 'core.js'), encoding='utf-8').read()
tpl = open(os.path.join(S, 'template.html'), encoding='utf-8').read()
LEG = {'x': ('输入 / 残差流', '--x'), 'q': ('Query', '--q'), 'k': ('Key', '--k'), 'v': ('Value', '--v'), 's': ('分数 / 概率', '--s'), 'o': ('输出', '--o')}
def legend(keys):
    out = []
    for k in keys:
        if isinstance(k, list): out.append(f'<span><i style="background:{k[1]}"></i>{k[0]}</span>')
        else: n, v = LEG[k]; out.append(f'<span><i style="background:var({v})"></i>{n}</span>')
    return ''.join(out)
only = sys.argv[1:]
for name, m in PAGES.items():
    if name.startswith('_') or (only and name not in only): continue
    js = open(os.path.join(S, 'pages', name + '.js'), encoding='utf-8').read()
    pcss = os.path.join(S, 'pages', name + '.css')
    html = (tpl.replace('{{CSS}}', core_css).replace('{{PAGECSS}}', open(pcss, encoding='utf-8').read() if os.path.exists(pcss) else '')
        .replace('{{TITLE}}', m['title']).replace('{{H1}}', m['h1']).replace('{{LEDE}}', m['lede'])
        .replace('{{KICKER}}', m.get('kicker', '')).replace('{{LEGEND}}', legend(m.get('legend', [])))
        .replace('{{BACK}}', f'<a href="{PAGES["_index_url"]}">← 全部原理动画</a>' if PAGES.get('_index_url') else '')
        .replace('{{FOOT}}', m.get('foot', '')).replace('{{CORE}}', core_js).replace('{{PAGEJS}}', js))
    open(os.path.join(D, 'dist', name + '.html'), 'w', encoding='utf-8').write(html)
    print('built', name, len(html))
