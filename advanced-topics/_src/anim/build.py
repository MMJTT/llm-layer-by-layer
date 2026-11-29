"""把 pages/<name>.js + pages/<name>.meta.json 拼成 ../../animations/<name>.html（单文件）。
用法：python3 build.py [name ...]   不给名字就全部重建。
core.css / core.js / template.html 拷贝自 ../../../llm-animations/src/（同一套播放器和配色）。"""
import json, sys, os, glob
D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(D, '..', '..', 'animations'))
core_css = open(os.path.join(D, 'core.css'), encoding='utf-8').read()
core_js = open(os.path.join(D, 'core.js'), encoding='utf-8').read()
tpl = open(os.path.join(D, 'template.html'), encoding='utf-8').read()
LEG = {'x': ('输入 / 残差流', '--x'), 'q': ('Query', '--q'), 'k': ('Key', '--k'), 'v': ('Value', '--v'), 's': ('分数 / 概率', '--s'), 'o': ('输出', '--o')}
def legend(keys):
    out = []
    for k in keys:
        if isinstance(k, list): out.append(f'<span><i style="background:{k[1]}"></i>{k[0]}</span>')
        else: n, v = LEG[k]; out.append(f'<span><i style="background:var({v})"></i>{n}</span>')
    return ''.join(out)
only = sys.argv[1:]
for mf in sorted(glob.glob(os.path.join(D, 'pages', '*.meta.json'))):
    name = os.path.basename(mf)[:-10]
    if only and name not in only: continue
    m = json.load(open(mf, encoding='utf-8'))
    js = open(os.path.join(D, 'pages', name + '.js'), encoding='utf-8').read()
    pcss = os.path.join(D, 'pages', name + '.css')
    back = f'<a href="{m["back"]}">{m.get("back_label", "← 返回")}</a>' if m.get('back') else ''
    html = (tpl.replace('{{CSS}}', core_css).replace('{{PAGECSS}}', open(pcss, encoding='utf-8').read() if os.path.exists(pcss) else '')
        .replace('{{TITLE}}', m['title']).replace('{{H1}}', m['h1']).replace('{{LEDE}}', m['lede'])
        .replace('{{KICKER}}', m.get('kicker', '')).replace('{{LEGEND}}', legend(m.get('legend', [])))
        .replace('{{BACK}}', back).replace('{{FOOT}}', m.get('foot', '')).replace('{{CORE}}', core_js).replace('{{PAGEJS}}', js))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name + '.html'), 'w', encoding='utf-8').write(html)
    print('built', name, len(html))
