#!/usr/bin/env python3
"""推送前的隐私检查。

用法：python3 scripts/privacy_check.py [仓库根目录]

扫描所有文本文件（含 .ipynb、.html、.json、.srt），找邮箱、绝对路径、IP、
各类密钥、会话 id 和笔记本里多余的元数据。个人姓名、学校、机器名这类词
不写进仓库：放在根目录的 .privacy_terms.txt 里（每行一个，已被 .gitignore
忽略），脚本会一起查。发现任何问题时退出码为 1。
"""
import json, os, re, sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..'))
SKIP_DIRS = {'.git', '__pycache__', '.ipynb_checkpoints'}
BIN_EXT = {'.mp4', '.pth', '.pt', '.bin', '.safetensors', '.webp', '.png', '.jpg', '.jpeg', '.gif', '.pyc', '.zip', '.gz'}
MAX_BYTES = 60 * 1024 * 1024

PATTERNS = {
    'email': re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'),
    'abs_path': re.compile(r'(?<![\w.:/])(?:/mnt/|/home/|/Users/|/root/|/data/|/nfs/|/share/|/opt/conda/envs/|[A-Za-z]:\\\\?Users)'),
    'ipv4': re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])'),
    'secret': re.compile(r'(?:sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}'
                         r'|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}'
                         r'|-----BEGIN [A-Z ]*PRIVATE KEY-----)'),
    'secret_assign': re.compile(r'(?i)\b(?:api[_-]?key|token|secret|password|passwd)\b\s*[:=]\s*["\'][^"\'\s]{8,}["\']'),
    'session_id': re.compile(r'\b(?:cmsg|chan|cse|session)_[0-9A-Za-z]{16,}\b|claude\.ai/(?:artifact|chat|project)/'),
    'user_host': re.compile(r'\b[a-z_][a-z0-9_-]{1,31}@[A-Za-z0-9-]+:[~/]'),
}
ALLOW = {
    'email': re.compile(r'@(?:example\.(?:com|org)|anthropic\.com|users\.noreply\.github\.com)$|^git@github\.com$'),
    'ipv4': re.compile(r'^(?:10\.0\.0\.1|0\.0\.0\.0|127\.0\.0\.1|255\.255\.255\.\d+|1\.0\.0\.0)$'),
}
# 图片等 base64 数据里会碰巧拼出单词，扫描前先替换掉
B64 = re.compile(r'[A-Za-z0-9+/]{120,}={0,2}|(?:\\n|[A-Za-z0-9+/]){200,}')
NB_META_OK = {'kernelspec', 'language_info'}

def load_terms():
    p = os.path.join(ROOT, '.privacy_terms.txt')
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [t.strip() for t in f if t.strip() and not t.startswith('#')]

def ipv4_ok(s):
    parts = [int(x) for x in s.split('.')]
    return all(0 <= x <= 255 for x in parts)

def main():
    terms = [(t, re.compile(r'(?<![A-Za-z0-9])' + re.escape(t) + r'(?![A-Za-z0-9])', re.I)) for t in load_terms()]
    hits = []
    nfiles = 0
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for fn in fns:
            path = os.path.join(dp, fn)
            rel = os.path.relpath(path, ROOT)
            if rel in ('.privacy_terms.txt', os.path.join('scripts', 'privacy_check.py')):
                continue
            if os.path.splitext(fn)[1].lower() in BIN_EXT or os.path.getsize(path) > MAX_BYTES:
                continue
            try:
                text = open(path, encoding='utf-8').read()
            except UnicodeDecodeError:
                continue
            nfiles += 1
            raw = text
            text = B64.sub('<b64>', text)
            for kind, rx in PATTERNS.items():
                for m in rx.finditer(text):
                    s = m.group(0)
                    if kind in ALLOW and ALLOW[kind].search(s):
                        continue
                    if kind == 'ipv4' and not ipv4_ok(s):
                        continue
                    hits.append((rel, kind, text[max(0, m.start()-40):m.end()+40].replace('\n', ' ')))
            for t, rx in terms:
                for m in rx.finditer(text):
                    hits.append((rel, 'private_term', text[max(0, m.start()-40):m.end()+40].replace('\n', ' ')))
            if fn.endswith('.ipynb'):
                try:
                    nb = json.loads(raw)
                except Exception:
                    hits.append((rel, 'nb_parse', 'not valid JSON'))
                    continue
                extra = set(nb.get('metadata', {})) - NB_META_OK
                if extra:
                    hits.append((rel, 'nb_metadata', ', '.join(sorted(extra))))
                for i, c in enumerate(nb.get('cells', [])):
                    if c.get('metadata', {}).get('execution'):
                        hits.append((rel, 'nb_cell_timestamps', f'cell {i}'))
                        break
    for rel, kind, ctx in hits:
        print(f'[{kind}] {rel}: ...{ctx}...')
    print(f'\n扫描了 {nfiles} 个文本文件，私有词 {len(terms)} 个，发现 {len(hits)} 处。')
    sys.exit(1 if hits else 0)

if __name__ == '__main__':
    main()
