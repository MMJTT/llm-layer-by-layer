"""把 ##MD / ##CODE 分隔的源文件变成 .ipynb，并在目标目录执行。
用法: python3 nbb.py src.txt out.ipynb
分隔行可带标签：`##CODE tags=anim:moe` 或 `##MD tags=a,b`，写进 cell.metadata.tags（学习站用它定位动画插在哪）。"""
import sys, os, nbformat, time
from nbclient import NotebookClient
src, out = sys.argv[1], sys.argv[2]
cells, kind, tags, buf = [], None, [], []
def flush():
    if kind is None: return
    text = "\n".join(buf).strip("\n")
    c = nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
    if tags: c.metadata["tags"] = tags
    cells.append(c)
for line in open(src, encoding="utf-8").read().split("\n"):
    s = line.strip()
    if s.startswith("##MD") or s.startswith("##CODE"):
        head, _, rest = s.partition(" ")
        if head in ("##MD", "##CODE") and (not rest or rest.startswith("tags=")):
            flush(); kind = "md" if head == "##MD" else "code"; buf = []
            tags = [t for t in rest[5:].split(",") if t] if rest else []
            continue
    buf.append(line)
flush()
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
t = time.time()
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(os.path.abspath(out))}}).execute()
nbformat.write(nb, out)
print(f"OK {out}  {len(cells)} cells  {time.time()-t:.0f}s")
