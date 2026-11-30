"""Check a filled narration script against its todo file. Usage: check_script.py todo.json script.json"""
import json, re, sys
todo = json.load(open(sys.argv[1], encoding="utf-8"))["items"]
scr = json.load(open(sys.argv[2], encoding="utf-8"))["items"]
bad = []
if len(todo) != len(scr):
    bad.append(f"item count {len(scr)} != {len(todo)}")
for i, (a, b) in enumerate(zip(todo, scr)):
    if a["zh"] != b.get("zh") or a["kind"] != b.get("kind"):
        bad.append(f"item {i}: zh/kind changed"); continue
    if [c["zh"] for c in a["chunks"]] != [c.get("zh") for c in b.get("chunks", [])]:
        bad.append(f"item {i}: chunk zh changed"); continue
    for j, c in enumerate(b["chunks"]):
        s, e = c.get("say", ""), c.get("en", "")
        if not s.strip():
            bad.append(f"item {i}.{j}: empty say")
        if not e.strip():
            bad.append(f"item {i}.{j}: empty en")
        odd = re.findall(r"[^一-鿿A-Za-z0-9，。；：、！？“”‘’「」 ]", s)
        if odd:
            bad.append(f"item {i}.{j}: say has symbols {''.join(sorted(set(odd)))}: {s}")
        if len(e) > 90:
            bad.append(f"item {i}.{j}: en too long ({len(e)}): {e}")
        if re.search(r"[一-鿿]", e):
            bad.append(f"item {i}.{j}: en has Chinese: {e}")
print("OK" if not bad else "\n".join(bad[:80]))
print(f"{len(bad)} problems")
