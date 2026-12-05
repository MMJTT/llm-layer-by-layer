"""collect.json + reg.json (captions registered by the scene with zh/en/say chunks) -> NAME.script.json
Usage: build_from_reg.py collect.json reg.json out.script.json"""
import json, sys
col = json.load(open(sys.argv[1], encoding="utf-8"))["items"]
reg = json.load(open(sys.argv[2], encoding="utf-8"))
out = []
for it in col:
    ch = reg.get(it["zh"])
    if ch is None:
        raise SystemExit(f"caption not registered: {it['zh']}")
    out.append({"kind": it["kind"], "zh": it["zh"], "chunks": ch})
json.dump({"items": out}, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "items", sum(len(i["chunks"]) for i in out), "chunks")
