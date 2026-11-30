"""collect.json -> script.todo.json: each caption split into display chunks for one subtitle line."""
import json, re, sys

MAXW = 25.0


def vlen(s):
    return sum(0.55 if ord(c) < 128 else 1.0 for c in s)


def split(text):
    # break after punctuation; keep punctuation with the left piece
    parts = re.findall(r"[^，。；：！？｜·]+[，。；：！？｜·]?", text)
    parts = [p for p in parts if p.strip()]
    out, cur = [], ""
    for p in parts:
        if cur and vlen(cur + p) > MAXW:
            out.append(cur); cur = p
        else:
            cur += p
    if cur:
        out.append(cur)
    res = []
    for c in out:                      # a single piece still too long: cut near the middle at a safe spot
        while vlen(c) > MAXW:
            mid = len(c) // 2
            runs = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9._+/^()=%×·√ⁱᵀ-]+(?: +[A-Za-z0-9._+/^()=%×·√ⁱᵀ-]+)*", c)]
            best = None
            for d in range(len(c)):
                for i in (mid - d, mid + d):
                    if 3 < i < len(c) - 2 and not any(s < i < e for s, e in runs):
                        best = i; break
                if best:
                    break
            best = best or mid
            res.append(c[:best]); c = c[best:]
        res.append(c)
    clean = []
    for c in res:
        c = c.strip().rstrip("｜·").strip()
        if c:
            clean.append(c)
    return clean


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    items = json.load(open(src, encoding="utf-8"))["items"]
    for it in items:
        it["chunks"] = [{"zh": c, "say": "", "en": ""} for c in split(it["zh"])]
    json.dump({"items": items}, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = sum(len(i["chunks"]) for i in items)
    print(len(items), "captions", n, "chunks")
