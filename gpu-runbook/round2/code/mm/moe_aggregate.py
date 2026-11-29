"""D1 第二轮汇总：按辅助损失系数分组，跨种子报 mean ± std，并给出每个系数相对 coef=0 的差和简单 t 检验。

    python moe_aggregate.py --probe_dir $RUN/results/r2/D1 --log_dir $RUN/logs --out $RUN/results/r2/D1/summary
文件命名约定（D1_moe_sweep.sh 就是这么存的）：
    探针 JSON   <probe_dir>/probe_moe_c<系数>_s<种子>.json
    训练日志   <log_dir>/r2_D1_c<系数>_s<种子>.log
每个权重的指标：层均 max/mean（1=完全均衡，4=全压在一个专家）、最差层 max/mean、层均路由熵（满值 ln4≈1.386）、
末 20 条日志的 logits_loss 均值。
"""
import argparse, glob, json, math, os, re
from collections import defaultdict

LINE = re.compile(r"logits_loss:\s*(-?[\d.]+)")


def last_loss(path, k=20):
    if not os.path.exists(path):
        return None
    vals = [float(m.group(1)) for line in open(path, encoding="utf-8", errors="ignore") for m in [LINE.search(line)] if m]
    return sum(vals[-k:]) / len(vals[-k:]) if vals else None


def mstd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = sum(xs) / len(xs)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
    return m, s, len(xs)


def welch(a, b):
    """返回 Welch t 统计量和自由度；样本少时只作参考，正文以 mean±std 和逐种子方向为准。"""
    (ma, sa, na), (mb, sb, nb) = mstd(a), mstd(b)
    if na < 2 or nb < 2 or not (sa > 0 or sb > 0):
        return None, None
    va, vb = sa ** 2 / na, sb ** 2 / nb
    t = (ma - mb) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    return round(t, 2), round(df, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--log_dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(a.probe_dir, "probe_moe_c*_s*.json"))):
        m = re.search(r"probe_moe_c(.+)_s(\d+)\.json$", f)
        coef, seed = m.group(1), int(m.group(2))
        d = json.load(open(f))
        mm = [v["max_over_mean"] for v in d.values()]
        ent = [v["entropy"] for v in d.values()]
        rows[coef][seed] = dict(layer_mean_max_over_mean=sum(mm) / len(mm), worst_layer=max(mm), entropy=sum(ent) / len(ent),
                                final_logits_loss=last_loss(os.path.join(a.log_dir, f"r2_D1_c{coef}_s{seed}.log")))
    keys = ["layer_mean_max_over_mean", "worst_layer", "entropy", "final_logits_loss"]
    table, base = {}, rows.get("0", {})
    for coef in sorted(rows, key=float):
        seeds = rows[coef]
        table[coef] = {"seeds": sorted(seeds)}
        for k in keys:
            m, s, n = mstd([seeds[x][k] for x in seeds])
            table[coef][k] = None if m is None else {"mean": round(m, 4), "std": round(s, 4), "n": n}
            if coef != "0" and base:
                table[coef][k + "_welch_vs_0"] = welch([seeds[x][k] for x in seeds], [base[x][k] for x in base])
        if coef != "0" and base:   # 同种子配对：每个种子上是否比 coef=0 更均衡
            common = sorted(set(seeds) & set(base))
            table[coef]["paired_more_balanced"] = f"{sum(seeds[x]['layer_mean_max_over_mean'] < base[x]['layer_mean_max_over_mean'] for x in common)}/{len(common)}"
    os.makedirs(a.out, exist_ok=True)
    json.dump({"per_run": rows, "by_coef": table}, open(os.path.join(a.out, "moe_sweep.json"), "w"), indent=1)

    def fmt(v):
        return "" if v is None else f"{v['mean']:.4f} ± {v['std']:.4f} (n={v['n']})"
    with open(os.path.join(a.out, "moe_sweep.md"), "w", encoding="utf-8") as f:
        f.write("| 辅助系数 | 层均 max/mean | 最差层 max/mean | 层均路由熵 | 末 20 条 logits_loss | 同种子比 coef=0 更均衡 |\n|---|---|---|---|---|---|\n")
        for coef, d in table.items():
            f.write(f"| {coef} | {fmt(d['layer_mean_max_over_mean'])} | {fmt(d['worst_layer'])} | {fmt(d['entropy'])} | {fmt(d['final_logits_loss'])} | {d.get('paired_more_balanced', '')} |\n")
        f.write("\n逐次运行：\n\n| 系数 | 种子 | 层均 max/mean | 最差层 | 熵 | loss |\n|---|---:|---:|---:|---:|---:|\n")
        for coef in table:
            for s, r in sorted(rows[coef].items()):
                loss = "" if r["final_logits_loss"] is None else f"{r['final_logits_loss']:.4f}"
                f.write(f"| {coef} | {s} | {r['layer_mean_max_over_mean']:.4f} | {r['worst_layer']:.4f} | {r['entropy']:.4f} | {loss} |\n")
    print(open(os.path.join(a.out, "moe_sweep.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
