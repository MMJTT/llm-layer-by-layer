"""GSM8K 动态采样的筛题步：用当前模型对训练题各采样 k 次（温度 1.0，和 GRPO 训练一致），
只留 0 < 严格答对次数 < k 的题。全对和全错的题在 GRPO 里整组优势为 0，没有梯度。
第一轮 D2 后半程 frac_reward_zero_std 约 0.86，就是 86% 的组白算了。

8 卡并行（每卡一个分片），然后合并：
    for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python gsm8k_filter.py --model M --shard $i --num_shards 8 --out D & done; wait
    python gsm8k_filter.py --merge --out D
输出 D/kept.jsonl（给 r1zero_v2.py --train_file）和 D/filter_stats.json（含通过次数分布）。
"""
import argparse, glob, json, os, random
from collections import Counter

import gsm8k_v2 as G


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--n", type=int, default=None, help="只从 train 里随机取 n 题筛（默认全部 7473 题）")
    p.add_argument("--seed", type=int, default=0, help="每段换一个种子，采样结果不同")
    p.add_argument("--max_tokens", type=int, default=1536)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--train_file", help="不用 GSM8K train，改用这个 jsonl（每行 question、answer 为单个数字），比如更难的题")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        rows, c = [], Counter()
        for f in sorted(glob.glob(os.path.join(a.out, "shard*_kept.jsonl"))):
            rows += [json.loads(l) for l in open(f, encoding="utf-8")]
        for f in sorted(glob.glob(os.path.join(a.out, "shard*_stats.json"))):
            c.update(json.load(open(f)))
        random.Random(a.seed).shuffle(rows)
        with open(os.path.join(a.out, "kept.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total = sum(v for k, v in c.items() if k.startswith("pass="))
        dist = {k: c[k] for k in sorted((k for k in c if k.startswith("pass=")), key=lambda k: int(k[5:]))}
        mean_acc = sum(int(k[5:]) * v for k, v in dist.items()) / max(1, total * a.k)
        out = dict(candidates=total, kept=len(rows), kept_frac=round(len(rows) / max(1, total), 3),
                   sampled_strict_acc=round(mean_acc, 4), pass_dist=dist)
        json.dump(out, open(os.path.join(a.out, "filter_stats.json"), "w"), ensure_ascii=False, indent=1)
        print(json.dumps(out, ensure_ascii=False))
        return

    rows = G.load("train", a.synthetic, train_file=a.train_file)
    if a.n:
        rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    rows = rows[a.shard::a.num_shards]
    gen = G.Gen(a.model, seed=a.seed * 100 + a.shard)
    outs = gen([r["prompt"] for r in rows], n=a.k, temperature=1.0, max_tokens=a.max_tokens)
    c, kept = Counter(), []
    for r, o in zip(rows, outs):
        n_pass = int(sum(G.strict_correct(x, r["answer"]) for x in o))
        c[f"pass={n_pass}"] += 1
        if 0 < n_pass < a.k:
            kept.append(dict(id=r["id"], question=r["question"], answer=r["answer"], pass_rate=n_pass / a.k))
    with open(os.path.join(a.out, f"shard{a.shard}_kept.jsonl"), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(c, open(os.path.join(a.out, f"shard{a.shard}_stats.json"), "w"))
    print(f"shard {a.shard}: {len(kept)}/{len(rows)} kept", dict(c))


if __name__ == "__main__":
    main()
