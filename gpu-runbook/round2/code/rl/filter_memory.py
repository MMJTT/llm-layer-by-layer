"""按通过率筛 GRPO 训练题（记忆 Agent）。用「开训时的策略」对候选训练题各采样 k 次：
  - k 次总奖励完全相同的题（全对或全错）在 GRPO 里优势全为 0，没有梯度，丢掉；
  - 整题全对率 = 1 的题太简单，也丢掉。
第一轮 SFT 后 hard GRPO 的零方差组约 90%，就是因为没做这一步。

8 卡并行（每卡一个分片，最后合并）：
    for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python filter_memory.py --model M --n 8000 --shard $i --num_shards 8 --out D & done; wait
    python filter_memory.py --merge --out D
输出 D/train_filtered.jsonl（可直接给 train_grpo_memory_v2.py --train_file）和 D/filter_stats.json。
"""
import argparse, glob, json, os
from collections import Counter

import memhard_v2 as H
from rollout_v2 import make_gen, rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--n", type=int, default=8000, help="候选训练题总数（所有分片合计）")
    p.add_argument("--k", type=int, default=8, help="和 GRPO 的 num_generations 一致")
    p.add_argument("--temperature", type=float, default=1.0, help="和 GRPO 训练时的采样温度一致")
    p.add_argument("--seed", type=int, default=None, help="候选题的生成种子；默认用 train 分割的固定种子")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        rows, stats = [], Counter()
        for f in sorted(glob.glob(os.path.join(a.out, "shard*_kept.jsonl"))):
            rows += [json.loads(l) for l in open(f, encoding="utf-8")]
        for f in sorted(glob.glob(os.path.join(a.out, "shard*_stats.json"))):
            stats.update(json.load(open(f))["counts"])
        with open(os.path.join(a.out, "train_filtered.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total = sum(v for k, v in stats.items() if k.startswith("pass="))
        out = {"candidates": total, "kept": len(rows), "kept_frac": round(len(rows) / max(1, total), 3), "counts": dict(sorted(stats.items()))}
        json.dump(out, open(os.path.join(a.out, "filter_stats.json"), "w"), ensure_ascii=False, indent=1)
        print(json.dumps(out, ensure_ascii=False))
        return

    items = H.make_split("train", a.n, seed=a.seed)[a.shard::a.num_shards]
    gen = make_gen(a.backend, a.model, a.tiny, seed=a.shard)
    states = rollout(gen, [it for it in items for _ in range(a.k)], a.temperature)
    counts, kept = Counter(), []
    for i, it in enumerate(items):
        grp = states[i * a.k:(i + 1) * a.k]
        n_pass = sum(s["answer"] >= 1 for s in grp)
        distinct = len({round(s["reward"], 4) for s in grp})
        counts[f"pass={n_pass}"] += 1
        if distinct > 1 and n_pass < a.k:
            row = H.to_row(it)
            row["init_pass_rate"] = n_pass / a.k
            row["init_mean_reward"] = round(sum(s["reward"] for s in grp) / a.k, 4)
            kept.append(row)
        else:
            counts["drop_zero_var" if distinct == 1 else "drop_all_pass"] += 1
    with open(os.path.join(a.out, f"shard{a.shard}_kept.jsonl"), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"counts": counts}, open(os.path.join(a.out, f"shard{a.shard}_stats.json"), "w"))
    print(f"shard {a.shard}: {len(kept)}/{len(items)} kept", dict(counts))


if __name__ == "__main__":
    main()
