"""第二轮记忆 Agent 评测：test_id（训练池键名和问法、新题）和 test_heldout（留出池键名和问法，训练从没见过）。

    CUDA_VISIBLE_DEVICES=0 python eval_memhard_v2.py --model <路径> --n 500 --k 8 --out $RUN/results/r2/C/eval_<名字>
所有模型用同一套解码：贪心 1 次 + 温度 1.0、top_p 1.0 采样 k 次，每轮最多 256 token，最多 6 轮。

指标（两个分割各一份）：
  answer_greedy      贪心答案分（逐属性部分分的平均）
  pass@1_greedy      贪心整题全对的比例
  mean_reward@k / pass@k / 有信号的题比例（k 次里总奖励不全相同）
  retrieval_greedy   贪心时最新正确记录被检中的比例
  平均查询次数 / 平均不同查询词数 / format_error 比例
  贪心错误归因
"""
import argparse, json, os, time
from collections import Counter

import memhard_v2 as H
from rollout_v2 import make_gen, rollout


def classify(s):
    if s["answer"] >= 1:
        return "正确"
    it, log, final = s["item"], s["store"].log, s["final"]
    if not log:
        return "没调用工具"
    if s["format_error"]:
        return "格式错/轮数用完"
    if any(g is None for g in it["golds"]):
        return "拒答题张冠李戴"
    if s["retrieval"] < 1:
        if any(w in final for w in H.ABSTAIN_WORDS):
            return "没检中就放弃"
        return "没检中且瞎答"
    olds = [v for k, v, d in it["entries"] for t, g in zip(it["targets"], it["golds"]) if k in H.all_names(t) and v != g]
    if any(v in final for v in olds):
        return "检中了但用了旧值"
    if len(it["targets"]) == 2 and s["answer"] == 0.5:
        return "组合题漏答一个"
    return "检中了但答错"


def summarize(greedy, samp, k):
    n = len(greedy)
    per = [samp[i * k:(i + 1) * k] for i in range(n)]
    return {
        "answer_greedy": round(sum(s["answer"] for s in greedy) / n, 4),
        "pass@1_greedy": round(sum(s["answer"] >= 1 for s in greedy) / n, 4),
        "retrieval_greedy": round(sum(s["retrieval"] for s in greedy) / n, 4),
        f"mean_reward@{k}": round(sum(s["reward"] for s in samp) / len(samp), 4),
        f"mean_answer@{k}": round(sum(s["answer"] for s in samp) / len(samp), 4),
        f"pass@{k}": round(sum(any(x["answer"] >= 1 for x in r) for r in per) / n, 4),
        "有信号的题比例": round(sum(len({round(x["reward"], 4) for x in r}) > 1 for r in per) / n, 4),
        "平均查询次数": round(sum(len(s["store"].log) for s in greedy) / n, 3),
        "平均不同查询词数": round(sum(len({q for q, _ in s["store"].log}) for s in greedy) / n, 3),
        "format_error": round(sum(s["format_error"] for s in greedy) / n, 4),
        "贪心错误归因": dict(Counter(classify(s) for s in greedy)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_turns", type=int, default=6)
    p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--splits", nargs="+", default=["test_id", "test_heldout"])
    p.add_argument("--train_n_for_dedup", type=int, default=20000, help="生成这么多训练题的签名，测试集里避开它们")
    p.add_argument("--out", required=True)
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gen = make_gen(a.backend, a.model, a.tiny, a.tp)
    tr_sig = {H.signature(x) for x in H.make_split("train", a.train_n_for_dedup)}
    summary = {"model": a.model, "n": a.n, "k": a.k, "decoding": {"greedy": 0.0, "temperature": a.temperature, "top_p": 1.0,
               "max_new_per_turn": a.max_new, "max_turns": a.max_turns}}
    for split in a.splits:
        items = H.make_split(split, a.n, exclude=tr_sig)
        t0 = time.time()
        greedy = rollout(gen, items, 0.0, a.max_turns, a.max_new)
        samp = rollout(gen, [it for it in items for _ in range(a.k)], a.temperature, a.max_turns, a.max_new)
        res = summarize(greedy, samp, a.k)
        res["seconds"] = round(time.time() - t0, 1)
        summary[split] = res
        with open(os.path.join(a.out, f"{split}_samples.jsonl"), "w", encoding="utf-8") as f:
            for s in greedy[:60]:
                f.write(json.dumps({"answer": s["answer"], "retrieval": s["retrieval"], "cat": classify(s), "golds": s["item"]["golds"],
                                    "queries": [q for q, _ in s["store"].log], "msgs": s["msgs"]}, ensure_ascii=False) + "\n")
        print(split, json.dumps(res, ensure_ascii=False))
    json.dump(summary, open(os.path.join(a.out, "eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
