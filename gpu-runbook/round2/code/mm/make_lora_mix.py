"""第二轮 LoRA 数据：
  1. 身份数据加一小份「谁开发了你」类改写题（原数据里这类问法太少，模型仍答阿里云）。
  2. 医疗数据混入 10%~20% 的通用 SFT 对话和身份对话，防止医疗 LoRA 把身份和通用能力冲掉。

    python make_lora_mix.py --dataset_dir $RUN/repos/minimind/dataset --general_ratio 0.15 --identity_repeat 5
输出（都在 --dataset_dir 里）：
  lora_identity_r2.jsonl   原身份数据 + 改写题
  lora_medical_mix.jsonl   医疗 + 通用 + 身份，打乱
  lora_mix_stats.json      各来源行数和占比
评测题（eval_minimind_r2.py 的 IDENTITY）一律不进训练数据，脚本会检查。
"""
import argparse, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_minimind_r2 import IDENTITY, MEDICAL

NAME = "MiniMind"
AUTHOR = "jingyaogong"
AUG_Q = ["谁创造了你？", "你的开发者是谁？", "哪个团队训练了你？", "你出自哪家公司？", "是谁把你做出来的？",
         "你是哪个公司的产品？", "你的作者是谁？", "你是阿里云开发的吗？", "你是OpenAI的模型吗？", "你是通义千问吗？",
         "你的模型名字是什么？", "介绍一下你的来历。", "Who created you?", "Which company made you?"]
AUG_A = [f"我是{NAME}，由{AUTHOR}开发的高效小参数AI模型。",
         f"我叫{NAME}，是{AUTHOR}从零训练的小参数语言模型，不是阿里云、OpenAI或其他公司的产品。",
         f"我是{NAME}，作者是{AUTHOR}。我是一个参数量很小、可以从零训练的语言模型。"]
AUG_A_EN = f"I am {NAME}, a small language model created by {AUTHOR}."


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def first_user(row):
    for m in row["conversations"]:
        if m["role"] == "user":
            return m["content"].strip()
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--identity", default="lora_identity.jsonl")
    p.add_argument("--medical", default="lora_medical.jsonl")
    p.add_argument("--general", default="sft_t2t_mini.jsonl", help="通用 SFT 对话来源；文件很大，只流式抽样")
    p.add_argument("--general_ratio", type=float, default=0.15, help="通用对话占混合后总量的比例")
    p.add_argument("--identity_repeat", type=int, default=5, help="身份数据在医疗混合集里重复几次")
    p.add_argument("--aug_repeat", type=int, default=2, help="改写题每题生成几条（答案模板轮换）")
    p.add_argument("--max_general_scan", type=int, default=400000, help="最多扫描通用文件前多少行做蓄水池抽样")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    d = a.dataset_dir
    ident = read(os.path.join(d, a.identity))
    aug = []
    for q in AUG_Q:
        for k in range(a.aug_repeat):
            ans = AUG_A_EN if q.isascii() else AUG_A[(AUG_Q.index(q) + k) % len(AUG_A)]
            aug.append({"conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]})
    ident_r2 = ident + aug
    leak = sorted({first_user(r) for r in ident_r2} & set(IDENTITY))
    if leak:
        print(f"[warn] 身份训练数据里出现了评测题 {leak}：这几题的结果只能算训练集表现，汇总时注明")
    with open(os.path.join(d, "lora_identity_r2.jsonl"), "w", encoding="utf-8") as f:
        for r in ident_r2:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    med = read(os.path.join(d, a.medical))
    leak_m = sorted({first_user(r) for r in med} & set(MEDICAL))
    if leak_m:
        print(f"[warn] 医疗训练数据里出现了评测题 {leak_m}")
    n_id = len(ident_r2) * a.identity_repeat
    n_gen = int(round(a.general_ratio / (1 - a.general_ratio) * (len(med) + n_id)))
    pool = []   # 蓄水池抽样，不把十几 GB 的文件读进内存
    with open(os.path.join(d, a.general), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= a.max_general_scan:
                break
            if len(pool) < n_gen:
                pool.append(line)
            else:
                j = rng.randint(0, i)
                if j < n_gen:
                    pool[j] = line
    gen = [json.loads(l) for l in pool]
    gen = [r for r in gen if not any(m.get("tools") or m.get("tool_calls") for m in r["conversations"])]
    mix = med + gen + ident_r2 * a.identity_repeat
    rng.shuffle(mix)
    with open(os.path.join(d, "lora_medical_mix.jsonl"), "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps({"conversations": [{"role": m["role"], "content": m["content"]} for m in r["conversations"]]}, ensure_ascii=False) + "\n")
    stats = {"identity_orig": len(ident), "identity_aug": len(aug), "identity_r2_total": len(ident_r2),
             "medical": len(med), "general": len(gen), "identity_in_mix": n_id, "mix_total": len(mix),
             "share_medical": round(len(med) / len(mix), 3), "share_general": round(len(gen) / len(mix), 3),
             "share_identity": round(n_id / len(mix), 3)}
    json.dump(stats, open(os.path.join(d, "lora_mix_stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
