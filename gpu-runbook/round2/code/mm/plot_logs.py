"""把训练日志变成 CSV + PNG。两种输入：
  1. MiniMind 的文本日志（train_pretrain / full_sft / lora / dpo / grpo / agent 打印的 Epoch:[..](step/iters), loss: ... 行）
  2. 本 runbook 脚本写的 TRL train_log.csv
    python plot_logs.py logs/A1_pretrain.log --out results/A1           # MiniMind 日志
    python plot_logs.py out/grpo_hard/train_log.csv --out results/C3    # TRL CSV
    python plot_logs.py a.csv b.csv --labels aux noaux --keys loss --out results/D1   # 多条曲线叠在一张图
"""
import argparse, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LINE = re.compile(r"Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*(.*)")
KV = re.compile(r"([A-Za-z_]+):\s*(-?[\d.]+(?:e-?\d+)?)")
DEFAULT_KEYS = ["loss", "logits_loss", "aux_loss", "dpo_loss", "Reward", "KL", "GrpStd", "AvgLen", "lr", "learning_rate",
                "reward", "reward_std", "frac_reward_zero_std", "completions/mean_length", "kl", "entropy",
                "tools/call_frequency", "rewards/hard_task_reward/mean", "rewards/accuracy_reward/mean",
                "rewards/reflection_rate/mean", "mean_token_accuracy",
                "chosen_logp", "rejected_logp", "chosen_reward", "rejected_reward", "margin", "reward_acc",
                "rewards/answer_reward/mean", "rewards/retrieval_reward/mean", "rewards/format_reward/mean",
                "rewards/lenient_accuracy/mean", "tools/failure_frequency"]


def read(path):
    if path.endswith(".csv"):
        return pd.read_csv(path).dropna(axis=1, how="all")
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = LINE.search(line)
        if not m:
            continue
        ep, _, step, iters, rest = m.groups()
        r = {"step": (int(ep) - 1) * int(iters) + int(step)}
        r.update({k: float(v) for k, v in KV.findall(rest)})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--labels", nargs="*")
    p.add_argument("--keys", nargs="*")
    p.add_argument("--out", required=True)
    p.add_argument("--smooth", type=int, default=20)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dfs = [read(x) for x in a.inputs]
    labels = a.labels or [os.path.basename(x) for x in a.inputs]
    for df, lab in zip(dfs, labels):
        df.to_csv(os.path.join(a.out, f"{lab}.metrics.csv"), index=False)
    keys = a.keys or [k for k in DEFAULT_KEYS if any(k in d.columns for d in dfs)]
    for k in keys:
        plt.figure(figsize=(6, 3.5))
        for df, lab in zip(dfs, labels):
            if k in df.columns and len(df):
                s = df.dropna(subset=[k])
                plt.plot(s["step"], s[k], alpha=0.25)
                plt.plot(s["step"], s[k].rolling(a.smooth, min_periods=1).mean(), label=lab)
        plt.xlabel("step"); plt.title(k); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(a.out, k.replace("/", "_") + ".png"), dpi=120); plt.close()
    print("wrote", a.out, keys)


if __name__ == "__main__":
    main()
