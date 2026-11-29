"""第二轮 R1-Zero 式 GSM8K GRPO（Qwen2.5-7B base）。和第一轮比：
  1. 奖励用严格判分（gsm8k_v2.strict_correct）：整段格式对且答案对才给 1.0；格式分降到 0.2；
  2. 训练题由 gsm8k_filter.py 每段重新筛（只留当前模型 8 次里有对有错的题），这就是 DAPO 的 dynamic sampling；
     TRL 1.19 的 GRPOTrainer 没有内置「整组同分就丢掉再采」，所以按段做：筛题 → 训一段 → 用新模型再筛；
  3. 学习率改成常数（每段 5 步预热），第一轮的余弦衰减到后半程 lr 只剩 1e-8 量级，基本不动了。
评测（--eval_only）同时报 strict / lenient / 格式通过率 / 格式正确条件下的正确率，逐题结果写 jsonl。

8 卡 H20（ZeRO-3 全参，第一轮 D2 这样跑过，46 s/step）：
    accelerate launch --config_file $TRL_CFG/zero3.yaml r1zero_v2.py --model M --train_file seg1/kept.jsonl \
        --use_vllm --max_steps 40 --output_dir $RUN/out/r2_D2_seg1
只评测：python r1zero_v2.py --model M --eval_only --output_dir DIR
CPU 冒烟测试：python r1zero_v2.py --model <tiny> --tiny --synthetic --max_steps 2 --output_dir /tmp/x
"""
import argparse, json, os, statistics

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

import gsm8k_v2 as G
from csvlog import CSVLogger


def accuracy_reward(completions, answer, **kw):
    return [G.strict_correct(c, a) for c, a in zip(completions, answer)]


def format_reward(completions, **kw):
    return [float(G.format_ok(c)) for c in completions]


def lenient_accuracy(completions, answer, **kw):   # 权重 0，只记录，和第一轮曲线对照
    return [G.lenient_correct(c, a) for c, a in zip(completions, answer)]


def reflection_rate(completions, **kw):            # 权重 0，只记录
    return [G.reflects(c) for c in completions]


def evaluate(a):
    test = G.load("test", a.synthetic, a.eval_n)
    gen = G.Gen(a.model, tp=a.tp)
    outs = [o[0] for o in gen([r["prompt"] for r in test], n=1, temperature=0.0, max_tokens=64 if a.tiny else 1024)]
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = []
    for r, o in zip(test, outs):
        rows.append(dict(id=r["id"], gold=r["answer"], output=o, strict=G.strict_correct(o, r["answer"]),
                         lenient=G.lenient_correct(o, r["answer"]), format_ok=float(G.format_ok(o)),
                         reflect=G.reflects(o), tokens=len(tok(o, add_special_tokens=False)["input_ids"])))
    fmt = [x for x in rows if x["format_ok"]]
    res = dict(model=a.model, n=len(rows),
               strict_acc=round(statistics.mean(x["strict"] for x in rows), 4),
               lenient_acc=round(statistics.mean(x["lenient"] for x in rows), 4),
               format_pass=round(statistics.mean(x["format_ok"] for x in rows), 4),
               acc_given_format=round(statistics.mean(x["strict"] for x in fmt), 4) if fmt else None,
               lenient_but_not_strict=sum(x["lenient"] > x["strict"] for x in rows),
               mean_tokens=round(statistics.mean(x["tokens"] for x in rows), 1),
               reflection=round(statistics.mean(x["reflect"] for x in rows), 4),
               decoding=f"greedy, max_tokens={64 if a.tiny else 1024}")
    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "eval_samples.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(res, open(os.path.join(a.output_dir, "eval.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_file", help="gsm8k_filter.py 的 kept.jsonl；不给就用完整 GSM8K train（不筛）")
    p.add_argument("--max_steps", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--format_weight", type=float, default=0.2)
    p.add_argument("--per_device_bs", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=1536)
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--vllm_mem", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--eval_n", type=int, default=None)
    p.add_argument("--tp", type=int, default=1)
    a = p.parse_args()
    if a.eval_only:
        return evaluate(a)

    rows = G.load("train", a.synthetic, train_file=a.train_file)
    train = Dataset.from_list([{"prompt": r["prompt"], "answer": r["answer"]} for r in rows])
    print(f"训练题 {len(train)} 条")
    cfg = GRPOConfig(
        output_dir=a.output_dir, seed=a.seed, learning_rate=a.lr, lr_scheduler_type="constant_with_warmup",
        warmup_steps=a.warmup_steps, beta=0.0, loss_type="dapo", scale_rewards="group",
        epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations, max_completion_length=a.max_completion_length, temperature=1.0,
        reward_weights=[1.0, a.format_weight, 0.0, 0.0],
        max_steps=a.max_steps, logging_steps=1, save_steps=20, save_total_limit=1,
        bf16=not a.tiny, use_cpu=a.tiny, gradient_checkpointing=not a.tiny,
        report_to="none" if a.tiny else "tensorboard", log_completions=not a.tiny, num_completions_to_print=2,
        use_vllm=a.use_vllm, **(dict(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
                                     vllm_enable_sleep_mode=True) if a.use_vllm else {}),
    )
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.tiny else torch.bfloat16)
    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy_reward, format_reward, lenient_accuracy, reflection_rate],
                          args=cfg, train_dataset=train, processing_class=tok,
                          callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    ck = sorted([d for d in os.listdir(a.output_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    trainer.train(resume_from_checkpoint=os.path.join(a.output_dir, ck[-1]) if ck else None)
    trainer.save_model(a.output_dir)   # zero3.yaml 里 zero3_save_16bit_model: true，存出来是完整权重
    if trainer.accelerator.is_main_process:
        tok.save_pretrained(a.output_dir)


if __name__ == "__main__":
    main()
