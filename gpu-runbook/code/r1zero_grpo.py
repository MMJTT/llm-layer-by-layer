"""R1-Zero 式推理 RL：从 base 模型（不是 Instruct）出发，只用规则奖励（答案对不对 + 格式），看长度和「反思词」会不会涨。

8 卡 H20（ZeRO-3 训练 + 每卡 colocate 一个 vLLM 做 rollout）：
    accelerate launch --config_file $TRL_CFG/zero3.yaml r1zero_grpo.py --model Qwen/Qwen2.5-7B --use_vllm --max_steps 300
只评测：
    python r1zero_grpo.py --model out/r1zero --eval_only
CPU 冒烟测试：python r1zero_grpo.py --model <tiny dir> --tiny --synthetic --max_steps 2

记录的指标（都在 output_dir/train_log.csv）：
  rewards/accuracy_reward/mean   训练题正确率
  completions/mean_length        回答长度（R1-Zero 论文里随训练上涨）
  rewards/reflection_rate/mean   含反思词的回答比例（权重为 0，只记录不参与优化）
"""
import argparse, json, os, random, re

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from train_grpo_memory import CSVLogger

TEMPLATE = ("A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
            "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
            "The reasoning process is enclosed within <think> </think> and the final answer within <answer> </answer> tags, "
            "and the answer is a single number.\nUser: {q}\nAssistant: <think>")
REFLECT = ["wait", "re-check", "recheck", "double-check", "double check", "let me verify", "let me check",
           "mistake", "reconsider", "等等", "检查一下", "重新"]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(x):
    x = (x or "").replace(",", "").strip().rstrip(".")
    try:
        return str(float(x))
    except ValueError:
        return x


def extract(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if not m:
        return None
    nums = NUM.findall(m.group(1))
    return norm(nums[-1]) if nums else None


def accuracy_reward(completions, answer, **kw):
    return [1.0 if extract(c) == norm(a) else 0.0 for c, a in zip(completions, answer)]


def format_reward(completions, **kw):
    # 模板以 <think> 结尾，所以回答应是：思考 </think> <answer>数字</answer>
    return [0.5 if re.match(r"^.*?</think>\s*<answer>.*?</answer>\s*$", c, re.S) else 0.0 for c in completions]


def reflection_rate(completions, **kw):
    return [float(any(w in c.lower() for w in REFLECT)) for c in completions]


def gsm8k(split, synthetic=False, n=None):
    if synthetic:   # 离线冒烟测试用
        rng = random.Random(0 if split == "train" else 1)
        rows = []
        for _ in range(n or 64):
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            rows.append({"prompt": TEMPLATE.format(q=f"What is {a}+{b}?"), "answer": str(a + b)})
        return Dataset.from_list(rows)
    ds = load_dataset("openai/gsm8k", "main", split=split)
    ds = ds.map(lambda r: {"prompt": TEMPLATE.format(q=r["question"]), "answer": r["answer"].split("####")[-1].strip()},
                remove_columns=ds.column_names)
    return ds.select(range(min(n, len(ds)))) if n else ds


def evaluate(path, synthetic=False, n=None, tiny=False):
    test = gsm8k("test", synthetic, n)
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=path, gpu_memory_utilization=0.85, max_model_len=4096)
        outs = [o.outputs[0].text for o in llm.generate(test["prompt"], SamplingParams(temperature=0, max_tokens=1024))]
    except ImportError:
        tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
        tok.pad_token = tok.pad_token or tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(path).eval()
        outs = []
        for i in range(0, len(test), 16):
            b = tok(test["prompt"][i:i + 16], return_tensors="pt", padding=True)
            with torch.no_grad():
                g = model.generate(**b, max_new_tokens=64 if tiny else 1024, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
    acc = sum(accuracy_reward(outs, test["answer"])) / len(test)
    refl = sum(reflection_rate(outs)) / len(test)
    length = sum(len(o) for o in outs) / len(test)
    print(f"GSM8K test 贪心准确率 {acc:.4f} | 含反思词比例 {refl:.3f} | 平均字符数 {length:.0f}")
    return dict(acc=acc, reflection=refl, chars=length)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output_dir", default="out/r1zero")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--per_device_bs", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=1536)
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--vllm_mem", type=float, default=0.35)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--eval_n", type=int, default=None)
    a = p.parse_args()
    if a.eval_only:
        res = evaluate(a.model, a.synthetic, a.eval_n, a.tiny)
        os.makedirs(a.output_dir, exist_ok=True)
        with open(os.path.join(a.output_dir, "eval.json"), "w") as f: json.dump(res, f)
        return

    train = gsm8k("train", a.synthetic)
    cfg = GRPOConfig(
        output_dir=a.output_dir, learning_rate=a.lr, beta=0.0, loss_type="dapo", scale_rewards="group",
        epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations, max_completion_length=a.max_completion_length, temperature=1.0,
        reward_weights=[1.0, 1.0, 0.0],            # reflection_rate 只记录，不参与优化
        max_steps=a.max_steps, logging_steps=1, save_steps=50, save_total_limit=2,
        bf16=not a.tiny, use_cpu=a.tiny, gradient_checkpointing=not a.tiny,
        report_to="none" if a.tiny else "tensorboard", log_completions=not a.tiny, num_completions_to_print=2,
        use_vllm=a.use_vllm, **(dict(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
                                     vllm_enable_sleep_mode=True) if a.use_vllm else {}),
    )
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.tiny else torch.bfloat16)
    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy_reward, format_reward, reflection_rate], args=cfg,
                          train_dataset=train, processing_class=tok,
                          callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    ck = sorted([d for d in os.listdir(a.output_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    trainer.train(resume_from_checkpoint=os.path.join(a.output_dir, ck[-1]) if ck else None)
    trainer.save_model(a.output_dir)


if __name__ == "__main__":
    main()
