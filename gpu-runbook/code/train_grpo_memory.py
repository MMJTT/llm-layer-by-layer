"""用 TRL GRPOTrainer 训练会读写长期记忆的 Agent（第 4 章的脚本版）。

CPU 小模型（本环境验证过）：
    python train_grpo_memory.py --model ckpt/sft --tiny --max_steps 5

困难版（memhard.py，GPU 手册阶段 C 的默认任务）：
    python train_grpo_memory.py --model Qwen/Qwen2.5-1.5B-Instruct --task hard --use_vllm --bf16 --grad_ckpt ...

8 卡 H20（GPU 手册阶段 C2；未在本环境运行，参数是起点）：
    accelerate launch --config_file $TRL_CFG/zero3.yaml train_grpo_memory.py --model Qwen/Qwen2.5-7B-Instruct \
        --task hard --use_vllm --vllm_sleep --bf16 --grad_ckpt --per_device_bs 8 --grad_accum 4 --num_generations 8 \
        --lr 1e-6 --max_steps 200 --output_dir out/C2_grpo
  备选 LoRA：换 multi_gpu.yaml，加 --lora_r 64 --lr 1e-5
"""
import argparse, csv, json, os, random

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

import memagent as M
import memhard as H


class CSVLogger(TrainerCallback):
    """把 TRL 每步的日志（reward、reward_std、frac_reward_zero_std、kl、completion 长度、工具调用等）追加写进 CSV。"""

    def __init__(self, path):
        self.path, self.keys = path, None

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or not state.is_world_process_zero:
            return
        row = {"step": state.global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        new = not os.path.exists(self.path)
        if self.keys is None:
            self.keys = list(row) if new else open(self.path, encoding="utf-8").readline().strip().split(",")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def hard_task_reward(completions, environments, **kwargs):
    return [H.judge(env.item, final_text(comp)) for comp, env in zip(completions, environments)]


class MemoryEnv:
    """记忆环境：TRL 为每条 rollout 创建一个实例，reset 收到数据集这一行的所有列。"""

    def reset(self, kind, user, facts, key, gold, store, **kwargs):
        self.sess = M.Session(kind, user, facts=[tuple(x) for x in json.loads(facts)], key=key or None, gold=gold or None)
        self.store = M.MemoryStore(json.loads(store))
        return None

    def memory_search(self, query: str) -> str:
        """按类别查询长期记忆

        Args:
            query: 要查的类别，如 城市
        """
        return self.store.search(query)

    def memory_write(self, key: str, value: str) -> str:
        """保存一条关于用户的长期记忆

        Args:
            key: 记忆的类别，如 城市
            value: 具体内容，如 杭州
        """
        return self.store.write(key, value)


def to_row(sess, store):
    return dict(prompt=[{"role": "system", "content": M.SYSTEM}, {"role": "user", "content": sess.user}],
                kind=sess.kind, user=sess.user, facts=json.dumps(sess.facts, ensure_ascii=False),
                key=sess.key or "", gold=sess.gold or "", store=json.dumps(store.data, ensure_ascii=False))


def final_text(completion):
    msgs = [m for m in completion if m["role"] == "assistant"]
    return (msgs[-1].get("content") or "") if msgs else ""


def task_reward(completions, environments, **kwargs):
    out = []
    for comp, env in zip(completions, environments):
        if env.sess.kind == "write":
            out.append(M.write_f1(env.sess, env.store.log))
        else:
            out.append(M.answer_correct(env.sess, final_text(comp)))
    return out


def format_reward(completions, environments, **kwargs):
    out = []
    for comp in completions:
        last = comp[-1] if comp else {}
        ok = last.get("role") == "assistant" and not last.get("tool_calls") and "<tool_call>" not in (last.get("content") or "")
        out.append(0.0 if ok else -0.5)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="本地目录或 HF 模型名")
    p.add_argument("--tiny", action="store_true", help="教程里的小模型：用 MiniMind 分词器和精简模板，在 CPU 上跑")
    p.add_argument("--output_dir", default="out/grpo_memory")
    p.add_argument("--n_train", type=int, default=5000)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--per_device_bs", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=512)
    p.add_argument("--max_tool_iters", type=int, default=2)
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--lora_r", type=int, default=0, help=">0 时用 LoRA")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", choices=["easy", "hard"], default="hard", help="easy=教程原任务；hard=memhard.py 的困难版")
    p.add_argument("--report_to", default="tensorboard", help="tensorboard 或 none；不要用需要账号的服务")
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--vllm_mem", type=float, default=0.3, help="colocate 模式下 vLLM 占显存比例")
    p.add_argument("--vllm_sleep", action="store_true", help="训练时让 vLLM 让出显存（TRL 的 vllm_enable_sleep_mode）")
    p.add_argument("--log_completions", action="store_true", help="把部分 rollout 原文打进日志，排查工具调用格式")
    p.add_argument("--save_total_limit", type=int, default=2, help="7B 全参 ZeRO-3 一个 checkpoint 可能上百 GB，只留最近两个")
    a = p.parse_args()
    if a.task == "hard" and a.max_tool_iters < 4:
        a.max_tool_iters = 4   # 困难版可能要换说法查 2~3 次

    if a.tiny:
        M.quiet(); torch.set_num_threads(4)
        tok = M.load_tokenizer()
    else:
        tok = AutoTokenizer.from_pretrained(a.model)   # 用模型自带的官方模板（Qwen2.5 是 Hermes 格式）
        tok.padding_side = "left"

    rng = random.Random(a.seed)
    if a.task == "hard":
        ds = Dataset.from_list([H.to_row(H.make_hard_item(rng)) for _ in range(a.n_train)])
        env_cls, task_fn = H.HardMemoryEnv, hard_task_reward
    else:
        ds = Dataset.from_list([to_row(*M.sample_train_session(rng)) for _ in range(a.n_train)])
        env_cls, task_fn = MemoryEnv, task_reward

    cfg = GRPOConfig(
        output_dir=a.output_dir, seed=a.seed,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations, max_completion_length=a.max_completion_length,
        max_tool_calling_iterations=a.max_tool_iters, temperature=1.0, log_completions=a.log_completions,
        learning_rate=a.lr, beta=a.beta, loss_type="dapo", scale_rewards="group",
        epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True,
        max_steps=a.max_steps, logging_steps=1, save_steps=a.save_steps, save_total_limit=a.save_total_limit, report_to=a.report_to,
        bf16=a.bf16, gradient_checkpointing=a.grad_ckpt, use_cpu=a.tiny,
        use_vllm=a.use_vllm, **(dict(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem, vllm_enable_sleep_mode=a.vllm_sleep) if a.use_vllm else {}),
    )
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if a.bf16 else torch.float32)
    peft_config = None
    if a.lora_r > 0:
        from peft import LoraConfig
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    trainer = GRPOTrainer(model=model, reward_funcs=[task_fn, format_reward], args=cfg, train_dataset=ds,
                          processing_class=tok, environment_factory=env_cls, peft_config=peft_config,
                          callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    last = None
    if os.path.isdir(a.output_dir):
        ck = sorted([d for d in os.listdir(a.output_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
        last = os.path.join(a.output_dir, ck[-1]) if ck else None
    trainer.train(resume_from_checkpoint=last)   # 中断后重跑同一条命令即可续训
    trainer.save_model(a.output_dir)


if __name__ == "__main__":
    main()
