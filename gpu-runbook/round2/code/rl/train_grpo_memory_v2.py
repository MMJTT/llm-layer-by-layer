"""第二轮记忆 Agent 的 GRPO（TRL GRPOTrainer + environment_factory）。和第一轮相比改了四处：
  1. 训练题来自 filter_memory.py 筛过的 train_filtered.jsonl（只留有梯度信号的题），不再现场随机生成；
  2. 奖励拆成三项并加权：答案部分分 0.7 + 检索分 0.2 + 格式分 0.1（memhard_v2.REWARD_WEIGHTS），
     不再是「全对 1 / 否则 0」，组合题答对一半也有信号；
  3. beta 从 0 改成 0.02（KL 约束，防止策略塌到一种查询写法上）；
  4. 训练键名和问法与 held-out 完全不重叠，held-out 才是真正的泛化测试。

8 卡 H20（LoRA，第一轮验证过 multi_gpu + LoRA r64 能跑，ZeRO-3 全参卡在 step 0）：
    accelerate launch --config_file $TRL_CFG/multi_gpu.yaml train_grpo_memory_v2.py \
        --model $RUN/out/r2_C1_sft_light/merged --train_file $RUN/data/r2_mem_filter/train_filtered.jsonl \
        --use_vllm --vllm_sleep --bf16 --grad_ckpt --output_dir $RUN/out/r2_C2_grpo
CPU 冒烟测试：python train_grpo_memory_v2.py --model <tiny> --tiny --train_file F --max_steps 2 --per_device_bs 4 --num_generations 4 --grad_accum 1 --output_dir /tmp/x
"""
import argparse, json, os

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

import memhard_v2 as H
from csvlog import CSVLogger


def final_text(completion):
    msgs = [m for m in completion if m["role"] == "assistant"]
    return (msgs[-1].get("content") or "") if msgs else ""


def has_bad_call(completion):
    last = completion[-1] if completion else {}
    return last.get("role") != "assistant" or bool(last.get("tool_calls"))


def answer_reward(completions, environments, **kw):
    return [H.judge(env.item, final_text(c)) for c, env in zip(completions, environments)]


def retrieval_reward(completions, environments, **kw):
    return [H.retrieval_score(env.item, env.store.log) for c, env in zip(completions, environments)]


def format_reward(completions, environments, **kw):
    return [0.0 if has_bad_call(c) else H.format_score(final_text(c), len(env.store.log)) for c, env in zip(completions, environments)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_file", required=True, help="filter_memory.py --merge 的输出")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.02, help="KL 系数，建议在 0.01~0.04 之间")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--per_device_bs", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=1024)
    p.add_argument("--max_tool_iters", type=int, default=6)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--vllm_mem", type=float, default=0.3)
    p.add_argument("--vllm_sleep", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report_to", default="tensorboard", help="tensorboard 或 none；不要用需要账号的服务")
    p.add_argument("--no_merge", action="store_true")
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.train_file, encoding="utf-8")]
    keep = ["prompt", "user", "entries", "targets", "golds"]
    ds = Dataset.from_list([{k: r[k] for k in keep} for r in rows])
    print(f"训练题 {len(ds)} 条（来自 {a.train_file}）")

    if a.tiny:
        import memagent as M
        M.quiet(); torch.set_num_threads(4)
        tok = M.load_tokenizer()
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.padding_side = "left"

    w = H.REWARD_WEIGHTS
    cfg = GRPOConfig(
        output_dir=a.output_dir, seed=a.seed,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        num_generations=a.num_generations, max_completion_length=a.max_completion_length,
        max_tool_calling_iterations=a.max_tool_iters, temperature=a.temperature,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=0.05,
        beta=a.beta, loss_type="dapo", scale_rewards="group",
        reward_weights=[w["answer"], w["retrieval"], w["format"]],
        epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True,
        max_steps=a.max_steps, logging_steps=1, save_steps=a.save_steps, save_total_limit=2, report_to=a.report_to,
        bf16=a.bf16, gradient_checkpointing=a.grad_ckpt, use_cpu=a.tiny,
        use_vllm=a.use_vllm, **(dict(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
                                     vllm_enable_sleep_mode=a.vllm_sleep) if a.use_vllm else {}),
    )
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if a.bf16 else torch.float32)
    peft_config = None
    if a.lora_r > 0:
        from peft import LoraConfig
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=model, reward_funcs=[answer_reward, retrieval_reward, format_reward], args=cfg,
                          train_dataset=ds, processing_class=tok, environment_factory=H.MemoryEnv, peft_config=peft_config,
                          callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    ck = sorted([d for d in os.listdir(a.output_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    trainer.train(resume_from_checkpoint=os.path.join(a.output_dir, ck[-1]) if ck else None)   # 中断后重跑同一条命令即可续训
    trainer.save_model(a.output_dir)
    if peft_config is not None and not a.no_merge:   # 合并后给 eval_memhard_v2.py（vLLM）用
        merged = trainer.model.merge_and_unload()
        if trainer.accelerator.is_main_process:
            d = os.path.join(a.output_dir, "merged")
            merged.save_pretrained(d); tok.save_pretrained(d)


if __name__ == "__main__":
    main()
