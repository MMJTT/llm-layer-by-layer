"""用示范轨迹对 Qwen 做 SFT（LoRA 或全参），作为 GRPO 的对照组 / 热启动。

单机 8 卡 LoRA（DDP，每卡放完整 bf16 权重，7B 约 15GB，H20 96GB 足够）：
    accelerate launch --config_file $TRL_CFG/multi_gpu.yaml sft_memhard.py --model Qwen/Qwen2.5-7B-Instruct --lora_r 64
单机 8 卡全参（ZeRO-3）：
    accelerate launch --config_file $TRL_CFG/zero3.yaml sft_memhard.py --model Qwen/Qwen2.5-7B-Instruct --lr 1e-5
其中 TRL_CFG=$(python -c "import trl,os;print(os.path.join(os.path.dirname(trl.__file__),'accelerate_configs'))")
CPU 冒烟测试：python sft_memhard.py --model <tiny dir> --tiny --n_train 32 --max_steps 2
"""
import argparse, os, random

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import memagent as M
import memhard as H
from train_grpo_memory import CSVLogger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output_dir", default="out/sft_memhard")
    p.add_argument("--n_train", type=int, default=3000)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA 用 1e-4；全参用 1e-5")
    p.add_argument("--lora_r", type=int, default=0)
    p.add_argument("--per_device_bs", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = random.Random(a.seed + 100)   # 和 GRPO 的训练题不同种子
    rows = []
    for _ in range(a.n_train):
        it = H.make_hard_item(rng)
        msgs = [{"role": "system", "content": H.SYSTEM_HARD}] + H.oracle_trajectory(it)
        rows.append({"messages": msgs, "tools": H.TOOLS_SCHEMA})
    ds = Dataset.from_list(rows)

    tok = M.load_tokenizer() if a.tiny else AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.tiny else torch.bfloat16)
    peft_config = None
    if a.lora_r > 0:
        from peft import LoraConfig
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(
        output_dir=a.output_dir, seed=a.seed, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        assistant_only_loss=True,            # 只在 assistant 的工具调用和回答上算 loss，工具返回不算
        max_length=a.max_length, bf16=not a.tiny, use_cpu=a.tiny, gradient_checkpointing=not a.tiny,
        logging_steps=5, save_steps=200, save_total_limit=2, report_to="none" if a.tiny else "tensorboard",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config,
                         callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    ck = sorted([d for d in os.listdir(a.output_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    trainer.train(resume_from_checkpoint=os.path.join(a.output_dir, ck[-1]) if ck else None)
    if peft_config is not None:   # 合并 LoRA，方便 vLLM 评测和接着做 GRPO
        merged = trainer.model.merge_and_unload()
        if trainer.accelerator.is_main_process:
            merged.save_pretrained(os.path.join(a.output_dir, "merged")); tok.save_pretrained(os.path.join(a.output_dir, "merged"))
    else:
        trainer.save_model(a.output_dir)


if __name__ == "__main__":
    main()
