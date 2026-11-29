"""第二轮记忆 Agent 的「轻量 SFT 热启动」：只教会工具调用格式和「查不到就换词」的习惯，不追求在训练分布上 100%。

第一轮 SFT（3000 条、2 个 epoch、LoRA r64、lr 1e-4）把训练词表背得滚瓜烂熟：test 100%、held-out 13%，
采样熵掉到约 0.01，后面的 GRPO 几乎采不出不同的轨迹。第二轮把它减到 600 条、1 个 epoch、r16、lr 5e-5，
示范里换词的顺序随机打乱，目的是留住探索空间给 GRPO。

    accelerate launch --config_file $TRL_CFG/multi_gpu.yaml sft_memhard_v2.py \
        --model $RUN/models/Qwen2.5-7B-Instruct --output_dir $RUN/out/r2_C1_sft_light
CPU 冒烟测试：python sft_memhard_v2.py --model <tiny 目录> --tiny --n_train 16 --max_steps 2 --output_dir /tmp/x
"""
import argparse, os, random

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import memhard_v2 as H
from csvlog import CSVLogger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_train", type=int, default=600)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--per_device_bs", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    items = H.make_split("sft", a.n_train)
    drng = random.Random(a.seed)
    rows = [{"messages": [{"role": "system", "content": H.SYSTEM}] + H.demo_trajectory(it, drng), "tools": H.TOOLS_SCHEMA} for it in items]
    ds = Dataset.from_list(rows)

    if a.tiny:
        import memagent as M
        tok = M.load_tokenizer()
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.tiny else torch.bfloat16)
    peft_config = None
    if a.lora_r > 0:
        from peft import LoraConfig
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(
        output_dir=a.output_dir, seed=a.seed, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        assistant_only_loss=True, max_length=a.max_length, bf16=not a.tiny, use_cpu=a.tiny, gradient_checkpointing=not a.tiny,
        logging_steps=1, save_strategy="no", report_to="none" if a.tiny else "tensorboard",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config,
                         callbacks=[CSVLogger(os.path.join(a.output_dir, "train_log.csv"))])
    os.makedirs(a.output_dir, exist_ok=True)
    trainer.train()
    merged_dir = os.path.join(a.output_dir, "merged")
    if peft_config is not None:   # 合并 LoRA，给 vLLM 评测、筛题和 GRPO 当起点
        merged = trainer.model.merge_and_unload()
        if trainer.accelerator.is_main_process:
            merged.save_pretrained(merged_dir); tok.save_pretrained(merged_dir)
    else:
        trainer.save_model(merged_dir); tok.save_pretrained(merged_dir)


if __name__ == "__main__":
    main()
