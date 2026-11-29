#!/usr/bin/env bash
# 修改 1~4：DPO、身份 LoRA、医疗 LoRA 混数据、统一解码评测。底座都是第一轮的 sft_full。
# 用时估计（未在 GPU 上跑过）：DPO 每组约 3 到 5 分钟 × 3 组；身份 LoRA 每组约 3 到 8 分钟 × 2 组；
#   医疗混合 LoRA 约 5 到 10 分钟；统一评测约 20 到 40 分钟（单卡，11 个模型 × 36 题 × 最多 512 token）
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u; source $VENV_MM/bin/activate; set -u
BASE=sft_full

# 数据：身份改写题 + 医疗混合集（评测题不会进训练集，脚本里有检查）
python $R2/code/mm/make_lora_mix.py --dataset_dir $MM/dataset --general_ratio 0.15 --identity_repeat 5 | tee $RES/B/lora_mix_stats.txt

cd $MM/trainer
# B-1 DPO：lr 4e-8 → 5e-7 / 1e-6，beta 0.15 → 0.1（另留一组 0.15 对照），5% 预热，每 10 步打一次日志（含 6 个诊断量）
for cfg in "5e-7 0.1" "1e-6 0.1" "5e-7 0.15"; do
  set -- $cfg; name=dpo_lr$1_b$2
  have_mm $name || torchrun --nproc_per_node 8 train_dpo_r2.py --from_weight $BASE --save_weight $name \
    --learning_rate $1 --beta $2 --warmup_ratio 0.05 --log_interval 10 --from_resume 1 \
    2>&1 | tee $LOGS/r2_B_$name.log
  log_progress "B-1 $name 完成"
done

# B-2 身份 LoRA：10 → 30 个 epoch，batch 32 → 16，lr 1e-4 → 2e-4 / 5e-4，长度 340 → 512。
#   第一轮 91 行 / batch 32 只有 3 步一个 epoch，10 个 epoch 才 30 步，loss 只从 1.93 降到 1.88。
for lr in 2e-4 5e-4; do
  name=lora_identity_r2_lr$lr
  have_mm $name || torchrun --nproc_per_node 1 train_lora.py --from_weight $BASE --lora_name $name \
    --data_path ../dataset/lora_identity_r2.jsonl --epochs 30 --batch_size 16 --learning_rate $lr \
    --warmup_ratio 0.05 --max_seq_len 512 --log_interval 10 --from_resume 1 \
    2>&1 | tee $LOGS/r2_B_$name.log
  log_progress "B-2 $name 完成"
done

# B-3 医疗 LoRA：医疗 + 15% 通用 + 身份×5，lr 1e-4 → 5e-5，10 → 5 个 epoch，长度 512
have_mm lora_medical_mix || torchrun --nproc_per_node 8 train_lora.py --from_weight $BASE --lora_name lora_medical_mix \
  --data_path ../dataset/lora_medical_mix.jsonl --epochs 5 --learning_rate 5e-5 --warmup_ratio 0.03 \
  --max_seq_len 512 --log_interval 20 --from_resume 1 \
  2>&1 | tee $LOGS/r2_B_lora_medical_mix.log
log_progress "B-3 lora_medical_mix 完成"

# B-4 统一评测：同一份解码参数（configs/eval_decoding.json：temperature 0.7、top_p 0.9、repetition_penalty 1.15）、
#   同一组种子，第一轮的权重也重评一遍做对照；LoRA 先过加载检查，挂不上直接报错。
cd $MM
MODELS="sft=$BASE"
for pair in dpo_r1=dpo dpo5e7=dpo_lr5e-7_b0.1 dpo1e6=dpo_lr1e-6_b0.1 dpo5e7b15=dpo_lr5e-7_b0.15; do
  have_mm ${pair#*=} && MODELS="$MODELS $pair"
done
for pair in id_r1=lora_identity id2e4=lora_identity_r2_lr2e-4 id5e4=lora_identity_r2_lr5e-4 \
            med_r1=lora_medical medmix=lora_medical_mix; do
  have_mm ${pair#*=} && MODELS="$MODELS ${pair%%=*}=$BASE+${pair#*=}"
done
echo "评测模型：$MODELS" | tee $RES/B/eval_models.txt
CUDA_VISIBLE_DEVICES=0 python $R2/code/mm/eval_minimind_r2.py --repo . --models $MODELS \
  --sets identity general medical dpo --out $RES/B/eval 2>&1 | tee $LOGS/r2_B_eval.log

# 曲线
for name in dpo_lr5e-7_b0.1 dpo_lr1e-6_b0.1 dpo_lr5e-7_b0.15; do
  [ -f $LOGS/r2_B_$name.log ] && python $R2/code/mm/plot_logs.py $LOGS/r2_B_$name.log --out $RES/B/$name \
    --keys dpo_loss margin reward_acc chosen_logp rejected_logp chosen_reward rejected_reward lr
done
python $R2/code/mm/plot_logs.py $LOGS/B1_lora_identity.log $LOGS/r2_B_lora_identity_r2_lr2e-4.log $LOGS/r2_B_lora_identity_r2_lr5e-4.log \
  --labels r1 lr2e-4 lr5e-4 --keys logits_loss --out $RES/B/lora_identity || true
python $R2/code/mm/plot_logs.py $LOGS/B1_lora_medical.log $LOGS/r2_B_lora_medical_mix.log \
  --labels r1 mix --keys logits_loss --out $RES/B/lora_medical || true
log_progress "B-4 统一评测完成"
