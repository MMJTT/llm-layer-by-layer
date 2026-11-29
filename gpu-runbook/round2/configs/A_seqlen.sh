#!/usr/bin/env bash
# 修改 5：预训练长度对齐。第一轮 mini 用 max_seq_len 768、full 用 380，训练 loss 不能直接比。
#   A-1 用同一份留出文本、同一个长度给所有预训练权重算 loss（不训练，几分钟）
#   A-2 按 full 的设置（380）重跑一次 mini 预训练，得到 pretrain_mini_s380，再算一遍
# 用时估计（未在 GPU 上跑过）：A-1 约 5 到 15 分钟；A-2 约 15 到 30 分钟（第一轮 mini@768 是 27.8 分钟，380 截断后 token 更少）
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u; source $VENV_MM/bin/activate; set -u
cd $MM/trainer

# A-2：mini 数据、380 长度、其余和第一轮 A1 一致（2 个 epoch，8 卡，累积 1，全局 batch 256）
[ -f $MM/out/pretrain_mini_s380_768.pth ] || torchrun --nproc_per_node 8 train_pretrain.py --accumulation_steps 1 --max_seq_len 380 \
  --data_path ../dataset/pretrain_t2t_mini.jsonl --save_weight pretrain_mini_s380 --from_resume 1 \
  2>&1 | tee $LOGS/r2_A_pretrain_mini_s380.log
log_progress "A-2 mini@380 预训练完成"

# A-1：三个权重 × 两个长度
cd $MM
W=""; for w in pretrain_mini pretrain_mini_s380 pretrain_full; do have_mm $w && W="$W $w"; done
python $R2/code/mm/eval_ppl.py --repo . --weights $W \
  --heldout_from dataset/pretrain_t2t.jsonl --exclude dataset/pretrain_t2t_mini.jsonl \
  --n 2000 --lens 380 768 --out $RES/A/heldout_loss.json 2>&1 | tee $LOGS/r2_A_eval_ppl.log
python $R2/code/mm/plot_logs.py $LOGS/A1_pretrain_mini.log $LOGS/r2_A_pretrain_mini_s380.log $LOGS/A2_pretrain_full.log \
  --labels mini768 mini380 full380 --keys logits_loss --out $RES/A/pretrain_aligned
log_progress "A-1 留出集 loss 对齐完成"
