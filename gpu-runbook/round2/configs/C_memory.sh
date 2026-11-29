#!/usr/bin/env bash
# 修改 6：记忆 Agent 重做。流程：底座评测 → 轻量 SFT → 评测 → 用 SFT 模型筛题 → GRPO → 评测。
# 所有评测都用 eval_memhard_v2.py：test_id（训练池的键名和问法）和 test_heldout（留出池，训练里从没出现）各 500 题。
# 用时估计（未在 GPU 上跑过）：每次评测约 10 到 20 分钟（单卡 vLLM，500 题 × 2 个分割 × (1+8) 条多轮轨迹）；
#   轻量 SFT 约 5 到 10 分钟；筛题约 20 到 40 分钟（8 卡并行，12000 题 × 8 条）；
#   GRPO 第一轮同类设置是 13 到 16 秒/步，6 轮工具调用会更慢，估 15 到 30 秒/步，200 步约 1 到 2 小时。
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u; source $VENV_RL/bin/activate; set -u
export TRL_CFG=$(python -c "import trl,os;print(os.path.join(os.path.dirname(trl.__file__),'accelerate_configs'))")
export PYTHONPATH=$R2/code/rl
cd $R2/code/rl
M=$RUN/models/Qwen2.5-7B-Instruct
SFT=$RUN/out/r2_C1_sft_light
GRPO=$RUN/out/r2_C2_grpo
FILT=$RUN/data/r2_mem_filter

ev() {  # ev <名字> <模型路径> <GPU>
  [ -f $RES/C/eval_$1/eval.json ] || CUDA_VISIBLE_DEVICES=$3 python eval_memhard_v2.py --model $2 --n 500 --k 8 \
    --out $RES/C/eval_$1 > $LOGS/r2_C_eval_$1.log 2>&1
}

# C-0 底座；第一轮 SFT 的合并权重还在的话也在新测试集上评一次（它没见过留出池的键名）
ev base $M 0 &
R1_SFT=${R1_SFT:-$RUN/out/C1_sft_lora/merged}   # 第一轮 SFT 的合并权重；实际路径不同就在外面 export R1_SFT
[ -d $R1_SFT ] && ev r1_sft $R1_SFT 1 &
wait
log_progress "C-0 底座评测完成"

# C-1 轻量 SFT：3000 条 → 600 条，2 个 epoch → 1，LoRA r64 → r16，lr 1e-4 → 5e-5
[ -f $SFT/merged/config.json ] || accelerate launch --config_file $TRL_CFG/multi_gpu.yaml sft_memhard_v2.py \
  --model $M --output_dir $SFT 2>&1 | tee $LOGS/r2_C1_sft_light.log
ev sft_light $SFT/merged 0
log_progress "C-1 轻量 SFT 和评测完成"

# C-2 筛题：用 SFT 模型对 12000 道训练题各采 8 次，只留「8 次总奖励不全相同、且没有 8 次全对」的题
if [ ! -f $FILT/train_filtered.jsonl ]; then
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i python filter_memory.py --model $SFT/merged --n 12000 --k 8 --shard $i --num_shards 8 \
      --out $FILT > $LOGS/r2_C2_filter_$i.log 2>&1 &
  done
  wait
  [ $(ls $FILT/shard*_stats.json | wc -l) -eq 8 ] || { echo "有分片失败，看 $LOGS/r2_C2_filter_*.log"; exit 1; }
  python filter_memory.py --merge --out $FILT | tee $RES/C/filter_stats.txt
fi
log_progress "C-2 筛题完成：$(cat $FILT/filter_stats.json | tr -d '\n' | cut -c1-200)"

# C-3 GRPO：部分分奖励（答案 0.7 + 检索 0.2 + 格式 0.1）、beta 0 → 0.02、最多 6 轮工具调用、LoRA r64、lr 1e-5
#   全局每步 8 卡 × 8 × 累积 4 = 256 条轨迹 = 32 题 × 8 条
accelerate launch --config_file $TRL_CFG/multi_gpu.yaml train_grpo_memory_v2.py \
  --model $SFT/merged --train_file $FILT/train_filtered.jsonl --beta 0.02 \
  --use_vllm --vllm_sleep --bf16 --grad_ckpt --max_steps 200 --output_dir $GRPO \
  2>&1 | tee $LOGS/r2_C3_grpo.log
ev sft_light_grpo $GRPO/merged 0
python plot_logs.py $GRPO/train_log.csv --out $RES/C/grpo_curves --keys reward reward_std frac_reward_zero_std \
  rewards/answer_reward/mean rewards/retrieval_reward/mean rewards/format_reward/mean tools/call_frequency kl entropy completions/mean_length
log_progress "C-3 GRPO 和评测完成"
