#!/usr/bin/env bash
# 修改 8：GSM8K 严格判分 + 分段动态采样。
#   D2-0 用严格判分重评 Base 和第一轮 D2 的权重（不训练），先看第一轮 3.5 个点里有多少是格式
#   D2-1 最多 5 段：每段用当前模型在 GSM8K train 上采 8 次筛题（只留有对有错的），再从当前模型训一段
# 用时估计（未在 GPU 上跑过）：每次评测约 5 到 10 分钟；每段筛题约 10 到 20 分钟；
#   每段训练 40 步，第一轮全参 ZeRO-3 是 46 秒/步，难题回答更长，估 45 到 70 秒/步，约 30 到 45 分钟；5 段合计约 4 到 6 小时
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u; source $VENV_RL/bin/activate; set -u
export TRL_CFG=$(python -c "import trl,os;print(os.path.join(os.path.dirname(trl.__file__),'accelerate_configs'))")
export PYTHONPATH=$R2/code/rl
cd $R2/code/rl
M0=$RUN/models/Qwen2.5-7B
R1=${R1_D2:-$RUN/out/D2_r1zero}   # 第一轮 D2 权重；实际路径不同就在外面 export R1_D2

ev() { [ -f $RES/D2/eval_$1/eval.json ] || CUDA_VISIBLE_DEVICES=$3 python r1zero_v2.py --model $2 --eval_only \
         --output_dir $RES/D2/eval_$1 > $LOGS/r2_D2_eval_$1.log 2>&1; }
ev base $M0 0 &
[ -d $R1 ] && ev r1_D2 $R1 1 &
wait
log_progress "D2-0 严格判分重评完成"

CUR=$M0; TOTAL=0; TARGET=200; PROMPTS_PER_STEP=32   # 8 卡 × 每卡 8 × 累积 4 ÷ 8 条/题
for seg in 1 2 3 4 5; do
  [ $TOTAL -ge $TARGET ] && break
  D=$RUN/data/r2_gsm8k_seg$seg; OUT=$RUN/out/r2_D2_seg$seg
  if [ ! -f $D/kept.jsonl ]; then
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i python gsm8k_filter.py --model $CUR --seed $seg --shard $i --num_shards 8 --out $D \
        > $LOGS/r2_D2_filter_seg${seg}_$i.log 2>&1 &
    done
    wait
    [ $(ls $D/shard*_stats.json | wc -l) -eq 8 ] || { echo "有分片失败，看 $LOGS/r2_D2_filter_seg${seg}_*.log"; exit 1; }
    python gsm8k_filter.py --merge --seed $seg --out $D | tee $RES/D2/filter_seg$seg.json
  fi
  KEPT=$(wc -l < $D/kept.jsonl)
  if [ $KEPT -lt $PROMPTS_PER_STEP ]; then echo "第 $seg 段只剩 $KEPT 题有信号，停止"; log_progress "D2 第 $seg 段题不够，停止"; break; fi
  STEPS=$(( KEPT / PROMPTS_PER_STEP )); [ $STEPS -gt 40 ] && STEPS=40; [ $STEPS -lt 10 ] && STEPS=10
  [ $((TOTAL + STEPS)) -gt $TARGET ] && STEPS=$((TARGET - TOTAL))
  if [ ! -f $OUT/DONE ]; then
    accelerate launch --config_file $TRL_CFG/zero3.yaml r1zero_v2.py --model $CUR --train_file $D/kept.jsonl \
      --use_vllm --per_device_bs 8 --grad_accum 4 --num_generations 8 --max_steps $STEPS --output_dir $OUT \
      2>&1 | tee $LOGS/r2_D2_seg$seg.log
    touch $OUT/DONE
  fi
  TOTAL=$((TOTAL + STEPS)); CUR=$OUT
  log_progress "D2 第 $seg 段：$KEPT 题有信号，训 $STEPS 步，累计 $TOTAL 步"
done

ev after_dynamic $CUR 0
echo "$CUR" > $RES/D2/final_model_path.txt
python plot_logs.py $RUN/out/r2_D2_seg*/train_log.csv --labels $(ls -d $RUN/out/r2_D2_seg* | xargs -n1 basename) \
  --out $RES/D2/curves --keys rewards/accuracy_reward/mean rewards/lenient_accuracy/mean rewards/format_reward/mean \
  frac_reward_zero_std completions/mean_length entropy
log_progress "D2 动态采样评测完成"
