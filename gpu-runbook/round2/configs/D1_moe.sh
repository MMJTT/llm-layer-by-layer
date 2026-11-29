#!/usr/bin/env bash
# 修改 7：MoE 负载均衡多种子。系数 {0, 5e-4, 1e-3, 1e-2}，每个系数 3 个种子（42/43/44），报 mean ± std。
# 第一轮已有 coef 0 和 5e-4 的 s42、s43（moe_noaux_s*、moe_aux_s*），复用它们，只补 s44；1e-3 和 1e-2 三个种子都新跑。
# 所有 12 个权重用同一个探针重测一遍（同一批文本、同一个长度）。
# 用时估计（未在 GPU 上跑过）：每次运行 4 卡约 35 分钟（第一轮实测 34.5），两次并行；8 次新运行约 2.5 小时；探针约 15 分钟
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u; source $VENV_MM/bin/activate; set -u
cd $MM/trainer
grep -q -- "--aux_coef" train_pretrain.py || { echo "先跑 00_setup.sh 打补丁"; exit 1; }

# 第一轮的权重和日志按第二轮的命名链接过来
link() {  # link <第一轮权重名> <系数> <种子> <第一轮日志>
  [ -f $MM/out/${1}_768_moe.pth ] && ln -sf $MM/out/${1}_768_moe.pth $MM/out/r2_moe_c$2_s$3_768_moe.pth
  [ -f $LOGS/$4 ] && ln -sf $LOGS/$4 $LOGS/r2_D1_c$2_s$3.log
  return 0
}
for s in 42 43; do link moe_noaux_s$s 0 $s D1_noaux_s$s.log; link moe_aux_s$s 5e-4 $s D1_aux_s$s.log; done

run() {  # run <系数> <种子> <GPU 列表> <端口>
  [ -f $MM/out/r2_moe_c$1_s$2_768_moe.pth ] && return 0
  CUDA_VISIBLE_DEVICES=$3 torchrun --nproc_per_node 4 --master_port $4 train_pretrain.py \
    --use_moe 1 --aux_coef $1 --seed $2 --accumulation_steps 2 --max_seq_len 768 --epochs 1 \
    --save_weight r2_moe_c$1_s$2 --from_resume 1 > $LOGS/r2_D1_c$1_s$2.log 2>&1
}
# 两两并行：0-3 号卡和 4-7 号卡
pairs=("0 44|5e-4 44" "1e-3 42|1e-3 43" "1e-3 44|1e-2 42" "1e-2 43|1e-2 44")
for p in "${pairs[@]}"; do
  IFS='|' read -r a b <<< "$p"
  run $a 0,1,2,3 29501 & run $b 4,5,6,7 29502 & wait
  log_progress "D1 完成 $a 和 $b"
done

cd $MM
for c in 0 5e-4 1e-3 1e-2; do for s in 42 43 44; do
  w=$MM/out/r2_moe_c${c}_s${s}_768_moe.pth
  [ -f $w ] && [ ! -f $RES/D1/probe_moe_c${c}_s${s}.json ] && python $R2/code/mm/moe_probe.py --repo . --weight $w \
    --data dataset/pretrain_t2t_mini.jsonl --skip 100000 --n 2000 --out $RES/D1/probe_moe_c${c}_s${s}.json
done; done
python $R2/code/mm/moe_aggregate.py --probe_dir $RES/D1 --log_dir $LOGS --out $RES/D1/summary
log_progress "D1 探针和汇总完成"
