#!/usr/bin/env bash
# 第二轮准备：打补丁、自检。全程不下载新东西（Qwen2.5-7B / 7B-Instruct / GSM8K / MiniMind 数据第一轮都已下载）。
set -euo pipefail
source "$(dirname "$0")/common.sh"

# 1. MiniMind：生成 trainer/train_dpo_r2.py；给 train_pretrain.py 加 --aux_coef（第一轮已加过会自动跳过）
set +u; source $VENV_MM/bin/activate; set -u
python $R2/code/mm/patch_minimind_r2.py --repo $MM
python -c "import transformers, torch; print('mm env', transformers.__version__, torch.__version__)"
set +u; deactivate; set -u

# 2. RL 环境：版本、TRL 配置目录、记忆任务自检、GSM8K 判分单测
set +u; source $VENV_RL/bin/activate; set -u
python -c "import trl, transformers, vllm, torch; print('rl env', trl.__version__, transformers.__version__, vllm.__version__, torch.__version__)"
export TRL_CFG=$(python -c "import trl,os;print(os.path.join(os.path.dirname(trl.__file__),'accelerate_configs'))")
grep -n "zero3_save_16bit_model" $TRL_CFG/zero3.yaml   # 应为 true，D2 存出完整权重靠它
cd $R2/code/rl
PYTHONPATH=. python memhard_v2.py | tee $RES/C/selfcheck.txt   # held-out 的 generic oracle 应 ≈1.0，trainlist 明显更低
PYTHONPATH=. python - <<'PY'
import gsm8k_v2 as G
assert G.strict_correct(" a </think> <answer>18</answer>", "18") == 1
assert G.strict_correct(" a </think> <answer>18</answer> 多余", "18") == 0
assert G.strict_correct(" a <answer>18</answer>", "18") == 0 and G.lenient_correct(" a <answer>18</answer>", "18") == 1
print("gsm8k 判分单测通过")
PY
log_progress "r2 准备完成：补丁、自检、判分单测"
