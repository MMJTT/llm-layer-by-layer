# 第二轮所有配置脚本开头都 source 这个文件。RUN 沿用第一轮的目录。
export RUN=${RUN:-~/llm-gpu-runs}
export R2=$RUN/runbook/r2                 # 把整个 round2/ 目录拷到这里（code/ 和 configs/ 两个子目录）
export MM=$RUN/repos/minimind
export RES=$RUN/results/r2
export LOGS=$RUN/logs
export VENV_MM=${VENV_MM:-$RUN/.venv-mm}  # 第一轮建的两个环境，名字不同就在外面先 export
export VENV_RL=${VENV_RL:-$RUN/.venv-rl}
mkdir -p $RES/{A,B,C,D1,D2} $LOGS $RUN/data

# 权重存在才把它加进对比列表（第一轮的权重可能被清理过）
have_mm() { [ -f "$MM/out/${1}_768.pth" ] || [ -f "$MM/out/${1}_768_moe.pth" ]; }

log_progress() { echo "$(date '+%F %T') | $*" >> $RUN/results/r2/PROGRESS.md; }
