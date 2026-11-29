# GPU实跑手册：MiniMind预训练到Qwen GRPO记忆Agent

Nov 28, 2026

## 怎么用这份手册

这份手册只针对你那台单机8张H20写。跑完后你会有四组真实结果：MiniMind用完整数据从零预训练+SFT、MiniMind上的LoRA和DPO、Qwen2.5-7B上的SFT和多轮GRPO记忆Agent、以及之前玩具实验没复现出来的两个现象（MoE负载均衡、R1-Zero式推理RL）。每组都留下日志、曲线和能写进简历的数字。

用法：把最后一节的指令整段贴给你GPU机器上的Claude Code。它开工前会列出所有下载和磁盘占用让你确认一次，之后在tmux里按阶段跑，遇到要花钱、注册账号、往外推送时停下来问你。跑完把 `results/SUMMARY.md` 和图发回这里，我帮你分析、改简历。

开跑前先把项目文件里的 `gpu-runbook/code` 下载到GPU机器，里面是阶段C、D用的脚本。训练、评测、作图脚本都在CPU小模型上跑通过；`moe_probe.py` 只在随机权重的假MoE模型上测过。全部没在GPU、vLLM、DeepSpeed和真Qwen上跑过。拿不到这些文件也能跑，指令里写了该怎么重写。

H20的特点决定了配置思路：每卡96GB显存、约4.0TB/s带宽，但BF16稠密算力只有约148 TFLOPS（第三方规格页数字，大约是H100的七分之一）。所以：显存很宽裕，尽量不开卸载、少切分、用大batch；解码是访存瓶颈，vLLM rollout很快；反向传播是算力瓶颈，RL大部分时间花在训练步，所以控制步数和回答长度比调并行更重要。

| 阶段 | 内容 | 8×H20预计耗时 | 下载 |
| --- | --- | --- | --- |
| 0 | 环境、自检、NCCL测速 | 约30分钟 | 约5GB依赖 |
| A | MiniMind完整预训练+SFT（先mini再完整） | mini约15到30分钟，完整约2到4小时 | mini 3GB，完整再加22.4GB |
| B | MiniMind LoRA + DPO（可选Agentic RL） | 约1小时 | 0.1GB（RL再加约4GB奖励模型） |
| C | Qwen2.5记忆Agent：基线、SFT、GRPO、对比 | 约8到14小时 | 1.5B+3B+7B共约24GB |
| D | MoE均衡对照、R1-Zero推理RL | 约6到10小时 | Qwen2.5-7B base约15GB + GSM8K |

除了MiniMind README给的单卡3090实测（mini预训练1.21小时、mini SFT 1.10小时），上表的时间都是我按算力比例推的估算，误差可能有一倍。指令会让Claude先跑几步实测速度，再按实测调步数。全部按顺序跑大约需要2到3天机时；时间紧就只跑A-mini、C、D2，这三项对简历最有用。

磁盘要留足：数据约30GB、模型约40GB，7B全参训练的一个带优化器的断点约100GB（7B×16字节），脚本只留最近两个，建议至少留500GB。

## 第0步 环境与多卡自检

MiniMind和Qwen要用两个独立环境：MiniMind的requirements锁定了 `transformers==4.57.6` 和 `trl==0.13.0`，而阶段C、D要用新版TRL（写手册时最新是1.19.0，它的vLLM可选依赖要求 `vllm>=0.23,<0.35`）。

1. 硬件和互联：

```bash
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m        # 看GPU之间是NV连接还是PIX/SYS；H20的NVLink各家资料说法不一，以这里为准
df -h ~; free -g; nproc
```

2. 目录约定（全部放在一个根目录下，方便打包发回）：

```bash
export RUN=~/llm-gpu-runs
mkdir -p $RUN/{repos,runbook,results,out,logs,models,data}
# 把 gpu-runbook/code/* 放进 $RUN/runbook/
```

3. 网络：先试 `curl -sI https://huggingface.co | head -1`，不通就 `export HF_ENDPOINT=https://hf-mirror.com`。MiniMind数据也可以走ModelScope，pip慢就加 `-i https://mirrors.aliyun.com/pypi/simple`。
4. 两个环境：

```bash
# mm：MiniMind（阶段A、B、D1）
uv venv $RUN/.venv-mm --python 3.10 && source $RUN/.venv-mm/bin/activate
uv pip install torch && uv pip install -r $RUN/repos/minimind/requirements.txt matplotlib pandas

# rl：Qwen + TRL + vLLM + DeepSpeed（阶段C、D2）
uv venv $RUN/.venv-rl --python 3.11 && source $RUN/.venv-rl/bin/activate
uv pip install "trl[vllm]" deepspeed peft accelerate datasets jmespath tensorboard matplotlib pandas
export TRL_CFG=$(python -c "import trl,os;print(os.path.join(os.path.dirname(trl.__file__),'accelerate_configs'))")
ls $TRL_CFG     # 应有 multi_gpu.yaml zero2.yaml zero3.yaml fsdp2.yaml，都是8进程单机配置
```

先装 `trl[vllm]`，让它自己挑兼容的vLLM和PyTorch，不要单独装最新vLLM。DeepSpeed如果编译失败，就把下文的 zero3.yaml 换成 fsdp2.yaml。

5. 自检（两个环境各跑一次）：

```bash
python -c "import torch;print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
# 8卡 all-reduce 测速（脚本在 runbook/allreduce_test.py，1GB张量重复20次）
torchrun --nproc_per_node 8 $RUN/runbook/allreduce_test.py | tee $RUN/results/0_env/allreduce.txt
```

看输出里的 busbw：几百GB/s说明卡间走NVLink；只有几十GB/s说明走PCIe，那阶段C的7B全参ZeRO-3会被通信拖慢，可以改用LoRA或ZeRO-2。报NCCL错时先试 `export NCCL_P2P_DISABLE=1` 定位是不是P2P问题。`nvidia-smi` 的输出、topo 和 busbw 都存进 `results/0_env/`。

6. tmux和日志：每个训练一个tmux会话，输出 tee 到 `$RUN/logs/`，另开一个会话记GPU利用率：

```bash
tmux new -d -s gpu "nvidia-smi dmon -s mu -d 30 > $RUN/logs/gpu_util.log"
tmux new -d -s A1 "cd $RUN/repos/minimind/trainer && source $RUN/.venv-mm/bin/activate && torchrun --nproc_per_node 8 train_pretrain.py ... 2>&1 | tee $RUN/logs/A1_pretrain.log"
```

不用wandb和SwanLab：MiniMind的 `--use_wandb` 实际导入的是SwanLab，要注册账号。MiniMind一律从文本日志解析成CSV再画图（`runbook/plot_logs.py`），TRL部分写本地TensorBoard和 `train_log.csv`。

## 阶段A MiniMind从零预训练+SFT

目标：用官方仓库在8卡上把64M的MiniMind从随机初始化训成能对话的模型，先用mini数据集跑通全流程，再在你同意后下载完整数据重跑。这一步验证的是你对预训练、SFT、DDP、断点续训整条链路的掌握，结果可以直接和官方README的曲线对比。

### A0 下载

```bash
cd $RUN/repos && git clone https://github.com/jingyaogong/minimind.git && cd minimind
source $RUN/.venv-mm/bin/activate
mkdir -p dataset
# mini（约3GB，开工时已确认）
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --repo-type dataset --local-dir dataset
# 阶段B要用的小文件（共约0.1GB）
huggingface-cli download jingyaogong/minimind_dataset dpo.jsonl lora_identity.jsonl lora_medical.jsonl --repo-type dataset --local-dir dataset
# 完整数据：pretrain_t2t 8.28GB + sft_t2t 14.1GB，合计22.4GB，超过20GB，先问用户
```

HF不通时设 `HF_ENDPOINT=https://hf-mirror.com`，或者从ModelScope的 `gongjy/minimind_dataset` 下载。下完用 `wc -l` 和 `head -c 500` 看一眼格式，把行数写进 `results/A/data_stats.txt`。

### A1 mini预训练 + SFT

全部在 `trainer/` 目录下跑。官方默认是单卡 batch 32、梯度累积8；8卡时把累积改成1，全局batch仍是 32×8=256，学习率不用改。`--from_resume 1` 每次都加上，断了直接重跑同一条命令就能续上（脚本会按卡数自动换算step）。

```bash
cd $RUN/repos/minimind/trainer
torchrun --nproc_per_node 8 train_pretrain.py --accumulation_steps 1 --max_seq_len 768 \
  --data_path ../dataset/pretrain_t2t_mini.jsonl --save_weight pretrain_mini --from_resume 1 \
  2>&1 | tee $RUN/logs/A1_pretrain_mini.log

torchrun --nproc_per_node 8 train_full_sft.py --max_seq_len 768 \
  --data_path ../dataset/sft_t2t_mini.jsonl --from_weight pretrain_mini --save_weight sft_mini --from_resume 1 \
  2>&1 | tee $RUN/logs/A1_sft_mini.log
```

`--max_seq_len 768` 是README对mini数据的推荐值，脚本默认的340会截断很多样本。权重存在 `out/pretrain_mini_768.pth`、`out/sft_mini_768.pth`，断点在 `checkpoints/`。

### A2 完整数据（用户同意下载后）

```bash
torchrun --nproc_per_node 8 train_pretrain.py --accumulation_steps 1 --max_seq_len 380 --epochs 1 \
  --data_path ../dataset/pretrain_t2t.jsonl --save_weight pretrain_full --from_resume 1 \
  2>&1 | tee $RUN/logs/A2_pretrain_full.log

torchrun --nproc_per_node 8 train_full_sft.py --max_seq_len 768 --epochs 1 \
  --data_path ../dataset/sft_t2t.jsonl --from_weight pretrain_full --save_weight sft_full --from_resume 1 \
  2>&1 | tee $RUN/logs/A2_sft_full.log
```

完整预训练数据README推荐 `max_seq_len≈380`。先各跑1个epoch，看曲线还在明显下降再决定要不要第2个。开跑后看前200步的 `epoch_time` 估出总时长，写进日志，超过6小时先告诉用户。

### A3 评测和作图

```bash
cd $RUN/repos/minimind
for w in pretrain_mini sft_mini pretrain_full sft_full; do
  [ -f out/${w}_768.pth ] && python eval_llm.py --weight $w 2>&1 | tee $RUN/results/A/eval_$w.txt
done
python $RUN/runbook/plot_logs.py $RUN/logs/A1_pretrain_mini.log $RUN/logs/A2_pretrain_full.log \
  --labels mini full --keys logits_loss lr --out $RUN/results/A/pretrain
python $RUN/runbook/plot_logs.py $RUN/logs/A1_sft_mini.log $RUN/logs/A2_sft_full.log \
  --labels mini full --keys loss --out $RUN/results/A/sft
```

`eval_llm.py` 是交互式的话，就用它的固定问题模式或者写一个小脚本，用同样的5个问题（含README里的“为什么天空是蓝色的”“解释什么是机器学习”）分别问四个权重，把回答存下来。先 `python eval_llm.py --help` 看参数。

### 怎样算跑对了

- 预训练：README的768维曲线 logits\_loss 从约7.7开始，几百步内快速降到2左右，最后在约1.8附近走平（MoE版约1.65）。你的曲线形状应该一样，完整数据的最终loss应该比mini更低。
- SFT：README曲线从约1.6降到约1.3（MoE约1.2），噪声很大，看平滑后的趋势。
- 生成：pretrain权重会续写但不会好好回答；SFT权重能用完整句子答对“天空为什么是蓝色”这类常识题，像README里的示例那样。
- 这些数字是我从README的曲线图上读的，图上没写是哪个数据集，所以只拿来对比形状和量级。

### 常见问题

- loss不降或变NaN：确认用的是bf16（H20支持），把学习率减半重跑。
- 第一个step很慢或卡住：数据加载是瓶颈时把 `--num_workers` 调到16；卡住不动先查NCCL。
- 显存远没用满是正常的，64M模型在96GB卡上本来就用不满；可以把 `--batch_size` 调到64并把学习率乘以√2，但为了和官方对比，第一次先用默认值。
- 续训报shape不匹配：`--save_weight`、`--hidden_size`、`--use_moe` 必须和第一次完全一样。

## 阶段B MiniMind上的LoRA和DPO

目标：在阶段A的SFT权重上做两种后训练，看清它们各自改变了什么。底座用 `sft_full`，没跑完整数据就用 `sft_mini`，下面写作 `$BASE`。

### B1 LoRA

```bash
cd $RUN/repos/minimind/trainer
BASE=sft_full   # 或 sft_mini
# 身份LoRA：数据只有22.8kB，单卡就够
torchrun --nproc_per_node 1 train_lora.py --from_weight $BASE --lora_name lora_identity \
  --data_path ../dataset/lora_identity.jsonl --from_resume 1 2>&1 | tee $RUN/logs/B1_lora_identity.log
# 医疗LoRA：34MB，8卡，默认rank 16、10个epoch
torchrun --nproc_per_node 8 train_lora.py --from_weight $BASE --lora_name lora_medical \
  --data_path ../dataset/lora_medical.jsonl --from_resume 1 2>&1 | tee $RUN/logs/B1_lora_medical.log

cd .. && python eval_llm.py --weight $BASE --lora_weight lora_medical
```

LoRA权重存为 `out/lora_medical_768.pth`，评测时 `--weight` 要和训练时的底座一致。日志里会打印LoRA参数量和占比，记下来。

对比方法：准备10个医疗问题和5个“你是谁”类问题，分别问底座、底座+lora\_medical、底座+lora\_identity，回答存进 `results/B/lora_compare.md`。好结果是医疗回答更具体专业、身份回答换成了数据里的设定，同时普通常识题没有明显变差。10个epoch容易过拟合，如果普通问题也开始答成医疗口吻，就把epoch降到3再跑一次，两次都记录下来，这本身就是一个能讲的发现。

### B2 DPO

```bash
cd $RUN/repos/minimind/trainer
torchrun --nproc_per_node 8 train_dpo.py --from_weight $BASE --save_weight dpo --from_resume 1 \
  2>&1 | tee $RUN/logs/B2_dpo.log
cd .. && python eval_llm.py --weight dpo
```

默认学习率 `4e-8`、beta 0.15、batch 4、序列1024，都保持默认；README注释说学习率不要超过5e-8，否则会遗忘。

怎样算跑对了：`dpo_loss` 从约0.693（ln2，即策略和参考模型一样时的值）开始缓慢下降。因为学习率很小，降幅不大是正常的。把SFT和DPO两个权重在同一组10个开放问题上的回答并排存进 `results/B/dpo_compare.md`，看DPO后的回答是否更完整、更礼貌。如果 `dpo_loss` 一下子掉到接近0，说明学习率太大或数据有问题，要停下来看。

### B3（可选）MiniMind的Agentic RL

这一步要额外下载约4GB的奖励模型 `internlm2-1_8b-reward`，放在 `$RUN/repos/internlm2-1_8b-reward`（脚本默认找 `../../internlm2-1_8b-reward`），还要下载 `agent_rl.jsonl`（82MB）。时间不够就跳过，阶段C做的是同类事情但更有分量。

```bash
cd $RUN/repos/minimind/trainer
torchrun --nproc_per_node 8 train_agent.py --from_weight $BASE --save_weight agent --from_resume 1 \
  2>&1 | tee $RUN/logs/B3_agent.log
cd .. && python eval_toolcall.py --weight agent
```

日志里的 `Reward`、`GrpStd`、`AvgLen` 都用 plot\_logs 画出来。`GrpStd` 接近0说明组内回答得分都一样，学不到东西。

### 常见问题

- `eval_llm.py --lora_weight` 报找不到文件：检查 `out/` 下的文件名，后缀是 `_768.pth`。
- DPO显存：会同时加载策略和参考两份模型，64M模型完全不是问题。
- 所有B阶段日志统一用 `plot_logs.py ... --out $RUN/results/B/<名字>` 画图。

## 阶段C Qwen2.5记忆Agent：基线、SFT、多轮GRPO

这是整份手册最重要的一步。之前玩具实验里GRPO没比SFT好，原因是任务太简单：约80%的组里8个回答全对，组内优势全是0，没有学习信号。这次用 `memhard.py` 的困难版任务。

### 困难版任务长什么样

- 记忆库里有6到14条干扰条目，只有一个工具 `memory_search`，每次返回最相似的3条，带记录日期。
- 用户问法和记忆里的类别名用不同说法（“住哪”对“城市”），第一次搜不到就要换词再搜。
- 40%的题有旧值和新值，要按日期取新的。
- 50%的题一次问两个属性，要都答对。
- 20%的题答案不在记忆里，但库里有个容易弄混的兄弟属性（问狗名时库里只有猫名），要说不知道。
- 测试集分两份：`test` 用训练时见过的说法，`test_heldout` 的类别名换成训练中从没出现的同义词（“常住地”“东家”“喵星人”）。
- 评分是规则判分：必须说出正确值，且不能同时提到同属性的其他值（把新旧值都列出来不得分）。

CPU上的自测：用知道所有同义词的规则策略得1.000，只用训练说法的示范轨迹在test上得0.933、在test\_heldout上只有0.517，只查一次就答的简单策略得0.589。所以这个任务能分出“背下训练说法”和“学会换词重搜”。

### C0 下载模型并测基线（约1小时）

```bash
source $RUN/.venv-rl/bin/activate && cd $RUN/runbook
for m in 1.5B 3B 7B; do
  huggingface-cli download Qwen/Qwen2.5-$m-Instruct --local-dir $RUN/models/Qwen2.5-$m-Instruct
done
# 三个模型各占一张卡并行评测：每份测试集500题，贪心1次 + 采样8次
i=0; for m in 1.5B 3B 7B; do
  CUDA_VISIBLE_DEVICES=$i nohup python eval_memhard.py --model $RUN/models/Qwen2.5-$m-Instruct \
    --n 500 --k 8 --out $RUN/results/C/C0_base_$m > $RUN/logs/C0_$m.log 2>&1 &
  i=$((i+1))
done; wait
```

每个输出目录里有 `eval.json`（两个测试集的 greedy\_pass@1、mean@8、pass@8、有信号的题比例、平均查询次数、错误归因）和逐题样本。“有信号的题比例”是8次采样里既有对又有错的题占多少，这是GRPO能不能学到东西的关键指标。

怎么选主模型：默认用 7B。如果7B在test上的贪心得分高于0.85，或者“有信号的题比例”低于20%，说明对它太简单，就换得分在0.3到0.7之间、信号比例最高的那个尺寸，或者把 `memhard.py` 里 `make_hard_item` 的 `n_distract` 调大、`p_two` 调高。如果7B得分低于0.15且错误大多是“没调用工具”或“格式错”，就先做C1的SFT再做GRPO（也就是C3）。选择理由写进 `results/C/README.md`。

### C1 SFT对照组：7B LoRA（约30分钟）

```bash
accelerate launch --config_file $TRL_CFG/multi_gpu.yaml sft_memhard.py \
  --model $RUN/models/Qwen2.5-7B-Instruct --lora_r 64 --per_device_bs 8 \
  --output_dir $RUN/out/C1_sft_lora 2>&1 | tee $RUN/logs/C1_sft.log
```

用的是规则生成的示范轨迹（3000条、2个epoch，只对assistant部分算loss）。DDP每卡放一份完整bf16权重，7B约15GB，H20完全放得下。训练完会自动合并成 `out/C1_sft_lora/merged/`，评测用这个目录。

### C2 GRPO主实验：7B全参 + ZeRO-3 + vLLM（约6到10小时）

```bash
accelerate launch --config_file $TRL_CFG/zero3.yaml train_grpo_memory.py \
  --model $RUN/models/Qwen2.5-7B-Instruct --task hard --use_vllm --vllm_sleep --bf16 --grad_ckpt \
  --per_device_bs 8 --grad_accum 4 --num_generations 8 --lr 1e-6 --max_steps 200 \
  --output_dir $RUN/out/C2_grpo 2>&1 | tee $RUN/logs/C2_grpo.log
```

参数为什么这样设：

- 每步 8卡×8×4 = 256条回答 = 32道题×每题8个回答。TRL要求这个乘积能被 `num_generations` 整除。
- 显存：7B全参的权重+梯度+Adam约122GB，ZeRO-3分到8卡每卡约15GB；vLLM同卡部署占 `--vllm_mem 0.3`（约29GB），`--vllm_sleep` 让它在训练时把显存让出来。`per_device_bs` 不要设16，那时一次前向的logits（16×约2500 token×15万词表）就要十几GB。
- H20算力低，大部分时间花在训练步，所以先跑前5步实测每步时间，再按“总时长不超过10小时”倒推 `--max_steps`。我的粗算是每步1.5到3分钟。
- `beta` 默认0（不加载参考模型），loss用DAPO，裁剪上下界0.2/0.28，截断的回答不算梯度。
- 每50步存一次断点，只留最近两个（一个约100GB）。断了重跑同一条命令，脚本会自动从最新的 `checkpoint-*` 续上。

如果C0里的busbw很低或者ZeRO-3报错调不通，备选方案是LoRA GRPO：把配置换成 `multi_gpu.yaml`，加 `--lora_r 64 --lr 1e-5`，训练完先合并LoRA再评测。用了备选方案要在结果里写明。

### C3 先SFT再GRPO（可选，约4小时）

和C2一样，只把 `--model` 换成 `$RUN/out/C1_sft_lora/merged`，`--max_steps 100`，`--output_dir $RUN/out/C3_sft_grpo`。这是工业里最常见的做法，用来回答“SFT热启动会不会让RL学得更快或更差”。

### C4 统一评测

```bash
i=0; for arm in base:$RUN/models/Qwen2.5-7B-Instruct sft:$RUN/out/C1_sft_lora/merged \
               grpo:$RUN/out/C2_grpo sft_grpo:$RUN/out/C3_sft_grpo; do
  name=${arm%%:*}; path=${arm#*:}; [ -d $path ] || continue
  CUDA_VISIBLE_DEVICES=$i nohup python eval_memhard.py --model $path --n 500 --k 8 \
    --out $RUN/results/C/C4_$name > $RUN/logs/C4_$name.log 2>&1 &
  i=$((i+1))
done; wait
python plot_logs.py $RUN/out/C2_grpo/train_log.csv --out $RUN/results/C/C2_curves
python plot_logs.py $RUN/out/C1_sft_lora/train_log.csv --out $RUN/results/C/C1_curves
```

评测前确认 `out/C2_grpo` 里有 `model.safetensors` 或分片的safetensors文件。如果只有 `global_step*` 目录，用断点里的 `zero_to_fp32.py` 合成完整权重。最后整理一张表：行是 base / SFT / GRPO / SFT→GRPO，列是 test和test\_heldout上的贪心得分、pass@8、平均查询次数。

### 要记录什么，怎样算好

TRL每步写进 `train_log.csv`，重点看这几列：

- `rewards/hard_task_reward/mean`：训练题得分，应该在前50到100步明显上升。
- `frac_reward_zero_std`：组内得分全一样的比例。开局应该在一半以下；如果一开始就是0.8，就是重演玩具实验的失败，要停下来换模型或加难度。
- `tools/call_frequency` 和 `completions/mean_length`：好的趋势是查询次数从约1次涨到需要的次数，而不是无限变长。
- `entropy`：很快降到接近0说明策略塌缩了，学习率减半重跑。

想验证的假设：SFT在test上分数高，但在test\_heldout上明显掉分，因为它背下了训练说法；GRPO在test\_heldout上掉得少，因为它学的是“搜不到就换词重搜”。这不一定会成立，不成立也如实记录，用错误归因解释为什么。

### 常见问题

- vLLM启动时OOM：把 `--vllm_mem` 降到0.25，或把 `--per_device_bs` 降到4、`--grad_accum` 升到8。
- vLLM和TRL版本不匹配：重新 `uv pip install "trl[vllm]"` 让它自己选版本，不要手动升vLLM。
- `tools/call_frequency` 一直是0：工具调用没被解析，打开 `log_completions` 看几条原始输出，确认是Qwen的 `<tool_call>` 格式。
- 奖励一直是0：用 `python memhard.py` 跑自测，确认规则策略得分1.0，再查模型输出。
- ZeRO-3下权重同步到vLLM卡住或NCCL超时：先换LoRA备选方案跑通，把报错原文存进 `results/C/issues.md`。

## 阶段D 在真实规模上重跑之前没复现的两个现象

之前玩具实验里有五个结论没做出来：GRPO不如SFT、MoE三种均衡方法差别在噪声内、MTP没收益、没出现R1式“顿悟”、KDA任务太简单。第一个由阶段C解决。这里重跑最值得的两个：MoE负载均衡和R1-Zero。MTP和KDA对算力要求更高、简历价值更低，这次不跑。

### D1 MoE负载均衡：有辅助损失 vs 没有（约1到2小时）

先给 `train_pretrain.py` 加一个参数，让辅助损失系数可以从命令行设（仓库里它是 `MiniMindConfig` 的 `router_aux_loss_coef`，默认5e-4，没有命令行参数）：

```bash
cd $RUN/repos/minimind/trainer && cp train_pretrain.py train_pretrain.py.orig
python - <<'EOF'
p = "train_pretrain.py"; s = open(p).read()
a = "parser.add_argument('--use_moe'"; b = "use_moe=bool(args.use_moe))"
assert s.count(a) == 1 and s.count(b) == 1, "仓库代码变了，手动改"
s = s.replace(a, "parser.add_argument('--aux_coef', default=5e-4, type=float)\n    " + a, 1)
s = s.replace(b, "use_moe=bool(args.use_moe), router_aux_loss_coef=args.aux_coef)", 1)
open(p, "w").write(s)
EOF
```

然后把8卡分成两半同时跑，用mini预训练数据。每边4卡×batch 32×累积2 = 256，和阶段A一样。两个种子各跑一遍，用来判断差异是否超过噪声：

```bash
for seed in 42 43; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 --master_port 29501 train_pretrain.py \
    --use_moe 1 --aux_coef 5e-4 --seed $seed --accumulation_steps 2 --max_seq_len 768 --epochs 1 \
    --save_weight moe_aux_s$seed --from_resume 1 > $RUN/logs/D1_aux_s$seed.log 2>&1 &
  CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node 4 --master_port 29502 train_pretrain.py \
    --use_moe 1 --aux_coef 0 --seed $seed --accumulation_steps 2 --max_seq_len 768 --epochs 1 \
    --save_weight moe_noaux_s$seed --from_resume 1 > $RUN/logs/D1_noaux_s$seed.log 2>&1 &
  wait
done

cd $RUN/repos/minimind
for w in moe_aux_s42 moe_aux_s43 moe_noaux_s42 moe_noaux_s43; do
  python $RUN/runbook/moe_probe.py --repo . --weight out/${w}_768_moe.pth \
    --data dataset/pretrain_t2t_mini.jsonl --skip 100000 --n 2000 --out $RUN/results/D/probe_$w.json
done
```

`moe_probe.py` 用预训练文本（`{"text": ...}` 格式）做前向，对每层输出四个专家的负载占比、最大负载/平均负载（1是完全均衡，4是全压在一个专家上）和路由熵（满值ln4≈1.386）。权重不是MoE时它会直接报错。这个脚本只在随机权重的假模型上测过，第一次跑先用 `--n 20` 确认输出正常。

好结果：有辅助损失的两次，各层最大/平均都接近1；没有的两次，至少有几层明显偏向某个专家，且两个种子的差距方向一致。同时比较两组的最终 `logits_loss`，看均衡有没有代价。不管结果如何都画一张“层×专家”的热力图（四个权重各一幅），存成 `results/D/moe_heatmap.png`。跑完把 `train_pretrain.py.orig` 恢复回去。

### D2 R1-Zero式推理RL：Qwen2.5-7B base + GSM8K（约5到8小时）

从base模型（不是Instruct）出发，只用规则奖励：答案对不对加格式分。观察准确率、回答长度和“反思词”（wait、重新检查之类）比例怎么变。

```bash
source $RUN/.venv-rl/bin/activate && cd $RUN/runbook
huggingface-cli download Qwen/Qwen2.5-7B --local-dir $RUN/models/Qwen2.5-7B
# GSM8K由 datasets 自动下载（openai/gsm8k，几MB）
CUDA_VISIBLE_DEVICES=0 python r1zero_grpo.py --model $RUN/models/Qwen2.5-7B --eval_only \
  --output_dir $RUN/results/D/D2_base 2>&1 | tee $RUN/logs/D2_eval_base.log
accelerate launch --config_file $TRL_CFG/zero3.yaml r1zero_grpo.py --model $RUN/models/Qwen2.5-7B \
  --use_vllm --per_device_bs 8 --grad_accum 4 --num_generations 8 --max_steps 200 \
  --output_dir $RUN/out/D2_r1zero 2>&1 | tee $RUN/logs/D2_train.log
CUDA_VISIBLE_DEVICES=0 python r1zero_grpo.py --model $RUN/out/D2_r1zero --eval_only \
  --output_dir $RUN/results/D/D2_after 2>&1 | tee $RUN/logs/D2_eval_after.log
python plot_logs.py $RUN/out/D2_r1zero/train_log.csv --out $RUN/results/D/D2_curves \
  --keys rewards/accuracy_reward/mean completions/mean_length rewards/reflection_rate/mean entropy
```

与阶段C一样，先看前5步的每步时间，再定 `--max_steps`。回答最长1536 token，比阶段C长，每步会更慢。这个脚本默认开了梯度检查点、vLLM休眠和 `log_completions`。

怎样算好：训练后的GSM8K测试集贪心准确率明显高于训练前，格式分很快涨满。长度和反思词比例是否上涨不保证：GSM8K对7B不算难，模型可能不需要更长的思考就能拿分。不管上不上涨都如实报告，并从 `log_completions` 里挑出训练开头和结尾的各两条回答对比，存进 `results/D/D2_samples.md`。

常见问题：格式分一直是0，是base模型不会收尾 `</answer>`，先看几条原始输出；准确率先涨后崩、回答充满重复，就把学习率降到5e-7重跑。显存不够时的处理同阶段C。

## 结果汇报与断点续跑

### SUMMARY.md 模板

GPU端的Claude最后按这个结构写 `results/SUMMARY.md`，每个数字都要能在 `results/` 里找到出处：

```markdown
# 8×H20 实跑总结（日期）
硬件：8×H20 96GB，互联 <topo结论>，all-reduce busbw <x> GB/s；软件：torch / transformers / trl / vllm / deepspeed 版本

## A MiniMind 预训练 + SFT
| 运行 | 数据 | 步数 | 用时 | 最终 logits_loss | 备注 |
图：pretrain/logits_loss.png、sft/loss.png；生成样例：eval_*.txt 摘 3 条
和README对比：曲线形状 / 最终loss 是否一致

## B LoRA / DPO
LoRA参数量和占比；lora_compare.md 里最能说明问题的 2 组对比；DPO 前后 dpo_loss 和样例

## C 记忆Agent
| 模型 | test 贪心 | test pass@8 | heldout 贪心 | heldout pass@8 | 平均查询次数 |
（base / SFT / GRPO / SFT→GRPO 四行）
训练曲线：reward、frac_reward_zero_std、tools/call_frequency
错误归因：GRPO 前后各类错误数量变化
假设「SFT 在 heldout 上掉分更多」是否成立

## D 复现
D1：4 个权重各层 max/mean 表 + 热力图 + 最终 logits_loss，两个种子是否一致
D2：GSM8K 贪心准确率 前→后，回答长度和反思词比例曲线，样例对比

## 意外与失败
每条：现象、原因（确定 / 猜测）、怎么处理的

## 能写进简历的结论
每条带真实数字，注明单次运行还是跨种子一致
```

### 断点续跑

断了就在同一个tmux窗口重跑同一条命令，下面是每类任务从哪里续：

- MiniMind（A、B、D1）：命令里都有 `--from_resume 1`，断点在 `repos/minimind/checkpoints/<save_weight>_768[_moe]_resume.pth`，卡数变了会自动换算step。
- TRL（C1、C2、C3、D2）：脚本启动时找 `output_dir` 里编号最大的 `checkpoint-*` 续上，每50步存一次。磁盘满了先删掉更早的 `checkpoint-*`，别删最新的。
- 评测（C0、C4、D2评测）：没有断点，直接重跑，单次几十分钟以内。
- 进度：看 `results/PROGRESS.md` 最后一行，就知道跑到哪了。

### 结果怎么用到简历

跑完把 `results/` 整个打包发回这里。最有分量的是阶段C那张四行对比表，一条好的写法是：在自建的多轮工具调用记忆任务上，用TRL GRPO对Qwen2.5-7B做全参RL（8卡ZeRO-3 + vLLM colocate），held-out同义词测试集上从X提升到Y，SFT基线只有Z，并用错误归因说明提升来自换词重搜。X、Y、Z等你的真实数字，结论不成立就换成你实际观察到的现象，面试里讲清楚为什么不成立同样有说服力。

## 给GPU端Claude Code的完整指令

把下面整段复制给GPU机器上的Claude Code。开跑前先在那台机器上 `mkdir -p ~/llm-gpu-runs/runbook`，把项目文件里 `gpu-runbook/code/` 下的所有文件和 `gpu-runbook/README.md`（这份手册的Markdown版）放进去。同一段指令也存在 `gpu-runbook/prompt.md`。

```text
你在一台单机 8×H20（每卡 96GB）的 GPU 服务器上工作。任务：按《GPU实跑手册》把四组 LLM 训练实验真实跑一遍，留下日志、曲线和指标，最后写一份总结。这些结果要当作真实的实验记录，所以数字必须是真跑出来的，失败也如实记录。

# 资料在哪
- 手册全文：$RUN/runbook/README.md（命令、参数、什么算好、常见问题都在里面，以它为准）。
- 阶段 C、D 的脚本：$RUN/runbook/ 下的 memagent.py、memhard.py、train_grpo_memory.py、sft_memhard.py、eval_memhard.py、r1zero_grpo.py、moe_probe.py、plot_logs.py、allreduce_test.py、tokenizer.json。
- 约定 RUN=~/llm-gpu-runs。如果我没放好这些文件，先问我要；我说拿不到，再按文末「脚本缺失时的规格」自己重写，并在 SUMMARY.md 里注明是重写的。
- 这些脚本只在 CPU 小模型上冒烟测试过，没在 GPU、vLLM、DeepSpeed、真 Qwen 上跑过。遇到 bug 就修，修了什么记进 results/<阶段>/issues.md。

# 开工前（只问我一次）
1. 检测硬件和环境：nvidia-smi、nvidia-smi topo -m、驱动和 CUDA 版本、df -h、free -g、nproc、能否访问 huggingface.co（不通就用 HF_ENDPOINT=https://hf-mirror.com）。结果存 results/0_env/。
2. 列一张清单给我确认：要建的两个 venv（.venv-mm、.venv-rl）和要装的 pip 包；要下载的东西和大小（MiniMind mini 数据约 3GB、小数据约 0.1GB、Qwen2.5-1.5B/3B/7B-Instruct 共约 24GB、Qwen2.5-7B base 约 15GB、GSM8K 几 MB；可选：MiniMind 完整数据 22.4GB、internlm2-1_8b-reward 约 4GB）；预计磁盘占用（建议留 500GB）和预计总时长。
3. 等我回复确认后再动手。

# 必须先问我的事（即使在跑的过程中）
- 任何单个超过约 20GB 的下载（例如 MiniMind 完整数据 22.4GB），哪怕开工时已经列过。
- 任何花钱的操作、注册或登录任何账号（包括 wandb、SwanLab、HF 写权限）、往外推送或上传（git push、上传模型或数据到 Hub、发到任何外部服务）。不要用 MiniMind 的 --use_wandb（它实际调用 SwanLab，需要账号）。
- 用 sudo、apt、改驱动、改系统设置、动 $RUN 以外的文件。pip 只装进 $RUN 下的两个 venv。
- 删除别人的文件或数据，或者删除 $RUN 下已完成实验的结果。
- 改评测判分逻辑（memhard.judge、eval 指标）。发现判分有 bug，先记录、再问我，不要为了好看改分数。

# 安全
- 不把任何 token、密钥、密码写进文件、日志、命令历史或 SUMMARY。需要 HF token 时让我自己在终端 export 或 huggingface-cli login。
- 不跳过、不删除评测题目来提高分数；不挑种子报最好的一次，报告所有跑过的种子。

# 怎么跑
- 顺序：阶段0 → A（先 mini，完整数据等我同意下载后再跑）→ B → C（C0 → C1 → C2 → 可选 C3 → C4）→ D（D1 → D2）。时间紧时优先级：A-mini、C、D2。
- 每个训练开一个 tmux 会话，输出 tee 到 $RUN/logs/<阶段>_<名字>.log；另开会话用 nvidia-smi dmon 记 GPU 利用率。
- 所有训练都要能断点续训：MiniMind 加 --from_resume 1；TRL 脚本会自动从 output_dir 里最新的 checkpoint-* 续上。断了就重跑同一条命令。
- 长任务先跑前 5 步（RL）或前 200 步（预训练）测速，按实测速度定 max_steps / epochs，让 C2 不超过约 10 小时、D2 不超过约 8 小时；把测速结果和决定写进 results/<阶段>/README.md。
- 一个步骤失败时自己排查，最多改 3 次；还不行就把报错原文、试过的办法写进 results/<阶段>/issues.md，跳到下一个不依赖它的步骤，最后在总结里说明。
- 每完成一个子步骤，往 results/PROGRESS.md 追加一行：时间、步骤、结果一句话、用时。

# 结果放哪
$RUN/results/
  0_env/        硬件、topo、all-reduce 带宽
  A/            data_stats.txt、eval_*.txt、pretrain/ 和 sft/ 下的曲线 PNG 与 metrics.csv
  B/            lora_compare.md、dpo_compare.md、曲线
  C/            C0_base_*/、C4_*/ 的 eval.json 和样本、C1/C2 曲线、README.md（选模型理由、测速）
  D/            probe_*.json、moe_heatmap.png、D2_base/、D2_after/、D2_curves/、D2_samples.md
  PROGRESS.md   时间线
  SUMMARY.md    最终总结
曲线统一用 runbook/plot_logs.py 画。

# 最后的 SUMMARY.md
按手册「结果汇报」一节的模板写：每个阶段一个小节，含实际命令、硬件用时、关键数字表格、图（相对路径引用 PNG）、和预期是否一致、意外和失败。最后一节「能写进简历的结论」，每条都带真实数字，标出哪些是单次运行、哪些跨种子一致。写完后告诉我 SUMMARY.md 的路径和最重要的三个数字。不要自己把结果发到任何地方。

# 脚本缺失时的规格（只在我确认拿不到 runbook 脚本时用）
- memhard.py：生成困难版记忆问答题。每题有 6~14 条干扰记忆（「类别：值（记于YYYY-MM）」），8 个属性（城市、公司、猫的名字、狗的名字、颜色、水果、专业、运动），每个属性有训练用同义说法和一套从没在训练里出现的 held-out 说法；40% 有新旧两个值要取新的；50% 一次问两个属性；20% 答案不在库里但有易混的兄弟属性（问狗名库里只有猫名），要回答不知道。工具 memory_search(query) 返回最相似的 3 条，相似度低于 0.25 返回空。judge：说出正确值且不提同属性其他值得分，组合题两个属性取平均，判前先去掉另一个属性的答案防止子串误判。
- train_grpo_memory.py：TRL GRPOTrainer + environment_factory（公开方法 memory_search 作为工具，reset 接收数据集列），奖励=judge 分数；loss_type dapo、beta 0、scale_rewards group、epsilon 0.2/0.28、colocate vLLM 带 sleep mode；每步把日志写进 output_dir/train_log.csv；自动续训。
- sft_memhard.py：用知道同义词的规则策略生成多轮 tool_calls 示范轨迹（只用训练说法），TRL SFTTrainer、assistant_only_loss、LoRA 时训练完合并到 merged/。
- eval_memhard.py：vLLM 多轮 rollout（最多 5 轮，解析 <tool_call>{json}</tool_call>），test（seed 777）和 test_heldout（seed 778）各 500 题，输出贪心 pass@1、mean@k、pass@k、有信号题比例（k 次里有对有错）、平均查询次数、贪心错误归因。
- r1zero_grpo.py：R1-Zero 模板（以 "Assistant: <think>" 结尾），GSM8K，奖励=答案正确 1 分 + 格式 0.5 分，反思词比例只记录；--eval_only 做测试集贪心评测并写 eval.json。
- moe_probe.py：加载 MiniMind MoE 权重，hook 每层 MOEFeedForward，逐条文本统计每个专家被选中次数，输出负载占比、最大/平均、路由熵。
```
