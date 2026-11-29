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
