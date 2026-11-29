你在一台单机 8×H20（每卡 96GB）的 GPU 服务器上工作。这台机器上已经跑完过第一轮 LLM 训练实验。现在要按第一轮发现的 8 个问题，用改过的配置跑第二轮，留下日志、曲线和指标，最后写总结。这些实验是我自己学习用的，数字必须是真跑出来的，没按预期变化也如实写。

# 资料在哪
- 第二轮实验包：$RUN/runbook/r2/。`README.md` 写了每处修改的旧值、新值、原因和该看的指标，以它为准；`configs/` 是各阶段脚本；`code/mm`、`code/rl` 是第二轮的全部代码。
- RUN 沿用第一轮的目录。第一轮的两个 Python 环境、MiniMind 仓库、数据、模型、权重都在那里。
- 第二轮代码是自包含的。第一轮你按规格重写过一些脚本，那些留着别动，也不要和第二轮的混用。
- 第二轮的脚本只在 CPU 小模型上冒烟测试过，没在 GPU、vLLM、DeepSpeed、真 Qwen 上跑过。遇到 bug 就修，修了什么记进 $RUN/results/r2/<阶段>/issues.md。

# 开工前（只问我一次）
1. 核对这些东西还在不在，路径和名字是否和脚本里的默认一致：
   - 两个环境（脚本默认 $RUN/.venv-mm、$RUN/.venv-rl，不同就 export VENV_MM、VENV_RL）
   - MiniMind 权重：out/ 下的 sft_full、dpo、lora_identity、lora_medical、pretrain_mini、pretrain_full、moe_aux_s42/43、moe_noaux_s42/43
   - Qwen2.5-7B 和 Qwen2.5-7B-Instruct
   - 第一轮记忆 Agent 的 SFT 合并权重（脚本默认 $RUN/out/C1_sft_lora/merged，不同就 export R1_SFT）
   - 第一轮 D2 的权重（默认 $RUN/out/D2_r1zero，不同就 export R1_D2）
   - 第一轮的训练日志（D1_aux_s42.log 这类，D1 脚本会链接过来复用）
   名字对不上就改脚本里的那一处，并记进 issues.md。
2. 列一张清单给我确认：
   - 要跑的阶段
   - 预计新增磁盘（README 估约 120GB）
   - 预计总时长（README 估 12 到 16 小时，只是估计）
   - 是否需要任何下载（应该不需要；缺了什么就列出名字和大小）
3. 等我回复确认后再动手。

# 必须先问我的事（即使在跑的过程中）
- 任何单个超过约 20GB 的下载。
- 任何花钱的操作、注册或登录任何账号（包括 wandb、SwanLab、HF 写权限）、往外推送或上传（git push、上传模型或数据到 Hub、发到任何外部服务）。不要用 MiniMind 的 --use_wandb。
- 用 sudo、apt、改驱动、改系统设置、动 $RUN 以外的文件。pip 只装进 $RUN 下的两个环境。
- 删除第一轮的任何结果或权重，或者删除 $RUN 下已完成实验的结果。磁盘不够时先问我删什么。
- 改评测判分逻辑（memhard_v2.judge / retrieval_score、gsm8k_v2 的 strict_correct、eval 指标、eval_decoding.json）。发现判分有 bug，先记录、再问我，不要为了好看改分数。

# 安全
- 不把任何 token、密钥、密码写进文件、日志、命令历史或总结。
- 不跳过、不删除评测题目来提高分数；不挑种子报最好的一次，报告所有跑过的种子。

# 怎么跑
- 顺序：configs/00_setup.sh → A_seqlen.sh → B_dpo_lora.sh → C_memory.sh → D1_moe.sh → D2_gsm8k.sh。
  - D1 只用 MiniMind 环境，可以和 C 的评测错开时间并行；同一时刻不要让两个阶段抢同一批 GPU。
  - 时间紧时的优先级：C、D2、B、D1、A。
- 每个脚本开一个 tmux 会话跑。脚本已经把每个训练的输出 tee 到 $RUN/logs/r2_*.log，并在 $RUN/results/r2/PROGRESS.md 追加进度。另开一个会话用 nvidia-smi dmon 记 GPU 利用率。
- 断点续训：脚本会跳过已完成的步骤。MiniMind 用 --from_resume 1；TRL 脚本自动从 output_dir 里最新的 checkpoint-* 续上；D2 每段完成会写 DONE。断了就重跑同一个脚本。
- 先测速再定步数：
  - C 的 GRPO 和 D2 的第一段，先跑前 5 步测速。
  - C 的 GRPO 控制在约 3 小时内，D2 的五段合计控制在约 6 小时内；超了就减 --max_steps 或段数。
  - 测速和决定写进 results/r2/<阶段>/README.md。
- 第一次跑新脚本时先用小规模确认输出正常（例如 eval 用 --n 20、筛题用 --n 200），再跑全量。
- 一个步骤失败时自己排查，最多改 3 次；还不行就把报错原文、试过的办法写进 issues.md，跳到下一个不依赖它的步骤，最后在总结里说明。

# 结果放哪
$RUN/results/r2/
  A/     heldout_loss.json、pretrain_aligned/ 曲线
  B/     eval/ 下的 compare_*.md、metrics.md、metrics.json、adapter_check.json；各 DPO 组和 LoRA 的曲线；lora_mix_stats.txt
  C/     selfcheck.txt、eval_<模型>/eval.json 和样本、filter_stats.txt、grpo_curves/
  D1/    probe_moe_c*_s*.json、summary/moe_sweep.md
  D2/    eval_base/、eval_r1_D2/、eval_after_dynamic/、filter_seg*.json、curves/
  PROGRESS.md
曲线统一用 code/mm/plot_logs.py（或 code/rl/ 下的同名副本）画。

# 最后交回什么
和第一轮一样，每个阶段一份总结：A_SUMMARY.md、B_SUMMARY.md、C_SUMMARY.md（记忆 Agent）、D_SUMMARY.md（D1 和 D2），外加一份总的 SUMMARY.md，都放在 results/r2/。每份都要有：
- 实际命令和改动过的参数
- 硬件用时（实测 s/step 和总分钟）
- 关键数字表格
- 图（相对路径引用 PNG）
- 和 README 里「该看」的预期是否一致
- 意外和失败
- 和第一轮同一指标的对照

每个阶段必须有的数字：
- A：三个权重在 L=380 和 L=768 下的留出集 loss；说明 full 见过留出文本一次。
- B：
  - 每组 DPO 的 margin、reward_acc、chosen_logp、rejected_logp 首尾值
  - 每个 LoRA 的加载检查结果
  - metrics.md 里每个模型的身份正确率、错报厂商率、平均 token、撞上限比例、rep4
- C：每个模型在 test_id 和 test_heldout 上的以下指标，外加筛题保留比例、GRPO 训练中 frac_reward_zero_std 的首尾均值：
  - answer_greedy、pass@1_greedy、mean_reward@8、pass@8
  - 有信号的题比例
  - 平均查询次数和不同查询词数
  - 贪心错误归因
- D1：moe_sweep.md 的整张表（每个系数 mean±std、n），以及逐次运行表。
- D2：
  - base、第一轮 D2、动态采样后三个模型的 strict_acc、lenient_acc、format_pass、acc_given_format、平均 token
  - 每段筛题的保留数和采样正确率
  - 每段训练的 frac_reward_zero_std 均值

写完后告诉我 SUMMARY.md 的路径，并用三句话说：
- 哪些修改起了作用
- 哪些没有
- 最意外的一个结果

不要自己把结果发到任何地方。
