# 第二轮实验包：按第一轮的 8 条问题改过的配置和脚本

第一轮在 8×H20 上跑完后，列出了 8 处要改的地方。这个目录把每一处都落成了能直接跑的脚本和配置。

用法有两种：
- 自己跑：把整个 `round2/` 拷到 GPU 机器的 `$RUN/runbook/r2/`，按 `configs/00_setup.sh → A → B → C → D1 → D2` 的顺序执行。
- 交给 GPU 机器上的 Claude Code：把 `prompt.md` 整段粘过去。它会先列清单问你，你确认后才开跑，最后按第一轮的格式交回总结。

第二轮不需要新下载任何东西。用到的 MiniMind 数据、Qwen2.5-7B、Qwen2.5-7B-Instruct、GSM8K，第一轮都已下载。

## 哪些跑过，哪些没跑过

**全部没在 GPU 上跑过。** 下面这些只在本地 CPU 上用小模型做过冒烟测试，证明代码能走通、指标能算出来，不代表数字。

- MiniMind 侧用的是 hidden 64、2 层的小权重和玩具数据。测过的有：
  - 补丁脚本
  - DPO 新日志的 6 个诊断量
  - LoRA 训练和加载检查（包括故意挂错 rank 时会报错）
  - 混合数据生成、留出集 loss
  - MoE 带 `--aux_coef` 预训练、探针和多种子汇总
- Qwen 侧用的是教程里 hidden 256、4 层的小 Qwen2，走 HF generate，没用 vLLM 和 DeepSpeed：
  - 记忆任务自检
  - 轻量 SFT → 筛题 → GRPO 3 步 → 评测，GRPO 里工具调用确实执行了，三项奖励都有值
  - GSM8K 严格判分单测、筛题、训练 2 步、评测
- 没测过的：
  - vLLM 后端（`VLLMGen`、`gsm8k_v2.Gen`）
  - ZeRO-3 存盘和分段续接
  - 8 卡 torchrun 和 accelerate
  - 真 Qwen2.5 的 Hermes 工具调用模板
  - `configs/*.sh` 的整体执行。语法检查过，关键分支用假文件走过一遍。

所有用时都是**估计**，依据是第一轮的实测速度。

## 八处修改

每一处都写了：改了什么、为什么、该看哪个指标往哪个方向动。

### 1. DPO（`B_dpo_lora.sh` 的 B-1）

| 参数 | 第一轮 | 第二轮 |
|---|---|---|
| 学习率 | 4e-8 | 5e-7、1e-6 两组 |
| beta | 0.15 | 0.1（另留一组 5e-7 / 0.15 对照） |
| 预热 | 无 | 5% |
| 日志 | 每 100 步，只有 dpo_loss | 每 10 步，加 6 个诊断量 |

为什么改：4e-8 太小，第一轮 537 步下来回答几乎没变，也看不出是没学到还是学歪了。

新日志来自 `trainer/train_dpo_r2.py`，由补丁从官方脚本生成，原文件不动。6 个诊断量是 8 卡平均：
- `chosen_logp` / `rejected_logp`：策略模型在好回答和差回答上的每 token 对数概率
- `chosen_reward` / `rejected_reward`：DPO 的隐式奖励
- `margin`：两者之差
- `reward_acc`：margin > 0 的比例

该看：
- `margin` 稳定上涨，`reward_acc` 从 0.5 往上走（到 0.65 以上算学到了）。
- 留意 `chosen_logp`：如果它和 `rejected_logp` 一起大幅下降，说明模型在压低所有回答的概率，而不是偏向好回答。这时选更小的学习率那组。
- 统一评测里 DPO 题的回答更完整；`rep4`（重复度）不升；通用题不变差。

### 2. 身份 LoRA（B-2）

| 参数 | 第一轮 | 第二轮 |
|---|---|---|
| epoch | 10 | 30 |
| batch | 32 | 16 |
| 学习率 | 1e-4 | 2e-4、5e-4 两组 |
| 最大长度 | 340 | 512 |
| 数据 | 91 行 | 91 行 + 28 条「谁开发了你」类改写题 |

为什么改：91 行除以 batch 32 只有 3 步一个 epoch，10 个 epoch 一共 30 步，loss 只从 1.93 降到 1.88，`sft_full` 依旧答「阿里云」。

改写题由 `make_lora_mix.py` 生成。评测题不会进训练集，脚本会检查。

加载检查：评测前先跑，比较挂 LoRA 前后同一输入的 logits，并统计文件里的 LoRA 张量数、实际挂上的模块数、B 矩阵非零的模块数。任何一项不对就直接报错。原因是 MiniMind 的 `load_lora` 用 `strict=False`，键名对不上时会悄悄什么都不加载。

该看：
- 训练 loss 明显低于第一轮的 1.88。
- `adapter_check.json` 全部通过。
- 身份题的「身份正确率」上升，「错报厂商率」（回答里出现阿里、通义、Qwen、OpenAI 等）降到 0。
- 通用题不变差。

### 3. 医疗 LoRA 混数据（B-3）

| 参数 | 第一轮 | 第二轮 |
|---|---|---|
| 数据 | 纯医疗 25,276 行 | 医疗 + 15% 通用 SFT 对话 + 身份数据重复 5 次，打乱 |
| 学习率 | 1e-4 | 5e-5 |
| epoch | 10 | 5 |
| 最大长度 | 340 | 512 |

为什么改：纯医疗数据 10 个 epoch 会把通用能力和身份冲掉。

该看：
- 和第一轮的 `med_r1` 比，`medmix` 的身份正确率接近 `sft`，通用题不再答成医疗口吻。
- 医疗题只看风格有没有迁移过去（更像医生的说法、结构）。64M 的模型不可能在医学上答对，不评对错。

### 4. 统一解码（B-4，`configs/eval_decoding.json`）

所有 MiniMind 模型共用一份解码参数：
- temperature 0.7、top_p 0.9、top_k 0
- repetition_penalty 1.15（第一轮 `eval_llm.py` 写死为 1）
- 最多 512 个新 token
- 每道题的种子固定为「基础种子 + 题号」，每个模型都一样

第一轮的权重（`dpo`、`lora_identity`、`lora_medical`）也用这份参数重评，作为对照。

为什么改：第一轮几个模型的回答长度不同、重复不同，分不清是模型变了还是解码在起作用。

该看：所有模型的 `hit_cap`（撞到 512 上限的比例）和 `rep4` 下降。各模型之间的差别只来自权重。改了这个文件就要全部重评。

### 5. 预训练长度对齐（`A_seqlen.sh`）

为什么改：第一轮 mini 用 `max_seq_len` 768，full 用 380，两条训练 loss 不能直接比。截断长度不同，被算进 loss 的 token 就不同。

两步：
- A-2：按 full 的长度 380 重跑一次 mini 预训练，得到 `pretrain_mini_s380`。其余设置和第一轮 A1 一样。
- A-1：`eval_ppl.py` 在同一份留出文本上，分别用 380 和 768 两个长度，给 `pretrain_mini`、`pretrain_mini_s380`、`pretrain_full` 算平均每 token loss。
  - 留出文本取完整数据的末尾 2000 条，去掉在 mini 数据里出现过的。
  - 注意：full 训练时见过这些文本一次，报告里要写明。

该看：
- 同一长度下，full 应低于两个 mini（第一轮 full 每个 epoch 的样本数约是 mini 的 6 到 7 倍）。
- `pretrain_mini_s380` 和 `pretrain_mini` 在 L=380 上应该接近。差得多，说明第一轮的差距主要来自长度，不是数据。

### 6. 记忆 Agent 重做（`C_memory.sh`，代码在 `code/rl/`）

第一轮的问题：
- SFT 把训练里的说法背得滚瓜烂熟：test 100%，held-out 只有 18.5%。
- 采样几乎没有多样性，GRPO 的组内零方差约 90%，学不到东西。
- GRPO 前后 held-out 一模一样。

新任务 `memhard_v2.py`：
- 键名池和问法池都分成训练用和留出用，两边完全不重叠。
- 另有一组通用短词，只给规则策略用，用来证明留出集是能做的。
- 新旧两条记录用同一个键名，必须按日期取新的。
- 自检结果（答案分）：

  | 策略 | test_id | test_heldout |
  |---|---|---|
  | 通用短词规则策略 | 0.97 | 1.0 |
  | 只会训练池键名的策略 | 1.0 | 0.32 |
  | 只查一次就答 | 0.61 | 0.13 |
  | SFT 示范轨迹 | 1.0 | 0.10 |

  所以 held-out 能区分「背下训练说法」和「学会换词重搜」。

改动：

| 环节 | 第一轮 | 第二轮 |
|---|---|---|
| SFT | 3000 条、2 个 epoch、LoRA r64、lr 1e-4 | 600 条、1 个 epoch、r16、lr 5e-5，示范里换词顺序随机 |
| 训练题 | 现场随机生成 | `filter_memory.py` 先用 SFT 模型对 12000 题各采 8 次，只留 8 次总奖励不全相同、且没有 8 次全对的题 |
| 奖励 | 全对 1，否则 0 | 答案部分分 0.7 + 检索分 0.2 + 格式分 0.1 |
| beta | 0 | 0.02（脚本参数，建议 0.01 到 0.04） |
| 工具调用轮数 | 最多 4 | 最多 6 |

SFT 减量是为了留住探索空间。检索分的意思是：最新的正确记录有没有出现在某次工具返回里；拒答题至少换过 2 个不同的词才放弃。

评测 `eval_memhard_v2.py`：
- 对比 base、第一轮 SFT（权重还在的话）、轻量 SFT、轻量 SFT→GRPO 四个模型。
- 两个分割各 500 题，测试题和训练题按签名去重。
- 解码：贪心 1 次 + 温度 1.0 采样 8 次。

该看：
- **主指标是 test_heldout 的 `answer_greedy`**：GRPO 后应高于轻量 SFT。
- 训练中 `frac_reward_zero_std` 应远低于第一轮的约 0.9。
- held-out 上的平均查询次数和不同查询词数上升。
- 两个分割的差距缩小。
- 也可能不涨，这本身就是结论。留出键名训练里从没出现，模型只能靠自己想到换通用说法。

### 7. MoE 多种子（`D1_moe.sh`）

改动：
- 辅助损失系数从两档改成四档：{0, 5e-4, 1e-3, 1e-2}，每档 3 个种子（42/43/44）。
- 第一轮的 0 和 5e-4 已有 s42、s43，复用，只补 s44。1e-3、1e-2 三个种子都新跑。
- 12 个权重用同一个探针重测。
- `moe_aggregate.py` 按系数报 mean±std，并给出相对 coef=0 的 Welch t 和「同种子下更均衡的次数」。

为什么改：第一轮每档只有两个种子，差异和噪声分不开。

该看：
- 系数越大，层均和最差层的 max/mean 越接近 1，路由熵越接近 ln4≈1.386。
- 1e-3 的 loss 代价应很小，1e-2 可能看得出来。
- 只有 3 个种子，t 检验只作参考，以 mean±std 和逐种子方向为准。

### 8. GSM8K（`D2_gsm8k.sh`）

**严格判分**（`gsm8k_v2.py`）：
- 整段必须是「思考 `</think>` `<answer>…</answer>`」，答案后面不能有别的内容，且 answer 里最后一个数等于标准答案，才算对。
- 训练奖励改为：严格正确 1.0 + 格式 0.2。第一轮是宽松正确 1.0 + 格式 0.5。
- 评测同时报四个数：
  - `strict_acc`
  - `lenient_acc`：第一轮的判法
  - `format_pass`：格式通过率
  - `acc_given_format`：格式正确的回答里的正确率

为什么改判分：第一轮 base 的格式通过率只有 87.79%，GRPO 后到 100%；准确率 86.35% → 89.84%，这 3.5 个点里有多少只是格式学会了，分不开。

D2-0 先用新判分重评 base 和第一轮 D2 的权重，不训练就能回答这个问题。

**动态采样**：TRL 1.19 没有内置 DAPO 的「整组同分就丢掉重采」，所以按段做：
1. 用当前模型在 GSM8K train 上每题采 8 次（`gsm8k_filter.py`），只留 0 < 严格答对次数 < 8 的题。
2. 从当前模型训一段（最多 40 步）。
3. 换新模型重新筛，最多 5 段、共 200 步。

学习率改成常数 1e-6，每段预热 5 步。第一轮是余弦衰减，后半程 lr 只剩 1e-8 量级。

已知代价：每段重新开优化器（Adam 状态清零），每段存一份约 15GB 的完整权重。

该看：
- D2-0：第一轮 D2 和 base 的 `acc_given_format` 差多少。这才是「会不会做题」的提升。
- 训练中 `frac_reward_zero_std` 应远低于第一轮后半程的约 0.86。
- 动态采样后 `strict_acc` 和 `acc_given_format` 都高于 base 和第一轮 D2。

「更难的题」没有做。`gsm8k_filter.py --train_file` 留了接口，传入每行带 question 和 answer（单个数字）的 jsonl 就行，但要先找数据、下载，算新的一步。

## 文件

```
round2/
  README.md              本文件
  prompt.md              粘给 GPU 机器上 Claude Code 的提示词
  configs/
    common.sh            路径约定（RUN、R2、MM、RES、LOGS）和两个小函数
    00_setup.sh          打补丁、版本检查、记忆任务自检、判分单测
    A_seqlen.sh          修改 5
    B_dpo_lora.sh        修改 1~4
    C_memory.sh          修改 6
    D1_moe.sh            修改 7
    D2_gsm8k.sh          修改 8
    eval_decoding.json   MiniMind 统一解码参数
  code/mm/               MiniMind 侧：patch_minimind_r2、eval_minimind_r2、make_lora_mix、eval_ppl、
                         moe_probe、moe_aggregate、plot_logs
  code/rl/               Qwen 侧：memhard_v2、rollout_v2、eval_memhard_v2、filter_memory、sft_memhard_v2、
                         train_grpo_memory_v2、gsm8k_v2、gsm8k_filter、r1zero_v2、csvlog、plot_logs、
                         memagent.py 和 tokenizer.json（只给 CPU 小模型冒烟测试用）
```

第二轮代码是自包含的，不 import 第一轮 runbook 里的任何脚本。第一轮 GPU 端按规格重写过一些脚本，两边不要混用。

## 用时估计（未在 GPU 上跑过）

| 阶段 | 估计 | 依据 |
|---|---|---|
| 00 准备 | 5 分钟 | |
| A | 30 到 45 分钟 | 第一轮 mini@768 预训练 27.8 分钟 |
| B | 1 到 1.5 小时 | 第一轮 DPO 2.9 分钟，LoRA 2 到 3 分钟；统一评测占大头 |
| C | 3 到 5 小时 | 第一轮 LoRA GRPO 13 到 16 秒/步，这次最多 6 轮工具调用 |
| D1 | 约 3 小时 | 第一轮每次 4 卡 34.5 分钟，8 次新运行两两并行 |
| D2 | 4 到 6 小时 | 第一轮全参 46 秒/步，5 段 × 40 步，加每段筛题 |

合计约 12 到 16 小时。磁盘新增约 120GB，主要是 D2 五段权重和 C 的两份合并权重。
