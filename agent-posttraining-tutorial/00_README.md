# Agent 后训练实战：用 GRPO 训练一个会读写长期记忆的 Agent

这是 MiniMind 教程（`../minimind-tutorial/`）的续篇。MiniMind 第 6 章讲的是**单轮** GRPO；这一套讲**多轮、带工具调用、带跨会话状态**的 Agent RL，也就是你 2 月要做的项目的技术底座。

所有 notebook 都已经在 CPU 上执行过，输出和图都保存在里面，可以直接读；也可以自己重跑。

## 章节

| 文件 | 内容 | 本环境里跑出的关键结果 |
|---|---|---|
| `01_任务设计_记忆环境与工具调用.ipynb` | 相关工作；把记忆 Agent 形式化成「多段独立会话 + 跨会话记忆库」；玩具世界；记忆库与检索；Hermes 工具调用格式在 token 层面长什么样；按段拼 token 和 loss mask；解析；奖励设计；用脚本策略检验奖励 | 脚本策略检验奖励：示范策略约 1.0，「只拒答」0.16，「不用记忆」0.07，说明奖励的排序符合直觉 |
| `02_数据构造与SFT热启动.ipynb` | 为什么要热启动；4.6M 参数的小 Qwen2；造 SFT 数据（故意少给拒答样本）；手写 SFT 训练循环；错误分类；用 TRL `SFTTrainer` 做同样的事和 Arrow 的坑；换成真实模型 | SFT 1500 步（CPU 约 27 分钟）后会话奖励 0.951（写入 F1 0.942、查询 0.962、拒答 0.950），端到端 0.947；TRL 算出的 assistant mask 与手写版 200/200 一致 |
| `03_GRPO多轮工具调用_从零实现.ipynb` | GRPO vs PPO 回顾；多轮 rollout；组内优势；逐 token 损失（clip-higher、k3 KL、按 token 平均）；训练循环；主实验；超参表；三个实验：不热启动、奖励被钻空子、只用下游问答奖励训练写入 | GRPO 100 步：贪心评测 0.951→0.953 基本持平，采样奖励 0.922→0.948；约 80% 的组 8 条全对、没有梯度。不热启动直接 RL 学不到东西；奖励漏洞在这个小模型上没被探索出来（写明了原因）；下游问答奖励训练写入：端到端 0.947→0.960 |
| `04_TRL_GRPOTrainer实战与扩展.ipynb` | TRL vs verl 怎么选；`environment_factory` 环境类；数据集与奖励函数；`GRPOConfig` 逐项解释；CPU 跑通并核对 TRL 的 tool mask；独立训练脚本；放大到 Qwen2.5-1.5B / 7B LoRA；verl 对照写法 | TRL `GRPOTrainer` + `environment_factory` 在 CPU 上跑了 20 步（每步 2～4 秒），TRL 的 tool_mask 和手写规则一致 |
| `05_评估_常见坑与项目规划.ipynb` | 分条件评估；pass@1 与 pass@k；错误归因（写/查/答）；常见坑清单；从玩具任务到真实数据；2～4 月计划、简历条目、面试题 | 四种条件下 SFT 和 GRPO 差距都在 ±2 个点内（属于噪声）；GRPO 消除了「查到了但答错」这类错误，但「更长」条件下「写错值」变多；pass@8 两者都是 0.967 |

每章末尾有练习和面试题（点开看参考答案）。

## 其他文件

- `memagent.py`：所有 notebook 共用的代码（环境、数据、渲染、rollout、奖励、评测、GRPO），各章会逐段讲解。
- `train_grpo_memory.py`：第 4 章整理出的 TRL 训练脚本，`--tiny` 跑教程里的小模型，去掉 `--tiny` 换成 Qwen2.5 就是 GPU 版。
- `tokenizer.json`：MiniMind 的分词器（6400 词表，自带 `<tool_call>` 等特殊 token）。
- `ckpt/sft`、`ckpt/grpo`：第 2、3 章训练出的小模型，后面几章直接加载。

## 怎么跑

```bash
pip install torch transformers trl datasets peft matplotlib jupyter
cd agent-posttraining-tutorial
jupyter lab      # 按 01 → 05 的顺序打开运行
```

- 全部只需要 CPU（4 核、16GB 内存够用）。最慢的是第 2 章的 SFT（约 30 分钟）和第 3 章（约 30 分钟），这两个单元都标了 ⏱，跑过一次以后后面的章节直接加载 `ckpt/`。
- 标了「需要 GPU」的代码块（第 2、4 章的真实模型配置、vLLM、LoRA、verl）**没有在本环境运行**，只给了配置和估算。

## 哪些没有验证

- **真实模型一个都没跑。** 本环境访问不了 Hugging Face（下载模型返回 403），所以所有实验用的是从头训练的 4.6M 参数小模型。Qwen2.5-0.5B/1.5B/7B 的配置、学习率、显存和时间都是估算。
- **verl 没有运行**，第 4 章的 verl 配置键是对着 `verl==0.9.0` 源码核对的。
- **vLLM、LoRA 训练、多卡没有运行。** `train_grpo_memory.py` 只在 `--tiny` 模式下跑过 2 步。
- 第 1、5 章提到的论文和基准（Search-R1、Memory-R1、MEM1、LoCoMo、LongMemEval、Mem0 等）我没有逐一核对最新版本，引用前请看原文。
- 小模型的数字（奖励、正确率）只用来说明现象，换模型、换随机种子会变；每个结论都附了怎么判断的说明，以你自己跑出的为准。

## 环境版本

Python 3.13，torch 2.15.0（CPU 运行），transformers 5.24.1，trl 1.19.0，datasets 5.2.0，peft 0.22.0，accelerate 1.16.0，matplotlib 3.11.2。

## 设计上的几个取舍（读的时候会看到）

1. **精简 chat template**：官方 Qwen2.5 模板一个 prompt 约 490 token，我们换成每个工具一行的精简版（约 205 token），对话轮次和 `<tool_call>` / `<tool_response>` 格式不变，TRL 照样能解析。换真实模型时用官方模板。
2. **训练和测试用同一组取值**：从头训练的小模型没见过的字词嵌入是随机的，测「没见过的取值」没有意义；真实模型应该测（第 1 章有说明）。
3. **SFT 数据故意少给拒答样本（3%）**：本来想留一个让 RL 去修的缺口，结果 3% 的示范就够模型学会拒答了。这个「失败」本身也写进了第 2 章：规则简单的行为少量示范就够。

## 最重要的一个结论

在这个玩具任务上，**GRPO 几乎没有提升 SFT 模型**，教程里如实保留了这个结果，并用它讲清楚 RL 什么时候有用：SFT 后剩下的错误大多是确定性的（同一个值 8 次都抄错），组内没有差异就没有梯度；RL 能修的是「有时对有时错」的那部分（第 5 章的错误归因里，「查到了但答错」被 GRPO 清零了）。
做真实项目时，先测 SFT 模型的 pass@k，挑有时对有时错的题来训，这比调 RL 超参数重要得多。
