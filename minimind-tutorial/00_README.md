# MiniMind 大模型训练全流程可视化教程

对照仓库：<https://github.com/jingyaogong/minimind>，基于提交 `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`（2026-11-26）。
教程里贴出的源码都来自这个提交；仓库以后更新时，行号和细节可能对不上。

## 怎么用

按顺序打开下面 7 个 notebook。每章都是：理论（带公式）→ 官方源码逐段讲解 → 能在 CPU 上跑的小实验 → 可视化 → 练习 → 面试题（附参考答案）。
所有 notebook 都已经跑过，输出和图都保存在文件里，不运行也能直接看。

| 章 | 文件 | 内容 | 本次运行的关键结果 |
|---|---|---|---|
| 0 | `00_环境_PyTorch基础_Tokenizer.ipynb` | Tensor、autograd、nn.Module、Dataset/DataLoader、优化器、混合精度；BPE tokenizer 与 chat template | |
| 1 | `01_模型结构逐行精读.ipynb` | RMSNorm、RoPE/YaRN、GQA、QK-Norm、SwiGLU、MoE、权重共享、参数量计算、KV cache 生成 | 官方 768×8 配置约 63.9M 参数 |
| 2 | `02_预训练.ipynb` | PretrainDataset、shift 与交叉熵、学习率调度、梯度累积/裁剪、断点续训、DDP | 玩具模型困惑度 2.43，注意力热力图 |
| 3 | `03_SFT监督微调.ipynb` | 只在 assistant 回答上算 loss、两种数据增强、截断的坑 | 加法严格正确率 0% → 66% |
| 4 | `04_LoRA.ipynb` | 低秩分解、初始化、只挂方阵、保存/加载/合并、ΔW 的奇异值 | 只训 0.5% 参数，减法 0% → 84%；拔掉 adapter 加法能力原样恢复 |
| 5 | `05_DPO直接偏好优化.ipynb` | 从 RLHF 目标推出 DPO、DPODataset、dpo_loss | 用模型自己的错误造偏好对：66% → 84%；学习率大了会学崩；和继续 SFT 的对照 |
| 6 | `06_强化学习_PPO_GRPO.ipynb` | 策略梯度与基线、PPO clip/GAE/Critic/KL 估计器、GRPO/CISPO、奖励设计 | GRPO：66% → 92%；学习率过大时梯度消失 |

## 玩具世界

为了在 CPU 上几分钟跑完，所有实验用同一个小任务：**一位数加法问答**（「3+4等于多少？」→「3+4=7」），评测要求输出完全等于 `a+b=c`。
模型是 MiniMind 同一套结构缩小版（hidden 128、4 层，约 170 万参数），tokenizer 用官方的 `tokenizer.json`。
数据由 `mm_lite.make_toy_data()` 生成到 `toy_data/`，格式和官方 jsonl 完全一样；每章训练好的权重存在 `toy_ckpt/`，后面的章节接着用：

预训练 → `pretrain_toy.pth` → SFT → `full_sft_toy.pth` → LoRA / DPO / GRPO

## 文件

- `mm_lite.py`：官方 `model_minimind.py` 的原样拷贝，只把 `transformers` 依赖换成了几行替身（这样只装 PyTorch 就能跑）；另外有玩具数据、tokenizer 封装、评测函数。
- `tokenizer.json`：官方 tokenizer（Apache-2.0）。
- `toy_data/`、`toy_ckpt/`：玩具数据和各阶段权重。直接从第 4 章开始看也可以。

## 在自己电脑上运行这些 notebook

```bash
pip install torch matplotlib numpy tokenizers jupyter
cd minimind-tutorial && jupyter lab        # 必须在这个文件夹里启动，notebook 要 import mm_lite
```

CPU 即可。第 4～6 章每章在 4 线程 CPU 上约 2～3 分钟。图里的中文需要系统有中文字体（如 Noto Sans CJK / 文泉驿），没有的话只是标题显示成方块。
第 1 章有一处「和官方代码对比输出」的单元：只有装了官方依赖（transformers）时才会执行，没装时会跳过，文件里保存的输出就是跳过的状态。

## 没有跑的部分

- **完整规模的训练**（768 维 × 8 层，官方数据集）：需要 GPU。README 给出的参考是单张 3090 上预训练 mini 数据约 1.2 小时、SFT 约 1.1 小时、RLAIF 约 1.1 小时。
- **官方数据集**：没有下载。
- **奖励模型** `internlm2-1_8b-reward`：没有下载，第 6 章用规则奖励代替。
- **PPO 训练**：只讲了原理和代码，没有在玩具任务上完整训练。
- **tool calling 版 chat template** 和 `train_agent.py`：只做了介绍。

## 跑真正的 MiniMind

```bash
git clone https://github.com/jingyaogong/minimind && cd minimind
pip install -r requirements.txt            # 另外按显卡装对应 CUDA 版本的 torch
# 数据集：ModelScope gongjy/minimind_dataset 或 HuggingFace jingyaogong/minimind_dataset，放到 ./dataset/
#   pretrain_t2t_mini.jsonl（约 1.2GB）、sft_t2t_mini.jsonl（约 1.6GB）、dpo.jsonl（约 53MB）、rlaif.jsonl（约 24MB）
cd trainer
python train_pretrain.py
python train_full_sft.py
python train_lora.py --lora_name lora_medical     # 可选，需要自备 lora 数据
python train_dpo.py
python train_grpo.py                               # 需要奖励模型
cd .. && python eval_llm.py --weight full_sft
```

每个 notebook 结尾都有对应阶段的真实训练命令和超参说明。
