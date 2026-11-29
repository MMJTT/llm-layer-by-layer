# 逐层拆大模型

一套从零动手学大模型的中文教程。从 PyTorch 张量和 Tokenizer 开始，逐行读 MiniMind 的模型结构，在 CPU 上亲手跑完预训练、SFT、LoRA、DPO、PPO / GRPO，再到调参排错、面试手撕代码、Agent 后训练、分布式训练与推理，以及 MoE、MLA、MTP、DeepSeek-R1、线性注意力这些进阶专题。

在线学习站：<https://mmjtt.github.io/llm-layer-by-layer/>，打开就能按阶段读全部章节、看动画和视频，第一次打开会有一段新手引导。

每一章都是一本已经执行过的 Jupyter 笔记本，带完整的输出和图，在 GitHub 上直接打开就能读。大部分章节只需要 CPU，几分钟就能从头跑一遍；配套的分步动画和 Manim 讲解视频把每一步的张量变化画出来。

## 学习顺序

| 阶段 | 内容 | 位置 | 建议节奏 |
|---|---|---|---|
| 1 基础 | PyTorch 张量、autograd、训练循环、BPE Tokenizer | `minimind-tutorial/` 第 0 章 | 2～3 天 |
| 2 基础件 | 归一化、池化、激活函数与 SwiGLU、初始化与残差、优化器与学习率调度 | `training-craft-tutorial/` 第 1～5 章 | 约 1 周 |
| 3 模型结构 | 逐行读 MiniMind：RMSNorm、RoPE、GQA、KV cache、SwiGLU、MoE | `minimind-tutorial/` 第 1 章 | 约 1 周 |
| 4 多模态 | 把 SmolVLM-256M 从一张图片到一句回答逐层拆开 | `vlm-tutorial/` | 1～2 天 |
| 5 训练流程 | 预训练、SFT、LoRA、DPO、PPO / GRPO | `minimind-tutorial/` 第 2～6 章 | 1～2 周 |
| 6 调参与 Debug | 学习率、batch、裁剪，微调与 RL 的旋钮，读 loss 曲线，NaN 与梯度爆炸，数据和实现 bug | `training-craft-tutorial/` 第 6～10 章 | 1～2 周 |
| 7 手撕代码 | Softmax 与交叉熵、LayerNorm / RMSNorm、MHA / GQA、RoPE、KV cache、LoRA、解码与采样 | `handwritten-code-tutorial/` | 1 周，之后反复默写 |
| 8 Agent 后训练 | 用 GRPO 训一个会读写长期记忆的 Agent：任务设计、SFT 热启动、从零写多轮 GRPO、TRL 实战、评估 | `agent-posttraining-tutorial/` | 2～3 周 |
| 9 分布式与推理 | 显存账、DDP、ZeRO / FSDP、张量与流水线并行、PagedAttention、FlashAttention、投机解码、量化 | `distributed-inference-tutorial/` | 1～2 周 |
| 10 进阶专题 | MoE、MLA、MTP、DeepSeek-R1、DeltaNet / KDA 线性注意力 | `advanced-topics/` | 按兴趣 |

每个教程目录下的 `00_README.md` 有逐章的内容表和运行说明。

## 其他目录

- `llm-animations/`：大模型原理动画（注意力、RoPE、KV cache、LoRA、SFT、DPO、GRPO 等），`dist/` 里的 html 用浏览器直接打开，`src/` 和 `build.py` 是源码。
- `explainer-videos/`：8 个难点讲解视频（注意力、RoPE、KV cache、ZeRO、FlashAttention、GRPO、MLA、MoE），mp4 配中文字幕 srt，`_src/` 是 Manim 场景代码。
- `anthropic-blog-notes/`：读 Anthropic 工程博客时做的动画和讲解视频，原文链接见目录里的 README。
- `gpu-runbook/`：在一台 8×H20 单机上实跑 MiniMind 全量训练、Qwen2.5 记忆 Agent 的 SFT + GRPO、MoE 均衡和 R1-Zero 推理 RL 的手册与脚本，`round2/` 是根据第一轮结果修正后的第二轮配置。
- `docs/`：把以上所有教程、动画和视频串起来的学习站静态页面。
- `scripts/privacy_check.py`：推送前的隐私检查脚本。

## 怎么运行

```bash
pip install torch matplotlib numpy tokenizers jupyter
cd minimind-tutorial && jupyter lab
```

每个教程要在自己的目录里启动 Jupyter，笔记本会 import 同目录下的辅助模块。图里的中文需要系统装有中文字体（Noto Sans CJK、文泉驿或微软雅黑）。Agent 后训练第 4 章、分布式教程的多卡部分和 `gpu-runbook/` 需要 GPU，具体要求写在各自的 README 里。

想在本地打开学习站，要用本地服务器，因为页面会用 fetch 读取章节数据：

```bash
python3 -m http.server 8000 -d docs
```

然后访问 `http://localhost:8000`。在线版由 GitHub Pages 从 `main` 分支的 `docs/` 目录发布。

## 许可

本仓库的代码、文字、动画和视频采用 MIT 许可，见 `LICENSE`。

`mm_lite.py` 改写自 [MiniMind](https://github.com/jingyaogong/minimind) 的 `model/model_minimind.py`，各目录里的 `tokenizer.json` 来自 MiniMind，这两部分遵循 Apache License 2.0，详见 `THIRD_PARTY_NOTICES.md`。

`anthropic-blog-notes/` 里只有自己做的动画、视频和讲解，没有收录博客原文或译文；文中提到的产品名和商标归各自所有者。
