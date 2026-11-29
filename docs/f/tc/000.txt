# 训练基本功：深度学习基础件、调参与 Debug

10 本已经跑好的 Jupyter 教程，每本嵌一个分步动画。前 5 本讲网络里的基础零件（归一化、池化、激活、初始化、优化器），后 5 本讲训练时怎么调参、怎么看 loss 曲线、怎么查 NaN 和各种隐蔽 bug。

## 放在学习路线的哪里

- **第一段「基础件」（01～05）**：学完 MiniMind 第 0 章（PyTorch、训练循环、Tokenizer）之后、读 MiniMind 第 1 章模型结构之前。读模型结构时遇到的 RMSNorm、SwiGLU、残差、AdamW、warmup+cosine，这里先把直觉和「为什么」讲透。
- **第二段「调参与 Debug」（06～10）**：学完 MiniMind 训练流程（预训练 → SFT → LoRA → DPO → GRPO）之后。这时你已经亲手跑过训练，再学怎么调、怎么查最有体感；上 8 卡 H20 跑真实训练之前一定要读完第 10 章的 checklist。

## 学习顺序

| 顺序 | 教程 | 动画（在哪一节） | 讲什么 |
|---|---|---|---|
| 01 | `01_归一化_BN_LN_RMSNorm.ipynb` | `norm`（2.3） | BN / LN / RMSNorm / GroupNorm 各在哪个轴上统计，BN 的训练推理两套行为，为什么 LLM 用 RMSNorm + Pre-LN，QK-Norm |
| 02 | `02_池化与序列聚合.ipynb` | `pool`（2.3） | max / avg / global pooling 的前向反向、平移不变性、感受野；句向量的 CLS / masked mean / last-token / attention pooling 和 padding 坑 |
| 03 | `03_激活函数与FFN_SwiGLU.ipynb` | `act`（5.3） | sigmoid / tanh 饱和、dead ReLU、GELU / SiLU、SwiGLU 为什么是 3 个矩阵和 8/3·d |
| 04 | `04_初始化_残差缩放_Dropout.ipynb` | `init`（2.5） | 方差逐层相乘、Xavier / Kaiming、nn.Linear 默认初始化、GPT-2 残差缩放、残差直通路、Dropout |
| 05 | `05_优化器与学习率调度.ipynb` | `optim`（3.6） | SGD / Momentum / Adam / AdamW 在等高线上的轨迹、bias correction、β2=0.95、warmup+cosine 与 WSD、Lion / Muon |
| 06 | `06_调参方法论_学习率_batch_裁剪.ipynb` | `tune`（2.1） | 先调什么、学习率网格与 LR range test、batch 与学习率、梯度累积的坑、梯度裁剪、小规模搬到大规模 |
| 07 | `07_微调与RL调参_SFT_LoRA_DPO_GRPO.ipynb` | `ftknobs`（第 2 节，2.2 之后） | SFT 的 lr / epoch / mask / packing / 模板，LoRA 的 r 与 α，DPO 的 β，GRPO 的 G / 温度 / KL，症状速查表 |
| 08 | `08_读懂loss曲线.ipynb` | `curves`（3.0） | 初始 loss ≈ ln V、日志该记什么、10 种曲线形态（平台、发散、震荡、spike、过拟合、标签泄漏……）亲手造出来再诊断 |
| 09 | `09_NaN_梯度爆炸与混合精度排查.ipynb` | `nan`（2.2） | NaN 从哪来、isfinite 守卫、前向 hook 找第一个坏层、anomaly 模式、逐层梯度热力图、全 mask 行、z-loss、fp16 / bf16 |
| 10 | `10_数据与实现bug_显存_DDP排查清单.ipynb` | `bugs`（10.2.4） | overfit 一个 batch 能抓哪些 bug、label shift、loss mask、因果性检查、chat template、OOM、DDP 的坑、一页 debug checklist |

每本的结构：本章目标和前置 → 动机 → 公式（标了出处）→ 逐行注释的最小实现 → 和 PyTorch 官方实现逐元素对比 → CPU 小实验和图 → 动画 → 真实训练里怎么做（包括在 8 卡 H20 上看什么）→ 练习（带自动检查）→ 本章要点 → 面试题（附参考答案）→ 延伸阅读。

已经在别的教程讲过的内容这里只引用不重讲：LayerNorm / RMSNorm 的默写在「手撕代码」第 2 章，显存账、fp16 / bf16 位分配、loss scaling、梯度累积的证明在「分布式训练与推理」第 1 章，DDP 原理在同一教程第 2 章。

## 自己运行

```bash
pip install torch matplotlib numpy jupyter
cd training-craft-tutorial && jupyter lab   # 要在这个文件夹里启动：notebook 要 import tc_utils / mm_lite，动画用相对路径 animations/
```

CPU 即可，单本 30 秒到 2.5 分钟（单线程）。图里的中文需要系统有中文字体（Noto Sans CJK / 文泉驿 / 微软雅黑等）。动画也可以单独用浏览器打开 `animations/*.html`（播放、← → 翻页、拖进度条；手机和深色模式都能看）。VS Code 里动画格可能不显示，直接用浏览器打开对应的 html。

用到 MiniMind 分词器的几章（02、07、08、10）在 notebook 里带了一个纯 Python 的 BPE 替身，只在 `import tokenizers` 失败时启用，切出来的 token id 和官方逐个对上；装了 `tokenizers` 就会自动用官方实现。01、03～06 的语言模型实验用的是字符级小词表。

## 文件

- `tc_utils.py`：`setup_plot()` 中文字体、`check()` 数值对比、`exercise()` 练习检查、`show_anim()` 嵌入动画。
- `mm_lite.py`、`tokenizer.json`、`toy_data/`、`toy_ckpt/`：和 MiniMind 教程同一份的迷你 MiniMind 模型、分词器、一位数加法玩具数据和各阶段玩具权重。
- `manifest.json`：顺序、标题、notebook 和动画路径、动画插在哪一节（给学习站用）。
- `_src/nb/*.txt`：notebook 源（`cd _src/nb && python3 nbb.py <id>.txt ../../<文件名>.ipynb` 重新生成并执行）。
- `_src/anim/`：动画源和构建脚本（`python3 build.py <id>`），播放器和配色和其他教程的动画是同一套。
- `_src/BRIEF_*.md`：写作提纲。

## 准确性说明

- 论文公式、超参和配置核对过原文，例如：BN（1502.03167 Algorithm 2）、GroupNorm、RMSNorm（1910.07467）、Xiong et al. 2020（2002.04745）、Santurkar et al. 2018、GELU、Swish、GLU Variants（2002.05202）、Llama（2302.13971）、Llama 2（2307.09288 §2.2）、Glorot 2010、He 2015、GPT-2 §2.3、DeepNet、muP（2203.03466 摘要）、PaLM（2204.02311 §5）、Adam、AdamW、SGDR、RAdam、Lion、Muon（2502.16982）、MiniCPM WSD、DeepSeek LLM（2401.02954 §3.1）、DeepSeek-V3（2412.19437 §4.2）、Goyal 2017、McCandlish 2018、Smith 2015、LoRA、rsLoRA、DPO、DeepSeekMath、DeepSeek-R1、DAPO、OPT、Gemma 2、Sentence-BERT、NIN、ResNet、Set Transformer、Funnel-Transformer、QLoRA（2305.14314 附录 A.1、B.2）、Malladi et al. 2022（2205.10287 Definition 5.2）等。PyTorch 的默认值和行为一律在本机实测或读源码确认；nanoGPT 的残差缩放、transformers 生成时的 position_ids、TensorBoard 的 smoothing、vLLM 的 `gate_up_proj` 都对照了各自仓库的源码。
- 玩具实验只在很小的规模上跑，有几处没复现出真实训练中的现象，教程里如实写了：RMSNorm 和 LayerNorm 的差别在种子噪声内；字符级小 LM 上 SwiGLU 没有优势；24 层玩具上不做残差缩放也没有发散；学习率网格里最优点离发散边界约 1/20 而不是常说的 1/3～1/2；LoRA 50 步内减法正确率普遍很低，热力图主要看 loss。
- 「在 8 卡 H20 上」的命令和代码需要 GPU，参数名对照 MiniMind 官方 `trainer/*.py` 的 argparse 和 `model/model_minimind.py`。其余实验都是 CPU 上的小规模玩具实验。
