# 进阶专题：DeepSeek-V3 / R1 与 Kimi Linear

学完 MiniMind 七章（`../minimind-tutorial/`）之后接着学。5 个专题，每个都是「一本已经跑好的 Jupyter 教程 + 一个嵌在教程里的分步动画」。

## 学习顺序

| 顺序 | 教程 | 动画 | 讲什么 | 先看 |
|---|---|---|---|---|
| 1 | `01_MoE混合专家.ipynb` | `animations/moe.html`（2.4 节） | Top-K 路由、负载均衡损失、DeepSeekMoE 细粒度 + 共享专家、V3 的 sigmoid 路由和无辅助损失均衡 | MiniMind 第 1 章 MoE 部分 |
| 2 | `02_MLA多头潜在注意力.ipynb` | `animations/mla.html`（2.2 节） | KV cache 瓶颈、低秩 KV 压缩、矩阵吸收、解耦 RoPE、增量解码 | MiniMind 第 1 章 GQA / RoPE / KV cache |
| 3 | `03_MTP多token预测.ipynb` | `animations/mtp.html`（3.3 节） | V3 的顺序 MTP 模块、各深度 loss 的错位对齐、自投机解码 | MiniMind 第 2 章；分布式教程第 6 章投机解码 |
| 4 | `04_DeepSeek-R1推理强化学习.ipynb` | `animations/r1.html`（5.4 节） | GRPO 一步拆开、R1-Zero 规则奖励、四阶段流程、拒绝采样、蒸馏、PRM/MCTS 为什么没用 | MiniMind 第 6 章 GRPO |
| 5 | `05_线性注意力_DeltaNet_KDA.ipynb` | `animations/kda.html`（5.6 节） | 线性注意力 = RNN、delta rule、Gated DeltaNet、KDA 逐通道门控、chunkwise、Kimi Linear 3:1 混合 | 本系列 1、2 |

为什么这样排：1～3 拼起来就是 DeepSeek-V3 的架构（MoE + MLA + MTP）；4 是在 V3-Base 上做推理 RL 得到 R1；5 换到 Kimi Linear，它又用到了前面的 MoE 和 MLA（KDA 层 + NoPE 的 MLA 层 + MoE）。

## 每本教程的结构

动机 → 公式（标了出自哪篇论文哪一节）→ 逐行注释的最小 PyTorch 实现 → 和朴素实现逐元素对比 → CPU 小实验和图 → 练习（带自动检查）→ 真实规模计算（用论文/官方配置）→ 面试题（附参考答案）→ 延伸阅读。

所有格子都已运行，输出和图都存在文件里，不运行也能看。动画也可以单独用浏览器打开 `animations/*.html`（播放、← → 翻页、拖进度条；手机和深色模式都能看）。

## 自己运行

```bash
pip install torch matplotlib numpy jupyter
cd advanced-topics && jupyter lab        # 要在这个文件夹里启动：notebook 要 import adv_utils，动画用相对路径 animations/
```

CPU 即可。单本运行时间：MoE 约 40 秒、MLA 约 30 秒、MTP 约 1.5 分钟、R1 约 3 分钟、KDA 约 40 秒（4 核机器）。图里的中文需要系统有中文字体（Noto Sans CJK / 文泉驿 / 微软雅黑等）。MoE 一章会读取 `../minimind-tutorial/mm_lite.py` 做对照，没有这个文件就自动跳过那一格。VS Code 里动画格可能不显示，直接用浏览器打开对应的 html。

## 文件

- `adv_utils.py`：`setup_plot()` 中文字体、`check()` 数值对比、`exercise()` 练习检查、`show_anim()` 嵌入动画。
- `manifest.json`：顺序、标题、notebook 和动画路径、动画插在哪一节（给学习站用）。
- `_src/nb/*.txt`：notebook 源（`python3 _src/nb/nbb.py <id>.txt ../../<文件名>.ipynb` 重新生成并执行）。
- `_src/anim/`：动画源和构建脚本（`python3 build.py <id>`），播放器和配色和 `llm-animations` 是同一套。
- `_src/BRIEF_*.md`：写作时用的提纲和已核对的事实清单。

## 准确性说明

- 公式、配置和论文数字核对过原文：DeepSeekMoE（arXiv 2401.06066）、DeepSeek-V2（2405.04434）、DeepSeek-V3（2412.19437）、DeepSeek-R1（2501.12948，v1 和 v2）、Kimi Linear（2510.26692）、Gated DeltaNet（2412.06464），以及 HuggingFace 上 Kimi-Linear-48B-A3B 和 DeepSeek-V3 的 config。R1 论文 v1 和 v2 有几处数字不同（例如 R1-Zero 的 AIME 终值 71.0% 和 77.9%），教程里两个都写了并注明版本。
- 另外对照过的来源：ST-MoE（2202.08906）的 router z-loss 和系数，DeepSeek-V2 附录 D 的注意力消融，HuggingFace 上 DeepSeek-V3 的 `modeling_deepseek.py`，FLA 仓库里 KDA 层的初始化和门控 kernel，vLLM 的 MLA 实现，SGLang v0.4 发布博客里的 DP attention。MTP 第二个 token 的接受率，V3 报告 §5.4.3 写的是 85%～90%，*Insights into DeepSeek-V3*（2505.09343）写的是 80%～90%，教程两个都写了。
- 玩具实验只在很小的规模上跑，有几处没复现出论文的效果，教程里如实写了：MoE 三种均衡方法在不限容量时 loss 差别在种子噪声内；MTP 在小模型上没有提升（和 Gloeckle 论文里小模型的结论一致）；R1 玩具里没有出现「aha」式反思；KDA 的覆写任务对三种 delta 系模型都太简单，区分不出 GDN 和 KDA。
- 没有跑任何真实规模的模型，也没有下载官方权重或数据。
