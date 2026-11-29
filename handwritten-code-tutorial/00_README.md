# 大模型算法岗「手撕代码」教程

面试里最常让你现场手写的 7 类模块，每个都从零用 PyTorch 写一遍，并和 PyTorch 官方实现逐元素对比。
接着 MiniMind 教程第 1 章（模型结构）往下读最顺：那一章是「读懂官方代码」，这一套是「不看代码自己写出来」。

## 怎么用

按顺序打开 7 个 notebook。每一节都是同样的结构：

**原理与形状 → 逐行实现（带 PyTorch 小知识）→ 和参考实现对比的测试（✔/✘）→ 面试追问（点开看参考答案）→ 练习**

- 所有 notebook 都已经在 CPU 上跑过，输出、图和测试结果都保存在文件里，不运行也能直接看。
- 每章最后有一个**练习格子**：函数里只写了 `raise NotImplementedError`。合上上文自己默写，运行下一格就会自动判对错（没写完 / 没通过 / 通过）。
- 面试追问用的是折叠块，先自己想，再点开看答案。

| 章 | 文件 | 手写的内容 | 对照的参考实现 |
|---|---|---|---|
| 1 | `01_Softmax与交叉熵.ipynb` | 稳定 softmax、logsumexp、log-softmax、交叉熵（ignore_index、label smoothing、LLM 的 shift）、手推梯度 $p-y$、online softmax | `torch.softmax`、`F.cross_entropy`、autograd |
| 2 | `02_LayerNorm与RMSNorm.ipynb` | LayerNorm、RMSNorm（含梯度）；BatchNorm 的轴；fp16 溢出；Pre-Norm vs Post-Norm 实验 | `nn.LayerNorm`、`nn.RMSNorm`、MiniMind `RMSNorm` |
| 3 | `03_注意力_MHA_GQA.ipynb` | SDPA、因果/padding 掩码、整行遮住的 NaN、MHA、GQA/MQA（`repeat_kv`）、√d 的实验、复杂度计时 | `F.scaled_dot_product_attention`（含 `enable_gqa`）、`nn.MultiheadAttention` |
| 4 | `04_RoPE旋转位置编码.ipynb` | rotate_half 写法、复数写法及两者互转、显式旋转矩阵、相对位置验证、位置偏移、PI/NTK/YaRN 外推 | MiniMind `precompute_freqs_cis` / `apply_rotary_pos_emb` |
| 5 | `05_KV_Cache与增量解码.ipynb` | 从零拼迷你 GPT（RMSNorm+GQA+RoPE+SwiGLU）、拼接式和预分配式 cache、chunked prefill、显存计算 | 整段前向（逐 token 解码的 logits 必须一致） |
| 6 | `06_LoRA.ipynb` | `LoRALinear`、merge/unmerge、注入到指定层、秩够不够的实验、α/r 的作用、B=0 的原因 | 原 `nn.Linear`、合并后的 `F.linear` |
| 7 | `07_解码与采样.ipynb` | 贪心、温度、top-k、top-p、min-p、重复惩罚、完整 `sample()`、beam search（循环版和张量化版） | 暴力枚举、20 万次采样的经验分布、穷举搜索 |

## 每章的面试追问一览

- **第 1 章**：为什么减最大值；log(softmax) 的下溢；CE vs MSE；CE、KL、熵的关系；label smoothing；大词表 CE 的显存；梯度累积时 mean 的坑；FlashAttention 为什么快
- **第 2 章**：为什么不用 BatchNorm；参数量；eps；QK-Norm；为什么转 fp32；Pre-Norm 的缺点
- **第 3 章**：为什么除以 √d 而不是 d；训练后推导还成立吗；GQA 省什么；MHA 改 GQA；MLA；复杂度和降复杂度的方法；self vs cross attention
- **第 4 章**：为什么只加在 Q、K；RoPE vs sinusoidal；ALiBi；base 为什么调大；原版 RoPE 为什么外推差；M-RoPE（多模态）；性能细节
- **第 5 章**：为什么不缓存 Q；KV cache 会改变输出吗；怎么减少 KV cache；batch 生成的 padding 和位置；decode 为什么 memory-bound（带估算）；投机解码
- **第 6 章**：省显存省在哪；QLoRA；r 怎么选；LoRA 的缺点；DoRA/LoRA+/rsLoRA/PiSSA/AdaLoRA；多 adapter 服务；加在哪些层
- **第 7 章**：为什么对话不用贪心/beam；top-k 和 top-p 一起用；温度和 top-p 的顺序；vLLM 为什么不可复现；RL rollout 的采样要点；beam search 复杂度

## 本次运行的结果

- 7 本 notebook 全部在 CPU（4 线程，PyTorch 2.15）上从头跑完，没有报错；每本几秒到十几秒。
- 所有对比测试都通过（误差在 1e-7 ~ 1e-5 量级，float32）。
- 另外单独验证过：把 7 个练习格子填上正确答案后，7 个练习测试都显示「通过」。

## 文件

- `hw_utils.py`：三个小工具：`setup_plot()`（图里显示中文）、`check()`（和参考实现逐元素对比）、`exercise()`（练习判题）。
- 第 2、4 章会顺便和 MiniMind 官方实现对比，需要旁边的 `../minimind-tutorial/mm_lite.py`；找不到时自动跳过那几个对比，不影响其余内容。

## 在自己电脑上运行

```bash
pip install torch matplotlib jupyter
cd handwritten-code-tutorial && jupyter lab      # 必须在这个文件夹里启动，notebook 要 import hw_utils
```

只需要 CPU。图里的中文需要系统有中文字体（Noto Sans CJK / 文泉驿 / 微软雅黑 / 苹方都可以），没有的话只是标题显示成方块。
第 3 章的 GQA 对比用到 `F.scaled_dot_product_attention(enable_gqa=True)`，需要 PyTorch 2.5 及以上；第 2 章的 `nn.RMSNorm` 需要 2.4 及以上（版本低时那一项自动跳过）。

## 没有覆盖的

- **反向传播的手写**只做了交叉熵（第 1 章）；LayerNorm、注意力的手写 backward 没有写。
- **FlashAttention 的分块 kernel** 只讲了原理和 online softmax，没有写分块注意力的完整实现。
- **MoE 路由、SwiGLU、DPO/GRPO loss** 这些也常被要求手写，不在本套范围：SwiGLU 在第 5 章出现过一次；MoE、DPO、GRPO 在 MiniMind 教程第 1、5、6 章有讲解和代码。
- 计时数据（第 3、5 章）是这台 CPU 上的，换机器数值会不同，趋势一样。

## 建议的练法

1. 第一遍：通读，每个测试格子都看懂为什么能过。
2. 第二遍：只做练习格子，限时 15 分钟一题，模拟白板。
3. 面试前：只看每章最后的「本章要点」和面试追问。
