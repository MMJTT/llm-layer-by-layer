# 分布式训练与推理教程（面试向）

接着 MiniMind 教程（`../minimind-tutorial/`）往下学：模型能训起来之后，**怎么在多卡上训大模型、怎么把推理做快做省**。这部分是大模型算法岗面试的八股重灾区，这套教程的目标是让你既答得出公式，也说得清为什么。

## 怎么用

按顺序打开下面 7 个 notebook。每章结构和 MiniMind 教程一样：原理（带公式）→ 从零手写的教学版代码 → 和 PyTorch / DeepSpeed 真实实现对拍 → 可视化 → 「怎么读这组结果」（引用本次真实运行的数字）→ GPU 上的真实做法 → 练习 → 面试题（附参考答案，共约 95 道）。
所有 notebook 都已经执行过，输出和图都存在文件里，不运行也能直接看。

多卡实验的做法：一台 CPU 机器上用 `torchrun` 起 2～4 个进程、`gloo` 后端，每个进程扮演一张「卡」。API 和 GPU 上完全一样，真实环境只需把 backend 换成 `nccl`、张量放到 `cuda(local_rank)`。多进程脚本在 notebook 里用 `%%writefile` 写出（存在 `dist_lab/`），下一个单元用 `U.run_dist(...)` 运行并按 rank 打印输出。

| 章 | 文件 | 内容 | 本次运行的关键结果 |
|---|---|---|---|
| 1 | `01_显存估算_混合精度_梯度累积与检查点.ipynb` | 模型状态 16 字节/参数的来历、激活显存公式与实测、fp32/fp16/bf16/fp8、autocast 与 loss scaling、梯度累积的 token 平均坑、激活检查点、省显存手段总表 | 实测 AdamW 状态正好是参数的 2 倍；7B 模型状态约 104 GiB；手写 loss scaler 与 `GradScaler` 逐步一致；变长 micro-batch 下朴素梯度累积的梯度误差 35%；检查点让激活 −77%、反向 ×1.42 |
| 2 | `02_通信原语与数据并行DDP.ipynb` | 7 种集合通信原语、手写 ring all-reduce 与 α-β 模型、DDP 分桶与计算通信重叠、`no_sync`、`DistributedSampler`、`find_unused_parameters`、NCCL 排错 | 手写 ring 每卡发送量正好是 $2\frac{N-1}{N}M$；手写 DDP、torch DDP、单进程 4 倍 batch 三方对拍一致；`no_sync` 让通信从 78.1 MB 降到 19.5 MB |
| 3 | `03_ZeRO_DeepSpeed_FSDP.ipynb` | ZeRO-1/2/3 的显存与通信推导、手写教学版 ZeRO、真实 DeepSpeed（stage 1/2/3、offload、配置逐字段、`zero_to_fp32`）、FSDP1 vs FSDP2 | 手写 ZeRO 每卡实际字节数与公式完全相同；DeepSpeed stage 1/2/3 在 CPU 上真实跑通，loss 曲线重合；FSDP2 实测 all-gather 2× + reduce-scatter 1×，即 ZeRO-3 的 1.5 倍通信 |
| 4 | `04_张量并行_流水线并行_3D并行.ipynb` | Megatron 列切/行切、f/g 算子、按头切注意力、词表并行交叉熵、序列并行；GPipe / 1F1B / 交错调度与 bubble；3D 并行网格、MoE all-to-all、6ND 算力估算 | 手写 TP 与单卡误差 0（MLP 前向、反向各 1 次 all-reduce）；调度模拟器 16 种配置的 bubble 与公式一致；真实 4 级流水线 1F1B 激活峰值 4/3/2/1 份（GPipe 每级 8 份）；PyTorch 官方 TP、pipelining API 也在 CPU 上跑通 |
| 5 | `05_KV_cache_PagedAttention_连续批处理.ipynb` | prefill vs decode 与 roofline、KV cache 公式（MHA/GQA/MLA 真实模型对比）、手写静态 cache 与 PagedAttention（块分配、引用计数、prefix caching、copy-on-write）、连续批处理模拟器、vLLM 参数 | 手写静态 cache 和分页 cache 生成结果与官方逐 token 相同；模拟 1000 个请求：预分配只用了 23.5% 的 KV 显存，分页 98.5%；8 req/s 下连续批处理吞吐 927 vs 490 token/s，平均延迟 1.7 s vs 34.8 s |
| 6 | `06_FlashAttention_投机解码.ipynb` | online softmax 推导、分块前向与反向、IO 计数、FA2/FA3、FlashDecoding；投机解码的接受-拒绝采样与无损证明、加速比公式、Medusa / EAGLE / MTP | 分块注意力与 SDPA 误差约 2e-7，最大中间张量 8 MB → 48 KB；接受-拒绝采样的输出分布与 target 在噪声水平内一致；MiniMind 上贪心投机解码 15 种设置输出与 target 逐 token 相同，蒸馏的 1 层 draft 在 γ=4 时 target 前向次数 720 → 253 |
| 7 | `07_量化_INT8_INT4_GPTQ_AWQ_QLoRA.ipynb` | 对称/非对称、各种粒度、离群值、LLM.int8()、SmoothQuant、手写 GPTQ、手写 AWQ、NF4 码本与 double quantization、迷你 QLoRA、FP8、KV cache 量化 | INT4 对称误差 per-tensor / per-channel / g32 = 0.182 / 0.118 / 0.096；注入离群通道后 per-tensor W8A8 的 KL 0.0010 → 0.140，SmoothQuant 压到 0.00018；GPTQ 把 INT2 g32 从 7% 救到 67% 正确率；NF4 码本与 bitsandbytes 差 1.2e-7；NF4 底座 QLoRA 学会减法 100% |

建议路线：第 1、2 章是地基；面试前想快速过一遍，可以只看每章的「面试题」和第 1 章 1.7 节的总表。

## 文件

- `mm_lite.py`、`tokenizer.json`、`toy_ckpt/`：从 MiniMind 教程拷来的玩具模型（hidden 128、4 层，约 170 万参数）和权重，让这个文件夹可以单独使用。
- `dl_utils.py`：`run_dist()`（本机起多进程模拟多卡）、`saved_tensor_bytes()`（统计为反向保存的激活字节数）等小工具。
- `dist_lab/`：各章的多进程脚本（`ch02_*`～`ch04_*`），由 notebook 生成。
- `toy_data/`：notebook 运行时自动生成的玩具数据。

## 在自己电脑上运行

```bash
pip install torch matplotlib numpy tokenizers jupyter
pip install deepspeed          # 只有第 3 章的 DeepSpeed 部分需要；CPU 上运行时设 DS_ACCELERATOR=cpu（run_dist 已自动设置）
cd distributed-inference-tutorial && jupyter lab     # 必须在这个文件夹里启动
```

本次环境：Python 3.13、torch 2.15、deepspeed 0.20.1，4 核 CPU，无 GPU。各章执行时间约 16 秒～4 分钟。

- 第 3 章第一次开启 offload 时 DeepSpeed 会 JIT 编译 `cpu_adam`，要几十秒，之后有缓存。
- 本次运行时机器同时有别的任务，部分章节开头把线程数降到了 1～2（单元里有注释），你自己机器空闲时可以改回 4。
- 有几章开头有一个「环境小补丁」单元（每个单元执行前切回教程目录），是本次运行环境的挂载盘问题，在你电脑上无害，可以删掉。
- **所有计时数字都只代表 CPU 上的相对趋势**，不代表 GPU。比如投机解码在 CPU 上反而慢（0.89×），因为 CPU 上「验证 5 个 token」比「生成 1 个 token」贵 1.3 倍；GPU 上 decode 被显存带宽卡住，这两者几乎一样快，这才是加速的来源。第 6 章专门讲了这一点。

## 没有跑的部分（都需要 GPU，正文里标了「需要 GPU，本次未运行」）

- NCCL、CUDA AMP、fused AdamW、显存快照等 CUDA 代码；多机 torchrun / deepspeed 启动命令。
- Megatron-LM 命令行、DeepSpeed PipelineModule。
- vLLM / SGLang 的部署与投机解码参数，`flash-attn` 库。
- bitsandbytes、GPTQModel、AutoAWQ / llm-compressor 的加载与量化，peft 版 QLoRA，vLLM FP8，llama.cpp。
- fp16 动态 loss scaling 的 GPU 效果、NVMe offload、ZeRO++、`overlap_comm` 的加速效果（CPU 上没有意义）。

## 准确性说明

- 公式、框架默认值（DeepSpeed、PyTorch 的部分直接读了本机安装的源码）、真实模型配置（HuggingFace config.json）、显卡带宽和算力、主要论文的关键数字都查证过。
- 少数细节凭记忆写成，正文里用「约」「论文称」或「以你手上的版本为准」标注，主要有：CUDA autocast 的 fp32 算子清单、ZeRO-Offload / ZeRO-Infinity / ZeRO++ / Zero Bubble 的部分论文数字、vLLM 论文的 20%～40% 利用率和 2～4 倍吞吐、Megatron-LM 的命令行参数名、vLLM 部分参数在不同版本中的写法、AWQ 官方实现里的两个细节。面试时引用这些具体数字前，建议再翻一下原文。
- 玩具模型很小，有些现象和真实大模型不同，正文都写明了。例如玩具模型没有激活离群值（第 7 章人为注入了一个来演示），GPTQ 在玩具模型上提升特别大，是因为玩具数据的激活高度相关，不能外推。
