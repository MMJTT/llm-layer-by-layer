# VLM 逐层拆解：从一张图片到一句话

在 Mac（MPS）上把 SmolVLM-256M-Instruct 逐层拆开：切 patch、卷积嵌入、12 层 ViT、Pixel Shuffle 连接器、30 层语言模型和逐词生成，每一步手写一遍、对齐官方数值再画出来。

打开 `01_VLM逐层拆解_从一张图片到一句话.ipynb` 即可阅读，运行需要 `torch`、`transformers` 和能访问 Hugging Face 下载模型权重。没有 Apple 芯片时代码会自动退回 CPU，只是慢一些。
