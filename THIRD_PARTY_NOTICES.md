# 第三方代码与资源

## MiniMind

- 项目：https://github.com/jingyaogong/minimind
- 许可：Apache License 2.0，全文见 `licenses/Apache-2.0.txt`
- 对照版本：commit 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98

本仓库中来自 MiniMind 的部分：

- `minimind-tutorial/mm_lite.py`、`training-craft-tutorial/mm_lite.py`、`distributed-inference-tutorial/mm_lite.py`：在官方 `model/model_minimind.py` 的基础上改写，把 transformers 的基类换成等价的极简实现，网络结构和计算逻辑与官方一致，文件开头写明了改动。
- 各目录下的 `tokenizer.json`：MiniMind 官方分词器，未做修改。

教程里逐行讲解时引用的 MiniMind 代码片段也遵循同一许可。
