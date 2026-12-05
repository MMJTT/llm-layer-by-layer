# LoRA / QLoRA video: checked facts

## LoRA (Hu et al. 2021, arXiv 2106.09685)
- h = W0 x + ΔW x = W0 x + B A x, B ∈ R^{d×r}, A ∈ R^{r×k}, r ≪ min(d, k). W0 frozen.
- Init: A random Gaussian, B = 0, so ΔW = BA = 0 at the start of training.
- ΔW x scaled by α/r. With Adam, tuning α ≈ tuning the learning rate; authors set α to the first r they try and do not tune it.
- GPT-3 175B: training VRAM 1.2 TB → 350 GB; r = 4 on Wq, Wv only: checkpoint ~10,000× smaller (350 GB → 35 MB); 25% faster training; trainable params 10,000× fewer.
- Paper adapts attention weights only, MLP frozen. With an 18M budget, Wq + Wv best; r = 1 already enough for Wq + Wv on their tasks.
- Deployment: compute W = W0 + BA, no extra inference latency; swapping tasks = subtract BA, add B'A'.
- Hypothesis: the weight change during adaptation has a low "intrinsic rank".
- ΔW amplifies directions already in W but not emphasized (factor ~21.5 at r = 4). Not used in video.

## QLoRA (Dettmers et al. 2023, arXiv 2305.14314)
- NF4: quantile quantization for normally distributed weights, asymmetric so 0 is exact; values per bitsandbytes table (same as scene_quant.py): 7 negative, 0, 8 positive, ends −1 and 1.
- Blockwise absmax to [−1, 1], blocksize 64 for W.
- Double quantization: 32-bit constants at block 64 = 0.5 bit/param; quantize constants to FP8 with block 256 → 8/64 + 32/(64·256) ≈ 0.127 bit; saves 0.373 bit/param ≈ 3 GB for 65B.
- Paged optimizers: NVIDIA unified memory, optimizer states page to CPU RAM when GPU memory runs short, avoids memory spikes (gradient checkpointing, long sequences).
- Storage dtype NF4, compute dtype BF16; weights dequantized for the matmul; weight gradients only for LoRA params.
- Finding: LoRA on all linear transformer-block layers required to match full finetuning; r unrelated to final performance once all layers adapted.
- Chatbot hyperparameters: r = 64, α = 16, all linear layers, dropout 0.1 (≤13B) / 0.05 (33B, 65B), lr 2e-4 (7B, 13B) / 1e-4 (33B, 65B), constant schedule.
- 65B finetune: >780 GB → <48 GB, single 48 GB GPU.
- LLaMA 7B (bs 1, no checkpointing): LoRA input gradients 567 MB vs LoRA params 26 MB.

## PEFT (LoraConfig docs)
- r default 8, lora_alpha default 8, lora_dropout 0.0, use_rslora → scale α/√r (default α/r).
- init_lora_weights=True (default): A Kaiming-uniform, B zeros (adapter is a no-op before training). "gaussian": A Gaussian, B zeros. Also pissa/olora/loftq.
- target_modules='all-linear': all linear layers, output layer excluded (PreTrainedModel).
- modules_to_save: extra modules trained fully and saved (e.g. embed_tokens, lm_head for new tokens).
- merge_and_unload(): merges adapter into the base model, removes latency; returns the model (not in place). PEFT warns merging into 4-bit linear may give different generations due to rounding.

## Frameworks (multimodal defaults)
- LLaMA-Factory: freeze_vision_tower=True, freeze_multi_modal_projector=True, lora_rank 8, lora_alpha "generally lora_rank*2", lora_target all. For qwen2_5_omni_thinker the vision keys include visual.patch_embed, visual.blocks and audio_tower; projector visual.merger.
- ms-swift: freeze_vit=True (covers audio_tower too), freeze_aligner=True, freeze_llm=False, target_modules all-linear, lora_rank 8, lora_alpha 32; tuners attached to the LLM part by default. Qwen2.5-Omni: talker and token2wav never trained; aligner = visual.merger + audio_tower.proj.

## Qwen2.5-Omni-7B config (HF config.json)
- Thinker LLM: hidden 3584, intermediate 18944, 28 layers, 28 heads, 4 KV heads (head dim 128 → k/v out 512), vocab 152064.
- Vision encoder: 32 layers, width 1280, out 3584. Audio encoder: 32 layers, d_model 1280, output 3584.
- Talker: hidden 896, 24 layers.

## Computed in scene_lora.py
- 4096×4096: full 16,777,216; r = 8: 65,536 (256× fewer, 0.39%).
- LoRA r = 16 on all 7 linear layers of the Omni LLM: 16 × 90,112 × 28 = 40,370,176 ≈ 40.4M.
- Real data: GRPO − SFT weight change of the tutorial's tiny Qwen2 (layer 1 v_proj, 128×256): top 8 singular directions hold 85% of the energy, top 16 94%; a random matrix of the same size: 16% and 30%.
