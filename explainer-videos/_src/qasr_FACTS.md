# Qwen3-ASR facts (checked against public sources, Dec 1 2026)
Sources: Qwen3-ASR technical report (arXiv 2601.21337, Jan 2026); QwenLM/Qwen3-ASR README; official `qwen-asr` 0.0.6 package source (transformers backend); Qwen/Qwen3-ASR-1.7B config.json on Hugging Face.
Use these numbers exactly. Where a thing is not public, the narration must say so in plain words (no small print).

## Family
- Qwen3-ASR-1.7B and Qwen3-ASR-0.6B, open-sourced Jan 2026, built on Qwen3-Omni. 30 languages + 22 Chinese dialects (52 total); language identification + ASR; offline and streaming; speech, singing, songs with background music.
- Also Qwen3-ForcedAligner-0.6B (timestamps). Decoding used in their evaluation: greedy search, bf16, max_new_tokens 1024.
- Running example in this video: Qwen3-ASR-1.7B.

## Front end (same for both sizes; WhisperFeatureExtractor)
- 16000 Hz mono. Window 400 samples (25 ms), Hann; hop 160 samples (10 ms); n_fft 400 → 201 frequency bins, 0–8000 Hz, 40 Hz apart. Power spectrum |STFT|², last frame dropped.
- 128 mel filters (Slaney style, 0–8000 Hz), triangles narrow at low freq, wide at high freq.
- log10(max(mel, 1e-10)); clamp to (max − 8); then (x + 4) / 4.
- Frame rate 100 per second. 5 s audio = 80000 samples → 500 frames → log-mel 128 × 500.

## AuT audio encoder (1.7B values; 0.6B in brackets)
- Mel split into chunks of 100 frames (= 1 s). Each chunk separately goes through 3 Conv2d layers, each 3×3, stride 2, padding 1, GELU, 480 channels (1→480→480→480).
  time: 100 → 50 → 25 → 13 ; frequency: 128 → 64 → 32 → 16.
  flatten 480 × 16 = 7680 → Linear (no bias) → d_model 1024 [896].
- So 13 tokens per full 1-second chunk (report says "8× downsampling, 12.5 Hz"; the 13 is from rounding up 25/2). Official length formula: out = 13·(L//100) + f(L%100). 5 s → 500 frames → 65 tokens; 30 s → 390 tokens; 2.5 s (250 frames) → 33 tokens.
- Sinusoidal position embedding added after conv, restarting at 0 in every 1-second chunk.
- 24 [18] Transformer layers, d_model 1024 [896], 16 [14] heads × head_dim 64, FFN 4096 [3584], GELU, pre-LayerNorm. Encoder ≈ 300M [180M] parameters.
- Attention is bidirectional but only inside windows: n_window_infer 800 frames = 8 s = 13 × 8 = 104 tokens. Tokens in different windows don't see each other. Report: training used a dynamic window of 1 s to 8 s, so the same encoder serves streaming (short) and offline (long). Our 65-token example fits in one window.
- AuT was pretrained on ~40 million hours of pseudo-labelled ASR data (mostly Chinese and English) as an attention encoder-decoder model; its encoder is reused here.

## Projector (part of the encoder module)
- LayerNorm (ln_post) → Linear 1024→1024 → GELU → Linear 1024→2048 [896→896→1024]. Output width = LLM hidden size.
- Example: 65 × 2048.

## LLM = Qwen3-1.7B [Qwen3-0.6B]
- 28 layers; hidden 2048 [1024]; 16 query heads, 8 KV heads (GQA, 2 query heads share one KV head); head_dim 128; MLP intermediate 6144 [3072] SwiGLU; RMSNorm; RoPE θ = 1,000,000; vocab 151,936; tied embeddings (input embedding table = output lm_head). Causal attention.

## Prompt (chat template) and special tokens
- <|im_start|> 151644, <|im_end|> 151645, <|endoftext|> 151643, <|audio_start|> 151669, <|audio_end|> 151670, <|audio_pad|> 151676, <asr_text> 151704. "system" = 8948, "user" = 872, "assistant" = 77091, "\n" = 198.
- Layout with empty context:
  <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|> [<|audio_pad|> × N] <|audio_end|><|im_end|>\n<|im_start|>assistant\n
  prefix = 9 tokens [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]; suffix = 6 tokens [151670, 151645, 198, 151644, 77091, 198].
  Example N = 65 → 9 + 65 + 6 = 80 tokens in the prompt.
- The system turn holds optional "context" text (background knowledge, hot words such as names and terms) to bias recognition. The model was trained to ignore natural-language instructions in the prompt.
- Placeholder replacement: all 80 ids go through the embedding table (80 × 2048), then the 65 rows where id = 151676 are overwritten by the 65 projector outputs.
- Output format: `language Chinese<asr_text>今天下午三点开会，记得带上电脑。<|im_end|>`. With no speech: `language None<asr_text><|im_end|>`. To force a language, the caller appends `language Chinese<asr_text>` to the prompt, so the model only writes the text.
- Generation stops at <|im_end|> (151645) or <|endoftext|> (151643). Greedy = pick the highest-probability token each step.
- How Chinese text splits into tokens depends on the tokenizer; don't claim exact counts; "often about one token per common character" is fine as approximate.

## KV cache arithmetic (1.7B, bf16)
- per token per layer: K and V, each 8 heads × 128 = 1024 numbers → 2048 numbers × 2 bytes = 4096 bytes; × 28 layers = 114,688 bytes ≈ 112 KiB per token.
- 80-token prompt → 9,175,040 bytes ≈ 8.75 MiB.

## Streaming (report Table 8 setting)
- Feed 2-second chunks; after each chunk re-run decoding; the last 4 chunks' text stays "unfixed" (can be revised), earlier text is fixed; 5-token fallback. (Describe at this level; finer details are not public.)
- Average WER/CER over LibriSpeech, Fleurs-en, Fleurs-zh: 1.7B 2.69 offline → 3.33 streaming; 0.6B 3.48 → 4.40.

## Timestamps: Qwen3-ForcedAligner-0.6B
- AuT encoder + Qwen3-0.6B + a linear layer. Input = audio + transcript with a [time] slot after each word/character; predicts all slots at once (non-autoregressive); each prediction is an index, × 80 ms = time; 3750 classes → up to 300 s. Labels distilled from Montreal Forced Aligner.
- Average timestamp error (AAS, ms, MFA-labelled raw): Qwen3-ForcedAligner 42.9; NFA 129.8; WhisperX 133.2; human-labelled set: 32.4 vs NFA 101.2.

## Training (4 stages)
1. AuT pretraining: ~40M hours pseudo-labelled.
2. Omni pretraining: 3 trillion tokens (Qwen3-Omni recipe).
3. ASR SFT: smaller multilingual set disjoint from pretraining + non-speech, streaming-enhancement and context-biasing data (hours not given).
4. ASR RL: GSPO (Group Sequence Policy Optimization) on ~50k utterances (35% zh/en, 35% multilingual, 30% functional).

## Results (1.7B | 0.6B); WER for English, CER for Chinese, lower is better
- LibriSpeech clean 1.63 | 2.11 ; other 3.38 | 4.55
- WenetSpeech net 4.97 | 5.97 ; meeting 5.88 | 6.88
- AISHELL-2 test 2.71 | 3.15 ; Fleurs-zh 2.41 | 2.88
- Language ID average accuracy 97.9% | 96.8%
- Time to first token at concurrency 1: 102 ms | 92 ms.

## Not public / don't invent
- Exact AuT decoder used in pretraining, per-stage data hours for SFT, streaming implementation details beyond the above, the token-level probabilities for our example (any probability bars on screen are illustrative and the caption must say so).

## Running example assets
- assets/qasr_sample.npz: wave (80000 float32, 16 kHz, the sentence 今天下午三点开会，记得带上电脑。 centred in 5 s), logmel (128 × 500, real Whisper-style log-mel, range ≈ −0.68…1.32), frame0 (400 windowed samples of frame 100), spec0 (201 power values of frame 100).
- assets/qasr_sample_24k.wav: the same 5-s sentence; play it in the video with `self.play_clip(path, 5.0, *anims)` (common.py; renders as a 5-s wait silently and is mixed into the narrated build).
