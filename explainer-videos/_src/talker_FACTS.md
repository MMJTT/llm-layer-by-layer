# Omni Talker / speech generation facts (checked Dec 5 2026)
Sources: Qwen2.5-Omni technical report (arXiv 2503.20215, PDF in QwenLM/Qwen2.5-Omni repo); Qwen3-Omni technical report (arXiv 2509.17765, PDF in QwenLM/Qwen3-Omni repo); Hugging Face transformers modeling/configuration code for qwen2_5_omni and qwen3_omni_moe (main, Dec 2026); released config.json of Qwen/Qwen2.5-Omni-7B and Qwen/Qwen3-Omni-30B-A3B-Instruct.

## Qwen2.5-Omni-7B
- Thinker: 28 layers, hidden 3584. Output audio 24 kHz.
- Talker: dual-track autoregressive Transformer decoder (inspired by Mini-Omni). 24 layers, hidden 896, 12 heads, 4 KV heads, head_dim 128. Vocab 8448 (codec codes + specials, codec pad 8292, start 8293, end 8294).
- Talker input each step = codec embedding of previous code (3584-d table) + Thinker last-layer hidden state of the next reply text token + Thinker token embedding of that text token; sum, then Linear 3584 -> 896. One text position per codec step; when text runs out, text-pad embedding (after a text-eos). Codes stop at codec end token.
- Report: hidden states convey tone/attitude before text is finished; semantic hidden states of phonetically different words can be similar, so the sampled discrete text token is also given. No word-level / timestamp alignment needed.
- Codec "qwen-tts-tokenizer": single codebook; codes at 50 Hz (DiT repeats each code 2x into mel frames at 100 frames/s). Codebook ~8k entries (DiT num_embeds 8193) - say "about 8 thousand", not exact.
- Token2Wav: flow-matching DiT (22 layers, dim 1024) code -> 80-band mel at 100 frames/s; sampling: start from Gaussian noise, ODE with RK4, default 10 steps, CFG 0.5. Then modified BigVGAN mel -> waveform, upsample 5*3*2*2*2*2 = 240 samples per mel frame (24000/100).
- Speaker timbre: token2wav gets speaker conditioning vector + reference mel (voices Chelsie, Ethan).
- Streaming: sliding-window block attention in DiT: receptive field 4 blocks = current + lookback 2 + lookahead 1. Mel generated chunk by chunk; BigVGAN also chunked. Needs the look-ahead block of codes before rendering.
- Talker training 3 stages: ICL context continuation; DPO (reward from WER and punctuation pause error); multi-speaker instruction / speaker fine-tuning. Timbre disentanglement.

## Qwen3-Omni-30B-A3B
- Table 1: AuT audio encoder 650M; vision SigLIP2-So400M 540M; Thinker MoE 30B-A3B; Talker MoE 3B-A0.3B; MTP dense transformer 80M; Code2wav ConvNet 200M. First-packet latency 234 ms (audio) / 547 ms (video).
- Thinker: 48 layers, hidden 2048, 8 experts active.
- Talker: 20 layers, hidden 1024, 128 experts, 6 active, vocab 3072 (2048 codes + specials). Text parts: Thinker *token embedding* (not hidden state) via text_projection MLP. Multimodal (audio/visual) parts: Thinker hidden state from a middle layer (accept_hidden_layer 24) via hidden_projection MLP. Report: Talker no longer consumes Thinker's high-level text representations; reasons: text tokens and embeddings information-equivalent; decoupling lets RAG/function calling/safety filters intervene in text; Thinker and Talker can have separate system prompts.
- Voice chosen by a speaker id codec token (chelsie, ethan, aiden).
- Codec: RVQ, 16 codebooks (num_code_groups 16, num_quantizers 16), each 2048 entries (11 bits). 12.5 frames/s (80 ms). -> 16 x 11 = 176 bits/frame, x12.5 = 2200 bit/s.
- Each Talker step: input = sum of 16 codebook embeddings of previous frame + next text embedding (pad after text ends). Linear head predicts code layer 0. Then MTP (code predictor: 5 layers, hidden 1024, 15 heads, one per residual layer) generates layers 1..15 autoregressively from [Talker last hidden, embedding of code 0]. Fixed 15 steps.
- Code2Wav: per-layer embedding lookup (16 x 2048 table rows), mean over 16, 8-layer causal transformer (sliding window 72 frames), 2 transposed-conv upsamples x2 x2, then causal conv decoder x8 x5 x4 x3 -> 1920 samples per frame = 80 ms at 24 kHz. Left-context only: waveform for each frame can be output as soon as that frame's codes exist.
- Table 2 (1 concurrency): tail packet preprocessing 72 ms; Thinker TTFT 88; Talker TTFT 57; MTP 14 ms/token; codec decoder 3 ms/code; total 234 ms audio. Talker 140 tokens/s; RTF 0.47.
- Chunked prefill + asynchronous prefill: when Thinker finishes prefilling a chunk, its outputs prefill Talker's chunk while Thinker prefills the next.
- Talker training 4 stages: hundreds of millions of speech data with multimodal context; CPT with high-quality data + long context; DPO on multilingual preference pairs; speaker fine-tuning.
- Input and output audio code rates 12.5 Hz (report).
