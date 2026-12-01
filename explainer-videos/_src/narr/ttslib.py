"""Offline Chinese narration with sherpa-onnx Kokoro v1.1-zh (Apache-2.0)."""
import os, re
import numpy as np

MODEL_DIR = os.environ.get("KOKORO_DIR", "/tmp/tts/m/kokoro-multi-lang-v1_1")
_LEX = None
_TTS = None

# words the narration script may use that the English lexicon lacks
CUSTOM = {
    "softmax": "soft max", "adamw": "adam w", "kv": "k v", "gpu": "g p u", "cpu": "c p u",
    "llm": "l l m", "vlm": "v l m", "vit": "v i t", "moe": "m o e", "rmsnorm": "r m s norm",
    "layernorm": "layer norm", "flashattention": "flash attention", "pytorch": "pie torch",
    "deepseek": "deep seek", "qwen": "千问", "llava": "lava", "siglip": "sig lip",
    "minimind": "mini mind", "deltanet": "delta net", "smoothquant": "smooth quant",
    "pagedattention": "paged attention", "nvlink": "n v link", "rlhf": "r l h f",
    "logits": "lodge its", "logit": "lodge it", "prefill": "pre fill", "warmup": "warm up",
    "mel": "梅尔", "whisperx": "whisper x", "fbank": "f bank", "embedding": "em bedding",
    "embeddings": "em beddings", "tokenizer": "token izer",
}


def _lex():
    global _LEX
    if _LEX is None:
        _LEX = set()
        for f in ("lexicon-us-en.txt",):
            with open(os.path.join(MODEL_DIR, f), encoding="utf-8") as fh:
                for line in fh:
                    _LEX.add(line.split(" ", 1)[0])
    return _LEX


def _word(w):
    lw = w.lower()
    if lw in CUSTOM:
        return CUSTOM[lw]
    if lw in _lex():
        return lw
    # split letter/digit runs; unknown letter runs are spelled out
    out = []
    for part in re.findall(r"[a-z]+|[0-9]+", lw):
        if part.isdigit():
            out.append(part)
        elif part in CUSTOM:
            out.append(CUSTOM[part])
        elif part in _lex() and len(part) > 2:
            out.append(part)
        else:
            out.extend(list(part))
    return " ".join(out)


def normalize(text):
    """Make a spoken-script line safe for the model: every ASCII word becomes lexicon words or letters."""
    t = text.replace("—", "，").replace("…", "，")
    t = re.sub(r"[A-Za-z][A-Za-z0-9]*", lambda m: " " + _word(m.group(0)) + " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tts():
    global _TTS
    if _TTS is None:
        import sherpa_onnx
        d = MODEL_DIR + "/"
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=d + "model.onnx", voices=d + "voices.bin", tokens=d + "tokens.txt",
                    data_dir=d + "espeak-ng-data", dict_dir=d + "dict",
                    lexicon=d + "lexicon-us-en.txt," + d + "lexicon-zh.txt"),
                num_threads=int(os.environ.get("TTS_THREADS", "2"))),
            rule_fsts=d + "phone-zh.fst," + d + "date-zh.fst," + d + "number-zh.fst",
            max_num_sentences=1)
        _TTS = sherpa_onnx.OfflineTts(cfg)
    return _TTS


def synth(text, sid, speed=1.0):
    a = tts().generate(normalize(text), sid=sid, speed=speed)
    x = np.asarray(a.samples, dtype=np.float32)
    # trim leading/trailing near-silence so timing is tight
    thr = 0.01
    nz = np.where(np.abs(x) > thr)[0]
    if len(nz):
        x = x[max(0, nz[0] - int(0.03 * a.sample_rate)): nz[-1] + int(0.08 * a.sample_rate)]
    return x, a.sample_rate
