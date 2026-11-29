"""GSM8K 第二轮共用部分：严格判分、数据读取、生成后端。r1zero_v2.py 和 gsm8k_filter.py 都 import 这里。

第一轮的问题：判分只在回答里找 <answer>…</answer>，不要求整段格式正确；同时格式奖励 0.5 单独给。
训练前 Base 的格式通过率只有 87.79%，GRPO 后到 100%，而准确率从 86.35% 到 89.84%，
这 3.5 个点里有多少是「格式学会了」而不是「题会做了」，分不开。

第二轮的判分：
  strict   整段必须是「思考 </think> <answer>…</answer>」并且 answer 里最后一个数等于标准答案，才算对（训练奖励和主指标都用它）
  lenient  第一轮的判法，只看 <answer> 里最后一个数（只用来和第一轮对照）
  acc_given_format  格式正确的回答里 strict 的正确率，最能说明「会不会做题」
"""
import json, random, re

TEMPLATE = ("A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
            "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
            "The reasoning process is enclosed within <think> </think> and the final answer within <answer> </answer> tags, "
            "and the answer is a single number.\nUser: {q}\nAssistant: <think>")
REFLECT = ["wait", "re-check", "recheck", "double-check", "double check", "let me verify", "let me check",
           "mistake", "reconsider"]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
FORMAT = re.compile(r"^(?:(?!<answer>|</think>).)*</think>\s*<answer>((?:(?!<answer>|</answer>).)*)</answer>\s*$", re.S)


def norm(x):
    x = (x or "").replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return x


def last_num(s):
    nums = NUM.findall(s or "")
    return norm(nums[-1]) if nums else None


def format_ok(text):
    """整段回答只有一个 </think>、一个 <answer>…</answer>，且 </answer> 后面没有别的内容。"""
    return FORMAT.match(text or "") is not None


def strict_correct(text, gold):
    m = FORMAT.match(text or "")
    return float(m is not None and last_num(m.group(1)) == norm(gold))


def lenient_correct(text, gold):
    m = re.search(r"<answer>(.*?)</answer>", text or "", re.S)
    return float(m is not None and last_num(m.group(1)) == norm(gold))


def reflects(text):
    return float(any(w in (text or "").lower() for w in REFLECT))


def load(split, synthetic=False, n=None, train_file=None):
    """返回 [{id, question, answer, prompt}]。train_file 是 jsonl，每行至少有 question 和 answer（数字）。"""
    if train_file:
        rows = [json.loads(l) for l in open(train_file, encoding="utf-8")]
    elif synthetic:   # 离线冒烟测试
        rng = random.Random(0 if split == "train" else 1)
        rows = []
        for i in range(n or 64):
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            rows.append({"id": f"{split}-{i}", "question": f"What is {a}+{b}?", "answer": str(a + b)})
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=split)
        rows = [{"id": f"{split}-{i}", "question": r["question"], "answer": r["answer"].split("####")[-1].strip()}
                for i, r in enumerate(ds)]
    for i, r in enumerate(rows):
        r.setdefault("id", f"{split}-{i}")
        r["prompt"] = TEMPLATE.format(q=r["question"])
    return rows[:n] if n else rows


class Gen:
    """vLLM 优先；没装 vLLM（本地 CPU 冒烟）时退回 HF generate。"""

    def __init__(self, path, tp=1, mem=0.85, seed=0, max_model_len=4096):
        try:
            from vllm import LLM, SamplingParams
            self.SP, self.kind = SamplingParams, "vllm"
            self.llm = LLM(model=path, tensor_parallel_size=tp, gpu_memory_utilization=mem, max_model_len=max_model_len, seed=seed)
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.kind, self.torch = "hf", torch
            torch.manual_seed(seed)
            self.tok = AutoTokenizer.from_pretrained(path); self.tok.padding_side = "left"
            self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(path).eval()

    def __call__(self, prompts, n=1, temperature=0.0, max_tokens=1024, top_p=1.0):
        """返回 list[list[str]]：每个 prompt n 条回答。"""
        if self.kind == "vllm":
            sp = self.SP(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
            return [[c.text for c in o.outputs] for o in self.llm.generate(prompts, sp, use_tqdm=False)]
        out = []
        for i in range(0, len(prompts), 16):
            b = self.tok(prompts[i:i + 16], return_tensors="pt", padding=True)
            with self.torch.no_grad():
                g = self.model.generate(**b, max_new_tokens=max_tokens, do_sample=temperature > 0, num_return_sequences=n,
                                        temperature=temperature if temperature > 0 else None, top_p=top_p if temperature > 0 else None,
                                        pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [texts[j * n:(j + 1) * n] for j in range(len(texts) // n)]
        return out
