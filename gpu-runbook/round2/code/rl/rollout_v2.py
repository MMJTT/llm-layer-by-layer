"""多轮工具调用 rollout（评测和通过率筛题共用）。vLLM 或 HF generate 两种后端，解码参数由调用方给，所有对比共用一套。"""
import json, re

import memhard_v2 as H

CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse(text):
    calls = []
    for m in CALL_RE.finditer(text):
        try:
            c = json.loads(m.group(1))
            args = c.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": c.get("name"), "arguments": args})
        except Exception:
            calls.append({"name": None, "arguments": {}})
    return calls


class HFGen:
    def __init__(self, path, tiny=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if tiny:
            import memagent as M
            self.tok = M.load_tokenizer()
        else:
            self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()

    def __call__(self, prompts, temperature, max_new, top_p=1.0):
        outs = []
        for i in range(0, len(prompts), 32):
            b = self.tok(prompts[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            with self.torch.no_grad():
                g = self.model.generate(**b, max_new_tokens=max_new, do_sample=temperature > 0,
                                        temperature=temperature if temperature > 0 else None, top_p=top_p if temperature > 0 else None,
                                        pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=False)
        stops = [t for t in [self.tok.eos_token, "<|im_end|>", "<|endoftext|>"] if t]
        cleaned = []
        for o in outs:
            for s in stops:
                o = o.split(s)[0]
            cleaned.append(o)
        return cleaned


class VLLMGen:
    def __init__(self, path, tp=1, mem=0.85, seed=0):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(path)
        self.llm = LLM(model=path, tensor_parallel_size=tp, gpu_memory_utilization=mem, max_model_len=4096, seed=seed)

    def __call__(self, prompts, temperature, max_new, top_p=1.0):
        sp = self.SP(temperature=temperature, top_p=top_p, max_tokens=max_new)
        return [o.outputs[0].text for o in self.llm.generate(prompts, sp, use_tqdm=False)]


def make_gen(backend, model, tiny=False, tp=1, mem=0.85, seed=0):
    return VLLMGen(model, tp, mem, seed) if backend == "vllm" else HFGen(model, tiny)


def rollout(gen, items, temperature, max_turns=6, max_new=256, top_p=1.0):
    """每个 item 跑一条轨迹。返回 state 列表：item、store（含 log）、msgs、final、n_turns、format_error。"""
    states = []
    for it in items:
        states.append(dict(item=it, store=H.Store(it["entries"]), done=False, final="", format_error=False,
                           msgs=[{"role": "system", "content": H.SYSTEM}, {"role": "user", "content": it["user"]}]))
    for turn in range(max_turns):
        act = [s for s in states if not s["done"]]
        if not act:
            break
        prompts = [gen.tok.apply_chat_template(s["msgs"], tools=H.TOOLS_SCHEMA, add_generation_prompt=True, tokenize=False) for s in act]
        outs = gen(prompts, temperature, max_new, top_p)
        for s, text in zip(act, outs):
            calls = parse(text)
            if not calls or turn == max_turns - 1:
                s["msgs"].append({"role": "assistant", "content": text}); s["final"] = text; s["done"] = True
                s["format_error"] = "<tool_call>" in text
                continue
            s["msgs"].append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": c} for c in calls]})
            for c in calls:
                if c["name"] == "memory_search" and "query" in c["arguments"]:
                    res = s["store"].search(c["arguments"]["query"])
                else:
                    res = f"工具调用出错：{c['name']}"
                    s["format_error"] = True
                s["msgs"].append({"role": "tool", "name": c["name"] or "unknown", "content": res})
    for s in states:
        s["answer"] = H.judge(s["item"], s["final"])
        s["retrieval"] = H.retrieval_score(s["item"], s["store"].log)
        s["format"] = H.format_score(s["final"], len(s["store"].log)) * (0.0 if s["format_error"] else 1.0)
        s["reward"] = (H.REWARD_WEIGHTS["answer"] * s["answer"] + H.REWARD_WEIGHTS["retrieval"] * s["retrieval"]
                       + H.REWARD_WEIGHTS["format"] * s["format"])
    return states
