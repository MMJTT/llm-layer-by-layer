"""评测记忆 Agent（困难版）：贪心 pass@1、采样 mean@k / pass@k、「有信号的题」比例、错误归因。

    python eval_memhard.py --model Qwen/Qwen2.5-7B-Instruct --backend vllm --n 500 --k 8 --out results/C0_base
    python eval_memhard.py --model out/grpo_hard --backend vllm --n 500 --k 8 --out results/C3_grpo

「有信号的题」= k 次采样里有对有错的题。GRPO 只能从这些题上学到东西，开训前它应明显大于 0（经验上 >30% 比较健康）。
测两个分布：test（和训练同分布、新随机组合）与 test_heldout（一半目标记录用训练时没见过的类别名）。
"""
import argparse, json, os, random, re, time
from collections import Counter

import memagent as M
import memhard as H

CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse(text):
    calls = []
    for m in CALL_RE.finditer(text):
        try:
            c = json.loads(m.group(1))
            calls.append({"name": c.get("name"), "arguments": c.get("arguments") or {}})
        except Exception:
            calls.append({"name": None, "arguments": {}})
    return calls


class HFGen:
    def __init__(self, path, tiny=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = M.load_tokenizer() if tiny else AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
        self.dev = dev

    def __call__(self, prompts, temperature, max_new):
        outs = []
        for i in range(0, len(prompts), 32):
            b = self.tok(prompts[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            with self.torch.no_grad():
                g = self.model.generate(**b, max_new_tokens=max_new, do_sample=temperature > 0,
                                        temperature=temperature if temperature > 0 else None, top_p=1.0,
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
    def __init__(self, path, tp=1, mem=0.85):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(path)
        self.llm = LLM(model=path, tensor_parallel_size=tp, gpu_memory_utilization=mem, max_model_len=4096)

    def __call__(self, prompts, temperature, max_new):
        sp = self.SP(temperature=temperature, top_p=1.0, max_tokens=max_new)
        return [o.outputs[0].text for o in self.llm.generate(prompts, sp, use_tqdm=False)]


def rollout(gen, items, temperature, max_turns=5, max_new=256):
    """items: list of item dict；每个 item 跑一条轨迹。返回 [(final, msgs, store)]。"""
    states = []
    for it in items:
        states.append(dict(item=it, store=H.HardStore(it["entries"]), done=False, final="",
                           msgs=[{"role": "system", "content": H.SYSTEM_HARD}, {"role": "user", "content": it["user"]}]))
    for turn in range(max_turns):
        act = [s for s in states if not s["done"]]
        if not act:
            break
        prompts = [gen.tok.apply_chat_template(s["msgs"], tools=H.TOOLS_SCHEMA, add_generation_prompt=True, tokenize=False) for s in act]
        outs = gen(prompts, temperature, max_new)
        for s, text in zip(act, outs):
            calls = parse(text)
            if not calls or turn == max_turns - 1:
                s["msgs"].append({"role": "assistant", "content": text}); s["final"] = text; s["done"] = True
                continue
            s["msgs"].append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": c} for c in calls]})
            for c in calls:
                if c["name"] == "memory_search" and "query" in c["arguments"]:
                    res = s["store"].search(c["arguments"]["query"])
                else:
                    res = f"工具调用出错：{c['name']}"
                s["msgs"].append({"role": "tool", "name": c["name"] or "unknown", "content": res})
    return states


def classify(state, score):
    if score >= 1:
        return "correct"
    it, st, final = state["item"], state["store"], state["final"]
    n_search = sum(op == "search" for op, *_ in st.log)
    if n_search == 0:
        return "没调用工具"
    if "<tool_call>" in final:
        return "轮数用完/格式错"
    if any(g is None for g in it["golds"]):
        return "拒答题张冠李戴"
    names = {t: set(H.SYN[t] + H.SYN_HELDOUT[t]) for t in it["targets"]}
    olds = [v for k, v, d in it["entries"] for t, g in zip(it["targets"], it["golds"]) if k in names[t] and v != g]
    if any(v in final for v in olds):
        return "用了旧值"
    if any(w in final for w in ["没告诉过", "不知道", "不记得", "没有记录", "没有找到", "查不到"]):
        return "没换说法就放弃"
    if len(it["targets"]) == 2 and score == 0.5:
        return "组合题漏答一个"
    return "其他"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--out", required=True)
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gen = VLLMGen(a.model, a.tp) if a.backend == "vllm" else HFGen(a.model, a.tiny)
    summary = {"model": a.model, "n": a.n, "k": a.k}
    for split, seed in [("test", 777), ("test_heldout", 778)]:
        rng = random.Random(seed)
        items = [H.make_hard_item(rng, split=split) for _ in range(a.n)]
        t0 = time.time()
        greedy = rollout(gen, items, 0.0)
        g_scores = [H.judge(s["item"], s["final"]) for s in greedy]
        samp = rollout(gen, [it for it in items for _ in range(a.k)], a.temperature)
        s_scores = [H.judge(s["item"], s["final"]) for s in samp]
        per = [s_scores[i * a.k:(i + 1) * a.k] for i in range(a.n)]
        cats = Counter(classify(s, sc) for s, sc in zip(greedy, g_scores))
        calls = [sum(op == "search" for op, *_ in s["store"].log) for s in greedy]
        res = {
            "greedy_pass@1": sum(g_scores) / a.n,
            f"mean@{a.k}": sum(s_scores) / len(s_scores),
            f"pass@{a.k}": sum(any(x >= 1 for x in r) for r in per) / a.n,
            "有信号的题比例": sum(0 < sum(x >= 1 for x in r) < a.k for r in per) / a.n,
            "平均查询次数": sum(calls) / a.n,
            "贪心错误归因": dict(cats),
            "seconds": round(time.time() - t0, 1),
        }
        summary[split] = res
        with open(os.path.join(a.out, f"{split}_samples.jsonl"), "w", encoding="utf-8") as f:
            for s, sc in list(zip(greedy, g_scores))[:40]:
                f.write(json.dumps({"score": sc, "cat": classify(s, sc), "golds": s["item"]["golds"], "msgs": s["msgs"]}, ensure_ascii=False) + "\n")
        print(split, json.dumps(res, ensure_ascii=False))
    with open(os.path.join(a.out, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
