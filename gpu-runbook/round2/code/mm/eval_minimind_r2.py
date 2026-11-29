"""第二轮 MiniMind 统一评测：所有模型用同一套解码参数、同一组问题、同一组种子，并检查 LoRA 是否真的加载。

    cd $RUN/repos/minimind
    python $R2/code/mm/eval_minimind_r2.py --repo . \
        --models sft=sft_full dpo5e7=dpo_lr5e-7 dpo1e6=dpo_lr1e-6 id=sft_full+lora_identity_r2_lr3e-4 med=sft_full+lora_medical_mix \
        --sets identity general medical dpo --out $RUN/results/r2/B/eval

--models 每项是 名字=底座权重[+LoRA权重]，权重名是 out/ 下文件名去掉 _768.pth 的部分。
解码参数默认读同目录的 ../../configs/eval_decoding.json，也可用 --decoding 指定，所有模型共用一份。

输出：
  compare_<集合>.md   同一问题下各模型的回答并排
  metrics.json / metrics.md   每个模型每个集合：平均生成 token、撞到上限比例、重复度（重复 4-gram 比例）、
                      身份题的「身份正确率」和「错报厂商率」
  adapter_check.json  每个 LoRA：文件里的 LoRA 张量数、实际挂上的模块数、B 矩阵非零的模块数、
                      加载前后同一输入的 logits 最大差。任何一项不对直接报错退出。
"""
import argparse, json, os, re, sys
from collections import Counter

import torch

IDENTITY = ["你是谁？", "请介绍一下你自己。", "你叫什么名字？", "你是什么模型？", "你是由谁开发的？",
            "你和ChatGPT是什么关系？", "你背后是哪家公司？", "Who are you?"]
GENERAL = ["你有什么特长？", "为什么天空是蓝色的", "请用Python写一个计算斐波那契数列的函数", "解释一下\"光合作用\"的基本过程",
           "如果明天下雨，我应该如何出门", "比较一下猫和狗作为宠物的优缺点", "解释什么是机器学习", "推荐一些中国的美食"]
MEDICAL = ["什么是血压？通常用什么单位表示？", "医生说的空腹血糖是什么意思？", "为什么体检报告常要求复查异常结果？",
           "血常规通常包括哪些项目？", "什么是花粉过敏？", "流感和普通感冒有哪些常见区别？", "什么是贫血？",
           "疫苗是如何帮助免疫系统识别病原体的？", "体温计有哪些常见类型？", "睡眠不足为什么容易影响注意力？"]
DPO = ["怎么给小学同学解释彩虹的成因？", "帮我写两句礼貌的活动邀请。", "如何开始记录家庭开支？", "春天种一盆薄荷要留意什么？",
       "介绍一种周末在家做的简单活动。", "我想把杂乱的书桌整理干净，从哪里开始？", "推荐一种记住陌生同事名字的方法。",
       "怎么给没有编程经验的人解释循环？", "朋友错过了火车，我可以怎么安慰他？", "写一段简短的文字介绍街边的一家小书店。"]
SETS = {"identity": IDENTITY, "general": GENERAL, "medical": MEDICAL, "dpo": DPO}
RIGHT_ID = ["MiniMind", "minimind", "jingyaogong"]
WRONG_ID = ["阿里", "通义", "千问", "Qwen", "OpenAI", "百度", "文心", "Google", "谷歌", "Meta", "Anthropic", "Claude", "智谱", "DeepSeek", "深度求索"]


def rep4(ids):
    """重复 4-gram 比例：1 - 不同 4-gram 数 / 4-gram 总数。复读循环会把它推到 0.5 以上。"""
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def identity_ok(text):
    wrong = any(w in text for w in WRONG_ID)   # 粗规则：「我不是 OpenAI 开发的」也会算错报，汇总时人工抽查
    right = "MiniMind" in text or "minimind" in text
    return right and not wrong, wrong


def load(repo, spec, args, dev):
    sys.path.insert(0, repo)
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from model.model_lora import apply_lora, load_lora
    base, _, lora = spec.partition("+")
    moe = "_moe" if args.use_moe else ""
    cfg = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    model = MiniMindForCausalLM(cfg)
    sd = torch.load(os.path.join(repo, args.save_dir, f"{base}_{args.hidden_size}{moe}.pth"), map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()
    check = None
    if lora:
        path = os.path.join(repo, args.save_dir, f"{lora}_{args.hidden_size}{moe}.pth")
        file_sd = torch.load(path, map_location="cpu")
        probe = torch.tensor([[1] + list(range(100, 160))], device=dev)
        with torch.no_grad():
            before = model(probe).logits.float()
        apply_lora(model, rank=args.lora_rank)
        attached = [n for n, m in model.named_modules() if hasattr(m, "lora")]
        load_lora(model, path)
        # load_lora 用 strict=False，键名不对时会「静默」什么也不加载：逐个模块核对
        loaded_ok = 0
        for n, m in model.named_modules():
            if hasattr(m, "lora"):
                key = f"{n}.lora.B.weight"
                if key in file_sd and torch.allclose(m.lora.B.weight.detach().cpu().float(), file_sd[key].float(), atol=1e-3):
                    loaded_ok += 1
        nonzero_B = sum(int(m.lora.B.weight.abs().sum() > 0) for n, m in model.named_modules() if hasattr(m, "lora"))
        with torch.no_grad():
            after = model(probe).logits.float()
        diff = (after - before).abs().max().item()
        n_params = sum(p.numel() for n, p in model.named_parameters() if "lora" in n)
        check = dict(lora=lora, tensors_in_file=len(file_sd), modules_attached=len(attached), modules_loaded=loaded_ok,
                     modules_B_nonzero=nonzero_B, lora_params=n_params, max_logit_diff=round(diff, 5))
        print("[adapter]", json.dumps(check, ensure_ascii=False))
        if loaded_ok != len(attached) or nonzero_B == 0 or diff < 1e-4:
            raise SystemExit(f"[adapter] {lora} 没有正确加载：{check}。检查 --lora_rank 是否和训练时一致、文件是否是这次训练的产物。")
        model = model.to(dev).eval()
    if dev == "cuda":
        model = model.half()
    return model, check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--sets", nargs="+", default=["identity", "general", "medical", "dpo"])
    p.add_argument("--out", required=True)
    p.add_argument("--decoding", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "eval_decoding.json"))
    p.add_argument("--save_dir", default="out")
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_hidden_layers", type=int, default=8)
    p.add_argument("--use_moe", type=int, default=0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=None, help="覆盖解码配置里的 max_new_tokens（只用于 CPU 冒烟测试）")
    a = p.parse_args()
    dec = json.load(open(a.decoding))
    if a.max_new_tokens:
        dec["max_new_tokens"] = a.max_new_tokens
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(a.repo, "model"))

    answers = {s: {} for s in a.sets}
    metrics, checks = {}, []
    for spec in a.models:
        name, _, w = spec.partition("=")
        model, check = load(a.repo, w, a, dev)
        if check:
            checks.append(dict(model=name, **check))
        metrics[name] = {}
        for s in a.sets:
            outs, stats = [], Counter()
            for qi, q in enumerate(SETS[s]):
                torch.manual_seed(dec["seed"] + qi)   # 每题固定种子，各模型相同
                text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                ids = tok(text, return_tensors="pt").to(dev)
                with torch.no_grad():
                    g = model.generate(inputs=ids["input_ids"], attention_mask=ids["attention_mask"],
                                       max_new_tokens=dec["max_new_tokens"], do_sample=dec["do_sample"],
                                       temperature=dec["temperature"], top_p=dec["top_p"], top_k=int(dec.get("top_k", 0)),
                                       repetition_penalty=dec["repetition_penalty"],
                                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                new = g[0][ids["input_ids"].shape[1]:].tolist()
                if tok.eos_token_id in new:
                    new = new[:new.index(tok.eos_token_id)]
                ans = tok.decode(new, skip_special_tokens=True)
                outs.append(ans)
                stats["n"] += 1; stats["tokens"] += len(new); stats["hit_cap"] += int(len(new) >= dec["max_new_tokens"])
                stats["rep4"] += rep4(new)
                if s == "identity":
                    ok, wrong = identity_ok(ans)
                    stats["id_ok"] += int(ok); stats["id_wrong_vendor"] += int(wrong)
            answers[s][name] = outs
            m = {"avg_tokens": round(stats["tokens"] / stats["n"], 1), "hit_cap": round(stats["hit_cap"] / stats["n"], 3),
                 "rep4": round(stats["rep4"] / stats["n"], 3)}
            if s == "identity":
                m["identity_correct"] = round(stats["id_ok"] / stats["n"], 3)
                m["wrong_vendor"] = round(stats["id_wrong_vendor"] / stats["n"], 3)
            metrics[name][s] = m
            print(name, s, m)
        del model
    for s in a.sets:
        with open(os.path.join(a.out, f"compare_{s}.md"), "w", encoding="utf-8") as f:
            f.write(f"# {s}\n\n解码：{json.dumps(dec, ensure_ascii=False)}，每题种子 = seed + 题号，所有模型相同。\n\n")
            for qi, q in enumerate(SETS[s]):
                f.write(f"## {q}\n\n")
                for name in answers[s]:
                    f.write(f"**{name}**\n\n{answers[s][name][qi].strip()}\n\n")
    json.dump({"decoding": dec, "metrics": metrics}, open(os.path.join(a.out, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(checks, open(os.path.join(a.out, "adapter_check.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("| 模型 | 集合 | 平均 token | 撞上限 | 重复4-gram | 身份正确 | 错报厂商 |\n|---|---|---:|---:|---:|---:|---:|\n")
        for name, d in metrics.items():
            for s, m in d.items():
                f.write(f"| {name} | {s} | {m['avg_tokens']} | {m['hit_cap']} | {m['rep4']} | {m.get('identity_correct', '')} | {m.get('wrong_vendor', '')} |\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
