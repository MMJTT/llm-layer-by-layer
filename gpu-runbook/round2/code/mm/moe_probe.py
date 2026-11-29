"""D1：统计 MiniMind-MoE 每层各专家的负载，比较「有 / 无负载均衡辅助损失」两次预训练。

    python moe_probe.py --repo ~/llm-gpu-runs/repos/minimind --weight out_aux/pretrain_aux_768_moe.pth \
        --data dataset/pretrain_t2t_mini.jsonl --skip 2000000 --n 2000 --out results/D1/aux.json
输出每层的专家负载占比、最大负载 / 平均负载（越接近 1 越均衡，4 专家时最大可到 4）、路由熵（满值 ln4≈1.386）。
--skip：跳过前若干行，取训练时没见过的那部分文本（训练用了 head 截出的子集时有效）。
"""
import argparse, json, math, os, sys

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--weight", required=True)
    p.add_argument("--data", required=True, help="相对 repo 的路径或绝对路径")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--max_len", type=int, default=340)
    p.add_argument("--out", required=True)
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_hidden_layers", type=int, default=8)
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(a.repo, "model"))
    cfg = MiniMindConfig(hidden_size=a.hidden_size, num_hidden_layers=a.num_hidden_layers, use_moe=True)
    model = MiniMindForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(torch.load(a.weight, map_location="cpu"), strict=False)
    bad = [k for k in missing if "gate" in k or "experts" in k or "embed" in k]
    print(f"missing={len(missing)} unexpected={len(unexpected)}", missing[:5], unexpected[:5])
    assert not bad, f"权重没对上，MoE相关参数缺失：{bad[:5]}（--weight 是不是 MoE 权重？）"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval().to(torch.bfloat16 if dev == "cuda" else torch.float32)

    E = cfg.num_experts
    counts = {}
    def hook(name):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            idx = torch.topk(torch.softmax(mod.gate(x).float(), -1), k=cfg.num_experts_per_tok, dim=-1).indices
            counts[name] = counts.get(name, torch.zeros(E)) + torch.bincount(idx.flatten().cpu(), minlength=E).float()
        return f
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, MOEFeedForward)]
    for n, m in layers:
        m.register_forward_hook(hook(n))

    path = a.data if os.path.isabs(a.data) else os.path.join(a.repo, a.data)
    texts = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < a.skip:
                continue
            texts.append(json.loads(line)["text"])
            if len(texts) >= a.n:
                break
    with torch.no_grad():
        for i in range(0, len(texts)):   # 一次一条，避免把 padding 也算进负载
            b = tok(texts[i:i + 1], return_tensors="pt", truncation=True, max_length=a.max_len)
            model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev))

    res = {}
    for n, c in counts.items():
        frac = (c / c.sum()).tolist()
        ent = -sum(q * math.log(q) for q in frac if q > 0)
        res[n] = dict(load=[round(q, 4) for q in frac], max_over_mean=round(max(frac) * E, 3), entropy=round(ent, 4))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for n, r in res.items():
        print(f"{n:28s} max/mean={r['max_over_mean']:.2f} entropy={r['entropy']:.3f} load={r['load']}")


if __name__ == "__main__":
    main()
