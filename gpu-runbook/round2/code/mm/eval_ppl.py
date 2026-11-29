"""第二轮预训练对齐：在同一份留出文本上、用同一个最大长度，给多个 MiniMind 权重算平均每 token loss。

第一轮 A1（mini，max_seq_len 768）和 A2（full，max_seq_len 380）的训练 loss 不能直接比：
截断长度不同，被算进 loss 的 token 不同（长样本的后半段有更多上下文、loss 更低），数据量和轮数也不同。
这个脚本把「长度」这一项拿掉：所有权重都在同一批文本、同一个 L 下算 loss。

    cd $RUN/repos/minimind
    python $R2/code/mm/eval_ppl.py --repo . --weights pretrain_mini pretrain_mini_s380 pretrain_full \
        --heldout_from dataset/pretrain_t2t.jsonl --exclude dataset/pretrain_t2t_mini.jsonl \
        --n 2000 --lens 380 768 --out $RUN/results/r2/A/heldout_loss.json

留出文本：从 --heldout_from 文件末尾取 n 条，跳过在 --exclude 文件里出现过的（按 text 的 md5）。
注意 full 权重训练时见过这些文本一次（1 个 epoch），mini 权重没见过；报告里要写明这一点。
如果有两边都没见过的文本（比如自己另找的一段语料），用 --heldout_file 直接指定，结论更干净。
"""
import argparse, hashlib, json, os, sys

import torch
import torch.nn.functional as F


def md5(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()


def tail_texts(path, n, exclude=None, chunk=64 << 20):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(max(0, size - chunk))
        if size > chunk:
            f.readline()   # 丢掉被截断的半行
        lines = f.read().decode("utf-8", errors="ignore").splitlines()
    out = []
    for line in reversed(lines):
        if not line.strip():
            continue
        t = json.loads(line)["text"]
        if exclude and md5(t) in exclude:
            continue
        out.append(t)
        if len(out) >= n:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--weights", nargs="+", required=True, help="out/ 下的权重名，不带 _768.pth")
    p.add_argument("--heldout_from")
    p.add_argument("--exclude", help="把这个文件里的文本从留出集排除（按 md5）")
    p.add_argument("--heldout_file", help="直接给一个 jsonl（每行 {\"text\": ...}）当留出集")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--lens", type=int, nargs="+", default=[380, 768])
    p.add_argument("--save_dir", default="out")
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_hidden_layers", type=int, default=8)
    p.add_argument("--use_moe", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(a.repo, "model"))

    if a.heldout_file:
        texts = [json.loads(l)["text"] for l in open(a.heldout_file, encoding="utf-8") if l.strip()][:a.n]
    else:
        exclude = None
        if a.exclude:
            exclude = set()
            with open(a.exclude, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        exclude.add(md5(json.loads(line)["text"]))
            print(f"[heldout] 排除集 {len(exclude)} 条")
        texts = tail_texts(a.heldout_from, a.n, exclude)
    print(f"[heldout] {len(texts)} 条")
    raw = [tok(t, add_special_tokens=False).input_ids for t in texts]
    lens = [len(r) + 2 for r in raw]
    dist = {f">{L}": round(sum(x > L for x in lens) / len(lens), 3) for L in a.lens}
    print("[heldout] token 长度中位数", sorted(lens)[len(lens) // 2], "超过各长度的比例", dist)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    moe = "_moe" if a.use_moe else ""
    res = {"n_texts": len(texts), "median_tokens": sorted(lens)[len(lens) // 2], "frac_longer_than": dist, "loss": {}}
    for w in a.weights:
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=a.hidden_size, num_hidden_layers=a.num_hidden_layers, use_moe=bool(a.use_moe)))
        model.load_state_dict(torch.load(os.path.join(a.repo, a.save_dir, f"{w}_{a.hidden_size}{moe}.pth"), map_location="cpu"), strict=True)
        model = model.to(dev).eval()
        if dev == "cuda":
            model = model.to(torch.bfloat16)
        res["loss"][w] = {}
        for L in a.lens:
            tot, cnt = 0.0, 0
            for i in range(0, len(raw), a.batch_size):
                batch = [[tok.bos_token_id] + r[:L - 2] + [tok.eos_token_id] for r in raw[i:i + a.batch_size]]
                m = max(map(len, batch))
                ids = torch.full((len(batch), m), tok.pad_token_id, dtype=torch.long)
                for j, b in enumerate(batch):
                    ids[j, :len(b)] = torch.tensor(b)
                ids = ids.to(dev)
                labels = ids.clone(); labels[ids == tok.pad_token_id] = -100
                with torch.no_grad():
                    logits = model(ids).logits.float()
                l = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
                tot += l.item(); cnt += int((labels[:, 1:] != -100).sum())
            res["loss"][w][str(L)] = round(tot / cnt, 4)
            print(f"{w:24s} L={L:4d} heldout_loss={tot / cnt:.4f}")
        del model
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
