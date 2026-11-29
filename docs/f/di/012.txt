# 真实的小流水线：MiniMind 玩具模型 4 层 → 4 个 rank（stage），send/recv 传激活和梯度
# 分别用 GPipe 和 1F1B 两种调度跑同一个 batch，验证梯度与单进程一致，并统计每个 stage 峰值存了多少激活
import io, json, contextlib, torch, torch.nn.functional as F, torch.distributed as dist
import mm_lite as M, dl_utils as U

dist.init_process_group("gloo")
R, P = dist.get_rank(), dist.get_world_size()          # P = 流水线级数（stage 数）
with contextlib.redirect_stdout(io.StringIO()):
    model = M.load_toy("pretrain"); ref = M.load_toy("pretrain")
cfg = model.config
assert cfg.num_hidden_layers % P == 0
LPS = cfg.num_hidden_layers // P                        # 每个 stage 的层数
MB, NMB, H = 1, 8, cfg.hidden_size                      # micro-batch 大小 1，共 8 个 micro-batch（全局 batch 8）

# 数据：一位数加法句子，去掉 padding 保证每个 micro-batch token 数相同
tok = M.MiniTokenizer()
seqs = [tok(f"{a}+{b}={a+b}，{b}加{a}等于{a+b}。").input_ids for a in range(10) for b in range(10)]
T = min(len(s) for s in seqs)
data = torch.tensor([s[:T] for s in seqs[:MB * NMB]])
micro = list(data.split(MB))
pos = (model.model.freqs_cos[:T], model.model.freqs_sin[:T])

# ---------- 本 stage 拥有的模块 ----------
my_layers = model.model.layers[R * LPS:(R + 1) * LPS]
first, last = R == 0, R == P - 1
own = {}                                                  # 名字 -> 参数（用于和参照比较）
for n, p in model.named_parameters():
    if any(n.startswith(f"model.layers.{i}.") for i in range(R * LPS, (R + 1) * LPS)): own[n] = p
if first: own["model.embed_tokens.weight"] = model.model.embed_tokens.weight
if last:  own["model.norm.weight"] = model.model.norm.weight; own["lm_head.weight"] = model.lm_head.weight   # 与 embedding 共享

def stage_forward(inp, i):
    h = model.model.embed_tokens(inp) if first else inp
    for layer in my_layers: h, _ = layer(h, pos)
    if not last: return h
    logits = model.lm_head(model.model.norm(h))
    x, y = logits[:, :-1], micro[i][:, 1:]
    return F.cross_entropy(x.reshape(-1, x.size(-1)), y.reshape(-1)) / NMB   # 每个 micro-batch 的 loss / m，累加 = 全局平均

# ---------- 参照：单进程完整模型、完整 batch ----------
loss_ref = ref(data, labels=data).loss; loss_ref.backward()
ref_grads = {n: p.grad for n, p in ref.named_parameters()}
ref_grads["lm_head.weight"] = ref.lm_head.weight.grad

# ---------- 调度 ----------
def gpipe(m):           # 先所有 micro-batch 前向，再所有反向
    return [("F", i) for i in range(m)] + [("B", i) for i in reversed(range(m))]
def one_f_one_b(m, p, r):   # PipeDream-Flush：warmup 个前向，然后 1F1B 交替，最后 cooldown 个反向
    warm = min(p - r - 1, m); ops = [("F", i) for i in range(warm)]
    f, b = warm, 0
    while f < m:
        ops.append(("F", f)); f += 1
        ops.append(("B", b)); b += 1
    ops += [("B", i) for i in range(b, m)]
    return ops

SENT = [0]
def run(ops):
    acts, pend, live_b, peak_b, peak_n, trace = {}, [], 0, 0, 0, []
    total_loss = 0.0
    for kind, i in ops:
        trace.append(f"{kind}{i}")
        if kind == "F":
            if first: inp = micro[i]
            else:
                inp = torch.empty(MB, T, H); dist.recv(inp, src=R - 1, tag=0); inp.requires_grad_()
            with U.saved_tensor_bytes() as s:
                out = stage_forward(inp, i)
            acts[i] = (inp, out, s["bytes"]); live_b += s["bytes"]
            peak_b, peak_n = max(peak_b, live_b), max(peak_n, len(acts))
            if not last:
                buf = out.detach().contiguous(); pend.append(dist.isend(buf, dst=R + 1, tag=0)); pend.append(buf)
                SENT[0] += buf.numel() * 4
            else: total_loss += out.item()
        else:
            inp, out, b = acts.pop(i); live_b -= b
            if last: out.backward()
            else:
                g = torch.empty(MB, T, H); dist.recv(g, src=R + 1, tag=1); out.backward(g)
            if not first:
                buf = inp.grad.contiguous(); pend.append(dist.isend(buf, dst=R - 1, tag=1)); pend.append(buf)
                SENT[0] += buf.numel() * 4
    for w in pend:
        if hasattr(w, "wait"): w.wait()
    return dict(trace=" ".join(trace), peak_n=peak_n, peak_bytes=peak_b, loss=total_loss)

emb_group = dist.new_group([0, P - 1])                  # 首尾 stage 共享 embedding/lm_head 权重 → 单独一个通信组
def finish_and_check():
    w = model.model.embed_tokens.weight                  # rank 0 有 embedding 的梯度，rank P-1 有 lm_head 的梯度
    if first or last: dist.all_reduce(w.grad, group=emb_group)   # 两者相加 = 共享权重的完整梯度（Megatron 也是这样做）
    return max((p.grad - ref_grads[n]).abs().max().item() for n, p in own.items())

res = {}
for name, ops in [("GPipe", gpipe(NMB)), ("1F1B", one_f_one_b(NMB, P, R))]:
    model.zero_grad(set_to_none=True); SENT[0] = 0
    r = run(ops); r["grad_err"] = finish_and_check(); r["sent"] = SENT[0]; res[name] = r
    dist.barrier()

# 用 1F1B 算出的梯度各 stage 自己 step，再与参照 step 后比较
opt = torch.optim.AdamW(list({id(p): p for p in own.values()}.values()), lr=1e-3)
ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-3)
opt.step(); ref_opt.step()
ref_params = dict(ref.named_parameters()); ref_params["lm_head.weight"] = ref.lm_head.weight
step_err = max((p - ref_params[n]).abs().max().item() for n, p in own.items())

n_own = sum(p.numel() for p in {id(p): p for p in own.values()}.values())
desc = (["embedding"] if first else []) + [f"第 {i} 层" for i in range(R * LPS, (R + 1) * LPS)] + (["最后的 RMSNorm", "lm_head（与 embedding 共享权重）"] if last else [])
lines = [f"[stage {R}] 持有 {' + '.join(desc)}，参数 {n_own:,}"]
for name, r in res.items():
    lines.append(f"   {name:5s} 梯度 vs 单进程最大误差 {r['grad_err']:.1e}；峰值同时存 {r['peak_n']} 个 micro-batch 的激活（{r['peak_bytes']/1024:.0f} KB）；"
                 f"发出 {r['sent']/1024:.0f} KB；顺序 {r['trace']}")
lines.append(f"   AdamW 一步后参数 vs 参照最大误差 {step_err:.1e}")
if last: lines.append(f"   流水线 loss（各 micro-batch 求和）{res['GPipe']['loss']:.6f}  vs 单进程 {loss_ref.item():.6f}")
print("\n".join(lines))
print("DATA", json.dumps(dict(rank=R, **{k: {kk: vv for kk, vv in v.items() if kk != 'trace'} for k, v in res.items()}, step_err=step_err)))
dist.destroy_process_group()
