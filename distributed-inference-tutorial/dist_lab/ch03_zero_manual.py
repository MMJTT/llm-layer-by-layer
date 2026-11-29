# 教学版 ZeRO-1 / ZeRO-2 / ZeRO-3（gloo，CPU 进程模拟 GPU）
# 全程 fp32：每个参数 = 参数 4B + 梯度 4B + Adam(m, v) 8B = 16B
import os, torch, torch.nn as nn, torch.distributed as dist

dist.init_process_group("gloo")
R, N = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
DIMS = [32, 256, 256, 256, 32]          # 4 个 Linear 层的 MLP
B_LOCAL, STEPS, LR = 8, 5, 1e-2

# ---------------- 通信量计数器（按 ring 算法每个 rank 实际发送的字节） ----------------
COMM = {}
def count(kind, nbytes):
    COMM[kind] = COMM.get(kind, 0) + nbytes
def all_reduce(t):                       # ring all-reduce：每卡发 2(N-1)/N 份
    count("all_reduce", 2 * (N - 1) / N * t.numel() * t.element_size()); dist.all_reduce(t)
def reduce_scatter(out, inp):            # 每卡发 (N-1)/N 份（按输入的完整大小算）
    count("reduce_scatter", (N - 1) / N * inp.numel() * inp.element_size()); dist.reduce_scatter_tensor(out, inp)
def all_gather(out, inp):                # 每卡发 (N-1)/N 份（按输出的完整大小算）
    count("all_gather", (N - 1) / N * out.numel() * out.element_size()); dist.all_gather_into_tensor(out, inp)

def make_mlp():
    torch.manual_seed(0)
    layers = []
    for i in range(len(DIMS) - 1):
        layers.append(nn.Linear(DIMS[i], DIMS[i + 1]))
        if i < len(DIMS) - 2: layers.append(nn.Tanh())
    return nn.Sequential(*layers)

# 所有 rank 用同一份数据，rank r 只取自己那 B_LOCAL 行
g = torch.Generator().manual_seed(123)
X_ALL = torch.randn(STEPS, N * B_LOCAL, DIMS[0], generator=g)
Y_ALL = torch.randn(STEPS, N * B_LOCAL, DIMS[-1], generator=g)
def local_batch(step):
    sl = slice(R * B_LOCAL, (R + 1) * B_LOCAL)
    return X_ALL[step, sl], Y_ALL[step, sl]

# ---------------- 参照：单进程、完整大 batch（N*B_LOCAL）----------------
ref = make_mlp()
ref_opt = torch.optim.Adam(ref.parameters(), lr=LR)
for s in range(STEPS):
    loss = ((ref(X_ALL[s]) - Y_ALL[s]) ** 2).mean()
    ref_opt.zero_grad(); loss.backward()
    if s == 0: REF_G0 = torch.cat([p.grad.flatten() for p in ref.parameters()])
    ref_opt.step()
REF_FLAT = torch.cat([p.detach().flatten() for p in ref.parameters()])
PSI = REF_FLAT.numel()

G0 = [None]   # 各方案第 1 步同步后的平均梯度（拼回完整向量，仅用于校验）
def gather_full(shard):
    full = torch.empty(shard.numel() * N); dist.all_gather_into_tensor(full, shard.detach().contiguous()); return full

def state_bytes(opt):
    return sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)

# ================= DDP：完整参数 + 完整梯度 + 完整 Adam 状态 =================
def run_ddp():
    model = make_mlp(); opt = torch.optim.Adam(model.parameters(), lr=LR)
    for s in range(STEPS):
        x, y = local_batch(s)
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward()
        flat_g = torch.cat([p.grad.flatten() for p in model.parameters()])
        all_reduce(flat_g); flat_g /= N                      # 梯度求平均（第 2 章）
        off = 0
        for p in model.parameters():
            p.grad.copy_(flat_g[off:off + p.numel()].view_as(p)); off += p.numel()
        if s == 0: G0[0] = flat_g.clone()
        opt.step()
    flat = torch.cat([p.detach().flatten() for p in model.parameters()])
    held = dict(param=PSI * 4, grad=PSI * 4, optim=state_bytes(opt))
    return flat, held

# ================= ZeRO-1 / ZeRO-2：用一个 flat 向量管理全部参数 =================
def build_flat(model):
    """把所有参数搬进一块连续的 flat 缓冲区（长度补齐到 N 的倍数），参数变成它的 view。"""
    numel = sum(p.numel() for p in model.parameters())
    padded = (numel + N - 1) // N * N
    flat = torch.zeros(padded)
    off = 0
    for p in model.parameters():
        n = p.numel(); flat[off:off + n].copy_(p.data.flatten()); p.data = flat[off:off + n].view_as(p); off += n
    return flat, padded // N

def run_zero12(stage):
    model = make_mlp()
    flat, S = build_flat(model)
    my = slice(R * S, (R + 1) * S)                            # 我负责的那一片
    shard = nn.Parameter(flat[my])                            # 与 flat 共享存储：优化器原地更新 = 直接改 flat
    opt = torch.optim.Adam([shard], lr=LR)                    # Adam 状态只为 1/N 个参数分配
    for s in range(STEPS):
        x, y = local_batch(s)
        loss = ((model(x) - y) ** 2).mean()
        for p in model.parameters(): p.grad = None
        loss.backward()
        flat_g = torch.zeros_like(flat)
        off = 0
        for p in model.parameters():
            flat_g[off:off + p.numel()] = p.grad.flatten(); off += p.numel()
        for p in model.parameters(): p.grad = None            # 梯度已搬进 flat_g
        if stage == 1:
            all_reduce(flat_g); flat_g /= N                   # 朴素版：完整梯度 all-reduce，每卡留一整份
            shard.grad = flat_g[my].clone()
            if s == 0: G0[0] = flat_g[:PSI].clone()
            grad_held = flat_g.numel() * 4                    # 一整份平均梯度留在本卡
        else:
            g_shard = torch.empty(S)
            reduce_scatter(g_shard, flat_g); g_shard /= N     # ZeRO-2：只拿回自己那片的梯度和
            del flat_g                                        # 完整梯度用完即弃
            shard.grad = g_shard
            if s == 0: G0[0] = gather_full(g_shard)[:PSI]      # 仅为校验，不计入通信
            grad_held = S * 4
        opt.step()                                            # 只更新自己那 1/N
        all_gather(flat, shard.detach().clone())              # 把各 rank 更新好的片拼回完整参数
    held = dict(param=flat.numel() * 4, grad=grad_held, optim=state_bytes(opt))
    return flat[:PSI].clone(), held

# ================= ZeRO-3：参数也切片，每层用时 all-gather，用完释放 =================
class GatherLinearFn(torch.autograd.Function):
    """y = x W^T + b，但本 rank 只持有 [W;b] 展平后的 1/N 分片。
    前向：all-gather 出完整权重 → 计算 → 丢掉（只为反向保存 x 和分片）。
    反向：再 all-gather 一次完整权重 → 算 dx、dW → reduce-scatter dW 得到自己那片的梯度。"""
    @staticmethod
    def forward(ctx, x, shard, out_f, in_f):
        full = torch.empty(shard.numel() * N); all_gather(full, shard)
        W = full[:out_f * in_f].view(out_f, in_f); b = full[out_f * in_f: out_f * in_f + out_f]
        ctx.save_for_backward(x, shard); ctx.dims = (out_f, in_f)
        PEAK[0] = max(PEAK[0], full.numel() * 4)
        return x @ W.t() + b                                  # 函数返回后 full 被释放
    @staticmethod
    def backward(ctx, gy):
        x, shard = ctx.saved_tensors; out_f, in_f = ctx.dims
        full = torch.empty(shard.numel() * N); all_gather(full, shard)   # 反向再 gather 一次
        W = full[:out_f * in_f].view(out_f, in_f)
        gx = gy @ W
        g_full = torch.zeros_like(full)
        g_full[:out_f * in_f] = (gy.t() @ x).flatten(); g_full[out_f * in_f: out_f * in_f + out_f] = gy.sum(0)
        g_shard = torch.empty_like(shard); reduce_scatter(g_shard, g_full); g_shard /= N
        PEAK[0] = max(PEAK[0], 2 * full.numel() * 4)          # 完整权重 + 完整权重梯度 同时在
        return gx, g_shard, None, None
PEAK = [0]

class Zero3Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.out_f, self.in_f = lin.out_features, lin.in_features
        full = torch.cat([lin.weight.data.flatten(), lin.bias.data.flatten()])
        S = (full.numel() + N - 1) // N
        full = torch.cat([full, full.new_zeros(S * N - full.numel())])   # 补齐
        self.shard = nn.Parameter(full[R * S:(R + 1) * S].clone())        # 只留自己那片
    def forward(self, x):
        return GatherLinearFn.apply(x, self.shard, self.out_f, self.in_f)

def run_zero3():
    base = make_mlp()
    model = nn.Sequential(*[Zero3Linear(m) if isinstance(m, nn.Linear) else m for m in base]); del base
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for s in range(STEPS):
        x, y = local_batch(s)
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward()
        if s == 0:
            G0[0] = torch.cat([gather_full(m.shard.grad)[:m.out_f * m.in_f + m.out_f] for m in model if isinstance(m, Zero3Linear)])
        opt.step()
    # 校验用：把每层分片 gather 回来拼成完整参数（训练本身不需要这一步）
    pieces = []
    for m in model:
        if isinstance(m, Zero3Linear):
            pieces.append(gather_full(m.shard)[:m.out_f * m.in_f + m.out_f])
    shard_numel = sum(p.numel() for p in model.parameters())
    held = dict(param=shard_numel * 4, grad=shard_numel * 4, optim=state_bytes(opt))
    return torch.cat(pieces), held

FORMULA = {"DDP": 16 * PSI, "ZeRO-1": 8 * PSI + 8 * PSI / N, "ZeRO-2": 4 * PSI + 12 * PSI / N, "ZeRO-3": 16 * PSI / N}
results = {}
for name, fn in [("DDP", run_ddp), ("ZeRO-1", lambda: run_zero12(1)), ("ZeRO-2", lambda: run_zero12(2)), ("ZeRO-3", run_zero3)]:
    COMM.clear(); PEAK[0] = 0; G0[0] = None
    flat, held = fn()
    gerr = (G0[0] - REF_G0).abs().max().item()
    perr = (flat - REF_FLAT).abs().max().item()
    derr = (flat - results["DDP"]["flat"]).abs().max().item() if results else 0.0
    results[name] = dict(gerr=gerr, perr=perr, derr=derr, flat=flat, **held, comm=sum(COMM.values()) / STEPS,
                         detail={k: v / STEPS for k, v in COMM.items()}, peak=PEAK[0])

if R == 0:
    unit = 4 * PSI * (N - 1) / N        # 「Ψ 个 fp32 元素」经 ring 传一遍时每卡发送的字节
    print(f"N={N} 个进程，模型参数量 Ψ={PSI:,}（fp32，Ψ×4B = {PSI*4/1024:.0f} KB），训练 {STEPS} 步 Adam，参照 = 单进程、batch {N*B_LOCAL}")
    print(f"{'方案':7s} {'第1步梯度误差':>12s} {'5步后参数误差':>12s} {'vs DDP':>8s} | {'参数KB':>7s} {'梯度KB':>7s} {'Adam KB':>8s} {'合计KB':>8s} {'公式KB':>8s} | {'通信/Ψ':>6s}  明细")
    for name, r in results.items():
        tot = r["param"] + r["grad"] + r["optim"]
        det = ", ".join(f"{k}={v/unit:.1f}Ψ" for k, v in r["detail"].items())
        print(f"{name:7s} {r['gerr']:12.1e} {r['perr']:12.1e} {r['derr']:8.1e} | {r['param']/1024:7.1f} {r['grad']/1024:7.1f} {r['optim']/1024:8.1f} "
              f"{tot/1024:8.1f} {FORMULA[name]/1024:8.1f} | {r['comm']/unit:6.2f}  {det}")
    import json
    print("DATA", json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("flat", "detail")} for k, v in results.items()} | {"PSI": PSI, "N": N}))
    print(f"ZeRO-3 的临时峰值（最大一层的完整权重 + 它的完整梯度，用完即释放）: {results['ZeRO-3']['peak']/1024:.1f} KB")
dist.destroy_process_group()
