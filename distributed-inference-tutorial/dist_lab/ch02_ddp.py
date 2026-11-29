# 手写最小 DDP vs torch DDP vs 单进程大 batch。CPU + gloo 模拟 4 卡。
import os, io, sys, time, json, contextlib, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import mm_lite as M, dl_utils as U
os.chdir(U.HERE)

dist.init_process_group("gloo")                      # GPU: "nccl"，并 torch.cuda.set_device(local_rank)
r, W = dist.get_rank(), dist.get_world_size()
SEQ, B_LOCAL, STEPS, LR = 64, 4, 5, 1e-3
BUCKET_MB = float(sys.argv[1]) if len(sys.argv) > 1 else None   # None = 默认 25MB

# ---- 数据：所有 rank 用同一个生成器抽同样的全局 batch，然后各取一段（相当于 DistributedSampler 的效果）----
tok = M.MiniTokenizer(); stream = []
for row in M.read_jsonl(os.path.join(M.DATA_DIR, "pretrain_toy.jsonl")):
    stream += [tok.bos_token_id] + tok.encode(row["text"]) + [tok.eos_token_id]
chunks = torch.tensor(stream[: len(stream) // SEQ * SEQ]).view(-1, SEQ)
g = torch.Generator().manual_seed(42)
global_batches = [chunks[torch.randint(0, len(chunks), (W * B_LOCAL,), generator=g)] for _ in range(STEPS)]
local = lambda xb: xb[r * B_LOCAL:(r + 1) * B_LOCAL]

with contextlib.redirect_stdout(io.StringIO()): init_sd = M.load_toy("pretrain").state_dict()
def fresh():
    torch.manual_seed(100 + r)                        # 故意让各 rank 随机初始化不同，靠 broadcast / DDP 构造来同步
    m = M.MiniMindForCausalLM(M.toy_config())
    if r == 0: m.load_state_dict(init_sd)             # 只有 rank 0 读了 checkpoint
    return m

# ---------------- 1) 手写最小 DDP ----------------
mm = fresh()
for p in mm.parameters(): dist.broadcast(p.data, src=0)            # 起点一致
opt_m = torch.optim.AdamW(mm.parameters(), lr=LR)
n_calls_manual = 0
for xb in global_batches:
    x = local(xb)
    loss = mm(x, labels=x).loss
    loss.backward()
    for p in mm.parameters():                                       # 每个参数一次 all-reduce
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM); p.grad /= W; n_calls_manual += 1
    opt_m.step(); opt_m.zero_grad(set_to_none=True)

# ---------------- 2) PyTorch DDP ----------------
md = fresh()
DDP._set_params_and_buffers_to_ignore_for_model(md, ["model.freqs_cos", "model.freqs_sin"])
ddp = DDP(md, bucket_cap_mb=BUCKET_MB)                             # GPU: DDP(md.cuda(), device_ids=[local_rank])
STATS = {"calls": 0, "bytes": 0, "t": []}
def counting_allreduce_hook(state, bucket):
    """和默认 hook 做的事一样：先除以 W 再 all-reduce（求平均），只是多记一笔账。"""
    buf = bucket.buffer()
    STATS["calls"] += 1; STATS["bytes"] += buf.numel() * buf.element_size(); STATS["t"].append(time.perf_counter())
    fut = dist.all_reduce(buf.div_(W), async_op=True).get_future()
    return fut.then(lambda f: f.value()[0])
ddp.register_comm_hook(state=None, hook=counting_allreduce_hook)
opt_d = torch.optim.AdamW(ddp.parameters(), lr=LR)
losses, per_step = [], []
for i, xb in enumerate(global_batches):
    x = local(xb)
    loss = ddp(x, labels=x).loss
    STATS["t"] = []; t0 = time.perf_counter()
    loss.backward()                                                 # all-reduce 在这里面异步发起
    t1 = time.perf_counter()
    per_step.append(len(STATS["t"]))
    if r == 0 and i in (0, STEPS - 1):
        print(f"[桶 cap={BUCKET_MB or 25} MB] 第 {i+1} 步：发起 {len(STATS['t'])} 次 all-reduce，"
              f"发起时刻（相对 backward 开始, ms）{[round((t - t0) * 1e3, 1) for t in STATS['t']]}，backward 共 {(t1 - t0) * 1e3:.1f} ms")
    gl = loss.detach().clone(); dist.all_reduce(gl); losses.append((loss.item(), gl.item() / W))
    opt_d.step(); opt_d.zero_grad(set_to_none=True)
if r == 0: print(f"每步的 all-reduce 次数（= 桶数）: {per_step}")

def maxdiff(a, b): return max((x - y).abs().max().item() for x, y in zip(a.parameters(), b.parameters()))
# 各 rank 参数是否一致：和 rank 0 的广播版本比
ref = [p.detach().clone() for p in md.parameters()]
for t in ref: dist.broadcast(t, src=0)
cross = max((p - t).abs().max().item() for p, t in zip(md.parameters(), ref))
print(f"rank{r} | 手写 vs torch DDP 参数最大差 {maxdiff(mm, md):.2e} | 本 rank 与 rank0 参数最大差 {cross:.1e} | "
      f"手写 all-reduce 次数 {n_calls_manual}，DDP {STATS['calls']} 次 / {STATS['bytes']/2**20:.1f} MB")
if r == 0:
    print("每步 loss（rank0 本地 / 4 卡平均）:", [f"{a:.4f}/{b:.4f}" for a, b in losses])
    ms = M.MiniMindForCausalLM(M.toy_config()); ms.load_state_dict(init_sd)
    opt_s = torch.optim.AdamW(ms.parameters(), lr=LR); single_losses = []
    for xb in global_batches:                                         # 单进程，一次 16 条
        loss = ms(xb, labels=xb).loss; loss.backward(); opt_s.step(); opt_s.zero_grad(set_to_none=True)
        single_losses.append(loss.item())
    print("单进程 16 条 batch 的 loss         :", [f"{a:.4f}" for a in single_losses])
    m0 = M.MiniMindForCausalLM(M.toy_config()); m0.load_state_dict(init_sd)
    print(f"单进程 4 倍 batch vs DDP 参数最大差 {maxdiff(ms, md):.2e}；作为参照，5 步训练让参数变化了 {maxdiff(ms, m0):.2e}")
dist.destroy_process_group()
