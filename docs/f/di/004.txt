# 只用点对点 send/recv 实现 ring all-reduce，并与 dist.all_reduce 对比正确性、通信量和耗时。
import os, time, json, torch, torch.distributed as dist

dist.init_process_group("gloo")
r, W = dist.get_rank(), dist.get_world_size()
SENT = {"bytes": 0}

def ring_all_reduce(t):
    """返回 t 在所有 rank 上的和（不修改 t）。要求 t.numel() 能被 W 整除。"""
    chunks = list(t.view(W, -1).clone())                 # 切成 W 段
    right, left = (r + 1) % W, (r - 1) % W
    # 阶段 1：reduce-scatter。第 k 步发第 (r-k) 段，收第 (r-k-1) 段并累加
    for k in range(W - 1):
        s_idx, r_idx = (r - k) % W, (r - k - 1) % W
        buf = torch.empty_like(chunks[r_idx])
        req = dist.isend(chunks[s_idx], dst=right)       # 非阻塞发送，避免所有 rank 同时阻塞在 send 上
        dist.recv(buf, src=left); req.wait()
        SENT["bytes"] += chunks[s_idx].numel() * chunks[s_idx].element_size()
        chunks[r_idx] += buf
    # 此时 rank r 的第 (r+1) 段已经是全局和
    # 阶段 2：all-gather。第 k 步发第 (r+1-k) 段，收第 (r-k) 段并覆盖
    for k in range(W - 1):
        s_idx, r_idx = (r + 1 - k) % W, (r - k) % W
        buf = torch.empty_like(chunks[r_idx])
        req = dist.isend(chunks[s_idx], dst=right)
        dist.recv(buf, src=left); req.wait()
        SENT["bytes"] += chunks[s_idx].numel() * chunks[s_idx].element_size()
        chunks[r_idx] = buf
    return torch.cat(chunks)

# 1) 正确性 + 通信量
torch.manual_seed(r)
x = torch.randn(W * 250_000)                              # 每个 rank 1,000,000 个 fp32 = 4 MB
SENT["bytes"] = 0
mine = ring_all_reduce(x)
ref = x.clone(); dist.all_reduce(ref)
x64 = x.double(); ref64 = x64.clone(); dist.all_reduce(ref64)
M_bytes = x.numel() * 4
print(f"rank{r} | 手写 vs dist.all_reduce 最大差 {(mine - ref).abs().max().item():.2e}（fp32 求和顺序不同），"
      f"vs fp64 真值 {(mine.double() - ref64).abs().max().item():.2e} | 本 rank 发送 {SENT['bytes']/2**20:.3f} MB，"
      f"理论 2(N-1)/N·M = {2*(W-1)/W*M_bytes/2**20:.3f} MB")

# 2) 不同消息大小的耗时（取中位数）
res = []
for nbytes in [2**10, 2**12, 2**14, 2**16, 2**18, 2**20, 2**22, 2**24, 2**26]:
    t = torch.randn(nbytes // 4)
    reps = 20 if nbytes <= 2**20 else 5
    tb, tr = [], []
    for _ in range(reps):
        dist.barrier(); t0 = time.perf_counter(); y = t.clone(); dist.all_reduce(y); tb.append(time.perf_counter() - t0)
        dist.barrier(); t0 = time.perf_counter(); ring_all_reduce(t); tr.append(time.perf_counter() - t0)
    res.append((nbytes, sorted(tb)[len(tb) // 2], sorted(tr)[len(tr) // 2]))      # 中位数
if r == 0:
    for nb, a, b in res: print(f"消息 {nb/2**10:>8.0f} KB: dist.all_reduce {a*1e3:8.2f} ms   手写 ring {b*1e3:8.2f} ms")
    print("RESULT " + json.dumps(res))
dist.destroy_process_group()
