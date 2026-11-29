# 4 个进程逐个演示集合通信原语。每个进程是一个 rank（模拟一张卡）。
import os, torch, torch.distributed as dist

dist.init_process_group("gloo")                 # 真实 GPU 环境：dist.init_process_group("nccl") 并把张量放到 cuda(local_rank)
r, W = dist.get_rank(), dist.get_world_size()
mine = lambda: torch.arange(4, dtype=torch.float32) + 10 * r          # 每个 rank 自己的数据
fmt = lambda t: "[" + ", ".join(f"{v:g}" for v in t.tolist()) + "]"
def show(name, before, after): print(f"rank{r} | {name:<22} 前 {before:<22} 后 {after}")

t = mine(); b = fmt(t); dist.broadcast(t, src=0);            show("broadcast(src=0)", b, fmt(t))
t = mine(); b = fmt(t); dist.reduce(t, dst=0, op=dist.ReduceOp.SUM)
show("reduce(dst=0, SUM)", b, fmt(t) if r == 0 else "(非 dst，内容未定义)")
t = mine(); b = fmt(t); dist.all_reduce(t, op=dist.ReduceOp.SUM); show("all_reduce(SUM)", b, fmt(t))
t = mine(); b = fmt(t); dist.all_reduce(t, op=dist.ReduceOp.MAX); show("all_reduce(MAX)", b, fmt(t))

t = mine(); out = torch.empty(1)                       # 输入长度 W*1，rank i 拿到第 i 段之和
dist.reduce_scatter_tensor(out, t);                    show("reduce_scatter", fmt(t), fmt(out))
t = torch.tensor([float(r)]); out = torch.empty(W)     # 每个 rank 贡献 1 个数，大家都拿到 W 个
dist.all_gather_into_tensor(out, t);                   show("all_gather", fmt(t), fmt(out))
t = mine(); out = torch.empty(W)                       # rank i 的第 j 个元素发给 rank j
dist.all_to_all_single(out, t);                        show("all_to_all", fmt(t), fmt(out))

# send/recv：环形右移。rank r 发给 r+1、从 r-1 收。用 isend（非阻塞）避免所有人都卡在 send 上死锁
t = mine(); buf = torch.empty(4)
req = dist.isend(t, dst=(r + 1) % W); dist.recv(buf, src=(r - 1) % W); req.wait()
show("send→r+1 / recv←r-1", fmt(t), fmt(buf))

# 验证：all_reduce == reduce_scatter + all_gather（在一个大一点的随机张量上）
torch.manual_seed(r); x = torch.randn(W * 1000)
ref = x.clone(); dist.all_reduce(ref)
part = torch.empty(1000); dist.reduce_scatter_tensor(part, x)      # 第一步：每人负责一段的求和
full = torch.empty(W * 1000); dist.all_gather_into_tensor(full, part)  # 第二步：把各段发给所有人
print(f"rank{r} | all_reduce 与 reduce_scatter+all_gather 的最大差 = {(ref - full).abs().max().item():.2e}")
dist.destroy_process_group()
