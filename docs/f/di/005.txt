# DistributedSampler 的切分规则 + find_unused_parameters
import os, torch, torch.nn as nn, torch.distributed as dist
from torch.utils.data import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
dist.init_process_group("gloo")
r, W = dist.get_rank(), dist.get_world_size()
ds = list(range(10))                                        # 10 个样本
print(f"rank{r} | shuffle=False                : {list(DistributedSampler(ds, num_replicas=W, rank=r, shuffle=False))}")
print(f"rank{r} | shuffle=False, drop_last=True: {list(DistributedSampler(ds, num_replicas=W, rank=r, shuffle=False, drop_last=True))}")
s = DistributedSampler(ds, num_replicas=W, rank=r, shuffle=True, seed=0)
for ep in [0, 1]:
    s.set_epoch(ep); print(f"rank{r} | shuffle=True, set_epoch({ep})    : {list(s)}")
s2 = DistributedSampler(ds, num_replicas=W, rank=r, shuffle=True, seed=0)
print(f"rank{r} | 忘了 set_epoch，连续两个 epoch : {list(s2)} {list(s2)}")

class TwoHead(nn.Module):                                   # 有两个头，但 forward 只用 head_a
    def __init__(self):
        super().__init__(); self.body = nn.Linear(8, 8); self.head_a = nn.Linear(8, 1); self.head_b = nn.Linear(8, 1)
    def forward(self, x): return self.head_a(torch.relu(self.body(x)))

for fu in [False, True]:
    torch.manual_seed(0); m = DDP(TwoHead(), find_unused_parameters=fu)
    try:
        for it in range(2):
            m(torch.randn(4, 8)).sum().backward()
        print(f"rank{r} | find_unused_parameters={fu}: 两次迭代都正常；head_b.weight.grad = {m.module.head_b.weight.grad}")
    except RuntimeError as e:
        print(f"rank{r} | find_unused_parameters={fu}: 第 {it+1} 次迭代报错 → {str(e).splitlines()[0][:150]}")
dist.destroy_process_group()
