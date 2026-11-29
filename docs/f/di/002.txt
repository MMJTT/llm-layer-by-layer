# 梯度累积时用 / 不用 no_sync() 的通信次数对比
import os, io, contextlib, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import mm_lite as M, dl_utils as U
os.chdir(U.HERE)
dist.init_process_group("gloo")
r, W = dist.get_rank(), dist.get_world_size()
with contextlib.redirect_stdout(io.StringIO()): init_sd = M.load_toy("pretrain").state_dict()
K, STEPS, B, SEQ = 4, 3, 2, 32
g = torch.Generator().manual_seed(7)
data = [[torch.randint(3, 6400, (W * B, SEQ), generator=g) for _ in range(K)] for _ in range(STEPS)]

def run(use_no_sync):
    m = M.MiniMindForCausalLM(M.toy_config()); m.load_state_dict(init_sd)
    DDP._set_params_and_buffers_to_ignore_for_model(m, ["model.freqs_cos", "model.freqs_sin"])
    ddp = DDP(m); st = {"calls": 0, "bytes": 0}
    def hook(state, bucket):
        buf = bucket.buffer(); st["calls"] += 1; st["bytes"] += buf.numel() * buf.element_size()
        return dist.all_reduce(buf.div_(W), async_op=True).get_future().then(lambda f: f.value()[0])
    ddp.register_comm_hook(None, hook)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
    for micro_batches in data:                                  # 一个优化器 step
        for k, xb in enumerate(micro_batches):
            x = xb[r * B:(r + 1) * B]
            sync_now = (k == K - 1) or not use_no_sync
            with (contextlib.nullcontext() if sync_now else ddp.no_sync()):
                loss = ddp(x, labels=x).loss / K                # 梯度累积：loss 除以 K
                loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    return m, st

m1, s1 = run(use_no_sync=False)
m2, s2 = run(use_no_sync=True)
d = max((a - b).abs().max().item() for a, b in zip(m1.parameters(), m2.parameters()))
if r == 0:
    print(f"{STEPS} 个优化器 step × K={K} 个 micro-batch")
    print(f"不用 no_sync : all-reduce {s1['calls']:3d} 次，共 {s1['bytes']/2**20:6.1f} MB")
    print(f"用 no_sync   : all-reduce {s2['calls']:3d} 次，共 {s2['bytes']/2**20:6.1f} MB")
print(f"rank{r} | 两种做法最终参数最大差 {d:.2e}")
dist.destroy_process_group()
