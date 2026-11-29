# PyTorch 官方流水线 API：torch.distributed.pipelining（PipelineStage + ScheduleGPipe / Schedule1F1B）
import io, os, contextlib, torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe, Schedule1F1B
import mm_lite as M

dist.init_process_group("gloo")
R, P = dist.get_rank(), dist.get_world_size()
with contextlib.redirect_stdout(io.StringIO()):
    model = M.load_toy("pretrain"); ref = M.load_toy("pretrain")
tok = M.MiniTokenizer()
seqs = [tok(f"{a}+{b}={a+b}，{b}加{a}等于{a+b}。").input_ids for a in range(10) for b in range(10)]
T = min(len(s) for s in seqs); data = torch.tensor([s[:T] for s in seqs[:8]])
pos = (model.model.freqs_cos[:T], model.model.freqs_sin[:T])

class Stage(nn.Module):
    """把第 R 层（以及首/尾 stage 的 embedding、norm、lm_head）包成「输入一个张量、输出一个张量」的模块"""
    def __init__(self, m, r):
        super().__init__()
        self.r, self.m = r, m
        self.layer = m.model.layers[r]
    def forward(self, x):
        h = self.m.model.embed_tokens(x) if self.r == 0 else x
        h, _ = self.layer(h, pos)
        return self.m.lm_head(self.m.model.norm(h)) if self.r == P - 1 else h

def loss_fn(logits, ids):                               # 只在最后一个 stage 调用，每个 micro-batch 一次
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))

stage = PipelineStage(Stage(model, R), stage_index=R, num_stages=P, device=torch.device("cpu"))
SchedCls = {"gpipe": ScheduleGPipe, "1f1b": Schedule1F1B}[os.environ.get("SCHED", "1f1b")]
sched = SchedCls(stage, n_microbatches=4, loss_fn=loss_fn)   # 库会把 loss 按 micro-batch 数缩放后再反向
losses = []
if R == 0: sched.step(data)
elif R == P - 1: sched.step(target=data, losses=losses)
else: sched.step()

g = dist.new_group([0, P - 1])                          # 共享的 embedding / lm_head：首尾 stage 梯度相加（库不会替你做）
if R in (0, P - 1): dist.all_reduce(model.model.embed_tokens.weight.grad, group=g)
ref(data, labels=data).loss.backward()
names = [n for n, _ in model.named_parameters() if n.startswith(f"model.layers.{R}.")] + \
        (["model.embed_tokens.weight"] if R in (0, P - 1) else []) + (["model.norm.weight"] if R == P - 1 else [])
pm, pr = dict(model.named_parameters()), dict(ref.named_parameters())
err = max((pm[n].grad - pr[n].grad).abs().max().item() for n in names)
msg = f"[stage {R}] {SchedCls.__name__}：本 stage 参数梯度与单进程最大误差 {err:.1e}"
if R == P - 1: msg += f"；4 个 micro-batch 的 loss = {[round(l.item(), 4) for l in losses]}"
print(msg)
dist.destroy_process_group()
