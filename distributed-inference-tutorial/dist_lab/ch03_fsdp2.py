# FSDP2（fully_shard）包 MiniMind 玩具模型：每个 block 一个 fully_shard + 根模块
import os, io, json, contextlib, torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard
import mm_lite as M

dist.init_process_group("gloo")                  # GPU：dist.init_process_group("nccl"); torch.cuda.set_device(local_rank)
R, W = dist.get_rank(), dist.get_world_size()
RESHARD = os.environ.get("RESHARD", "1") == "1"  # reshard_after_forward：True≈ZeRO-3/FULL_SHARD，False≈ZeRO-2/SHARD_GRAD_OP
STEPS, B_LOCAL, LR = 4, 2, 5e-4

def new_model():
    with contextlib.redirect_stdout(io.StringIO()):
        return M.load_toy("pretrain")

# 数据：每个 rank 取全局 batch 的不同行；去掉 padding，保证各 rank token 数相同（平均的平均 = 全局平均）
tok = M.MiniTokenizer()
texts = [f"{a}+{b}={a+b}，{b}加{a}等于{a+b}。" for a in range(10) for b in range(10)]
seqs = [tok(t).input_ids for t in texts]; L = min(len(s) for s in seqs)
data = torch.tensor([s[:L] for s in seqs])
def batch(step, rank=None):
    i0 = step * W * B_LOCAL
    full = data[i0:i0 + W * B_LOCAL]
    return full if rank is None else full[rank * B_LOCAL:(rank + 1) * B_LOCAL]

# ---------- 参照：单进程、完整 batch ----------
ref = new_model(); ref_opt = torch.optim.AdamW(ref.parameters(), lr=LR)
for s in range(STEPS):
    x = batch(s); loss = ref(x, labels=x).loss
    ref_opt.zero_grad(); loss.backward()
    if s == 0: ref_g0 = {n: p.grad.clone() for n, p in ref.named_parameters()}
    ref_opt.step()

# ---------- 记录 FSDP 发起的集合通信（顺序 + 字节数），用来看时序和通信量 ----------
LOG = []
# torch 2.15 的 FSDP2 内部调用 dist.all_gather_single / dist.reduce_scatter_single（旧版本是 *_into_tensor）
AG_NAME = "all_gather_single" if hasattr(dist, "all_gather_single") else "all_gather_into_tensor"
RS_NAME = "reduce_scatter_single" if hasattr(dist, "reduce_scatter_single") else "reduce_scatter_tensor"
_ag, _rs = getattr(dist, AG_NAME), getattr(dist, RS_NAME)
def ag(output, input, *a, **k):
    LOG.append(("AG", output.numel() * output.element_size())); return _ag(output, input, *a, **k)
def rs(output, input, *a, **k):
    LOG.append(("RS", input.numel() * input.element_size())); return _rs(output, input, *a, **k)
setattr(dist, AG_NAME, ag); setattr(dist, RS_NAME, rs)

# ---------- FSDP2 ----------
model = new_model()
for i, block in enumerate(model.model.layers):
    fully_shard(block, reshard_after_forward=RESHARD)      # 每个 block 是一个通信/释放单元
fully_shard(model, reshard_after_forward=RESHARD)          # 根：embedding(与 lm_head 共享)、最后的 norm
# 在每个 block 的前向/反向前打一个标记，观察「先 all-gather 再计算」的顺序
for i, block in enumerate(model.model.layers):
    block.register_forward_pre_hook(lambda m, a, i=i: LOG.append((f"F{i}", 0)))
    block.register_full_backward_pre_hook(lambda m, g, i=i: LOG.append((f"B{i}", 0)))
opt = torch.optim.AdamW(model.parameters(), lr=LR)        # 优化器看到的是本地分片 → Adam 状态天然只有 1/N

for s in range(STEPS):
    x = batch(s, R)
    if s == 1: LOG.clear()                                 # 只看第 2 步的通信（第 1 步含初始化）
    loss = model(x, labels=x).loss
    opt.zero_grad(); loss.backward()
    if s == 0:   # 梯度是 DTensor 分片：full_tensor() 拼回完整梯度来对照（仅校验用，会触发额外 all-gather）
        g0_err = max((p.grad.full_tensor() - ref_g0[n]).abs().max().item() for n, p in model.named_parameters())
    opt.step()
    if s == 1: step_log = list(LOG)
setattr(dist, AG_NAME, _ag); setattr(dist, RS_NAME, _rs)

# ---------- 结果 ----------
shapes = {n: (list(p.shape), list(p.to_local().shape), str(p.placements[0])) for n, p in model.named_parameters()
          if n in ("model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
                   "model.layers.0.mlp.gate_proj.weight", "model.layers.0.input_layernorm.weight")}
local = sum(p.to_local().numel() for p in model.parameters())
total = sum(p.numel() for p in model.parameters())
state = sum(v.to_local().numel() * v.element_size() for st in opt.state.values() for v in st.values()
            if hasattr(v, "to_local") and v.dim() > 0)
perr = max((p.full_tensor() - dict(ref.named_parameters())[n]).abs().max().item() for n, p in model.named_parameters())
print(f"[rank {R}] 本地分片参数 {local:,} / 总参数 {total:,}（= 1/{total/local:.0f}），AdamW 状态 {state/1024:.0f} KB")
if R == 0:
    for n, (full_shape, local_shape, pl) in shapes.items():
        print(f"         {n:42s} 完整 {str(full_shape):11s} → 本地 {str(local_shape):11s} placement={pl}")
    ag_b = sum(b for k, b in step_log if k == "AG"); rs_b = sum(b for k, b in step_log if k == "RS")
    print(f"reshard_after_forward={RESHARD}：第 1 步平均梯度 vs 单进程最大误差 {g0_err:.1e}，{STEPS} 步后参数最大误差 {perr:.1e}")
    print(f"一步内 all-gather {sum(k == 'AG' for k, _ in step_log)} 次共 {ag_b/1024:.0f} KB（= {ag_b/(total*4):.2f} × 参数字节），"
          f"reduce-scatter {sum(k == 'RS' for k, _ in step_log)} 次共 {rs_b/1024:.0f} KB（= {rs_b/(total*4):.2f} × 参数字节）")
    print("通信与计算的先后顺序（AG=all-gather, RS=reduce-scatter, Fi/Bi=第 i 个 block 开始前向/反向）:")
    print("   ", " ".join(k for k, _ in step_log))
    DATA = dict(reshard=RESHARD, g0_err=g0_err, param_err=perr, ag_bytes=ag_b, rs_bytes=rs_b, param_bytes=total * 4)

# ---------- 保存：(a) DCP 分布式 checkpoint，每个 rank 写自己的分片；(b) 收集成完整 state dict ----------
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
ck = f"/tmp/ch03_fsdp2_dcp_{int(RESHARD)}"
dcp.save({"model": model.state_dict()}, checkpoint_id=ck)
full_sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
if R == 0:
    err = max((full_sd[k] - v).abs().max().item() for k, v in ref.state_dict().items() if k in full_sd)
    print(f"DCP 目录里的文件: {sorted(os.listdir(ck))}（每个 rank 一个 .distcp + 一个元数据）")
    print(f"收集成完整 state dict：{len(full_sd)} 个张量，与单进程参照的最大差 {err:.1e}")
    print("DATA", json.dumps(DATA))
dist.destroy_process_group()
