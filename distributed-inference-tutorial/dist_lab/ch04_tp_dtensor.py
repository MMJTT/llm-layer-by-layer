# PyTorch 官方张量并行 API：DeviceMesh + parallelize_module + ColwiseParallel / RowwiseParallel（DTensor）
import io, contextlib, torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from torch.distributed.tensor.debug import CommDebugMode
import mm_lite as M

dist.init_process_group("gloo")
R, N = dist.get_rank(), dist.get_world_size()
mesh = init_device_mesh("cpu", (N,), mesh_dim_names=("tp",))      # GPU：init_device_mesh("cuda", (8,))
with contextlib.redirect_stdout(io.StringIO()):
    ref = M.load_toy("pretrain"); tp = M.load_toy("pretrain")
blk_ref, blk = ref.model.layers[0], tp.model.layers[0]

# 和手写版一样的切法：gate/up 列切，down 行切；q/k/v 列切（按头），o 行切
parallelize_module(blk, mesh, {
    "mlp.gate_proj": ColwiseParallel(), "mlp.up_proj": ColwiseParallel(), "mlp.down_proj": RowwiseParallel(),
    "self_attn.q_proj": ColwiseParallel(), "self_attn.k_proj": ColwiseParallel(),
    "self_attn.v_proj": ColwiseParallel(), "self_attn.o_proj": RowwiseParallel(),
})
att = blk.self_attn                                   # 列切后每个 rank 的输出只有 1/N 个头：把模块里的「本地头数」改掉
att.n_local_heads //= N; att.n_local_kv_heads //= N
# RowwiseParallel 的输出是从 DTensor 转回来的 view，而 MiniMindBlock 里有 `hidden_states += residual` 原地加法，
# autograd 不允许原地修改自定义 Function 输出的 view → 在注意力输出处 clone 一下（真实项目里改模型代码为非原地加法即可）
att.register_forward_hook(lambda mod, inp, out: (out[0].clone(), out[1]))

torch.manual_seed(0)
B, T, H = 2, 8, tp.config.hidden_size
x0 = torch.randn(B, T, H)
pos = (tp.model.freqs_cos[:T], tp.model.freqs_sin[:T])
xr = x0.clone().requires_grad_(); yr, _ = blk_ref(xr, pos); yr.pow(2).sum().backward()
x = x0.clone().requires_grad_()
y, _ = blk(x, pos)
y.pow(2).sum().backward()
for p in (att.q_norm.weight, att.k_norm.weight):     # 复制在 TP 区内的 QK-Norm 权重：梯度要手动跨 TP 求和
    dist.all_reduce(p.grad)
w = blk.mlp.gate_proj.weight
err_y = (y - yr).abs().max().item(); err_dx = (x.grad - xr.grad).abs().max().item()
err_dw = (w.grad.full_tensor() - blk_ref.mlp.gate_proj.weight.grad).abs().max().item()
err_qn = (att.q_norm.weight.grad - blk_ref.self_attn.q_norm.weight.grad).abs().max().item()
# 用 CommDebugMode 数一下 TP MLP 一次前向 + 反向发起了哪些集合通信
# （CommDebugMode 会给模块输出套一层 backward hook，与 MiniMind 注意力后的原地加法冲突，所以这里只对 MLP 统计）
xm = x0.clone().requires_grad_()
with CommDebugMode() as cm:
    blk.mlp(xm).pow(2).sum().backward()
if R == 0:
    print(f"gate_proj.weight 类型 {type(w).__name__}，placements={w.placements}，全局 shape {list(w.shape)}，本地 shape {list(w.to_local().shape)}")
    print(f"down_proj.weight placements={blk.mlp.down_proj.weight.placements}，本地 shape {list(blk.mlp.down_proj.weight.to_local().shape)}")
    print(f"整层（注意力 + MLP）与单卡最大误差：输出 {err_y:.1e}，dX {err_dx:.1e}，dW_gate {err_dw:.1e}，dW_qnorm（手动 all-reduce 后）{err_qn:.1e}")
    counts = {str(k).split('.')[-1]: v for k, v in cm.get_comm_counts().items()}
    print(f"CommDebugMode 统计的 TP-MLP 一次前向+反向的集合通信: {counts}")
dist.destroy_process_group()
