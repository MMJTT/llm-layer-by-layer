# 手写张量并行（Megatron 式）：列切分 / 行切分、f/g 共轭算子、按头切注意力、词表并行交叉熵、序列并行
import io, json, contextlib, torch, torch.nn.functional as F, torch.distributed as dist
import mm_lite as M

dist.init_process_group("gloo")
R, N = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    model = M.load_toy("pretrain")                 # 每个 rank 都读完整权重，再各取自己那一片（真实系统里是直接加载分片）
cfg = model.config
blk = model.model.layers[0]
H, I, nh, nkv, hd = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
assert nkv % N == 0, "GQA：KV 头数必须能被 TP 度整除（否则要复制 KV 头）"

# ---------------- 通信计数 ----------------
STAT = {}
def log(kind, t):
    k = (PHASE[0], kind); c, b = STAT.get(k, (0, 0)); STAT[k] = (c + 1, b + t.numel() * t.element_size())
PHASE = ["fwd"]

# ---------------- f / g 共轭算子 ----------------
class f_identity_fwd_allreduce_bwd(torch.autograd.Function):
    """f：前向恒等（每个 rank 拿到同一份 X），反向 all-reduce（X 的梯度是各 rank 部分梯度之和）"""
    @staticmethod
    def forward(ctx, x): return x
    @staticmethod
    def backward(ctx, g):
        g = g.contiguous(); log("all_reduce", g); dist.all_reduce(g); return g

class g_allreduce_fwd_identity_bwd(torch.autograd.Function):
    """g：前向 all-reduce（把各 rank 的部分和加起来），反向恒等"""
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous().clone(); log("all_reduce", x); dist.all_reduce(x); return x
    @staticmethod
    def backward(ctx, g): return g
f_op, g_op = f_identity_fwd_allreduce_bwd.apply, g_allreduce_fwd_identity_bwd.apply

def shard_rows(w):   # 按输出维（weight 的第 0 维）切：列并行 ColumnParallelLinear
    n = w.shape[0] // N; return w[R * n:(R + 1) * n].detach().clone().requires_grad_()
def shard_cols(w):   # 按输入维（weight 的第 1 维）切：行并行 RowParallelLinear
    n = w.shape[1] // N; return w[:, R * n:(R + 1) * n].detach().clone().requires_grad_()
def maxerr(a, b): return (a - b).abs().max().item()

B, T = 2, 8
x0 = torch.randn(B, T, H)
cos, sin = model.model.freqs_cos[:T], model.model.freqs_sin[:T]
report = {}

# ======================= 1. SwiGLU MLP：先列切（gate/up）后行切（down） =======================
mlp = blk.mlp
x_ref = x0.clone().requires_grad_(); y_ref = mlp(x_ref); y_ref.pow(2).sum().backward()

Wg, Wu, Wd = shard_rows(mlp.gate_proj.weight), shard_rows(mlp.up_proj.weight), shard_cols(mlp.down_proj.weight)
x = x0.clone().requires_grad_()
STAT.clear(); PHASE[0] = "fwd"
xin = f_op(x)                                       # 进入 TP 区
h = F.silu(xin @ Wg.t()) * (xin @ Wu.t())           # [B,T,I/N]：中间激活天然是切开的，不需要通信
y_partial = h @ Wd.t()                              # [B,T,H]：每个 rank 只有部分和
y = g_op(y_partial)                                 # 离开 TP 区：一次 all-reduce
PHASE[0] = "bwd"; y.pow(2).sum().backward()
n = I // N
report["mlp"] = dict(out=maxerr(y, y_ref), dx=maxerr(x.grad, x_ref.grad),
                     dWg=maxerr(Wg.grad, mlp.gate_proj.weight.grad[R*n:(R+1)*n]),
                     dWd=maxerr(Wd.grad, mlp.down_proj.weight.grad[:, R*n:(R+1)*n]),
                     comm={f"{p}:{k}": v for (p, k), v in STAT.items()},
                     local_shapes=dict(gate=list(Wg.shape), up=list(Wu.shape), down=list(Wd.shape)))

# ======================= 2. 注意力：按头切（每 rank nh/N 个 Q 头、nkv/N 个 KV 头） =======================
att = blk.self_attn
x_ref = x0.clone().requires_grad_(); o_ref, _ = att(x_ref, (cos, sin)); o_ref.pow(2).sum().backward()

nq_l, nkv_l = nh // N, nkv // N
Wq, Wk, Wv, Wo = shard_rows(att.q_proj.weight), shard_rows(att.k_proj.weight), shard_rows(att.v_proj.weight), shard_cols(att.o_proj.weight)
qn = att.q_norm.weight.detach().clone().requires_grad_()     # QK-Norm 的权重是 head_dim 维、所有头共享 → 每个 rank 复制一份
kn = att.k_norm.weight.detach().clone().requires_grad_()
def rms(t, w): return w * (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)).type_as(t)
x = x0.clone().requires_grad_()
STAT.clear(); PHASE[0] = "fwd"
xin = f_op(x)
q = (xin @ Wq.t()).view(B, T, nq_l, hd); k = (xin @ Wk.t()).view(B, T, nkv_l, hd); v = (xin @ Wv.t()).view(B, T, nkv_l, hd)
q, k = rms(q, qn), rms(k, kn)
q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
q, k, v = q.transpose(1, 2), M.repeat_kv(k, nq_l // nkv_l).transpose(1, 2), M.repeat_kv(v, nq_l // nkv_l).transpose(1, 2)
o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, nq_l * hd)
out = g_op(o @ Wo.t())
PHASE[0] = "bwd"; out.pow(2).sum().backward()
qn_local = qn.grad.clone()
dist.all_reduce(qn.grad)                             # 复制在 TP 区内的参数：各 rank 只算了自己那几个头的贡献，要求和
nr = nq_l * hd
report["attn"] = dict(out=maxerr(out, o_ref), dx=maxerr(x.grad, x_ref.grad),
                      dWq=maxerr(Wq.grad, att.q_proj.weight.grad[R*nr:(R+1)*nr]),
                      dWo=maxerr(Wo.grad, att.o_proj.weight.grad[:, R*nr:(R+1)*nr]),
                      dqnorm_local=maxerr(qn_local, att.q_norm.weight.grad), dqnorm_allreduced=maxerr(qn.grad, att.q_norm.weight.grad),
                      comm={f"{p}:{k}": v for (p, k), v in STAT.items()},
                      local_shapes=dict(q=list(Wq.shape), k=list(Wk.shape), v=list(Wv.shape), o=list(Wo.shape)))

# ======================= 3. 词表并行：embedding 与 lm_head（并行交叉熵） =======================
V = cfg.vocab_size; Vl = V // N; lo, hi = R * Vl, (R + 1) * Vl
E = model.lm_head.weight                                      # 与 embed_tokens 共享（tie_word_embeddings）
E_local = E[lo:hi].detach().clone().requires_grad_()
ids = torch.randint(0, V, (B, T)); tgt = torch.randint(0, V, (B, T))
# (a) VocabParallelEmbedding：本 rank 只查自己词表范围内的 token，其它位置填 0，再 all-reduce 求和
mask = (ids >= lo) & (ids < hi)
emb = F.embedding((ids - lo).clamp(0, Vl - 1), E_local.detach()) * mask.unsqueeze(-1)
dist.all_reduce(emb)
emb_err = maxerr(emb, F.embedding(ids, E.detach()))
# (b) 并行交叉熵：每 rank 只有 logits[..., lo:hi]，不把完整 logits 拼起来
hid = torch.randn(B, T, H)
logits_ref = (hid @ E.detach().t()).requires_grad_()
loss_ref = F.cross_entropy(logits_ref.view(-1, V), tgt.view(-1)); loss_ref.backward()
logit = hid @ E_local.detach().t()                             # [B,T,V/N]
STAT.clear(); PHASE[0] = "fwd"
m = logit.max(-1).values; log("all_reduce", m); dist.all_reduce(m, op=dist.ReduceOp.MAX)        # 全局最大值（数值稳定）
se = (logit - m.unsqueeze(-1)).exp().sum(-1); log("all_reduce", se); dist.all_reduce(se)          # 全局 Σexp
tmask = (tgt >= lo) & (tgt < hi)
tl = torch.where(tmask, logit.gather(-1, (tgt - lo).clamp(0, Vl - 1).unsqueeze(-1)).squeeze(-1), torch.zeros(()))
log("all_reduce", tl); dist.all_reduce(tl)                                                         # 目标 token 的 logit
loss = (se.log() + m - tl).mean()
# 反向不需要通信：dlogits_local = (softmax_local - onehot_local) / 样本数
p_local = (logit - m.unsqueeze(-1)).exp() / se.unsqueeze(-1)
onehot = torch.zeros_like(p_local); onehot.view(-1, Vl)[tmask.view(-1).nonzero().squeeze(-1), (tgt - lo).view(-1)[tmask.view(-1)]] = 1
dlogit = (p_local - onehot) / (B * T)
report["vocab"] = dict(emb=emb_err, loss=abs(loss.item() - loss_ref.item()), dlogits=maxerr(dlogit, logits_ref.grad[..., lo:hi]),
                       ce_bytes=sum(b for _, b in STAT.values()), allgather_logits_bytes=B * T * V * 4 * (N - 1) // N, loss_value=loss.item())

# ======================= 4. 序列并行（Megatron-SP）：norm 部分沿序列切，all-reduce → reduce-scatter + all-gather =======================
class AllGatherSeq(torch.autograd.Function):       # 前向沿序列 all-gather（[T,B,H] 布局，序列在第 0 维），反向 reduce-scatter
    @staticmethod
    def forward(ctx, x):
        out = x.new_empty((x.shape[0] * N,) + x.shape[1:]); log("all_gather", out); dist.all_gather_into_tensor(out, x.contiguous()); return out
    @staticmethod
    def backward(ctx, g):
        out = g.new_empty((g.shape[0] // N,) + g.shape[1:]); log("reduce_scatter", g); dist.reduce_scatter_tensor(out, g.contiguous()); return out
class ReduceScatterSeq(torch.autograd.Function):   # 前向沿序列 reduce-scatter，反向 all-gather
    @staticmethod
    def forward(ctx, x):
        out = x.new_empty((x.shape[0] // N,) + x.shape[1:]); log("reduce_scatter", x); dist.reduce_scatter_tensor(out, x.contiguous()); return out
    @staticmethod
    def backward(ctx, g):
        out = g.new_empty((g.shape[0] * N,) + g.shape[1:]); log("all_gather", out); dist.all_gather_into_tensor(out, g.contiguous()); return out

norm = blk.post_attention_layernorm
xs_full = x0.transpose(0, 1).contiguous()                       # [T,B,H]
xr = xs_full.clone().requires_grad_()
y_ref = xr + mlp(norm(xr)); y_ref.pow(2).sum().backward()      # 参照：残差 + MLP(RMSNorm(x))
Tl = T // N
xs = xs_full[R * Tl:(R + 1) * Tl].clone().requires_grad_()     # 本 rank 只持有 T/N 个位置
STAT.clear(); PHASE[0] = "fwd"
hn = norm(xs)                                                    # RMSNorm 在本地序列片上算：激活只有 1/N
hg = AllGatherSeq.apply(hn)                                      # 进 TP 区前：沿序列 all-gather（代替 f）
h = F.silu(hg @ Wg.t()) * (hg @ Wu.t())
ys = xs + ReduceScatterSeq.apply(h @ Wd.t())                     # 出 TP 区：reduce-scatter（代替 g 的 all-reduce），残差也在序列片上
PHASE[0] = "bwd"; ys.pow(2).sum().backward()
report["sp"] = dict(out=maxerr(ys, y_ref[R * Tl:(R + 1) * Tl]), dx=maxerr(xs.grad, xr.grad[R * Tl:(R + 1) * Tl]),
                    comm={f"{p}:{k}": v for (p, k), v in STAT.items()}, act_bytes_norm_in=xs.numel() * 4, full_bytes=xs_full.numel() * 4)

# ---------------- 打印 ----------------
if R == 0:
    print(f"TP={N}，MiniMind 玩具模型第 0 层：hidden {H}，FFN {I}，Q 头 {nh}，KV 头 {nkv}，head_dim {hd}；输入 [B={B}, T={T}, H={H}]\n")
    r = report["mlp"]
    print(f"[SwiGLU MLP] 本 rank 权重分片 gate {r['local_shapes']['gate']}  up {r['local_shapes']['up']}  down {r['local_shapes']['down']}")
    print(f"   与单卡最大误差：输出 {r['out']:.1e}，dX {r['dx']:.1e}，dW_gate {r['dWg']:.1e}，dW_down {r['dWd']:.1e}")
    print(f"   通信（次数, 字节）: {r['comm']}")
    r = report["attn"]
    print(f"[注意力] 本 rank：{nh//N} 个 Q 头 + {nkv//N} 个 KV 头，q {r['local_shapes']['q']} k {r['local_shapes']['k']} v {r['local_shapes']['v']} o {r['local_shapes']['o']}")
    print(f"   与单卡最大误差：输出 {r['out']:.1e}，dX {r['dx']:.1e}，dW_q {r['dWq']:.1e}，dW_o {r['dWo']:.1e}")
    print(f"   QK-Norm 权重梯度：只用本 rank 的头 误差 {r['dqnorm_local']:.1e}；跨 TP all-reduce 之后 误差 {r['dqnorm_allreduced']:.1e}")
    print(f"   通信（次数, 字节）: {r['comm']}")
    r = report["vocab"]
    print(f"[词表并行] 每 rank 词表 {V//N}/{V}。embedding 误差 {r['emb']:.1e}；并行交叉熵 loss={r['loss_value']:.4f}，与 F.cross_entropy 差 {r['loss']:.1e}，dlogits 误差 {r['dlogits']:.1e}")
    print(f"   并行交叉熵通信 {r['ce_bytes']} B（3 次 [B,T] 的 all-reduce） vs 先 all-gather 完整 logits 每卡要收 {r['allgather_logits_bytes']:,} B")
    r = report["sp"]
    print(f"[序列并行] 输出误差 {r['out']:.1e}，dX 误差 {r['dx']:.1e}；RMSNorm 输入激活每 rank {r['act_bytes_norm_in']} B（不切时 {r['full_bytes']} B）")
    print(f"   通信（次数, 字节）: {r['comm']}")
dist.destroy_process_group()
