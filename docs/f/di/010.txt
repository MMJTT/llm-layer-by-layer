# 专家并行（EP）的通信：每个 rank 放 1 个专家，token 按路由结果用 all-to-all 发给专家所在 rank，算完再 all-to-all 发回
import torch, torch.nn.functional as F, torch.distributed as dist
import mm_lite as M

dist.init_process_group("gloo")
R, N = dist.get_rank(), dist.get_world_size()
cfg = M.toy_config(use_moe=True, num_experts=N, num_experts_per_tok=1)
torch.manual_seed(0)
moe = M.MOEFeedForward(cfg).eval()                  # 每个 rank 用同一个种子建出同一个 MoE，参照用
my_expert = moe.experts[R]                           # EP：本 rank 只「拥有」第 R 个专家（真实系统里其它专家根本不在本卡）
torch.manual_seed(100 + R)
x = torch.randn(2, 16, cfg.hidden_size)              # 每个 rank 自己的 token（数据并行切开的那部分）
xf = x.view(-1, cfg.hidden_size)

with torch.no_grad():
    # 1. 路由（router 是复制的，各 rank 本地算）
    scores = F.softmax(moe.gate(xf), dim=-1)
    w, idx = scores.topk(1, dim=-1)                  # top-1；MiniMind 在 top-1 时把权重的前向值归一成 1
    w = torch.ones_like(w)
    order = idx.view(-1).argsort(stable=True)        # 按目标专家排序，让发往同一 rank 的 token 连续
    send_counts = torch.bincount(idx.view(-1), minlength=N)
    # 2. 先交换「我要给你发多少个 token」（一次很小的 all-to-all）
    recv_counts = torch.empty_like(send_counts); dist.all_to_all_single(recv_counts, send_counts)
    # 3. dispatch：真正把 token 发给专家所在 rank
    send_buf = xf[order]
    recv_buf = xf.new_empty(int(recv_counts.sum()), cfg.hidden_size)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=recv_counts.tolist(), input_split_sizes=send_counts.tolist())
    # 4. 本地专家计算（收到的全是要过第 R 个专家的 token）
    out_buf = my_expert(recv_buf)
    # 5. combine：结果按原路发回
    back = xf.new_empty(send_buf.shape)
    dist.all_to_all_single(back, out_buf, output_split_sizes=send_counts.tolist(), input_split_sizes=recv_counts.tolist())
    y = torch.empty_like(xf); y[order] = back
    y = (y * w).view_as(x)
    y_ref = moe(x)                                   # 参照：本 rank 上用完整 MoE（所有专家都在）直接算
    allc = [torch.empty_like(send_counts) for _ in range(N)]; dist.all_gather(allc, send_counts)

if R == 0:
    print(f"EP={N}：每个 rank 1 个专家，每个 rank {xf.shape[0]} 个 token，hidden {cfg.hidden_size}")
    print("路由矩阵（行 = 源 rank，列 = 目标专家/rank，值 = token 数）：")
    for r, c in enumerate(allc): print(f"   rank {r}: {c.tolist()}")
dist.barrier()
print(f"[rank {R}] 收到 {int(recv_counts.sum())} 个 token 给专家 {R}；dispatch 发出 {(send_buf.numel() - xf[idx.view(-1) == R].numel()) * 4} B（不含发给自己的）；"
      f"与完整 MoE 的最大误差 {(y - y_ref).abs().max().item():.1e}")
dist.destroy_process_group()
