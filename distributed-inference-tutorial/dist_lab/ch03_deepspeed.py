# 真实 DeepSpeed ZeRO（CPU + gloo 替身）：STAGE=1/2/3，OFFLOAD=1 时把优化器状态和参数 offload 到 CPU
import os, io, json, glob, contextlib, torch, torch.distributed as dist
import deepspeed
deepspeed.init_distributed(dist_backend="gloo")          # GPU 上默认就是 nccl，这一行可省
import mm_lite as M

R, W = dist.get_rank(), dist.get_world_size()
STAGE, OFFLOAD = int(os.environ.get("STAGE", 2)), os.environ.get("OFFLOAD", "0") == "1"
MICRO, GA, STEPS = 2, 2, 8

ds_config = {
    "train_batch_size": MICRO * GA * W,          # = micro × GA × 数据并行度，三者必须自洽
    "train_micro_batch_size_per_gpu": MICRO,
    "gradient_accumulation_steps": GA,
    "optimizer": {"type": "AdamW", "params": {"lr": 5e-4, "weight_decay": 0.0}},
    "gradient_clipping": 1.0,
    "bf16": {"enabled": False},                  # CPU 上 bf16 也能跑；这里用 fp32 方便对比各 stage 的 loss
    "zero_optimization": {
        "stage": STAGE,
        "overlap_comm": False,                   # GPU 上一般开 True：通信与反向计算重叠
        "contiguous_gradients": True,
        "reduce_bucket_size": 200_000,           # 元素个数；玩具模型调小，才会真的分多个桶
        "stage3_prefetch_bucket_size": 100_000,
        "stage3_param_persistence_threshold": 1_000,   # 小于 1000 个元素的参数（如 RMSNorm 权重）不切分
    },
    "steps_per_print": 10_000,
}
if OFFLOAD:
    ds_config["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}
    ds_config["zero_optimization"]["offload_param"] = {"device": "cpu"}

with contextlib.redirect_stdout(io.StringIO()):          # 屏蔽每个 rank 的「已加载」提示
    model = M.load_toy("pretrain")
engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)

# 数据：一位数加法句子；所有 rank 生成同一份，再按 (step, micro, rank) 取不同的样本
tok = M.MiniTokenizer()
texts = [f"{a}+{b}={a+b}，{b}加{a}等于{a+b}。" for a in range(10) for b in range(10)]
g = torch.Generator().manual_seed(0); order = torch.randperm(len(texts), generator=g).tolist()
L = 20
ids_all = torch.tensor([(tok(texts[i]).input_ids + [0] * L)[:L] for i in order])
def micro_batch(step, k):
    start = ((step * GA + k) * W + R) * MICRO % (len(ids_all) - MICRO)
    x = ids_all[start:start + MICRO]
    y = x.clone(); y[y == 0] = -100
    return x, y

losses = []
for step in range(STEPS):
    acc = 0.0
    for k in range(GA):                              # engine 内部会把 loss 除以 GA，并只在边界上 step
        x, y = micro_batch(step, k)
        out = engine(x, labels=y)
        engine.backward(out.loss)
        engine.step()
        acc += out.loss.item() / GA
    t = torch.tensor([acc]); dist.all_reduce(t); losses.append(t.item() / W)

# ------------------ 可观察量：每个 rank 实际持有多少 ------------------
opt_state_bytes = sum(v.numel() * v.element_size() for st in optimizer.optimizer.state.values()
                      for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
if STAGE < 3:
    fp32_part = sum(t.numel() for t in optimizer.single_partition_of_fp32_groups)
else:
    fp32_part = sum(t.numel() for t in optimizer.fp32_partitioned_groups_flat)
total = sum(p.ds_numel if hasattr(p, "ds_numel") else p.numel() for p in engine.module.parameters())
info = dict(rank=R, opt=type(optimizer).__name__, total_params=total, fp32_partition=fp32_part,
            opt_state_bytes=opt_state_bytes, master_device=str((optimizer.single_partition_of_fp32_groups if STAGE < 3 else optimizer.fp32_partitioned_groups_flat)[0].device))
if STAGE == 3:
    q = engine.module.model.layers[0].self_attn.q_proj.weight
    n = engine.module.model.layers[0].input_layernorm.weight
    info["q_proj"] = dict(shape=list(q.shape), ds_shape=list(q.ds_shape), local=q.ds_tensor.numel(), status=str(q.ds_status))
    info["rmsnorm"] = dict(shape=list(n.shape), ds_shape=list(n.ds_shape), local=n.ds_tensor.numel(), status=str(n.ds_status))
print(f"[rank {R}] {info['opt']}：fp32 主权重分片 {fp32_part:,} / 总参数 {total:,}，Adam(m,v) 状态 {opt_state_bytes/1024:.0f} KB，"
      f"主权重/优化器所在设备 {info['master_device']}")
if STAGE == 3:
    for k in ("q_proj", "rmsnorm"):
        d = info[k]
        print(f"[rank {R}]   {k:7s}: 模块上看到的 shape {d['shape']}，完整 shape {d['ds_shape']}，本 rank 分片 {d['local']} 个元素，状态 {d['status'].split('.')[-1]}")
if R == 0: print("每步 loss（各 rank、各 micro-batch 平均）:", " ".join(f"{l:.4f}" for l in losses))

# ------------------ checkpoint：每个 rank 存自己的分片，再离线合并成 fp32 ------------------
ckpt = f"/tmp/ch03_ds_ckpt_stage{STAGE}{'_off' if OFFLOAD else ''}"
engine.save_checkpoint(ckpt, tag="step8")
dist.barrier()
if STAGE == 3:     # 读完整参数要先 gather（所有 rank 都要进这个上下文）
    with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
        live = {k: v.detach().clone() for k, v in engine.module.state_dict().items()}
else:
    live = {k: v.detach().clone() for k, v in engine.module.state_dict().items()}
if R == 0:
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    with contextlib.redirect_stdout(io.StringIO()):
        sd = get_fp32_state_dict_from_zero_checkpoint(ckpt, tag="step8")
    err = max((sd[k].float() - live[k].float()).abs().max().item() for k in sd if k in live)
    files = sorted(os.path.basename(f) for f in glob.glob(f"{ckpt}/step8/*"))
    print(f"checkpoint 目录 {ckpt}/step8/: {files}")
    print(f"zero_to_fp32 合并出 {len(sd)} 个 fp32 张量，与训练中（gather 后）参数的最大差 = {err:.1e}；目录里自带 zero_to_fp32.py: {os.path.exists(f'{ckpt}/zero_to_fp32.py')}")
    print("DATA", json.dumps(dict(stage=STAGE, offload=OFFLOAD, losses=losses, fp32_partition=fp32_part, total=total,
                                  opt_state_bytes=opt_state_bytes, ckpt_err=err)))
dist.barrier()
