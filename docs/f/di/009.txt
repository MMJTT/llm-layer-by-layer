# 8 个「虚拟 rank」的 3D 并行分组：用 PyTorch 的 fake 后端在 1 个进程里假装 world_size=8
# （fake 后端不做真实通信，只用来演示 new_group / DeviceMesh 的分组逻辑；真实训练每个 rank 一个进程，代码相同）
import torch, torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.distributed.device_mesh import init_device_mesh

PP, DP, TP = 2, 2, 2
WORLD = PP * DP * TP
dist.init_process_group("fake", rank=0, world_size=WORLD, store=FakeStore())

# Megatron-LM 的默认顺序：TP 变化最快（相邻 rank 在同一台机器、同一个 NVLink 域），然后 DP，PP 最外层
def coord(rank):
    return dict(pp=rank // (DP * TP), dp=(rank // TP) % DP, tp=rank % TP)
print("rank -> (pp, dp, tp)：", {r: tuple(coord(r).values()) for r in range(WORLD)})

groups = {}
for name in ["tp", "dp", "pp"]:
    others = [k for k in ["pp", "dp", "tp"] if k != name]
    buckets = {}
    for r in range(WORLD):
        c = coord(r); buckets.setdefault(tuple(c[k] for k in others), []).append(r)
    groups[name] = sorted(buckets.values())
    for ranks in groups[name]:
        dist.new_group(ranks)       # 每个进程都要以相同顺序调用 new_group（即使自己不在组里）
    print(f"{name.upper()} 组（组内做 {dict(tp='每层的 all-reduce', dp='梯度 all-reduce / ZeRO 的 reduce-scatter+all-gather', pp='相邻 stage 的 send/recv')[name]}）：{groups[name]}")

# PyTorch 的 DeviceMesh 自动完成同样的事：按维度名取子 mesh / 通信组
mesh = init_device_mesh("cpu", (PP, DP, TP), mesh_dim_names=("pp", "dp", "tp"))
print("DeviceMesh:", mesh)
print("rank 0 所在的 TP 组:", mesh["tp"].mesh.tolist(), " DP 组:", mesh["dp"].mesh.tolist(), " PP 组:", mesh["pp"].mesh.tolist())
dist.destroy_process_group()
