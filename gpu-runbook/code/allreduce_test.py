import os, time, torch, torch.distributed as dist
cuda = torch.cuda.is_available()
dist.init_process_group("nccl" if cuda else "gloo")
rank, n = dist.get_rank(), dist.get_world_size()
if cuda: torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = "cuda" if cuda else "cpu"
x = torch.ones(256 * 1024 * 1024 if cuda else 1024 * 1024, device=dev)  # GPU上1GB fp32
sync = torch.cuda.synchronize if cuda else (lambda: None)
for _ in range(5): dist.all_reduce(x)
sync(); t = time.time()
for _ in range(20): dist.all_reduce(x)
sync(); dt = (time.time() - t) / 20
busbw = x.numel() * 4 * 2 * (n - 1) / n / dt / 1e9
if rank == 0: print(f"all_reduce {x.numel()*4/2**30:.2f}GB x{n}: {dt*1000:.1f} ms, busbw {busbw:.0f} GB/s")
dist.destroy_process_group()
