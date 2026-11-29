"""
dl_utils.py —— 分布式训练与推理教程的共用小工具

- run_dist(): 在一台 CPU 机器上用 torchrun 起 N 个进程（gloo 后端），模拟 N 张卡。
- saved_tensor_bytes(): 统计一次前向在 autograd 图里「存下来留给反向用」的激活有多少字节。
- fmt_bytes() / param_bytes(): 打印显存账用。
"""
import os, sys, subprocess, re, contextlib
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "dist_lab")

_NOISE = re.compile(r"(socket\.cpp|Setting OMP_NUM_THREADS|^\*+$|torch/distributed/run\.py|^W\d{4} |UserWarning|warnings\.warn|"
                    r"\[W\d{4}|FutureWarning|DeprecationWarning|ProcessGroupGloo|\[INFO\]|\[WARNING\]|df: |real_accelerator|"
                    r"Setting ds_accelerator|ds_accelerator|cpuinfo|^\s*$)")


def _free_port():
    import socket
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); return sk.getsockname()[1]


def run_dist(script, nproc=4, args="", env=None, quiet=True, timeout=900):
    """用 torchrun 在本机起 nproc 个进程跑 script（gloo 后端，CPU），模拟 nproc 张卡。
    每个进程 OMP_NUM_THREADS=1。各 rank 的输出分别收集，按 rank 0,1,2... 顺序打印（不会互相穿插）。
    返回 {rank: 输出文本}。"""
    import tempfile, glob, shutil
    e = dict(os.environ)
    e.update({"OMP_NUM_THREADS": "1", "TORCH_CPP_LOG_LEVEL": "ERROR", "PYTHONWARNINGS": "ignore",
              "DS_ACCELERATOR": "cpu", "PYTHONPATH": HERE + os.pathsep + e.get("PYTHONPATH", "")})
    if env: e.update({k: str(v) for k, v in env.items()})
    logdir = tempfile.mkdtemp(prefix="torchrun_")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1", f"--master_port={_free_port()}",
           f"--nproc_per_node={nproc}", f"--log-dir={logdir}", "--redirects=3", script] + (args.split() if args else [])
    p = subprocess.run(cmd, cwd=HERE, env=e, capture_output=True, text=True, timeout=timeout)
    outs = {}
    for r in range(nproc):
        txt = ""
        for f in sorted(glob.glob(os.path.join(logdir, "**", str(r), "std*.log"), recursive=True)):
            txt += open(f, errors="replace").read()
        lines = txt.splitlines()
        if quiet: lines = [l for l in lines if not _NOISE.search(l)]
        outs[r] = "\n".join(lines)
    shutil.rmtree(logdir, ignore_errors=True)
    show = [o for o in outs.values() if o.strip()]
    print("\n".join(show))
    if p.returncode != 0:
        tail = [l for l in (p.stdout + p.stderr).splitlines() if not _NOISE.search(l)][-15:]
        print(f"[进程退出码 {p.returncode}]\n" + "\n".join(tail))
    return outs


def fmt_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def param_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


@contextlib.contextmanager
def saved_tensor_bytes():
    """with saved_tensor_bytes() as s: loss = model(x)  ->  s['bytes'] 是 autograd 为反向保存的张量总字节数。
    同一块存储被保存多次只算一次（按 data_ptr 去重），这近似于真实的激活显存。"""
    stat = {"bytes": 0, "count": 0}
    seen = set()
    def pack(t):
        try:
            key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        except Exception:
            key = (id(t), t.numel() * t.element_size())
        if key not in seen:
            seen.add(key); stat["bytes"] += key[1]; stat["count"] += 1
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        yield stat
