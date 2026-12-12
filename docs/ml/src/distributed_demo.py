"""DDP and FSDP2 on two CPU processes (gloo), checked against single-process training.

    python docs/ml/src/distributed_demo.py        # spawns 2 ranks on the CPU

The same code runs on GPUs with backend="nccl" and device="cuda". Each rank trains on its
half of a fixed global batch; the result must equal one process training on the whole
batch, because DDP averages gradients and FSDP2 reduce-scatters them.
"""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

STEPS, BATCH, D = 3, 16, 32


def make_model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))


def data():
    g = torch.Generator().manual_seed(1)
    return torch.randn(STEPS, BATCH, D, generator=g), torch.randn(STEPS, BATCH, 1, generator=g)


def train_single():
    m = make_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    X, Y = data()
    for x, y in zip(X, Y):
        nn.functional.mse_loss(m(x), y).backward()
        opt.step()
        opt.zero_grad()
    return [p.detach().clone() for p in m.parameters()]


def _worker(rank, world, mode, out, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    m = make_model()
    X, Y = data()
    shard = slice(rank * BATCH // world, (rank + 1) * BATCH // world)

    if mode in ("ddp", "ddp_no_sync"):
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(m, bucket_cap_mb=25, gradient_as_bucket_view=True)
    else:                                                     # FSDP2: shard every Linear, then the root
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        mesh = init_device_mesh("cpu", (world,))
        for layer in m:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh)
        model = fully_shard(m, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    for x, y in zip(X, Y):
        x, y = x[shard], y[shard]
        if mode == "ddp_no_sync":                             # 2 micro-batches, one all-reduce
            half = len(x) // 2
            with model.no_sync():
                (nn.functional.mse_loss(model(x[:half]), y[:half]) / 2).backward()
            (nn.functional.mse_loss(model(x[half:]), y[half:]) / 2).backward()
        else:
            nn.functional.mse_loss(model(x), y).backward()
        opt.step()
        opt.zero_grad()

    params = [p.full_tensor() if hasattr(p, "full_tensor") else p for p in model.parameters()]
    if rank == 0:
        torch.save([p.detach().clone() for p in params], out)
    dist.destroy_process_group()


def train_distributed(mode, world=2, port=29531):
    out = os.path.join(tempfile.mkdtemp(), f"{mode}.pt")
    mp.spawn(_worker, args=(world, mode, out, port), nprocs=world)
    return torch.load(out)


if __name__ == "__main__":
    ref = train_single()
    for i, mode in enumerate(["ddp", "ddp_no_sync", "fsdp2"]):
        got = train_distributed(mode, port=29531 + i)
        err = max((a - b).abs().max().item() for a, b in zip(got, ref))
        print(f"{mode:12s} vs single process: max param diff {err:.1e}")
