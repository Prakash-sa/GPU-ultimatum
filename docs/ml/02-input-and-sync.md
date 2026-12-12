# 2. Input pipeline and sync points

![Sync points](../assets/img/ml/sync-points.png)

The GPU only stays busy if the CPU is **ahead** of it: preparing the next batch and
queueing the next kernels while the current ones run. Two things break that: a data
loader that can't keep up, and a **sync point** that makes the CPU wait for the GPU.

## Feed the GPU

```python
loader = DataLoader(ds, batch_size=64, num_workers=8,     # decode in parallel processes
                    pin_memory=True,                      # page-locked → async copies
                    persistent_workers=True, prefetch_factor=4)
for x, y in loader:
    x, y = x.to("cuda", non_blocking=True), y.to("cuda", non_blocking=True)
```

| Setting | Why |
|---|---|
| `num_workers` | decoding, augmentation and tokenization run in worker processes. Start at the number of CPU cores per GPU and lower it if RAM runs out |
| `pin_memory=True` + `non_blocking=True` | the copy runs on a copy engine while the GPU computes ([streams note](../notes/04-streams.md)); pageable memory makes it synchronous |
| `persistent_workers` | no worker restart every epoch |
| decode on the GPU | for images or video, NVIDIA DALI or `torchvision.io.decode_jpeg(device="cuda")` when the CPU is the bottleneck |
| pre-tokenize / pre-shard | store data in the form the model reads (see [file formats](../hpc/05-file-formats-compression.md)) |

**Test it:** replace the loader with one fixed batch already on the GPU. If the step gets
much faster, the input pipeline is the bottleneck.

## Remove sync points

```python
loss_sum = torch.zeros((), device="cuda")
for i, (x, y) in enumerate(loader):
    loss = train_step(x, y)
    loss_sum += loss.detach()                 # stays on the GPU: no sync
    if i % 100 == 0:
        print(loss_sum.item() / 100)          # one sync per 100 steps
        loss_sum.zero_()
```

| Hidden sync | Instead |
|---|---|
| `loss.item()`, `print(t)`, `.cpu()`, `.tolist()`, `.numpy()` | accumulate on the GPU, read every N steps |
| `if (t > 0).any():` (Python `bool` of a tensor) | `torch.where`, or masking without branching |
| `x[mask]`, `torch.nonzero`, `torch.unique` | output size depends on data, so the CPU must wait: use fixed-size masking |
| `torch.tensor(list, device="cuda")` in the loop | build once, or pin + `non_blocking` |
| `cudaMalloc` growth | the caching allocator settles after warm-up; avoid shapes that change every step |

Find them automatically: `torch.cuda.set_sync_debug_mode("warn")` prints a warning with a
stack trace at every synchronizing call.
