# 10. Data parallel (DDP) done right

![DDP overlap](../assets/excalidraw/ddp-overlap.png)

*Editable diagram: [ddp-overlap.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/ddp-overlap.excalidraw) (open at excalidraw.com).*

Every GPU holds the whole model and trains on its own slice of the batch; after backward
the gradients are averaged with an all-reduce, so every copy takes the same step. The
speed comes from **overlap**: DDP groups gradients into buckets and starts each bucket's
all-reduce the moment its last gradient is ready, while backward is still computing
earlier layers.

```python
model = DDP(model.cuda(), device_ids=[local_rank],
            bucket_cap_mb=25,                 # bucket size: fewer, larger all-reduces
            gradient_as_bucket_view=True,     # grads live inside the buckets: no extra copy
            static_graph=True)                # same graph every step: enables more overlap

for i, (x, y) in enumerate(loader):           # gradient accumulation: sync on the last only
    ctx = model.no_sync() if (i + 1) % accum else contextlib.nullcontext()
    with ctx:
        (loss_fn(model(x), y) / accum).backward()
    if (i + 1) % accum == 0:
        opt.step(); opt.zero_grad(set_to_none=True)
```

| Knob | Effect |
|---|---|
| `bucket_cap_mb` | 25 MB default. Larger: fewer launches, but the last bucket (never hidden) gets bigger. Tune between ~10 and 100 |
| `no_sync()` | skips the all-reduce for accumulation micro-batches; without it, accumulation pays for communication on every micro-batch |
| `find_unused_parameters=True` | needed only if some parameters get no gradient; it walks the graph every step. Avoid it |
| `static_graph=True` | promises the same set of used parameters every step |
| comm hooks | `model.register_comm_hook(None, default_hooks.bf16_compress_hook)` sends gradients in bf16 (half the bytes); PowerSGD compresses further, at some accuracy risk |
| `broadcast_buffers=False` | skip re-broadcasting BatchNorm buffers every forward when they don't need syncing |

**Cost per step:** a ring all-reduce sends about 2 × (gradient bytes) per GPU. For a 7B
model in bf16 that is ~28 GB per GPU per step ([worked example](../hpc/02-distributed-training.md#worked-size-ddp-on-a-7b-model)).
If backward is shorter than that transfer time, the network sets the step time.

**When DDP stops working:** every GPU needs the full 16 bytes/parameter of training state
([page 6](06-memory.md)). Above ~3B parameters on 80 GB GPUs, move to FSDP (page 11) or
ZeRO (page 12).

**Tested on CPU** (2 processes, gloo): DDP, and DDP with `no_sync` accumulation, give the
same parameters as one process training on the full batch, to 1.4e-7
([distributed_demo.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/distributed_demo.py)).
