# 13. Choosing a parallelism layout

![3-D parallelism](../assets/excalidraw/parallelism-3d.png)

*Editable diagram: [parallelism-3d.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/parallelism-3d.excalidraw).*

Data parallelism (DDP/FSDP) splits the batch. When one layer's activations or weights no
longer fit, or the global batch would grow too large, the model itself is split as well:
**tensor parallel** (each matmul across GPUs), **pipeline parallel** (layers into stages),
**sequence/context parallel** (the sequence across GPUs), **expert parallel** (MoE experts).
What each costs in traffic is on the [distributed training page](../hpc/02-distributed-training.md#parallelism-strategies-and-the-traffic-they-create).

| Model and setup | Typical layout |
|---|---|
| fits on one GPU with its optimizer state (< ~3B on 80 GB) | DDP |
| fits when sharded over a node (~3–30B) | FSDP / ZeRO-3, HSDP across nodes |
| 30–200B, or long sequences | FSDP + TP=8 inside each node (+ context parallel for long sequences) |
| hundreds of billions, thousands of GPUs | TP inside node × PP across nodes × FSDP/DP across replicas (+ EP for MoE) |

## Tensor parallel with DTensor

```python
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
mesh = init_device_mesh("cuda", (dp, 8), mesh_dim_names=("dp", "tp"))
for block in model.layers:
    parallelize_module(block.mlp, mesh["tp"], {"up": ColwiseParallel(),     # split output dim
                                               "down": RowwiseParallel()})  # split input dim, all-reduce
    fully_shard(block, mesh=mesh["dp"])                                     # FSDP across replicas
```

Column-parallel then row-parallel needs **one** all-reduce per MLP (and one per
attention block) instead of one per matmul. That pattern comes from Megatron-LM.

## Pipeline parallel

Stages process micro-batches in turn. With `p` stages and `m` micro-batches, a GPipe
schedule idles for a fraction (p − 1) / (m + p − 1) of the time (the "bubble"): 4 stages
and 16 micro-batches waste ~16 %. 1F1B and interleaved schedules cut the bubble and the
activation memory. In PyTorch: `torch.distributed.pipelining` (`PipelineStage`,
`ScheduleGPipe`, `Schedule1F1B`, `ScheduleInterleaved1F1B`).

## Rules that hold everywhere

1. **TP inside the NVLink domain only.** It communicates twice per layer, on the critical path.
2. **Overlap every collective you can:** DDP buckets, FSDP prefetch, async TP.
3. **Keep the global batch sane:** DP × micro-batch × accumulation is the batch the
   optimizer sees; past a point, adding replicas hurts convergence.
4. **Measure MFU per layout** (page 1). The best layout is the one with the highest tokens/s
   that still fits, not the one with the least communication on paper.
