# 6. The memory budget

![Memory budget](../assets/img/ml/memory-budget.png)

Training with Adam in mixed precision keeps **16 bytes per parameter** before a single
activation: bf16 weights (2) + bf16 gradients (2) + FP32 master weights, Adam's m and v
(4 + 4 + 4). A 7B model needs 112 GB for that alone, more than one 80 GB H100. Activations
come on top, and grow with batch × sequence length × layers.

| Technique | Saves | Costs |
|---|---|---|
| **Activation checkpointing** | store only each block's input; recompute the rest in backward | ~1 extra forward pass (~30 % more compute) |
| **Gradient accumulation** | activations of a micro-batch instead of the full batch | more, smaller steps (lower GPU efficiency if micro-batches get tiny) |
| **ZeRO-1 / -2 / FSDP** | shard optimizer state, then gradients, then weights across GPUs (figure) | more communication ([distributed training](../hpc/02-distributed-training.md)) |
| **CPU / NVMe offload** | optimizer state off the GPU | PCIe bandwidth; slow steps |
| **8-bit optimizers** | Adam state 8 → 2 bytes (bitsandbytes) | small accuracy risk |
| bf16 everywhere | halves activations | already done by autocast |

```python
from torch.utils.checkpoint import checkpoint
for block in self.blocks:
    x = checkpoint(block, x, use_reentrant=False)       # keep only x; recompute inside

for xm, ym in zip(x.chunk(accum), y.chunk(accum)):       # gradient accumulation
    (loss_fn(model(xm), ym) / accum).backward()          # grads add up across micro-batches
opt.step(); opt.zero_grad(set_to_none=True)
```

**See what holds the memory:**

```python
torch.cuda.memory._record_memory_history(max_entries=100_000)
train_a_few_steps()
torch.cuda.memory._dump_snapshot("mem.pickle")            # drag into pytorch.org/memory_viz
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak")
```

| Symptom | Likely cause |
|---|---|
| OOM with "reserved but unallocated" memory large | fragmentation: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| memory grows every step | a tensor kept in a Python list with its graph (`losses.append(loss)` → use `loss.detach()`) |
| OOM only at evaluation | missing `torch.no_grad()` / `torch.inference_mode()` |
| peak at the first step only | the optimizer state is created lazily at the first `opt.step()` |

**Tested on CPU:** checkpointing gives bit-identical gradients; 4 micro-batches of 2
give the same gradients as one batch of 8 (to 1.5e-8); the 112 / 38.5 / 26.25 / 14 GB
numbers come from [`memory_calc.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/memory_calc.py).
