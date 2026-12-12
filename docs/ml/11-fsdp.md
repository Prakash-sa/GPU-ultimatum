# 11. FSDP: sharding the model across GPUs

![FSDP unit](../assets/excalidraw/fsdp-unit.png)

*Editable diagram: [fsdp-unit.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/fsdp-unit.excalidraw).*

Fully Sharded Data Parallel (PyTorch's ZeRO-3) splits every parameter, gradient and
optimizer state across N GPUs, so each holds 1/N of the 16 bytes/parameter. Before a block
runs, its full weights are **all-gathered**; after, they are freed. In backward the
gradients are **reduce-scattered**, so each GPU keeps only the gradient shard it updates.
Peak memory is the shards plus one or two full blocks.

## FSDP2 (`fully_shard`)

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (world_size,))
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:                     # one FSDP unit per transformer block
    fully_shard(block, mesh=mesh, mp_policy=mp)
fully_shard(model, mesh=mesh, mp_policy=mp)    # the root: embeddings, final norm, head
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)   # parameters are DTensor shards
```

| Knob | What it does |
|---|---|
| **wrapping granularity** | one unit per block: smaller units mean lower peak memory but more, smaller collectives |
| `MixedPrecisionPolicy` | gather and compute in bf16, reduce gradients in fp32 (safer sums) or bf16 (half the bytes) |
| `reshard_after_forward=False` | keep a block's full weights between forward and backward: saves an all-gather, costs memory (ZeRO-2-like). Common for the last block |
| prefetch | the next block's all-gather is issued during this block's compute; tune with `block.set_modules_to_forward_prefetch([...])` |
| **HSDP** | 2-D mesh `(nodes, 8)`: shard inside a node (NVLink), replicate across nodes, so all-gathers stay on NVLink |
| `CPUOffloadPolicy` | keep shards in CPU RAM: fits bigger models, much slower |
| activation checkpointing | apply per block (page 6); FSDP and checkpointing are usually used together |

**Saving checkpoints:** each rank writes its own shard in parallel with Distributed Checkpoint:

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict
model_sd, optim_sd = get_state_dict(model, opt)
dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=f"ckpt/step{step}")
```

DCP can reload on a different number of GPUs (resharding on load), and
`dcp.async_save` writes in the background while training continues.

| | DDP | FSDP (ZeRO-3) |
|---|---|---|
| memory per GPU (model state) | 16 B × params | 16 B × params / N |
| traffic per step | ~2 × model | ~3 × model (2 all-gathers + reduce-scatter) |
| fits a 7B model on 8 × 80 GB? | no (112 GB) | yes (14 GB + activations) |

FSDP1 (`FullyShardedDataParallel` with an `auto_wrap_policy`) flattens parameters into
one buffer per unit; FSDP2 shards each parameter as a DTensor, which composes with tensor
parallelism (page 13) and `torch.compile`. New code should use FSDP2.

**Tested on CPU** (2 processes, gloo): FSDP2 with every Linear sharded gives the same
parameters as single-process training, to 1.4e-7.
