# 12. DeepSpeed ZeRO

![ZeRO and offload](../assets/excalidraw/zero-offload.png)

*Editable diagram: [zero-offload.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/zero-offload.excalidraw).*

DeepSpeed implements the ZeRO stages (the same sharding idea as FSDP), plus offloading to
CPU RAM and NVMe. Its strength is fitting the largest model on the hardware you
have; for raw speed on enough GPUs, ZeRO-3 and FSDP2 are close.

| Stage | Sharded | Memory per GPU (7B, 8 GPUs, model state) |
|---|---|---|
| 0 | nothing (DDP) | 112 GB |
| 1 | optimizer state | 38.5 GB |
| 2 | + gradients | 26.25 GB |
| 3 | + parameters | 14 GB |

(The numbers come from [memory_calc.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/memory_calc.py), as on [page 6](06-memory.md).)

## Config and training loop

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 8,
  "bf16": { "enabled": true },
  "gradient_clipping": 1.0,
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e8,
    "stage3_prefetch_bucket_size": 5e8,
    "stage3_param_persistence_threshold": 1e6,
    "offload_optimizer": { "device": "cpu", "pin_memory": true }
  }
}
```

```python
import deepspeed
engine, opt, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                         config="ds_config.json")
for x, y in loader:
    loss = loss_fn(engine(x), y)
    engine.backward(loss)          # handles accumulation, scaling, gradient reduction
    engine.step()                  # optimizer step every gradient_accumulation_steps
# launch: deepspeed --num_gpus 8 train.py   (or torchrun)
```

| Option | Use it when |
|---|---|
| `overlap_comm` | always: overlaps reduce-scatter with backward |
| `offload_optimizer` (CPU) | the model fits in HBM but its Adam state does not; the optimizer step runs on the CPU (DeepSpeedCPUAdam) |
| `offload_param` (CPU or NVMe) | even the weight shards don't fit: ZeRO-Infinity; slow, for fitting only |
| `stage3_param_persistence_threshold` | small parameters (norms, biases) stay unsharded: avoids many tiny all-gathers |
| ZeRO++ (`zero_quantized_weights`, `zero_hpz_partition_size`, `zero_quantized_gradients`) | slow inter-node network: int8 all-gathers, a secondary weight copy per node, int4 gradient reduce |
| activation checkpointing | `deepspeed.checkpointing` or `torch.utils.checkpoint` |

## FSDP2 or DeepSpeed?

| | FSDP2 | DeepSpeed |
|---|---|---|
| part of PyTorch | yes | separate package |
| composes with TP (DTensor) and `torch.compile` | natively | partly |
| CPU / NVMe offload | CPU only | CPU and NVMe |
| bandwidth tricks | HSDP | ZeRO++, HSDP-like hpZ |
| typical choice | new PyTorch-native stacks (torchtitan) | very large models on limited GPUs; existing DeepSpeed codebases |

Hugging Face Accelerate can drive either from the same training script.

DeepSpeed is not installed in this repo's test image, so this page has no tests. The
sharding arithmetic is the same as FSDP's, which is tested on [page 11](11-fsdp.md).
