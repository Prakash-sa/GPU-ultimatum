# ML optimization cheat sheet

## Symptom → fix

| Symptom | Check | Fix | Page |
|---|---|---|---|
| GPU util low, gaps in the timeline | replace the loader with a fixed GPU batch | `num_workers`, `pin_memory`, pre-processed data | [2](02-input-and-sync.md) |
| CPU row shows `cudaStreamSynchronize` | `torch.cuda.set_sync_debug_mode("warn")` | remove `.item()` / prints / boolean masks from the step | [2](02-input-and-sync.md) |
| thousands of tiny kernels | profiler: kernel count per step | `torch.compile`, `mode="reduce-overhead"` | [4](04-torch-compile.md) |
| matmuls in FP32 | profiler kernel names (`sgemm` vs `*_bf16_*`) | autocast bf16, `set_float32_matmul_precision("high")` | [3](03-mixed-precision.md) |
| attention dominates, memory O(T²) | profiler: `bmm` + `softmax` | `F.scaled_dot_product_attention` | [5](05-fused-kernels.md) |
| optimizer step is slow | many `aten::add_` / `mul_` kernels | `fused=True` | [5](05-fused-kernels.md) |
| OOM | memory snapshot | checkpointing, accumulation, FSDP, `expandable_segments` | [6](06-memory.md) |
| memory grows every step | Python lists holding tensors | `.detach()` before storing | [6](06-memory.md) |
| slow after changing a shape | `TORCH_LOGS=recompiles` | bucket shapes, `dynamic=True` | [4](04-torch-compile.md) |
| GEMM slower than its size suggests | dims not multiples of 64 | pad dims and vocab | [7](07-shapes.md) |
| CNN slow on tensor cores | NCHW layout, `aten::copy_` | `channels_last`, `cudnn.benchmark` | [7](07-shapes.md) |
| LLM decode slow | tokens/s vs batch size | batch, KV cache, GQA, int8/int4 weights | [8](08-inference.md) |

## Numbers to remember

| | |
|---|---|
| H100 SXM dense TFLOPS | FP32 67 · TF32 495 · BF16 989 · FP8 1,979 |
| H100 ridge point (bf16) | 989 / 3.35 TB/s ≈ 295 FLOP/byte |
| training memory, mixed-precision Adam | 16 B/param + activations (7B → 112 GB) |
| training FLOPs (transformer) | ≈ 6 × params × tokens (forward 2, backward 4) |
| activation checkpointing | ~+30 % compute (one more forward) |
| KV cache | 2 × layers × kv_heads × head_dim × bytes per token (Llama-2-7B fp16: 0.5 MiB) |
| decode intensity, bf16 weights | ≈ batch FLOP/byte |
| fp16 range | max 65504, smallest subnormal ~6e-8 |

## Default setup for a new training script

```python
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True                   # fixed input shapes only
model = torch.compile(model.cuda())
opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
loader = DataLoader(ds, batch_size=bs, num_workers=8, pin_memory=True, persistent_workers=True)
for x, y in loader:
    x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
```
