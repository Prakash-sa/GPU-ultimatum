# 9. Putting it together

Full code: [optimized_step.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/optimized_step.py) · tested in [test_ml.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_ml.py)

A small transformer training step with everything from this section switched on. Each
marked line points to the page that explains it.

```python
torch.set_float32_matmul_precision("high")                       # [3] TF32 for leftover fp32
vocab = (vocab + 63) // 64 * 64                                  # [7] padded vocabulary
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # [5] fused attention
x = checkpoint(block, x, use_reentrant=False)                    # [6] recompute activations
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True) # [5] one-kernel update
step_model = torch.compile(model)                                # [4] fusion
with torch.autocast("cuda", dtype=torch.bfloat16):               # [3] bf16 matmuls
    loss = F.cross_entropy(logits.float(), targets) / accum      # [6] accumulation
return loss.detach() * accum                                     # [2] no .item() per step
```

## The order to try things

Each step is cheap to try and easy to undo. Measure (page 1) after each one, and keep it
only if tokens/s goes up.

| # | Change | Typical reason it helps |
|---|---|---|
| 1 | Profile one step; fix data loading if the GPU waits | the GPU can't be faster than its input |
| 2 | Remove per-step syncs (`.item()`, prints) | lets the CPU run ahead |
| 3 | bf16 autocast + TF32 | tensor cores: the biggest single lever for matmul-heavy models |
| 4 | SDPA for attention, fused AdamW | removes the largest memory-bound kernels |
| 5 | `torch.compile` | fuses the remaining elementwise ops |
| 6 | Shapes: pad vocab and dims, fixed sizes | full tiles, no recompiles |
| 7 | Increase the batch until memory is full; checkpoint if needed | larger GEMMs, better efficiency |
| 8 | Only then: multi-GPU ([DDP](10-ddp.md) → [FSDP](11-fsdp.md)) | more GPUs multiply whatever efficiency step 7 reached |

**Tested on CPU:** compiled, bf16 autocast and 2 micro-batches per step, the loss
falls from 7.15 to 5.38 in 15 steps on a synthetic task; each technique on its own is
checked against the plain version (same gradients, same outputs).
