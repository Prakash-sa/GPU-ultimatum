# 3. Mixed precision

![Number formats](../assets/img/ml/precision.png)

Tensor cores are where the FLOPs are: on H100, FP32 without tensor cores runs at 67
TFLOPS and BF16 on tensor cores at 989 (dense spec numbers). Mixed precision runs the
matmuls and convolutions in 16 bits and keeps the precision-sensitive parts (reductions,
softmax, norms, the weight update) in FP32.

```python
torch.set_float32_matmul_precision("high")          # any fp32 matmul left → TF32
for x, y in loader:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y)                  # matmuls in bf16, softmax/norms in fp32
    loss.backward()                                  # no GradScaler needed for bf16
    opt.step(); opt.zero_grad(set_to_none=True)
```

With **fp16** (T4, V100: no bf16) gradients can underflow, so scale the loss up and the
gradients back down:

```python
scaler = torch.amp.GradScaler("cuda")
with torch.autocast("cuda", dtype=torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
```

| Format | Use it for | Watch out |
|---|---|---|
| **BF16** | default for training on A100/H100/L40S | 8 bits of precision (~3 decimal digits): keep accumulations and the master weights in FP32 (autocast and the optimizer do) |
| **FP16** | T4 and older; inference | max 65504 and underflow below ~6e-8: needs `GradScaler` for training |
| **TF32** | FP32 code you don't want to change | 10-bit mantissa inside the matmul; usually fine for training, check for scientific codes |
| **FP8** (H100+) | large-model training and inference via Transformer Engine or torchao | needs per-tensor scaling; E4M3 forward, E5M2 gradients |
| FP32 | losses, norms, softmax, optimizer state | autocast keeps these in FP32 for you |

**Tested on CPU** ([test_ml.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_ml.py)):
autocast runs the matmul in bf16 with relative error ~3e-3 (vs ~1e-7 in FP32);
1e38 stays finite in bf16 but overflows fp16; 70000 overflows fp16; 1e-8 flushes to zero in
fp16 but not in bf16. That last one is why fp16 training needs loss scaling.
