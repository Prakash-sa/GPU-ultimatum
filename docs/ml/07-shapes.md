# 7. Shapes and layout

![Tile quantization](../assets/img/ml/tile-quantization.png)

GEMM kernels compute output tiles of fixed size (64 or 128 per side) and run them in
waves across the SMs. A dimension that isn't a multiple of the tile wastes the partial
tile; a tile count just over a multiple of the SM count wastes most of a wave
([wave quantization](../notes/before-gpu/gemm-and-the-synthesis/chapter-49.md)).

| Rule | Example |
|---|---|
| hidden sizes, heads × head_dim, FFN width: multiples of 64 (at least 8 for fp16/bf16, 16 for fp8) | d_model 4096; an FFN width of 11000 → 11008 (172 × 64) |
| **pad the vocabulary** | GPT-2: 50257 → 50304 (multiple of 64); the extra logits are never targets |
| batch × sequence: a multiple of 128 | sequence 2047 → 2048 |
| fixed shapes for `cudnn.benchmark` and `torch.compile` | bucket variable-length batches into a few sizes |

## Layout

```python
torch.backends.cudnn.benchmark = True                     # autotune conv algorithms for fixed shapes
model = model.to(memory_format=torch.channels_last)       # CNNs: NHWC is what tensor cores want
x = x.to(memory_format=torch.channels_last)
```

| | |
|---|---|
| `channels_last` | convolutions on tensor cores use NHWC; with NCHW, cuDNN transposes on every call |
| hidden copies | `.contiguous()`, `.T` followed by a view, `torch.cat` in a loop: each is a full read + write. Look for `aten::copy_` in the profile |
| `permute` + `reshape` | fine when the next op accepts strides; otherwise a copy |
| in-place ops | save memory but can block fusion and break autograd; `torch.compile` decides better |

**Tested on CPU:** a convolution in `channels_last` returns the same values as in NCHW,
with NHWC strides; the example model's vocabulary of 1000 is padded to 1024.
