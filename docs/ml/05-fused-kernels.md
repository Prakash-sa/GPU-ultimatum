# 5. Fused kernels: attention, optimizers, your own

![Attention memory](../assets/img/ml/attention-memory.png)

## Attention: use SDPA

Written out, attention stores two N × N matrices (the scores and the probabilities) in
HBM for every head and layer. `F.scaled_dot_product_attention` dispatches to a fused
kernel (FlashAttention, memory-efficient attention or cuDNN) that keeps score tiles in
shared memory and uses an online softmax, so the N × N matrix never exists.

```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # q, k, v: (B, heads, T, d)

from torch.nn.attention import sdpa_kernel, SDPBackend          # check which backend runs
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # errors if flash can't run
```

Flash needs fp16/bf16 and a head dimension it supports (≤ 256); otherwise SDPA falls
back to a slower backend without telling you. Forcing the backend as above makes that
visible. The algorithm is written out step by step in
[LeetGPU 18](../leetgpu/18-softmax-attention.md).

## Fused optimizer

```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)   # one kernel for all params
```

The default per-parameter update launches several kernels per parameter tensor; a model
with hundreds of tensors spends the optimizer step on launches. `foreach` (the default
on CUDA) batches them into multi-tensor kernels; `fused=True` does the whole update in
one. Same maths: the test checks that the multi-tensor and per-parameter updates match
exactly.

## Other fused ops worth knowing

| Op | Fused version |
|---|---|
| cross-entropy over a large vocab | compute in chunks, never materialize full fp32 logits ([fused cross-entropy](../kernels/03-cross-entropy.md)) |
| LayerNorm / RMSNorm + residual | `torch.compile` fuses these; or Apex / Liger kernels ([LeetGPU 8](../leetgpu/08-fused-residual-rms-norm.md)) |
| bias + GELU, SwiGLU | `torch.compile`, or a custom kernel ([activations](../kernels/01-activations.md)) |
| RoPE | fused into the attention prologue in most LLM stacks ([RoPE](../kernels/02-rope.md)) |

## Your own Triton kernel as a PyTorch op

```python
from torch.library import triton_op, wrap_triton

@triton_op("mylib::fused_gelu", mutates_args={})
def fused_gelu(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    wrap_triton(gelu_kernel)[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
    return y
```

Registered this way, the kernel works under `torch.compile` without a graph break. Add a
backward with `fused_gelu.register_autograd(...)`. The [Triton note](../notes/08-triton.md)
and the [LeetGPU solutions](../leetgpu/index.md) show how to write the kernel itself.
