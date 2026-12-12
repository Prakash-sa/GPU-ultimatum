"""A custom PyTorch op done properly: schema, fake (meta) implementation, autograd formula.

    python docs/ml/src/custom_op.py

`gpuu::bias_gelu(x, b) = gelu_tanh(x + b)`. Registered with torch.library, so it
  * works under torch.compile with fullgraph=True (no graph break), because the fake
    implementation tells the compiler the output's shape and dtype without running it;
  * has its own backward (one fused pass instead of autograd's chain of small ops);
  * passes torch.library.opcheck, which tests the schema, fake, autograd and compile rules.

On a CUDA machine with Triton installed, the op dispatches to the Triton kernel below;
everywhere else it runs the PyTorch reference. The tests (tests/ml/test_distributed.py)
run on the CPU, so they check the registration and the backward maths, not the Triton path.
"""
import math

import torch
from torch.library import custom_op

try:
    import triton
    import triton.language as tl
    HAS_TRITON = torch.cuda.is_available()
except ImportError:
    HAS_TRITON = False

K = math.sqrt(2.0 / math.pi)
C = 0.044715

if HAS_TRITON:
    @triton.jit
    def _bias_gelu_kernel(x_ptr, b_ptr, y_ptr, n, D, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        u = tl.load(x_ptr + offs, mask=mask).to(tl.float32) + tl.load(b_ptr + offs % D, mask=mask).to(tl.float32)
        t = 2 * tl.sigmoid(2 * 0.7978845608028654 * (u + 0.044715 * u * u * u)) - 1   # tanh
        tl.store(y_ptr + offs, (0.5 * u * (1 + t)).to(y_ptr.dtype.element_ty), mask=mask)


def _reference(x, b):
    return torch.nn.functional.gelu(x + b, approximate="tanh")


@custom_op("gpuu::bias_gelu", mutates_args=())
def bias_gelu(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and x.is_contiguous():
        y = torch.empty_like(x)
        n = x.numel()
        _bias_gelu_kernel[(triton.cdiv(n, 1024),)](x, b, y, n, b.numel(), BLOCK=1024)
        return y
    return _reference(x, b)


@bias_gelu.register_fake
def _(x, b):
    torch._check(b.shape == x.shape[-1:], lambda: "b must match the last dim of x")
    return torch.empty_like(x)                       # shape and dtype only, no computation


def _setup(ctx, inputs, output):
    x, b = inputs
    ctx.save_for_backward(x, b)


def _backward(ctx, gy):
    x, b = ctx.saved_tensors
    u = x + b
    t = torch.tanh(K * (u + C * u ** 3))
    dgelu = 0.5 * (1 + t) + 0.5 * u * (1 - t * t) * K * (1 + 3 * C * u * u)
    gx = gy * dgelu
    gb = gx.reshape(-1, b.numel()).sum(0)
    return gx, gb


bias_gelu.register_autograd(_backward, setup_context=_setup)


if __name__ == "__main__":
    x, b = torch.randn(4, 16, requires_grad=True), torch.randn(16, requires_grad=True)
    y = torch.compile(lambda x, b: bias_gelu(x, b) * 2, fullgraph=True)(x, b)
    y.sum().backward()
    print("compiled with fullgraph=True; max |y - ref| =", (y / 2 - _reference(x, b)).abs().max().item())
