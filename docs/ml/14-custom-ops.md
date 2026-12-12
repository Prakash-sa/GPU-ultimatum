# 14. Custom kernels as PyTorch ops

![Custom op anatomy](../assets/excalidraw/custom-op-anatomy.png)

*Editable diagram: [custom-op-anatomy.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/custom-op-anatomy.excalidraw).*

Full code: [custom_op.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/custom_op.py) · tests in [test_distributed.py](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_distributed.py)

A fast kernel is only useful if PyTorch can use it everywhere a normal op works: under
autograd, inside `torch.compile` without a graph break, with the right device dispatch,
and in distributed and checkpointed code. `torch.library` gives an op a **schema**, and
you register each piece separately.

## Python custom op (wrapping any kernel)

```python
@custom_op("gpuu::bias_gelu", mutates_args=())
def bias_gelu(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return launch_my_kernel(x, b) if x.is_cuda else reference(x, b)

@bias_gelu.register_fake                       # shapes only: what torch.compile traces
def _(x, b): return torch.empty_like(x)

bias_gelu.register_autograd(backward, setup_context=save_x_and_b)   # analytic gradient
torch.library.opcheck(bias_gelu, (x, b))       # checks schema, fake, autograd, compile
```

## Triton kernel: `triton_op`

```python
@triton_op("gpuu::bias_gelu_t", mutates_args={})
def bias_gelu_t(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    wrap_triton(bias_gelu_kernel)[(triton.cdiv(x.numel(), 1024),)](x, b, y, x.numel(), b.numel(), BLOCK=1024)
    return y
```

With `triton_op` + `wrap_triton`, `torch.compile` can see **into** the Triton kernel and
optimize around it; no fake implementation is needed.

## C++/CUDA kernel: `TORCH_LIBRARY`

```cpp
TORCH_LIBRARY(gpuu, m) { m.def("bias_gelu(Tensor x, Tensor b) -> Tensor"); }
TORCH_LIBRARY_IMPL(gpuu, CUDA, m) { m.impl("bias_gelu", &bias_gelu_cuda); }   // launches the kernel
```

Build with `torch.utils.cpp_extension` (`CUDAExtension` in `setup.py`, or `load_inline`
for experiments), then call it as `torch.ops.gpuu.bias_gelu(x, b)`. Register the fake
implementation and autograd from Python, as above. Every CUDA kernel in this repo
([classic kernels](../kernels/index.md), [LeetGPU](../leetgpu/index.md)) has an
`extern "C"` entry point that drops into `bias_gelu_cuda`.

## When a custom kernel is worth it

| Situation | Better choice |
|---|---|
| a chain of elementwise / norm ops | `torch.compile` first: it generates the fused kernel for you |
| a known pattern (attention, cross-entropy, RMSNorm, RoPE) | an existing library kernel (page 15) |
| the profile shows one op dominating, and you can save DRAM passes or FLOPs that the compiler can't | write it: Triton first, CUDA when you need shared memory, warp-level or tensor-core control |
| it must run without Python (serving) | C++ op, or export to TensorRT |

**Checklist for a production op:** fake implementation (no graph breaks), backward that is
itself a custom op or plain PyTorch, `opcheck` and `gradcheck` in tests, a reference
fallback for CPU, contiguity and dtype checks, and a benchmark against the PyTorch
version on real shapes.

**Tested on CPU:** the op equals `gelu_tanh(x + b)` exactly; the analytic backward passes
`gradcheck` in float64; `opcheck` passes; and inside `torch.compile` it causes 0 graph
breaks. The Triton path needs a CUDA GPU and is not run by these tests.
