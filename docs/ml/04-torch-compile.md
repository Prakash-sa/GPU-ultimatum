# 4. torch.compile

![Fusion](../assets/img/ml/compile-fusion.png)

In eager mode every PyTorch op is its own kernel: it reads its inputs from DRAM and
writes its output back. A chain of elementwise ops (bias, activation, dropout, residual,
scaling) is memory-bound, and each op pays the full round trip plus a launch.
`torch.compile` captures the Python into a graph (Dynamo), and Inductor generates
**fused** Triton kernels, so the intermediates stay in registers.

```python
model = torch.compile(model)                         # default: fusion, no CUDA graphs
model = torch.compile(model, mode="reduce-overhead") # + CUDA graphs: for small batches, launch-bound
model = torch.compile(model, mode="max-autotune")    # + autotuned GEMM templates: longest compile
```

| | |
|---|---|
| Wins most on | chains of elementwise / normalization ops, small models or small batches (launch-bound) |
| Wins least on | a model that is already one big GEMM per layer with fused attention |
| First call | compiles (seconds to minutes). Exclude it from timings; cache with `TORCHINDUCTOR_FX_GRAPH_CACHE` (on by default in recent versions) |
| `reduce-overhead` | records CUDA graphs: needs static shapes, and outputs are overwritten by the next call (clone if you keep them) |

## Graph breaks and recompiles

A **graph break** splits the model into several graphs with Python in between, which
loses fusion across the break. A **recompile** happens when an input changes in a way
the compiled graph didn't assume (a new shape, dtype or a Python constant).

```python
explanation = torch._dynamo.explain(fn)(x)           # graph_break_count, reasons
# or, while running:  TORCH_LOGS="graph_breaks,recompiles" python train.py
```

| Cause | Fix |
|---|---|
| `print`, logging, `.item()` inside the model | move them out of the compiled region |
| data-dependent control flow (`if x.sum() > 0`) | `torch.where`, or `torch.cond` |
| shapes changing every step (variable sequence length) | pad to a few bucket sizes, or `dynamic=True` / `torch._dynamo.mark_dynamic` |
| unsupported library call | wrap it as a custom op (page 5), or `torch.compiler.disable` that function |

**Tested on CPU:** the compiled model's output matches eager to 1e-6, and a `print()`
inside a compiled function shows up as exactly one graph break in `torch._dynamo.explain`.
