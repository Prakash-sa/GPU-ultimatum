# 1. Measure the step

![Anatomy of a step](../assets/img/ml/step-anatomy.png)

CUDA is asynchronous: a PyTorch call **queues** a kernel and returns. A CPU timer around
it measures the launch, not the work. Time GPU work with events, which run on the GPU's
own clock, and warm up first (the first iterations include compilation, cuDNN autotuning
and allocator growth).

```python
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for _ in range(10): step()                    # warm-up: compile, autotune, allocator
start.record()
for _ in range(50): step()
end.record(); torch.cuda.synchronize()
print(start.elapsed_time(end) / 50, "ms per step")
```

For **where** the time goes, use the profiler on a few steps:

```python
from torch.profiler import profile, schedule, ProfilerActivity, tensorboard_trace_handler
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=2, active=3),
             on_trace_ready=tensorboard_trace_handler("./trace"), record_shapes=True) as prof:
    for _ in range(6): step(); prof.step()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

| Look at | It tells you |
|---|---|
| GPU timeline with **gaps** | the GPU waits: for data (page 2), for the CPU to launch (page 4), or for a sync |
| many short kernels (< 10 µs) | launch-bound: fuse with `torch.compile`, or CUDA graphs |
| one op dominates (`aten::mm`, attention) | compute-bound: precision (3), fused attention (5), shapes (7) |
| `cudaStreamSynchronize` / `aten::item` on the CPU row | a sync point inside the step (2) |
| memory timeline | peak memory and what holds it (6) |

**Tools, from coarse to fine:**

- `nvidia-smi dmon` / DCGM: utilization over time. "GPU util 100 %" only means *a* kernel
  was running, not that the SMs were busy.
- `torch.profiler` → TensorBoard or Perfetto: per-op time, shapes, gaps.
- `nsys profile -t cuda,nvtx python train.py`: the whole system (CPU threads, data
  loader, NCCL, copies). Label regions with `torch.cuda.nvtx.range("forward")`.
- `ncu`: one kernel in depth, once you know which one ([profiling note](../notes/06-profiling.md)).
- `torch.utils.benchmark.Timer`: micro-benchmarks of one function, with the synchronize
  and warm-up done for you.

**Report it as a rate**: tokens/s or samples/s, and MFU, the fraction of the GPU's
peak FLOPs the model uses. For a transformer, training FLOPs ≈ 6 × parameters × tokens,
so MFU = 6 · N · tokens/s ÷ peak FLOPs. 40–50 % on H100 in bf16 is good for
a large model; well under 30 % means one of the stalls in this section is there.
