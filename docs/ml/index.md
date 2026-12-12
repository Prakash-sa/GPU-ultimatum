# ML optimization: making PyTorch code fast

The GPU notes explain why a kernel is fast. This section applies that to the code most
people actually run: a PyTorch training or inference loop. Each page starts with a
figure, shows the few lines that matter, and says what they buy and what they cost.

The order matters: **measure first** (page 1), then remove the cheap stalls (pages 2–4), then
the bigger changes (pages 5–8), then scale out (pages 10–13) and write custom kernels (14–15). Most slow PyTorch jobs are not slow because of maths:
the GPU is idle, waiting for data, for the CPU or for memory.

![Anatomy of a step](../assets/img/ml/step-anatomy.png)

## Pages

| # | Page | The idea in one line |
|---|---|---|
| 1 | [Measure the step](01-measure.md) | time on the GPU with events or the profiler; never a bare `time.time()` |
| 2 | [Input pipeline and sync points](02-input-and-sync.md) | keep the CPU ahead of the GPU: workers, pinned memory, no `.item()` per step |
| 3 | [Mixed precision](03-mixed-precision.md) | bf16 autocast: 989 vs 67 TFLOPS for plain FP32 on H100; TF32 for the rest |
| 4 | [torch.compile](04-torch-compile.md) | fuse elementwise chains, cut launches; watch for graph breaks and recompiles |
| 5 | [Fused kernels](05-fused-kernels.md) | SDPA (flash attention), fused optimizers, your own Triton op |
| 6 | [The memory budget](06-memory.md) | 16 bytes per parameter before activations; checkpoint, accumulate, shard |
| 7 | [Shapes and layout](07-shapes.md) | multiples of 64, padded vocab, channels_last, no hidden copies |
| 8 | [Inference](08-inference.md) | decode is memory-bound: batch it, cache K/V, quantize the weights |
| 9 | [Putting it together](09-putting-it-together.md) | one tested training step with all of it on, and the order to try things |
| 10 | [Data parallel (DDP) done right](10-ddp.md) | buckets overlap the all-reduce with backward; `no_sync` for accumulation |
| 11 | [FSDP](11-fsdp.md) | shard everything 1/N, all-gather a block just in time; HSDP across nodes; DCP checkpoints |
| 12 | [DeepSpeed ZeRO](12-deepspeed.md) | ZeRO stages 1–3, CPU/NVMe offload, ZeRO++; FSDP2 or DeepSpeed? |
| 13 | [Choosing a parallelism layout](13-parallelism-layout.md) | TP inside the node, PP across, DP/FSDP across replicas |
| 14 | [Custom kernels as PyTorch ops](14-custom-ops.md) | `torch.library`: schema, fake, autograd, opcheck; Triton and C++ routes |
| 15 | [Custom kernel catalog](15-kernel-catalog.md) | every hot op group in a transformer and its fused replacement |
| | [ML optimization cheat sheet](cheatsheet.md) | symptom → fix on one page |

## The code behind the pages

- [`optimized_step.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/optimized_step.py): a small transformer training
  step with each technique switched on, marked with the page that explains it.
- [`memory_calc.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/memory_calc.py): the training-memory, KV-cache and
  decode-intensity numbers used on pages 6 and 8.
- [`custom_op.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/custom_op.py) and [`distributed_demo.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/ml/src/distributed_demo.py):
  a registered custom op, and DDP/FSDP2 on two CPU processes checked against one process
  (tested in [`tests/ml/test_distributed.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_distributed.py)).
- [`tests/ml/test_ml.py`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/tests/ml/test_ml.py): CPU tests that each technique keeps
  the maths the same (or changes it only as described). No GPU timings are claimed: the
  speed arguments on these pages come from byte and FLOP counts and spec-sheet numbers.

Diagrams on pages 10–15 are Excalidraw files: each page links the editable `.excalidraw`.
The [system design](../system-design/index.md) section uses the same style.

Related: [optimization strategies](../notes/09-optimization-strategies.md) (kernel
level), [profiling](../notes/06-profiling.md), [distributed training](../hpc/02-distributed-training.md)
(DDP/FSDP/TP and their traffic), [softmax attention](../leetgpu/18-softmax-attention.md)
(flash attention written out), [int8 quantization](../kernels/08-int8-quant.md).
