# GPU Ultimatum

Notes on GPU programming and hardware datasheets for data-center GPUs.

## Start here

- **[GPU spec sheets](gpu-spec-sheets.md)**: a detailed datasheet for each of the
  T4, L40S, RTX PRO 6000 Blackwell, A100, H100, H200, B200 and MI300X, plus a side-by-side
  comparison. An interactive version covering five of them is
  [on Claude](https://claude.ai/artifact/TMvw41QWkQS1HHFvvfZArN).
- **[GPU programming notes](notes/index.md)**: CUDA from the execution model up to
  multi-GPU and profiling.
- **[Cheat sheet](notes/cheatsheet.md)**: one page of APIs, limits and formulas.
- **[Hopper (H100) programming](h100/index.md)**: TMA and cuTensorMap, mbarriers, clusters and DSMEM, WGMMA, warp-specialized pipelines, Stream-K, programmatic dependent launch, DGX H100 and NCCL bootstrap. Follows the lessons of Prateek Shukla's *CUDA Programming for NVIDIA H100s* (slides linked per lesson); sm_90a examples compile-checked.
- **[ML optimization](ml/index.md)**: making PyTorch code fast: measuring a step, input pipeline and sync points, mixed precision, `torch.compile`, fused attention and optimizers, the memory budget, shapes, LLM inference, DDP, FSDP, DeepSpeed ZeRO, parallelism layouts and custom kernels as PyTorch ops; figure-first, with tested examples and a cheat sheet.
- **[ML system design](system-design/index.md)**: training platform, LLM serving, data pipeline and recommendation training designs, each driven by tested capacity numbers and drawn as editable Excalidraw diagrams.
- **[HPC and ML infrastructure](hpc/index.md)**: the cluster around the GPUs: Linux nodes, InfiniBand/RoCE, Lustre/GPFS/VAST/NFS, file formats and compression, data movement, Slurm/HyperQueue/Ray, troubleshooting, automation; with a cheat sheet, interview Q&A and tested tools.
- **[Interview Q&A](interview-qa.md)**: GPU, ML-systems and multi-GPU interview questions with short answers.
- **[Classic custom kernels](kernels/index.md)**: fused activations, RoPE, fused cross-entropy, top-k, bitonic and radix sort, Philox dropout, int8 quantization, embedding bag, max pooling: one picture and the key lines each, tested CUDA C++.
- **[C++ for GPU programmers](cpp/index.md)**: the C++ behind CUDA code, one picture and a few lines at a time (follows CoffeeBeforeArch's *C++ From Scratch*).
- **[High-performance C++](cpp-perf/index.md)**: making C++ fast on a CPU, with eight measured experiments: caches, SIMD, allocation, branches, threads, abstraction cost and a matmul case study.
- **[CUDA crash course](cuda-course/index.md)**: vector add, matmul, reduction, histogram and convolution, improved one visual step at a time (follows CoffeeBeforeArch's *CUDA Crash Course*).
- **[Before GPU Engineering](notes/before-gpu/index.md)**: a 56-chapter, first-principles notebook on how GPU hardware works, from transistors to profiling. By Ranjan Yadav (MIT), part of the notes.
- **[LeetGPU solutions in Triton and CUDA](leetgpu/index.md)**: 23 problems, each solved in Triton and in CUDA C++, tested, with explanations, T4 vs H100 notes, profiling steps and videos. Plus four stream practice problems (S1–S4): pipelined copies, fork-join with events, halo overlap, CUDA Graphs.

## Reading order

1. [Execution model](notes/01-execution-model.md)
2. [Memory hierarchy](notes/02-memory-hierarchy.md)
3. [Performance optimization](notes/03-performance.md)
4. [Streams and concurrency](notes/04-streams.md)
5. [Multi-GPU and NCCL](notes/05-multi-gpu.md)
6. [Profiling and debugging](notes/06-profiling.md)
7. [GPU from Python](notes/07-python.md)
8. [Programming with Triton](notes/08-triton.md)
9. [Optimization strategies](notes/09-optimization-strategies.md)
10. [How GPUs talk to each other](notes/10-multi-gpu-communication.md)
