# Hopper (H100) programming

Study notes for programming the H100 the way its fast kernels do: asynchronous copies with the
Tensor Memory Accelerator (TMA), mbarriers, thread block clusters, warpgroup MMA (WGMMA),
warp-specialized pipelines and multi-GPU scale-out.

The pages follow the lesson order of **Prateek Shukla's
[CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/)**. The course's slides
are not reproduced here: they belong to the author, so each page links to the
matching slide deck instead. The explanations, diagrams and code on these pages are
written independently, from NVIDIA's public documentation (CUDA C++ Programming Guide, PTX
ISA, CUDA Driver API) and from CUTLASS. Read the slides and these notes side by side.

```mermaid
flowchart LR
    A["1. H100 as a machine"] --> B["2. Clusters and PTX"]
    B --> C["3. Async and barriers"]
    C --> D["4. cuTensorMap"]
    D --> E["5. cp.async.bulk"]
    E --> F["6. WGMMA part 1"]
    F --> G["7. WGMMA part 2"]
    G --> H["8. Kernel design"]
    H --> H1["8a. Stream-K"]
    H --> H2["8b. Kernel launch"]
    H --> I["9. Multi-GPU part 1"]
    I --> J["10. Multi-GPU part 2"]
```

## Lessons and slides

| # | Notes | Slides (by the course author) | Example |
|---|---|---|---|
| 1 | [The H100 as a machine](01-hopper-architecture.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/1.%20Introduction%20to%20H100.pdf) | |
| 2 | [Clusters, data types, inline PTX, state spaces](02-clusters-and-ptx.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/2.%20Clusters,%20Data%20types,%20inline%20PTX,%20State%20Spaces.pdf) | [`cluster_dsmem.cu`](src/cluster_dsmem.cu) |
| 3 | [Asynchronicity and barriers](03-async-and-barriers.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/3.%20Asynchronicity%20and%20barriers.pdf) | [`mbarrier_bulk_copy.cu`](src/mbarrier_bulk_copy.cu) |
| 4 | [cuTensorMap](04-cutensormap.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/4.%20cuTensorMap.pdf) | [`tma_2d_load.cu`](src/tma_2d_load.cu) |
| 5 | [cp.async.bulk](05-cp-async-bulk.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/5.%20cp.async.bulk.pdf) | [`tma_2d_load.cu`](src/tma_2d_load.cu) |
| 6 | [WGMMA part 1](06-wgmma-part-1.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/6.%20WGMMA-1.pdf) | [`wgmma_m64n64k16.cu`](src/wgmma_m64n64k16.cu) |
| 7 | [WGMMA part 2](07-wgmma-part-2.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/7.%20Wgmma%20part%202.pdf) | |
| 8 | [Kernel design](08-kernel-design.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/8.%20Kernel%20Design.pdf) | |
| 8a | [Stream-K](08a-stream-k.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/8.1%20Stream-K.pdf) | [`stream_k.py`](src/stream_k.py) |
| 8b | [Kernel launch](08b-kernel-launch.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/8.2%20Kernel%20Launch.pdf) | [`pdl_launch.cu`](src/pdl_launch.cu) |
| 9 | [Multi-GPU part 1: inside a DGX H100](09-multi-gpu-part-1.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/9.%20Multi%20GPU.pdf) | |
| 10 | [Multi-GPU part 2: from Slurm to NCCL](10-multi-gpu-part-2.md) | [PDF](https://cudacourseh100.github.io/H100-Course/slides/10.%20Multi%20GPU%20%20Part%202.pdf) | |

The course site also has [lesson pages](https://cudacourseh100.github.io/#lessons) and
[all slides on one page](https://cudacourseh100.github.io/slides.html).

## What Hopper changes, in one table

| Ampere (A100) habit | Hopper (H100) replacement | Page |
|---|---|---|
| Every thread computes addresses and issues `cp.async` of 4–16 bytes | One thread hands a **tensor map** to the TMA, which copies a whole tile | [4](04-cutensormap.md), [5](05-cp-async-bulk.md) |
| `__syncthreads()` after copies | **mbarrier** with an expected byte count; consumers wait on a phase | [3](03-async-and-barriers.md) |
| Blocks never talk to each other | **Clusters** of up to 8 (16 non-portable) CTAs share **distributed shared memory** | [2](02-clusters-and-ptx.md) |
| `mma.sync` per warp, operands in registers | **`wgmma.mma_async`** per warpgroup (128 threads), B (and optionally A) read straight from shared memory | [6](06-wgmma-part-1.md), [7](07-wgmma-part-2.md) |
| Every warp both loads and computes | **Warp specialization**: producer warps load, consumer warps compute, registers rebalanced with `setmaxnreg` | [8](08-kernel-design.md) |
| One block per output tile, many waves | **Persistent** kernels, tile schedulers, Stream-K for the last wave | [8](08-kernel-design.md), [8a](08a-stream-k.md) |
| Kernel N+1 starts after kernel N ends | **Programmatic dependent launch** overlaps the next kernel's prologue | [8b](08b-kernel-launch.md) |

## Running the examples

The CUDA files need an H100 (or another `sm_90a` GPU) to run. They have **not been run here**:
they are compile-checked with the real `nvcc` for `sm_90a` in NVIDIA's CUDA 12.6 container,
which needs no GPU:

```bash
docker run --rm -v "$PWD":/w -w /w nvidia/cuda:12.6.3-devel-ubuntu24.04 bash tests/cuda/nvcc_check_h100.sh
```

On an H100:

```bash
nvcc -std=c++17 -O3 -arch=sm_90a docs/h100/src/cluster_dsmem.cu -o cluster_dsmem && ./cluster_dsmem
```

Each program checks its result against a CPU reference and prints `PASS` or `FAIL`. The
`a` in `sm_90a` matters: WGMMA, `setmaxnreg` and some TMA forms exist only in the
architecture-specific target, so code built for plain `sm_90` will not use them.

The Stream-K model is plain Python and is tested:

```bash
python docs/h100/src/stream_k.py
python -m unittest discover -s tests/h100 -v
```

## Before you start

These notes assume the basics from the [GPU programming notes](../notes/index.md), especially
[memory hierarchy](../notes/02-memory-hierarchy.md),
[warp primitives](../notes/13-warp-primitives.md) and
[streams](../notes/04-streams.md). For GEMM tiling from scratch, see
[LeetGPU 09: GEMM](../leetgpu/09-gemm.md). H100 numbers are in the
[GPU spec sheets](../gpu-spec-sheets.md).
