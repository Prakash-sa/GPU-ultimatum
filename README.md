# GPU Ultimatum

Notes on GPU programming (CUDA, memory, performance, multi-GPU, profiling, Python
GPU stacks) and a GPU hardware reference sheet.

**Read online:** <https://prakash-sa.github.io/GPU-ultimatum/>

## Contents

| Page | What it covers |
|------|----------------|
| [GPU spec sheets](docs/gpu-spec-sheets.md) | Datasheet per GPU in `docs/gpus/` (T4, L40S, RTX PRO 6000 Blackwell, A100, H100, H200, B200, MI300X): unit counts, clocks, memory levels, throughput per format, CUDA limits, links, power, MIG, variants, sources; plus a side-by-side page ([interactive version](https://claude.ai/artifact/TMvw41QWkQS1HHFvvfZArN)) |
| [1. Execution model](docs/notes/01-execution-model.md) | Threads, warps, blocks, grids, SMs, divergence |
| [2. Memory hierarchy](docs/notes/02-memory-hierarchy.md) | Registers, shared, L1/L2, global, constant, unified memory |
| [3. Performance optimization](docs/notes/03-performance.md) | Roofline, coalescing, occupancy, bank conflicts, tiling |
| [4. Streams and concurrency](docs/notes/04-streams.md) | Streams, events, async copies, pinned memory, CUDA Graphs |
| [5. Multi-GPU and NCCL](docs/notes/05-multi-gpu.md) | P2P, NVLink vs PCIe, NCCL collectives, CUDA-aware MPI |
| [6. Profiling and debugging](docs/notes/06-profiling.md) | Nsight Systems, Nsight Compute, NVTX, compute-sanitizer |
| [7. GPU from Python](docs/notes/07-python.md) | CuPy, Numba, Triton, PyTorch |
| [8. Programming with Triton](docs/notes/08-triton.md) | Triton kernels: vector add, fused softmax, stencils, autotuned matmul, debugging |
| [9. Optimization strategies](docs/notes/09-optimization-strategies.md) | Bottleneck diagnosis and fixes for memory-, latency-, compute- and launch-bound code, multi-GPU |
| [10. How GPUs talk to each other](docs/notes/10-multi-gpu-communication.md) | NVLink, NVSwitch, PCIe, InfiniBand, Infinity Fabric, NUMA; NCCL, RCCL, MPI, NVSHMEM; NVIDIA vs AMD; where data should and shouldn't move |
| [11. Inside AWS GPU instances](docs/notes/11-aws-gpu-instances.md) | Wiring diagrams for g6e.2xlarge, p5.4xlarge, p4d, p5, p5en (H200) and p6-b200: NVLink/NVSwitch, PCIe, NUMA, EFA |
| [12. Gradient, divergence and stencils](docs/notes/12-stencils-and-discretization.md) | Finite differences, multi-dimensional layout, ghost cells, staggered grids, cost model, 2.5-D blocking; tested Triton and CUDA C++ kernels |
| [13. Warp primitives and cooperative groups](docs/notes/13-warp-primitives.md) | Shuffles (up, down, xor, indexed), votes, match, `__reduce_*_sync`, barriers and fences, masks and convergence, cooperative groups, `grid.sync()`, clusters; one tested kernel per primitive |
| [Hopper (H100) programming](docs/h100/index.md) | 12 pages following the lessons of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) (slides linked, not copied): H100 architecture, clusters/DSMEM and inline PTX, async proxies and mbarriers, cuTensorMap, cp.async.bulk and multicast, WGMMA, warp-specialized kernel design, Stream-K, kernel launch and PDL, DGX H100 and NCCL bootstrap. sm_90a examples in `docs/h100/src/` (`tests/cuda/nvcc_check_h100.sh`) and a tested Stream-K model (`tests/h100`) |
| [ML optimization](docs/ml/index.md) | 15 visual pages on making PyTorch fast: measuring, input pipeline and sync points, bf16/TF32/FP8, `torch.compile`, SDPA and fused optimizers, memory, shapes, LLM inference, DDP, FSDP2, DeepSpeed ZeRO, parallelism layouts, custom ops with `torch.library` and a transformer kernel catalog; plus a [cheat sheet](docs/ml/cheatsheet.md), tested examples in `docs/ml/src/` and CPU tests (`python tests/ml/test_ml.py`, `python tests/ml/test_distributed.py`) |
| [ML system design](docs/system-design/index.md) | Training platform, LLM serving, data pipeline and recsys designs with capacity math (`docs/system-design/src/capacity.py`, tested) and editable Excalidraw diagrams (`docs/assets/excalidraw/*.excalidraw`) |
| [HPC and ML infrastructure](docs/hpc/index.md) | 10 pages for running GPU clusters: Linux nodes, distributed training support, InfiniBand/RoCE, parallel storage (Lustre, GPFS, VAST, DDN, NFS) and storage vs memory, file formats and time-series compression, data movement, Slurm and HyperQueue/Ray, cross-stack troubleshooting, automation and monitoring, advising and hardware evaluation; plus [cheat sheet](docs/hpc/cheatsheet.md), [interview Q&A](docs/hpc/interview-qa.md) and tested tools in `docs/hpc/src/` (`python -m unittest discover -s tests/hpc`) |
| [Interview Q&A](docs/interview-qa.md) | GPU, ML-systems and multi-GPU interview questions with short answers |
| [Optimization cheat sheet](docs/notes/optimization-cheatsheet.md) · [Profiling cheat sheet](docs/notes/profiling-cheatsheet.md) | One-page visual references: roofline map of which fix applies where, ranked fixes per bound, symptom → fix; tools, commands, ncu metrics with healthy values, stall reasons |
| [Classic custom kernels](docs/kernels/index.md) | 10 hand-written kernels (bias+GELU/SwiGLU, RoPE, fused cross-entropy, top-k, bitonic sort, radix sort, Philox dropout, int8 quantization, embedding bag, max pooling), each with a figure and the key lines; tested CUDA C++ in `docs/kernels/src/` |
| [C++ for GPU programmers](docs/cpp/index.md) | 9 visual parts following CoffeeBeforeArch's *C++ From Scratch* outline, each topic tied to how it appears in CUDA code; tested programs in `docs/cpp/src/` |
| [High-performance C++](docs/cpp-perf/index.md) | 8 measured experiments (caches, SIMD, allocation, branches, threads, abstraction cost, a matmul taken from 1.7 to 142 GFLOP/s); self-checking programs in `docs/cpp-perf/src/`, results in `docs/cpp-perf/results/` |
| [CUDA crash course](docs/cuda-course/index.md) | 5 modules, 21 optimization steps (data movement, tiling, reduction addressing, atomics, constant/shared memory), each with a figure and only the changed lines; tested in `docs/cuda-course/src/` |
| [Before GPU Engineering](docs/notes/before-gpu/index.md) | 56-chapter first-principles notebook on GPU hardware by Ranjan Yadav (MIT), imported into the notes |
| [Cheat sheet](docs/notes/cheatsheet.md) | Quick reference of APIs, limits and formulas |
| [LeetGPU solutions (Triton + CUDA)](docs/leetgpu/index.md) | 23 challenges: one `.py` (Triton kernel + `solve()` + tests), one `.cu` (CUDA C++ `solve()`) and one `.md` (explanation, T4 vs H100, profiling, scaling, videos) each. Plus S1–S4, stream practice problems in the same format (pipelining, events, halo overlap, CUDA Graphs). See also [benchmark, profile, scale](docs/leetgpu/benchmarking.md) |

## Building locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdocs serve          # http://127.0.0.1:8000
```

## Running the LeetGPU solutions

```bash
pip install torch triton
python docs/leetgpu/05_softmax.py                     # tests + benchmark on a CUDA GPU
PROFILE=1 python docs/leetgpu/05_softmax.py           # + torch.profiler table and trace
TRITON_INTERPRET=1 python docs/leetgpu/05_softmax.py  # no GPU: kernels run on the CPU

python tests/cuda/run_tests.py --gpu 05_softmax       # CUDA version: build with nvcc, test on the GPU
```

Without a GPU, the CUDA versions are tested in Docker: `tests/cuda/run_tests.py` runs them
on the CPU through `tests/cuda/cuda_cpu.h`, and `tests/cuda/nvcc_check.sh` compiles them
with the real nvcc for sm_75/80/90. See
[Running the CUDA versions](docs/leetgpu/index.md#running-the-cuda-versions).

## Regenerating the figures

The PNGs and animated GIFs in `docs/assets/img/` are generated by
`scripts/make_figures.py`, `scripts/make_leetgpu_figures.py`,
`scripts/make_comm_figures.py`, `scripts/make_instance_figures.py`,
`scripts/make_stencil_figures.py`, `scripts/make_warp_figures.py`, `scripts/make_cpp_figures.py` and
`scripts/make_course_figures.py`, `scripts/make_cheatsheet_figures.py`,
`scripts/make_kernel_figures.py`, `scripts/make_stream_figures.py`, `scripts/make_ml_figures.py`,
`scripts/make_cpp_perf_figures.py` (matplotlib; it reads the saved benchmark results) and
`scripts/make_excalidraw_diagrams.py` (Excalidraw files plus PNGs, drawn with the OFL font in `scripts/fonts/`). Flow
diagrams are inline Mermaid blocks.

```bash
pip install -r requirements-figures.txt
python scripts/make_figures.py
python scripts/make_leetgpu_figures.py
python scripts/make_stream_figures.py
python scripts/make_ml_figures.py
python scripts/make_excalidraw_diagrams.py
python scripts/make_comm_figures.py
python scripts/make_instance_figures.py
python scripts/make_stencil_figures.py
python scripts/make_warp_figures.py
python scripts/make_cpp_figures.py
python scripts/make_cpp_perf_figures.py
python scripts/make_course_figures.py
python scripts/make_cheatsheet_figures.py
python scripts/make_kernel_figures.py
```

## Updating the Before GPU Engineering notebook

`docs/notes/before-gpu/` is generated from
[BEFORE-GPU-ENGINEERING](https://github.com/BEFORE-GPU-ENGINEERING/BEFORE-GPU-ENGINEERING)
(MIT, © Ranjan Yadav). Each chapter keeps its upstream HTML (text, highlights, diagrams)
inside a Markdown page, so it uses the site theme; the script also writes the nav block in
`mkdocs.yml` and redirects from the old `docs/before-gpu/` URLs. Don't edit the generated
pages by hand. To pull new chapters:

```bash
git clone --depth 1 https://github.com/BEFORE-GPU-ENGINEERING/BEFORE-GPU-ENGINEERING /tmp/bge
python scripts/import_before_gpu.py /tmp/bge
```

## Publishing to GitHub Pages

`.github/workflows/pages.yml` builds the site with `mkdocs build --strict` and
deploys it on every push to `main`. You only need to turn it on once: in the
repository on GitHub, go to **Settings → Pages → Build and deployment → Source**
and choose **GitHub Actions**.
