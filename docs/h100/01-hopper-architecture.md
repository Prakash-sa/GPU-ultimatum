# 1. The H100 as a machine

Follows lesson 1 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/1.%20Introduction%20to%20H100.pdf).

Before writing Hopper kernels, look at the H100 as a machine: what it is built for, where
the data sits, and which units can work at the same time. This page covers:

- what changed from Ampere (A100) to Hopper (H100), and why;
- the headline numbers, SXM vs PCIe;
- synchronous vs asynchronous data movement, and why the Tensor Memory Accelerator (TMA) exists;
- the memory hierarchy read as a pipeline;
- the SM: sub-partitions, warp schedulers, tensor cores and **warpgroups**.

The later pages go into each piece: [clusters and PTX](02-clusters-and-ptx.md),
[barriers](03-async-and-barriers.md), [TMA descriptors](04-cutensormap.md),
[bulk copies](05-cp-async-bulk.md), [WGMMA](06-wgmma-part-1.md), and
[kernel design](08-kernel-design.md). Spec sheets for H100 next to T4, L40S and A100 are in
[GPU spec sheets](../gpu-spec-sheets.md).

## What the H100 is built for

Hopper was designed around large transformer training and inference. Three ideas run
through the whole design:

| Idea | What it means in hardware |
|---|---|
| **Overlap instead of blocking** | Copies and matrix multiplies are launched and run in the background. Threads only wait when they need the result. |
| **Specialization** | Dedicated units for each job: TMA moves tiles, tensor cores do matrix math, and the CUDA cores handle the rest. Warps in one kernel get different roles. |
| **Scale beyond one GPU** | NVLink 4 (900 GB/s per GPU), NVSwitch, and clusters inside the GPU, so a group of SMs can share data. |

### What changed from Ampere

| Feature | A100 (Ampere, sm_80) | H100 (Hopper, sm_90) |
|---|---|---|
| Global → shared copy | `cp.async`: each thread copies 4–16 bytes and computes its own addresses | **TMA** (`cp.async.bulk`): one thread issues a copy of a whole tile; the hardware computes the addresses |
| Copy completion | Per-thread groups (`cp.async.wait_group`) | **Transaction-count mbarriers**: the barrier counts arriving bytes |
| Tensor-core instruction | `mma.sync`: one warp, synchronous, operands in registers | **`wgmma.mma_async`**: four warps (a warpgroup), asynchronous, B (and optionally A) read straight from shared memory |
| CTA cooperation | Blocks share data only through global memory | **Thread block clusters** with **distributed shared memory** (DSMEM) |
| Low precision | FP16, BF16, TF32, INT8 | Adds **FP8** (E4M3, E5M2) on tensor cores, used by the Transformer Engine |
| Launch control | Streams, CUDA Graphs | Adds cluster launch and **programmatic dependent launch** ([8.2](08b-kernel-launch.md)) |
| GPU-to-GPU | NVLink 3, 600 GB/s | NVLink 4, 900 GB/s |

The theme: on Ampere, threads still did most of the work of moving data. On Hopper, threads
mostly **issue** work to dedicated engines and then **synchronize** with them.

## Headline numbers

Dense (no sparsity) tensor-core throughput. The sparse figures NVIDIA often quotes are 2×
these. All values are approximate and depend on clocks and power limits.

| | H100 SXM5 | H100 PCIe |
|---|---|---|
| SMs | 132 | 114 |
| Memory | 80 GB HBM3 | 80 GB HBM2e |
| Memory bandwidth | ~3.35 TB/s | ~2.0 TB/s |
| L2 cache | 50 MB | 50 MB |
| FP16 / BF16 tensor | ~990 TFLOPS | ~756 TFLOPS |
| FP8 tensor | ~1,980 TFLOPS | ~1,513 TFLOPS |
| TF32 tensor | ~495 TFLOPS | ~378 TFLOPS |
| FP64 (vector / tensor) | ~34 / ~67 TFLOPS | ~26 / ~51 TFLOPS |
| GPU-to-GPU link | NVLink 4, 900 GB/s | NVLink bridge 600 GB/s, PCIe Gen5 |
| Max power | up to 700 W | 300–350 W |

One ratio explains most Hopper design choices. At FP16, the SXM part does about
990 TFLOPS against 3.35 TB/s of HBM: **~300 FLOPs per byte** loaded from DRAM. A kernel has to
reuse each loaded byte hundreds of times (from shared memory and registers) to stay
compute-bound. See [arithmetic intensity](../notes/03-performance.md).

## Asynchronous execution is the main shift

### Synchronous copy (the classic pattern)

```cuda
// every thread: load from global into a register, then store to shared
tile[threadIdx.y][threadIdx.x] = A[row * lda + col];
__syncthreads();
```

The load goes through the register file: global → L2 → L1 → **register** → shared. The
thread stalls until the value arrives, uses registers to hold it, and spends instructions
computing addresses.

### Ampere `cp.async`

Global → shared without passing through registers, and without stalling the thread. But
each thread still issues its own 4/8/16-byte copy and computes its own address. Copying a
128×64 FP16 tile (16 KB) still takes 1,024 copy instructions across the block.

### Hopper TMA

One thread issues **one** instruction that copies a whole tile (up to 5-D), described by a
**tensor map** (`CUtensorMap`) that holds the base address, sizes, strides, tile shape and
swizzle mode. The TMA unit computes addresses, handles out-of-bounds elements, swizzles the
layout for bank-conflict-free reads, and reports completion to an **mbarrier** in shared
memory as a count of bytes.

```mermaid
sequenceDiagram
    participant T as Thread 0 (producer)
    participant TMA as TMA unit
    participant B as mbarrier (smem)
    participant W as Consumer warps
    T->>B: arrive.expect_tx(16384 bytes)
    T->>TMA: cp.async.bulk.tensor (tile coords, mbarrier)
    Note over T: free to do other work
    TMA-->>B: complete_tx(bytes) as data lands
    W->>B: try_wait.parity (spin)
    B-->>W: phase flips when bytes == expected
    W->>W: read the tile from shared memory
```

Why it matters:

- **Fewer instructions.** Address arithmetic moves out of the instruction stream and into a
  descriptor ([lesson 4](04-cutensormap.md)).
- **Fewer registers.** Copy threads hold no data and few addresses, which leaves registers
  for the accumulators of the matrix multiply.
- **Real overlap.** A single producer warp can keep several tiles in flight while other
  warps compute ([kernel design](08-kernel-design.md)).
- **Multicast.** In a cluster, one TMA load can deliver the same tile to the shared memory of
  several CTAs ([lesson 5](05-cp-async-bulk.md)).

## The memory hierarchy is a pipeline

Read the hierarchy top to bottom as stages a tile passes through on its way to a tensor
core. Each stage is faster and smaller than the one before.

```mermaid
flowchart LR
    H["HBM3<br/>80 GB, ~3.35 TB/s"] --> L2["L2<br/>50 MB, 2 partitions"]
    L2 --> S["Shared memory<br/>up to 228 KB per SM"]
    S --> R["Registers<br/>256 KB per SM"]
    R --> TC["Tensor cores"]
    S -->|"wgmma reads B (and A)<br/>directly"| TC
```

| Level | Size (H100 SXM) | What it changes for a kernel |
|---|---|---|
| **HBM3** | 80 GB, ~3.35 TB/s | The roofline's memory ceiling. Every byte loaded must be reused many times. |
| **L2** | 50 MB, split into two partitions | Big enough to hold the working set of several tiles of A and B. Tile ordering (rasterization, swizzled block order) decides the L2 hit rate. Data in the far partition costs more to reach. |
| **Shared memory + L1** | 256 KB combined per SM; up to 228 KB as shared memory, at most 227 KB per block (opt-in) | Holds the pipeline stages of A and B tiles. TMA writes here; WGMMA reads here. Bank conflicts and swizzle matter. |
| **Registers** | 64K × 32-bit = 256 KB per SM; max 255 per thread | Hold the accumulators. A 128×256 FP32 accumulator tile across 2 warpgroups is 128 registers per thread. Register budget sets how big a tile can be. |

What changes compared with older GPUs:

- The **path from shared memory to tensor cores no longer needs registers** for the B operand,
  so shared memory capacity, not register count, limits how much input you can stage.
- **Shared memory is now the hub**: TMA fills it, WGMMA drains it, the epilogue writes results
  back through it, and other CTAs in the cluster can read it (DSMEM).
- Because L2 is large, **the order in which CTAs pick tiles** is a real optimization
  ([Stream-K and scheduling](08a-stream-k.md)).

The general hierarchy (latencies, coalescing, banks) is in
[Memory hierarchy](../notes/02-memory-hierarchy.md).

## SMs, tensor cores, warps and dispatch

### SM anatomy

Each H100 SM is split into **four sub-partitions** (also called processing blocks or SMSPs).
Each sub-partition has:

| Per sub-partition | Count |
|---|---|
| Warp scheduler + dispatch unit | 1 (issues one warp instruction per clock) |
| Register file | 16K × 32-bit (64 KB) |
| FP32 units | 32 |
| INT32 units | 16 |
| FP64 units | 16 |
| Tensor core (4th generation) | 1 |
| Load/store units, SFUs | shared pool |

So an SM has 128 FP32 lanes, 4 tensor cores and 256 KB of registers, and it shares the
256 KB L1/shared-memory block and the TMA unit between its sub-partitions.

| Per SM limits (sm_90) | Value |
|---|---|
| Resident threads | 2,048 (64 warps) |
| Resident blocks | 32 |
| Registers per thread | 255 max |
| Shared memory per block | 227 KB max (opt in with `cudaFuncSetAttribute`) |

### Warps and schedulers

A warp is assigned to one sub-partition for its whole life, chosen by warp index
(`warp_id % 4`). Each scheduler picks one ready warp per clock from the warps it owns. Latency
is hidden by having other warps ready while one waits; see
[Execution model](../notes/01-execution-model.md) and
[latency hiding](../notes/before-gpu/putting-it-together/chapter-12.md).

### Tensor cores and WGMMA

Each sub-partition has one tensor core. With `mma.sync` (Ampere style), one warp drives one
tensor core with small tiles (for example m16n8k16), and the warp waits for each result.

Hopper adds a **warpgroup**: **four consecutive warps** (128 threads) whose first warp index is a
multiple of 4. The four warps sit in the four different sub-partitions, so a warpgroup
drives **all four tensor cores of the SM at once**. One `wgmma.mma_async` instruction issues a
matrix multiply of shape **m64 × nN × k16** (N from 8 to 256 in steps of 8 for FP16/BF16),
for example 64×256×16 in one instruction.

| | `mma.sync` (Ampere) | `wgmma.mma_async` (Hopper) |
|---|---|---|
| Issued by | 1 warp (32 threads) | 1 warpgroup (128 threads) |
| Typical FP16 shape | m16n8k16 | m64nNk16, N ≤ 256 |
| A operand | registers | registers or shared memory |
| B operand | registers | shared memory (via descriptor) |
| Completion | synchronous | asynchronous: `commit_group` / `wait_group` |

Bigger instructions mean fewer instructions per FLOP, so the schedulers have time left to
issue the copies, barriers and epilogue work. Details are in
[WGMMA part 1](06-wgmma-part-1.md) and [part 2](07-wgmma-part-2.md).

### FP8 and the Transformer Engine

Hopper tensor cores multiply FP8 inputs (E4M3 or E5M2) and accumulate in FP32 (or FP16), at
twice the FP16 rate. The "Transformer Engine" is the software side (NVIDIA's library) that
picks per-tensor scale factors so values fit FP8's small range. Data types are covered in
[lesson 2](02-clusters-and-ptx.md#data-types-that-show-up-in-hopper-code).

## Optimization takeaways

1. **Keep the tensor cores fed.** At ~300 FLOPs per HBM byte, the main question is how a
   tile reaches the tensor cores, not how to do the multiply.
2. **Move data with TMA, not threads.** One thread issues copies; the other warps compute.
3. **Synchronize with mbarriers.** Byte-counting barriers tell consumers exactly when a tile
   has arrived ([lesson 3](03-async-and-barriers.md)).
4. **Think in warpgroups.** Matrix math is issued per 128 threads, and register budgets are
   planned per warpgroup.
5. **Give warps roles.** Producer warps load, consumer warpgroups multiply, and the
   epilogue stores ([kernel design](08-kernel-design.md)).
6. **Use the cluster.** Multicast and DSMEM let neighbouring CTAs share tiles instead of
   loading them twice.
7. **Order the tiles for L2.** Which CTA works on which tile, and when, decides how often
   tiles come from L2 instead of HBM.

## About the examples in this section

The CUDA files in [`docs/h100/src/`](https://github.com/Prakash-sa/GPU-ultimatum/tree/main/docs/h100/src)
each have a host `main()` that checks the result against a CPU reference, so they can be run
on an H100. They are **compile-checked for `sm_90a` with nvcc 12.6 but not run here**
(no H100 is available to this site).

## Check yourself

1. Why does the H100 need roughly 300 FLOPs of reuse per byte loaded from HBM to be
   compute-bound at FP16?

    ??? note "Answer"
        Dense FP16 tensor throughput is about 990 TFLOPS on the SXM part, and HBM3 delivers
        about 3.35 TB/s. 990e12 / 3.35e12 ≈ 295 FLOPs per byte. A kernel below that
        arithmetic intensity is limited by memory bandwidth, so tiles must be reused from
        shared memory and registers many times.

2. What does TMA do that Ampere's `cp.async` does not?

    ??? note "Answer"
        `cp.async` is per thread: each thread copies 4–16 bytes and computes its own
        address. TMA copies a whole multi-dimensional tile from one instruction issued by one
        thread, computes addresses from a tensor-map descriptor, handles out-of-bounds fill
        and swizzling, can multicast to several CTAs in a cluster, and reports completion as
        a byte count to an mbarrier.

3. What is a warpgroup, and why four warps?

    ??? note "Answer"
        Four consecutive warps (128 threads) whose first warp index is a multiple of 4. An SM
        has four sub-partitions, each with its own tensor core, and warps are assigned to
        sub-partitions by warp index mod 4. So the four warps of a warpgroup cover all four
        tensor cores, and one `wgmma` instruction can use the whole SM's tensor throughput.

4. How much shared memory can one block use on an H100, and how?

    ??? note "Answer"
        Up to 227 KB per block (228 KB per SM, with 1 KB reserved). More than 48 KB must be
        dynamic shared memory, and the kernel must opt in with
        `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`.

5. Why do registers become a tighter constraint in Hopper GEMMs even though WGMMA reads B
   from shared memory?

    ??? note "Answer"
        The accumulators still live in registers, and Hopper tiles are large (for example
        64×256 per warpgroup in FP32 is 128 registers per thread). With a 255-register
        limit per thread, accumulator size plus addresses and loop state decides the tile
        shape. That is why producer warps give up registers (`setmaxnreg`) so consumers can
        have more.

6. Why does the order in which CTAs process output tiles matter more with a 50 MB L2?

    ??? note "Answer"
        Neighbouring output tiles share rows of A and columns of B. If CTAs that run at the same
        time work on nearby tiles, those inputs are loaded from HBM once and then served from L2.
        A large L2 can hold the shared inputs of many concurrent tiles, so a good rasterization
        order (grouped or swizzled tile order) turns HBM traffic into L2 hits.

7. Name three things that work asynchronously on Hopper that were synchronous or per-thread on
   Ampere.

    ??? note "Answer"
        Tile copies (TMA instead of per-thread `cp.async`), tensor-core matrix multiplies
        (`wgmma.mma_async` instead of `mma.sync`), and completion tracking (byte-counting
        mbarriers instead of per-thread copy groups). Kernel launch can also overlap with the
        previous kernel (programmatic dependent launch).
