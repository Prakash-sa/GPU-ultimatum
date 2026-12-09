# 8b. Kernel launch on Hopper

Follows lesson 8.2 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/8.2%20Kernel%20Launch.pdf).

On Hopper a kernel can be so fast that the **gap between kernels** becomes a real share of
run time. A fused GEMM on a small decode-time batch may run for 10–20 µs; a few microseconds
of launch and drain between it and the next kernel is then a 10–30% tax. This page covers
the launch API that carries Hopper's extra options (clusters, scheduling policy,
programmatic dependent launch), and the three ways to shrink the gaps: PDL, persistent
kernels and CUDA Graphs.

## What a launch costs

See [the anatomy of a kernel launch](../notes/before-gpu/scale-and-performance/chapter-27.md)
for the full path. In short:

| Stage | Where | Rough cost |
|---|---|---|
| Launch call: validate args, build the launch descriptor, write to the push buffer | CPU, driver | a few µs per launch |
| Front end fetches the command, waits on stream order | GPU | ~1 µs scale |
| Block scheduler distributes CTAs to SMs; CTAs set up (registers, shared memory, barrier init, tensor maps prefetch) | GPU | grows with prologue work |
| Tail: the last CTAs finish, memory is flushed, the stream marks the kernel done | GPU | the slowest CTA decides |

Numbers vary with driver, CPU and kernel; measure with Nsight Systems
([profiling](../notes/06-profiling.md)). Two different gaps matter:

- **CPU-bound gaps**: the CPU cannot issue launches as fast as the GPU finishes them
  (many tiny kernels from Python). Fix: CUDA Graphs, or fewer, larger kernels.
- **GPU-side gaps**: even with launches queued ahead, kernel *N+1* cannot start until
  kernel *N* has fully drained. Its prologue (barrier init, loading weights, tensor-map
  prefetch) then runs while the SMs do nothing useful. Fix: PDL or persistent kernels.

## `cudaLaunchKernelEx` and launch attributes

The `<<<grid, block, smem, stream>>>` syntax cannot express most Hopper options. CUDA 12 adds
`cudaLaunchKernelEx`, which takes a config struct and a list of attributes:

```cpp
cudaLaunchAttribute attrs[2];
attrs[0].id = cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim.x = 2;  attrs[0].val.clusterDim.y = 1;  attrs[0].val.clusterDim.z = 1;
attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[1].val.programmaticStreamSerializationAllowed = 1;

cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(132);  cfg.blockDim = dim3(384);
cfg.dynamicSmemBytes = smem_bytes;  cfg.stream = stream;
cfg.attrs = attrs;  cfg.numAttrs = 2;
cudaLaunchKernelEx(&cfg, gemm_kernel, args...);
```

Attributes worth knowing on Hopper:

| Attribute | What it does |
|---|---|
| `cudaLaunchAttributeClusterDimension` | Cluster shape chosen at launch time (instead of `__cluster_dims__` at compile time). Grid must be a multiple of it |
| `cudaLaunchAttributeClusterSchedulingPolicyPreference` | Hint for placing clusters: spread across GPCs, or load-balance |
| `cudaLaunchAttributeProgrammaticStreamSerialization` | Allow this kernel to start before the previous kernel in the stream finishes (PDL, below) |
| `cudaLaunchAttributeProgrammaticEvent` | Same idea, but the trigger records an event that another stream can wait on |
| `cudaLaunchAttributePriority` | Per-launch stream priority |
| `cudaLaunchAttributeAccessPolicyWindow` | L2 persistence window for a buffer |
| `cudaLaunchAttributeCooperative` | Cooperative launch (all CTAs co-resident, grid-wide sync) |

Cluster sizes up to 8 CTAs are portable. H100 supports 16 if the kernel opts in with
`cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)`.
Kernels using large dynamic shared memory must also raise
`cudaFuncAttributeMaxDynamicSharedMemorySize` (up to 227 KB per block on H100).

## Programmatic Dependent Launch (PDL)

Normally, stream order means kernel B does not start until kernel A has completely
finished. PDL (sm_90+) splits that dependency in two:

- **Launch dependency**: B's CTAs may be *launched* early, once every CTA of A has
  either called the **trigger** or exited.
- **Data dependency**: inside B, a **wait** call blocks until A has *completed* and its
  memory writes are visible.

Everything B does before the wait overlaps with A's tail.

| Role | CUDA C++ (device) | PTX | SASS seen in this repo's example |
|---|---|---|---|
| Primary (A) signals "dependents may launch" | `cudaTriggerProgrammaticLaunchCompletion()` | `griddepcontrol.launch_dependents` | `PREEXIT` |
| Secondary (B) waits for A's results | `cudaGridDependencySynchronize()` | `griddepcontrol.wait` | `ACQBULK` |
| Host: B is launched with | `cudaLaunchAttributeProgrammaticStreamSerialization = 1` | | |

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Without PDL
    A main work        :a1, 0, 8
    A tail (last CTAs) :a2, 8, 10
    B prologue         :b1, 10, 12
    B main work        :b2, 12, 20
    section With PDL
    A main work        :c1, 0, 8
    A tail (last CTAs) :c2, 8, 10
    B prologue (overlaps A tail) :d1, 8, 10
    B waits then main work       :d2, 10, 18
```

Typical use:

```cpp
__global__ void layer_A(...) {
    ... compute and store outputs ...
    cudaTriggerProgrammaticLaunchCompletion();   // after the last stores this CTA makes
}

__global__ void layer_B(const float* a_out, ...) {
    init_mbarriers(); prefetch_tensormaps(); load_weights_to_smem();   // does not read a_out
    cudaGridDependencySynchronize();             // now a_out is complete and visible
    ... read a_out ...
}
```

Rules and caveats:

- The wait covers A's **completion**, not only the trigger: B can read anything A wrote.
  The trigger only controls *when B may be launched*. Triggering after A's last stores is
  still the safe habit, so the design stays correct if you later rely on finer-grained
  overlap.
- If A never calls the trigger, it fires implicitly when each CTA exits; B then launches
  when A's CTAs are all done, with less overlap.
- B's early CTAs take SM resources (registers, shared memory) while they wait. Triggering
  too early can steal space from A's remaining CTAs and slow A down. Trigger when A's
  last wave is running, e.g. at the end of each CTA's work.
- If B does not call the wait and reads A's output, that is a race.
- PDL works inside CUDA Graphs as programmatic dependency edges (recent CUDA 12 releases;
  stream capture records them).
- On GPUs before sm_90 the attribute has no effect: launches stay fully serialized.

The example [`src/pdl_launch.cu`](src/pdl_launch.cu) launches a producer with a trigger and a
consumer with an independent prologue and the wait, and checks the result on the host. It
is compile-checked for `sm_90a` (the SASS contains `PREEXIT` and `ACQBULK`), not run here.

```bash
nvcc -std=c++17 -O3 -arch=sm_90a docs/h100/src/pdl_launch.cu -o pdl && ./pdl
```

## Persistent kernels vs many launches

A persistent kernel ([page 8](08-kernel-design.md#persistent-kernels-and-the-tile-scheduler))
launches about one CTA per SM and loops over work. It removes per-tile launch and setup
cost and lets the next tile's loads overlap the previous tile's epilogue.

| | Many launches | Persistent kernel | Many launches + PDL |
|---|---|---|---|
| Launch cost | Per kernel | Once | Per kernel, overlapped |
| Overlap between units of work | None (stream order) | Full: same CTA, same pipeline | Prologue only |
| Load balancing | Hardware block scheduler | Your tile scheduler (e.g. Stream-K) | Hardware |
| Fits | Different kernels in a sequence | Many tiles of one kernel | Chains of different kernels (layers) |
| Pitfalls | Gaps | Must size grid to the GPU; shares the GPU badly with other kernels | Resource contention if triggered early |

They combine: a persistent GEMM for each layer, chained with PDL, inside a CUDA Graph.

## CUDA Graphs

A graph records a whole sequence of launches and copies once and replays it with one call,
removing CPU launch overhead per kernel. See [streams](../notes/04-streams.md) and the
practice problem [S4. CUDA Graph replay](../leetgpu/s4-cuda-graph.md). On Hopper:

- Kernel nodes keep their launch attributes, including cluster dimension.
- PDL relationships can be captured, so graphs do not lose the prologue overlap.
- Graph replay fixes the CPU-side gap; it does not by itself remove the GPU-side drain
  between kernels. That is PDL's job.

## Occupancy with clusters

With clusters, the question "how many CTAs fit per SM" becomes "how many clusters fit on
the GPU at once". A cluster must be placed entirely within one GPC, so the answer depends on
cluster size, shared memory and registers per CTA, and how many SMs each GPC has available.

```cpp
cudaLaunchConfig_t cfg = {};       // grid, block, smem and the cluster-dimension attribute set
int max_clusters = 0;
cudaOccupancyMaxActiveClusters(&max_clusters, gemm_kernel, &cfg);
int max_size = 0;
cudaOccupancyMaxPotentialClusterSize(&max_size, gemm_kernel, &cfg);
```

- A persistent kernel should size its grid from `cudaOccupancyMaxActiveClusters`, not
  from the SM count alone: with 2-CTA clusters, not every one of the 132 SMs may be
  usable if a GPC has an odd number of available SMs.
- Larger clusters can leave SMs unused for the same reason; check the number before
  choosing a cluster shape.

## Launch bounds and register limits

Register count per thread decides occupancy and whether `setmaxnreg` budgets add up
([page 8](08-kernel-design.md#register-reallocation-setmaxnreg)). Ways to pin it:

| Tool | Scope | Example |
|---|---|---|
| `__launch_bounds__(maxThreads, minBlocksPerSM, maxBlocksPerCluster)` | per kernel | `__launch_bounds__(384, 1)` tells the compiler the block size so it can budget registers |
| `__maxnreg__(N)` | per kernel (CUDA 12.4+) | Cap registers per thread directly |
| `-maxrregcount=N` | whole compilation unit | Blunt; avoid for mixed kernels |
| `__cluster_dims__(x, y, z)` | per kernel | Compile-time cluster shape |
| `setmaxnreg.inc/dec` | per warpgroup, at run time | Producer gives registers to consumers |

Check the result with `-Xptxas -v` (registers, spills) or the Nsight Compute launch
statistics section. A warp-specialized kernel is usually compiled with a block size of
384 and `minBlocksPerSM = 1`, giving 65,536 / 384 ≈ 170 registers per thread at launch,
rounded down to the allocation granularity, which `setmaxnreg` then redistributes.

## Check yourself

1. Why does launch overhead matter more on Hopper than on older GPUs?

    ??? note "Answer"
        Kernels finish faster (higher tensor-core and memory throughput), so the fixed costs
        between kernels (CPU launch path, drain of the previous kernel, the next kernel's
        prologue) are a larger share of total time, especially for small-batch inference.

2. What exactly does `cudaGridDependencySynchronize()` wait for?

    ??? note "Answer"
        Completion of the primary grid(s) it depends on, with their memory operations
        visible. It does not return just because the primary called the trigger; the trigger
        only allows the secondary to be launched early.

3. A kernel triggers PDL at its very first instruction. What can go wrong?

    ??? note "Answer"
        Correctness is still guaranteed by the wait in the secondary, but the secondary's CTAs
        can launch while the primary still has many CTAs to run. They occupy registers and
        shared memory while waiting, so the primary's remaining CTAs get fewer slots and run
        slower. Trigger near the end of each CTA's work.

4. Which launch attributes would a persistent, clustered GEMM chained to the next layer use?

    ??? note "Answer"
        `cudaLaunchAttributeClusterDimension` for the cluster shape (unless set with
        `__cluster_dims__`), `cudaLaunchAttributeProgrammaticStreamSerialization` so it can
        overlap the previous kernel, and possibly a cluster scheduling policy preference. The
        grid is sized with `cudaOccupancyMaxActiveClusters`.

5. What does a CUDA Graph fix, and what does it not fix?

    ??? note "Answer"
        It removes per-launch CPU overhead by replaying a recorded sequence with one call. It
        does not remove the GPU-side serialization between dependent kernels (drain then
        prologue); that needs PDL or merging work into a persistent kernel.

6. Why might a persistent kernel with 2-CTA clusters not be able to use all 132 SMs?

    ??? note "Answer"
        A cluster must fit inside one GPC. If a GPC has an odd number of usable SMs, one SM
        in it cannot host half of a 2-CTA cluster. `cudaOccupancyMaxActiveClusters` gives the
        real number of clusters that can be resident.

7. How do `__launch_bounds__` and `setmaxnreg` work together?

    ??? note "Answer"
        `__launch_bounds__(384, 1)` lets the compiler assume 384 threads and one block per SM,
        which fixes the launch-time register budget per thread. At run time, `setmaxnreg.dec`
        in the producer warpgroup and `setmaxnreg.inc` in the consumers redistribute that
        fixed pool, as long as the total stays within the SM's 64K registers.
