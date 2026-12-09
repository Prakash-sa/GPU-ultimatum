# 8a. Stream-K

Follows lesson 8.1 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/8.1%20Stream-K.pdf).

Stream-K (Osama, Merrill, Cecka, Garland and Owens, PPoPP 2023) is a way to split GEMM work
across SMs so that **every SM finishes at the same time**, whatever the matrix shape. It is
one of the tile schedulers a persistent Hopper kernel can use
([page 8](08-kernel-design.md#persistent-kernels-and-the-tile-scheduler)); CUTLASS ships it
as `StreamKScheduler`.

## The problem: the last wave

A data-parallel GEMM gives each CTA one output tile. With one CTA per SM, tiles run in
**waves** of 132 (H100 SXM). If the tile count is not a multiple of 132, the last wave is
partly empty. See also [wave quantization](../notes/before-gpu/gemm-and-the-synthesis/chapter-49.md).

Example: M = N = 1536, 128×128 tiles → 12 × 12 = **144 tiles**.

- Wave 1: 132 tiles, all SMs busy.
- Wave 2: 12 tiles, 120 SMs idle. The second wave is 12/132 ≈ **9% full**.
- Total time: 2 tile-times for 1.09 tile-times of work: **~55% utilization**.

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section SM 0..11
    tile (wave 1) :0, 64
    tile (wave 2) :64, 128
    section SM 12..131
    tile (wave 1) :0, 64
    idle          :crit, 64, 128
```

Changing tile size moves the problem around rather than removing it: smaller tiles give
more waves (so the partial one matters less) but lower data reuse and tensor-core
efficiency per tile.

## Four ways to split the work

Think of the GEMM as a grid of **iterations**: one per (output tile, k-tile) pair. A
128×128 tile with K = 4096 and BK = 64 has 64 iterations. The question is how to deal
them out to SMs.

| Schedule | Unit of work | Partial tiles | Balanced? |
|---|---|---|---|
| **Data-parallel** | 1 whole tile (all its k-iterations) | none | only if tiles is a multiple of SMs |
| **Split-K (s)** | 1/s of a tile's k-iterations | every tile | better, but s is fixed per problem; still waves |
| **Stream-K** | an equal, contiguous run of iterations, crossing tile boundaries | at most one per CTA boundary | yes, to within one iteration |
| **Hybrid DP + SK** | whole tiles for full waves, Stream-K for the rest | only in the SK part | yes |

### Stream-K: equal shares of the iteration space

Launch exactly as many persistent CTAs as SMs (*g*). Flatten the iteration space tile by
tile and k inside each tile, then give CTA *c* the range

```text
[ c * total / g , (c + 1) * total / g )      total = tiles * iters_per_tile
```

That range usually starts in the middle of one tile and ends in the middle of another.

```text
iterations:  | tile 0 ............ | tile 1 ............ | tile 2 ............ |
CTA 0:       |=========== |
CTA 1:                    |=============== |
CTA 2:                                     |================|
                         ^ tile 0 split     ^ tile 1 split
```

Each CTA does the same number of MAC iterations (±1), so they all finish together. For the
144-tile example on 132 SMs, each CTA does ⌈144 × 64 / 132⌉ = 70 iterations instead of the
data-parallel 128: **~1.8× faster** in this idealized count.

### Partial tiles and fixup

When a tile's k-range is split between CTAs, each computes a **partial** accumulator for
the same output tile. They must be summed:

1. One contributor per tile is the **owner**. A common choice, used by the model below, is
   the CTA that computes the tile's **last** k-iteration (its piece ends at k = K).
2. Every other contributor writes its partial accumulator tile to a global **workspace**
   and then sets a per-tile flag (with a release fence so the data is visible first).
3. The owner waits for the flags, reads the partials from the workspace, adds them into its
   registers, and runs the normal epilogue once. Only the owner writes C.

Note the timing in the layout above: CTA 1's range *starts* with the end of tile 0, so it
finishes its owner piece early, while CTA 0 computes its piece of tile 0 at the *end* of its
range. The owner can therefore wait. Implementations reduce this with the order in which a
CTA walks its range and by keeping split tiles few (see the hybrid below).

Costs of fixup:

- Workspace memory: up to one FP32 tile per CTA (128 × 128 × 4 B = 64 KB each).
- Extra traffic: partials are written to and read from global memory (mostly L2).
- A wait: the owner can stall if a contributor is late.

### Hybrid: Stream-K only where needed

Pure Stream-K spreads partial tiles over the whole problem. The paper's practical variant
keeps most tiles whole:

- If tiles = *w* × SMs + *r* with *r* > 0 and *w* ≥ 1, run *w* − 1 full waves
  **data-parallel**, and run the last **SMs + *r*** tiles with Stream-K. Each SK CTA then does
  between one and two tiles' worth of work ("two-tile" Stream-K), which keeps its pieces long.
- If *r* = 0, it is pure data-parallel; no fixup at all.
- If *w* = 0 (fewer tiles than SMs), it is pure Stream-K.

## A model you can run

[`src/stream_k.py`](src/stream_k.py) builds all four schedules as lists of
`(tile, k_begin, k_end)` per SM, checks that every iteration is covered exactly once, and
**executes** each schedule on small integer matrices: partials go to a workspace, the
piece ending at the last k-iteration reduces them, and the result is compared with a
plain matmul. Tested by `tests/h100/test_stream_k.py`.

```bash
python docs/h100/src/stream_k.py
python -m unittest discover -s tests/h100 -v
```

Output for 132 SMs, 128×128 tiles, BK = 64 (time in iterations; fixup not timed):

| Shape (M × N × K) | Tiles / waves | Data-parallel | Split-K(2) | Stream-K | Hybrid |
|---|---|---|---|---|---|
| 1536 × 1536 × 4096 | 144 / 1.09 | 128 (54.5%) | 96 (72.7%) | 70 (99.7%) | 70 (99.7%) |
| 4096 × 4096 × 4096 | 1024 / 7.76 | 512 (97.0%) | 512 (97.0%) | 497 (99.9%) | 497 (99.9%) |
| 1024 × 1024 × 16384 | 64 / 0.48 | 256 (48.5%) | 128 (97.0%) | 125 (99.3%) | = Stream-K |
| 2048 × 8448 × 1024 | 1056 / 8.00 | 128 (100%) | 128 (100%) | 128 (100%) | = DP |

What it shows:

- The gain is large when the tile count is **just above a multiple** of the SM count, or
  **below** one wave (first and third rows).
- With many waves, the last partial wave is a small share of the time, so Stream-K gains a
  few percent (second row).
- When tiles divide evenly, all schedules tie, and anything except data-parallel only adds
  fixup cost (last row). Split-K(2) would still create 1056 partial tiles for nothing.

The model ignores fixup cost, per-tile setup, and memory effects, so real gains are smaller
than these counts; treat them as upper bounds.

## When Stream-K helps, and when it does not

**Helps:**

- Tile counts that leave a mostly empty last wave (shapes from real models are rarely
  nice multiples of 132).
- Few tiles and large K (skinny or small-output GEMMs, e.g. some backward passes,
  small-batch inference with large hidden size): data-parallel would leave most SMs idle.
- One kernel for many shapes: it removes the need to tune split-K factors per shape.

**Does not help, or hurts:**

- Tile count is an exact multiple of the SM count: fixup is pure overhead.
- Very short K: each CTA's range covers many tiles, but the per-tile prologue/epilogue
  dominates and splitting tiles adds traffic without much balance gain.
- When **bitwise determinism** is required: the sum of partials is in FP32 and floating
  point addition is not associative. A fixed reduction order (the owner adds partials in a
  fixed CTA order) makes results reproducible run to run on the same GPU, but they can still
  differ from a data-parallel result, and from a run with a different SM count (another GPU
  model, or MIG).
- When memory is tight: the workspace scales with the number of CTAs.

## Check yourself

1. 132 SMs, 144 output tiles, each 64 iterations. Compute the data-parallel and Stream-K
   times in iterations.

    ??? note "Answer"
        Data-parallel: 2 waves × 64 = 128. Stream-K: ⌈144 × 64 / 132⌉ = ⌈69.8⌉ = 70.
        Utilization goes from 9216 / (128 × 132) ≈ 54.5% to ≈ 99.7%.

2. How is Stream-K different from split-K?

    ??? note "Answer"
        Split-K cuts every tile into the same number of k-chunks and still runs them as
        independent CTAs in waves, so it can still leave a partial last wave and it creates a
        partial for every tile. Stream-K uses one persistent CTA per SM and gives each an equal
        contiguous run of the flattened iteration space, so the load is balanced to within one
        iteration and only tiles that straddle CTA boundaries need fixup.

3. Who performs the fixup of a split tile, and what can make it slow?

    ??? note "Answer"
        One contributor is the owner, commonly the CTA that computes the tile's last
        k-iteration. The others write FP32 partials to a workspace and set a flag; the owner
        waits on the flags, adds the partials and runs the epilogue alone. It is slow when the
        owner has to wait for a contributor that computes its piece late in its own range, and
        because the partials cost extra global (mostly L2) traffic.

4. What does the hybrid schedule do with 1024 tiles on 132 SMs?

    ??? note "Answer"
        1024 = 7 × 132 + 100. It runs 6 full waves (792 tiles) data-parallel and the last
        132 + 100 = 232 tiles with Stream-K, so each SK CTA does between one and two tiles of
        work and only the SK part has partial tiles.

5. A GEMM has 1056 tiles on an H100 SXM. Would you use Stream-K?

    ??? note "Answer"
        No. 1056 = 8 × 132 exactly, so data-parallel already has no idle SMs; Stream-K or
        split-K only adds workspace traffic and fixup waits. A hybrid scheduler falls back to
        data-parallel here.

6. Why can Stream-K results differ bitwise from a data-parallel GEMM?

    ??? note "Answer"
        The tile's dot products are summed in a different grouping: partial sums from each
        CTA's k-range are added together at the end. FP32 addition is not associative, so
        rounding differs. A fixed fixup order makes it reproducible for a given SM count, but
        not equal to other schedules or SM counts.

7. What memory does Stream-K need beyond a normal GEMM?

    ??? note "Answer"
        A global workspace for partial accumulator tiles (up to one FP32 tile per CTA, e.g.
        64 KB for 128×128) and per-tile flags or counters for synchronization between
        contributors and the owner.
