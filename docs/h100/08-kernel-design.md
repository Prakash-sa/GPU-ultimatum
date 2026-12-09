# 8. Kernel design: putting the primitives together

Follows lesson 8 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/8.%20Kernel%20Design.pdf).

Pages 2–7 introduced the parts: clusters, mbarriers, TMA, `cp.async.bulk`, WGMMA. This page
is about putting them together into a fast kernel, which on Hopper is mostly a
**scheduling** problem: who loads, who computes, who stores, and how they hand work to each
other without anyone waiting. The running example is a GEMM, because it uses every part;
the same structure applies to attention (FlashAttention-3) and other tensor-core kernels.

The design is decided step by step, roughly in this order:

| Question | Hopper answer | Section |
|---|---|---|
| What limits this kernel? | Roofline first | [Classify the bottleneck](#classify-the-bottleneck-first) |
| Who moves data, who computes? | Producer and consumer warpgroups | [Warp specialization](#warp-specialization) |
| How do they hand off tiles? | A ring of shared-memory stages with FULL/EMPTY barriers | [The circular buffer](#the-circular-buffer) |
| How do consumers share the tensor cores? | Cooperative or ping-pong | [Cooperative vs ping-pong](#cooperative-vs-ping-pong) |
| Can CTAs share loads? | Clusters + TMA multicast | [Clusters and multicast](#clusters-and-multicast) |
| Who gets the next tile? | A persistent tile scheduler | [Persistent kernels](#persistent-kernels-and-the-tile-scheduler) |
| How is C written without stalling? | A separate epilogue pipeline | [The epilogue](#the-epilogue-is-a-pipeline-too) |

## Classify the bottleneck first

Before choosing a structure, decide which resource the kernel will run out of. Compute the
arithmetic intensity (FLOPs per byte of HBM traffic) and compare it with the machine's
ridge point. See [Optimization strategies](../notes/09-optimization-strategies.md) and the
[roofline chapters](../notes/before-gpu/the-memory-wall/chapter-35.md).

For an H100 SXM (approximate, dense):

| Resource | Peak | Ridge point vs HBM3 (~3.35 TB/s) |
|---|---|---|
| BF16/FP16 tensor cores | ~990 TFLOP/s | ~295 FLOP/byte |
| FP8 tensor cores | ~1,980 TFLOP/s | ~590 FLOP/byte |
| FP32 (CUDA cores) | ~67 TFLOP/s | ~20 FLOP/byte |

A square BF16 GEMM of size *n* has intensity about *n*/3 FLOP/byte if each operand is read
once, so anything above *n* ≈ 1,000 is compute-bound **if** the kernel reuses tiles well.
That is the whole point of the structure below: keep the tensor cores fed so the kernel
reaches the compute roof.

- **Memory-bound kernels** (elementwise, normalization, small-batch GEMV) gain little
  from WGMMA. They need full-bandwidth loads (TMA or vectorized), enough bytes in flight,
  and fusion. Warp specialization is optional.
- **Compute-bound kernels** (large GEMM, attention) need every piece on this page.
  At ~990 TFLOP/s, a one-microsecond bubble per tile is a lot of lost work.

## Warp specialization

On Ampere, every warp in a block did the same thing: issue loads for the next tile, wait,
compute on the current one. On Hopper the work is split by **role**:

- The **producer** warpgroup (often a single elected thread in it) issues TMA loads for A
  and B tiles into shared memory. TMA does the address math and the copying, so the
  producer needs almost no registers.
- One or two **consumer** warpgroups run WGMMA on the tiles and hold the accumulators.
  A 128×256 FP32 accumulator tile split over two warpgroups is 128 registers per thread
  for the accumulators alone.

```mermaid
flowchart LR
    P["Producer warpgroup<br/>TMA loads<br/>~24–40 regs/thread"] -- "FULL[s]: tile s has landed" --> S[("Shared memory<br/>stages 0..S-1")]
    S --> C1["Consumer warpgroup 1<br/>WGMMA<br/>~232–240 regs/thread"]
    S --> C2["Consumer warpgroup 2<br/>WGMMA"]
    C1 -- "EMPTY[s]: stage s is free" --> P
    C2 -- "EMPTY[s]" --> P
```

### Register reallocation: `setmaxnreg`

Registers are allocated per thread for the whole block at launch, so by default the
producer would get as many registers as the consumers, and waste them. Hopper adds
`setmaxnreg`, which lets a warpgroup give registers back or ask for more at run time:

```cpp
// one CTA = 3 warpgroups (384 threads), launched with e.g. 168 regs/thread
int wg = threadIdx.x / 128;
if (wg == 0) {                                   // producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    producer_loop();
} else {                                         // consumers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    consumer_loop();
}
```

- The register file per SM is 64K 32-bit registers. The total after reallocation must
  still fit: 128 × 40 + 2 × 128 × 232 = 64,512 ≤ 65,536.
- The count must be a multiple of 8, between 24 and 256, and every warp in the warpgroup
  must execute the same instruction (`.sync.aligned`).
- `inc` blocks until enough registers have been released by `dec` elsewhere in the CTA.

This is the "register policy" half of warp specialization: give the bytes-moving code
the fewest registers and the math code the most.

## The circular buffer

Producer and consumers communicate through a ring of **S stages** in shared memory (S is
typically 3–7, limited by the 228 KB shared memory per SM). Each stage holds one A tile and
one B tile, plus two mbarriers ([page 3](03-async-and-barriers.md)):

| Barrier | Who arrives | Who waits | Meaning |
|---|---|---|---|
| `FULL[s]` | The TMA unit, via `complete_tx` as bytes land (the producer sets the expected byte count) | Consumers | "Stage *s* holds valid data" |
| `EMPTY[s]` | Each consumer warpgroup, after its WGMMAs that read stage *s* have finished | Producer | "Stage *s* can be overwritten" |

Each barrier flips **phase** every time it completes, so waiters track a parity bit that
flips each time they wrap around the ring.

```cpp
// Producer (one elected thread)
for (int k = 0, s = 0, phase = 0; k < k_tiles; ++k) {
    mbar_wait(&EMPTY[s], phase ^ 1);                 // wait until consumers freed stage s
    mbar_arrive_expect_tx(&FULL[s], bytes_A + bytes_B);
    tma_load_2d(&smemA[s], &tmapA, k * BK, m0, &FULL[s]);
    tma_load_2d(&smemB[s], &tmapB, k * BK, n0, &FULL[s]);
    if (++s == S) { s = 0; phase ^= 1; }
}

// Consumer warpgroup
for (int k = 0, s = 0, phase = 0; k < k_tiles; ++k) {
    mbar_wait(&FULL[s], phase);                      // data for stage s has landed
    wgmma_fence();
    wgmma_m64nNk16(acc, desc(smemA[s]), desc(smemB[s]));   // several, over BK
    wgmma_commit_group();
    wgmma_wait_group<1>();                           // keep one batch in flight
    if (k > 0) mbar_arrive(&EMPTY[prev(s)]);         // release the stage the *previous* batch read
    if (++s == S) { s = 0; phase ^= 1; }
}
```

Note the consumer releases the **previous** stage, not the current one: with
`wgmma.wait_group 1` the newest batch may still be reading stage *s*. Releasing too early is
a write-after-read race; the TMA overwrites data the tensor cores are still reading.

### Prologue, steady state, drain

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Producer
    load k0       :p0, 0, 1
    load k1       :p1, 1, 2
    load k2       :p2, 2, 3
    load k3 (waits EMPTY[0]) :p3, 4, 5
    load k4       :p4, 5, 6
    section Consumer
    mma k0        :c0, 1, 4
    mma k1        :c1, 4, 7
    mma k2        :c2, 7, 10
```

- **Prologue**: the producer fills up to S stages before the first consumer wait returns.
  Nothing is computed yet: this is pure latency, paid once per tile (or once per kernel,
  if the kernel is persistent and the producer runs ahead into the next tile).
- **Steady state**: the producer is S stages ahead; each consumer wait returns at once
  because the data is already there. Tensor cores are busy. This is where the time should go.
- **Drain**: the producer stops; consumers finish the last stages, wait for all WGMMAs
  (`wgmma.wait_group 0`), and move to the epilogue.

Enough stages means the load for stage *k*+S−1 is issued while stage *k* is computing.
The required depth is roughly (load latency) / (compute time per stage) + 1.

## Cooperative vs ping-pong

With two consumer warpgroups there are two ways to use them. CUTLASS names the kernels
`KernelTmaWarpSpecializedCooperative` and `KernelTmaWarpSpecializedPingpong`.

| | Cooperative | Ping-pong |
|---|---|---|
| Tile per CTA | One output tile, split between the 2 consumer warpgroups (e.g. 128×N, each takes 64 rows) | Two output tiles, one per consumer warpgroup |
| Mainloops | Both run at the same time on the same stage | Take turns: WG1 runs its mainloop while WG2 runs its epilogue, then swap |
| Ordering | Simple | Needs extra barriers to hand the tensor cores from one warpgroup to the other |
| Epilogue | Tensor cores idle while both do the epilogue (unless the epilogue is overlapped another way) | Hidden: one warpgroup's epilogue overlaps the other's math |
| Good for | Large tiles, long K (epilogue is a small share of time), FP32 accumulator pressure spread across 2 WGs | Smaller tiles, short K, heavy epilogues (bias, activation, FP8 scaling), where epilogue time is a big share |

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Cooperative WG1+WG2
    mainloop tile A (both) :0, 6
    epilogue A (both)      :6, 8
    mainloop tile B (both) :8, 14
    section Ping-pong WG1
    mainloop tile A :0, 6
    epilogue A      :6, 8
    mainloop tile C :12, 18
    section Ping-pong WG2
    wait            :0, 6
    mainloop tile B :6, 12
    epilogue B      :12, 14
```

Rule of thumb: if the epilogue is more than a few percent of the tile time, ping-pong wins.
Measure both: CUTLASS's profiler can run each schedule on the same problem.

## Clusters and multicast

Within a cluster ([page 2](02-clusters-and-ptx.md)), CTAs computing tiles in the same
row of C need the same A tile, and CTAs in the same column need the same B tile. Instead of
each CTA loading it from L2/HBM, one TMA load with **multicast** delivers it into the shared
memory of every CTA in a mask ([page 5](05-cp-async-bulk.md)).

- A 2×1 cluster along M with B multicast halves the B traffic from L2 for those two CTAs.
- Each receiving CTA's `FULL` barrier gets its own `complete_tx`, so each consumer still
  waits only on its local barrier.
- The `EMPTY` handshake becomes cluster-wide: a stage can only be reloaded when **every**
  CTA that received it has released it, so consumers arrive on the remote producer's
  `EMPTY` barrier through distributed shared memory.

Typical cluster shapes for GEMM are 1×1, 2×1 and 1×2. Larger clusters reduce L2 traffic
further but make the CTAs wait on each other and are harder to schedule (all CTAs of a
cluster must be resident at once, on one GPC).

## Persistent kernels and the tile scheduler

A non-persistent GEMM launches one CTA per output tile and lets the hardware schedule them.
A **persistent** kernel launches about one CTA per SM (132 on H100 SXM, or one cluster per
pair of SMs, and so on) and loops:

```cpp
for (TileInfo t = scheduler.first(blockIdx.x); t.valid; t = scheduler.next(t)) {
    if (producer) load_tiles(t);
    else          { mma(t); epilogue(t); }
}
```

What this buys:

- **No relaunch per tile.** Barriers, tensor maps and register allocation are set up once.
- **Overlap across tiles.** The producer starts loading tile *t+1* while consumers are still
  on tile *t*; the epilogue of tile *t* overlaps the mainloop of tile *t+1*.
- **Control over order.** The scheduler decides which tile each CTA gets next.

### Rasterization: tile order for L2 reuse

If CTAs walk C row by row, the 132 tiles in flight span a long thin strip: the same A rows
are shared, but each tile needs a different B column panel, and B is read from HBM again and
again. Walking in **swizzled** or grouped order (a few rows of tiles at a time, column by
column inside the group) keeps the tiles in flight close to square, so both A and B panels
stay in the 50 MB L2.

| Order | Tiles in flight (≈132) cover | A panels | B panels |
|---|---|---|---|
| Row-major | 1–2 rows of tiles | few | ~132 |
| Grouped, group height 8 | ~8 × 17 tiles | ~8 | ~17 |

CUTLASS exposes this as the raster order and swizzle size of its tile scheduler.

### When tiles do not divide into waves

If the number of tiles is not a multiple of the number of SMs, the last wave runs part
full. [Stream-K](08a-stream-k.md) is the persistent scheduler's answer: split the K loop of
some tiles across CTAs so every SM finishes at the same time.

## The epilogue is a pipeline too

After the mainloop, the accumulators sit in registers, spread across threads in the WGMMA
layout. Writing them straight to global memory from those registers gives poorly coalesced,
scattered stores. The Hopper epilogue goes:

1. **Registers → shared memory.** Apply the fused math (scale, bias, activation, convert
   FP32 → BF16/FP8), then store into a shared-memory tile. `stmatrix` helps write the
   WGMMA fragment layout efficiently, and the shared tile is swizzled to avoid bank
   conflicts.
2. **Fence.** `fence.proxy.async.shared::cta` makes the generic-proxy writes visible to
   the async proxy (TMA). Then a barrier so all threads' writes are done.
3. **Shared memory → global.** One thread issues a TMA store (`cp.async.bulk.tensor`,
   shared → global), which handles bounds and full-width writes.
4. **Wait only when the buffer is reused.** `cp.async.bulk.commit_group` /
   `wait_group.read` lets the next tile's epilogue reuse the shared buffer once the TMA has
   *read* it, without waiting for the global write to finish.

Doing the epilogue in sub-tiles (e.g. 64×32 at a time) lets the smem staging buffer be
small, so more of shared memory stays available for mainloop stages, and lets step 1 of one
sub-tile overlap step 3 of the previous one.

Epilogue fusion is where much of the end-to-end win comes from: a GEMM + bias + GELU + cast
in one kernel avoids writing and re-reading C. See [classic kernels](../kernels/01-activations.md).

## Putting it together

```mermaid
sequenceDiagram
    participant P as Producer WG (TMA)
    participant B as smem ring (S stages)
    participant C as Consumer WGs (WGMMA)
    participant E as Epilogue (smem → TMA store)
    P->>B: load A,B for k = 0..S-1 (prologue)
    loop steady state, per k
        B-->>C: FULL[s] completes
        C->>C: wgmma on stage s, commit, wait_group 1
        C-->>P: arrive EMPTY[s-1]
        P->>B: load k + S - 1 into freed stage
    end
    C->>C: wait_group 0 (drain)
    C->>E: registers → smem, fence.proxy.async
    E->>E: TMA store to global (overlaps next tile's mainloop)
    P->>B: already loading the next tile
```

A production Hopper GEMM is this diagram, plus a persistent scheduler, a cluster with
multicast, and careful choice of tile shape (e.g. 128×128×64 or 128×256×64 for BF16),
stages and schedule. The numbers to check in Nsight Compute: tensor pipe utilization close
to peak, few stalls on barrier waits in consumers, and L2 hit rate high for A and B.

## Check yourself

1. Why does a Hopper GEMM split warps into producers and consumers instead of having every
   warp both load and compute?

    ??? note "Answer"
        TMA makes loading cheap in threads and registers: one thread issues a whole tile copy.
        So loading no longer needs many warps, and the warps that compute need as many
        registers as possible for large accumulator tiles. Splitting roles lets the producer
        run ahead independently, keeps the tensor cores fed continuously, and with
        `setmaxnreg` moves registers from the producer to the consumers.

2. What do the FULL and EMPTY barriers protect against?

    ??? note "Answer"
        FULL protects against read-after-write: consumers must not read a stage before TMA
        has written all its bytes (tracked by the transaction count). EMPTY protects against
        write-after-read: the producer must not overwrite a stage that WGMMAs are still
        reading. Without EMPTY, the producer would race ahead and corrupt operands.

3. In the consumer loop, why release stage *s−1* rather than *s* after `wgmma.wait_group 1`?

    ??? note "Answer"
        `wait_group 1` guarantees all but the newest committed batch are done. The newest
        batch reads stage *s* and may still be running, so only the stage of the previous
        batch is known to be finished.

4. Check the arithmetic: can a 384-thread CTA give its producer warpgroup 40 registers and
   each of two consumer warpgroups 232?

    ??? note "Answer"
        128 × 40 + 256 × 232 = 5,120 + 59,392 = 64,512 registers, which fits in the 65,536 of
        one SM, with one CTA per SM. 40 and 232 are both multiples of 8.

5. When does ping-pong beat cooperative?

    ??? note "Answer"
        When the epilogue takes a significant share of each tile's time: short K, small
        tiles, or heavy fused epilogues. Ping-pong hides one warpgroup's epilogue behind the
        other's mainloop, so the tensor cores stay busy. For long K and large tiles, the
        epilogue is a small share, and cooperative's simpler, bigger tile is as good or
        better.

6. What does TMA multicast save, and what does it cost?

    ??? note "Answer"
        It loads a tile once from L2 and writes it into the shared memory of several CTAs in
        a cluster, cutting L2 bandwidth and traffic for operands that are shared along a row
        or column of C. The cost: the stage can only be refilled once every receiving CTA has
        released it, so CTAs in a cluster are coupled, and all of a cluster's CTAs must be
        co-scheduled on one GPC.

7. Why does the order in which a persistent kernel walks output tiles change performance?

    ??? note "Answer"
        Tiles that run at the same time share A row panels and B column panels. Row-major
        order puts ~132 tiles from one or two rows in flight, needing many different B
        panels, so B is re-read from HBM. A grouped/swizzled order keeps the in-flight tiles
        in a near-square block, so both panels stay in L2 and HBM traffic drops.

8. List the epilogue steps and the one fence it needs.

    ??? note "Answer"
        Apply fused math and convert in registers; store to a (swizzled) shared-memory tile;
        `fence.proxy.async.shared::cta` plus a barrier so the TMA (async proxy) sees the
        generic-proxy writes; issue a TMA store to global; wait on the bulk group (`.read`)
        only before reusing the shared buffer.
