# 5. cp.async.bulk: the bulk copy family

Follows lesson 5 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/5.%20cp.async.bulk.pdf).

The [tensor map](04-cutensormap.md) describes a tile. The `cp.async.bulk` instructions move
it. On Hopper they are a family: raw byte copies and tensor-aware copies, loads and stores,
copies into another block's shared memory, one-to-many multicast, prefetches and reductions.
This page covers what each form does, how you know it finished, and when to use which.

The example [src/tma_2d_load.cu](src/tma_2d_load.cu) uses the tensor form with an mbarrier.
It is compile-checked for `sm_90a` in this repo, but not run here (no H100).

## From Ampere `cp.async` to Hopper bulk copies

Ampere (`sm_80`) introduced asynchronous copies from global to shared memory that skip the
registers:

```cuda
// each thread copies 16 bytes
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gptr));
asm volatile("cp.async.commit_group;");
asm volatile("cp.async.wait_group 0;");   // wait for all of this thread's groups
__syncthreads();                           // then make them visible to the block
```

| | Ampere `cp.async` | Hopper `cp.async.bulk` |
|---|---|---|
| Size per instruction | 4, 8 or 16 bytes, per thread | any multiple of 16 bytes (raw), or a whole box (tensor) |
| Who issues | every thread | one thread |
| Hardware | the SM's load path (LSU) | the TMA unit |
| Completion | per-thread groups: `commit_group` / `wait_group` | bytes counted on an mbarrier (loads), bulk groups (stores) |
| Address generation | each thread | the TMA (tensor form) or one address (raw form) |
| Directions | global → shared only | global ↔ shared, shared → another CTA's shared |
| Extras | none | multicast, reductions, L2 prefetch, OOB fill |

Ampere `cp.async` still exists on Hopper and is still useful for small, irregular gathers
that do not fit a box. For regular tiles, the bulk forms use fewer instructions and
registers, and free the threads.

## Two forms: raw and tensor

**Raw (linear) form**: copy `size` contiguous bytes.

```ptx
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes
    [dstMem], [srcMem], size, [mbar];
```

- `size` is a multiple of 16; both addresses are 16-byte aligned.
- No descriptor: good for 1-D data, contiguous rows, small structures, KV-cache pages.

**Tensor form**: copy one box described by a tensor map.

```ptx
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
    [dstMem], [tensorMap, {x, y}], [mbar];
```

- `.1d` to `.5d`; coordinates are in elements, innermost first.
- Handles strides, edges (out-of-bounds fill) and swizzling. Good for anything shaped like
  a matrix or tensor.

## Directions and state spaces

The PTX names spell out destination first, then source:

| Instruction (shortened) | From | To | Completes on |
|---|---|---|---|
| `cp.async.bulk.shared::cluster.global` | global | shared memory of this CTA (or a cluster peer) | mbarrier, `complete_tx::bytes` |
| `cp.async.bulk.global.shared::cta` | this CTA's shared | global | bulk group |
| `cp.async.bulk.shared::cluster.shared::cta` | this CTA's shared | a peer CTA's shared memory in the cluster | the **destination's** mbarrier |
| `cp.async.bulk.tensor.Nd.shared::cluster.global` | global (via map) | shared | mbarrier |
| `cp.async.bulk.tensor.Nd.global.shared::cta` | shared | global (via map) | bulk group |

`shared::cta` is this block's shared memory. `shared::cluster` is the shared memory of any
block in the cluster ([clusters and DSMEM](02-clusters-and-ptx.md)); a plain `shared::cta`
address is also a valid `shared::cluster` address for the own block, which is why loads into
your own shared memory are written `.shared::cluster`.

## Load modes: tile and im2col

The tensor form has two modes:

- **`.tile`** (the default): copy the dense box at the given coordinates. Used for GEMM
  operands, attention tiles, stencils.
- **`.im2col`**: gather the pixels a convolution window needs, from a map built with
  `cuTensorMapEncodeIm2col`, plus extra offsets in the instruction. Used by implicit-GEMM
  convolutions.

## Completion: how the consumer knows

### Loads: transaction bytes on an mbarrier

An **mbarrier** is a 64-bit object in shared memory that completes a phase when two counts
reach zero: pending **arrivals** and pending **transaction bytes**
([asynchronicity and barriers](03-async-and-barriers.md)).

```cuda
// once
if (tid == 0) { mbarrier.init(bar, 1); fence.proxy.async.shared::cta; }
__syncthreads();

// every stage
if (tid == 0) {
    mbarrier.arrive.expect_tx(bar, TILE_BYTES);          // 1 arrival + expect N bytes
    cp.async.bulk.tensor.2d...complete_tx::bytes [tile], [map, {x, y}], [bar];
}
mbarrier.try_wait.parity(bar, phase);                    // everyone waits
// tile is ready and visible to the waiting threads
```

```mermaid
sequenceDiagram
    participant P as Producer thread
    participant B as mbarrier
    participant T as TMA
    participant C as Consumer threads
    P->>B: arrive.expect_tx(16384)
    P->>T: cp.async.bulk.tensor (tile, bar)
    C->>B: try_wait.parity(phase)
    T-->>B: complete_tx(bytes) as data lands
    B-->>C: phase flips: tile ready
```

Getting the byte count right matters. Too few and the phase completes before the data is
in; too many and it never completes (a hang). With several copies on one barrier (for
example the A and B tiles of a GEMM stage), expect the **sum**.

### Stores: bulk groups

Stores from shared to global do not signal an mbarrier. They work like Ampere's groups, but
per issuing thread:

```ptx
cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [map, {x, y}], [smem];
cp.async.bulk.commit_group;
cp.async.bulk.wait_group.read 0;   // smem has been read: safe to overwrite
cp.async.bulk.wait_group 0;        // writes are complete
```

`wait_group.read` returns as soon as the source shared memory has been read, which is
earlier than the writes being visible in global memory. Use it when all you want is to
reuse the buffer, for example in an epilogue that writes C tile after tile.

### Before a TMA store: a proxy fence

The TMA reads shared memory through the **async proxy**. If ordinary threads just wrote
the tile with normal stores (generic proxy), those writes are not guaranteed to be visible
to the TMA yet:

```cuda
tile[r][c] = acc;                                             // generic-proxy writes
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // make them visible to async proxy
__syncthreads();                                              // all threads' writes done
if (tid == 0) { /* cp.async.bulk.tensor ... global.shared::cta ... */ }
```

Forgetting this fence gives rare, timing-dependent wrong output, the worst kind of bug.

## Cache policy and prefetch

- **`.L2::cache_hint`** adds a 64-bit cache policy to a bulk copy. The policy is made with
  `createpolicy`, for example `createpolicy.fractional.L2::evict_first.b64` for data read
  once (streamed activations) or `evict_last` for data reused by many blocks (weights).
- **`cp.async.bulk.prefetch.L2.global [addr], size`** and
  **`cp.async.bulk.prefetch.tensor.Nd.L2.global [map, {coords}]`** pull data into L2 without
  writing shared memory. Useful to start the next tile's fetch early, or to warm L2 for
  another block.
- The tensor map's `l2Promotion` sets the L2 fetch granularity for all copies through it.

## Multicast: one read, several destinations

In a cluster, blocks that work on the same row of C need the same A tile. Instead of each
fetching it from L2:

```ptx
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster
    [dstMem], [map, {x, y}], [mbar], ctaMask;
```

- `ctaMask` is a 16-bit mask of target blocks in the cluster.
- The data lands at the **same shared-memory offset** in every target block, and each
  target's mbarrier at the **same offset** receives the bytes.
- One L2 read feeds 2–4 blocks, cutting L2 bandwidth for operand loads by that factor.

Typical use in a 2 × 1 cluster GEMM: the two blocks share A; each issues half of the
A tile with multicast to both, and loads its own B tile alone.

```mermaid
flowchart LR
    L2["L2 / HBM<br/>A tile read once"] --> T["TMA (issuing block)"]
    T -->|multicast| S0["Block 0 smem<br/>same offset"]
    T -->|multicast| S1["Block 1 smem<br/>same offset"]
```

Each receiving block must have set `expect_tx` on its own barrier for the bytes it will
receive, and must not reuse the buffer until every block in the mask has consumed it. That
cross-block "buffer empty" signal is the hard part of multicast pipelines
([kernel design](08-kernel-design.md)).

## TMA stores and reductions

The TMA can also combine data into global memory:

```ptx
cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [map, {x, y}], [smem];
cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [dst], [src], size;
```

- Operations: `.add`, `.min`, `.max`, `.inc`, `.dec`, `.and`, `.or`, `.xor`. Which types
  are allowed depends on the operation (for example `.add` on 32/64-bit integers and
  floating point, `.and`/`.or` on bit types).
- Each element is combined atomically with what is in global memory.
- Use cases: split-K and Stream-K partial sums ([Stream-K](08a-stream-k.md)), gradient
  accumulation, histogram-like updates of whole tiles.

## Practical guidance

| Situation | Use |
|---|---|
| Regular 2-D+ tiles (GEMM, attention, stencil) | tensor form, `.tile`, with swizzle for tensor-core operands |
| Contiguous 1-D chunk, ≥ 16 bytes, aligned | raw `cp.async.bulk` |
| Small or scattered pieces (gathers, < 16 B) | Ampere `cp.async`, or plain loads |
| Same tile needed by several blocks of a cluster | tensor form with `.multicast::cluster` |
| Writing an output tile | TMA store, `bulk_group`, after `fence.proxy.async.shared::cta` |
| Partial results summed across blocks | `cp.reduce.async.bulk` with `.add` |
| Data read once / reused by many | `.L2::cache_hint` with `evict_first` / `evict_last` |
| Start a fetch before shared memory is free | `cp.async.bulk.prefetch...L2` |
| Convolution from NHWC | tensor form, `.im2col` |

Rules that prevent most bugs:

1. One thread issues; everyone waits on the barrier.
2. `expect_tx` equals the total bytes of all copies signalled on that barrier.
3. Track the barrier phase (it alternates 0, 1, 0, ...) when a barrier is reused.
4. Fence the async proxy between thread writes and a TMA store of the same shared memory.
5. Do not overwrite a buffer until every consumer, in every multicast target, is done.

## Check yourself

1. Compare Ampere `cp.async` and Hopper `cp.async.bulk` in who issues, size and completion.

    ??? note "Answer"
        `cp.async`: every thread copies 4–16 bytes, completion via per-thread
        `commit_group`/`wait_group`. `cp.async.bulk`: one thread copies a whole buffer or
        box through the TMA; loads complete by counting bytes on an mbarrier, stores by
        bulk groups.

2. When would you choose the raw form over the tensor form?

    ??? note "Answer"
        For contiguous 1-D data (a row, a page of a KV cache, a small struct array) where a
        descriptor adds nothing. It needs 16-byte alignment and a size multiple of 16.
        Anything with strides, edges or swizzle is easier with the tensor form.

3. A GEMM stage loads an A tile of 16 KB and a B tile of 8 KB on the same barrier. What do
   you pass to `expect_tx`? What if you pass 16 KB?

    ??? note "Answer"
        24,576 bytes (the sum). With 16 KB the phase can complete when only part of the
        data has arrived (whichever bytes land first), so consumers may read a partly
        written B tile.

4. What is the difference between `cp.async.bulk.wait_group 0` and `wait_group.read 0`?

    ??? note "Answer"
        `.read` waits only until the source shared memory has been read, so the buffer can
        be reused. Without `.read` it waits until the writes to global memory are complete.

5. Why is `fence.proxy.async.shared::cta` needed before a TMA store?

    ??? note "Answer"
        Threads wrote the tile with generic-proxy stores; the TMA reads through the async
        proxy. Without the fence, the TMA may not see all those writes and stores stale data.

6. How does multicast reduce memory traffic, and what makes it harder to use?

    ??? note "Answer"
        One L2/HBM read is delivered to the shared memory of several blocks in the cluster,
        at the same offset, signalling each block's barrier. The hard part is buffer reuse:
        a block cannot overwrite the shared slot until every target block has consumed
        it, which needs cross-block "empty" signalling.

7. Where are TMA reductions useful?

    ??? note "Answer"
        When several blocks produce partial results for the same output tile: split-K and
        Stream-K GEMM fix-up, gradient accumulation. `cp.reduce.async.bulk ... .add` adds a
        whole tile into global memory atomically, without a separate reduction kernel.

8. What does the `.L2::cache_hint` operand do?

    ??? note "Answer"
        It attaches an L2 eviction policy (built with `createpolicy`) to the copy, for
        example evict-first for streaming data read once, evict-last for weights reused by
        many blocks, so useful data stays in L2 longer.
