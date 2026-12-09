# 3. Asynchronicity and barriers

Follows lesson 3 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/3.%20Asynchronicity%20and%20barriers.pdf).

On Hopper, starting a copy or a matrix multiply and **knowing it is safe to use the result** are
two separate steps. This page is about the second step:

- blocking vs asynchronous operations, and the **generic** and **async proxies**;
- the two hazards async copies create: read-after-write and write-after-read;
- **fences**: release, acquire and the cross-proxy fence;
- the **mbarrier** in depth: arrival count, transaction bytes, phases and parity;
- cluster barriers, `cp.async` groups, bulk groups and named barriers;
- design rules.

Example: [src/mbarrier_bulk_copy.cu](src/mbarrier_bulk_copy.cu) sums a large array with
double-buffered `cp.async.bulk` copies tracked by mbarriers. It is compile-checked for `sm_90a`
but not run here. Warp-level barriers and `__syncthreads` are covered in
[Warp primitives](../notes/13-warp-primitives.md); stream-level async work in
[Streams](../notes/04-streams.md).

## Why asynchronicity matters

| | Blocking (synchronous) | Non-blocking (asynchronous) |
|---|---|---|
| Example | `x = A[i];` then use `x` | `cp.async.bulk`, `wgmma.mma_async` |
| Who does the work | The issuing thread's own load/store path | A separate engine (TMA, tensor cores) |
| Issuing thread | Stalls when it uses the result | Continues right away |
| How you learn it finished | The value is in the register | You must **ask**: wait on a barrier or a group |
| Overlap | Only by having other warps run | Copy, math and other work run at the same time |

The price of overlap is that **completion is no longer implied by program order**. A thread
that issued a copy cannot assume the data is there on the next line, and a thread that is done
reading a buffer cannot assume the copy engine will wait before overwriting it.

## Proxies and why hazards appear

PTX describes memory accesses as going through a **proxy**: a path into memory with its own
ordering.

- **Generic proxy**: normal loads and stores from threads (`ld`, `st`, `atom`, the C++ you
  write).
- **Async proxy**: accesses made by the asynchronous engines: TMA loads and stores
  (`cp.async.bulk*`), and WGMMA reading its operands from shared memory.

Accesses within one proxy are ordered by the usual rules. Accesses in **different** proxies to
the same memory are **not ordered unless you add a proxy fence** (or use a mechanism, like an
mbarrier completion, that orders them for you).

### The two hazards

```mermaid
sequenceDiagram
    participant P as Producer (TMA)
    participant S as smem buffer
    participant C as Consumers
    P->>S: async write tile k
    Note over C: RAW hazard: reading before<br/>the write has landed
    C->>S: read tile k
    Note over P: WAR hazard: overwriting<br/>before consumers finish
    P->>S: async write tile k+2 (same buffer)
```

| Hazard | What goes wrong | Fix |
|---|---|---|
| **RAW** (read after write) | Consumers read the buffer before the async copy has finished writing it | Consumers wait on the buffer's mbarrier ("full" barrier) |
| **WAR** (write after read) | The producer starts the next copy into a buffer that consumers are still reading | Consumers signal when done ("empty" barrier, or a block barrier), and the producer waits before reissuing |

A pipeline with N buffers needs both: a full barrier per buffer, and some way to know each buffer
is empty again. That pair is the core of every Hopper mainloop ([kernel design](08-kernel-design.md)).

## Fences are visibility contracts

A fence does not "flush" anything. It states an **ordering rule**: which earlier accesses must
be visible to other threads (or other proxies) before which later ones.

| Fence / semantic | Rule |
|---|---|
| **Release** (on a store or arrive) | My earlier memory accesses become visible before anyone can observe this release. |
| **Acquire** (on a load or wait) | My later memory accesses cannot move before this acquire. If it observed a release, I see everything before that release. |
| **Release + acquire pair** | Producer writes data, then does a release. Consumer does an acquire that observes it, then reads the data and sees it. |
| **`fence.proxy.async`** | Orders this thread's generic-proxy accesses against its async-proxy accesses (variants: `.shared::cta`, `.shared::cluster`, `.global`). |
| **`fence.mbarrier_init.release.cluster`** | Makes freshly initialized mbarriers visible to the rest of the cluster and the async proxy. |
| **Scope** (`.cta`, `.cluster`, `.gpu`, `.sys`) | Which threads the ordering is promised to. Smaller scope is cheaper. |

mbarrier operations carry these semantics built in: **arrive is a release, and a successful
wait is an acquire** (at CTA scope by default, `.cluster` when asked). That is why "arrive
after writing, wait before reading" works without extra fences, **within the generic proxy**.

### When you need the cross-proxy fence

| Situation | Proxy direction | What to do |
|---|---|---|
| TMA load → threads read smem | async write, generic read | Waiting on the mbarrier that the copy completes is enough. |
| Threads write smem → TMA store reads it | generic write, async read | `fence.proxy.async.shared::cta` after writing, then a barrier, then issue the store. |
| Threads read smem → TMA load overwrites it | generic read, async write | All readers finish (barrier), then the issuing thread fences before the next copy. The example does this. |
| Threads write smem → WGMMA reads it as an operand | generic write, async read | `fence.proxy.async` before the `wgmma` (see [WGMMA part 2](07-wgmma-part-2.md)). |

## The mbarrier

An **mbarrier** is a 64-bit object in shared memory that tracks the completion of one
**phase**. Unlike `__syncthreads`, it is split into separate **arrive** and **wait** steps, can
count bytes as well as threads, and can be waited on by threads that never arrive.

### State

| Field | Meaning |
|---|---|
| Expected arrival count | Set by `init`; how many arrivals complete a phase |
| Pending arrival count | Arrivals still missing in the current phase |
| Transaction count (tx-count) | Bytes still expected (raised by `expect_tx`, lowered by `complete_tx`) |
| Phase bit | Flips each time a phase completes |

### The two-debts view

A phase completes when **two debts are both zero**:

1. **Arrival debt**: every expected thread has arrived.
2. **Transaction debt**: every expected byte has landed.

`mbarrier.arrive.expect_tx` pays one arrival and **adds** to the byte debt in one step. TMA pays
the byte debt with `complete_tx` as data arrives. When both reach zero, the phase completes: the
phase bit flips, the pending arrival count resets to the expected count, and waiters are released.

```mermaid
stateDiagram-v2
    [*] --> Phase0: init(count = 1)
    Phase0 --> Phase0: arrive.expect_tx(16 KB)<br/>arrivals 0, bytes 16384
    Phase0 --> Phase0: complete_tx(...) bytes shrink
    Phase0 --> Phase1: bytes == 0 and arrivals == 0<br/>(parity 0 completes)
    Phase1 --> Phase1: next expect_tx + copy
    Phase1 --> Phase0: completes (parity 1)
```

### Key instructions

| PTX | What it does |
|---|---|
| `mbarrier.init.shared::cta.b64 [bar], count` | Set the expected arrival count; phase 0 begins |
| `mbarrier.arrive.shared::cta.b64 state, [bar]` | One arrival (release). Returns a state token |
| `mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], bytes` | Add `bytes` to the transaction debt, then arrive |
| `mbarrier.expect_tx.shared::cta.b64 [bar], bytes` | Add to the byte debt without arriving |
| `cp.async.bulk... .mbarrier::complete_tx::bytes [..], [bar]` | Copy; the engine subtracts the bytes when they land |
| `mbarrier.try_wait.parity.shared::cta.b64 p, [bar], parity` | `p` = true once the phase with that parity has completed (may suspend briefly; loop on it) |
| `mbarrier.test_wait` | Like `try_wait` but never suspends |
| `mbarrier.inval` | Invalidate before reusing the memory for something else |

`_` (the sink operand) discards the state token. With the parity form you do not need the token.

### Parity and reuse

A buffer used over and over goes through phases 0, 1, 2, ... of the same barrier. Waiters
identify the phase by its **parity** (phase number mod 2):

```cuda
for (int k = 0; k < my_chunks; ++k) {
    int s = k % kStages;                     // which buffer / barrier
    uint32_t parity = (k / kStages) & 1;     // the k-th use of buffer s is phase k/kStages
    mbar_wait(&bar[s], parity);              // RAW: data has landed
    consume(stage[s]);
    __syncthreads();                         // WAR: everyone finished reading stage s
    if (threadIdx.x == 0 && k + kStages < my_chunks) {
        fence_proxy_async_smem();            // generic reads before async writes
        mbar_arrive_expect_tx(&bar[s], kChunkBytes);
        bulk_copy_g2s(stage[s], src(k + kStages), kChunkBytes, &bar[s]);
    }
}
```

Parity only distinguishes two phases. That is enough because a waiter can never be more than one
phase behind: the producer cannot start phase *n + 1* of a buffer until the consumers released
phase *n* (the WAR side). If you break that rule, a waiter can confuse phase *n + 2* with phase
*n* and read stale data.

### Initialization rules

```cuda
if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) mbar_init(&bar[s], 1);   // only thread 0 arrives
    fence_mbarrier_init();      // fence.mbarrier_init.release.cluster
}
__syncthreads();                // nobody touches a barrier before it is initialized
```

- One thread initializes; everyone else waits at a block (or cluster) barrier first.
- The arrival count is the number of **arrive** calls per phase, not the number of waiters. With
  TMA, one elected thread usually arrives (with `expect_tx`), so the count is 1.
- The barrier's shared memory must stay reserved while any copy may still signal it.

### Watch out

- **Expect exactly the bytes you copy.** If `expect_tx` says 16 KB but the copy moves 8 KB, the
  phase never completes and the kernel hangs. If you copy more, the count goes wrong for the
  next phase. With TMA tensor copies, out-of-bounds elements are still counted as full tile bytes.
- **Only arrive the expected number of times.** An extra arrival can complete a phase early.
- **Hangs, not errors.** A wrong count or parity is not caught; the kernel just spins.
  Add a bounded-retry debug mode while developing.
- **Spin loops cost issue slots.** `try_wait` may suspend the thread for a short, implementation-defined
  time, which is better than a tight `test_wait` loop.

## Cluster barriers, async groups and named barriers

### Cluster barrier

```text
barrier.cluster.arrive.release;   // I'm done with phase n (my writes are released)
... independent work ...
barrier.cluster.wait.acquire;     // wait until every thread in the cluster has arrived
```

`cluster.sync()` is arrive + wait. Splitting them lets a CTA do useful work between the two.
Hardware-backed and cluster-wide, this is what makes DSMEM exchanges safe
([lesson 2](02-clusters-and-ptx.md)).

### `cp.async` groups (Ampere style, still on Hopper)

```text
cp.async.cg.shared.global [smem], [gmem], 16;   // per thread, 4/8/16 bytes
cp.async.commit_group;                          // close the current group
cp.async.wait_group 1;                          // wait until at most 1 group is pending
```

Groups are **per thread**: each thread waits for its own copies, and a `__syncthreads()` is
still needed before reading data copied by others. (`cp.async.mbarrier.arrive` can tie these
copies to an mbarrier instead.)

### Bulk groups (for TMA stores)

TMA **loads** report to mbarriers. TMA **stores** (shared → global) use bulk async-groups in
the issuing thread:

```text
cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [tmap, {x, y}], [smem];
cp.async.bulk.commit_group;
cp.async.bulk.wait_group.read 0;   // source smem has been read: safe to overwrite it
cp.async.bulk.wait_group 0;        // the writes are complete
```

The `.read` form returns earlier: you usually only need to know the shared buffer can be
reused, not that the data reached HBM.

### Named barriers

A CTA has **16 hardware barriers**. Barrier 0 is what `__syncthreads()` uses. The others let a
subset of warps synchronize without stopping the rest of the block:

```text
bar.sync   1, 256;   // wait until 256 threads (8 warps) have arrived at barrier 1
bar.arrive 2, 128;   // signal barrier 2 without waiting (producer side)
```

The thread count must be a multiple of the warp size. Warp-specialized kernels use named
barriers to order, for example, two consumer warpgroups in a ping-pong schedule
([kernel design](08-kernel-design.md)).

| Mechanism | Who waits | Tracks | Typical use |
|---|---|---|---|
| `__syncthreads` / `bar.sync 0` | Whole CTA | Threads | Simple phases |
| Named barrier `bar.sync id, n` | `n` threads | Threads | Sub-groups of warps |
| mbarrier | Any thread, any time | Threads **and** bytes | TMA pipelines, producer/consumer |
| Cluster barrier | Whole cluster | Threads | DSMEM exchanges, cluster setup and teardown |
| `cp.async.wait_group` | Issuing thread | Its own copies | Ampere-style pipelines |
| `cp.async.bulk.wait_group` | Issuing thread | Its bulk stores | TMA store epilogues |

## Design rules

1. **Separate issue from completion.** Every async operation needs a named way to wait for it:
   an mbarrier phase, a group, or a WGMMA wait.
2. **One full barrier and one way to say "empty" per buffer.** The full barrier protects RAW;
   the empty signal protects WAR.
3. **Count bytes exactly.** `expect_tx` must match what the engine will deliver.
4. **Track phases with parity**, and never let the producer get more than one phase ahead of a
   slow consumer on the same buffer.
5. **Cross proxies explicitly.** Generic writes read by TMA or WGMMA need `fence.proxy.async`.
6. **Use the narrowest scope.** CTA scope unless another CTA in the cluster is involved.
7. **Initialize, fence, then synchronize** before any barrier is used.

## Check yourself

1. What are the generic and async proxies, and why does the difference matter?

    ??? note "Answer"
        The generic proxy is ordinary thread loads and stores; the async proxy is accesses by
        engines such as TMA and WGMMA operand reads. Accesses through different proxies to the
        same memory are not ordered by default, so writing shared memory with normal stores and
        then reading it with a TMA store (or WGMMA) needs `fence.proxy.async`.

2. What two conditions complete an mbarrier phase?

    ??? note "Answer"
        The pending arrival count reaches zero (all expected arrivals happened) and the
        transaction count reaches zero (all expected bytes have been reported by
        `complete_tx`).

3. Why is the barrier in the example initialized with a count of 1 when 256 threads wait on
   it?

    ??? note "Answer"
        The count is the number of arrivals per phase, not waiters. Only thread 0 arrives (with
        `arrive.expect_tx`); the copy engine pays the byte count. Any number of threads may wait
        with `try_wait.parity` without arriving.

4. A pipeline hangs forever on its first `try_wait`. Name two likely causes.

    ??? note "Answer"
        The `expect_tx` byte count does not match what the copy delivers (so the transaction
        debt never reaches zero), or the waiter uses the wrong parity (for example waiting for
        parity 1 on a fresh barrier). Others: the copy was never issued, the barrier was not
        initialized or not visible yet, or the arrival count is higher than the number of arrives.

5. Why is parity (one bit) enough to identify a phase?

    ??? note "Answer"
        Because the protocol never lets a buffer get more than one phase ahead of a waiter: the
        producer cannot refill a buffer until every consumer has released the previous phase. A
        waiter therefore only has to tell "my phase" from "the one before", and one bit does that.

6. What is the difference between `cp.async.bulk.wait_group.read 0` and
   `cp.async.bulk.wait_group 0`?

    ??? note "Answer"
        The `.read` form waits only until the source (shared memory) of the bulk stores has been
        read, so the buffer can be reused. The plain form waits until the writes themselves are
        complete.

7. When would you use a named barrier instead of `__syncthreads()`?

    ??? note "Answer"
        When only some warps need to synchronize, for example the consumer warpgroups of a
        warp-specialized kernel, while producer warps keep issuing copies. `bar.sync id, count`
        waits for `count` threads at barrier `id` without stopping the rest of the CTA.

8. Why does the example execute `fence.proxy.async.shared::cta` before reusing a buffer?

    ??? note "Answer"
        The threads read the buffer with normal (generic-proxy) loads, and the next bulk copy
        writes it through the async proxy. After the `__syncthreads()` guarantees all reads are
        done, the fence orders those generic accesses before the async write, so the copy cannot
        overwrite data that is still being read (the WAR hazard).
