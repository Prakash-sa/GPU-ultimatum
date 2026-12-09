# 7. WGMMA part 2: the async lifecycle, FP8 and sparsity

Follows lesson 7 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/7.%20Wgmma%20part%202.pdf).

[Part 1](06-wgmma-part-1.md) covered what one `wgmma.mma_async` computes and where its
operands live. This page covers what happens around it:

- the three control instructions, `wgmma.fence`, `wgmma.commit_group` and
  `wgmma.wait_group`, and the rules they enforce;
- keeping several batches of MMAs in flight, and when to release a shared-memory stage;
- draining before the epilogue;
- FP8: operand rules, and why FP8 accumulation needs periodic promotion to FP32;
- structured-sparse wgmma and its metadata.

## Why a lifecycle at all

`wgmma.mma_async` returns as soon as it is issued. While it runs, the hardware is still
reading the A/B tiles in shared memory and still writing the accumulator registers. So two
kinds of hazard appear that `mma.sync` never had:

| Hazard | Example | What prevents it |
|---|---|---|
| Reading D too early | the epilogue reads accumulators before the MMA wrote them | `wgmma.wait_group` |
| Overwriting an input too early | TMA loads the next tile into a stage the tensor core is still reading | `wait_group`, then release the stage |
| Registers changed behind wgmma's back | the code zeroes or rescales accumulators, then issues a wgmma | `wgmma.fence` |

## The three instructions

```text
wgmma.fence.sync.aligned;              // order register accesses before the next wgmma
wgmma.mma_async.sync.aligned.... ;     // issue (any number)
wgmma.commit_group.sync.aligned;       // close the batch issued since the last commit
wgmma.wait_group.sync.aligned N;       // wait until at most N batches are still pending
```

All are executed by the whole warpgroup (`.sync.aligned`).

### `wgmma.fence`

Required:

- before the **first** `wgmma.mma_async` of a kernel or phase;
- whenever the accumulator registers, or the A fragment registers (register-sourced A),
  were **written by other instructions** since the last wgmma: zeroing, a rescale, loading
  a new A fragment.

Not required between consecutive wgmmas that accumulate into the same registers: the
hardware orders those itself.

It is a register-ordering fence. It does **not** make shared-memory writes visible to the
tensor cores. That is the job of the async-proxy fence (`fence.proxy.async`) for
ordinary stores, or of the mbarrier for TMA loads
([Asynchronicity and barriers](03-async-and-barriers.md)).

### `wgmma.commit_group`

Packs every wgmma issued since the previous commit into one **wgmma-group**. Groups are
what you wait on, so a group usually holds all the MMAs of one K-block (for a 64-wide
K-block in bf16: four `k16` wgmmas).

### `wgmma.wait_group N`

Blocks until **at most N** of this warpgroup's committed groups are still pending. Groups
complete in order, so `wait_group 1` means "everything except the newest group is done".

Until a group completes, its wgmmas may still be:

- writing their accumulator registers: do not read or write them;
- reading their A registers (if register-sourced): do not modify them;
- reading their shared-memory tiles: do not overwrite them.

## Track batches, not single MMAs

The point of being asynchronous is to keep the tensor cores busy while the next tiles
arrive. A mainloop therefore keeps one group in flight and waits only for the one before it:

```c
// stages: circular buffer of A/B tiles in shared memory, filled by TMA (a producer)
for (int kb = 0; kb < num_k_blocks; ++kb) {
    int s = kb % STAGES;
    wait_full(s);                       // mbarrier: TMA has landed tile kb in stage s

    wgmma_fence();                      // only strictly needed on the first iteration
    for (int k = 0; k < BK / 16; ++k)   // e.g. 4 wgmmas for BK = 64
        wgmma(acc, desc_a(s, k), desc_b(s, k), /*scale_d=*/kb > 0 || k > 0);
    wgmma_commit();

    wgmma_wait<1>();                    // group kb-1 is done ...
    if (kb > 0) release((kb - 1) % STAGES);   // ... so its stage may be refilled
}
wgmma_wait<0>();                        // drain before the epilogue
```

```mermaid
sequenceDiagram
    participant P as Producer (TMA)
    participant C as Consumer warpgroup
    participant T as Tensor cores
    P->>C: stage 0 full
    C->>T: issue group 0, commit
    P->>C: stage 1 full
    C->>T: issue group 1, commit
    C->>C: wait_group 1 (group 0 done)
    C->>P: release stage 0
    P->>C: stage 2 full (into freed slot)
    C->>T: issue group 2, commit
    C->>C: wait_group 1 (group 1 done)
    C->>P: release stage 1
```

Why `wait_group 1` and not `0`: with 0, the warpgroup would stall after every K-block until
the tensor cores went idle, and the next block's MMAs would start from an empty pipe. With 1,
the next group is issued before the previous one is waited on, so the tensor cores always
have work queued.

The order matters: **release a stage only after the `wait_group` that covers the group
reading it.** Releasing right after `commit` lets the TMA overwrite a tile the tensor core
has not finished reading. That gives wrong results that come and go with timing.

## Drain only when the next phase needs it

`wait_group 0` empties the pipe, so call it only when you must touch every accumulator:

- before the **epilogue** (convert, scale, store);
- before **rescaling** accumulators in the middle of the loop, as in FlashAttention's online
  softmax, then `wgmma.fence` before the next wgmma;
- before **promoting** FP8 partial sums to an FP32 accumulator (below).

## The epilogue

After `wait_group 0`, each thread holds its fragment of the tile (layout in
[part 1](06-wgmma-part-1.md#the-accumulator-layout)). A typical Hopper epilogue:

1. scale / add bias / apply the activation in registers;
2. convert to the output type (`bf16x2` pairs fit the two-adjacent-columns layout);
3. write to shared memory (the swizzled layout the TMA store expects);
4. `fence.proxy.async.shared::cta` and a barrier, so the async proxy sees those writes;
5. one thread issues a TMA store (`cp.async.bulk.tensor ... global.shared::cta`).

The epilogue is a pipeline of its own; see [Kernel design](08-kernel-design.md).

## The FP32 accumulator caveat

With f16/bf16 inputs and an `.f32` accumulator, wgmma behaves as you expect: sums are in
FP32.

With **FP8** inputs, the H100 tensor cores do not keep a full FP32 sum internally. The
DeepSeek-V3 report measured the FP8 accumulation on H800 as keeping only about 14 bits
of mantissa, which loses accuracy when K is large (their test showed errors of up to about
2 % for K = 4096). The standard fix is **promotion**:

- accumulate a short run of K (for example 128 elements, i.e. four `k32` FP8 wgmmas) in the
  wgmma accumulator;
- drain, add that partial sum (times its scale factors) into a separate FP32 accumulator
  held in registers with ordinary FP32 adds;
- zero the wgmma accumulator (or use `scale-d = 0`) and continue.

CUTLASS exposes the same trade-off: an "FP8 fast accumulation" kernel that never promotes,
and kernels with a promotion interval that are slower but more accurate. Promotion costs
registers (two accumulator sets) and a drain every few K-blocks. With two consumer
warpgroups in ping-pong, one warpgroup's promotion overlaps the other's MMAs.

## FP8 is a layout problem too

Hopper FP8 wgmma has stricter operand rules than 16-bit:

| Rule | Consequence |
|---|---|
| A and B may each be `.e4m3` or `.e5m2`, in any mix | Typical: E4M3 for weights and activations (more mantissa), E5M2 for gradients (more range) |
| No transpose: both operands must be **K-major** | A tile stored M-major, or B stored K × N row-major, must be transposed first, often in a separate kernel or while quantizing |
| K = 32 per instruction | 32 bytes of K per row, the same bytes as a 16-bit k16 |
| Accumulator `.f32` or `.f16` | `.f32` plus promotion is the accurate choice |
| Scale factors live outside the instruction | Per-tensor, per-row or per-block scales are applied in the epilogue or at promotion time |

FP8 also halves the bytes per element, so the same shared-memory stage holds twice as much
K, and the descriptor offsets are counted in bytes, not elements. A wrong element size in
the address math is a common bug.

## Sparse WGMMA

`wgmma.mma_async.sp` runs a matrix multiply where **A is 2:4 structured-sparse along K**: in
every group of 4 consecutive K elements of a row, at most 2 are non-zero.

- A is stored **compressed**: only the kept values, half of K.
- A **metadata** operand (a 32-bit register) holds, for each kept value, a 2-bit index of
  where it sat inside its group of 4.
- A **sparsity selector** (an immediate) says which threads' metadata registers supply the
  metadata for this instruction, since the metadata for the whole tile is spread across the
  warpgroup.
- The K per instruction doubles: `m64nNk32` for f16/bf16, `k16` for tf32, `k64` for FP8 and
  int8. The math is the same as a dense MMA of twice the K, at up to twice the throughput.

The new failure mode is **metadata correctness**. Indices that do not match the compressed
values, or a selector that points at the wrong threads, gives wrong results with no
error. Generate compressed A and its metadata with a tested tool (cuSPARSELt, or CUTLASS's
compressor) and check against a dense reference.

Sparsity helps only when the model was trained or pruned to the 2:4 pattern; it is mostly
used for inference weights.

## Practical guidance

- **Wait for the previous batch, not the current one**: `commit` then `wait_group 1`
  keeps the tensor cores fed; `wait_group 0` belongs before the epilogue.
- **Release shared-memory stages after the wait that covers them**, never after `commit`.
- **Fence after touching accumulators.** Zeroing, rescaling, promotion: `wgmma.fence`
  before the next wgmma.
- **Use FP8 with promotion for long K**, or measure the accuracy loss if you choose fast
  accumulation.
- **Transpose for FP8 ahead of time.** K-major only means the data layout is decided when
  you quantize.
- **Test against a reference.** Layout and lifecycle bugs give results that are wrong
  without any error, and the errors may depend on timing.

## Check yourself

1. What is the difference between `wgmma.fence` and `fence.proxy.async`?

    ??? note "Answer"
        `wgmma.fence` orders **register** accesses (accumulators, register-sourced A) before
        the next wgmma. `fence.proxy.async` makes ordinary (generic-proxy) **shared-memory**
        writes visible to the async proxy that wgmma and TMA use. A kernel that fills shared
        memory with normal stores and then runs wgmma needs both.

2. A mainloop does `commit` then `wait_group 0` every iteration. It is correct but slow. Why, and what is the fix?

    ??? note "Answer"
        `wait_group 0` waits for the tensor cores to finish everything, so the next K-block's
        MMAs are issued into an empty pipeline every iteration. Use `wait_group 1`: issue and
        commit group k, then wait until only group k is pending, so group k-1 is done and its
        stage can be released while group k runs.

3. When is it safe to tell the producer that shared-memory stage s may be refilled?

    ??? note "Answer"
        Only after a `wait_group` guarantees the group that reads stage s has completed. Before
        that, the tensor cores may still be reading it, and a TMA load into it would corrupt
        the inputs.

4. You rescale the accumulators in the middle of the K loop (online softmax). What must surround the rescale?

    ??? note "Answer"
        `wait_group 0` before it, so no pending wgmma is still writing the accumulators, and
        `wgmma.fence` after it, before the next wgmma, because the registers were modified by
        ordinary instructions.

5. Why do accurate FP8 GEMMs on H100 "promote" partial sums, and what does it cost?

    ??? note "Answer"
        Hopper's FP8 tensor-core accumulation keeps reduced precision (about 14 bits
        according to DeepSeek-V3), so errors grow with K. Promotion accumulates a short
        K-run on the tensor cores, then adds it into a separate FP32 register accumulator.
        It costs a second set of accumulator registers and a drain every few K-blocks.

6. Your activations are stored M × K row-major and your FP8 weights are stored K × N row-major. Which operand is a problem for FP8 wgmma?

    ??? note "Answer"
        The weights. FP8 wgmma supports only K-major operands with no transpose; B stored
        K × N row-major is N-major. Store the weights as N × K (K contiguous), usually by
        transposing once when they are quantized.

7. In sparse wgmma, what is the metadata and what goes wrong if it is incorrect?

    ??? note "Answer"
        For each kept (non-zero) value of the compressed 2:4 A operand, a 2-bit index of its
        position inside its group of 4 K elements, packed into registers. The selector picks
        which threads supply it. Wrong metadata silently multiplies values against the wrong
        B rows, so results are wrong with no error.
