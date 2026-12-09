# 6. WGMMA part 1: warpgroup matrix multiply

Follows lesson 6 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/6.%20WGMMA-1.pdf).

Hopper's tensor cores get a new instruction, `wgmma.mma_async`. This page covers:

- why the unit of tensor-core work moves from one warp to a **warpgroup** of four warps;
- what the instruction shape `m64nNkK` means and which shapes exist;
- where the operands live: A in registers or shared memory, B always in shared memory;
- the 64-bit **shared-memory matrix descriptor**, and why its swizzle must match the TMA's;
- how the accumulator tile is spread over 128 threads, and what that costs in registers.

[Part 2](07-wgmma-part-2.md) covers the asynchronous lifecycle (fence, commit, wait), FP8
and sparsity. Tiling and the GEMM roofline are in [GEMM](../leetgpu/09-gemm.md) and
[Performance](../notes/03-performance.md).

## Why a new instruction

On Ampere, tensor cores are driven by `mma.sync`:

- one **warp** (32 threads) issues it;
- A, B and C/D are all in **registers**, so every operand must first be loaded from shared
  memory into registers (`ldmatrix`);
- it is **synchronous**: the warp gets its result back before the next dependent instruction.

The tiles are small (`m16n8k16` for f16), so a big GEMM tile needs many instructions, each
with its own register loads. On H100 the tensor cores are fast enough that this feeding
work becomes the limit: `mma.sync` still runs on Hopper but cannot reach the chip's peak.

`wgmma.mma_async` changes three things at once:

| | `mma.sync` (Ampere and later) | `wgmma.mma_async` (Hopper, sm_90a) |
|---|---|---|
| Issued by | 1 warp (32 threads) | 1 warpgroup (4 warps, 128 threads) |
| Tile per instruction (16-bit types) | 16 × 8 × 16 | 64 × N × 16, N up to 256 |
| A operand | registers | registers **or** shared memory |
| B operand | registers | shared memory only |
| Completion | synchronous | asynchronous: wait explicitly |
| Operand loads | `ldmatrix` per fragment | tensor core reads shared memory directly via a descriptor |

One `m64n256k16` does 64 × 256 × 16 × 2 ≈ 524k FLOPs, 128 times the work of one
`m16n8k16`. The registers that used to hold B fragments are freed, and the warps can do
other work while the multiply runs.

```mermaid
flowchart LR
    subgraph Ampere["Ampere: mma.sync"]
        S1[shared memory] -->|ldmatrix| R1[registers A, B]
        R1 --> T1[tensor core]
        T1 --> C1[registers C]
    end
    subgraph Hopper["Hopper: wgmma.mma_async"]
        S2[shared memory A, B] -->|descriptor| T2[tensor cores of 4 SM sub-partitions]
        R2[registers A, optional] -.-> T2
        T2 --> C2[registers D, spread over 128 threads]
    end
```

## The warpgroup

A **warpgroup** is four consecutive warps whose first warp index is a multiple of 4:
warps 0–3, 4–7, and so on. Thread `t` of a block belongs to warpgroup `t / 128`.

Each SM has four sub-partitions, each with its own scheduler and tensor core, and each warp
of a warpgroup runs on a different one. So one `wgmma` keeps all four tensor cores of the SM
busy on one big tile.

All 128 threads must execute the same `wgmma` together (`.sync.aligned`): no divergence
inside the warpgroup, same operands, and the instruction must not sit under a condition
that only some threads take.

## The instruction shape

```text
wgmma.mma_async.sync.aligned.m64nNkK.dtype.atype.btype  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b[, imm-trans-a, imm-trans-b];
```

- **M is always 64.** Each of the four warps owns 16 rows.
- **N** is from 8 to 256 in steps of 8 for the floating-point types (the integer and
  single-bit forms allow a subset). Larger N means more reuse of A per instruction.
- **K is always 32 bytes of input per row**, so it depends on the element size:

| Input type (A, B) | K | Accumulator (D) |
|---|---|---|
| `.f16` | 16 | `.f16` or `.f32` |
| `.bf16` | 16 | `.f32` |
| `.tf32` | 8 | `.f32` |
| `.e4m3` / `.e5m2` (FP8, any mix) | 32 | `.f16` or `.f32` |
| `.s8` / `.u8` | 32 | `.s32` |
| `.b1` | 256 | `.s32` |

For a larger K you issue several `wgmma`s into the same accumulator, moving the A and B
descriptors forward by one K-slice each time.

### The other operands

| Operand | Meaning |
|---|---|
| `scale-d` | predicate: 0 computes `D = A·B`, 1 computes `D = A·B + D`. Use 0 on the first K-slice to avoid zeroing registers |
| `imm-scale-a`, `imm-scale-b` | 1 or −1: negate A or B for free |
| `imm-trans-a`, `imm-trans-b` | 0 or 1: transpose the operand while reading it from shared memory. Only for 16-bit types (`.f16`, `.bf16`); every other type must be stored K-major |

## Where the operands live

### B: always shared memory

B is described by a 64-bit descriptor in a register. The tensor cores read the tile
straight out of shared memory, so no thread loads B.

### A: registers or shared memory

| A in shared memory (`SS`) | A in registers (`RS`) |
|---|---|
| A also described by a descriptor | A passed as a register fragment, like `mma.sync` |
| No registers spent on A | For f16/bf16 `m64k16`: 64 × 16 / 128 = 8 values = 4 × 32-bit registers per thread |
| A must already be in the right smem layout | Threads can transform A on the way in (dequantize int4 → bf16, apply a scale, a fused elementwise op) |
| The usual choice for plain GEMM | Used when A is computed, not just loaded: e.g. the P·V product in FlashAttention-3, where P = softmax(Q·Kᵀ) is already in registers |

### D: registers

D is always in registers, spread over the 128 threads. For an `m64nN` f32 accumulator each
thread holds 64 × N / 128 = **N / 2** floats.

## The accumulator layout

Each warp owns a 16-row band of the 64-row tile. Inside its band, a warp uses the same
layout as the `mma.m16n8` accumulator, repeated once per 8-column chunk:

```text
warp w = threadIdx.x / 32  (within the warpgroup)     lane = threadIdx.x % 32
for chunk j in 0 .. N/8 - 1, for i in 0..3:
    d[4j + i]  is  D[ 16w + lane/4 + 8*(i/2) ][ 8j + 2*(lane%4) + (i%2) ]
```

```mermaid
flowchart TB
    T["64 x N tile"] --> W0["warp 0: rows 0-15"]
    T --> W1["warp 1: rows 16-31"]
    T --> W2["warp 2: rows 32-47"]
    T --> W3["warp 3: rows 48-63"]
    W0 --> L["inside a warp, per 8 columns:<br/>lane/4 picks the row (and row+8)<br/>lane%4 picks a column pair"]
```

So each thread owns pairs of adjacent columns in two rows (`r` and `r + 8`) of every
8-column chunk. The epilogue uses this to write two floats (or a packed `bf16x2`) at a time.

### Register cost

| Accumulator tile | f32 registers per thread |
|---|---|
| 64 × 64 | 32 |
| 64 × 128 | 64 |
| 64 × 256 | 128 |
| two consumer warpgroups, each 64 × 256 (a 128 × 256 CTA tile) | 128 each |

128 registers of accumulators plus addresses, loop counters and A fragments is close to the
255-register limit. Hopper adds `setmaxnreg` so warpgroups can trade registers at run
time: the producer warpgroup that only issues TMA copies drops to a small count
(`setmaxnreg.dec.sync.aligned.u32 40`), and the consumer warpgroups take the freed
registers (`setmaxnreg.inc.sync.aligned.u32 232`). Counts must be multiples of 8 in
[24, 256]. See [Kernel design](08-kernel-design.md).

## Shared-memory operands: core matrices

The tensor cores do not read an arbitrary row-major tile. They read **core matrices**:

- a core matrix is **8 rows × 16 bytes** (8 elements of a 16-bit type), 128 bytes in all;
- its 8 rows are contiguous: row 0's 16 bytes, then row 1's, and so on;
- an operand tile is a grid of core matrices, and the descriptor says how far apart
  neighbouring core matrices are.

"K-major" means K is the contiguous direction inside each row of a core matrix. For A
(M × K) that is ordinary row-major; for B (K × N) it means each column of B is contiguous,
i.e. B is stored as N × K. This is wgmma's default for both operands (`imm-trans = 0`).

## The matrix descriptor

A 64-bit value, built once per tile and advanced along K:

| Bits | Field | Value |
|---|---|---|
| 0–13 | start address | shared-memory address >> 4 (16-byte aligned) |
| 16–29 | leading dimension byte offset (LBO) | bytes >> 4 |
| 32–45 | stride dimension byte offset (SBO) | bytes >> 4 |
| 49–51 | base offset | only for swizzled tiles that do not start on the swizzle pattern's alignment; 0 if tiles are aligned |
| 62–63 | swizzle mode | 0 none (interleave), 1 = 128B, 2 = 64B, 3 = 32B |

For a K-major operand:

- **LBO** is the distance between core matrices that are neighbours **along K**;
- **SBO** is the distance between core matrices that are neighbours **along M (or N)**, i.e.
  from one 8-row group to the next.

```c
__device__ uint64_t make_desc(const void* smem, int lbo_bytes, int sbo_bytes, int swizzle) {
    uint32_t addr = __cvta_generic_to_shared(smem);
    return  (uint64_t)((addr & 0x3FFFF) >> 4)
          | (uint64_t)(lbo_bytes >> 4) << 16
          | (uint64_t)(sbo_bytes >> 4) << 32
          | (uint64_t)swizzle << 62;
}
```

### No swizzle: the layout in the example

With no swizzle, put the K core matrices of one 8-row group side by side:

```text
offset(row, k) = (row/8)*SBO + (k/8)*LBO + (row%8)*16 B + (k%8)*2 B
LBO = 128 B            (next core matrix along K)
SBO = (K/8) * 128 B    (next 8-row group)
```

To move to the next K-slice of 16, add 2 × LBO = 256 bytes to the start address.
This layout is easy to reason about, but it is **not** what TMA writes, and reading it has
bank conflicts. It is for learning only.

### Swizzled: the layout real kernels use

Real kernels load tiles with TMA ([cuTensorMap](04-cutensormap.md),
[cp.async.bulk](05-cp-async-bulk.md)), which can write them **swizzled**: the 16-byte
chunks within each 128-byte row are permuted by XOR with the row index, so that the 8 rows
of a core matrix land in different banks.

The rule is simple and strict: **the descriptor's swizzle mode must be the swizzle the
TMA used.** If the tensor map says `CU_TENSOR_MAP_SWIZZLE_128B`, the descriptor says
128B. A mismatch gives wrong numbers, not an error.

With 128-byte swizzle and a K-major bf16 tile whose K-extent is 64 elements (exactly 128
bytes per row):

- one swizzle "atom" is 8 rows × 128 bytes = 1024 bytes;
- SBO = 1024 bytes (the next 8-row group);
- LBO is not needed, because the whole K-extent of the tile sits inside one swizzle row
  (CUTLASS encodes it as 1);
- the tile should start on a 1024-byte boundary so the base offset stays 0;
- to step K by 16 elements inside the 128-byte row, advance the start address by 32 bytes;
  the hardware applies the swizzle to the final address.

| Swizzle | Row width it covers | bf16 elements of K per row |
|---|---|---|
| none | 16 B per core-matrix row | 8 |
| 32B | 32 B | 16 |
| 64B | 64 B | 32 |
| 128B | 128 B | 64 |

## The example

[`src/wgmma_m64n64k16.cu`](src/wgmma_m64n64k16.cu) is the smallest complete WGMMA program:
one CTA, one warpgroup, C[64 × 64] = A[64 × 64] · B[64 × 64] in bf16 with f32 accumulation.

1. Threads copy A and B from global memory into shared memory, in the no-swizzle
   core-matrix layout above.
2. `fence.proxy.async.shared::cta` then `__syncthreads()`: the copies were ordinary
   stores, and wgmma reads shared memory through the async proxy
   ([Asynchronicity and barriers](03-async-and-barriers.md)).
3. `wgmma.fence`, four `m64n64k16` wgmmas (one per 16-wide K-slice, the first with
   `scale-d = 0`), `commit_group`, `wait_group 0`.
4. Each thread writes its 32 accumulators with the fragment formula above, and the host
   compares with a CPU GEMM. The inputs are multiples of 1/4, so the result is exact.

The core of it:

```c
wgmma_fence();
for (int ks = 0; ks < K / 16; ++ks) {
    uint64_t da = make_desc(&sA[kmajor_index(0, ks * 16)]);   // +256 B per K-slice
    uint64_t db = make_desc(&sB[kmajor_index(0, ks * 16)]);
    wgmma_m64n64k16(d, da, db, /*scale_d=*/ks > 0);
}
wgmma_commit();
wgmma_wait_all();
```

```bash
nvcc -std=c++17 -O3 -arch=sm_90a docs/h100/src/wgmma_m64n64k16.cu -o wgmma && ./wgmma
```

!!! warning "Compile-checked, not run"
    The example compiles cleanly for `sm_90a` with nvcc 12.6 (58 registers, no spills, 4
    `HGMMA` instructions in the SASS), but there was no H100 to run it on. WGMMA layouts
    are easy to get wrong, so treat the layout code as unverified until it prints `PASS`
    on real hardware.

Note the target: `wgmma` exists only for **`sm_90a`**, the arch-specific variant. With
plain `-arch=sm_90`, ptxas rejects the instruction. Code built for `sm_90a` runs only on
Hopper, not on later GPUs.

## Practical notes

- **Use the library unless you are learning.** CUTLASS 3 (CuTe `SM90_64x...` atoms) and
  ThunderKittens build descriptors, layouts and swizzles for you. Writing them by hand
  is how you learn what those libraries do.
- **Pick N as large as registers allow.** N = 256 maximises reuse of A per instruction,
  but costs 128 accumulator registers per thread.
- **Keep the warpgroup converged.** No `if (threadIdx.x < 64)` around a wgmma.
- **Check the SASS.** `cuobjdump -sass` should show `HGMMA` instructions. If you see
  `HMMA` instead, you are on the `mma.sync` path.
- **Measure.** On H100 SXM, dense BF16 peak is about 989 TFLOPS (about 1,979 for FP8).
  A hand-written wgmma kernel that reaches 60–70 % of that is already doing well; the rest
  of the gap is in the pipeline ([Kernel design](08-kernel-design.md)).

## Check yourself

1. Why can't `mma.sync` reach H100's tensor-core peak, and what does `wgmma` change to fix that?

    ??? note "Answer"
        `mma.sync` works on small tiles per warp, with every operand in registers, so threads
        spend many instructions loading fragments with `ldmatrix` and issuing small MMAs.
        `wgmma` lets a 128-thread warpgroup issue a 64 × N × K tile per instruction, reads B
        (and optionally A) directly from shared memory via a descriptor, and runs
        asynchronously so the warps can do other work meanwhile.

2. What is K for a bf16 wgmma, for tf32, and for FP8? What rule gives these numbers?

    ??? note "Answer"
        16, 8 and 32. Each row of K is always 32 bytes of input: 32 / 2, 32 / 4 and 32 / 1.

3. How many f32 accumulator registers does each thread hold for an `m64n128` tile, and which rows does warp 2 own?

    ??? note "Answer"
        64 × 128 / 128 = 64 floats per thread. Warp 2 of the warpgroup owns rows 32–47.

4. When would you source A from registers instead of shared memory?

    ??? note "Answer"
        When A is produced by the threads rather than loaded as-is: dequantized weights, a
        scaled or transformed operand, or a value already computed in registers, such as the
        softmax probabilities P in attention's P·V product. Otherwise A from shared memory
        saves registers.

5. What do LBO and SBO mean for a K-major operand with no swizzle?

    ??? note "Answer"
        LBO is the byte distance between core matrices adjacent along K; SBO is the byte
        distance between core matrices adjacent along M (or N), i.e. between 8-row groups.
        Both are stored shifted right by 4.

6. The TMA loads a tile with 128-byte swizzle, but the wgmma descriptor says "no swizzle". What happens?

    ??? note "Answer"
        The tensor cores read the wrong elements and the result is silently wrong. There is
        no error. The descriptor's swizzle mode must equal the tensor map's swizzle.

7. Why do Hopper GEMMs use `setmaxnreg`?

    ??? note "Answer"
        Large accumulator tiles (128 registers for 64 × 256 f32) push consumer warpgroups near
        the 255-register limit, while the producer warpgroup that only issues TMA copies
        needs very few. `setmaxnreg.dec` on the producer and `.inc` on the consumers move
        registers to where they are needed, without lowering occupancy.

8. You compile a wgmma kernel with `-arch=sm_90` and ptxas fails. Why?

    ??? note "Answer"
        `wgmma` is an arch-specific feature available only on the `sm_90a` target. Build with
        `-arch=sm_90a` (or `-gencode arch=compute_90a,code=sm_90a`). The resulting binary
        runs only on Hopper.
