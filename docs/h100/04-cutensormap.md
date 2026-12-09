# 4. cuTensorMap: describing a tile to the TMA

Follows lesson 4 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/4.%20cuTensorMap.pdf).

Hopper's **Tensor Memory Accelerator (TMA)** copies whole tiles between global and shared
memory. You do not give it addresses. You give it a **tensor map**: a 128-byte descriptor
that says where the tensor lives, how big it is, how it is strided, what tile (box) to
move, and how to lay the tile out in shared memory. This page goes through that descriptor
field by field. [The next page](05-cp-async-bulk.md) covers the instructions that use it.

The example [src/tma_2d_load.cu](src/tma_2d_load.cu) builds a 2-D tensor map and loads
64 × 64 tiles with it, including tiles that hang over the edge of the matrix. It is
compile-checked for `sm_90a` in this repo, but not run here (no H100).

## What the TMA changes

Before Hopper, every thread computed its own addresses and issued its own loads:

```cuda
// Ampere style: 256 threads each copy 16 floats of a 64x64 tile
for (int i = threadIdx.x; i < 64 * 64; i += blockDim.x) {
    int r = i / 64, c = i % 64;
    tile[r][c] = (row0 + r < M && col0 + c < N) ? A[(row0 + r) * lda + col0 + c] : 0.f;
}
```

That loop costs registers for indices, integer instructions for address math, predicates
for the bounds checks, and it keeps all the threads busy moving data.

With the TMA, one thread issues one instruction:

```cuda
if (threadIdx.x == 0)
    // "copy the box whose top-left corner is (col0, row0) into tile"
    cp.async.bulk.tensor.2d ... [tile], [tensor_map, {col0, row0}], [barrier];
```

| | Per-thread copies (Ampere `cp.async` or plain loads) | TMA with a tensor map |
|---|---|---|
| Who issues | every thread | one thread |
| Address math | in the instruction stream, per element | in the descriptor, done by hardware |
| Bounds checks | predicates in your code | hardware: out-of-bounds elements are filled |
| Shared-memory layout | whatever your indexing produces | chosen by the descriptor (swizzle) |
| Completion | per-thread `cp.async.wait_group` | bytes counted on an mbarrier |
| Registers used | many | almost none |

The threads that no longer move data can do math instead. That is the basis of the
producer/consumer kernels in [Kernel design](08-kernel-design.md).

```mermaid
flowchart LR
    H["Host: cuTensorMapEncodeTiled(...)"] --> D["CUtensorMap<br/>128 bytes"]
    D -->|"__grid_constant__ kernel parameter"| K["Kernel: one thread issues<br/>cp.async.bulk.tensor"]
    K --> T["TMA unit<br/>(per SM)"]
    T -->|"reads tile rows"| G["Global memory / L2"]
    T -->|"writes swizzled tile,<br/>counts bytes on mbarrier"| S["Shared memory"]
```

## The CUtensorMap object

`CUtensorMap` is an opaque 128-byte struct, aligned to 64 bytes. You create it on the host
with a driver API call and hand it to the kernel. The TMA reads it through its address,
so where it lives matters:

| Where | How | Notes |
|---|---|---|
| Kernel parameter | `const __grid_constant__ CUtensorMap map` | The usual choice. `__grid_constant__` guarantees the kernel uses the parameter in place, so it has a stable address the TMA can read |
| `__constant__` memory | `cudaMemcpyToSymbol` | Fine for a fixed set of maps |
| Global memory | `cudaMemcpy` into a buffer | Needed when there are many maps or they change on the device. After writing one, a proxy fence is needed before the TMA uses it |

Without `__grid_constant__`, the compiler may copy the parameter to local memory, and the
TMA would be given the address of that copy. Use it.

## Encoding a tiled map

```cuda
CUresult cuTensorMapEncodeTiled(
    CUtensorMap*           tensorMap,      // out: the 128-byte descriptor
    CUtensorMapDataType    dataType,       // element type
    cuuint32_t             tensorRank,     // 1..5
    void*                  globalAddress,  // base pointer of the tensor
    const cuuint64_t*      globalDim,      // size of each dimension, in elements
    const cuuint64_t*      globalStrides,  // rank-1 strides, in bytes
    const cuuint32_t*      boxDim,         // tile size per dimension, in elements
    const cuuint32_t*      elementStrides, // step inside the box per dimension
    CUtensorMapInterleave  interleave,
    CUtensorMapSwizzle     swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);
```

It is a driver API function. To avoid linking `-lcuda`, fetch it at runtime with
`cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", ...)`, as the example does.

**Dimension 0 is the contiguous one.** For a row-major `M × N` matrix, `globalDim = {N, M}`
and the box coordinates in the kernel are `{column, row}`. This is the reverse of how most
people write matrix indices, and it is the most common mistake.

### The fields

| Field | Rule | Why it matters |
|---|---|---|
| `dataType` | `UINT8`, `UINT16`, `UINT32`, `INT32`, `UINT64`, `INT64`, `FLOAT16`, `BFLOAT16`, `FLOAT32`, `FLOAT64`, `TFLOAT32` (and `_FTZ` variants) | Sets the element size. FP8 has no own type here: describe it as `UINT8`, the TMA only moves bytes |
| `tensorRank` | 1 to 5 (at least 3 with interleave) | Higher ranks let one map describe batched or blocked layouts |
| `globalAddress` | 16-byte aligned (32 with 32-byte interleave) | `cudaMalloc` gives 256 bytes, but an offset into a buffer may break it |
| `globalDim[i]` | non-zero, up to 2^32 | The real size. Anything outside it is out of bounds and gets filled |
| `globalStrides[i]` | `rank − 1` entries, in **bytes**, multiples of 16, below 2^40 | Stride of dimension 0 is implied (the element size). A row pitch of `N × 4` bytes must be a multiple of 16, so a float matrix needs `N % 4 == 0` or padding |
| `boxDim[i]` | 1 to 256 elements; without interleave, `boxDim[0] × elementSize` must be a multiple of 16 bytes | The tile shape. Each load copies exactly one box |
| `elementStrides[i]` | 1 to 8 | Take every k-th element along a dimension. Almost always all 1 |
| `interleave` | `NONE`, `16B`, `32B` | For pre-interleaved layouts (NC/8HWC8-style). Usually `NONE` |
| `swizzle` | `NONE`, `32B`, `64B`, `128B` | How the box is laid out in shared memory. See below |
| `l2Promotion` | `NONE`, `64B`, `128B`, `256B` | Fetch granularity in L2. Larger is better for big streaming tiles |
| `oobFill` | `NONE` (zeros) or `NAN_REQUEST_ZERO_FMA` (NaN, float types only) | What out-of-bounds elements become |

A box's size in bytes is the product of the box dimensions times the element size. In the
example that is 64 × 64 × 4 = 16 KB. Every load of that box delivers exactly that many
bytes to shared memory, **even if part of it is out of bounds**, so the mbarrier always
expects the full box.

## Swizzle: making the tile bank-conflict free

Shared memory has 32 banks of 4 bytes. A row of 128 bytes covers all 32 banks once.
If a tile is stored with 128-byte rows and a warp reads **down a column** (eight rows,
same 16-byte chunk), every access hits the same four banks: an 8-way conflict. Tensor-core
operand loads (`ldmatrix`, and WGMMA reading shared memory directly) read exactly this
kind of pattern: 16-byte pieces from 8 consecutive rows.

See [the memory hierarchy notes](../notes/02-memory-hierarchy.md) for banks and
conflicts in general.

The swizzle modes fix this by permuting 16-byte chunks within each row, using the row
number. For `SWIZZLE_128B`, in each 1,024-byte block (8 rows of 128 bytes):

```text
physical_chunk = logical_chunk XOR (row % 8)        // chunk = 16 bytes, 8 chunks per row
```

| Row | Logical chunk 0 lands in | Chunk 1 | Chunk 2 | ... | Chunk 7 |
|---|---|---|---|---|---|
| 0 | 0 | 1 | 2 | | 7 |
| 1 | 1 | 0 | 3 | | 6 |
| 2 | 2 | 3 | 0 | | 5 |
| 3 | 3 | 2 | 1 | | 4 |
| ... | | | | | |
| 7 | 7 | 6 | 5 | | 0 |

Now logical chunk 0 of rows 0–7 sits in eight different physical chunks, so eight
different groups of four banks: a column read is conflict-free. The XOR is its own inverse,
so the reader applies the same formula to find the data.

| Mode | Swizzle span | Pattern repeats every | Inner box dimension must be |
|---|---|---|---|
| `SWIZZLE_32B` | 32 bytes (2 chunks) | 256 bytes | ≤ 32 bytes |
| `SWIZZLE_64B` | 64 bytes (4 chunks) | 512 bytes | ≤ 64 bytes |
| `SWIZZLE_128B` | 128 bytes (8 chunks) | 1,024 bytes | ≤ 128 bytes |

Consequences:

- **The inner box dimension is limited by the swizzle.** With `SWIZZLE_128B`, a box row is
  at most 128 bytes: 64 BF16 values or 32 floats. A wider K tile is loaded as several
  boxes side by side.
- **Shared-memory alignment.** The destination must be at least 128-byte aligned; with
  swizzling, align it to the pattern's repeat (1,024 bytes for 128B) so that the swizzle
  phase starts at row 0. CUTLASS aligns its swizzled buffers to 1,024.
- **The consumer must agree.** WGMMA's shared-memory descriptor has its own swizzle field
  ([WGMMA part 1](06-wgmma-part-1.md)). The TMA's swizzle mode and WGMMA's must match, or
  the math reads scrambled data without any error.
- **Interleave couples to swizzle.** With `INTERLEAVE_32B` the swizzle must be `32B`.
  With interleave, the "row" the swizzle sees is the interleaved chunk, not a tensor row.

In practice: use `SWIZZLE_128B` for tensor-core operand tiles whose rows are 128 bytes,
and `NONE` for tiles that threads read with plain row-wise loads, as in the example.

## Out-of-bounds fill: edge tiles for free

The box may extend past `globalDim` on any side (coordinates can even be negative). The TMA
reads only in-bounds elements and fills the rest of the box with zeros (`OOB_FILL_NONE`) or
NaN (`NAN_REQUEST_ZERO_FMA`).

```text
matrix 200 x 152, box 64 x 64                 tiles 3 x 4
+--------+--------+-------+...               last column of tiles: 152 - 128 = 24 real columns
|        |        |       :  40 zero columns    last row of tiles:  200 - 192 = 8 real rows
+--------+--------+-------+...
```

For a GEMM this is exactly right: zero-padded A and B tiles add nothing to the dot
products, so the main loop needs no bounds checks at all. Only the epilogue, which writes
C, must respect the real size, and a TMA **store** does that automatically: out-of-bounds
elements of the box are simply not written.

The example checks this: every padded element in shared memory must be 0.

## im2col mode

`cuTensorMapEncodeIm2col` builds a map for convolutions. Instead of a dense box, each load
gathers a set of pixels with their channels, walking the filter window, so an implicit-GEMM
convolution can feed its tiles straight from an NHWC tensor without materialising the
im2col matrix. Ranks 3–5 only. The instruction form is `cp.async.bulk.tensor...im2col`.

## Prefetching and changing descriptors on the device

- **`prefetch.tensormap [addr]`** brings the descriptor into the cache before first use.
  Kernels that use the same map many times (persistent kernels) prefetch it once at the
  start.
- **`tensormap.replace`** (`sm_90a`) changes fields of a tensor map held in global or shared
  memory on the device: base address, dimensions, strides. Grouped GEMMs (many matrices of
  different sizes in one launch) use it to retarget one map per group, instead of encoding
  thousands of maps on the host. After modifying a map, a
  `fence.proxy.tensormap::generic` release/acquire pair makes the change visible to the TMA,
  because the TMA reads descriptors through its own proxy
  ([asynchronicity and barriers](03-async-and-barriers.md)).

## Practical guidance

- Encode maps once per tensor (or per buffer), not per launch. Encoding is a host call.
- Pass them as `const __grid_constant__ CUtensorMap` parameters.
- Pad row pitches to a multiple of 16 bytes when you allocate. It costs almost nothing and
  keeps every tensor TMA-compatible.
- Choose the box from the kernel's tile shape and the swizzle limit. For BF16 operands with
  `SWIZZLE_128B`: boxes of 64 (K) × something (M or N), several per stage if K-tile > 64.
- Set `l2Promotion` to `128B` or `256B` for large streaming tiles.
- Let the TMA handle edges. Do not add bounds checks to the main loop.

### Common errors

`cuTensorMapEncodeTiled` returns `CUDA_ERROR_INVALID_VALUE` and nothing else. The usual
causes:

| Cause | Fix |
|---|---|
| A global stride not a multiple of 16 bytes | Pad the row pitch |
| Base address not 16-byte aligned | Align the sub-buffer, or describe the whole buffer and offset the coordinates |
| `boxDim[0] × elementSize` larger than the swizzle span | Smaller inner box, or a wider swizzle |
| `boxDim[0] × elementSize` not a multiple of 16 bytes (no swizzle) | Round the inner box up |
| A box dimension above 256 | Split into several loads |
| Dimensions passed in row-major order | Dimension 0 must be the contiguous one |
| `oobFill` NaN with an integer type | Use `NONE` |

Errors that do not show at encode time:

- Shared-memory destination not aligned: the copy faults or produces garbage.
- Swizzle mismatch between TMA and the consumer: wrong results, no error.
- Map not `__grid_constant__`: illegal address or wrong data.
- Expected-transaction count smaller than the box size: the barrier completes early and
  threads read a half-written tile.

## Check yourself

1. In a row-major `M × N` matrix of floats, what are `globalDim`, `globalStrides` and the
   coordinate order passed to the copy instruction?

    ??? note "Answer"
        `globalDim = {N, M}` (dimension 0 is contiguous), `globalStrides = {N * 4}` bytes
        (only `rank − 1` strides, and it must be a multiple of 16, so `N % 4 == 0`), and
        coordinates `{column, row}`.

2. Why must the tensor map be passed as `__grid_constant__`?

    ??? note "Answer"
        The TMA reads the descriptor through its address. `__grid_constant__` guarantees
        the kernel parameter is used in place, with a stable address, instead of being
        copied to local memory, where the TMA would read the wrong thing.

3. Your inner box is 64 floats and you ask for `SWIZZLE_128B`. What happens and how do you fix it?

    ??? note "Answer"
        Encoding fails: 64 × 4 = 256 bytes is more than the 128-byte swizzle span. Use an
        inner box of 32 floats (two loads per 64 columns), or no swizzle if the consumer
        does not need it.

4. Explain what `SWIZZLE_128B` does and why tensor-core operand loads need it.

    ??? note "Answer"
        Within each 1,024-byte block of eight 128-byte rows, the 16-byte chunk index is
        XORed with the row index. Operand loads read the same 16-byte chunk from eight
        consecutive rows; without the swizzle all eight hit the same four banks (8-way
        conflict), with it they hit eight different bank groups.

5. A 64 × 64 float box at the bottom-right corner only has 24 × 8 valid elements. How many
   bytes should the mbarrier expect, and what is in the rest of the tile?

    ??? note "Answer"
        The full box: 16,384 bytes. The TMA always delivers the whole box; out-of-bounds
        elements are filled with zeros (or NaN with `NAN_REQUEST_ZERO_FMA`).

6. Why does the GEMM main loop need no bounds checks when its tiles come from the TMA?

    ??? note "Answer"
        Out-of-bounds parts of A and B tiles are zero-filled, and zeros add nothing to the
        dot products. The epilogue's TMA store skips out-of-bounds elements of C, so the
        result is correct without any predicates.

7. When would you use `tensormap.replace`?

    ??? note "Answer"
        When the set of tensors is only known on the device or is large, for example a
        grouped GEMM where each group has its own base pointer and sizes. The kernel edits
        a map in global or shared memory instead of the host encoding one per group, then
        fences the tensormap proxy before using it.

8. `cuTensorMapEncodeTiled` returns `CUDA_ERROR_INVALID_VALUE`. List what you check.

    ??? note "Answer"
        Strides multiples of 16 bytes; base address 16-byte aligned; dimension order
        (contiguous first); box dims ≤ 256; inner box bytes a multiple of 16 and within the
        swizzle span; interleave/swizzle combination; rank 1–5; NaN fill only for float
        types.
