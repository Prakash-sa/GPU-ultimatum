# 2. Clusters, data types, inline PTX and state spaces

Follows lesson 2 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/2.%20Clusters,%20Data%20types,%20inline%20PTX,%20State%20Spaces.pdf).

Fast Hopper code uses features that plain CUDA C++ only partly exposes. This page covers the
four things you need before reading a Hopper GEMM:

- **Thread block clusters**: groups of CTAs that are scheduled together and can sync.
- **Distributed shared memory (DSMEM)**: a CTA reading and writing another CTA's shared memory.
- **Inline PTX**: how to write the instructions the C++ API does not have, and the
  **state spaces** their operands live in.
- **Data types, shared-memory banks and swizzling**: the layout rules that TMA and WGMMA expect.

Example: [src/cluster_dsmem.cu](src/cluster_dsmem.cu), a histogram computed by clusters of four
CTAs that combine their partial results through DSMEM. It is compile-checked for `sm_90a` but
not run here.

## Thread block clusters

A **cluster** is a group of CTAs (thread blocks) that the hardware guarantees to run **at the
same time, on SMs in the same GPC** (graphics processing cluster, a group of SMs that share
a fast local network). That guarantee is what makes two new things safe:

- the CTAs can **wait for each other** (`cluster.sync()`), because none of them is waiting to be
  scheduled;
- they can **access each other's shared memory**, because it is guaranteed to exist.

### What does not change

- Each CTA still has its own shared memory, its own `__syncthreads()` and its own `blockIdx`.
- The grid is still a grid of CTAs; clusters just group them. Grid dimensions must be a
  multiple of the cluster dimensions.
- CTAs in **different** clusters still cannot sync or share memory, except through global memory.

```mermaid
flowchart TB
    subgraph G["Grid"]
        subgraph C0["Cluster 0 (one GPC)"]
            A0["CTA rank 0<br/>smem"] <--> A1["CTA rank 1<br/>smem"]
            A1 <--> A2["CTA rank 2<br/>smem"]
            A2 <--> A3["CTA rank 3<br/>smem"]
        end
        subgraph C1["Cluster 1 (maybe another GPC)"]
            B0["CTA rank 0"] <--> B1["CTA rank 1"]
            B1 <--> B2["CTA rank 2"]
            B2 <--> B3["CTA rank 3"]
        end
    end
    C0 -. "global memory only" .- C1
```

### Key properties

| Property | Value on H100 |
|---|---|
| Max portable cluster size | 8 CTAs (works on any sm_90 part) |
| Max non-portable size | 16 CTAs, opt in with `cudaFuncAttributeNonPortableClusterSizeAllowed` |
| Scheduling | All CTAs of a cluster are resident at the same time, in one GPC |
| Shape | 1-D, 2-D or 3-D, like the grid |
| Hardware barrier | `barrier.cluster.arrive` / `barrier.cluster.wait` |
| Shared memory access | Any CTA can read, write and do atomics on any other CTA's shared memory in its cluster |

### Cluster sizing tradeoffs

Bigger clusters share more data (for example, one TMA multicast feeds more CTAs), but:

- **Occupancy can drop.** A cluster of 8 needs 8 free SM slots in **one GPC** at the same time.
  The H100 SXM has 132 SMs spread unevenly over its GPCs, so large clusters can leave SMs
  idle. Ask the runtime with `cudaOccupancyMaxActiveClusters`.
- **Synchronization costs more.** Every `cluster.sync()` waits for the slowest CTA.
- **Tail effects grow.** Work is handed out in cluster-sized units.

Common choices in GEMMs are 1×1, 2×1 or 1×2 clusters: two CTAs share either the A tile
or the B tile through multicast.

### Declaring a cluster

Compile time, with an attribute on the kernel:

```cuda
__global__ void __cluster_dims__(2, 1, 1) kernel(float* out) { ... }
kernel<<<grid, block>>>(out);          // grid.x must be a multiple of 2
```

Or at launch time, with `cudaLaunchKernelEx` (what the example does):

```cuda
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(blocks);  cfg.blockDim = dim3(256);
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim = {4, 1, 1};    // .x, .y, .z
cfg.attrs = attr;  cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, kernel, args...);
```

Inside the kernel, cooperative groups gives the cluster view:

```cuda
namespace cg = cooperative_groups;
cg::cluster_group cluster = cg::this_cluster();
unsigned rank = cluster.block_rank();   // 0 .. cluster.num_blocks()-1
dim3 idx = cluster.block_index();       // position inside the cluster
cluster.sync();                         // all threads of all CTAs in the cluster
```

### Cluster special registers

The same information as PTX **special registers** (state space `.sreg`), readable with `mov`:

| Register | Meaning |
|---|---|
| `%clusterid` | This cluster's position in the grid (x, y, z) |
| `%nclusterid` | Number of clusters in the grid |
| `%cluster_ctaid` | This CTA's position inside its cluster (x, y, z) |
| `%cluster_nctaid` | Cluster shape |
| `%cluster_ctarank` | This CTA's linear rank in the cluster |
| `%cluster_nctarank` | Number of CTAs in the cluster |
| `%is_explicit_cluster` | Whether the launch used clusters explicitly |

```cuda
unsigned rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));   // %% escapes % in asm
```

## Distributed shared memory

DSMEM lets a thread address the shared memory of **any CTA in its cluster**. Together, the
cluster's shared memories form one address space (`.shared::cluster`).

```cuda
__shared__ unsigned local[256];
// ... fill local ...
cluster.sync();                                   // everyone's data is ready
const unsigned* remote = cluster.map_shared_rank(local, r);   // CTA r's copy of `local`
unsigned v = remote[bin];                         // a DSMEM load over the SM-to-SM network
cluster.sync();                                   // don't exit while others still read me
```

`map_shared_rank` compiles to the PTX instruction **`mapa`**, which maps a shared-memory address
in my CTA to the matching address in CTA `r`. Loads and stores then use
`ld.shared::cluster` / `st.shared::cluster` (or generic loads on the returned pointer).

### What it enables

- **Combining partial results** without global memory: histograms, reductions, the split-K
  fix-up of two CTAs working on the same output tile.
- **Producer/consumer across SMs**: one CTA writes a tile into a neighbour's buffer and signals
  the neighbour's mbarrier ([lesson 3](03-async-and-barriers.md)).
- **TMA multicast** writes the same tile into the shared memory of several CTAs
  ([lesson 5](05-cp-async-bulk.md)).

### Why it is fast

The traffic goes over the GPC's SM-to-SM network, not through L2 or HBM. It is slower than
local shared memory but much faster than a round trip through global memory, and it does not use
L2 or DRAM bandwidth.

### What it is not

- **Not a cache, and not coherent by magic.** You still need `cluster.sync()` or an
  mbarrier/fence to make writes visible to other CTAs.
- **Not persistent.** A CTA's shared memory disappears when the CTA exits. A CTA must not exit
  while others may still access its memory, hence the second `cluster.sync()` above.
- **Not global memory.** It cannot be passed to the host, to another kernel or to another cluster.
- **Not free.** Remote accesses have higher latency than local shared memory; use them for
  exchanging results, not as the main working buffer.

## PTX, inline PTX and state spaces

**PTX** is NVIDIA's virtual instruction set. nvcc compiles CUDA C++ to PTX, and `ptxas` compiles
PTX to the machine code (SASS) of a specific GPU. Many Hopper instructions (`cp.async.bulk`,
`mbarrier.try_wait.parity`, `wgmma.mma_async`, `setmaxnreg`, `fence.proxy.async`) have no
plain C++ intrinsic, or only appear through libraries (CUTLASS/CuTe, `cuda::ptx` in libcu++).
Inline PTX lets you use them directly.

!!! note "sm_90a"
    `wgmma` and `setmaxnreg` exist only on the **arch-specific** target `sm_90a`. Code built for
    `sm_90a` runs only on Hopper; it is not forward compatible like `sm_90`. Build with
    `-arch=sm_90a` (or `-gencode arch=compute_90a,code=sm_90a`).

### Inline PTX syntax

```cuda
asm volatile("instruction %0, %1, %2;"
             : "=r"(out)              // outputs
             : "r"(a), "l"(ptr)       // inputs
             : "memory");             // clobbers
```

- `%0, %1, ...` number the operands in order: outputs first, then inputs.
- `volatile` stops the compiler from deleting or moving the statement because it thinks the
  result is unused. Use it for anything with side effects (copies, barriers, fences).
- The `"memory"` clobber tells the compiler that memory may be read or written here, so it must
  not keep values cached in registers across the statement or reorder memory accesses around it.
- `%%` writes a literal `%` (needed for special registers like `%%cluster_ctarank`).
- Braces `{ ... }` open a scope, so you can declare temporary registers such as `.reg .pred p;`.

### Constraint letters

| Constraint | PTX type | C++ type |
|---|---|---|
| `"h"` | `.u16` | `unsigned short` |
| `"r"` | `.u32` | `unsigned int`, `int` |
| `"l"` | `.u64` | `unsigned long long`, pointers |
| `"f"` | `.f32` | `float` |
| `"d"` | `.f64` | `double` |
| `"n"` | immediate | a compile-time integer constant |

Modifiers: `"=r"` is write-only, `"+r"` is read-write. A pointer to global memory is passed as
`"l"`. A shared-memory address is usually passed as a 32-bit `"r"` after converting it (below).

### PTX state spaces

Every PTX memory operand lives in a **state space**, and many Hopper instructions require a
specific one.

| State space | What it is | Address width |
|---|---|---|
| `.reg` | Registers | — |
| `.sreg` | Special registers (`%tid`, `%cluster_ctarank`, `%clock64`, ...) | — |
| `.global` | Device memory (HBM), visible to all threads | 64-bit |
| `.shared::cta` | This CTA's shared memory (plain `.shared` means this) | 32-bit |
| `.shared::cluster` | Shared memory of any CTA in the cluster | 32-bit |
| `.const` | Constant memory, read-only, cached | 64-bit |
| `.param` | Kernel parameters (and function parameters) | — |
| `.local` | Per-thread private memory (spills, big arrays), physically in DRAM | — |

### Generic pointers vs state-space addresses

A C++ pointer is a **generic** address: one 64-bit address space that covers global, shared and
local memory. The hardware works out which space it points to at run time. Instructions with
an explicit state space (`.shared::cta`, `.shared::cluster`) want an address **in that space**,
which for shared memory is a 32-bit offset.

```cuda
__shared__ alignas(128) float tile[64 * 64];
uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(tile));   // generic -> .shared
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s), "r"(1));
```

`__cvta_generic_to_shared` compiles to the PTX `cvta.to.shared` instruction. Passing a generic
pointer where a shared address is expected is a common bug. It compiles, but the instruction then
uses the wrong address.

## Data types that show up in Hopper code

| Type | Bits (sign/exp/mantissa) | Max normal value | Use |
|---|---|---|---|
| FP32 | 1/8/23 | ~3.4e38 | Accumulators, epilogue math |
| TF32 | 1/8/10 (stored in 32 bits) | ~3.4e38 | Tensor-core input when the data is FP32 |
| FP16 (`half`) | 1/5/10 | 65,504 | Training and inference inputs |
| BF16 | 1/8/7 | ~3.4e38 | Training inputs: FP32's range, less precision |
| FP8 E4M3 | 1/4/3 | 448 | Weights and activations (no infinities) |
| FP8 E5M2 | 1/5/2 | 57,344 | Gradients (more range, less precision) |

- **Accumulate wider than you multiply.** FP16/BF16/FP8 inputs normally accumulate in FP32.
- **FP8 needs scaling.** With a maximum of 448, E4M3 values must be scaled per tensor (or per
  block) to fit. That bookkeeping is what the Transformer Engine does. See
  [WGMMA part 2](07-wgmma-part-2.md) for the FP8 operand rules.
- **Packing.** Two FP16/BF16 values share a 32-bit register (`half2`, `__nv_bfloat162`) and four
  FP8 values share one. WGMMA register fragments use this packing.

## Addressing, banking and swizzling

### Shared-memory banks

Shared memory has **32 banks**, each 4 bytes wide. Address `a` is in bank `(a / 4) % 32`. In one
request, threads hitting **different addresses in the same bank** are serialized (a bank
conflict). The full rules are in [Memory hierarchy](../notes/02-memory-hierarchy.md).

### Why tile layouts conflict

A row-major tile of 64 FP16 values per row is 128 bytes per row, exactly one pass over all 32
banks. Element `(r, c)` and element `(r+1, c)` land in the **same bank**. Reading a column (or the
16-byte pieces of eight consecutive rows, which is what tensor-core loads do) hits one bank eight
times: an 8-way conflict.

### XOR swizzling

Instead of padding rows (which wastes memory and breaks TMA's dense layout), **swizzling**
permutes the 16-byte chunks inside each row by XOR-ing the chunk index with bits of the row
index:

```text
128-byte swizzle (8 chunks of 16 B per 128 B row):
    physical_chunk = logical_chunk XOR (row % 8)

row 0: chunks 0 1 2 3 4 5 6 7
row 1: chunks 1 0 3 2 5 4 7 6
row 2: chunks 2 3 0 1 6 7 4 5
...
```

Now chunk `c` of rows 0–7 lands in eight **different** 16-byte bank groups, so reading the same
logical column from 8 rows is conflict-free. No memory is wasted, and the mapping is a cheap XOR.

| TMA / WGMMA swizzle mode | Pattern repeats every | Chunk index XOR-ed with |
|---|---|---|
| None | — | — |
| 32 B | 2 chunks × 2 rows | 1 bit of the row |
| 64 B | 4 chunks × 4 rows | 2 bits of the row |
| 128 B | 8 chunks × 8 rows | 3 bits of the row |

The key point: **TMA writes the tile already swizzled, and WGMMA's shared-memory descriptor is
told the same swizzle mode, so it reads it back correctly.** The two must agree, or the matrix
multiply silently reads the wrong elements. The descriptor side is in
[cuTensorMap](04-cutensormap.md) and [WGMMA part 1](06-wgmma-part-1.md).

### 128-byte granularity

Global memory is served in 32-byte sectors and 128-byte lines. TMA and bulk copies require
16-byte alignment for addresses and sizes, and tensor maps require 16-byte-aligned strides.
Shared-memory buffers used with 128-byte swizzle should be aligned to the swizzle span
(1024 bytes for 128 B × 8 rows is the safe choice in practice).

## Integration takeaways

1. Use clusters when neighbouring CTAs need the same input tile or need to combine results.
   Check `cudaOccupancyMaxActiveClusters` before choosing a big cluster.
2. Always bracket DSMEM use with synchronization: one sync before reading neighbours, one before
   exit.
3. Build Hopper-only code for `sm_90a`; keep a fallback path if the binary must run elsewhere.
4. Convert generic pointers to `.shared` addresses before handing them to PTX that wants
   them, and mark side-effecting `asm` as `volatile` with a `"memory"` clobber.
5. Pick the swizzle mode once, and use it in both the TMA descriptor and the WGMMA descriptor.

## Check yourself

1. What does a cluster guarantee that a normal grid does not, and why does DSMEM need it?

    ??? note "Answer"
        All CTAs of a cluster are scheduled at the same time on SMs of the same GPC. DSMEM reads
        another CTA's shared memory, which only exists while that CTA is resident, and
        `cluster.sync()` waits for all CTAs, which would deadlock if some were not yet scheduled.

2. Why does the example call `cluster.sync()` twice?

    ??? note "Answer"
        The first makes sure every CTA has finished its local histogram before anyone reads it
        through DSMEM. The second stops a CTA from exiting (and releasing its shared memory)
        while a neighbour is still reading from it.

3. What is the maximum cluster size on H100, and what is the catch with large clusters?

    ??? note "Answer"
        8 CTAs portably, 16 with the non-portable opt-in. A large cluster must fit entirely in one
        GPC at once, so fewer clusters may be resident and some SMs can sit idle. Every
        `cluster.sync()` also waits for the slowest CTA.

4. What do `volatile` and the `"memory"` clobber do in inline PTX?

    ??? note "Answer"
        `volatile` keeps the compiler from removing, duplicating or moving the statement.
        `"memory"` tells it the statement may read or write memory, so values must not stay
        cached in registers across it and memory accesses must not be reordered around it.
        Without them, a barrier wait or async copy can be optimized away or reordered.

5. Why do you call `__cvta_generic_to_shared` before passing a shared buffer to PTX?

    ??? note "Answer"
        C++ pointers are generic 64-bit addresses. Instructions with an explicit `.shared::cta`
        or `.shared::cluster` state space expect a 32-bit shared-memory address.
        `__cvta_generic_to_shared` (`cvta.to.shared`) converts one to the other.

6. Which constraint letter do you use for a 64-bit global pointer and for a 32-bit shared
   address?

    ??? note "Answer"
        `"l"` for the 64-bit global pointer and `"r"` for the 32-bit shared address.

7. E4M3 or E5M2 for gradients, and why?

    ??? note "Answer"
        E5M2. Gradients span a wide range of magnitudes, and E5M2 has one more exponent bit
        (max ~57,344, plus infinities) at the cost of precision. E4M3 has more precision but
        a maximum of 448, which suits weights and activations once they are scaled.

8. How does a 128-byte XOR swizzle remove bank conflicts without padding?

    ??? note "Answer"
        It stores logical 16-byte chunk `c` of row `r` at physical chunk `c XOR (r % 8)`. The same
        logical column in 8 consecutive rows then falls into 8 different 16-byte bank groups, so
        the 8 accesses go to different banks. The layout stays dense, so TMA can still write it
        in one copy.
