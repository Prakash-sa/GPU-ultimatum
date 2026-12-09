// Bulk async copies (cp.async.bulk) tracked by an mbarrier, double-buffered.
//
// Sums a large uint32 array. Each CTA walks its chunks with a two-stage pipeline:
//
//   thread 0 (producer)                      all threads (consumers)
//   -------------------                      -----------------------
//   arrive.expect_tx(bar[s], CHUNK bytes)
//   cp.async.bulk  gmem -> smem[s], bar[s]   try_wait.parity(bar[s], phase)  <- spins
//                                            read smem[s], accumulate
//                                            __syncthreads()   (stage s is free again)
//   fence.proxy.async; refill stage s ...
//
// The barrier is initialised with an arrival count of 1 (only thread 0 arrives). A phase
// completes when BOTH debts are paid: the one arrival, and the CHUNK transaction bytes
// that the copy engine reports through complete_tx. The phase bit then flips, so the
// k-th use of stage s waits for parity (k & 1).
//
// Build and run on an H100 (sm_90):
//   nvcc -std=c++17 -O3 -arch=sm_90a mbarrier_bulk_copy.cu -o mbarrier_bulk_copy && ./mbarrier_bulk_copy
// Compile-checked for sm_90a; not run here (no H100 available).

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                      \
    do {                                                                              \
        cudaError_t err_ = (x);                                                       \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err_));                                   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

constexpr int kThreads = 256;
constexpr int kChunkElems = 4096;                       // 16 KB per stage
constexpr uint32_t kChunkBytes = kChunkElems * sizeof(uint32_t);
constexpr int kStages = 2;

// ---------------------------------------------------------------- PTX wrappers

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count)
                 : "memory");
}

// Make the initialised barrier visible to the async proxy (the copy engine).
__device__ __forceinline__ void fence_mbarrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Order this thread's earlier generic-proxy shared-memory accesses before later
// async-proxy accesses (here: everyone's reads of a stage before the refill writes it).
__device__ __forceinline__ void fence_proxy_async_smem() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// One arrival, and tell the barrier to also expect `bytes` of transactions.
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                     smem_addr(bar)),
                 "r"(bytes)
                 : "memory");
}

// Bulk copy global -> shared; completion is reported to `bar` as transaction bytes.
// dst, src and bytes must all be multiples of 16.
__device__ __forceinline__ void bulk_copy_g2s(void* dst, const void* src, uint32_t bytes,
                                              uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
            "r"(smem_addr(dst)),
        "l"(src), "r"(bytes), "r"(smem_addr(bar))
        : "memory");
}

// Spin until the phase with the given parity has completed.
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "  selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done)
            : "r"(smem_addr(bar)), "r"(parity)
            : "memory");
    } while (!done);
}

// ---------------------------------------------------------------- kernel

__global__ void bulk_sum(const uint32_t* __restrict__ in, int num_chunks,
                         unsigned long long* __restrict__ out) {
    extern __shared__ __align__(128) uint32_t stage[];  // kStages * kChunkElems
    __shared__ __align__(8) uint64_t bar[kStages];
    __shared__ unsigned long long warp_sums[kThreads / 32];

    // Chunks owned by this CTA: blockIdx.x, blockIdx.x + gridDim.x, ...
    const int my_chunks =
        blockIdx.x < num_chunks ? (num_chunks - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    auto chunk_ptr = [&](int k) {
        return in + (size_t)(blockIdx.x + (size_t)k * gridDim.x) * kChunkElems;
    };

    if (threadIdx.x == 0) {
        for (int s = 0; s < kStages; ++s) mbar_init(&bar[s], 1);
        fence_mbarrier_init();
    }
    __syncthreads();

    // Prologue: fill both stages.
    if (threadIdx.x == 0) {
        for (int k = 0; k < kStages && k < my_chunks; ++k) {
            mbar_arrive_expect_tx(&bar[k], kChunkBytes);
            bulk_copy_g2s(stage + k * kChunkElems, chunk_ptr(k), kChunkBytes, &bar[k]);
        }
    }

    unsigned long long acc = 0;
    for (int k = 0; k < my_chunks; ++k) {
        const int s = k % kStages;
        const uint32_t parity = (k / kStages) & 1;
        mbar_wait(&bar[s], parity);  // RAW: data has landed and is visible

        const uint32_t* buf = stage + s * kChunkElems;
        for (int i = threadIdx.x; i < kChunkElems; i += blockDim.x) acc += buf[i];

        __syncthreads();  // WAR: every thread is done reading stage s

        const int next = k + kStages;
        if (threadIdx.x == 0 && next < my_chunks) {
            fence_proxy_async_smem();
            mbar_arrive_expect_tx(&bar[s], kChunkBytes);
            bulk_copy_g2s(stage + s * kChunkElems, chunk_ptr(next), kChunkBytes, &bar[s]);
        }
    }

    // Block reduction, then one global atomic per CTA.
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = threadIdx.x < kThreads / 32 ? warp_sums[threadIdx.x] : 0;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) atomicAdd(out, acc);
    }
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("needs sm_90+ for cp.async.bulk; this GPU is sm_%d%d, skipping\n",
                    prop.major, prop.minor);
        return 0;
    }

    const int num_chunks = 4096;  // 64 MB of uint32
    const size_t n = (size_t)num_chunks * kChunkElems;
    std::vector<uint32_t> h(n);
    unsigned long long ref = 0;
    for (size_t i = 0; i < n; ++i) {
        h[i] = (uint32_t)((i * 2654435761u) >> 8) & 0xffff;
        ref += h[i];
    }

    uint32_t* d_in;
    unsigned long long* d_out;
    CHECK(cudaMalloc(&d_in, n * sizeof(uint32_t)));  // cudaMalloc gives 256-B alignment
    CHECK(cudaMalloc(&d_out, sizeof(unsigned long long)));
    CHECK(cudaMemcpy(d_in, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_out, 0, sizeof(unsigned long long)));

    const size_t smem = kStages * kChunkBytes;  // 32 KB, under the 48 KB default
    const int blocks = prop.multiProcessorCount * 4;
    bulk_sum<<<blocks, kThreads, smem>>>(d_in, num_chunks, d_out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    unsigned long long got = 0;
    CHECK(cudaMemcpy(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost));
    const bool ok = got == ref;
    std::printf("%s: sum = %llu, expected %llu\n", ok ? "PASS" : "FAIL", got, ref);

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}
