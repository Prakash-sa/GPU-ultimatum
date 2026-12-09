// Thread block clusters and distributed shared memory (DSMEM) on Hopper.
//
// A 256-bin histogram of a byte array, computed by clusters of 4 CTAs:
//   1. every CTA builds a private histogram of its slice in its own shared memory;
//   2. cluster.sync() makes all four histograms visible across the cluster;
//   3. CTA r of the cluster owns bins [64r, 64r + 64): it reads those bins from all
//      four CTAs' shared memory through DSMEM, adds them, and does ONE global atomic
//      per bin per cluster instead of one per bin per CTA;
//   4. a second cluster.sync() keeps every CTA's shared memory alive until its
//      neighbours have finished reading it.
//
// Also shows: launching with cudaLaunchKernelEx + a cluster attribute (no
// __cluster_dims__), and reading the %cluster_ctarank special register with inline PTX.
//
// Build and run on an H100 (sm_90):
//   nvcc -std=c++17 -O3 -arch=sm_90a cluster_dsmem.cu -o cluster_dsmem && ./cluster_dsmem
// Compile-checked for sm_90a in CI-style Docker; not run here (no H100 available).

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cg = cooperative_groups;

#define CHECK(x)                                                                      \
    do {                                                                              \
        cudaError_t err_ = (x);                                                       \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err_));                                   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

constexpr int kBins = 256;
constexpr int kClusterSize = 4;
constexpr int kBinsPerRank = kBins / kClusterSize;  // 64
constexpr int kThreads = 256;

// Same value as cluster.block_rank(), read straight from the PTX special register.
__device__ __forceinline__ unsigned cluster_ctarank_ptx() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__global__ void cluster_histogram(const uint8_t* __restrict__ data, size_t n,
                                  unsigned* __restrict__ hist, int* __restrict__ rank_mismatch) {
    __shared__ unsigned local[kBins];
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();

    if (threadIdx.x == 0 && rank != cluster_ctarank_ptx()) atomicAdd(rank_mismatch, 1);

    for (int b = threadIdx.x; b < kBins; b += blockDim.x) local[b] = 0;
    __syncthreads();

    // 1. Private histogram of this CTA's grid-stride slice (shared-memory atomics).
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        atomicAdd(&local[data[i]], 1u);

    // 2. All four CTAs' histograms are complete and visible to the whole cluster.
    cluster.sync();

    // 3. Reduce my 64 bins across the cluster through DSMEM.
    for (int j = threadIdx.x; j < kBinsPerRank; j += blockDim.x) {
        const int bin = rank * kBinsPerRank + j;
        unsigned sum = 0;
        for (int r = 0; r < kClusterSize; ++r) {
            // Pointer into CTA r's shared memory (a mapa instruction under the hood).
            const unsigned* remote = cluster.map_shared_rank(local, r);
            sum += remote[bin];
        }
        if (sum) atomicAdd(&hist[bin], sum);
    }

    // 4. Don't exit (and free shared memory) while a neighbour may still read it.
    cluster.sync();
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 9) {
        std::printf("needs sm_90+ for clusters; this GPU is sm_%d%d, skipping\n", prop.major,
                    prop.minor);
        return 0;
    }

    const size_t n = (size_t)1 << 24;
    std::vector<uint8_t> h_data(n);
    uint32_t s = 12345u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        h_data[i] = (uint8_t)((s >> 24) ^ (s >> 13));
    }
    std::vector<unsigned> ref(kBins, 0);
    for (uint8_t v : h_data) ref[v]++;

    uint8_t* d_data;
    unsigned* d_hist;
    int* d_mismatch;
    CHECK(cudaMalloc(&d_data, n));
    CHECK(cudaMalloc(&d_hist, kBins * sizeof(unsigned)));
    CHECK(cudaMalloc(&d_mismatch, sizeof(int)));
    CHECK(cudaMemcpy(d_data, h_data.data(), n, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_hist, 0, kBins * sizeof(unsigned)));
    CHECK(cudaMemset(d_mismatch, 0, sizeof(int)));

    // Grid must be a multiple of the cluster size.
    const int blocks = prop.multiProcessorCount * 2 / kClusterSize * kClusterSize;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kClusterSize;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    int max_active_clusters = 0;
    CHECK(cudaOccupancyMaxActiveClusters(&max_active_clusters, cluster_histogram, &cfg));
    std::printf("%d CTAs in clusters of %d; up to %d clusters resident at once\n", blocks,
                kClusterSize, max_active_clusters);

    CHECK(cudaLaunchKernelEx(&cfg, cluster_histogram, (const uint8_t*)d_data, n, d_hist,
                             d_mismatch));
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<unsigned> got(kBins);
    int mismatch = 0;
    CHECK(cudaMemcpy(got.data(), d_hist, kBins * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&mismatch, d_mismatch, sizeof(int), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int b = 0; b < kBins; ++b)
        if (got[b] != ref[b] && bad++ < 5)
            std::printf("bin %d: got %u, want %u\n", b, got[b], ref[b]);
    std::printf("%s (%d wrong bins, %d rank mismatches)\n", bad || mismatch ? "FAIL" : "PASS",
                bad, mismatch);

    CHECK(cudaFree(d_data));
    CHECK(cudaFree(d_hist));
    CHECK(cudaFree(d_mismatch));
    return bad || mismatch ? 1 : 0;
}
