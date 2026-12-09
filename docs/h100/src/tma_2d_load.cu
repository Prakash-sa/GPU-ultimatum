// TMA 2-D tile load with a cuTensorMap descriptor and an mbarrier (Hopper, sm_90a).
//
// One thread per block issues a single cp.async.bulk.tensor.2d that copies a 64x64
// float tile from global memory into shared memory. The other threads wait on an
// mbarrier until all 16 KB have arrived, then write a transposed, doubled copy.
//
// The matrix (200 x 152) is not a multiple of the 64 x 64 box, so the right and
// bottom tiles hang over the edge. The TMA fills those out-of-bounds elements with
// zeros; the kernel checks that and counts any non-zero padding as an error.
//
// Build and run on an H100 (no -lcuda needed: the driver function is fetched with
// cudaGetDriverEntryPoint):
//   nvcc -std=c++17 -O3 -arch=sm_90a tma_2d_load.cu -o tma_2d_load && ./tma_2d_load
//
// In this repo it is only compile-checked (no H100 available).

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                 \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(e_));                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

constexpr int ROWS = 200;  // M
constexpr int COLS = 152;  // N: row pitch 152 * 4 = 608 bytes, a multiple of 16
constexpr int BOX = 64;    // tile is BOX x BOX floats = 16 KB
constexpr uint32_t TILE_BYTES = BOX * BOX * sizeof(float);

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_addr(bar)), "r"(arrivals) : "memory");
}

// Arrive once and tell the barrier to also expect `bytes` of async transactions.
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
    uint32_t done = 0;
    while (!done) {
        asm volatile(
            "{\n"
            "  .reg .pred p;\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "  selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(smem_addr(bar)), "r"(phase) : "memory");
    }
}

// Coordinates are innermost first: x = column, y = row (in elements).
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map,
                                            int x, int y, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_addr(dst)), "l"(reinterpret_cast<uint64_t>(map)),
           "r"(x), "r"(y), "r"(smem_addr(bar))
        : "memory");
}

// ---------------------------------------------------------------- kernel

// out = 2 * transpose(in). `out` is COLS x ROWS, row-major.
__global__ void transpose_scale(const __grid_constant__ CUtensorMap in_map,
                                float* out, int* oob_errors) {
    __shared__ alignas(128) float tile[BOX][BOX];
    __shared__ uint64_t bar;

    const int col0 = blockIdx.x * BOX;
    const int row0 = blockIdx.y * BOX;

    if (threadIdx.x == 0) {
        mbar_init(&bar, 1);
        // Make the initialised barrier visible to the async proxy (the TMA unit).
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // The full box is always counted, even when part of it is out of bounds.
        mbar_arrive_expect_tx(&bar, TILE_BYTES);
        tma_load_2d(&tile[0][0], &in_map, col0, row0, &bar);
    }
    mbar_wait(&bar, 0);  // first use of the barrier: phase 0

    for (int i = threadIdx.x; i < BOX * BOX; i += blockDim.x) {
        const int r = i / BOX, c = i % BOX;
        const int gr = row0 + r, gc = col0 + c;
        const float v = tile[r][c];
        if (gr < ROWS && gc < COLS) {
            out[gc * ROWS + gr] = 2.0f * v;
        } else if (v != 0.0f) {
            atomicAdd(oob_errors, 1);  // TMA should have zero-filled this element
        }
    }
}

// ---------------------------------------------------------------- host

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                   const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                   const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion,
                                   CUtensorMapFloatOOBfill);

static EncodeTiledFn get_encode_tiled() {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status;
    CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &status));
    if (status != cudaDriverEntryPointSuccess || fn == nullptr) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled not available\n");
        std::exit(1);
    }
    return reinterpret_cast<EncodeTiledFn>(fn);
}

int main() {
    std::vector<float> h_in(ROWS * COLS);
    for (int i = 0; i < ROWS * COLS; ++i) h_in[i] = static_cast<float>(i % 997) + 1.0f;

    float *d_in = nullptr, *d_out = nullptr;
    int* d_err = nullptr;
    CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(float)));   // cudaMalloc: 256-B aligned
    CHECK(cudaMalloc(&d_out, h_in.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_err, sizeof(int)));
    CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_out, 0, h_in.size() * sizeof(float)));
    CHECK(cudaMemset(d_err, 0, sizeof(int)));

    // Dimension 0 is the contiguous one (columns). Strides skip dimension 0.
    const cuuint64_t global_dim[2] = {COLS, ROWS};
    const cuuint64_t global_stride[1] = {COLS * sizeof(float)};  // bytes, multiple of 16
    const cuuint32_t box_dim[2] = {BOX, BOX};                    // inner: 64 * 4 = 256 B
    const cuuint32_t elem_stride[2] = {1, 1};

    CUtensorMap map;
    CUresult r = get_encode_tiled()(
        &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_in, global_dim, global_stride,
        box_dim, elem_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", static_cast<int>(r));
        return 1;
    }

    const dim3 grid((COLS + BOX - 1) / BOX, (ROWS + BOX - 1) / BOX);  // 3 x 4 tiles
    transpose_scale<<<grid, 256>>>(map, d_out, d_err);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(ROWS * COLS);
    int h_err = 0;
    CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int row = 0; row < ROWS; ++row)
        for (int col = 0; col < COLS; ++col)
            if (h_out[col * ROWS + row] != 2.0f * h_in[row * COLS + col]) ++bad;

    std::printf("%d mismatches, %d non-zero out-of-bounds elements\n", bad, h_err);
    std::printf(bad == 0 && h_err == 0 ? "PASS\n" : "FAIL\n");

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_err));
    return bad == 0 && h_err == 0 ? 0 : 1;
}
