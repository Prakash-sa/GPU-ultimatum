// wgmma_m64n64k16.cu: the smallest WGMMA demo, C[64x64] = A[64xK] * B[Kx64], K = 64.
//
// One CTA, one warpgroup (128 threads). A and B are bf16, staged in shared memory in the
// no-swizzle ("interleave") core-matrix layout, read by wgmma through 64-bit matrix
// descriptors. The FP32 accumulator lives in registers: 32 floats per thread.
//
// Build (Hopper only; wgmma needs the arch-specific sm_90a target):
//   nvcc -std=c++17 -O3 -arch=sm_90a wgmma_m64n64k16.cu -o wgmma && ./wgmma
//
// Status: compile-checked for sm_90a with nvcc 12.6. NOT run on an H100 here. WGMMA
// layouts are easy to get wrong, so treat the layout code as unverified on hardware
// until the host check below prints PASS on a real H100.
//
// References are to sections of NVIDIA's PTX ISA (9.7.15, "Asynchronous Warpgroup Level
// Matrix Multiply-Accumulate Instructions").

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// wgmma exists only on the arch-specific target sm_90a: with plain sm_90, ptxas rejects
// the instruction, so a wrong build flag fails at compile time.

constexpr int M = 64, N = 64, K = 64;  // one wgmma tile in M and N; 4 k-steps of 16
constexpr int WG_K = 16;              // K per wgmma for bf16 ("Matrix shape": m64nNk16)

#define CUDA_CHECK(x)                                                                   \
    do {                                                                                \
        cudaError_t e_ = (x);                                                           \
        if (e_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

// ---------------------------------------------------------------- shared-memory layout
//
// "Shared Memory Matrix Layout": a core matrix is 8 rows x 16 bytes (8 bf16), stored as
// 128 contiguous bytes, row after row. With no swizzle, the whole operand is a grid of
// core matrices, and the descriptor gives the byte distance between neighbours:
//
//   LBO (leading dimension byte offset): next core matrix along K   (K-major operand)
//   SBO (stride dimension byte offset):  next core matrix along M/N (next 8 rows)
//
// We lay out the K core matrices of one 8-row group next to each other:
//   offset(row, k) = (row/8)*SBO + (k/8)*LBO + (row%8)*16 B + (k%8)*2 B
// so LBO = 128 B and SBO = (K/8) * 128 B = 1024 B.
//
// Both operands are K-major (no transpose): A is M x K with K contiguous, and B is stored
// as N x K (each column of B contiguous in K), which is wgmma's default for B.

constexpr int CORE_BYTES = 128;
constexpr int LBO_BYTES = CORE_BYTES;              // neighbour along K
constexpr int SBO_BYTES = (K / 8) * CORE_BYTES;    // neighbour along M or N

__host__ __device__ constexpr int kmajor_index(int row, int k) {
    // element index (bf16 units) of operand element (row, k) in the layout above
    return (row / 8) * (SBO_BYTES / 2) + (k / 8) * (LBO_BYTES / 2) + (row % 8) * 8 + (k % 8);
}

// ---------------------------------------------------------------- descriptor
//
// "Matrix Descriptor Format" (64 bits):
//   bits  0-13  start address        >> 4   (shared-window address, 16-B aligned)
//   bits 16-29  leading byte offset  >> 4
//   bits 32-45  stride byte offset   >> 4
//   bits 49-51  base offset                 (only for swizzled layouts; 0 here)
//   bits 62-63  swizzle mode: 0 none, 1 128B, 2 64B, 3 32B
__device__ uint64_t make_desc(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
    desc |= static_cast<uint64_t>(LBO_BYTES >> 4) << 16;
    desc |= static_cast<uint64_t>(SBO_BYTES >> 4) << 32;
    // swizzle mode 0 (no swizzle), base offset 0
    return desc;
}

// ---------------------------------------------------------------- wgmma wrappers

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_wait_all() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

// D[64x64] (+)= A[64x16] * B[16x64], f32 accumulate, bf16 inputs, both from shared memory.
// scale_d = 0 overwrites D (first k-step); 1 accumulates. imm-scale-a/b = 1 (no negate),
// imm-trans-a/b = 0 (both K-major).
__device__ __forceinline__ void wgmma_m64n64k16(float (&d)[32], uint64_t da, uint64_t db,
                                                int scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
          "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
          "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(scale_d));
}

// ---------------------------------------------------------------- kernel

// A: M x K row-major (K contiguous). Bt: N x K row-major, i.e. B in column-major.
// C: M x N row-major, fp32.
__global__ void __launch_bounds__(128) wgmma_gemm(const __nv_bfloat16* __restrict__ A,
                                                  const __nv_bfloat16* __restrict__ Bt,
                                                  float* __restrict__ C) {
    __shared__ alignas(128) __nv_bfloat16 sA[M * K];
    __shared__ alignas(128) __nv_bfloat16 sB[N * K];

    const int tid = threadIdx.x;

    // 1. Stage operands into the core-matrix layout with ordinary (generic-proxy) stores.
    for (int i = tid; i < M * K; i += blockDim.x) {
        int row = i / K, k = i % K;
        sA[kmajor_index(row, k)] = A[i];
    }
    for (int i = tid; i < N * K; i += blockDim.x) {
        int col = i / K, k = i % K;
        sB[kmajor_index(col, k)] = Bt[i];
    }
    // wgmma reads shared memory through the async proxy. Writes made by the generic
    // proxy must be fenced before the async proxy may see them ("Memory Consistency
    // Model: proxies"), then the barrier makes every thread's writes count.
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    // 2. Issue K/16 wgmmas into the same accumulator, as one committed group.
    float d[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) d[i] = 0.0f;

    // "wgmma.fence": required before the first wgmma that reads or writes registers
    // (the accumulators) that were touched by other instructions.
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < K / WG_K; ++ks) {
        // Each k-step uses core-matrix columns 2*ks and 2*ks+1 (16 elements of K).
        uint64_t da = make_desc(&sA[kmajor_index(0, ks * WG_K)]);
        uint64_t db = make_desc(&sB[kmajor_index(0, ks * WG_K)]);
        wgmma_m64n64k16(d, da, db, ks == 0 ? 0 : 1);
    }
    wgmma_commit();
    wgmma_wait_all();  // drain: the epilogue below reads the accumulators

    // 3. Epilogue. "Matrix fragments for wgmma .m64nNk16", register fragment D (f32):
    //   warp w = tid/32 owns rows 16w .. 16w+15; inside the warp, the layout is the
    //   mma.m16n8 accumulator layout repeated for each 8-column chunk j:
    //     d[4j + i]:  row = 16w + lane/4 + 8*(i/2),  col = 8j + 2*(lane%4) + (i%2)
    const int warp = tid / 32, lane = tid % 32;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = 16 * warp + lane / 4 + 8 * (i / 2);
            int col = 8 * j + 2 * (lane % 4) + (i % 2);
            C[row * N + col] = d[4 * j + i];
        }
    }
}

// ---------------------------------------------------------------- host

int main() {
    int dev = 0, major = 0, minor = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (major != 9) {
        std::printf("needs a Hopper GPU (sm_90); found sm_%d%d\n", major, minor);
        return 1;
    }

    // Small integers / 4 are exact in bf16, and their products sum exactly in fp32,
    // so the GPU result must match the CPU reference bit for bit.
    std::vector<float> a(M * K), bt(N * K), ref(M * N, 0.0f), out(M * N);
    std::vector<__nv_bfloat16> ha(M * K), hbt(N * K);
    std::srand(1);
    for (int i = 0; i < M * K; ++i) { a[i] = (std::rand() % 9 - 4) / 4.0f; ha[i] = __float2bfloat16(a[i]); }
    for (int i = 0; i < N * K; ++i) { bt[i] = (std::rand() % 9 - 4) / 4.0f; hbt[i] = __float2bfloat16(bt[i]); }
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += a[m * K + k] * bt[n * K + k];
            ref[m * N + n] = s;
        }

    __nv_bfloat16 *dA, *dB;
    float* dC;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(__nv_bfloat16) * M * K));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(__nv_bfloat16) * N * K));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(float) * M * N));
    CUDA_CHECK(cudaMemcpy(dA, ha.data(), sizeof(__nv_bfloat16) * M * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hbt.data(), sizeof(__nv_bfloat16) * N * K, cudaMemcpyHostToDevice));

    wgmma_gemm<<<1, 128>>>(dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < M * N; ++i)
        if (std::fabs(out[i] - ref[i]) > 1e-3f) {
            if (bad < 5) std::printf("mismatch at (%d,%d): got %f want %f\n", i / N, i % N, out[i], ref[i]);
            ++bad;
        }
    std::printf("%s: %d / %d mismatches\n", bad ? "FAIL" : "PASS", bad, M * N);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return bad ? 1 : 0;
}
