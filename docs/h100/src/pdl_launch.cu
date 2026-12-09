// Programmatic Dependent Launch (PDL) on Hopper: let the next kernel start its
// prologue while the previous kernel is still finishing.
//
//   producer:  out[i] = 3 * i + 1                        (then triggers)
//   consumer:  prologue computes w[i] = (i * 7) % 13      (independent of producer)
//              cudaGridDependencySynchronize()            (wait for producer's data)
//              result[i] = out[i] * w[i]
//
// Build and run (needs sm_90, i.e. H100/H200):
//   nvcc -std=c++17 -O3 -arch=sm_90a docs/h100/src/pdl_launch.cu -o pdl && ./pdl
// Compile-checked for sm_90a in this repo, not run here (no Hopper GPU).
// On a GPU without PDL support the attribute is ignored and the launch behaves
// like a normal stream-ordered launch, so the result is still correct.

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                               \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(e_));                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__global__ void producer(int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 3 * i + 1;
#if __CUDA_ARCH__ >= 900
    // This block is done with the work the consumer depends on. Once every block
    // has triggered (or exited), the dependent grid may be launched.
    // (griddepcontrol.launch_dependents in PTX)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void consumer(const int* out, int* result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Prologue: work that does not read the producer's output. With PDL this
    // overlaps with the tail of the producer.
    int w = (i * 7) % 13;
#if __CUDA_ARCH__ >= 900
    // Wait until the producer grid has completed and its writes are visible.
    // (griddepcontrol.wait in PTX)
    cudaGridDependencySynchronize();
#endif
    if (i < n) result[i] = out[i] * w;
}

int main() {
    const int n = 1 << 20, threads = 256, blocks = (n + threads - 1) / threads;
    int *d_out, *d_res;
    CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CHECK(cudaMalloc(&d_res, n * sizeof(int)));
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));

    producer<<<blocks, threads, 0, s>>>(d_out, n);
    CHECK(cudaGetLastError());

    // The consumer is launched with the PDL attribute on the same stream.
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    CHECK(cudaLaunchKernelEx(&cfg, consumer, static_cast<const int*>(d_out), d_res, n));
    CHECK(cudaStreamSynchronize(s));

    std::vector<int> h(n);
    CHECK(cudaMemcpy(h.data(), d_res, n * sizeof(int), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        int expect = (3 * i + 1) * ((i * 7) % 13);
        if (h[i] != expect && bad++ < 5)
            std::printf("mismatch at %d: got %d want %d\n", i, h[i], expect);
    }
    std::printf("%s (%d elements)\n", bad ? "FAIL" : "PASS", n);

    CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_res));
    return bad ? 1 : 0;
}
