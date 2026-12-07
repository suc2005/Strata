// Compare the complete warp tiles of the SM70 S8_K path with the existing
// tiled GEMM on the same input plus one row. Exercise both warp-tail guards.
#include "q4_prefill.hpp"
#include "q4_codec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace strata::q4lite;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template <class T> static T* buffer(size_t n) {
    T* ptr = nullptr;
    check(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}

int main() {
    int count = 0;
    const auto devices = cudaGetDeviceCount(&count);
    if (devices == cudaErrorNoDevice || devices == cudaErrorInsufficientDriver || (devices == cudaSuccess && !count)) return 77;
    check(devices);
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    if (props.major != 7 || props.minor != 0) return 77;

    constexpr int rows = 48, K = 768, N = 96, stride = rows + 5;
    const size_t bytes = sb_bytes(8);
    auto* w = buffer<uint8_t>(rows * (K / 256) * bytes);
    for (int block = 0; block < rows * (K / 256); ++block) {
        auto* b = w + block * bytes;
        b[0] = block % 256;
        b[1] = 0x34;  // finite FP16 superblock scale
        for (int i = 2; i < static_cast<int>(bytes); ++i) b[i] = (block * 53 + i * 91) & 255;
    }
    auto* x = buffer<float>((N + 1) * K);
    for (int i = 0; i < (N + 1) * K; ++i) x[i] = std::sin(i * 0.731f);
    auto* a = buffer<float>((N + 1) * stride);
    auto* b = buffer<float>((N + 1) * stride);
    for (int i = 0; i < (N + 1) * stride; ++i) a[i] = b[i] = -99999.f;
    if (!gpu::dense_gemm(w, 8, rows, K, nullptr, nullptr, x, N, a, stride, nullptr) ||
        !gpu::dense_gemm(w, 8, rows, K, nullptr, nullptr, x, N + 1, b, stride, nullptr)) return 1;
    check(cudaDeviceSynchronize());
    for (int i = 0; i < N * stride; ++i) {
        if (!std::isfinite(a[i]) || a[i] != b[i] || (i % stride >= rows && a[i] != -99999.f)) {
            std::fprintf(stderr, "mismatch at %d: %g vs %g\n", i, a[i], b[i]);
            return 1;
        }
    }
    for (int i = N * stride; i < (N + 1) * stride; ++i) if (a[i] != -99999.f) return 1;
    // Upstream may release the original S8 matrix after making persistent packed copies.
    auto* packed = buffer<int8_t>(rows * K);
    auto* scales = buffer<float>(rows * (K / 64));
    check(cudaMemset(packed, 0, rows * K));
    for (int i = 0; i < rows * (K / 64); ++i) scales[i] = 1.f;
    if (!gpu::dense_gemm(nullptr, 8, rows, K, packed, scales, x, N, a, stride, nullptr)) return 1;
    check(cudaDeviceSynchronize());
    for (int i = 0; i < N * stride; ++i) if (a[i] != (i % stride < rows ? 0.f : -99999.f)) return 1;
    check(cudaFree(packed));
    check(cudaFree(scales));
    gpu::dense_release();
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(a));
    check(cudaFree(b));
}
