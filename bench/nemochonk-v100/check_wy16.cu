// Standalone CUDA check. Build this file alone to reach the file-local candidate
// without exporting a test API or silently timing the fallback against itself.
#include "nc_kernels.cu"
#include <random>

using namespace strata::nemochonk;

static void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(2);
    }
}

template <class T> struct Buffer {
    std::vector<T> host;
    T* ptr = nullptr;
    explicit Buffer(size_t n) : host(n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    void upload() { check(cudaMemcpy(ptr, host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    void download() { check(cudaMemcpy(host.data(), ptr, host.size()*sizeof(T), cudaMemcpyDeviceToHost)); }
};

struct Errors {
    double aa = 0, bb = 0, ab = 0, diff = 0, peak = 0;

    template <class T> void add(Buffer<T>& a, Buffer<T>& b) {
        a.download();
        b.download();
        for (size_t i = 0; i < a.host.size(); ++i) {
            const double x = static_cast<float>(a.host[i]);
            const double y = static_cast<float>(b.host[i]);
            if (!std::isfinite(x) || !std::isfinite(y)) {
                std::fprintf(stderr, "nonfinite at index %zu\n", i);
                std::exit(3);
            }
            aa += x*x;
            bb += y*y;
            ab += x*y;
            diff += (x-y)*(x-y);
            peak = std::max(peak, std::abs(x-y));
        }
    }

    void report(const char* name) const {
        if (aa == 0 || bb == 0) std::exit(4);
        std::printf("%s rel_l2=%.9g cosine=%.10g max_abs=%.9g\n",
                    name, std::sqrt(diff/aa), ab/std::sqrt(aa*bb), peak);
    }
};

static void compare(cublasHandle_t handle, int rows, int steps) {
    constexpr int H = 24;
    const size_t n = size_t(rows)*H;
    Buffer<__nv_bfloat16> q(n*128), k(n*3*128), v(n*3*64), d(n), beta(n*3);
    Buffer<__nv_bfloat16> y(n*64), z(n*64);
    Buffer<float> a(H), bias(H), ref(H*64*128), test(H*64*128);
    Buffer<unsigned char> ws(nc_gdp_wy_workspace_bytes(128, H));
    std::mt19937 rng(1717);
    std::normal_distribution<float> normal(0, 0.35f);
    for (int h = 0; h < H; ++h) {
        a.host[h] = -std::exp(-0.6f + 0.08f*h);
        bias.host[h] = -0.8f + 0.04f*h;
    }
    a.upload();
    bias.upload();
    ref.upload();
    test.upload();
    Errors outputs;
    for (int step = 0; step < steps; ++step) {
        for (auto* buf : {&q, &k, &v, &d, &beta}) {
            for (auto& x : buf->host) x = __float2bfloat16(normal(rng));
            buf->upload();
        }
        if (!nc_gdp_wy_prefill(handle, ws.ptr, ws.host.size(), q.ptr, k.ptr, v.ptr,
                d.ptr, beta.ptr, a.ptr, bias.ptr, ref.ptr, y.ptr, rows, H, -0.35f,
                nullptr, true, true)) std::exit(5);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (!nc_gdp_wy16_volta_prefill(ws.ptr, ws.host.size(), q.ptr, k.ptr, v.ptr,
                d.ptr, beta.ptr, a.ptr, bias.ptr, test.ptr, z.ptr, rows, H, -0.35f,
                nullptr, true, true)) std::exit(6);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        outputs.add(y, z);
    }
    Errors state;
    state.add(ref, test);
    std::printf("rows=%d steps=%d\n", rows, steps);
    outputs.report("all_outputs");
    state.report("final_state");
}

int main() {
    const char* flag = std::getenv("STRATA_NC_VOLTA_WY16");
    if ((flag && std::strcmp(flag, "0") != 0) || nc_device_sm_version(0) != 70) {
        std::fprintf(stderr, "Select an SM70 device and set STRATA_NC_VOLTA_WY16=0\n");
        return 1;
    }
    cublasHandle_t handle{};
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return 2;
    for (int t : {15, 16, 17, 31, 32, 33, 77, 96, 513}) compare(handle, t, 1);
    compare(handle, 512, 64);
    return cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS ? 0 : 2;
}
