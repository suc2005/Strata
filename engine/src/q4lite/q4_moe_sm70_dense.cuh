// Dense S8_K prefill on SM70. Decode each integer weight once for the whole
// prompt chunk. Keep each 64-weight scale in FP32, as in tc_body.
__global__ void k_volta_unpack_s8(const uint8_t* weights, size_t superblocks, __half* integers, float* scales) {
    const size_t sb = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (sb >= superblocks) return;
    const auto* block = weights + sb * sb_bytes(8);
    const int lane = threadIdx.x % 32;
    uint32_t bytes[2];
    dk::load_w8<8>(block + 6, lane * 8, bytes);
    *reinterpret_cast<uint4*>(integers + sb * 256 + lane * 8) = dk::decode8_int<8>(bytes);
    if (lane < 4) {
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(block))));
        scales[sb * 4 + lane] = dk::group_scale<8>(block, d, lane);
    }
}

__global__ void k_volta_dense_s8(const __half* weights, const float* scales, const __half* hi, const __half* lo, const float* inv_scale,
                                 int rows, int K, int N, float* out, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ __align__(32) float scratch[4][16 * dk::kVoltaCwLd];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * 32 + (warp % 2) * 16, token = blockIdx.y * 64 + (warp / 2) * 32;
    if (row >= rows || token >= N) return;  // whole warp; dispatcher admits complete 16 x 32 warp tiles
    const int r0 = row + lane / 4, r1 = r0 + 8, t0 = token + 2 * (lane % 4);
    const int groups = K / 64;
    float sum[4][4] = {};
    for (int g = 0; g < groups; ++g) {
        const size_t wi = static_cast<size_t>(row) * K + g * 64;
        const size_t xi = static_cast<size_t>(token) * K + g * 64;
        float dot[4][4];
        dk::volta_group_step<0, 2>(weights + wi, hi + xi, lo + xi, nullptr, K, scratch[warp], lane, dot);
        const float a = scales[static_cast<size_t>(r0) * groups + g], b = scales[static_cast<size_t>(r1) * groups + g];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t t = static_cast<size_t>(t0 + j * 8) * groups + g;
            const float u = inv_scale[t], v = inv_scale[t + groups];
            sum[j][0] += (a * u) * dot[j][0];
            sum[j][1] += (a * v) * dot[j][1];
            sum[j][2] += (b * u) * dot[j][2];
            sum[j][3] += (b * v) * dot[j][3];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float* dst = out + static_cast<size_t>(t0 + j * 8) * stride;
        dst[r0] = sum[j][0];
        dst[stride + r0] = sum[j][1];
        dst[r1] = sum[j][2];
        dst[stride + r1] = sum[j][3];
    }
#endif
}
