// Included inside the NemoChonk namespace in nc_kernels.cu.
// Experimental SM70 GDP prefill, 16 tokens x 3 Householder updates.
// The triangular solve uses FP32. Scaled FP16 WMMA inputs introduce rounding.
// Keep FP32 state in registers/shared memory within each workspace-sized pass.
#pragma once

struct alignas(128) GdpWy16Block {
    __half W_q[64][128];   // rows 0..47: W / w_scale; rows 48..63: G[m][0] * q_hat
    __half R_k[48][128];   // G[15][j/3+1] * k_hat[j]
    float  U_0[48][64];    // M * V in FP32
    __half R_q[16][48];    // (j/3 <= m) ? G[m][j/3+1] * (q_hat[m] . k_hat[j]) : 0
    float  total_decay;    // G[15][0]
    float  w_scale;        // dynamic scale of W_q[0..47]
};

template <int M>
__device__ __forceinline__ void d_gdp_wy16_invert_256(float (&L)[64][52]) {
    constexpr int bottom = (M == 32) ? 16 : M;
    constexpr int pairs  = (48 - M + 2 * M - 1) / (2 * M);
    constexpr int items  = pairs * M * bottom;
    constexpr int count  = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (id < items && row < 48) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (id < items && row < 48) L[row][col] = v[j];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
k_gdp_wy16_phase1(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpWy16Block* __restrict__ blocks,
    int T, int H, int num_chunks, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    using namespace nvcuda;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = c * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
    GdpWy16Block& z = blocks[(size_t)h * num_chunks + c];

    __shared__ union __align__(32) {
        __half s_QK_f16[64][144];
        __half s_V_f16[48][72];
    } u_qk;
    __shared__ union __align__(32) {
        float s_L[64][52];
        float s_tile[8][16][20];
    } u_l;
    __shared__ __align__(32) __half s_M_f16[48][56];
    __shared__ float  s_G[16][17];
    __shared__ float  s_beta[48];
    __shared__ float  s_g_tok[16];
    __shared__ float  s_red[8];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h = dt_bias[h];

    // Step 1: Load & L2-normalize K[0..47] and Q[48..63] into s_QK_f16 (8 rows/warp across 8 warps)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = wid * 8 + r;
        if (row < 48) {
            const int m = row / 3;
            const int u = row % 3;
            const int t = t0 + m;
            if (t < T) {
                const int64_t kh_idx = hh_outer
                    ? (((int64_t)t * 3 + u) * H + h)
                    : ((((int64_t)t * H + h) * 3) + u);
                const uint2 kb = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
                const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
                const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
                const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
                const float kinv = rsqrtf(ksq + 1e-6f);
                const __half2 h01 = __floats2half2_rn(k01.x * kinv, k01.y * kinv);
                const __half2 h23 = __floats2half2_rn(k23.x * kinv, k23.y * kinv);
                *reinterpret_cast<uint2*>(&u_qk.s_QK_f16[row][lane * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                if (lane == 0) {
                    s_beta[row] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));
                    if (u == 0) {
                        const float d_in = nc_bf16_to_f32_dev(__ldg(decay_raw + (int64_t)t * H + h)) + bias_h;
                        s_g_tok[m] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                    }
                }
            } else {
                *reinterpret_cast<uint2*>(&u_qk.s_QK_f16[row][lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) {
                    s_beta[row] = 0.0f;
                    if (u == 0) s_g_tok[m] = 1.0f;
                }
            }
        } else {
            const int m = row - 48;
            const int t = t0 + m;
            if (t < T) {
                const uint2 qb = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
                const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
                const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
                const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
                const float qinv = rsqrtf(qsq + 1e-6f);
                const __half2 h01 = __floats2half2_rn(q01.x * qinv, q01.y * qinv);
                const __half2 h23 = __floats2half2_rn(q23.x * qinv, q23.y * qinv);
                *reinterpret_cast<uint2*>(&u_qk.s_QK_f16[row][lane * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            } else {
                *reinterpret_cast<uint2*>(&u_qk.s_QK_f16[row][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // Compute cumulative decay table s_G[m][a]
    if (tid < 16) {
        float f = 1.0f;
        for (int j = tid; j >= 0; --j) {
            s_G[tid][j + 1] = f;
            f *= s_g_tok[j];
        }
        s_G[tid][0] = f;
        if (tid == 15) z.total_decay = f;
    }

    // Step 2: Gram[64, 48] = s_QK_f16[64, 128] * s_QK_f16[0..47, 128]^T across 8 warps (max 2 tiles/warp)
    {
        const int rb = wid & 3;
        if (wid < 4) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> g_acc[2];
            wmma::fill_fragment(g_acc[0], 0.0f);
            wmma::fill_fragment(g_acc[1], 0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
                wmma::load_matrix_sync(a_f, &u_qk.s_QK_f16[rb * 16][kb * 16], 144);
                wmma::load_matrix_sync(b0,  &u_qk.s_QK_f16[0][kb * 16], 144);
                wmma::load_matrix_sync(b1,  &u_qk.s_QK_f16[16][kb * 16], 144);
                wmma::mma_sync(g_acc[0], a_f, b0, g_acc[0]);
                wmma::mma_sync(g_acc[1], a_f, b1, g_acc[1]);
            }
            wmma::store_matrix_sync(&u_l.s_L[rb * 16][0],  g_acc[0], 52, wmma::mem_row_major);
            wmma::store_matrix_sync(&u_l.s_L[rb * 16][16], g_acc[1], 52, wmma::mem_row_major);
        } else {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> g_acc;
            wmma::fill_fragment(g_acc, 0.0f);
            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b2;
                wmma::load_matrix_sync(a_f, &u_qk.s_QK_f16[rb * 16][kb * 16], 144);
                wmma::load_matrix_sync(b2,  &u_qk.s_QK_f16[32][kb * 16], 144);
                wmma::mma_sync(g_acc, a_f, b2, g_acc);
            }
            wmma::store_matrix_sync(&u_l.s_L[rb * 16][32], g_acc, 52, wmma::mem_row_major);
        }
    }
    __syncthreads();

    // Step 3: Write R_q[16, 48] (vectorized half2) and form + invert 48x48 L in FP32
    for (int p2 = tid; p2 < 16 * 24; p2 += 256) {
        const int m = p2 / 24, j2 = (p2 % 24) * 2;
        const float r0 = ((j2 / 3) <= m) ? (s_G[m][j2 / 3 + 1] * u_l.s_L[48 + m][j2]) : 0.0f;
        const float r1 = (((j2 + 1) / 3) <= m) ? (s_G[m][(j2 + 1) / 3 + 1] * u_l.s_L[48 + m][j2 + 1]) : 0.0f;
        *reinterpret_cast<__half2*>(&z.R_q[m][j2]) = __floats2half2_rn(r0, r1);
    }
    for (int p = tid; p < 48 * 48; p += 256) {
        const int i = p / 48, j = p % 48;
        u_l.s_L[i][j] = (j == i)
            ? 1.0f
            : ((j < i) ? (s_beta[i] * u_l.s_L[i][j] * s_G[i / 3][j / 3 + 1]) : 0.0f);
    }
    __syncthreads();

    d_gdp_wy16_invert_256<1>(u_l.s_L);
    d_gdp_wy16_invert_256<2>(u_l.s_L);
    d_gdp_wy16_invert_256<4>(u_l.s_L);
    d_gdp_wy16_invert_256<8>(u_l.s_L);
    d_gdp_wy16_invert_256<16>(u_l.s_L);
    d_gdp_wy16_invert_256<32>(u_l.s_L);

    // M[i][j] = L^{-1}[i][j] * beta[j], dynamic scale m_scale -> s_M_f16[48][56]
    float m_amax = 0.0f;
    for (int p = tid; p < 48 * 48; p += 256) {
        const int i = p / 48, j = p % 48;
        const float mv = (j <= i) ? (u_l.s_L[i][j] * s_beta[j]) : 0.0f;
        u_l.s_L[i][j] = mv;
        m_amax = fmaxf(m_amax, fabsf(mv));
    }
    m_amax = warp_reduce_max(m_amax);
    if (lane == 0) s_red[wid] = m_amax;
    __syncthreads();
    m_amax = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                   fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));
    const float m_scale = (m_amax > 1e-12f) ? (m_amax * (1.0f / 16.0f)) : 1.0f;
    const float inv_m   = (m_amax > 1e-12f) ? (16.0f / m_amax) : 0.0f;
    if (tid == 0) z.w_scale = m_scale;
    for (int p = tid; p < 48 * 48; p += 256) {
        const int i = p / 48, j = p % 48;
        s_M_f16[i][j] = __float2half_rn(u_l.s_L[i][j] * inv_m);
    }

    // Step 4: Write R_k[48, 128], W_q[48..63, 128], convert s_QK_f16[0..47] -> -G[j/3][0]*K_hat (uint2 = 4 halfs)
    for (int p4 = tid; p4 < 48 * 32; p4 += 256) {
        const int j = p4 >> 5, c4 = (p4 & 31) << 2;
        const uint2 raw = *reinterpret_cast<const uint2*>(&u_qk.s_QK_f16[j][c4]);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float g_rk = s_G[15][j / 3 + 1];
        const float g_wk = -s_G[j / 3][0];
        const __half2 r01 = __floats2half2_rn(g_rk * k01.x, g_rk * k01.y);
        const __half2 r23 = __floats2half2_rn(g_rk * k23.x, g_rk * k23.y);
        *reinterpret_cast<uint2*>(&z.R_k[j][c4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&r01), *reinterpret_cast<const uint32_t*>(&r23));
        const __half2 w01 = __floats2half2_rn(g_wk * k01.x, g_wk * k01.y);
        const __half2 w23 = __floats2half2_rn(g_wk * k23.x, g_wk * k23.y);
        *reinterpret_cast<uint2*>(&u_qk.s_QK_f16[j][c4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&w01), *reinterpret_cast<const uint32_t*>(&w23));
    }
    for (int p4 = tid; p4 < 16 * 32; p4 += 256) {
        const int m = p4 >> 5, c4 = (p4 & 31) << 2;
        const uint2 raw = *reinterpret_cast<const uint2*>(&u_qk.s_QK_f16[48 + m][c4]);
        const float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float g0 = s_G[m][0];
        const __half2 o01 = __floats2half2_rn(g0 * q01.x, g0 * q01.y);
        const __half2 o23 = __floats2half2_rn(g0 * q23.x, g0 * q23.y);
        *reinterpret_cast<uint2*>(&z.W_q[48 + m][c4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
    }
    __syncthreads();

    // W_q[0..47, 0..127] = (M / m_scale) * (-G * K_hat): 8 warps = all 8 col-blocks in 1 pass per rb
    #pragma unroll
    for (int rb = 0; rb < 3; ++rb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_f;
        wmma::fill_fragment(c_f, 0.0f);
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
            wmma::load_matrix_sync(a_f, &s_M_f16[rb * 16][kb * 16], 56);
            wmma::load_matrix_sync(b_f, &u_qk.s_QK_f16[kb * 16][wid * 16], 144);
            wmma::mma_sync(c_f, a_f, b_f, c_f);
        }
        wmma::store_matrix_sync(&u_l.s_tile[wid][0][0], c_f, 20, wmma::mem_row_major);
        __syncwarp();
        // 32 lanes write 16x16 = 64 uint2 (4 halfs each) -> 2 uint2/lane
        #pragma unroll
        for (int q_it = 0; q_it < 2; ++q_it) {
            const int idx4 = q_it * 32 + lane; // 0..63
            const int r = idx4 >> 2;           // 0..15
            const int c4 = (idx4 & 3) << 2;    // 0, 4, 8, 12
            const __half2 h01 = __floats2half2_rn(u_l.s_tile[wid][r][c4],     u_l.s_tile[wid][r][c4 + 1]);
            const __half2 h23 = __floats2half2_rn(u_l.s_tile[wid][r][c4 + 2], u_l.s_tile[wid][r][c4 + 3]);
            *reinterpret_cast<uint2*>(&z.W_q[rb * 16 + r][wid * 16 + c4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        __syncwarp();
    }

    // Step 5: Load V[48, 64] directly into registers (six float2 per thread), scale -> s_V_f16
    float2 vreg[6];
    float v_amax = 0.0f;
    #pragma unroll
    for (int q_it = 0; q_it < 6; ++q_it) {
        const int p2 = q_it * 256 + tid; // 0..1535 = 48*32
        const int j = p2 >> 5, d2 = (p2 & 31) << 1;
        const int m = j / 3, u = j % 3, t = t0 + m;
        float2 vf = make_float2(0.0f, 0.0f);
        if (t < T) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * 3 + u) * H + h)
                : ((((int64_t)t * H + h) * 3) + u);
            vf = nc_bf162_to_f32x2_dev(__ldg(reinterpret_cast<const uint32_t*>(v + kh_idx * 64 + d2)));
        }
        vreg[q_it] = vf;
        v_amax = fmaxf(v_amax, fmaxf(fabsf(vf.x), fabsf(vf.y)));
    }
    v_amax = warp_reduce_max(v_amax);
    if (lane == 0) s_red[wid] = v_amax;
    __syncthreads();
    v_amax = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                   fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));
    const float v_scale = (v_amax > 1e-12f) ? (v_amax * (1.0f / 16.0f)) : 1.0f;
    const float inv_v   = (v_amax > 1e-12f) ? (16.0f / v_amax) : 0.0f;
    #pragma unroll
    for (int q_it = 0; q_it < 6; ++q_it) {
        const int p2 = q_it * 256 + tid;
        const int j = p2 >> 5, d2 = (p2 & 31) << 1;
        *reinterpret_cast<__half2*>(&u_qk.s_V_f16[j][d2]) =
            __floats2half2_rn(vreg[q_it].x * inv_v, vreg[q_it].y * inv_v);
    }
    __syncthreads();

    // U_0[48, 64] = (m_scale * v_scale) * WMMA(s_M_f16, s_V_f16): 12 tiles across 8 warps
    const float mv_scale = m_scale * v_scale;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tile = pass * 8 + wid;
        if (tile < 12) {
            const int rb = tile >> 2;
            const int cb = tile & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> u_f;
            wmma::fill_fragment(u_f, 0.0f);
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                wmma::load_matrix_sync(a_f, &s_M_f16[rb * 16][kb * 16], 56);
                wmma::load_matrix_sync(b_f, &u_qk.s_V_f16[kb * 16][cb * 16], 72);
                wmma::mma_sync(u_f, a_f, b_f, u_f);
            }
            #pragma unroll
            for (int e = 0; e < u_f.num_elements; ++e) u_f.x[e] *= mv_scale;
            wmma::store_matrix_sync(&z.U_0[rb * 16][cb * 16], u_f, 64, wmma::mem_row_major);
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 3)
k_gdp_wy16_phase2(
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    const GdpWy16Block* __restrict__ blocks,
    int T, int H, int num_chunks) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    using namespace nvcuda;
    const int h = blockIdx.x;
    const int dv_base = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7: each warp owns 1 16x16 tile of S[16, 128]
    const int lane = tid & 31;

    // Bank-conflict-padded SMEM + overlapped staging buffer for W_q / R_k
    __shared__ __align__(32) __half s_W_buf[64][144];
    __shared__ union __align__(32) {
        float s_S_f32[16][132];
        float s_UO_f32[128][20];
    } u_f32;
    __shared__ union __align__(32) {
        __half s_S_f16[16][144];
        __half s_U_f16[48][24];
    } u_f16;
    __shared__ __align__(32) __half s_Rq[16][56];
    __shared__ float  s_red[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128 + (int64_t)dv_base * 128;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
    wmma::load_matrix_sync(s_acc, head_state + wid * 16, 128, wmma::mem_row_major);

    const float q_scale = rsqrtf(128.0f);

    for (int c = 0; c < num_chunks; ++c) {
        const GdpWy16Block& z = blocks[(size_t)h * num_chunks + c];
        const int t0 = c * 16;

        // Overlap 1: Issue 4x uint4 (16 KB) prefetch of z.W_q BEFORE Step 1 SMEM work
        uint4 r_wq[4];
        #pragma unroll
        for (int q_it = 0; q_it < 4; ++q_it) {
            const int idx = q_it * 256 + tid; // 0..1023
            r_wq[q_it] = __ldg(reinterpret_cast<const uint4*>(&z.W_q[idx >> 4][(idx & 15) << 3]));
        }

        // 1. Dump state fragments to padded SMEM & dynamically scale to FP16
        wmma::store_matrix_sync(&u_f32.s_S_f32[0][wid * 16], s_acc, 132, wmma::mem_row_major);
        __syncthreads();

        float s_amax = 0.0f;
        float4 sv_reg[2];
        #pragma unroll
        for (int q_it = 0; q_it < 2; ++q_it) {
            const int id4 = q_it * 256 + tid; // 0..511 = 16*32 float4s
            const int r = id4 >> 5, k4 = (id4 & 31) << 2;
            const float4 sv = *reinterpret_cast<const float4*>(&u_f32.s_S_f32[r][k4]);
            sv_reg[q_it] = sv;
            s_amax = fmaxf(s_amax, fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w))));
        }
        s_amax = warp_reduce_max(s_amax);
        if (lane == 0) s_red[wid] = s_amax;
        __syncthreads();
        s_amax = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                       fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));
        const float s_scale = (s_amax > 1e-12f) ? (s_amax * (1.0f / 16.0f)) : 1.0f;
        const float inv_s   = (s_amax > 1e-12f) ? (16.0f / s_amax) : 0.0f;

        if (s_amax > 1e-12f) {
            #pragma unroll
            for (int q_it = 0; q_it < 2; ++q_it) {
                const int id4 = q_it * 256 + tid;
                const int r = id4 >> 5, k4 = (id4 & 31) << 2;
                const __half2 h01 = __floats2half2_rn(sv_reg[q_it].x * inv_s, sv_reg[q_it].y * inv_s);
                const __half2 h23 = __floats2half2_rn(sv_reg[q_it].z * inv_s, sv_reg[q_it].w * inv_s);
                *reinterpret_cast<uint2*>(&u_f16.s_S_f16[r][k4]) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            #pragma unroll
            for (int q_it = 0; q_it < 4; ++q_it) {
                const int idx = q_it * 256 + tid;
                *reinterpret_cast<uint4*>(&s_W_buf[idx >> 4][(idx & 15) << 3]) = r_wq[q_it];
            }
        }
        __syncthreads();

        // 2. [U_delta(48,16); O_base(16,16)] = W_q[64, 128] * S_f16[16, 128]^T (8 warps = 4 row-blks x 2 K-halves)
        {
            const int rb = wid & 3;
            const int kh = wid >> 2; // 0 or 1
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> uo_f;
            wmma::fill_fragment(uo_f, 0.0f);
            if (s_amax > 1e-12f) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const int k_off = (kh * 4 + kb) * 16;
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
                    wmma::load_matrix_sync(a_f, &s_W_buf[rb * 16][k_off], 144);
                    wmma::load_matrix_sync(b_f, &u_f16.s_S_f16[0][k_off], 144);
                    wmma::mma_sync(uo_f, a_f, b_f, uo_f);
                }
                const float scale_uo = (rb < 3) ? (z.w_scale * s_scale) : s_scale;
                #pragma unroll
                for (int e = 0; e < uo_f.num_elements; ++e) uo_f.x[e] *= scale_uo;
            }
            wmma::store_matrix_sync(&u_f32.s_UO_f32[kh * 64 + rb * 16][0], uo_f, 20, wmma::mem_row_major);
        }

        // Overlap 2: Issue 3x uint4 (12 KB) prefetch of z.R_k + 1x uint4 of z.R_q BEFORE Step 3
        uint4 r_rk[3];
        #pragma unroll
        for (int q_it = 0; q_it < 3; ++q_it) {
            const int idx = q_it * 256 + tid; // 0..767
            r_rk[q_it] = __ldg(reinterpret_cast<const uint4*>(&z.R_k[idx >> 4][(idx & 15) << 3]));
        }
        uint4 r_rq;
        if (tid < 96) {
            r_rq = __ldg(reinterpret_cast<const uint4*>(&z.R_q[tid / 6][(tid % 6) * 8]));
        }
        __syncthreads();

        // 3. Reduce K-halves of s_UO_f32, add z.U_0 to rows 0..47, compute u_amax, write s_U_f16 + s_W_buf(R_k) + s_Rq
        float u_amax = 0.0f;
        float ureg[3];
        #pragma unroll
        for (int q_it = 0; q_it < 3; ++q_it) {
            const int p = q_it * 256 + tid; // 0..767 = 48*16
            const int j = p >> 4, d = p & 15;
            const float uv = u_f32.s_UO_f32[j][d] + u_f32.s_UO_f32[64 + j][d] + __ldg(&z.U_0[j][dv_base + d]);
            ureg[q_it] = uv;
            u_amax = fmaxf(u_amax, fabsf(uv));
        }
        // Reduce O_base rows 48..63 (256 floats -> 1 float/thread)
        {
            const int m = tid >> 4, d = tid & 15;
            u_f32.s_UO_f32[48 + m][d] = u_f32.s_UO_f32[48 + m][d] + u_f32.s_UO_f32[112 + m][d];
        }
        u_amax = warp_reduce_max(u_amax);
        if (lane == 0) s_red[wid] = u_amax;
        __syncthreads();
        u_amax = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                       fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));
        const float u_scale = (u_amax > 1e-12f) ? (u_amax * (1.0f / 16.0f)) : 1.0f;
        const float inv_u   = (u_amax > 1e-12f) ? (16.0f / u_amax) : 0.0f;

        if (u_amax > 1e-12f) {
            #pragma unroll
            for (int q_it = 0; q_it < 3; ++q_it) {
                const int p = q_it * 256 + tid;
                const int j = p >> 4, d = p & 15;
                u_f16.s_U_f16[j][d] = __float2half_rn(ureg[q_it] * inv_u);
            }
            #pragma unroll
            for (int q_it = 0; q_it < 3; ++q_it) {
                const int idx = q_it * 256 + tid;
                *reinterpret_cast<uint4*>(&s_W_buf[idx >> 4][(idx & 15) << 3]) = r_rk[q_it];
            }
            if (tid < 96) {
                *reinterpret_cast<uint4*>(&s_Rq[tid / 6][(tid % 6) * 8]) = r_rq;
            }
        }
        __syncthreads();

        // 4. O_intra (warp 0) + 5. State update s_acc = dec*s_acc + u_scale*(U_f16^T * R_k) (8 warps)
        const float dec = z.total_decay;
        if (u_amax > 1e-12f) {
            if (wid == 0) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_f;
                wmma::fill_fragment(o_f, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < 3; ++kb) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                    wmma::load_matrix_sync(a_f, &s_Rq[0][kb * 16], 56);
                    wmma::load_matrix_sync(b_f, &u_f16.s_U_f16[kb * 16][0], 24);
                    wmma::mma_sync(o_f, a_f, b_f, o_f);
                }
                #pragma unroll
                for (int e = 0; e < o_f.num_elements; ++e) o_f.x[e] *= u_scale;
                wmma::store_matrix_sync(&u_f32.s_UO_f32[0][0], o_f, 20, wmma::mem_row_major);
            }
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> d_f;
                wmma::fill_fragment(d_f, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < 3; ++kb) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                    wmma::load_matrix_sync(a_f, &u_f16.s_U_f16[kb * 16][0], 24);
                    wmma::load_matrix_sync(b_f, &s_W_buf[kb * 16][wid * 16], 144);
                    wmma::mma_sync(d_f, a_f, b_f, d_f);
                }
                #pragma unroll
                for (int e = 0; e < s_acc.num_elements; ++e) {
                    s_acc.x[e] = fmaf(u_scale, d_f.x[e], dec * s_acc.x[e]);
                }
            }
        } else {
            if (wid == 0) {
                #pragma unroll
                for (int q_it = 0; q_it < 8; ++q_it) {
                    const int p = q_it * 32 + lane;
                    u_f32.s_UO_f32[p >> 4][p & 15] = 0.0f;
                }
            }
            #pragma unroll
            for (int e = 0; e < s_acc.num_elements; ++e) s_acc.x[e] *= dec;
        }
        __syncthreads();

        // 6. Combine O_base + O_intra, apply rsqrt(128), write BF16 out (128 pairs across threads 0..127)
        if (tid < 128) {
            const int m = tid >> 3;
            const int d2 = (tid & 7) << 1;
            if (t0 + m < T) {
                const float o0 = (u_f32.s_UO_f32[48 + m][d2]     + u_f32.s_UO_f32[m][d2])     * q_scale;
                const float o1 = (u_f32.s_UO_f32[48 + m][d2 + 1] + u_f32.s_UO_f32[m][d2 + 1]) * q_scale;
                *reinterpret_cast<uint32_t*>(out + ((int64_t)(t0 + m) * H + h) * 64 + dv_base + d2) =
                    nc_f32x2_to_bf162_bits(o0, o1);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(head_state + wid * 16, s_acc, 128, wmma::mem_row_major);
#endif
}

static bool nc_gdp_wy16_volta_prefill(void* workspace, size_t workspace_bytes,
                                      const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                      const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                                      const float* A_log, const float* dt_bias,
                                      float* ssm_state, __nv_bfloat16* out,
                                      int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                                      bool neg_exp_a_prebaked, bool hh_outer) {
    if (!workspace || T <= 0 || n_heads <= 0) return false;
    if ((uintptr_t)workspace % alignof(GdpWy16Block) || (uintptr_t)ssm_state % 32u) return false;
    if ((((uintptr_t)q | (uintptr_t)k) & 7u) != 0u) return false;
    if ((((uintptr_t)v | (uintptr_t)out) & 3u) != 0u) return false;

    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWy16Block);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 16;

    static thread_local uint32_t carved_mask = 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
    if ((carved_mask & (1u << dev)) == 0u) {
        // A lower PTX target JITed for SM70 would have empty device bodies.
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, k_gdp_wy16_phase1) != cudaSuccess ||
            attr.ptxVersion != 70) return false;
        if (cudaFuncSetAttribute(k_gdp_wy16_phase1, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess ||
            cudaFuncSetAttribute(k_gdp_wy16_phase2, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
            return false;
        std::fprintf(stderr, "[nc] SM70 GDP WY-16 selected on device %d (T=%d, workspace=%zu)\n",
                     dev, T, workspace_bytes);
        carved_mask |= (1u << dev);
    }

    GdpWy16Block* blocks = static_cast<GdpWy16Block*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int num_chunks = (sub_T + 15) / 16;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        k_gdp_wy16_phase1<<<dim3(num_chunks, n_heads), 256, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, num_chunks, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        k_gdp_wy16_phase2<<<dim3(n_heads, 4), 256, 0, stream>>>(
            ssm_state, o_sub, blocks, sub_T, n_heads, num_chunks);
    }
    return true;
}
