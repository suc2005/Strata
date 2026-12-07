// Included by q4_engine.cu in the CUDA build. Each card sees a slab table
// containing only its own experts; the existing kernels skip null entries.
struct ExpertParallel {
    int primary, peer;
    bool decode;
    bool eager_windows = false;   // preserve MTP eligibility when full EP turns off target graph capture
    cudaStream_t stream = nullptr;
    cudaEvent_t routed = nullptr, done = nullptr;
    const uint8_t **local = nullptr, **remote = nullptr;
    ExpertDesc* desc = nullptr;
    int* idx = nullptr;
    float *xr = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    MoeScratch scratch;
    std::vector<ExpertCodes> local_codes, peer_codes;

    ExpertParallel(int primary, int peer, bool decode) : primary(primary), peer(peer), decode(decode) {}

    ~ExpertParallel() {
        cudaSetDevice(primary);
        if (routed) cudaEventDestroy(routed);
        cudaFree(local);
        if (cudaSetDevice(peer) == cudaSuccess) {
            if (stream) cudaStreamSynchronize(stream);
            gpu::grouped_free(scratch.gw);
            cudaFree(remote); cudaFree(desc); cudaFree(idx);
            cudaFree(xr); cudaFree(gu); cudaFree(act); cudaFree(ye);
            if (done) cudaEventDestroy(done);
            if (stream) cudaStreamDestroy(stream);
        }
        cudaSetDevice(primary);
    }

    bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) {
        // The output gather needs primary -> peer reads. Activation copies also
        // require a P2P-capable return direction to avoid host staging.
        int can_copy = 0;
        if (!cu_ok(cudaDeviceCanAccessPeer(&can_copy, peer, primary), "EP reverse P2P query", err)) return false;
        if (!can_copy) { err = "expert parallel requires bidirectional CUDA P2P"; return false; }
        const size_t n = m.experts.size(), rows = opt.max_tokens, pairs = rows * m.cfg.top_k;
        std::vector<const uint8_t*> a(n), b(n, nullptr);
        if (!cu_ok(cudaMemcpy(a.data(), m.d_slab_ptrs, n * sizeof(void*), cudaMemcpyDeviceToHost), "EP slab table", err)) return false;
        local_codes.resize(m.cfg.n_layers);
        peer_codes.resize(m.cfg.n_layers);
        for (size_t k = 0; k < n; ++k) {
            const bool on_peer = m.expert_on_peer[k];
            if (on_peer) std::swap(a[k], b[k]);
            ExpertCodes& codes = (on_peer ? peer_codes : local_codes)[k / m.cfg.n_exp];
            codes.gu |= 1u << m.experts[k].gu_code;
            codes.dn |= 1u << m.experts[k].dn_code;
        }
        if (!dalloc(&local, n, "EP primary table", err) ||
            !cu_ok(cudaMemcpy(local, a.data(), n * sizeof(void*), cudaMemcpyHostToDevice), "EP primary slabs", err) ||
            !cu_ok(cudaEventCreateWithFlags(&routed, cudaEventDisableTiming), "EP route event", err) ||
            !cu_ok(cudaSetDevice(peer), "EP peer device", err)) return false;
        const bool ok = dalloc(&remote, n, "EP peer table", err) && dalloc(&desc, n, "EP descriptors", err) &&
            cu_ok(cudaMemcpy(remote, b.data(), n * sizeof(void*), cudaMemcpyHostToDevice), "EP peer slabs", err) &&
            cu_ok(cudaMemcpy(desc, m.experts.data(), n * sizeof(*desc), cudaMemcpyHostToDevice), "EP descriptors", err) &&
            dalloc(&idx, pairs, "EP route", err) && dalloc(&xr, rows * m.cfg.D, "EP input", err) &&
            dalloc(&gu, pairs * 2 * m.cfg.I_moe, "EP gate/up", err) && dalloc(&act, pairs * m.cfg.I_moe, "EP activation", err) &&
            dalloc(&ye, pairs * m.cfg.D, "EP output", err) &&
            cu_ok(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "EP completion event", err) &&
            cu_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "EP stream", err) &&
            gpu::grouped_alloc(scratch.gw, pairs, m.cfg.n_exp) && gpu::moe_init();
        if (!ok && err.empty()) err = "EP peer grouped workspace or codebook allocation failed";
        scratch.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(peer);
        scratch.tc_mode = opt.moe_tc_mode;
        scratch.tc_min_n = opt.moe_tc_min_tokens;
        return cu_ok(cudaSetDevice(primary), "EP restore primary", err) && ok;
    }
};

// Pull just the peer-owned result rows over UVA, preserving the original slot
// positions and the exact top-k accumulation order in moe_merge.
__global__ void ep_collect(float* ye, const float* peer_ye, const int* idx,
                           const uint8_t* const* local, int width) {
    const int p = blockIdx.x;
    if (local[idx[p]]) return;
    const size_t base = static_cast<size_t>(p) * width;
    for (int d = threadIdx.x; d < width; d += blockDim.x) ye[base + d] = peer_ye[base + d];
}

bool ep_routed(ExpertParallel& ep, const GpuModel& m, MoeScratch& scratch, int grouped_min,
               int il, int n, const int* idx, const float* xr, float* gu, float* act,
               float* ye, cudaStream_t s, std::string& err) {
    const int pairs = n * m.cfg.top_k;
    if (!cu_ok(cudaEventRecord(ep.routed, s), "EP record router", err) ||
        !cu_ok(cudaSetDevice(ep.peer), "EP switch to peer", err)) return false;
    bool ok = cu_ok(cudaStreamWaitEvent(ep.stream, ep.routed, 0), "EP wait router", err) &&
        cu_ok(cudaMemcpyPeerAsync(ep.idx, ep.peer, idx, ep.primary, pairs * sizeof(int), ep.stream), "EP copy routes", err) &&
        cu_ok(cudaMemcpyPeerAsync(ep.xr, ep.peer, xr, ep.primary, size_t(n) * m.cfg.D * sizeof(float), ep.stream), "EP copy inputs", err);
    if (ok) {
        ok = moe_routed(m, ep.scratch, grouped_min, il, n, ep.idx, ep.xr, ep.gu, ep.act, ep.ye, ep.stream, ep.remote, nullptr, nullptr, false, ep.desc, ep.peer_codes[il]) &&
             cu_ok(cudaGetLastError(), "EP peer expert launch", err) &&
             cu_ok(cudaEventRecord(ep.done, ep.stream), "EP record experts", err);
    }
    if (!cu_ok(cudaSetDevice(ep.primary), "EP restore primary", err) || !ok) return false;
    if (!moe_routed(m, scratch, grouped_min, il, n, idx, xr, gu, act, ye, s, ep.local, nullptr, nullptr, false, m.d_experts, ep.local_codes[il]) ||
        !cu_ok(cudaStreamWaitEvent(s, ep.done, 0), "EP wait experts", err)) return false;
    ep_collect<<<pairs, 256, 0, s>>>(ye, ep.ye, idx, ep.local + il * m.cfg.n_exp, m.cfg.D);
    return cu_ok(cudaGetLastError(), "EP collect", err);
}
