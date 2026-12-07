// Hardware integration test. Pass MODEL.strata PLE.gguf PRIMARY PEER PRIMARY_EXPERT_GiB.
// ID-ordered placement deliberately gives whole layers to each card.
#include "q4_engine.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

using namespace strata::q4lite;

struct Observation {
    std::vector<float> moe, logits;
    std::vector<int> greedy;
    int local_only = 0, peer_only = 0, mixed = 0;
};

static bool sample(Q4Engine& engine, const GpuModel& model, Observation& out, std::string& err) {
    engine.reset();
    std::vector<int> ids(64);
    std::iota(ids.begin(), ids.end(), 100);
    for (int step = 0; step < 5; ++step) {
        std::vector<float> logits;
        if (!engine.forward(ids.data(), ids.size(), 1, &logits, err)) return false;
        const auto& tensors = engine.captures();
        for (int layer = 0; layer < model.cfg.n_layers; ++layer) {
            const auto key = "L" + std::to_string(layer);
            const auto& y = tensors.at(key + ".moe_y");
            out.moe.insert(out.moe.end(), y.begin(), y.end());
            const auto& route = tensors.at(key + ".route_idx");
            int peers = 0;
            for (float e : route) peers += model.expert_on_peer[layer * model.cfg.n_exp + static_cast<int>(e)];
            if (!peers) ++out.local_only;
            else if (peers == static_cast<int>(route.size())) ++out.peer_only;
            else ++out.mixed;
        }
        const int next = std::max_element(logits.begin(), logits.end()) - logits.begin();
        out.logits.insert(out.logits.end(), logits.begin(), logits.end());
        out.greedy.push_back(next);
        ids.assign(1, next);
    }
    engine.reset();
    return true;
}

static bool compare(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return false;
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    std::printf("%s values=%zu max_abs=%.9g\n", name, a.size(), worst);
    return worst <= 1e-4;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: q4_expert_parallel_test MODEL PLE PRIMARY PEER PRIMARY_EXPERT_GiB\n");
        return 2;
    }
    Q4File file;
    GpuModel model;
    LoadOptions load;
    load.device = std::stoi(argv[3]);
    load.load_experts = false;
    EngineOptions opt;
    opt.device = load.device;
    opt.max_tokens = 64;
    opt.max_ctx = 128;
    opt.logits_rows = 4;
    opt.capture = true;
    strata::kernels::PleTable ple;
    strata::kernels::PleIoOptions io;
    io.mode = strata::kernels::PleIo::Mmap;
    Q4Engine engine;
    ExpertPlan plan;
    plan.peer_device = std::stoi(argv[4]);
    plan.vram_budget = std::stod(argv[5]) * (1ULL << 30);
    Observation baseline, parallel;
    std::string err;
    if (!file.open(argv[1], err) || !model.load(file, load, err) || !ple.open(argv[2], err, io) ||
        !engine.init(model, opt, &ple, err) || !model.load_experts(file, plan, err) ||
        !model.experts_peer || !sample(engine, model, baseline, err)) {
        std::fprintf(stderr, "reference run failed: %s\n", err.c_str());
        return 1;
    }
    const bool had_windows = engine.window_ok(3);
    if (!engine.enable_expert_parallel(true, err) || engine.window_ok(3) != had_windows ||
        !sample(engine, model, parallel, err)) {
        std::fprintf(stderr, "integration run failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("greedy_equal=%d local_only=%d peer_only=%d mixed=%d\n", baseline.greedy == parallel.greedy,
                parallel.local_only, parallel.peer_only, parallel.mixed);
    const bool y = compare("MoE", baseline.moe, parallel.moe);
    const bool z = compare("logits", baseline.logits, parallel.logits);
    return y && z && baseline.greedy == parallel.greedy && parallel.local_only && parallel.peer_only ? 0 : 1;
}
