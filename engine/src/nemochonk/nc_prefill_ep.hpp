// Host-side scheduling of whole cold experts in a two-stage pipeline.
#pragma once

#include <algorithm>

namespace strata::nemochonk {

struct NcPrefillEpBatch {
    bool helper;
    int count;
};

// A free ring slot reflects both DMA time and the actual routed group sizes.
// When both are busy, wait for the helper: the owner also runs the mixer,
// shared FFN and resident experts. Alternate if both are free.
inline NcPrefillEpBatch nc_prefill_ep_batch(int remaining, int capacity, bool owner_ready,
                                             bool helper_ready, bool prefer_helper) {
    const bool both = owner_ready && helper_ready;
    const bool helper = both ? prefer_helper : !owner_ready;
    // Don't send a short, ready pair of queues a full batch and a tiny tail.
    const int limit = both ? (remaining + 1) / 2 : remaining;
    return {helper, std::min(capacity, limit)};
}

}  // namespace strata::nemochonk
