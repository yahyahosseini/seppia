#include "models/qwen4/moe_host.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace seppia::models::qwen4::moe_host {
namespace {

std::size_t max_pinned_moe_bytes() noexcept {
    if (const char* env = std::getenv("SEPPIA_MAX_PINNED_MOE_GB"); env && *env) {
        const double gb = std::atof(env);
        if (gb > 0.0) return static_cast<std::size_t>(gb * static_cast<double>(std::size_t{1} << 30));
    }
#ifdef _WIN32
    // Windows WDDM caps cudaHostAlloc at ~50% of physical RAM (~15.8 GiB on 32 GiB hosts).
    // Keep enough layers 100% resident in VRAM (0 pinned host RAM) so total pinned MoE
    // backup stays safely under 11 GiB.
    return std::size_t{11} << 30;
#else
    return 0;
#endif
}

std::size_t offload_target(std::span<const std::size_t> expert_bytes, std::size_t resident_bytes,
                           std::size_t budget_bytes,
                           std::optional<std::size_t> host_request_bytes) {
    if (host_request_bytes.has_value()) return *host_request_bytes;
    if (budget_bytes == 0) return 0;
    const std::size_t need =
        std::accumulate(expert_bytes.begin(), expert_bytes.end(), resident_bytes);
    return need > budget_bytes ? need - budget_bytes : 0;
}

std::size_t per_expert(std::size_t layer_bytes, int experts) noexcept {
    const auto e = static_cast<std::size_t>(experts);
    return (layer_bytes + e - 1) / e;
}

}  // namespace

Plan plan(std::span<const std::size_t> expert_bytes, int experts, int min_slots,
          std::size_t resident_bytes, std::size_t budget_bytes,
          std::optional<std::size_t> host_request_bytes) {
    Plan p;
    p.experts = experts;
    p.slots.assign(expert_bytes.size(), experts);
    const std::size_t target =
        offload_target(expert_bytes, resident_bytes, budget_bytes, host_request_bytes);
    if (target == 0 || experts <= 1) return p;

    std::size_t total = 0;
    for (const std::size_t b : expert_bytes) total += b;
    if (total == 0) return p;

    const std::size_t keep = total > target ? total - target : 0;
    const std::size_t pinned_cap = max_pinned_moe_bytes();

    // Determine how many leading layers stay 100% resident in VRAM (0 bytes pinned host RAM)
    // so the remaining offloaded/cached layers fit within pinned_cap.
    std::size_t full_layers = 0;
    std::size_t full_vram = 0;
    if (pinned_cap > 0 && total > pinned_cap) {
        std::size_t remaining_total = total;
        for (std::size_t i = 0; i < expert_bytes.size() && remaining_total > pinned_cap; ++i) {
            if (full_vram + expert_bytes[i] > keep) break;
            full_vram += expert_bytes[i];
            remaining_total -= expert_bytes[i];
            ++full_layers;
        }
    }

    std::size_t rem_per_slot_sum = 0;
    for (std::size_t i = full_layers; i < expert_bytes.size(); ++i) {
        if (expert_bytes[i] > 0) rem_per_slot_sum += per_expert(expert_bytes[i], experts);
    }
    if (rem_per_slot_sum == 0) return p;

    const std::size_t rem_keep = keep > full_vram ? keep - full_vram : 0;
    const int uniform = static_cast<int>(
        std::min<std::size_t>(rem_keep / rem_per_slot_sum, static_cast<std::size_t>(experts - 1)));
    const int floor_slots = std::clamp(min_slots, 1, experts - 1);

    std::size_t kept = 0;
    for (std::size_t i = full_layers; i < expert_bytes.size(); ++i) {
        const std::size_t b = expert_bytes[i];
        if (b == 0) continue;
        const std::size_t slot_bytes = per_expert(b, experts);
        int s = uniform;
        if (uniform < floor_slots) {
            const std::size_t cost = static_cast<std::size_t>(floor_slots) * slot_bytes;
            s = kept + cost <= rem_keep ? floor_slots : 0;
        }
        p.slots[i] = s;
        const std::size_t pool = static_cast<std::size_t>(s) * slot_bytes;
        kept += pool;
        p.host_bytes += b > pool ? b - pool : 0;
        if (s == 0) {
            ++p.host_layers;
        } else {
            ++p.cache_layers;
        }
    }
    return p;
}

}  // namespace seppia::models::qwen4::moe_host
