#include "llm/sampler.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace llm {

int32_t argmax_token(const float* logits, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

Sampler::Sampler(const SamplerParams& p)
    : p_(p), rng_(p.seed != SamplerParams::kRandomSeed ? p.seed : static_cast<uint64_t>(std::random_device{}())) {}

int32_t Sampler::sample(const float* logits, int n, const std::vector<int32_t>& recent) {
    if (p_.temperature <= 0.0f && p_.repeat_penalty == 1.0f) return argmax_token(logits, n);

    cand_.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) cand_[static_cast<size_t>(i)] = {logits[i], i};
    if (p_.repeat_penalty != 1.0f && p_.repeat_last_n != 0 && !recent.empty()) {
        size_t first = 0;
        if (p_.repeat_last_n > 0 && recent.size() > static_cast<size_t>(p_.repeat_last_n)) first = recent.size() - static_cast<size_t>(p_.repeat_last_n);
        // each distinct token is penalised once, however often it occurs in the window
        window_.assign(recent.begin() + static_cast<std::ptrdiff_t>(first), recent.end());
        std::sort(window_.begin(), window_.end());
        window_.erase(std::unique(window_.begin(), window_.end()), window_.end());
        for (int32_t id : window_) {
            if (id < 0 || id >= n) continue;
            float& l = cand_[static_cast<size_t>(id)].first;
            l = l > 0.0f ? l / p_.repeat_penalty : l * p_.repeat_penalty;
        }
    }
    if (p_.temperature <= 0.0f) {
        return std::max_element(cand_.begin(), cand_.end(), [](const auto& a, const auto& b) {
                   return a.first < b.first || (a.first == b.first && a.second > b.second);
               })->second;
    }
    size_t keep = cand_.size();
    if (p_.top_k > 0 && static_cast<size_t>(p_.top_k) < keep) keep = static_cast<size_t>(p_.top_k);
    std::partial_sort(cand_.begin(), cand_.begin() + static_cast<std::ptrdiff_t>(keep), cand_.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    cand_.resize(keep);

    const float mx = cand_[0].first;
    std::vector<double> prob(keep);
    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        prob[i] = std::exp(static_cast<double>(cand_[i].first - mx) / p_.temperature);
        sum += prob[i];
    }
    for (double& v : prob) v /= sum;
    if (p_.top_p < 1.0f) {
        double acc = 0.0;
        size_t cut = keep;
        for (size_t i = 0; i < keep; ++i) {
            acc += prob[i];
            if (acc >= p_.top_p) {
                cut = i + 1;
                break;
            }
        }
        keep = cut;
        double s2 = 0.0;
        for (size_t i = 0; i < keep; ++i) s2 += prob[i];
        for (size_t i = 0; i < keep; ++i) prob[i] /= s2;
    }
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng_), acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += prob[i];
        if (r < acc) return cand_[i].second;
    }
    return cand_[keep - 1].second;
}

}  // namespace llm
