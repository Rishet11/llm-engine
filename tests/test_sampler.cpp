#include <vector>

#include "llm/sampler.h"
#include "test_util.h"

using namespace llm;

namespace {
std::vector<float> logits_with(std::initializer_list<std::pair<int, float>> kv, int n = 16, float fill = 0.0f) {
    std::vector<float> l(static_cast<size_t>(n), fill);
    for (auto& p : kv) l[static_cast<size_t>(p.first)] = p.second;
    return l;
}
}  // namespace

TEST(argmax_lowest_index_wins_ties) {
    const auto l = logits_with({{2, 5.0f}, {9, 5.0f}});
    CHECK_EQ(argmax_token(l.data(), static_cast<int>(l.size())), 2);
}

TEST(repeat_penalty_is_applied_once_per_distinct_token) {
    // token 5 occurs ten times in the history; a per-occurrence penalty would divide 8 by 1.5^10 and pick token 7
    const auto l = logits_with({{5, 8.0f}, {7, 5.0f}});
    SamplerParams p;
    p.repeat_penalty = 1.5f;
    Sampler s(p);
    const std::vector<int32_t> hist(10, 5);
    CHECK_EQ(s.sample(l.data(), static_cast<int>(l.size()), hist), 5);   // 8 / 1.5 = 5.33 > 5
    p.repeat_penalty = 2.0f;
    Sampler s2(p);
    CHECK_EQ(s2.sample(l.data(), static_cast<int>(l.size()), hist), 7);  // 8 / 2 = 4 < 5
}

TEST(repeat_penalty_multiplies_negative_logits) {
    const auto l = logits_with({{1, -1.0f}, {2, -1.5f}}, 4, -10.0f);
    SamplerParams p;
    p.repeat_penalty = 2.0f;
    Sampler s(p);
    CHECK_EQ(s.sample(l.data(), 4, {1}), 2);  // -1 * 2 = -2 < -1.5
}

TEST(repeat_penalty_window) {
    const auto l = logits_with({{5, 8.0f}, {7, 5.0f}});
    SamplerParams p;
    p.repeat_penalty = 2.0f;
    p.repeat_last_n = 3;
    // token 5 is only in the history before the window: not penalised
    std::vector<int32_t> hist = {5, 1, 2, 3, 4};
    Sampler s(p);
    CHECK_EQ(s.sample(l.data(), static_cast<int>(l.size()), hist), 5);
    hist = {1, 2, 5};  // inside the window
    CHECK_EQ(s.sample(l.data(), static_cast<int>(l.size()), hist), 7);
    // last_n = 0 disables the penalty, last_n < 0 uses the whole history
    p.repeat_last_n = 0;
    Sampler s0(p);
    CHECK_EQ(s0.sample(l.data(), static_cast<int>(l.size()), hist), 5);
    p.repeat_last_n = -1;
    Sampler sall(p);
    hist = {5, 1, 2, 3, 4};
    CHECK_EQ(sall.sample(l.data(), static_cast<int>(l.size()), hist), 7);
}

TEST(fixed_seed_is_reproducible_including_zero) {
    const auto l = logits_with({{0, 1.0f}, {1, 1.0f}, {2, 1.0f}, {3, 1.0f}}, 4, 0.0f);
    for (uint64_t seed : {uint64_t{0}, uint64_t{1}, uint64_t{12345}}) {
        SamplerParams p;
        p.temperature = 1.0f;
        p.top_k = 0;
        p.top_p = 1.0f;
        p.seed = seed;
        Sampler a(p), b(p);
        std::vector<int32_t> xa, xb;
        for (int i = 0; i < 64; ++i) {
            xa.push_back(a.sample(l.data(), 4, {}));
            xb.push_back(b.sample(l.data(), 4, {}));
        }
        CHECK(xa == xb);
    }
    // seed 0 is a real seed: it differs from seed 1 (the draws are 64 four-way choices, so a collision is 2^-128)
    SamplerParams p0, p1;
    p0.temperature = p1.temperature = 1.0f;
    p0.top_k = p1.top_k = 0;
    p0.top_p = p1.top_p = 1.0f;
    p0.seed = 0;
    p1.seed = 1;
    Sampler a(p0), b(p1);
    bool differs = false;
    for (int i = 0; i < 64; ++i) differs |= a.sample(l.data(), 4, {}) != b.sample(l.data(), 4, {});
    CHECK(differs);
}

TEST_MAIN()
