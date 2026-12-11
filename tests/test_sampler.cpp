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
