// Token sampling: greedy argmax (ties -> lowest index, like llama.cpp) and temperature /
// top-k / top-p sampling for the interactive modes.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace llm {

// Index of the largest logit; the lowest index wins ties.
int32_t argmax_token(const float* logits, int n);

struct SamplerParams {
    float temperature = 0.0f;  // <= 0 selects greedy decoding
    int top_k = 40;            // 0 disables
    float top_p = 0.95f;       // >= 1 disables
    float repeat_penalty = 1.0f;
    uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(const SamplerParams& p);
    // `recent` are the token ids that the repetition penalty applies to.
    int32_t sample(const float* logits, int n, const std::vector<int32_t>& recent);

private:
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int32_t>> cand_;
};

}  // namespace llm
