# Correctness

How the engine is checked against llama.cpp and HuggingFace, and what the unit tests cover. The same comparisons, regenerated from `results/verification.json`, are in [BENCHMARKS.md](BENCHMARKS.md). Paths in code font are relative to the repository root.

## Verification against llama.cpp and HuggingFace

All numbers below are from this repository on the machine described in [BENCHMARKS.md](BENCHMARKS.md).

**Greedy token match vs llama.cpp** (`scripts/compare_tokens.py`, 20 prompts x 32 generated tokens, prompt evaluated
one token at a time on both sides, flash-attention off, F16 KV cache, llama.cpp v1.1.1; a prompt counts only if all
32 tokens are identical):

| model | F32 | F16 | Q8_0 | Q4_0 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 20/20 | 20/20 | 20/20 | 20/20 |
| Llama-3.2-1B-Instruct | 20/20 | 20/20 | 20/20 | 20/20 |

Without the Q4_0 repack the Q4_0 rows would read 12/20 (Qwen) and 17/20 (Llama): the mismatches there were
near-ties (top-1/top-2 gap 0.01-0.2) flipped by a different float summation order, not bugs.
For Q8_0 and Q4_0 the logits are not merely argmax-equal but bit-identical to llama.cpp's token-by-token path
(max-abs difference 0.0 on every position of the 20 prompts, n=1 path, f16 KV cache; see the logit table in
[BENCHMARKS.md](BENCHMARKS.md)).

**F32 logits vs HuggingFace fp32** (`scripts/compare_logits.py`, F32 weights and F32 KV cache, all positions of the
20 prompts, 719 resp. 673 positions; target <= 1e-3):

| model | max-abs error | top-1 agreement |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 3.0e-4 | 719/719 |
| Llama-3.2-1B-Instruct | 9.0e-5 | 673/673 |

**Perplexity** (WikiText-2 raw test, `-c 512`, first 40 chunks = 10,200 scored tokens, algorithm of
`llama-perplexity`): 

| model | quant | llama-perplexity | `llm perplexity` | difference |
|---|---|---|---|---|
| Qwen2.5-0.5B | F32 | 13.7568 | 13.7567 | -0.001% |
| Qwen2.5-0.5B | F16 | 13.7566 | 13.7570 | +0.003% |
| Qwen2.5-0.5B | Q8_0 | 13.8007 | 13.8094 | +0.063% |
| Qwen2.5-0.5B | Q4_0 | 16.4657 | 16.4731 | +0.045% |
| Llama-3.2-1B | F32 | 14.3432 | 14.3431 | -0.001% |
| Llama-3.2-1B | F16 | 14.3430 | 14.3431 | +0.001% |
| Llama-3.2-1B | Q8_0 | 14.3636 | 14.3500 | -0.095% |
| Llama-3.2-1B | Q4_0 | 17.3229 | 17.3234 | +0.003% |

All within 0.1% (limit: 1%). The small residual differences for Q8_0/Q4_0 are float-rounding differences between
llama.cpp's batched GEMM paths (it evaluates 4 chunks of 512 tokens per decode) and the engine's kernels, which are
bit-identical to llama.cpp's single-token path.

**Tokenizer**: identical to HuggingFace `tokenizers` on all 20 prompts and on the whole of `wiki.test.raw`
(299,078 tokens for Qwen, 289,077 with BOS for Llama-3.2).

## Unit tests

```
ctest --test-dir build        # test_gguf, test_tokenizer, test_kernels, test_threadpool, test_engine, test_sampler
```

* `test_gguf`: GGUF parsing against an in-memory writer, including malformed files.
* `test_tokenizer`: pre-tokenizer cases and golden token ids generated from HuggingFace `tokenizers`
  (`tools/gen/make_*.py`), including goldens for the real Qwen2.5 and Llama-3.2 Q8_0 GGUFs. Those two need the model
  files, which are looked up in `$LLM_MODELS_DIR`, else `$LLM_ASSETS/models` (default `/tmp/llm-assets/models`, created by
  `scripts/setup_assets.sh`). If they are missing the test prints `SKIPPED: ...` for each and a `N SKIPPED` count at the
  end, and `ctest` lists `test_tokenizer` as skipped rather than passed; `LLM_REQUIRE_MODELS=1` turns a skip into a
  failure.
* `test_kernels`: every SIMD kernel against its scalar reference (fp16 conversions exhaustively, Q8_0
  quantisation bit-exactly, dots and matmuls with magnitude-aware tolerances, odd shapes and tails, batched
  vs single-token bit identity, Q4_0 x8 vs scalar emulation bit-exactly).
* `test_engine`: a tiny random llama/qwen2 model through the real loader and forward pass: F32 engine vs an independent double-precision transformer, batched == token-by-token bitwise for Q8_0/Q4_0, thread-count invariance, F16 vs F32 KV cache, Q4_0 repacked vs plain, `reset()`, error handling.
* `test_threadpool`: every thread runs exactly once, `parallel_for` covers each item exactly once, parked workers wake correctly, results are visible after `run` returns.
* `test_sampler`: greedy tie-breaking, `--seed` semantics (0 is a real seed), repetition-penalty window and once-per-token rule.

The unit tests are run in three configurations by `scripts/run_test_matrix.sh`: the release build, `-DLLM_SANITIZE=ON`
(ASan + UBSan) and `-DLLM_FORCE_SCALAR=ON`. The full ctest output of the run behind these results (all 6 test programs passed
in each configuration, 0 skipped) is committed in `results/tests/ctest_{release,asan,scalar}.log`; each log starts with the
date, compiler and CPU it was produced on.
`scripts/compare_tokens.py`, `scripts/compare_logits.py`, `bench/perplexity.py` and `bench/run_bench.py`
drive the end-to-end comparisons against llama.cpp and HuggingFace.
