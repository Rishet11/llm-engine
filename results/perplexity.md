# WikiText-2 perplexity

`llama-perplexity -m M -f wiki.test.raw -c 512 --chunks 40 -t 8` (llama.cpp v1.1.1) vs `llm perplexity` with the same settings. 40 chunks of 512 tokens = 20480 tokens, 10200 scored (second half of each chunk). The first 40 chunks only: absolute values are NOT full-test-set perplexities; only the engine-vs-llama.cpp comparison is meaningful. AMD EPYC 7003 cloud VM, 8 vCPU.

| model | quant | llama.cpp PPL | ours PPL | rel. diff | verdict |
|---|---|---:|---:|---:|---|
| qwen2.5-0.5b-instruct | f32 | 13.7568 ± 0.3894 | - | - | engine not run |
| qwen2.5-0.5b-instruct | f16 | 13.7566 ± 0.3894 | - | - | engine not run |
| qwen2.5-0.5b-instruct | q8_0 | 13.8007 ± 0.3910 | - | - | engine not run |
| qwen2.5-0.5b-instruct | q4_0 | 16.4657 ± 0.4809 | - | - | engine not run |
| llama-3.2-1b-instruct | f32 | 14.3432 ± 0.4037 | - | - | engine not run |
| llama-3.2-1b-instruct | f16 | 14.3430 ± 0.4037 | - | - | engine not run |
| llama-3.2-1b-instruct | q8_0 | 14.3636 ± 0.4044 | - | - | engine not run |
| llama-3.2-1b-instruct | q4_0 | 17.3229 ± 0.4964 | - | - | engine not run |

