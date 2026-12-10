# Benchmark: llama.cpp v1.1.1 reference numbers (engine not run)

Machine: **AMD EPYC 7003 cloud VM, 8 vCPU** (AMD EPYC 7003 (Milan)), shared KVM guest, AVX2/FMA/F16C, no AVX-512, no GPU. llama-bench semantics: `-p 512 -n 128 -r 5`, one warm-up run excluded, tokens/s = mean ± sample std over the repetitions (pooled over rounds when >1). pp512 = one 512-token batch from an empty cache; tg128 = 128 sequential single-token decodes from an empty cache. llama.cpp: CPU-only Release build, GGML_NATIVE, OpenMP, q4_0 weights repacked to the 8x8 interleaved layout on AVX2 (stock default), KV f16.

Measured memory read bandwidth (bench/stream read-sum kernels, 512 MiB array, best of all passes/iterations): 1T 18.0 GB/s, 2T 34.1 GB/s, 3T 47.6 GB/s, 4T 58.7 GB/s, 5T 67.4 GB/s, 6T 73.2 GB/s, 7T 76.9 GB/s, 8T 80.6 GB/s.

Noise: 36 invocations; 0 still above the noise threshold after retries (max steal 0.00%, max foreign CPU load 38.70% of the VM).

## Token generation (tg128, tokens/s)

| model | quant | thr | llama.cpp fa=1 (stock) | llama.cpp fa=0 | BW GB/s | MB/token | ceiling t/s | llama.cpp best % ceil |
|---|---|---|---:|---:|---:|---:|---:|---:|
| llama-3.2-1b | f16 | 1 | - | 5.7 ± 0.1 | 18.0 | 2474 | 7.3 | 78% |
| llama-3.2-1b | f16 | 2 | - | 10.8 ± 0.0 | 34.1 | 2474 | 13.8 | 78% |
| llama-3.2-1b | f16 | 4 | 20.4 ± 0.3 | 19.0 ± 0.2 | 58.7 | 2474 | 23.7 | 86% |
| llama-3.2-1b | f16 | 8 | 32.2 ± 0.4 | 31.1 ± 1.2 | 80.6 | 2474 | 32.6 | 99% |
| llama-3.2-1b | q8_0 | 1 | - | 8.7 ± 0.1 | 18.0 | 1315 | 13.7 | 64% |
| llama-3.2-1b | q8_0 | 2 | - | 16.0 ± 0.1 | 34.1 | 1315 | 25.9 | 62% |
| llama-3.2-1b | q8_0 | 4 | 30.0 ± 0.5 | 31.8 ± 0.1 | 58.7 | 1315 | 44.6 | 71% |
| llama-3.2-1b | q8_0 | 8 | 47.9 ± 1.7 | 46.1 ± 1.4 | 80.6 | 1315 | 61.3 | 78% |
| llama-3.2-1b | q4_0 | 1 | - | 14.4 ± 0.2 | 18.0 | 697 | 25.8 | 56% |
| llama-3.2-1b | q4_0 | 2 | - | 31.3 ± 0.2 | 34.1 | 697 | 48.9 | 64% |
| llama-3.2-1b | q4_0 | 4 | 52.6 ± 0.8 | 48.7 ± 0.7 | 58.7 | 697 | 84.2 | 62% |
| llama-3.2-1b | q4_0 | 8 | 78.9 ± 2.5 | 72.3 ± 1.5 | 80.6 | 697 | 115.6 | 68% |
| qwen2.5-0.5b | f16 | 1 | - | 13.3 ± 0.1 | 18.0 | 989 | 18.2 | 73% |
| qwen2.5-0.5b | f16 | 2 | - | 21.3 ± 0.2 | 34.1 | 989 | 34.5 | 62% |
| qwen2.5-0.5b | f16 | 4 | 44.4 ± 1.2 | 41.3 ± 0.5 | 58.7 | 989 | 59.4 | 75% |
| qwen2.5-0.5b | f16 | 8 | 62.0 ± 2.5 | 59.1 ± 2.6 | 80.6 | 989 | 81.5 | 76% |
| qwen2.5-0.5b | q8_0 | 1 | - | 22.1 ± 0.5 | 18.0 | 526 | 34.1 | 65% |
| qwen2.5-0.5b | q8_0 | 2 | - | 34.4 ± 0.5 | 34.1 | 526 | 64.9 | 53% |
| qwen2.5-0.5b | q8_0 | 4 | 61.9 ± 1.0 | 62.0 ± 0.5 | 58.7 | 526 | 111.7 | 56% |
| qwen2.5-0.5b | q8_0 | 8 | 93.8 ± 7.2 | 84.1 ± 5.8 | 80.6 | 526 | 153.3 | 61% |
| qwen2.5-0.5b | q4_0 | 1 | - | 39.2 ± 0.4 | 18.0 | 279 | 64.4 | 61% |
| qwen2.5-0.5b | q4_0 | 2 | - | 49.9 ± 0.9 | 34.1 | 279 | 122.3 | 41% |
| qwen2.5-0.5b | q4_0 | 4 | 93.8 ± 3.0 | 85.8 ± 2.2 | 58.7 | 279 | 210.6 | 44% |
| qwen2.5-0.5b | q4_0 | 8 | 134.5 ± 1.6 | 133.2 ± 0.8 | 80.6 | 279 | 289.0 | 46% |

## Prompt processing (pp512, tokens/s)

| model | quant | thr | llama.cpp fa=1 (stock) | llama.cpp fa=0 |
|---|---|---|---:|---:|
| llama-3.2-1b | f16 | 1 | - | 31.7 ± 0.1 |
| llama-3.2-1b | f16 | 2 | - | 57.0 ± 2.2 |
| llama-3.2-1b | f16 | 4 | 129.3 ± 0.2 | 117.5 ± 0.6 |
| llama-3.2-1b | f16 | 8 | 247.8 ± 4.0 | 224.0 ± 3.4 |
| llama-3.2-1b | q8_0 | 1 | - | 31.5 ± 0.8 |
| llama-3.2-1b | q8_0 | 2 | - | 61.5 ± 0.4 |
| llama-3.2-1b | q8_0 | 4 | 133.7 ± 0.5 | 121.9 ± 1.2 |
| llama-3.2-1b | q8_0 | 8 | 246.7 ± 7.8 | 214.9 ± 12.6 |
| llama-3.2-1b | q4_0 | 1 | - | 38.4 ± 0.3 |
| llama-3.2-1b | q4_0 | 2 | - | 73.8 ± 0.6 |
| llama-3.2-1b | q4_0 | 4 | 160.8 ± 1.6 | 139.9 ± 1.6 |
| llama-3.2-1b | q4_0 | 8 | 310.0 ± 2.1 | 262.0 ± 9.7 |
| qwen2.5-0.5b | f16 | 1 | - | 77.5 ± 1.9 |
| qwen2.5-0.5b | f16 | 2 | - | 144.1 ± 1.6 |
| qwen2.5-0.5b | f16 | 4 | 328.7 ± 4.0 | 278.4 ± 2.8 |
| qwen2.5-0.5b | f16 | 8 | 604.8 ± 6.7 | 505.9 ± 34.6 |
| qwen2.5-0.5b | q8_0 | 1 | - | 80.6 ± 0.3 |
| qwen2.5-0.5b | q8_0 | 2 | - | 145.8 ± 2.1 |
| qwen2.5-0.5b | q8_0 | 4 | 325.3 ± 2.6 | 277.2 ± 3.6 |
| qwen2.5-0.5b | q8_0 | 8 | 617.8 ± 12.7 | 488.8 ± 38.0 |
| qwen2.5-0.5b | q4_0 | 1 | - | 95.2 ± 0.7 |
| qwen2.5-0.5b | q4_0 | 2 | - | 168.6 ± 1.5 |
| qwen2.5-0.5b | q4_0 | 4 | 389.7 ± 7.6 | 326.5 ± 2.9 |
| qwen2.5-0.5b | q4_0 | 8 | 668.7 ± 34.4 | 587.9 ± 7.7 |

Ceiling = measured read bandwidth at the same thread count / bytes read per token (all block weights + LM head (the full tied `token_embd` matrix, both models are tied) + mean KV bytes over the 128 tokens). Where '% ceil' is far below 100% the engine is limited by compute / synchronisation at that thread count, not by DRAM.

