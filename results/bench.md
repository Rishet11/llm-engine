# Benchmark: llama.cpp v1.1.1 vs this engine

Machine: **AMD EPYC 7003 cloud VM, 8 vCPU** (AMD EPYC 7003 (Milan)), shared KVM guest, AVX2/FMA/F16C, no AVX-512, no GPU. llama-bench semantics: `-p 512 -n 128 -r 5`, one warm-up run excluded, tokens/s = mean ± sample std over the repetitions (pooled over rounds when >1). pp512 = one 512-token batch from an empty cache; tg128 = 128 sequential single-token decodes from an empty cache. llama.cpp: CPU-only Release build, GGML_NATIVE, OpenMP, q4_0 weights repacked to the 8x8 interleaved layout on AVX2 (stock default), KV f16.

Measured memory read bandwidth (bench/stream read-sum kernels, 512 MiB array, best of all passes/iterations): 1T 18.0 GB/s, 2T 34.1 GB/s, 3T 47.6 GB/s, 4T 58.7 GB/s, 5T 67.4 GB/s, 6T 73.2 GB/s, 7T 76.9 GB/s, 8T 80.6 GB/s.

Noise: 108 invocations; 3 still above the noise threshold after retries (max steal 0.00%, max foreign CPU load 15.78% of the VM).

## Token generation (tg128, tokens/s)

| model | quant | thr | llama.cpp fa=1 (stock) | llama.cpp fa=0 | ours | ours / best llama.cpp same-T | BW GB/s | MB/token | ceiling t/s | llama.cpp best % ceil | ours % ceil |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama-3.2-1b | f16 | 1 | 5.8 ± 0.1 | 5.8 ± 0.1 | 5.9 ± 0.1 | 1.01x | 18.0 | 2474 | 7.3 | 80% | 81% |
| llama-3.2-1b | f16 | 2 | 10.9 ± 0.3 | 10.9 ± 0.1 | 10.6 ± 0.3 | 0.98x | 34.1 | 2474 | 13.8 | 79% | 77% |
| llama-3.2-1b | f16 | 4 | 19.0 ± 0.6 | 19.1 ± 0.3 | 18.9 ± 0.2 | 0.99x | 58.7 | 2474 | 23.7 | 81% | 80% |
| llama-3.2-1b | f16 | 8 | 30.8 ± 0.5 | 30.8 ± 1.0 | 31.7 ± 1.1 | 1.03x | 80.6 | 2474 | 32.6 | 95% | 97% |
| llama-3.2-1b | q8_0 | 1 | 8.8 ± 0.1 | 8.6 ± 0.1 | 9.2 ± 0.1 | 1.05x | 18.0 | 1315 | 13.7 | 64% | 67% |
| llama-3.2-1b | q8_0 | 2 | 15.9 ± 0.1 | 15.4 ± 0.1 | 16.8 ± 0.3 | 1.05x | 34.1 | 1315 | 25.9 | 61% | 65% |
| llama-3.2-1b | q8_0 | 4 | 28.4 ± 0.7 | 28.0 ± 0.4 | 30.9 ± 0.8 | 1.09x | 58.7 | 1315 | 44.6 | 64% | 69% |
| llama-3.2-1b | q8_0 | 8 | 44.3 ± 2.4 | 43.9 ± 1.3 | 43.3 ± 2.7 | 0.98x | 80.6 | 1315 | 61.3 | 72% | 71% |
| llama-3.2-1b | q4_0 | 1 | 16.8 ± 0.2 | 16.1 ± 0.6 | 20.0 ± 0.1 | 1.19x | 18.0 | 697 | 25.8 | 65% | 78% |
| llama-3.2-1b | q4_0 | 2 | 31.6 ± 0.3 | 30.1 ± 0.1 | 35.2 ± 0.5 | 1.11x | 34.1 | 697 | 48.9 | 65% | 72% |
| llama-3.2-1b | q4_0 | 4 | 53.1 ± 1.0 | 49.0 ± 1.1 | 51.4 ± 1.2 | 0.97x | 58.7 | 697 | 84.2 | 63% | 61% |
| llama-3.2-1b | q4_0 | 8 | 70.2 ± 5.3 | 72.3 ± 1.9 | 65.7 ± 1.7 | 0.91x | 80.6 | 697 | 115.6 | 63% | 57% |
| qwen2.5-0.5b | f16 | 1 | 13.2 ± 0.3 | 12.9 ± 0.1 | 13.1 ± 0.3 | 1.00x | 18.0 | 989 | 18.2 | 73% | 72% |
| qwen2.5-0.5b | f16 | 2 | 22.0 ± 0.5 | 22.3 ± 0.4 | 23.3 ± 0.5 | 1.04x | 34.1 | 989 | 34.5 | 65% | 68% |
| qwen2.5-0.5b | f16 | 4 | 39.6 ± 0.8 | 38.6 ± 1.0 | 38.7 ± 1.2 | 0.98x | 58.7 | 989 | 59.4 | 67% | 65% |
| qwen2.5-0.5b | f16 | 8 | 64.3 ± 2.9 | 60.1 ± 2.5 | 56.6 ± 2.1 | 0.88x | 80.6 | 989 | 81.5 | 79% | 70% |
| qwen2.5-0.5b | q8_0 | 1 | 22.3 ± 0.2 | 21.7 ± 0.4 | 23.4 ± 0.4 | 1.05x | 18.0 | 526 | 34.1 | 65% | 69% |
| qwen2.5-0.5b | q8_0 | 2 | 36.9 ± 0.3 | 35.8 ± 0.4 | 42.0 ± 0.7 | 1.14x | 34.1 | 526 | 64.9 | 57% | 65% |
| qwen2.5-0.5b | q8_0 | 4 | 63.0 ± 2.0 | 59.5 ± 1.4 | 66.8 ± 5.4 | 1.06x | 58.7 | 526 | 111.7 | 56% | 60% |
| qwen2.5-0.5b | q8_0 | 8 | 93.2 ± 2.8 | 86.8 ± 5.7 | 83.2 ± 4.5 | 0.89x | 80.6 | 526 | 153.3 | 61% | 54% |
| qwen2.5-0.5b | q4_0 | 1 | 38.9 ± 1.1 | 37.4 ± 0.7 | 42.4 ± 1.5 | 1.09x | 18.0 | 279 | 64.4 | 60% | 66% |
| qwen2.5-0.5b | q4_0 | 2 | 65.7 ± 1.0 | 59.2 ± 1.2 | 68.7 ± 3.1 | 1.05x | 34.1 | 279 | 122.3 | 54% | 56% |
| qwen2.5-0.5b | q4_0 | 4 | 97.0 ± 2.2 | 91.4 ± 1.6 | 102.1 ± 3.8 | 1.05x | 58.7 | 279 | 210.6 | 46% | 48% |
| qwen2.5-0.5b | q4_0 | 8 | 136.4 ± 2.3 | 127.4 ± 6.3 | 134.3 ± 8.1 | 0.98x | 80.6 | 279 | 289.0 | 47% | 46% |

## Prompt processing (pp512, tokens/s)

| model | quant | thr | llama.cpp fa=1 (stock) | llama.cpp fa=0 | ours | ours / best llama.cpp same-T |
|---|---|---|---:|---:|---:|---:|
| llama-3.2-1b | f16 | 1 | 31.8 ± 0.9 | 29.0 ± 1.9 | 31.4 ± 0.4 | 0.99x |
| llama-3.2-1b | f16 | 2 | 64.8 ± 1.4 | 58.6 ± 1.0 | 60.9 ± 1.2 | 0.94x |
| llama-3.2-1b | f16 | 4 | 127.8 ± 1.7 | 116.4 ± 3.0 | 121.3 ± 1.5 | 0.95x |
| llama-3.2-1b | f16 | 8 | 245.6 ± 5.2 | 213.7 ± 11.1 | 241.2 ± 1.8 | 0.98x |
| llama-3.2-1b | q8_0 | 1 | 32.3 ± 2.4 | 31.3 ± 1.0 | 30.6 ± 0.2 | 0.95x |
| llama-3.2-1b | q8_0 | 2 | 67.9 ± 0.8 | 59.9 ± 4.6 | 59.5 ± 0.0 | 0.88x |
| llama-3.2-1b | q8_0 | 4 | 130.8 ± 2.8 | 117.7 ± 3.4 | 116.7 ± 1.6 | 0.89x |
| llama-3.2-1b | q8_0 | 8 | 259.3 ± 3.2 | 222.5 ± 4.6 | 226.3 ± 4.6 | 0.87x |
| llama-3.2-1b | q4_0 | 1 | 42.3 ± 0.1 | 37.8 ± 0.6 | 62.0 ± 0.1 | 1.47x |
| llama-3.2-1b | q4_0 | 2 | 80.2 ± 3.1 | 69.3 ± 3.7 | 112.3 ± 0.9 | 1.40x |
| llama-3.2-1b | q4_0 | 4 | 159.4 ± 4.1 | 140.1 ± 8.0 | 216.9 ± 2.0 | 1.36x |
| llama-3.2-1b | q4_0 | 8 | 303.7 ± 6.2 | 261.3 ± 13.3 | 425.8 ± 5.9 | 1.40x |
| qwen2.5-0.5b | f16 | 1 | 88.7 ± 0.8 | 77.8 ± 1.5 | 84.9 ± 0.9 | 0.96x |
| qwen2.5-0.5b | f16 | 2 | 166.6 ± 3.4 | 135.7 ± 6.6 | 164.2 ± 3.0 | 0.99x |
| qwen2.5-0.5b | f16 | 4 | 329.1 ± 3.1 | 276.8 ± 4.4 | 314.0 ± 2.2 | 0.95x |
| qwen2.5-0.5b | f16 | 8 | 613.1 ± 6.7 | 514.0 ± 7.5 | 599.8 ± 10.5 | 0.98x |
| qwen2.5-0.5b | q8_0 | 1 | 82.4 ± 6.1 | 76.5 ± 3.9 | 79.0 ± 0.3 | 0.96x |
| qwen2.5-0.5b | q8_0 | 2 | 172.2 ± 1.3 | 147.2 ± 1.3 | 149.5 ± 3.2 | 0.87x |
| qwen2.5-0.5b | q8_0 | 4 | 327.6 ± 9.4 | 282.3 ± 3.6 | 293.0 ± 2.5 | 0.89x |
| qwen2.5-0.5b | q8_0 | 8 | 602.1 ± 38.6 | 498.9 ± 26.5 | 564.8 ± 5.3 | 0.94x |
| qwen2.5-0.5b | q4_0 | 1 | 108.1 ± 0.6 | 95.3 ± 0.3 | 153.1 ± 1.3 | 1.42x |
| qwen2.5-0.5b | q4_0 | 2 | 206.4 ± 0.7 | 173.0 ± 1.5 | 256.5 ± 12.9 | 1.24x |
| qwen2.5-0.5b | q4_0 | 4 | 397.4 ± 2.7 | 323.3 ± 4.3 | 502.3 ± 4.1 | 1.26x |
| qwen2.5-0.5b | q4_0 | 8 | 703.5 ± 32.4 | 587.0 ± 23.0 | 929.6 ± 14.8 | 1.32x |

Ceiling = measured read bandwidth at the same thread count / bytes read per token (all block weights + LM head (the full tied `token_embd` matrix, both models are tied) + mean KV bytes over the 128 tokens). Where '% ceil' is far below 100% the engine is limited by compute / synchronisation at that thread count, not by DRAM.

