# Engine CLI contract and reference semantics

Binary: `build/llm` (built from `src/` and `apps/`). Everything here is consumed by
`scripts/compare_tokens.py`, `scripts/compare_logits.py`, `bench/run_bench.py`,
`bench/perplexity.py`. The reference side is llama.cpp **v1.1.1**
(commit `1579b02545274244eb159d204218d8dfab37baf0`), built CPU-only at
`$LLM_ASSETS/llama.cpp/build` (default `LLM_ASSETS=/tmp/llm-assets`; see `scripts/setup_assets.sh`, `$LLM_ASSETS/ASSETS.md`).

Machine for every number: AMD EPYC 7003 (Milan) cloud VM, 8 vCPU, AVX2/FMA/F16C (no AVX-512), 15 GB RAM, no GPU.
SIMD target is AVX2 (not NEON); Metal is not part of the project.

## Changes

(Newest first.)

* **v2** - semantics pinned from reading llama.cpp v1.1.1 sources and review:
  * Token-match test (`generate`): the **prompt is evaluated one token at a time** (n_batch = n_ubatch = 1) in both
    `llama_ref` and `llm generate`. Reason: in llama.cpp `mul_mat` with n >= 2 columns goes through llamafile
    sgemm / tinyBLAS (and, for Q4_0, the repacked 8x8 GEMM kernels), whereas n = 1 goes through the `vec_dot`
    GEMV kernels; the two have different float summation orders. With one-token-at-a-time evaluation only the n = 1
    path matters for the match test, for both prompt and generation.
  * Flash attention is **pinned OFF** in `llama_ref` (default of llama.cpp is AUTO, which can resolve to ON on CPU).
    KV cache type f16 for K and V, `n_gpu_layers = 0`, `no_perf`, `offload_kqv` irrelevant on CPU.
    `llama_ref` records the resolved path in its meta file (`flash_attn`, system info, build info).
  * Greedy = plain argmax over the raw float logits, ties resolved to the **lowest token index**. No sampler chain,
    no repetition penalty, no logit bias, no temperature.
  * `llama_ref` additionally emits `gap` (top-1 minus top-2 raw logit at every generated step) and `first_eog`
    so mismatches can be classified as near-ties versus real bugs.
  * EOG handling: **neither side stops early**. Both generate exactly `n` tokens. The reference line carries
    `first_eog` (index in `gen_ids` of the first end-of-generation token as defined by `llama_vocab_is_eog`, or -1).
    `compare_tokens.py` truncates both sequences after the first EOG token of the reference (inclusive), so tokens
    produced after an EOG are never compared.
  * `llm tokenize --prompts F` mode added (tokenization only for the 20 prompts, JSON lines).
  * `bench`: pp/tg semantics written precisely below (llama-bench v1.1.1: `pp512` and `tg128` are separate tests;
    tg starts from an empty cache; warm-up per test).
  * `perplexity`: exact llama-perplexity algorithm written below (BOS handling, 4-sequence batching, scoring).

* **v2.2** - correction and measured facts (the earlier text of this contract was wrong on one point):
  * F16 weights and the f16 KV cache are dotted against **f32** activations (`type_traits_cpu[F16].vec_dot_type = F32` in the
    pinned llama.cpp), not f16 ones. Q and the softmax probabilities are therefore **not** rounded to f16 in the
    flash-attention-off path; the only f16 rounding in attention is the storage of K and V in the cache. The numerics paragraph
    in section 2 was corrected; `results/logit_baseline.md` carries the corrected attribution.
  * Measured (`scripts/verify_engine.py`, `results/verification.md`): the engine with an **f32** KV cache matches HF float32 to 3.0e-4
    (Qwen) / 8.7e-5 (Llama) max-abs on every position of the 20 prompts, and with an **f16** KV cache it deviates from HF by 0.162 /
    0.024, i.e. by the same amount as llama.cpp: the K/V storage rounding explains llama.cpp's whole deviation from HF.
  * llama.cpp logits come in two flavours that differ from *each other*: whole prompt in one ubatch (batched GEMM paths,
    `llama_logits_<gguf>_<i>.npy`) and one token per decode (n=1 kernels, `llama_logits_n1_<gguf>_<i>.npy`, `llama_ref logits
    --prompt-batch 1`, same numerics as `llama_ref gen`). For Q8_0/Q4_0 they differ by up to 0.95 / 1.05 (Qwen) and 0.44 / 0.56
    (Llama) max-abs; for F32/F16 by up to 0.07-0.17 (Qwen, because f16 K/V rounding flips amplify summation-order noise) and ~0.012
    (Llama). The engine's Q8_0 and Q4_0 logits equal the **n=1** flavour exactly (max-abs 0.0 on all positions, both models), so
    the n=1 file is the right reference for them; `compare_logits.py --ref-kind llama1` (token by token) vs `--ref-kind llama`
    (batched, informational). For F32/F16 the engine is as close to llama.cpp as llama.cpp's own two paths are to each other.
  * bench (section 5): llama-bench's defaults are `n_batch` 2048, `n_ubatch` 512, so pp512 is a single
    ubatch; its KV cache is f16/f16; it reports both `-fa 0` and `-fa 1` in `results/bench.md`.

* **v2.1** - facts verified on this machine (llama.cpp v1.1.1):
  * `results/ref/gen_<model>.jsonl` are the golden greedy references for all 8 GGUFs (flash-attn off, f16 KV, one token at a
    time). llama.cpp's own output is **bit-identical at 1, 2 and 8 threads** (tokens and logit gaps), so thread count is not a
    source of reference noise. `scripts/compare_tokens.py --engine build/llm --model M.gguf` uses them automatically.
  * llama.cpp's tokenization equals the HF `tokenizers` result on all 20 prompts and on all of `wiki.test.raw`
    (Qwen: 299,078 tokens, Llama-3.2 with BOS: 289,077 tokens), so either is a valid tokenizer reference.
  * llama.cpp's default `flash_attn = auto` resolves to **enabled** on this CPU build ("Flash Attention enabled"). The bench
    reference therefore reports fa=1 (stock default) and fa=0.
  * With `GGML_CPU_REPACK=ON` (default) **all** Q4_0 tensors, including `token_embd.weight` used as the tied LM head, are
    repacked to q4_0 8x8 on AVX2 (169 tensors for Qwen). Q8_0/F16/F32 tensors are not repacked.
  * Qwen GGUF carries `tokenizer.ggml.normalizer.nfc=true` (ignored for BPE by llama.cpp v1.1.1); Llama GGUF has
    `tokenizer.ggml.clean_spaces=true` (detokenization only). The Qwen vocabulary has a plain token `</s>` (id 128247) which
    llama.cpp force-types as CONTROL ("control-looking token" warning, so `</s>` in a prompt would parse as one special token);
    none of the prompts contain `</s>`.
  * Shared machine: benchmarks need all 8 vCPUs; OpenMP-style spin barriers collapse (10-50x slowdowns) when two 8-thread
    processes overlap. Run only one CPU-heavy job at a time (benchmarks, builds, test suites, 8-thread runs), for example by
    wrapping each in `flock <lock file> <command>`; `bench/run_bench.py run --lock-file FILE` (or `$LLM_BENCH_LOCK`) takes that
    flock itself.

* **v1** - initial contract.

## 1. Conventions

### 1.1 Prompt file (`prompts/prompts20.txt`)

UTF-8, **one prompt per line** (LF line terminators, no CRLF). Inside a line these escapes are decoded:
`\n` -> LF, `\t` -> TAB, `\r` -> CR, `\\` -> a single backslash. A backslash followed by anything else stays literal.
Leading/trailing spaces on a line are part of the prompt (do not trim). An empty last line after the final LF is not a
prompt. The file has exactly 20 prompts (indices 0-19). Several prompts contain special-token text
(`<|im_start|>`, `<|begin_of_text|>`, ...), see 1.2.

### 1.2 Tokenization ("raw mode")

* No chat template is applied. The prompt text is tokenized as is.
* **BOS** is prepended iff the GGUF key `tokenizer.ggml.add_bos_token` is true (`llama_vocab_get_add_bos`).
  Llama-3.2: true (BOS = 128000). Qwen2.5: false (no BOS at all). EOS is never appended
  (`tokenizer.ggml.add_eos_token` is false for both).
* `parse_special = true` for prompts (`generate`, `logits`, `tokenize --prompts`, `tokenize --file` by default):
  text such as `<|im_end|>` is tokenized to the single special token (this is what `llama-tokenize`/`llama-cli` do).
  `tokenize` accepts `--no-parse-special` to disable. **Perplexity uses `parse_special = false`** (as `llama-perplexity` does).
* No whitespace prefix is added (`tokenizer.ggml.add_space_prefix` is not set for these gpt2-style BPE vocabularies).
  Pre-tokenizer regex is selected by `tokenizer.ggml.pre` (`qwen2` / `llama-bpe`); Llama-3 splits digits in groups of up
  to 3, Qwen2.5 splits digits individually.
* The Qwen GGUF contains `tokenizer.ggml.normalizer.nfc = true`, but llama.cpp v1.1.1 only reads it for UGM tokenizers;
  BPE does **no** Unicode normalization. (Prompts and `wiki.test.raw` are NFC-stable anyway.)
* Detokenization (`text` fields): concatenate token pieces (byte-level BPE -> bytes -> UTF-8, invalid partial sequences
  allowed to be replaced by U+FFFD). `text` is informational and **never compared**.

### 1.3 Output conventions

* Machine-readable output goes to **stdout**, one JSON document per line (JSON Lines) unless stated otherwise.
  All logging/progress goes to **stderr**. Exit code 0 on success, non-zero on any error.
* Floats printed with enough digits to round-trip (`%.9g` for float32, `%.17g` for double).
* `-t T` sets the number of worker threads used for everything (prompt and generation).

## 2. `llm generate`

```
llm generate --model M.gguf --prompts prompts/prompts20.txt -n 32 -t T --json
```

Not part of the contract: `llm generate --prompt TEXT` (interactive mode) evaluates the prompt in batches of `-b` tokens
(default 512), whereas `--prompts FILE --json` defaults to `-b 1`. The batched path is bit-identical to token-by-token evaluation
for Q8_0/Q4_0 but not for F32/F16, so only `-b 1` is the path verified against llama.cpp.

For each prompt (in file order): tokenize (1.2), evaluate the prompt **one token at a time** from an empty context, then
greedily generate exactly `n` tokens (the token sampled after the last prompt token is `gen_ids[0]`; feeding `gen_ids[i]`
yields `gen_ids[i+1]`; the last generated token is not fed back). A fresh, empty KV cache for every prompt.
Output, one line per prompt:

```
{"prompt_idx":0,"prompt_ids":[...],"gen_ids":[...32 ints...],"text":"..."}
```

Reference (`tools/ref/llama_ref gen`) lines have the same schema plus the extra fields `gap` (array of `n` floats) and
`first_eog` (int). The engine may emit extra fields; the comparison ignores them.

Numerics the reference uses (so that token-exact agreement is a fair expectation):

* KV cache f16 for K and V (K and V rounded to f16 on write), attention computed with flash-attention OFF:
  `KQ = K . Q` with f32 accumulation, scale and softmax in f32 (including `1/sqrt(head_dim)`), `KQV = V . softmax`
  with f32 accumulation. K and V are the only attention operands stored as f16; **Q and the softmax probabilities stay
  f32 and are not rounded to f16** (in the pinned llama.cpp the CPU `vec_dot_type` of an F16 weight/cache tensor is
  F32, `ggml_vec_dot_f16_f32`: the f16 operand is widened on the fly and `src1` is not converted; see
  `ggml/src/ggml-cpu/ggml-cpu.c`, `type_traits_cpu[GGML_TYPE_F16]`). The activations of every matmul are converted to the
  `vec_dot_type` of the weight type: F32 -> F32, **F16 -> F32** (activations stay f32), **Q8_0 -> Q8_0, Q4_0 -> Q8_0**
  (activations quantized to Q8_0 blocks of 32 with `d = amax/127` stored as f16, `qs = round(x/d)`), then dotted block
  by block.
* All non-matmul math (RMSNorm, RoPE, SiLU, residual adds, softmax) in f32. RoPE: NeoX-style pairing
  (`rope_type` NEOX for Qwen2, NORM for Llama) with `freq_base` from the GGUF; Llama-3.2 additionally uses the
  `rope_freqs.weight` tensor (llama3 frequency scaling, factor 32, low/high freq factors 1/4, original ctx 8192).
* Tied embeddings: both models have no `output.weight`; the LM head is `token_embd.weight` (Q4_0/Q8_0/F16/F32 as stored).
* Qwen2 has q/k/v **biases**; Llama has none.
* Near-ties: where the top-1/top-2 logit gap of the reference is tiny, f32 summation-order differences can legitimately
  flip the argmax; this is exactly what `gap` is for (`compare_tokens.py --near-tie-tol`).

## 3. `llm tokenize`

```
llm tokenize --model M.gguf --file F [--no-bos] [--no-parse-special]
   -> {"ids":[...]}                       (single JSON object; F is read as raw bytes, no escape processing)
llm tokenize --model M.gguf --prompts F [--no-bos]
   -> {"prompt_idx":i,"prompt_ids":[...]}  (one line per prompt, escapes decoded as 1.1)
```

`--no-bos` suppresses the BOS even if the GGUF asks for it. Used to diff the engine tokenizer against llama.cpp
(`tools/ref/llama_ref tokfile`) and against HF tokenizers (`tools/ref/hf_tokenize.py`) on `$LLM_ASSETS/data/wiki.test.raw`
(1,290,590 bytes) and the 20 prompts.

## 4. `llm logits`

```
llm logits --model M.gguf --prompts F --idx i --out out.npy
```

Writes a NumPy `.npy` (v1.0, little-endian float32, C order) of shape `[n_tokens, n_vocab]`: the raw logits at **every**
position of prompt `i` (tokenized per 1.2, BOS included when added). `n_vocab` is the GGUF `n_vocab` (151936 for Qwen2.5,
128256 for Llama-3.2). The engine may evaluate the prompt in one batch (recommended) or token by token.

References: `tools/ref/hf_logits.py` (HF transformers float32 on the same token ids, `[n_tokens, n_vocab]`), and
`tools/ref/llama_ref logits` (llama.cpp, same format, whole prompt in a single ubatch). `scripts/compare_logits.py`
reports the max-abs error, mean-abs error, and per-position top-1 agreement. Expected error budget: see
`results/logit_baseline.md` (llama.cpp's own error vs HF per quant).

## 5. `llm bench` (llama-bench v1.1.1 semantics)

```
llm bench --model M.gguf -p 512 -n 128 -r 5 -t T --json
```

llama-bench (v1.1.1) runs `pp512` and `tg128` as **two separate tests** (`-p 512 -n 128` expands to
`n_prompt=512,n_gen=0` and `n_prompt=0,n_gen=128`), each as follows:

* Context created with `n_ctx = n_prompt + n_gen`, `n_batch = 2048`, `n_ubatch = 512`, KV f16/f16, `fa = auto`.
* **Warm-up (excluded)**: pp test: one full 512-token prompt run; tg test: one single-token decode.
* Then `r` repetitions, each: clear the KV cache, then
  * **pp512**: ONE batch of 512 tokens (token 0 = BOS if the GGUF adds BOS, all others uniformly random ids
    in `[0, n_vocab)`), positions 0..511, from an empty cache, logits computed for the last token only. Synchronize.
  * **tg128**: 128 **sequential single-token decodes from an empty cache** (positions 0..127): first token = BOS
    if the GGUF adds BOS else a random id, subsequent inputs are random ids (no sampling, nothing is fed back from the
    model). Each decode computes the full LM head logits and is synchronized before the next.
  * `tps = n_tokens / wall_seconds` of the repetition (model load, context creation excluded; graph build/schedule included).
* Output statistics: arithmetic **mean** of the per-rep tps and the **sample standard deviation** (n-1).

Engine JSON (one object on stdout):

```
{"model":"qwen2.5-0.5b-instruct-q8_0.gguf","quant":"q8_0","threads":8,
 "pp":{"n_tokens":512,"tps":[..5..],"mean":...,"std":...},
 "tg":{"n_tokens":128,"tps":[..5..],"mean":...,"std":...}}
```

`quant` is one of `f32|f16|q8_0|q4_0` (from the GGUF `general.file_type`). Token ids are arbitrary: bench timing must not
depend on them beyond the embedding lookup. The engine must **not** skip the LM head in tg (llama.cpp computes it for each
decoded token) and must not use any result cache between repetitions.

Reference run (`bench/run_bench.py`): `llama-bench -m M -p 512 -n 128 -r 5 -t T -fa {0|1} -o json` (repack on, i.e. default;
Q4_0 weights are repacked to the q4_0 8x8 interleaved layout on AVX2, `GGML_CPU_REPACK=ON`).

## 6. `llm perplexity` (llama-perplexity v1.1.1 semantics)

```
llm perplexity --model M.gguf -f wiki.test.raw -c 512 --chunks K -t T --json
   -> {"ppl":..., "ppl_err":..., "chunks":K, "ctx":512, "nll_per_chunk":[K doubles]}
```

Exactly what `llama-perplexity -m M -f wiki.test.raw -c 512 --chunks K -t T` does (non-stride path):

1. Read the file as raw bytes; tokenize the **whole file once** with `add_special = add_bos`, `parse_special = false`
   (so for Llama-3.2 the stream starts with exactly one BOS; for Qwen2.5 there is no BOS).
2. `n_chunk_max = n_tokens / n_ctx` (integer division); `n_chunk = min(K, n_chunk_max)`. Chunk `c` is tokens
   `[c*n_ctx, (c+1)*n_ctx)` of the stream (chunks do not overlap, no stride).
3. For each chunk: empty KV cache; the chunk's first token is **overwritten with BOS if `add_bos`** (else left as is);
   evaluate all `n_ctx` tokens at positions `0..n_ctx-1` (logits needed at positions `>= n_ctx/2`).
   (llama-perplexity batches `n_batch/n_ctx = 4` chunks as 4 independent sequences per decode with default
   `-b 2048`; this only affects speed, not results, and the engine may process chunks sequentially.)
4. Scoring uses positions `j = n_ctx/2 ... n_ctx-2` (255 positions for n_ctx=512): the logits at position `j` score the
   token at position `j+1` of the chunk (the **original** token, not the BOS overwrite). The logits of position `n_ctx-1` are
   unused. Per token: `max = max_i logit[i]`; `sum = sum_i expf(logit[i]-max)` accumulated in double;
   `nll = -(logit[tok] - max - log(sum))` (double).
5. `count = n_chunk * (n_ctx - n_ctx/2 - 1)`, `mean = sum(nll)/count`, **`ppl = exp(mean)`**,
   `ppl_err = ppl * sqrt((sum(nll^2)/count - mean^2) / (count-1))`.
   `nll_per_chunk[c]` is the mean nll over chunk `c`'s 255 scored tokens.

The harness uses `K = 40` chunks (20,480 tokens, 10,200 scored) unless stated; `bench/perplexity.py` requires
`|ours/theirs - 1| <= 1%`.

## 7. Test tiers used by the scripts

| test | script | pass criterion |
|---|---|---|
| tokenizer == llama.cpp, wiki + 20 prompts | `scripts/compare_tokens.py --mode tokenize` | identical id sequences |
| tokenizer == HF tokenizers (informational) | `tools/ref/hf_tokenize.py` + compare script | identical (differences documented) |
| greedy 32 tokens vs llama.cpp | `scripts/compare_tokens.py --mode generate` | all 20 prompts identical up to first EOG (near-ties reported separately) |
| logits vs HF fp32 / llama.cpp | `scripts/compare_logits.py` | max-abs error under the per-quant tolerance |
| perplexity vs llama.cpp | `bench/perplexity.py` | within 1% |
| speed vs llama.cpp | `bench/run_bench.py` | reported (best-vs-best and same-thread), with bandwidth-roofline % |
