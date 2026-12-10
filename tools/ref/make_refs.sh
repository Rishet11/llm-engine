#!/usr/bin/env bash
# Regenerate every reference artifact the comparison scripts use (needs $LLM_ASSETS, default /tmp/llm-assets, from scripts/setup_assets.sh).
#   tools/ref/make_refs.sh [gen|tok|hf|logits|baseline|all]
# Outputs:  results/ref/gen_<model>.jsonl (+ .meta.json)  llama.cpp greedy references (committed: small golden files)
#           $LLM_ASSETS/ref/tok_*.json{,l}, hf_tok_*.json{,l}, hf_logits_*_*.npy, llama_logits_*_*.npy, llama_logits_n1_*_*.npy (not committed)
# Heavy CPU: everything runs under nice -n 19 / 2 threads by default (llama.cpp results do not depend on the thread count - verified,
# see docs/CLI_CONTRACT.md - but bench timing does, so never run this during a benchmark).
set -euo pipefail
[ -n "${LLM_EXTRA_PATH:-}" ] && export PATH="$LLM_EXTRA_PATH:$PATH"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
A="${LLM_ASSETS:-${ASSETS_ROOT:-/tmp/llm-assets}}"
T="${REF_THREADS:-2}"
BUILD="$A/build_ref"
PY="$A/venv/bin/python"
what="${1:-all}"

build() { cmake -S "$REPO/tools/ref" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null && ninja -C "$BUILD" >/dev/null; }

gen() {  # greedy 32 tokens, FA off, f16 KV, one token at a time
  mkdir -p "$REPO/results/ref"
  for fam in qwen2.5-0.5b-instruct llama-3.2-1b-instruct; do
    for q in f32 f16 q8_0 q4_0; do
      nice -n 19 "$BUILD/llama_ref" gen --model "$A/models/$fam-$q.gguf" --prompts "$REPO/prompts/prompts20.txt" -n 32 -t "$T" \
          --fa off --out "$REPO/results/ref/gen_$fam-$q.jsonl" --meta "$REPO/results/ref/gen_$fam-$q.meta.json" 2>/dev/null
    done
  done
}

tok() {  # llama.cpp + HF tokenization of the prompts and of wiki.test.raw (special parsing off for the file, like llama-perplexity)
  mkdir -p "$A/ref"
  for pair in qwen2.5-0.5b-instruct:qwen:Qwen2.5-0.5B-Instruct llama-3.2-1b-instruct:llama:Llama-3.2-1B-Instruct; do
    IFS=: read -r fam key hf <<<"$pair"
    "$BUILD/llama_ref" tokfile --model "$A/models/$fam-f16.gguf" --file "$A/data/wiki.test.raw" --no-parse-special > "$A/ref/tok_wiki_$key.json" 2>/dev/null
    "$BUILD/llama_ref" tok --model "$A/models/$fam-f16.gguf" --prompts "$REPO/prompts/prompts20.txt" > "$A/ref/tok_prompts_$key.jsonl" 2>/dev/null
    "$PY" -I "$REPO/tools/ref/hf_tokenize.py" --model-dir "$A/hf/$hf" --family "$key" --prompts "$REPO/prompts/prompts20.txt" \
        --file "$A/data/wiki.test.raw" --out-dir "$A/ref"
  done
}

hf() {   # HF float32 logits for all 20 prompts (same ids as llama.cpp's tokenization)
  for pair in qwen:Qwen2.5-0.5B-Instruct llama:Llama-3.2-1B-Instruct; do
    IFS=: read -r key hf <<<"$pair"
    nice -n 19 "$PY" -I "$REPO/tools/ref/hf_logits.py" --model-dir "$A/hf/$hf" --ids "$A/ref/tok_prompts_$key.jsonl" \
        --out-dir "$A/ref" --family "$key" --threads "$T"
  done
}

logits() {  # llama.cpp all-position logits of the 20 prompts for every GGUF: whole prompt in one ubatch (batched GEMM paths,
            # llama_logits_<stem>_<i>.npy) and one token per decode (the n=1 GEMV paths, llama_logits_n1_<stem>_<i>.npy)
  mkdir -p "$A/ref"
  for fam in qwen2.5-0.5b-instruct llama-3.2-1b-instruct; do
    for q in f32 f16 q8_0 q4_0; do
      for i in $(seq 0 19); do
        nice -n 19 "$BUILD/llama_ref" logits --model "$A/models/$fam-$q.gguf" --prompts "$REPO/prompts/prompts20.txt" --idx "$i" -t "$T" \
            --fa off --out "$A/ref/llama_logits_$fam-${q}_$i.npy" 2>/dev/null
        nice -n 19 "$BUILD/llama_ref" logits --model "$A/models/$fam-$q.gguf" --prompts "$REPO/prompts/prompts20.txt" --idx "$i" -t "$T" \
            --fa off --prompt-batch 1 --out "$A/ref/llama_logits_n1_$fam-${q}_$i.npy" 2>/dev/null
      done
    done
  done
}

baseline() { "$PY" -I "$REPO/tools/ref/make_logit_baseline.py" -t "$T"; }

build
case "$what" in
  gen) gen;; tok) tok;; hf) hf;; logits) logits;; baseline) baseline;;
  all) tok; gen; hf; baseline;;
  *) echo "usage: $0 [gen|tok|hf|logits|baseline|all]" >&2; exit 2;;
esac
