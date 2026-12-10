#!/usr/bin/env bash
# Reproducible setup of everything the reference tooling needs. Nothing here is ever committed to the repo.
#
#   scripts/setup_assets.sh            # idempotent: skips steps whose outputs already exist
#   LLM_ASSETS=/some/dir scripts/setup_assets.sh      # default /tmp/llm-assets (ASSETS_ROOT is accepted as an alias)
#   LLM_EXTRA_PATH=/dir/with/cmake-and-ninja scripts/setup_assets.sh      # only if cmake/ninja are not on PATH
#
# Produces under $LLM_ASSETS:
#   venv/                 python venv (CPU torch, transformers, gguf-py, ...)           -> READY_venv
#   llama.cpp/            pinned checkout + CPU-only Release build in build/            -> READY_llamacpp
#   hf/<model>/           HF safetensors checkpoints (pinned revisions)
#   models/*.gguf         {qwen2.5-0.5b-instruct,llama-3.2-1b-instruct}-{f32,f16,q8_0,q4_0}
#                         + TENSOR_TYPES.md                                              -> READY_models_{qwen,llama}
#   data/wiki.test.raw    WikiText-2 raw test set                                        -> READY_data
#   ASSETS.md             paths, versions, hashes
set -euo pipefail

[ -n "${LLM_EXTRA_PATH:-}" ] && export PATH="$LLM_EXTRA_PATH:$PATH"

ROOT="${LLM_ASSETS:-${ASSETS_ROOT:-/tmp/llm-assets}}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$(nproc)}"

# ---- pins ---------------------------------------------------------------------------------------------------
LLAMA_CPP_URL="https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_TAG="v1.1.1"                                   # latest GitHub release when this was set up (2026-12-04)
LLAMA_CPP_COMMIT="1579b02545274244eb159d204218d8dfab37baf0"
QWEN_REPO="Qwen/Qwen2.5-0.5B-Instruct";            QWEN_REV="7ae557604adf67be50417f59c2c2f167def9a775"
# meta-llama/Llama-3.2-1B-Instruct is gated (no token). alpindale/Llama-3.2-1B-Instruct is a byte-identical mirror:
# the HF tree API (works without auth even for gated repos) lists the same git blob ids for config.json,
# generation_config.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json and model.safetensors
# (verified below with `git hash-object`; model.safetensors additionally by sha256 against the LFS oid).
LLAMA_REPO="alpindale/Llama-3.2-1B-Instruct";      LLAMA_REV="f92201d8185818a9d079b3b52efdab4b68bdd17f"
WIKITEXT_ZIP_URL="https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"   # as in scripts/get-wikitext-2.sh
WIKITEXT_PARQUET_URL="https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_TEST_SHA256="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"

# expected git blob ids of meta-llama/Llama-3.2-1B-Instruct (from the HF tree API)
declare -A META_BLOB=(
  [config.json]=3e3aaf51a035cb5092d9f6827a0dc074657ba88c
  [generation_config.json]=75ae08310d6d23df373ee2644b497192b3cce6d8
  [special_tokens_map.json]=02ee80b6196926a5ad790a004d9efd6ab1ba6542
  [tokenizer.json]=5cc5f00a5b203e90a27a3bd60d1ec393b07971e8
  [tokenizer_config.json]=4ff488a165e900e5129cda7c20ab32d568d2a475
)
LLAMA_SAFETENSORS_SHA256="1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f"

mkdir -p "$ROOT"/{hf,models,data,logs}
LOGS="$ROOT/logs"
PY="$ROOT/venv/bin/python"
LC="$ROOT/llama.cpp"
BIN="$LC/build/bin"
log() { printf '\n==== %s\n' "$*" >&2; }

# ---- 1. python venv -------------------------------------------------------------------------------------------
setup_venv() {
  [ -f "$ROOT/READY_venv" ] && { log "venv: already READY"; return; }
  log "venv"
  python3 -m venv "$ROOT/venv"
  "$ROOT/venv/bin/pip" install -q --upgrade pip
  "$ROOT/venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$ROOT/venv/bin/pip" install -q transformers safetensors numpy sentencepiece pandas matplotlib \
      huggingface_hub pyarrow tokenizers
  # gguf-py comes from the pinned llama.cpp checkout (installed in setup_llamacpp, needs the checkout first)
  checkout_llamacpp
  "$ROOT/venv/bin/pip" install -q -e "$LC/gguf-py"
  touch "$ROOT/READY_venv"
}

# ---- 2. llama.cpp ---------------------------------------------------------------------------------------------
checkout_llamacpp() {
  if [ ! -d "$LC/.git" ]; then
    git clone --depth 1 --branch "$LLAMA_CPP_TAG" "$LLAMA_CPP_URL" "$LC"
  fi
  local got; got="$(git -C "$LC" rev-parse HEAD)"
  [ "$got" = "$LLAMA_CPP_COMMIT" ] || { echo "llama.cpp commit mismatch: $got != $LLAMA_CPP_COMMIT" >&2; exit 1; }
}

setup_llamacpp() {
  [ -f "$ROOT/READY_llamacpp" ] && { log "llama.cpp: already READY"; return; }
  log "llama.cpp $LLAMA_CPP_TAG"
  checkout_llamacpp
  # CPU-only Release. GGML_NATIVE=ON => -march=native (AVX2/FMA/F16C on this Milan VM). OpenMP, llamafile (tinyBLAS) and
  # CPU_REPACK (q4_0 8x8 interleave) are left at their defaults (ON) because that is what a stock llama.cpp build does.
  cmake -S "$LC" -B "$LC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF -DGGML_METAL=OFF \
        -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
        -DBUILD_SHARED_LIBS=ON > "$LOGS/cmake_cfg.log" 2>&1
  # (the umbrella `llama` app target needs the server/cli impl libs we disable; build the tools we need explicitly)
  ninja -C "$LC/build" -j"$JOBS" llama-bench llama-perplexity llama-quantize llama-simple llama-tokenize \
        llama-completion llama-gguf llama-eval-callback > "$LOGS/build.log" 2>&1
  for t in llama-bench llama-perplexity llama-quantize llama-simple llama-tokenize; do test -x "$BIN/$t"; done
  touch "$ROOT/READY_llamacpp"
}

# ---- 3. HF checkpoints ----------------------------------------------------------------------------------------
hf_get() { # repo rev dir files...
  local repo="$1" rev="$2" dir="$ROOT/hf/$3"; shift 3
  mkdir -p "$dir"
  for f in "$@"; do
    [ -s "$dir/$f" ] || curl -sL --fail -o "$dir/$f" "https://huggingface.co/$repo/resolve/$rev/$f"
  done
}

setup_hf() {
  log "HF checkpoints"
  hf_get "$QWEN_REPO" "$QWEN_REV" Qwen2.5-0.5B-Instruct \
      config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json LICENSE README.md
  hf_get "$LLAMA_REPO" "$LLAMA_REV" Llama-3.2-1B-Instruct \
      config.json generation_config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json \
      LICENSE.txt USE_POLICY.md
  local d="$ROOT/hf/Llama-3.2-1B-Instruct" f
  for f in "${!META_BLOB[@]}"; do
    [ "$(git hash-object "$d/$f")" = "${META_BLOB[$f]}" ] || { echo "Llama mirror differs from meta-llama: $f" >&2; exit 1; }
  done
  [ "$(sha256sum "$d/model.safetensors" | cut -d' ' -f1)" = "$LLAMA_SAFETENSORS_SHA256" ] \
    || { echo "Llama safetensors sha256 mismatch" >&2; exit 1; }
}

# ---- 4. GGUFs -------------------------------------------------------------------------------------------------
make_family() { # hf_dir_name gguf_prefix ready_file
  local hf="$ROOT/hf/$1" pre="$2" ready="$3" t
  [ -f "$ROOT/$ready" ] && { log "$pre: already READY"; return; }
  log "GGUF $pre"
  for t in f32 f16 q8_0; do
    [ -s "$ROOT/models/$pre-$t.gguf" ] || \
      "$PY" "$LC/convert_hf_to_gguf.py" "$hf" --outtype "$t" --outfile "$ROOT/models/$pre-$t.gguf" 2>&1 \
        | tr '\r' '\n' | grep -v 'Writing:' > "$LOGS/convert_${pre}_$t.log"
  done
  # q4_0: --pure => every quantized (2D) weight, including token_embd, is Q4_0. Quantize from the lossless f32 GGUF.
  [ -s "$ROOT/models/$pre-q4_0.gguf" ] || \
    "$BIN/llama-quantize" --pure "$ROOT/models/$pre-f32.gguf" "$ROOT/models/$pre-q4_0.gguf" q4_0 "$JOBS" \
      > "$LOGS/quant_${pre}_q4_0.log" 2>&1
  touch "$ROOT/$ready"
}

setup_models() {
  make_family Qwen2.5-0.5B-Instruct qwen2.5-0.5b-instruct READY_models_qwen
  make_family Llama-3.2-1B-Instruct llama-3.2-1b-instruct READY_models_llama
  "$PY" -I "$REPO_DIR/scripts/tensor_types.py" "$ROOT/models/TENSOR_TYPES.md" \
      "$ROOT"/models/qwen2.5-0.5b-instruct-{f32,f16,q8_0,q4_0}.gguf "$ROOT"/models/llama-3.2-1b-instruct-{f32,f16,q8_0,q4_0}.gguf
}

# ---- 5. WikiText-2 raw test -----------------------------------------------------------------------------------
setup_data() {
  [ -f "$ROOT/READY_data" ] && { log "data: already READY"; return; }
  log "wikitext-2 raw test"
  local dl="$ROOT/data/dl" out="$ROOT/data/wiki.test.raw"
  mkdir -p "$dl"
  if curl -sL --fail -o "$dl/wikitext-2-raw-v1.zip" "$WIKITEXT_ZIP_URL"; then
    # same file llama.cpp's scripts/get-wikitext-2.sh extracts (wikitext-2-raw/wiki.test.raw)
    "$PY" -I -c "import zipfile,sys; open(sys.argv[2],'wb').write(zipfile.ZipFile(sys.argv[1]).read('wikitext-2-raw/wiki.test.raw'))" \
        "$dl/wikitext-2-raw-v1.zip" "$out"
  else
    # fallback: reconstruct from the HF parquet. The dataset stores the original " \n" blank lines as '' rows, so
    # rows == '' map back to " \n"; every other row already ends with "\n". Verified byte-identical to the zip version.
    curl -sL --fail -o "$dl/test.parquet" "$WIKITEXT_PARQUET_URL"
    "$PY" -I -c "
import sys, pyarrow.parquet as pq
rows = pq.read_table(sys.argv[1]).to_pandas()['text'].tolist()
open(sys.argv[2], 'wb').write(''.join(r if r != '' else ' \n' for r in rows).encode('utf-8'))" "$dl/test.parquet" "$out"
  fi
  [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$WIKITEXT_TEST_SHA256" ] || { echo "wiki.test.raw sha256 mismatch" >&2; exit 1; }
  touch "$ROOT/READY_data"
}

# ---- 6. ASSETS.md ---------------------------------------------------------------------------------------------
write_assets_md() {
  log "ASSETS.md"
  LLM_ASSETS="$ROOT" LLAMA_CPP_TAG="$LLAMA_CPP_TAG" LLAMA_CPP_COMMIT="$LLAMA_CPP_COMMIT" \
  QWEN_REPO="$QWEN_REPO" QWEN_REV="$QWEN_REV" LLAMA_REPO="$LLAMA_REPO" LLAMA_REV="$LLAMA_REV" \
    "$PY" -I "$REPO_DIR/scripts/assets_report.py" > "$ROOT/ASSETS.md"
}

setup_venv
setup_llamacpp
setup_hf
setup_models
setup_data
write_assets_md
log "done; see $ROOT/ASSETS.md"
