#!/usr/bin/env bash
# Build and run the unit tests in the three configurations the README refers to and keep the ctest output in results/tests/:
#   release  (-O3 -march=native)               -> results/tests/ctest_release.log
#   asan     (-DLLM_SANITIZE=ON, ASan + UBSan) -> results/tests/ctest_asan.log
#   scalar   (-DLLM_FORCE_SCALAR=ON)           -> results/tests/ctest_scalar.log
# Each log starts with the date, kernel, compiler and CPU it was produced on and contains the full (-V) ctest output, i.e. the
# per-test "N checks, 0 failures, 0 SKIPPED" lines.
#
# Heavy (three builds): run it under your machine's job lock, e.g.
#   flock /tmp/vm-bench.lock scripts/run_test_matrix.sh
# The real-model tokenizer goldens need the GGUFs ($LLM_MODELS_DIR, or $LLM_ASSETS/models, default /tmp/llm-assets/models).
# LLM_REQUIRE_MODELS=1 is set here whenever that directory exists, so a missing model is a failure and not a SKIPPED line.
# Exit status 0 iff all three configurations pass.
set -uo pipefail
[ -n "${LLM_EXTRA_PATH:-}" ] && export PATH="$LLM_EXTRA_PATH:$PATH"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/results/tests"
JOBS="${JOBS:-$(nproc)}"
ASSETS="${LLM_ASSETS:-${ASSETS_ROOT:-/tmp/llm-assets}}"
mkdir -p "$OUT"
[ -d "${LLM_MODELS_DIR:-$ASSETS/models}" ] && export LLM_REQUIRE_MODELS=1
CPU="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: *//')"
rc=0
run() {  # name, extra cmake args...
  local name="$1"; shift
  local b="$REPO/build-$name"
  {
    echo "# configuration: $name  ($*)"
    echo "# $(date -u +%FT%TZ)  $(uname -sr)  $(c++ --version | head -1)  cmake $(cmake --version | head -1 | awk '{print $3}')"
    echo "# machine: ${CPU:-unknown CPU}, $(nproc) vCPU; LLM_REQUIRE_MODELS=${LLM_REQUIRE_MODELS:-0}"
    if cmake -S "$REPO" -B "$b" -DCMAKE_BUILD_TYPE=Release -DLLM_BUILD_TESTS=ON "$@" > /dev/null &&
       cmake --build "$b" -j "$JOBS" > "$b/build.log" 2>&1; then
      ctest --test-dir "$b" -V --output-on-failure --timeout 1800
    else
      echo "BUILD FAILED, see $b/build.log"; tail -20 "$b/build.log"; exit 1
    fi
  } 2>&1 | sed "s#$REPO#.#g" > "$OUT/ctest_$name.log"
  local r=${PIPESTATUS[0]}
  echo "$name: exit $r ($(grep -E 'tests passed|tests failed' "$OUT/ctest_$name.log" | tail -1))"
  [ "$r" -eq 0 ] || rc=1
}
run release
run asan -DLLM_SANITIZE=ON
run scalar -DLLM_FORCE_SCALAR=ON
exit $rc
