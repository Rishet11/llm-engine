#!/usr/bin/env bash
# Build and run the STREAM-style bandwidth benchmark; writes results/stream.csv and results/stream.txt.
# Needs a quiet machine (see bench/run_bench.py's idle wait); usage: bench/run_stream.sh [extra stream_bw args]
set -euo pipefail
[ -d /tmp/venv/bin ] && export PATH="/tmp/venv/bin:$PATH"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="${STREAM_BUILD_DIR:-/tmp/llm-assets/build_stream}"
cmake -S "$REPO/bench/stream" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
ninja -C "$B" >/dev/null
mkdir -p "$REPO/results"
{
  echo "# $(date -u +%FT%TZ) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) vCPU; THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a)"
  echo "# loadavg at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  "$B/stream_bw" --csv "$REPO/results/stream.csv" "$@"
} | tee "$REPO/results/stream.txt"
