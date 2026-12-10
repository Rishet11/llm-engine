#!/usr/bin/env bash
# Build and run the STREAM-style bandwidth benchmark; writes results/stream.csv (best over all passes) and results/stream.txt.
# The VM is shared and never idle, so the sweep is repeated PASSES times (default 3) and the best rate per (threads, kernel) is
# kept; "read" = static schedule, "read_dyn" = dynamic 1 MiB chunks (robust to a descheduled thread); the roofline uses the
# larger of the two.   usage: bench/run_stream.sh [--iters N] [--mb M] [...]     env: PASSES=3
set -euo pipefail
[ -n "${LLM_EXTRA_PATH:-}" ] && export PATH="$LLM_EXTRA_PATH:$PATH"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="${STREAM_BUILD_DIR:-${LLM_ASSETS:-${ASSETS_ROOT:-/tmp/llm-assets}}/build_stream}"
PASSES="${PASSES:-3}"
cmake -S "$REPO/bench/stream" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
ninja -C "$B" >/dev/null
mkdir -p "$REPO/results"
TMP="$(mktemp -d)"
{
  echo "# $(date -u +%FT%TZ) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) vCPU; THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a)"
  echo "# loadavg at start: $(cut -d' ' -f1-3 /proc/loadavg); passes: $PASSES (best per cell is kept in stream.csv)"
  for p in $(seq 1 "$PASSES"); do
    echo "# pass $p"
    "$B/stream_bw" --csv "$TMP/pass$p.csv" "$@"
  done
} | tee "$REPO/results/stream.txt"
python3 - "$TMP" "$REPO/results/stream.csv" <<'PY'
import csv, glob, sys
best = {}
files = sorted(glob.glob(sys.argv[1] + "/pass*.csv"))
for f in files:
    for r in csv.DictReader(open(f)):
        k = (int(r["threads"]), r["kernel"])
        if k not in best or float(r["best_gbps"]) > float(best[k]["best_gbps"]):
            best[k] = r
with open(sys.argv[2], "w", newline="") as o:
    w = csv.writer(o)
    w.writerow(["threads", "kernel", "best_gbps", "mean_gbps", "min_gbps", "iters", "array_mib", "passes"])
    for (t, k), r in sorted(best.items()):
        w.writerow([t, k, r["best_gbps"], r["mean_gbps"], r["min_gbps"], r["iters"], r["array_mib"], len(files)])
PY
rm -rf "$TMP"
