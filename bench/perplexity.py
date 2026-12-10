#!/usr/bin/env python3
"""Perplexity on WikiText-2 (raw test): llama.cpp's llama-perplexity vs this engine's `llm perplexity`, identical settings.

Settings (fixed, documented in docs/CLI_CONTRACT.md section 6): -c 512 --chunks K with K = 40 by default (the first 40
non-overlapping 512-token chunks = 20,480 tokens, 10,200 scored positions; the full file is ~570 chunks for Llama-3 and takes
~15x longer). Scoring = second half of each chunk, BOS handling and exp(mean NLL) exactly as llama-perplexity does.

    perplexity.py [--models qwen,llama] [--quants f32,f16,q8_0,q4_0] [--chunks 40] [-t 8] [--llm build/llm] [--refresh]

llama.cpp results are cached in results/raw/ppl_llama.jsonl (key: model, quant, chunks, ctx); our engine is always re-run.
Writes results/perplexity.csv (engine, model, quant, ppl, ppl_err, chunks, ctx, threads, seconds) and results/perplexity.md,
and checks |ours/theirs - 1| <= 1% per model x quant (exit code 1 on failure, 0 if all pass or the engine is not built yet).
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("LLM_ASSETS") or os.environ.get("ASSETS_ROOT") or "/tmp/llm-assets"
LLAMA_PPL = os.path.join(ASSETS, "llama.cpp/build/bin/llama-perplexity")
WIKI = os.path.join(ASSETS, "data/wiki.test.raw")
MODELS_DIR = os.path.join(ASSETS, "models")
RESULTS = os.path.join(REPO, "results")
RAW = os.path.join(RESULTS, "raw", "ppl_llama.jsonl")
FAMILIES = {"qwen": "qwen2.5-0.5b-instruct", "llama": "llama-3.2-1b-instruct"}
TOL = 0.01


def run_llama(path, chunks, ctx, threads):
    cmd = [LLAMA_PPL, "-m", path, "-f", WIKI, "-c", str(ctx), "--chunks", str(chunks), "-t", str(threads)]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed ({p.returncode}):\n{p.stdout[-800:]}")
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", p.stdout)
    if not m:
        raise RuntimeError("could not parse llama-perplexity output:\n" + p.stdout[-800:])
    running = [float(x) for x in re.findall(r"\[\d+\]([0-9.]+),", p.stdout)]
    n_chunks = int(re.search(r"calculating perplexity over (\d+) chunks", p.stdout).group(1))
    return dict(ppl=float(m.group(1)), ppl_err=float(m.group(2)), chunks=n_chunks, ctx=ctx, seconds=round(dt, 1),
                running_ppl=running, cmd=" ".join(cmd))


def run_ours(llm, path, chunks, ctx, threads):
    cmd = [llm, "perplexity", "--model", path, "-f", WIKI, "-c", str(ctx), "--chunks", str(chunks), "-t", str(threads), "--json"]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"llm perplexity failed ({p.returncode}):\n{p.stderr[-800:]}")
    j = json.loads(p.stdout.strip().splitlines()[-1])
    return dict(ppl=float(j["ppl"]), ppl_err=float(j["ppl_err"]), chunks=int(j["chunks"]), ctx=int(j["ctx"]),
                seconds=round(dt, 1), nll_per_chunk=j.get("nll_per_chunk"), cmd=" ".join(cmd))


def load_cache():
    c = {}
    if os.path.exists(RAW):
        for l in open(RAW):
            if l.strip():
                r = json.loads(l)
                c[(r["family"], r["quant"], r["chunks"], r["ctx"])] = r
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen,llama")
    ap.add_argument("--quants", default="f32,f16,q8_0,q4_0")
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--llm", default=os.path.join(REPO, "build", "llm"))
    ap.add_argument("--refresh", action="store_true", help="ignore cached llama.cpp results")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    cache = {} if a.refresh else load_cache()
    llm = os.path.abspath(a.llm)
    have_ours = os.access(llm, os.X_OK)
    if not have_ours:
        print(f"engine binary {llm} not found: llama.cpp reference only", file=sys.stderr)
    rows, checks = [], []
    for fam in a.models.split(","):
        for q in a.quants.split(","):
            path = os.path.join(MODELS_DIR, f"{FAMILIES[fam]}-{q}.gguf")
            if not os.path.exists(path):
                print("missing", path, file=sys.stderr)
                continue
            key = (fam, q, a.chunks, a.ctx)
            if key not in cache:
                print(f"llama-perplexity {fam}-{q} ...", flush=True)
                r = run_llama(path, a.chunks, a.ctx, a.threads)
                r.update(family=fam, quant=q)
                with open(RAW, "a") as f:
                    f.write(json.dumps(r) + "\n")
                cache[key] = r
            ref = cache[key]
            rows.append(dict(engine="llama.cpp", model=FAMILIES[fam], quant=q, ppl=ref["ppl"], ppl_err=ref["ppl_err"],
                             chunks=ref["chunks"], ctx=ref["ctx"], threads=a.threads, seconds=ref["seconds"]))
            print(f"  llama.cpp {fam}-{q}: PPL {ref['ppl']:.4f} +/- {ref['ppl_err']:.5f} ({ref['chunks']} chunks, {ref['seconds']} s)")
            if have_ours:
                print(f"llm perplexity {fam}-{q} ...", flush=True)
                try:
                    o = run_ours(llm, path, a.chunks, a.ctx, a.threads)
                except RuntimeError as e:
                    print("  ERROR:", e, file=sys.stderr)
                    checks.append((fam, q, None, ref["ppl"], None))
                    continue
                rows.append(dict(engine="ours", model=FAMILIES[fam], quant=q, ppl=o["ppl"], ppl_err=o["ppl_err"],
                                 chunks=o["chunks"], ctx=o["ctx"], threads=a.threads, seconds=o["seconds"]))
                rel = o["ppl"] / ref["ppl"] - 1.0
                checks.append((fam, q, rel, ref["ppl"], o["ppl"]))
                print(f"  ours      {fam}-{q}: PPL {o['ppl']:.4f} +/- {o['ppl_err']:.5f} ({o['chunks']} chunks, {o['seconds']} s)  "
                      f"rel diff {rel*100:+.4f}%")
    with open(os.path.join(RESULTS, "perplexity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["engine", "model", "quant", "ppl", "ppl_err", "chunks", "ctx", "threads", "seconds"])
        w.writeheader()
        for r in rows:
            r = dict(r, ppl=f"{r['ppl']:.5f}", ppl_err=f"{r['ppl_err']:.5f}")
            w.writerow(r)
    write_md(rows, checks, a)
    ok = all(c[2] is not None and abs(c[2]) <= TOL for c in checks)
    if checks:
        print("\n" + ("PASS" if ok else "FAIL") + f": |ours/llama.cpp - 1| <= {TOL*100:.0f}% for {len(checks)} model x quant combinations")
    sys.exit(0 if ok else 1)


def write_md(rows, checks, a):
    L = ["# WikiText-2 perplexity", "",
         f"`llama-perplexity -m M -f wiki.test.raw -c {a.ctx} --chunks {a.chunks} -t {a.threads}` (llama.cpp v1.1.1) vs "
         f"`llm perplexity` with the same settings. {a.chunks} chunks of {a.ctx} tokens = {a.chunks * a.ctx} tokens, "
         f"{a.chunks * (a.ctx - a.ctx // 2 - 1)} scored (second half of each chunk). The first {a.chunks} chunks only: absolute values "
         "are NOT full-test-set perplexities; only the engine-vs-llama.cpp comparison is meaningful. "
         "AMD EPYC 7003 cloud VM, 8 vCPU.", ""]
    ref = {(r["model"], r["quant"]): r for r in rows if r["engine"] == "llama.cpp"}
    ours = {(r["model"], r["quant"]): r for r in rows if r["engine"] == "ours"}
    L.append("| model | quant | llama.cpp PPL | ours PPL | rel. diff | verdict |")
    L.append("|---|---|---:|---:|---:|---|")
    for (m, q), r in ref.items():
        o = ours.get((m, q))
        if o:
            rel = o["ppl"] / r["ppl"] - 1
            L.append(f"| {m} | {q} | {r['ppl']:.4f} ± {r['ppl_err']:.4f} | {o['ppl']:.4f} ± {o['ppl_err']:.4f} | {rel*100:+.3f}% | "
                     f"{'PASS' if abs(rel) <= TOL else 'FAIL'} |")
        else:
            L.append(f"| {m} | {q} | {r['ppl']:.4f} ± {r['ppl_err']:.4f} | - | - | engine not run |")
    L.append("")
    open(os.path.join(RESULTS, "perplexity.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
