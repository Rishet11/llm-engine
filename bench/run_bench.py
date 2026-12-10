#!/usr/bin/env python3
"""Throughput benchmark: llama.cpp (llama-bench) vs this engine (`llm bench`), with a memory-bandwidth roofline.

For every model x quant x thread count x flash-attn setting it runs
    llama-bench -m X -p 512 -n 128 -r 5 -t T -fa {0|1} -o json            (reference; repack ON = stock default)
    llm bench --model X -p 512 -n 128 -r 5 -t T --json                     (this engine, skipped if the binary is missing)
interleaved (A B A B ... for --rounds rounds, so slow drift of the shared VM hits both engines alike) and appends the raw
results to results/raw/bench_raw_<tag>.jsonl (resume-able: finished invocations are skipped). `report` then pools the repetitions
and writes results/bench.csv, results/bench.md, results/bench_*.png (plot_bench.py) and results/bench_meta.json
(tag other than 'main' => results/bench_<tag>.* , e.g. --tag ref for the llama.cpp-only reference sweep).

Noise control (this is a shared KVM guest): before every invocation the script waits for the machine to be idle (CPU use of
foreign processes below --idle-thresh, measured from /proc/stat; waits at most 90 s, the VM is never fully idle); during the invocation it records VM steal time and the CPU
share consumed by foreign processes (/proc/stat total busy minus the child's own rusage). Invocations with foreign load or
steal above --noise-thresh are flagged `noisy` and re-run (up to --retries); persistently noisy ones are kept but marked.

Roofline (tg128): tok/s ceiling = measured read bandwidth at the same thread count (bench/stream, read-sum kernel,
results/stream.csv) / bytes read per token (bench/bytes_per_token.py: all block weights + LM head (the full tied token_embd
matrix when there is no output.weight) + mean KV bytes over the 128 tokens).

usage:
    run_bench.py run    [--models qwen,llama] [--quants f16,q8_0,q4_0] [--threads 1,2,4,8] [--fa 0,1] [--engines llama,ours]
                        [--rounds 1] [--reps 5] [--llm build/llm]
    run_bench.py report
"""
import argparse
import csv
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("ASSETS_ROOT", "/tmp/llm-assets")
LLAMA_BENCH = os.path.join(ASSETS, "llama.cpp/build/bin/llama-bench")
MODELS_DIR = os.path.join(ASSETS, "models")
RESULTS = os.path.join(REPO, "results")
RAW_DIR = os.path.join(RESULTS, "raw")
FAMILIES = {"qwen": "qwen2.5-0.5b-instruct", "llama": "llama-3.2-1b-instruct"}
MACHINE_LABEL = "AMD EPYC 7003 cloud VM, 8 vCPU"
LLAMA_CPP = "v1.1.1 (1579b02545274244eb159d204218d8dfab37baf0)"


# ------------------------------------------------------------------------------------------------ machine / noise
def cpu_model():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def read_stat():
    """(busy_jiffies_excluding_idle_and_iowait, total_jiffies, steal_jiffies)"""
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    user, nice, system, idle, iowait, irq, softirq, steal = (v + [0] * 8)[:8]
    total = user + nice + system + idle + iowait + irq + softirq + steal
    busy = user + nice + system + irq + softirq
    return busy, total, steal


CLK = os.sysconf("SC_CLK_TCK")


def foreign_load(duration=2.0):
    b0, t0, s0 = read_stat()
    time.sleep(duration)
    b1, t1, s1 = read_stat()
    dt = max(1, t1 - t0)
    return (b1 - b0) / dt, (s1 - s0) / dt           # busy fraction of all CPUs, steal fraction


OTHER_LOCK = "/tmp/ownbench/BENCH_RUNNING"        # the core agent marks its own timing runs with this file


def wait_idle(thresh, timeout=90):
    # someone else is timing something (core agent's lock file): never overlap with it (give up after 30 min)
    dl = time.time() + 1800
    while os.path.exists(OTHER_LOCK) and time.time() < dl:
        time.sleep(3.0)
    t0 = time.time()
    quiet = 0
    last = None
    while time.time() - t0 < timeout:
        busy, steal = foreign_load(2.0)
        last = busy
        if busy < thresh:
            quiet += 1
            if quiet >= 2:
                return True, busy
        else:
            quiet = 0
        time.sleep(1.0)
    print(f"  WARNING: machine not idle after {timeout}s (last busy {last:.2f}); continuing", file=sys.stderr)
    return False, last


def proc_cpu_seconds(pid):
    """utime+stime of a process (all its threads) in seconds, or None if it is gone."""
    try:
        f = open(f"/proc/{pid}/stat").read()
        rest = f[f.rindex(")") + 2:].split()
        return (int(rest[11]) + int(rest[12])) / CLK
    except (OSError, ValueError, IndexError):
        return None


def timed(cmd, abort_thresh=None, abort_window=15, hard_timeout=1500):
    """Run cmd; sample the machine once per second while it runs.

    Returns (stdout, stderr, rc, noise). `noise`: wall_s, foreign_cpu (mean fraction of the whole VM used by processes other
    than the benchmark, from /proc/stat busy time minus the child's own CPU time), foreign_p90 / foreign_max (over 1 s
    intervals), steal (hypervisor steal fraction), child_cpu_s, loadavg1.
    """
    import threading
    ncpu = os.cpu_count()
    b0, t0, s0 = read_stat()
    w0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    res = {}
    th = threading.Thread(target=lambda: res.update(zip(("out", "err"), p.communicate())))
    th.start()
    intervals = []
    aborted = None
    pb, pt, ps = b0, t0, s0
    pc, pw = proc_cpu_seconds(p.pid), w0
    last_child = pc or 0.0
    while th.is_alive():
        th.join(1.0)
        b1, t1, s1 = read_stat()
        c1, w1 = proc_cpu_seconds(p.pid), time.time()
        if c1 is None or pc is None:
            break
        cap = max(1e-6, (w1 - pw) * ncpu)
        intervals.append(max(0.0, (b1 - pb) / CLK - (c1 - pc)) / cap)
        pb, pt, ps, pc, pw = b1, t1, s1, c1, w1
        last_child = c1
        # Spin-barrier threads collapse (10-50x) when another process shares a vCPU with them, so a sustained foreign load
        # makes the whole invocation meaningless: kill it early and let the caller wait for a quiet window and retry.
        if abort_thresh is not None and len(intervals) >= abort_window and w1 - w0 > 20:
            recent = intervals[-abort_window:]
            if sum(recent) / len(recent) > abort_thresh:
                aborted = f"sustained foreign load {sum(recent) / len(recent):.3f} > {abort_thresh:.3f}"
        if w1 - w0 > hard_timeout:
            aborted = f"timeout after {hard_timeout}s"
        if aborted:
            p.kill()
            break
    th.join()
    w1 = time.time()
    b1, t1, s1 = read_stat()
    if aborted:
        p.wait()
    cap_total = max(1e-6, (w1 - w0) * ncpu)
    child = last_child
    foreign = max(0.0, (b1 - b0) / CLK - child) / cap_total
    steal = (s1 - s0) / CLK / cap_total
    iv = sorted(intervals) or [foreign]
    return res.get("out", ""), res.get("err", ""), p.returncode, dict(
        wall_s=round(w1 - w0, 1), foreign_cpu=round(foreign, 4), foreign_p90=round(iv[int(0.9 * (len(iv) - 1))], 4),
        foreign_max=round(iv[-1], 4), steal=round(steal, 4), child_cpu_s=round(child, 1),
        loadavg1=float(open("/proc/loadavg").read().split()[0]), aborted=aborted)


# ----------------------------------------------------------------------------------------------------- running
def model_path(family, quant):
    return os.path.join(MODELS_DIR, f"{FAMILIES[family]}-{quant}.gguf")


def run_llama_bench(path, threads, fa, reps, abort_thresh=None):
    cmd = [LLAMA_BENCH, "-m", path, "-p", "512", "-n", "128", "-r", str(reps), "-t", str(threads), "-fa", str(fa),
           "-o", "json"]
    out, err, rc, noise = timed(cmd, abort_thresh)
    if noise["aborted"]:
        return None, noise, " ".join(cmd)
    if rc != 0:
        raise RuntimeError(f"llama-bench failed ({rc}): {err[-500:]}")
    res = {}
    for e in json.loads(out):
        if e["n_prompt"] == 512 and e["n_gen"] == 0:
            res["pp512"] = e["samples_ts"]
        elif e["n_prompt"] == 0 and e["n_gen"] == 128:
            res["tg128"] = e["samples_ts"]
    return res, noise, " ".join(cmd)


def run_ours(llm, path, threads, reps, abort_thresh=None):
    cmd = [llm, "bench", "--model", path, "-p", "512", "-n", "128", "-r", str(reps), "-t", str(threads), "--json"]
    out, err, rc, noise = timed(cmd, abort_thresh)
    if noise["aborted"]:
        return None, noise, " ".join(cmd)
    if rc != 0:
        raise RuntimeError(f"llm bench failed ({rc}): {err[-500:]}")
    j = json.loads(out.strip().splitlines()[-1])
    return {"pp512": j["pp"]["tps"], "tg128": j["tg"]["tps"]}, noise, " ".join(cmd)


def raw_path(tag):
    return os.path.join(RAW_DIR, f"bench_raw_{tag}.jsonl")


def suffix(tag):
    return "" if tag == "main" else f"_{tag}"


def load_raw(tag):
    rows = []
    if os.path.exists(raw_path(tag)):
        for l in open(raw_path(tag)):
            if l.strip():
                rows.append(json.loads(l))
    return rows


def cmd_run(a):
    llm = os.path.abspath(a.llm)
    os.makedirs(RAW_DIR, exist_ok=True)
    engines = a.engines.split(",")
    if "ours" in engines and not os.access(llm, os.X_OK):
        print(f"engine binary {llm} not found; running llama.cpp only", file=sys.stderr)
        engines = [e for e in engines if e != "ours"]
    prev = {}
    for r in load_raw(a.tag):
        if not r["results"]:
            continue                                        # aborted attempts do not count against the retry budget
        k0 = (r["engine"], r["family"], r["quant"], r["threads"], r["fa"], r["round"])
        prev.setdefault(k0, []).append(r)
    # finished = one clean attempt, or all attempts used up (the least-disturbed attempt is chosen at report time)
    done = {k0 for k0, rs in prev.items() if any(not x["noisy"] for x in rs) or len(rs) >= a.retries + 1}
    fas = a.fa.split(",")
    configs = [(f, q, t) for t in [int(x) for x in a.threads.split(",")] for f in a.models.split(",")
               for q in a.quants.split(",")]          # thread count outermost: list the important ones (8, 4) first
    # per round: llama.cpp (first fa) -> ours -> llama.cpp (remaining fa): the engines are interleaved; the engine runs once per
    # round (single attention path, recorded with fa="n/a"). Only thread counts in --fa-full-threads get every fa value; the
    # others use the first one (stock default = flash attention enabled), to bound the runtime of the 1- and 2-thread runs.
    full_threads = {int(x) for x in a.fa_full_threads.split(",") if x}

    def order_for(t):
        order = []
        for rnd in range(a.rounds):
            for i, fa in enumerate(fas if t in full_threads else fas[:1]):
                if "llama" in engines:
                    order.append(("llama", fa, rnd))
                if i == 0 and "ours" in engines:
                    order.append(("ours", "n/a", rnd))
        return order

    total = sum(len(order_for(t)) for (_, _, t) in configs)
    k = 0
    lock = os.path.join(ASSETS, "BENCH_RUNNING")
    with open(lock, "w") as f:
        f.write(f"run_bench.py pid {os.getpid()} started {time.strftime('%F %T')}; {total} invocations; please keep the CPU free\n")
    import atexit
    import signal

    def cleanup(*_):
        if os.path.exists(lock):
            os.remove(lock)
    atexit.register(cleanup)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: (cleanup(), os._exit(143)))
    for (fam, q, t) in configs:
        path = model_path(fam, q)
        if not os.path.exists(path):
            print(f"missing {path}", file=sys.stderr)
            continue
        for (eng, fa, rnd) in order_for(t):
            k += 1
            key = (eng, fam, q, t, fa, rnd)
            if key in done:
                print(f"[{k}/{total}] skip (done) {key}")
                continue
            # tolerated foreign load (fraction of the VM): the benchmark's threads are unaffected as long as at least t+0.5
            # CPUs worth of capacity are free; with all CPUs in use even a third of a CPU taken by another process hurts
            ncpu = os.cpu_count() or 8
            thr = a.idle_thresh if a.idle_thresh is not None else max(0.04, (ncpu - t - 0.5) / ncpu)
            attempt, aborts = len(prev.get(key, [])), 0
            while attempt <= a.retries and aborts <= a.max_aborts:
                ok, idle = wait_idle(thr)
                print(f"[{k}/{total}] {eng} {fam}-{q} t={t} fa={fa} round={rnd} attempt={attempt} (idle pre-check {idle:.3f})",
                      flush=True)
                try:
                    if eng == "llama":
                        res, noise, cmd = run_llama_bench(path, t, fa, a.reps, thr)
                    else:
                        res, noise, cmd = run_ours(llm, path, t, a.reps, thr)
                except RuntimeError as e:
                    print("  ERROR:", e, file=sys.stderr)
                    break
                if res is None:
                    rec = dict(tag=a.tag, engine=eng, family=fam, quant=q, threads=t, fa=fa, round=rnd, cmd=cmd, noisy=True,
                               final=True, attempt=attempt, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), results=None, **noise)
                    with open(raw_path(a.tag), "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"  ABORTED: {noise['aborted']}; waiting for a quieter machine", flush=True)
                    aborts += 1
                    wait_idle(thr, timeout=300)
                    continue
                cv = max(statistics.stdev(v) / statistics.mean(v) for v in res.values() if len(v) > 1)
                noise["cv"] = round(cv, 3)
                noisy = (noise["foreign_cpu"] > thr or noise["steal"] > 0.03 or noise["foreign_p90"] > 1.5 * thr or cv > 0.10)
                final = True                                  # selection among attempts happens in `report`
                rec = dict(tag=a.tag, engine=eng, family=fam, quant=q, threads=t, fa=fa, round=rnd, cmd=cmd, noisy=noisy,
                           final=final, attempt=attempt, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), results=res, **noise)
                with open(raw_path(a.tag), "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  pp512 {statistics.mean(res['pp512']):.1f} t/s, tg128 {statistics.mean(res['tg128']):.2f} t/s; "
                      f"foreign mean/p90/max={noise['foreign_cpu']:.3f}/{noise['foreign_p90']:.3f}/{noise['foreign_max']:.3f} "
                      f"steal={noise['steal']:.3f} cv={cv:.3f} noisy={noisy}", flush=True)
                attempt += 1
                if not noisy:
                    break
    print("raw results in", raw_path(a.tag))


# --------------------------------------------------------------------------------------------------- reporting
def mean_std(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def read_stream_bw():
    """{threads: best read GB/s} from results/stream.csv (written by bench/run_stream.sh)."""
    bw = {}
    p = os.path.join(RESULTS, "stream.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if r["kernel"] in ("read", "read_dyn"):          # larger of static / dynamic scheduling
                t = int(r["threads"])
                bw[t] = max(bw.get(t, 0.0), float(r["best_gbps"]))
    return bw


def cmd_report(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bytes_per_token import bytes_per_token
    groups = {}
    for r in load_raw(a.tag):
        groups.setdefault((r["engine"], r["family"], r["quant"], r["threads"], r["fa"], r["round"]), []).append(r)
    # per invocation key: the least-disturbed attempt (clean ones first, then lowest rep-to-rep CV + foreign CPU + steal)
    raw = [min(rs, key=lambda x: (x["noisy"], x.get("cv", 0.0) + x["foreign_cpu"] + x["steal"]))
           for rs in ([x for x in g if x["results"]] for g in groups.values()) if rs]
    if not raw:
        sys.exit(f"no raw results for tag {a.tag}; run `run_bench.py run --tag {a.tag}` first")
    bw = read_stream_bw()
    # pool repetitions over rounds
    pooled = {}
    noisy_n = {}
    fl = {}
    for r in raw:
        for test, samples in r["results"].items():
            k = (r["engine"], r["family"], r["quant"], r["threads"], r["fa"], test)
            pooled.setdefault(k, []).extend(samples)
            noisy_n[k] = noisy_n.get(k, 0) + (1 if r["noisy"] else 0)
            fl.setdefault(k, []).append(r["foreign_cpu"])
    bpt = {}
    rows = []
    cpu = cpu_model()
    for k in sorted(pooled, key=lambda k: (k[1], ["f32", "f16", "q8_0", "q4_0"].index(k[2]), k[3], k[4], k[5], k[0])):
        eng, fam, q, t, fa, test = k
        m, s = mean_std(pooled[k])
        path = model_path(fam, q)
        if path not in bpt:
            bpt[path] = bytes_per_token(path)
        ceil = pct = None
        if test == "tg128" and t in bw:
            ceil = bw[t] * 1e9 / bpt[path]["total_bytes"]
            pct = 100.0 * m / ceil
        rows.append(dict(engine="llama.cpp" if eng == "llama" else "ours", model=FAMILIES[fam], quant=q, threads=t, test=test,
                         tps_mean=round(m, 3), tps_std=round(s, 3), n_runs=len(pooled[k]),
                         flash_attn=fa if eng == "llama" else "n/a",
                         tps_median=round(statistics.median(pooled[k]), 3), tps_max=round(max(pooled[k]), 3),
                         noisy_invocations=noisy_n[k], foreign_cpu=round(statistics.mean(fl[k]), 3),
                         read_bw_gbps=bw.get(t) if test == "tg128" else None,
                         bytes_per_token_mb=round(bpt[path]["total_bytes"] / 1e6, 2) if test == "tg128" else None,
                         ceiling_tps=round(ceil, 2) if ceil else None, pct_of_ceiling=round(pct, 1) if pct else None,
                         machine=MACHINE_LABEL, cpu=cpu, n_vcpu=os.cpu_count(), llama_cpp=LLAMA_CPP))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"bench{suffix(a.tag)}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_md(rows, raw, bw, bpt, a.tag)
    meta = dict(machine=MACHINE_LABEL, cpu=cpu, n_vcpu=os.cpu_count(), kernel=platform.release(), llama_cpp=LLAMA_CPP,
                stream_read_gbps=bw, invocations=len(raw),
                noisy_final_invocations=sum(1 for r in raw if r["noisy"]),
                max_steal=max(r["steal"] for r in raw), max_foreign_cpu=max(r["foreign_cpu"] for r in raw),
                commands=sorted({re.sub(r"-m \S+", "-m MODEL", r["cmd"]) for r in raw}),
                bytes_per_token={os.path.basename(p): v for p, v in bpt.items()})
    json.dump(meta, open(os.path.join(RESULTS, f"bench{suffix(a.tag)}_meta.json"), "w"), indent=1)
    try:
        import plot_bench
        plot_bench.plot(rows, bw, prefix=f"bench{suffix(a.tag)}")
    except ImportError as e:
        print("plotting skipped:", e)
    print(f"wrote results/bench{suffix(a.tag)}.csv / .md / _meta.json / PNGs")


def write_md(rows, raw, bw, bpt, tag):
    idx = {}
    for r in rows:
        idx[(r["engine"], r["model"], r["quant"], r["threads"], r["flash_attn"], r["test"])] = r
    keys = sorted({(r["model"], r["quant"], r["threads"]) for r in rows},
                  key=lambda k: (k[0], ["f32", "f16", "q8_0", "q4_0"].index(k[1]), k[2]))
    fas = sorted({r["flash_attn"] for r in rows if r["engine"] == "llama.cpp"}, reverse=True)   # fa=1 (stock) first
    has_ours = any(r["engine"] == "ours" for r in rows)

    def cell(r):
        return f"{r['tps_mean']:.1f} ± {r['tps_std']:.1f}" if r else "-"

    L = [f"# Benchmark: llama.cpp {LLAMA_CPP.split()[0]}" + (" vs this engine" if has_ours else " reference numbers (engine not run)"), "",
         f"Machine: **{MACHINE_LABEL}** ({cpu_model()}), shared KVM guest, AVX2/FMA/F16C, no AVX-512, no GPU. "
         "llama-bench semantics: `-p 512 -n 128 -r 5`, one warm-up run excluded, tokens/s = mean ± sample std over the "
         "repetitions (pooled over rounds when >1). pp512 = one 512-token batch from an empty cache; tg128 = 128 sequential "
         "single-token decodes from an empty cache. llama.cpp: CPU-only Release build, GGML_NATIVE, OpenMP, "
         "q4_0 weights repacked to the 8x8 interleaved layout on AVX2 (stock default), KV f16.", ""]
    if bw:
        L.append("Measured memory read bandwidth (bench/stream read-sum kernels, 512 MiB array, best of all passes/iterations): " +
                 ", ".join(f"{t}T {v:.1f} GB/s" for t, v in sorted(bw.items())) + ".")
        L.append("")
    nn = sum(1 for r in raw if r["noisy"])
    L.append(f"Noise: {len(raw)} invocations; {nn} still above the noise threshold after retries "
             f"(max steal {max(r['steal'] for r in raw)*100:.2f}%, max foreign CPU load {max(r['foreign_cpu'] for r in raw)*100:.2f}% of the VM).")
    L.append("")
    for test, title in (("tg128", "Token generation (tg128, tokens/s)"), ("pp512", "Prompt processing (pp512, tokens/s)")):
        L += [f"## {title}", ""]
        hdr = ["model", "quant", "thr"] + [f"llama.cpp fa={fa}" + (" (stock)" if fa == "1" else "") for fa in fas]
        if has_ours:
            hdr += ["ours", "ours / best llama.cpp same-T"]
        if test == "tg128":
            hdr += ["BW GB/s", "MB/token", "ceiling t/s", "llama.cpp best % ceil"] + (["ours % ceil"] if has_ours else [])
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + "|".join(["---"] * 3 + ["---:"] * (len(hdr) - 3)) + "|")
        for (model, q, t) in keys:
            ll = [idx.get(("llama.cpp", model, q, t, fa, test)) for fa in fas]
            if not any(ll):
                continue
            ours = idx.get(("ours", model, q, t, "n/a", test))
            best = max((x for x in ll if x), key=lambda x: x["tps_mean"])
            row = [model.split("-instruct")[0], q, str(t)] + [cell(x) for x in ll]
            if has_ours:
                row += [cell(ours), f"{ours['tps_mean']/best['tps_mean']:.2f}x" if ours else "-"]
            if test == "tg128":
                ref = best
                row += [f"{ref['read_bw_gbps']:.1f}" if ref["read_bw_gbps"] else "-",
                        f"{ref['bytes_per_token_mb']:.0f}" if ref["bytes_per_token_mb"] else "-",
                        f"{ref['ceiling_tps']:.1f}" if ref["ceiling_tps"] else "-",
                        f"{ref['pct_of_ceiling']:.0f}%" if ref["pct_of_ceiling"] else "-"]
                if has_ours:
                    row += [f"{ours['pct_of_ceiling']:.0f}%" if ours and ours["pct_of_ceiling"] else "-"]
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    L += ["Ceiling = measured read bandwidth at the same thread count / bytes read per token (all block weights + LM head "
          "(the full tied `token_embd` matrix, both models are tied) + mean KV bytes over the 128 tokens). Where "
          "'% ceil' is far below 100% the engine is limited by compute / synchronisation at that thread count, not by DRAM.", ""]
    open(os.path.join(RESULTS, f"bench{suffix(tag)}.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", default="qwen,llama")
    r.add_argument("--quants", default="f16,q8_0,q4_0")
    r.add_argument("--threads", default="4,8,2,1")
    r.add_argument("--fa", default="1,0", help="llama-bench -fa values (fa=1 is what llama.cpp's default 'auto' resolves to on this CPU; fa=0 is the non-flash attention "
                        "path that the token-match reference uses). The first value is used at every thread count, the rest only at --fa-full-threads")
    r.add_argument("--fa-full-threads", default="", help="thread counts that run every --fa value; all other thread counts run only the first --fa value (default: none, e.g. use 8,4 to also run fa=0 there)")
    r.add_argument("--engines", default="llama,ours")
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--llm", default=os.path.join(REPO, "build", "llm"))
    r.add_argument("--tag", default="main", help="result set name; raw file results/raw/bench_raw_<tag>.jsonl, outputs results/bench[_<tag>].*")
    r.add_argument("--idle-thresh", type=float, default=None,
                   help="max foreign CPU fraction (of the whole VM) to start/accept/keep a run; default max(0.04, (ncpu - threads - 0.5)/ncpu), "
                        "i.e. 4%% with all CPUs in use, 44%% with 4 threads. This VM is shared with other projects' jobs and is "
                        "never fully idle (measured minimum 6%%, median ~20%% foreign load)")
    r.add_argument("--retries", type=int, default=3)
    r.add_argument("--max-aborts", type=int, default=6, help="give up on an invocation after this many aborted attempts (this process)")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--tag", default="main")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
