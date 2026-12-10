#!/usr/bin/env python3
"""Run every correctness comparison of the engine against llama.cpp and HuggingFace and write results/verification.{md,json}.

    verify_engine.py [--engine build/llm] [--models qwen,llama] [--quants f32,f16,q8_0,q4_0] [-t 8] [--skip tokens,tokenizer,logits]

Per model x quant (the 8 GGUFs in $LLM_ASSETS/models):
  tokens     scripts/compare_tokens.py (generate): 20 prompts x 32 greedy tokens vs results/ref/gen_<model>.jsonl (llama.cpp,
             flash-attn off, f16 KV, prompt evaluated one token at a time). A prompt counts only if all 32 tokens are identical.
  logits     scripts/compare_logits.py: all positions of the 20 prompts, `llm logits` vs
               (a) llama.cpp logits of the same GGUF evaluated one token per decode (the n=1 kernels; engine run with
                   --kv-type f16 like llama.cpp's cache), pass/fail,
               (b) HuggingFace float32 logits (engine run with its default f32 KV cache), for f32 and f16 GGUFs, pass/fail.
             Diagnostics: llama.cpp with the whole prompt in one ubatch (its batched kernels), llama.cpp's own n=1-vs-batched
             deviation (noise floor), and, for the f32 GGUFs, the engine with the "wrong" KV type (f32 KV vs llama.cpp's f16
             cache, f16 KV vs HF), which attribute llama.cpp's deviation from HF to the f16 K/V storage.
Per family (tokenizer is shared by the quants of a family):
  tokenizer  `llm tokenize` on the 20 prompts and on all of wiki.test.raw vs llama.cpp (tools/ref/llama_ref tok/tokfile) and
             vs HF `tokenizers` (tools/ref/hf_tokenize.py).
Exit code 1 if any comparison fails.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("LLM_ASSETS") or os.environ.get("ASSETS_ROOT") or "/tmp/llm-assets"
MODELS = os.path.join(ASSETS, "models")
REFDIR = os.path.join(ASSETS, "ref")
WIKI = os.path.join(ASSETS, "data", "wiki.test.raw")
RESULTS = os.path.join(REPO, "results")
FAM = {"qwen": "qwen2.5-0.5b-instruct", "llama": "llama-3.2-1b-instruct"}
PY = sys.executable


def run(cmd, log):
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.append(f"$ {' '.join(cmd)}\n{p.stdout[-3000:]}")
    return p.returncode, p.stdout, time.time() - t0


def tokens_row(engine, gguf, threads, log):
    rc, out, dt = run([PY, "-I", os.path.join(REPO, "scripts", "compare_tokens.py"), "--engine", engine, "--model", gguf,
                       "-t", str(threads)], log)
    m = re.search(r"summary: (\d+)/(\d+) prompts exact, (\d+) excused near-ties .*?, (\d+) failures", out)
    if not m:
        return dict(ok=False, error=out[-300:])
    return dict(ok=rc == 0, exact=int(m.group(1)), total=int(m.group(2)), failures=int(m.group(4)), seconds=round(dt, 1))


def tokenizer_rows(engine, fam, gguf, log):
    ct = [PY, "-I", os.path.join(REPO, "scripts", "compare_tokens.py"), "--mode", "tokenize", "--engine", engine, "--model", gguf]
    res = {}
    for name, extra, ref in (
            ("prompts_llama.cpp", ["--prompts", os.path.join(REPO, "prompts", "prompts20.txt")], f"tok_prompts_{fam}.jsonl"),
            ("prompts_hf", ["--prompts", os.path.join(REPO, "prompts", "prompts20.txt")], f"hf_tok_prompts_{fam}.jsonl"),
            ("wiki_llama.cpp", ["--file", WIKI, "--no-parse-special"], f"tok_wiki_{fam}.json"),
            ("wiki_hf", ["--file", WIKI, "--no-parse-special"], f"hf_tok_file_{fam}.json")):
        rc, out, _ = run(ct + extra + ["--ref", os.path.join(REFDIR, ref)], log)
        m = re.search(r"summary: (\d+)/(\d+) text\(s\) identical \((\d+) reference tokens", out)
        res[name] = dict(ok=rc == 0, identical=int(m.group(1)) if m else None, total=int(m.group(2)) if m else None,
                         tokens=int(m.group(3)) if m else None)
    return res


def logits_row(engine, gguf, fam, quant, ref_kind, kv, threads, log, tag):
    js = os.path.join(tempfile.gettempdir(), f"verify_logits_{os.getpid()}_{tag}.json")
    cmd = [PY, "-I", os.path.join(REPO, "scripts", "compare_logits.py"), "--engine", engine, "--model", gguf, "--family", fam,
           "--quant", quant, "--ref-kind", ref_kind, "-t", str(threads), "--json-out", js, "--engine-args", f"--kv-type {kv}"]
    rc, out, dt = run(cmd, log)
    if not os.path.exists(js):
        return dict(ok=False, error=out[-300:])
    r = json.load(open(js))
    r.pop("per_prompt", None)
    r.update(ref_kind=ref_kind, kv=kv, seconds=round(dt, 1))
    os.remove(js)
    return r


def noise_floor(stem):
    """llama.cpp's own deviation between its batched (whole prompt, one ubatch) and n=1 (token by token) evaluation of the same GGUF."""
    import numpy as np
    worst = mean = top1 = npos = 0.0
    for i in range(20):
        a = np.load(os.path.join(REFDIR, f"llama_logits_n1_{stem}_{i}.npy")).astype(np.float64)
        b = np.load(os.path.join(REFDIR, f"llama_logits_{stem}_{i}.npy")).astype(np.float64)
        d = np.abs(a - b)
        worst = max(worst, float(d.max()))
        mean += float(d.mean())
        top1 += int((a.argmax(-1) == b.argmax(-1)).sum())
        npos += a.shape[0]
    return dict(ok=True, tol=None, worst_max_abs=worst, mean_abs=mean / 20, top1_agree=int(top1), n_pos=int(npos), max_kl=float("nan"),
                kv="f16", ref_kind="llama n=1 vs batched")


def finalize(res):
    """Verdict rules for the llama.cpp n=1 comparison (applied after all rows exist, because F32/F16 depend on the noise floor).
    Q8_0/Q4_0: the engine's kernels mirror ggml's n=1 kernels, expected max-abs error exactly 0 (tolerance 1e-5).
    F32/F16: the engine sums in a different order, and llama.cpp's own f16 K/V storage makes its output sensitive to summation order
    (rounding-boundary flips), so the yardstick is llama.cpp itself: tolerance = max(0.05, 3 x llama.cpp's own n=1-vs-batched deviation)."""
    for key, rows in res["logits"].items():
        q = key.rsplit("-", 1)[1]
        r, floor = rows.get("llama_n1_kv_f16"), rows.get("diag_llama_n1_vs_batched")
        if r and "worst_max_abs" in r:
            r["tol"] = 1e-5 if q in ("q8_0", "q4_0") else max(0.05, 3 * floor["worst_max_abs"])
            r["ok"] = r["worst_max_abs"] <= r["tol"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=os.path.join(REPO, "build", "llm"))
    ap.add_argument("--models", default="qwen,llama")
    ap.add_argument("--quants", default="f32,f16,q8_0,q4_0")
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--skip", default="", help="comma list of: tokens,tokenizer,logits")
    ap.add_argument("--out", default=os.path.join(RESULTS, "verification"))
    ap.add_argument("--render-only", action="store_true", help="re-apply the verdict rules to <out>.json and rewrite <out>.md")
    a = ap.parse_args()
    skip = set(a.skip.split(","))
    log, res = [], dict(engine=a.engine, threads=a.threads, tokens={}, tokenizer={}, logits={})
    if a.render_only:
        res = json.load(open(a.out + ".json"))
        skip = {"tokens", "tokenizer", "logits"}
    fams = a.models.split(",")
    quants = a.quants.split(",")
    for fam in ([] if a.render_only else fams):
        gg0 = os.path.join(MODELS, f"{FAM[fam]}-{quants[0]}.gguf")
        if "tokenizer" not in skip:
            res["tokenizer"][fam] = tokenizer_rows(a.engine, fam, gg0, log)
            print(fam, "tokenizer", json.dumps(res["tokenizer"][fam]), flush=True)
        for q in quants:
            gguf = os.path.join(MODELS, f"{FAM[fam]}-{q}.gguf")
            key = f"{fam}-{q}"
            if "tokens" not in skip:
                res["tokens"][key] = tokens_row(a.engine, gguf, a.threads, log)
                print(key, "tokens", res["tokens"][key], flush=True)
            if "logits" not in skip:
                rows = {}
                rows["llama_n1_kv_f16"] = logits_row(a.engine, gguf, fam, q, "llama1", "f16", a.threads, log, key + "_n1")
                rows["diag_llama_batched_kv_f16"] = logits_row(a.engine, gguf, fam, q, "llama", "f16", a.threads, log, key + "_b16")
                rows["diag_llama_n1_vs_batched"] = noise_floor(FAM[fam] + "-" + q)
                if q in ("f32", "f16"):
                    rows["hf_kv_f32"] = logits_row(a.engine, gguf, fam, q, "hf", "f32", a.threads, log, key + "_h32")
                if q == "f32":
                    rows["diag_llama_n1_kv_f32"] = logits_row(a.engine, gguf, fam, q, "llama1", "f32", a.threads, log, key + "_n132")
                    rows["diag_hf_kv_f16"] = logits_row(a.engine, gguf, fam, q, "hf", "f16", a.threads, log, key + "_h16")
                res["logits"][key] = rows
                print(key, "logits", {k: (v.get("worst_max_abs"), v.get("ok")) for k, v in rows.items()}, flush=True)
    finalize(res)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    if not a.render_only:
        open(os.path.join(ASSETS, "logs", "verification.log"), "w").write("\n\n".join(log))   # raw command output, not committed
    write_md(res, a.out + ".md")
    bad = [k for k, v in res["tokens"].items() if not v.get("ok")]
    bad += [f"tokenizer:{f}" for f, d in res["tokenizer"].items() if not all(x["ok"] for x in d.values())]
    bad += [f"logits:{k}:{n}" for k, d in res["logits"].items() for n, v in d.items()
            if not n.startswith("diag") and not v.get("ok")]
    print("FAILED:" if bad else "all comparisons passed", ", ".join(bad))
    sys.exit(1 if bad else 0)


def write_md(res, path):
    L = ["# Engine verification vs llama.cpp v1.1.1 and HuggingFace", "",
         "AMD EPYC 7003 cloud VM, 8 vCPU. Generated by `scripts/verify_engine.py` (engine: `%s`, %d threads)." % (res["engine"], res["threads"]), ""]
    if res["tokens"]:
        L += ["## Greedy token match (20 prompts x 32 tokens, all 32 identical per prompt)", "",
              "| model | " + " | ".join(["f32", "f16", "q8_0", "q4_0"]) + " |", "|---|---|---|---|---|"]
        for fam in FAM:
            cells = []
            for q in ("f32", "f16", "q8_0", "q4_0"):
                r = res["tokens"].get(f"{fam}-{q}")
                cells.append("-" if not r else (f"{r['exact']}/{r['total']}" if "exact" in r else "error"))
            L.append(f"| {FAM[fam]} | " + " | ".join(cells) + " |")
        L.append("")
    if res["tokenizer"]:
        L += ["## Tokenizer (identical token ids)", "", "| model family | prompts vs llama.cpp | prompts vs HF | wiki.test.raw vs llama.cpp | wiki.test.raw vs HF |",
              "|---|---|---|---|---|"]
        for fam, d in res["tokenizer"].items():
            def c(x):
                return "-" if x["identical"] is None else (f"{x['identical']}/{x['total']} identical" + (f" ({x['tokens']} tokens)" if x["total"] == 1 else ""))
            L.append(f"| {FAM[fam]} | {c(d['prompts_llama.cpp'])} | {c(d['prompts_hf'])} | {c(d['wiki_llama.cpp'])} | {c(d['wiki_hf'])} |")
        L.append("")
    if res["logits"]:
        L += ["## Logits (all positions of the 20 prompts; max-abs / mean-abs error, top-1 agreement, max KL)", "",
              "| model | quant | reference | engine KV | tolerance | max-abs | mean-abs | top-1 | max KL | verdict |", "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
        names = {"llama_n1_kv_f16": "llama.cpp, token by token (n=1 kernels)", "hf_kv_f32": "HF float32",
                 "diag_llama_batched_kv_f16": "llama.cpp, whole prompt in one ubatch (diagnostic)",
                 "diag_llama_n1_vs_batched": "noise floor: llama.cpp n=1 vs llama.cpp batched (no engine)",
                 "diag_llama_n1_kv_f32": "llama.cpp n=1 (diagnostic: engine with f32 KV)", "diag_hf_kv_f16": "HF float32 (diagnostic: engine with f16 KV)"}
        for key, d in res["logits"].items():
            fam, q = key.rsplit("-", 1)
            for n, v in d.items():
                if "worst_max_abs" not in v:
                    L.append(f"| {FAM[fam]} | {q} | {names[n]} | - | - | error | | | | FAIL |")
                    continue
                tol = "-" if n.startswith("diag") else ("report only" if v["tol"] is None else f"{v['tol']:.3g}")
                verdict = "info" if n.startswith("diag") else ("PASS" if v["ok"] else "FAIL")
                kl = "-" if v["max_kl"] != v["max_kl"] else f"{v['max_kl']:.1e}"
                L.append(f"| {FAM[fam]} | {q} | {names[n]} | {v['kv'] if n != 'diag_llama_n1_vs_batched' else '-'} | {tol} | "
                         f"{v['worst_max_abs']:.2e} | {v['mean_abs']:.2e} | {v['top1_agree']}/{v['n_pos']} | {kl} | {verdict} |")
        L.append("")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
