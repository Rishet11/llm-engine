#!/usr/bin/env python3
"""Compare engine logits (.npy float32 [n_tokens, n_vocab]) against a reference .npy (HF fp32 or llama.cpp).

    compare_logits.py --ours ours.npy --ref ref.npy [--quant q8_0 | --tol 0.05]
    compare_logits.py --engine build/llm --model M.gguf --ref-dir $LLM_ASSETS/ref --family qwen --idx 0,5,12 --quant f32

With --engine the script runs `llm logits --model M --prompts P --idx i --out tmp.npy` per index and compares against
`<ref-dir>/hf_logits_<family>_<idx>.npy` (written by tools/ref/hf_logits.py) or `--ref-kind llama` for
`llama_logits_<model stem>_<idx>.npy` (written by tools/ref/llama_ref logits).

Reported per prompt: max |ours-ref| (and where), mean |.|, RMS, per-position top-1 agreement, max/mean KL(ref||ours) of the
softmax distributions, and max error relative to the logit range. Exit code 0 iff max-abs error <= tolerance for all prompts
(tolerance: --tol, else the per-quant default below, else none -> report only, exit 0), 1 on failure, 2 on usage errors.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# max-abs logit error tolerances.
#  hf      engine (f32 KV cache) vs HF float32: ~2x llama.cpp's own worst error per family and quant (results/logit_baseline.md;
#          llama.cpp stores K/V in f16, so even its f32 rows are 0.16 (Qwen) / 0.02 (Llama) away from HF). q4_0 vs HF is report-only: the
#          format's error is huge and only the same-quant llama.cpp comparison is meaningful.
#  llama1  llama.cpp, one token per decode (the n=1 kernels), same GGUF, engine run with --kv-type f16. Q8_0/Q4_0: the engine's batched
#          kernels are bit-identical to its single-token kernels, which mirror ggml's, so the expected error is exactly 0 (tolerance 1e-5
#          only to absorb a different libm). F32/F16: the engine's batched tiles sum in a different order from ggml's n=1 kernels.
#  llama   llama.cpp, whole prompt in one ubatch (tinyBLAS / repacked GEMM): llama.cpp's own n=1 and batched paths differ from each
#          other by up to ~1 logit for q8_0/q4_0 (verify_engine.py prints that noise floor), so this is looser and is mostly informative.
# Override: --tol.
DEFAULT_TOL = {
    ("hf", "qwen"): {"f32": 0.35, "f16": 0.5, "q8_0": 6.5, "q4_0": None},
    ("hf", "llama"): {"f32": 0.05, "f16": 0.05, "q8_0": 3.2, "q4_0": None},
    ("llama1", "qwen"): {"f32": 0.05, "f16": 0.05, "q8_0": 1e-5, "q4_0": 1e-5},
    ("llama1", "llama"): {"f32": 0.05, "f16": 0.05, "q8_0": 1e-5, "q4_0": 1e-5},
    ("llama", "qwen"): {"f32": 0.05, "f16": 0.05, "q8_0": 1.5, "q4_0": 1.5},
    ("llama", "llama"): {"f32": 0.05, "f16": 0.05, "q8_0": 1.0, "q4_0": 1.0},
}


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def compare(ours, ref):
    if ours.shape != ref.shape:
        raise SystemExit(f"shape mismatch: ours {ours.shape} vs ref {ref.shape}")
    if not np.isfinite(ours).all():
        print("ours contains non-finite values")
        return None
    d = np.abs(ours.astype(np.float64) - ref.astype(np.float64))
    pos, tok = np.unravel_index(np.argmax(d), d.shape)
    ar, ao = ref.argmax(-1), ours.argmax(-1)
    lp_r, lp_o = log_softmax(ref), log_softmax(ours)
    kl = (np.exp(lp_r) * (lp_r - lp_o)).sum(-1)
    rng = float(ref.max() - ref.min())
    return dict(max_abs=float(d.max()), max_pos=int(pos), max_tok=int(tok), mean_abs=float(d.mean()),
                rms=float(np.sqrt((d ** 2).mean())), top1_agree=int((ar == ao).sum()), n_pos=int(ref.shape[0]),
                max_kl=float(kl.max()), mean_kl=float(kl.mean()), rel=float(d.max() / rng) if rng > 0 else float("nan"))


def fmt(i, r):
    return (f"idx {i:>2}: max|d|={r['max_abs']:.5f} @pos {r['max_pos']} tok {r['max_tok']}  mean|d|={r['mean_abs']:.5f}  "
            f"rms={r['rms']:.5f}  top1 {r['top1_agree']}/{r['n_pos']}  KL max={r['max_kl']:.2e} mean={r['mean_kl']:.2e}  "
            f"max/range={r['rel']:.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours")
    ap.add_argument("--ref")
    ap.add_argument("--engine")
    ap.add_argument("--model")
    ap.add_argument("--prompts", default=os.path.join(REPO, "prompts", "prompts20.txt"))
    ap.add_argument("--idx", default="all", help="comma list or 'all' (0-19)")
    ap.add_argument("--ref-dir", default=os.path.join(os.environ.get("LLM_ASSETS") or os.environ.get("ASSETS_ROOT") or "/tmp/llm-assets", "ref"), help="default: $LLM_ASSETS/ref")
    ap.add_argument("--family", choices=["qwen", "llama"], help="selects hf_logits_<family>_<idx>.npy")
    ap.add_argument("--ref-kind", choices=["hf", "llama", "llama1"], default="hf",
                    help="hf = HuggingFace float32; llama = llama.cpp, whole prompt in one ubatch (batched GEMM paths); "
                         "llama1 = llama.cpp, one token per decode (the n=1 paths an engine's single-token kernels mirror)")
    ap.add_argument("--quant", choices=["f32", "f16", "q8_0", "q4_0"])
    ap.add_argument("--tol", type=float)
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--keep", help="directory to keep the engine's .npy outputs in")
    ap.add_argument("--engine-args", default="", help="extra arguments for `llm logits`, e.g. '--kv-type f16' (llama.cpp's reference "
                    "uses an f16 KV cache; `llm logits` defaults to f32)")
    ap.add_argument("--json-out", help="write the per-prompt metrics and the verdict here (JSON)")
    a = ap.parse_args()

    tol = a.tol
    if tol is None and a.quant:
        fam0 = a.family or ("qwen" if a.model and "qwen" in os.path.basename(a.model).lower() else "llama")
        tol = DEFAULT_TOL[(a.ref_kind, fam0)].get(a.quant)
    results = []
    if a.ours:
        if not a.ref:
            ap.error("--ref required with --ours")
        results.append((os.path.basename(a.ours), compare(np.load(a.ours), np.load(a.ref))))
    else:
        if not (a.engine and a.model):
            ap.error("--ours/--ref, or --engine --model [--family] required")
        stem = os.path.splitext(os.path.basename(a.model))[0]
        fam = a.family or ("qwen" if "qwen" in stem else "llama")
        idxs = list(range(20)) if a.idx == "all" else [int(x) for x in a.idx.split(",")]
        outdir = a.keep or "/tmp"
        os.makedirs(outdir, exist_ok=True)
        for i in idxs:
            out = os.path.join(outdir, f"ours_logits_{stem}_{i}.npy")
            cmd = [a.engine, "logits", "--model", a.model, "--prompts", a.prompts, "--idx", str(i), "--out", out,
                   "-t", str(a.threads)] + shlex.split(a.engine_args)
            print("+ " + " ".join(cmd), file=sys.stderr)
            if subprocess.run(cmd, stdout=sys.stderr).returncode != 0:
                print(f"engine failed on idx {i}")
                sys.exit(2)
            ref = os.path.join(a.ref_dir, {"hf": f"hf_logits_{fam}_{i}.npy", "llama": f"llama_logits_{stem}_{i}.npy",
                                           "llama1": f"llama_logits_n1_{stem}_{i}.npy"}[a.ref_kind])
            results.append((i, compare(np.load(out), np.load(ref))))
    worst = 0.0
    ok = True
    for i, r in results:
        if r is None:
            ok = False
            continue
        print(fmt(i, r))
        worst = max(worst, r["max_abs"])
        if tol is not None and r["max_abs"] > tol:
            ok = False
    print(f"\nworst max-abs error: {worst:.5f}; tolerance: {tol if tol is not None else 'none (report only)'}; "
          f"top-1 agreement {sum(r['top1_agree'] for _, r in results if r)}/{sum(r['n_pos'] for _, r in results if r)} positions")
    print("RESULT:", "PASS" if ok else "FAIL")
    if a.json_out:
        n_pos = sum(r["n_pos"] for _, r in results if r)
        json.dump(dict(model=a.model, ref_kind=a.ref_kind, quant=a.quant, tol=tol, ok=ok, worst_max_abs=worst,
                       mean_abs=float(np.mean([r["mean_abs"] for _, r in results if r])) if n_pos else None,
                       top1_agree=sum(r["top1_agree"] for _, r in results if r), n_pos=n_pos,
                       max_kl=max((r["max_kl"] for _, r in results if r), default=None),
                       engine_args=a.engine_args, per_prompt={str(i): r for i, r in results}),
                  open(a.json_out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
