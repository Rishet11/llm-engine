#!/usr/bin/env python3
"""llama.cpp's own logit error against HF float32, per model x quant over the 20 prompts -> results/logit_baseline.md.

For every GGUF it runs `llama_ref logits` (flash-attn off, whole prompt in one ubatch, f16 KV) for each prompt, keeps the
resulting .npy under <ref-dir>/llama_logits_<stem>_<idx>.npy (usable as the reference of `compare_logits.py --ref-kind llama`)
and compares it with <ref-dir>/hf_logits_<family>_<idx>.npy (tools/ref/hf_logits.py). This calibrates how much logit error a
correct implementation of each quantization is expected to show (the engine's tolerances in compare_logits.py come from it).

    make_logit_baseline.py [--ref-dir $LLM_ASSETS/ref] [--quants f32,f16,q8_0,q4_0] [-t 2]
"""
import argparse
import importlib.util
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("compare_logits", os.path.join(REPO, "scripts", "compare_logits.py"))
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)

ASSETS = os.environ.get("LLM_ASSETS") or os.environ.get("ASSETS_ROOT") or "/tmp/llm-assets"
FAMILIES = {"qwen": "qwen2.5-0.5b-instruct", "llama": "llama-3.2-1b-instruct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=os.path.join(ASSETS, "ref"))
    ap.add_argument("--quants", default="f32,f16,q8_0,q4_0")
    ap.add_argument("-t", "--threads", type=int, default=2)
    ap.add_argument("--llama-ref", default=os.path.join(ASSETS, "build_ref", "llama_ref"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "logit_baseline.md"))
    a = ap.parse_args()
    prompts = os.path.join(REPO, "prompts", "prompts20.txt")
    L = ["# llama.cpp logit error vs HF float32 (calibration for the engine's tolerances)", "",
         "llama.cpp v1.1.1 (`tools/ref/llama_ref logits`: flash-attn off, KV f16, whole prompt in one ubatch) against "
         "HF transformers float32 (eager attention) on identical token ids, all positions of the 20 prompts "
         "(`prompts/prompts20.txt`), logits float32 `[n_tokens, n_vocab]`. "
         "Errors are |llama.cpp - HF| over all positions and vocabulary entries. AMD EPYC 7003 cloud VM, 8 vCPU.", "",
         "Reading the table: the f32 row is NOT zero because llama.cpp stores K and V in f16 (rounded on write); Q and the softmax "
         "probabilities are NOT rounded (in the pinned llama.cpp an F16 operand is dotted against f32 activations). Qwen2.5 (large "
         "biased K) is far more sensitive to the K/V rounding than Llama-3.2. Measured attribution (`scripts/verify_engine.py`): the "
         "engine with an f32 KV cache matches HF to 3e-4 (Qwen) / 9e-5 (Llama), and with an f16 KV cache it deviates from HF by "
         "0.162 / 0.0238, i.e. by the same amount as llama.cpp. Quantized rows add the weight/activation quantization "
         "error of the format; position 0 (attention sink, no context) carries the largest errors. For quantized models compare "
         "the engine with the *same-quant* llama.cpp logits (`compare_logits.py --ref-kind llama1`, token by token, or `llama`, whole "
         "prompt in one ubatch) rather than with HF.", "",
         "| model | quant | worst max-abs | mean of per-prompt max-abs | mean-abs | top-1 agreement | max KL(HF‖llama) | mean KL |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for fam, stem0 in FAMILIES.items():
        for q in a.quants.split(","):
            stem = f"{stem0}-{q}"
            model = os.path.join(ASSETS, "models", stem + ".gguf")
            res = []
            for i in range(20):
                out = os.path.join(a.ref_dir, f"llama_logits_{stem}_{i}.npy")
                if not os.path.exists(out):
                    r = subprocess.run(["nice", "-n", "10", a.llama_ref, "logits", "--model", model, "--prompts", prompts,
                                        "--idx", str(i), "--out", out, "-t", str(a.threads), "--fa", "off"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if r.returncode != 0:
                        sys.exit(f"llama_ref failed for {stem} idx {i}")
                ref = np.load(os.path.join(a.ref_dir, f"hf_logits_{fam}_{i}.npy"))
                res.append(cl.compare(np.load(out), ref))
            n = sum(r["n_pos"] for r in res)
            L.append(f"| {stem0} | {q} | {max(r['max_abs'] for r in res):.4f} | {np.mean([r['max_abs'] for r in res]):.4f} | "
                     f"{np.mean([r['mean_abs'] for r in res]):.5f} | {sum(r['top1_agree'] for r in res)}/{n} | "
                     f"{max(r['max_kl'] for r in res):.2e} | {np.mean([r['mean_kl'] for r in res]):.2e} |")
            print(L[-1], flush=True)
    L.append("")
    open(a.out, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
