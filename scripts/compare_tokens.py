#!/usr/bin/env python3
"""Diff the engine's token output against a reference (llama.cpp via tools/ref/llama_ref, or HF tokenizers).

Generation mode (default):  compare `llm generate` JSON lines against a llama_ref `gen` file.
    compare_tokens.py --ref results/ref/gen_qwen2.5-0.5b-instruct-q8_0.jsonl --ours ours.jsonl
    compare_tokens.py --engine build/llm --model /tmp/llm-assets/models/qwen2.5-0.5b-instruct-q8_0.gguf -t 8
        (runs `llm generate ... --json` itself; --ref defaults to results/ref/gen_<model stem>.jsonl)

Tokenize mode:  compare whole-text tokenization ({"ids":[...]}) or per-prompt JSON lines ({"prompt_idx","prompt_ids"}).
    compare_tokens.py --mode tokenize --ref ref_ids.json --ours our_ids.json
    compare_tokens.py --mode tokenize --engine build/llm --model M.gguf --file /tmp/llm-assets/data/wiki.test.raw \
                      --ref /tmp/llm-assets/ref/tok_wiki_<family>.json [--no-parse-special]

Per prompt it reports: prompt-token match; for generation the number of matching tokens, the first divergence, the
reference top-1/top-2 logit gap at that step and a classification (MISMATCH, or NEAR-TIE when the reference gap is below
--near-tie-tol, default 0 = never excused). Comparison stops after the first EOG token of the reference
(`first_eog`, inclusive), see docs/CLI_CONTRACT.md. Exit code 0 iff everything matches (near-ties excused only if
--near-tie-tol > 0 was given), 1 otherwise, 2 on usage/engine errors.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_engine(cmd):
    print("+ " + " ".join(cmd), file=sys.stderr)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True)
    if r.returncode != 0:
        print(f"engine command failed with exit code {r.returncode}", file=sys.stderr)
        sys.exit(2)
    return r.stdout


def compare_generate(ref, ours, tol):
    by_idx = {o["prompt_idx"]: o for o in ours}
    n_ok = n_near = n_bad = 0
    rows = []
    for r in ref:
        i = r["prompt_idx"]
        o = by_idx.get(i)
        if o is None:
            rows.append((i, "MISSING", "no output line for this prompt"))
            n_bad += 1
            continue
        if o["prompt_ids"] != r["prompt_ids"]:
            a, b = r["prompt_ids"], o["prompt_ids"]
            k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            rows.append((i, "PROMPT-TOKENS", f"first differing prompt token at {k} (ref {a[k:k+3]} vs ours {b[k:k+3]}); "
                                              f"lens {len(a)} vs {len(b)}"))
            n_bad += 1
            continue
        g, h = r["gen_ids"], o["gen_ids"]
        fe = r.get("first_eog", -1)
        n_cmp = len(g) if fe is None or fe < 0 else fe + 1
        if len(h) < n_cmp:
            div = next((j for j in range(len(h)) if g[j] != h[j]), None)
            if div is None:
                rows.append((i, "SHORT", f"ours produced {len(h)} tokens, need {n_cmp}"))
                n_bad += 1
                continue
        div = next((j for j in range(min(n_cmp, len(h))) if g[j] != h[j]), None)
        if div is None:
            rows.append((i, "OK", f"{n_cmp} tokens match" + (f" (up to EOG at {fe})" if fe is not None and fe >= 0 else "")))
            n_ok += 1
        else:
            gap = r.get("gap", [None] * len(g))[div]
            near = gap is not None and gap < tol
            rows.append((i, "NEAR-TIE" if near else "MISMATCH",
                         f"first divergence at gen index {div}/{n_cmp}: ref {g[div]} vs ours {h[div]}"
                         + (f"; ref top1-top2 logit gap {gap:.4g}" if gap is not None else "")
                         + f"; {div} tokens matched"))
            if near:
                n_near += 1
            else:
                n_bad += 1
    print(f"{'prompt':>6}  {'result':<14} detail")
    for i, status, detail in rows:
        print(f"{i:>6}  {status:<14} {detail}")
    print(f"\nsummary: {n_ok}/{len(ref)} prompts exact, {n_near} excused near-ties (tol {tol}), {n_bad} failures")
    return n_bad == 0


def ids_of(path):
    """Return a list of id lists: [whole-file ids] or per-prompt ids."""
    txt = open(path, encoding="utf-8").read()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict) and "ids" in obj:
            return [obj["ids"]], "file"
    except json.JSONDecodeError:
        pass
    rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
    if rows and "prompt_ids" in rows[0]:
        rows.sort(key=lambda r: r["prompt_idx"])
        return [r["prompt_ids"] for r in rows], "prompts"
    if rows and "ids" in rows[0]:
        return [rows[0]["ids"]], "file"
    raise SystemExit(f"cannot parse token file {path}")


def compare_tokenize(ref_path, ours_path):
    ref, kind_r = ids_of(ref_path)
    ours, kind_o = ids_of(ours_path)
    if kind_r != kind_o:
        raise SystemExit(f"kind mismatch: {kind_r} vs {kind_o}")
    ok = len(ref) == len(ours)
    if not ok:
        print(f"count mismatch: ref {len(ref)} vs ours {len(ours)}")
    n_bad = 0
    for i, (a, b) in enumerate(zip(ref, ours)):
        if a == b:
            if kind_r == "prompts":
                print(f"{i:>6}  OK             {len(a)} tokens")
            continue
        n_bad += 1
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        nd = sum(1 for x, y in zip(a, b) if x != y) if len(a) == len(b) else None
        lo = max(0, k - 4)
        print(f"{i:>6}  MISMATCH       first diff at token {k}; lens {len(a)} vs {len(b)}"
              + (f"; {nd} positions differ" if nd is not None else "")
              + f"\n        ref  [{lo}:{k+6}] = {a[lo:k+6]}\n        ours [{lo}:{k+6}] = {b[lo:k+6]}")
    tot = sum(len(a) for a in ref)
    print(f"\nsummary: {len(ref) - n_bad}/{len(ref)} text(s) identical ({tot} reference tokens in total)")
    return ok and n_bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["generate", "tokenize"], default="generate")
    ap.add_argument("--ref")
    ap.add_argument("--ours")
    ap.add_argument("--engine", help="path to the llm binary; if given and --ours is not, it is run")
    ap.add_argument("--model")
    ap.add_argument("--prompts", default=os.path.join(REPO, "prompts", "prompts20.txt"))
    ap.add_argument("--file", help="tokenize mode: text file for `llm tokenize --file`")
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--no-parse-special", action="store_true")
    ap.add_argument("--no-bos", action="store_true")
    ap.add_argument("--near-tie-tol", type=float, default=0.0,
                    help="treat a first divergence as a near-tie (not a failure) when the reference logit gap is below this")
    ap.add_argument("--save-ours", help="save the engine's output here (when --engine is used)")
    a = ap.parse_args()

    if a.mode == "generate":
        if not a.ref:
            if not a.model:
                ap.error("--ref or --model required")
            stem = os.path.splitext(os.path.basename(a.model))[0]
            a.ref = os.path.join(REPO, "results", "ref", f"gen_{stem}.jsonl")
        ours_path = a.ours
        if not ours_path:
            if not (a.engine and a.model):
                ap.error("--ours, or --engine and --model, required")
            out = run_engine([a.engine, "generate", "--model", a.model, "--prompts", a.prompts, "-n", str(a.n),
                              "-t", str(a.threads), "--json"])
            ours_path = a.save_ours or os.path.join("/tmp", f"ours_gen_{os.getpid()}.jsonl")
            open(ours_path, "w").write(out)
        ok = compare_generate(load_jsonl(a.ref), load_jsonl(ours_path), a.near_tie_tol)
    else:
        if not a.ref:
            ap.error("--ref required")
        ours_path = a.ours
        if not ours_path:
            if not (a.engine and a.model and (a.file or a.prompts)):
                ap.error("--ours, or --engine --model and --file/--prompts, required")
            cmd = [a.engine, "tokenize", "--model", a.model]
            cmd += ["--file", a.file] if a.file else ["--prompts", a.prompts]
            if a.no_bos:
                cmd.append("--no-bos")
            if a.no_parse_special:
                cmd.append("--no-parse-special")
            out = run_engine(cmd)
            ours_path = a.save_ours or os.path.join("/tmp", f"ours_tok_{os.getpid()}.json")
            open(ours_path, "w").write(out)
        ok = compare_tokenize(a.ref, ours_path)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
