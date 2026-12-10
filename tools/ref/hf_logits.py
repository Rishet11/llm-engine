#!/usr/bin/env python3
"""HF transformers float32 reference logits on the SAME token ids as the llama.cpp reference.

    hf_logits.py --model-dir /tmp/llm-assets/hf/Qwen2.5-0.5B-Instruct --ids results/ref/gen_qwen2.5-0.5b-instruct-f32.jsonl \
                 --out-dir /tmp/llm-assets/ref --family qwen [--idx 0,3,7 | --idx all]

`--ids` is any JSON-lines file with {"prompt_idx","prompt_ids"} (llama_ref `tok` or `gen` output, or the engine's). For every
selected prompt it runs the HF model (weights upcast bf16 -> float32 exactly, eager attention, float32 everywhere) on the
ids and saves the logits of ALL positions as float32 [n_tokens, n_vocab] to <out-dir>/hf_logits_<family>_<idx>.npy.
Also writes <out-dir>/hf_greedy_<family>.jsonl: the HF greedy argmax of the last position per prompt, plus a 32-token HF
greedy continuation (for informational comparison with llama.cpp's f32 output).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--idx", default="all")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gen", type=int, default=32, help="also greedy-generate this many tokens with HF (0 = skip)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in open(a.ids, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda r: r["prompt_idx"])
    sel = None if a.idx == "all" else {int(x) for x in a.idx.split(",")}
    os.makedirs(a.out_dir, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()
    gen_out = []
    for r in rows:
        i = r["prompt_idx"]
        if sel is not None and i not in sel:
            continue
        ids = torch.tensor([r["prompt_ids"]], dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            logits = model(ids, use_cache=False).logits[0].to(torch.float32).numpy()
        np.save(os.path.join(a.out_dir, f"hf_logits_{a.family}_{i}.npy"), np.ascontiguousarray(logits))
        rec = {"prompt_idx": i, "prompt_ids": r["prompt_ids"], "last_argmax": int(logits[-1].argmax()),
               "shape": list(logits.shape)}
        if a.gen > 0:
            with torch.no_grad():
                out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.gen, do_sample=False,
                                     num_beams=1, use_cache=True, pad_token_id=0, eos_token_id=None,
                                     temperature=None, top_p=None, top_k=None)
            rec["gen_ids"] = out[0, ids.shape[1]:].tolist()
        gen_out.append(rec)
        print(f"prompt {i}: logits {logits.shape} in {time.time() - t0:.1f}s", file=sys.stderr)
    with open(os.path.join(a.out_dir, f"hf_greedy_{a.family}.jsonl"), "w") as f:
        for rec in gen_out:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
