#!/usr/bin/env python3
"""Tokenize the 20 prompts and a large text file with the HF tokenizers of the original checkpoints.

    hf_tokenize.py --model-dir /tmp/llm-assets/hf/Llama-3.2-1B-Instruct --family llama \
                   --prompts prompts/prompts20.txt --file /tmp/llm-assets/data/wiki.test.raw --out-dir /tmp/llm-assets/ref

Writes <out-dir>/hf_tok_prompts_<family>.jsonl ({"prompt_idx","prompt_ids"}) and
<out-dir>/hf_tok_file_<family>.json ({"ids":[...]}), in the formats scripts/compare_tokens.py --mode tokenize reads.
Rules mirror docs/CLI_CONTRACT.md: BOS added iff the tokenizer adds it by default (Llama-3: yes, Qwen2.5: no);
prompts parse special-token text (HF default), the big file is tokenized with special parsing OFF (--file-parse-special to
turn on), like llama-perplexity.
"""
import argparse
import json
import os

from transformers import AutoTokenizer


def read_prompts(path):
    out = []
    data = open(path, encoding="utf-8").read()
    for line in data.split("\n")[:-1] if data.endswith("\n") else data.split("\n"):
        res, i = [], 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line) and line[i + 1] in "ntr\\":
                res.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}[line[i + 1]])
                i += 2
            else:
                res.append(line[i])
                i += 1
        out.append("".join(res))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--prompts")
    ap.add_argument("--file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--file-parse-special", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    if a.prompts:
        with open(os.path.join(a.out_dir, f"hf_tok_prompts_{a.family}.jsonl"), "w") as f:
            for i, p in enumerate(read_prompts(a.prompts)):
                ids = tok(p, add_special_tokens=True)["input_ids"]
                f.write(json.dumps({"prompt_idx": i, "prompt_ids": ids}) + "\n")
    if a.file:
        text = open(a.file, encoding="utf-8").read()
        if a.file_parse_special:
            ids = tok(text, add_special_tokens=True)["input_ids"]
        else:
            # split_special_tokens=True => special-token text is tokenized as plain text (parse_special=false)
            ids = tok(text, add_special_tokens=True, split_special_tokens=True)["input_ids"]
        with open(os.path.join(a.out_dir, f"hf_tok_file_{a.family}.json"), "w") as f:
            json.dump({"ids": ids}, f)
        print(f"{a.family}: {len(ids)} tokens for {a.file}")


if __name__ == "__main__":
    main()
