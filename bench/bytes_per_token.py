#!/usr/bin/env python3
"""Bytes of memory read per generated token, from the GGUF tensor table (via llama.cpp's gguf-py).

Model: one token decode (batch of 1) reads
  * every tensor of every transformer block exactly once (attention q/k/v/o, FFN gate/up/down, norms, biases), at its stored
    size (`n_bytes`), plus the final norm / rope_freqs tensor (tiny);
  * the output head: `output.weight` if the model has one, otherwise the tied `token_embd.weight` -> the FULL matrix
    (vocab x n_embd) is read every token for the logits;
  * the embedding lookup: a single row of `token_embd.weight` (n_bytes / vocab) when the head is a separate tensor; when the
    matrix is tied the row lies inside the matrix that is already counted, so it adds nothing;
  * the KV cache: attention at position p reads K and V of all p+1 positions of every layer
    (n_layer * n_head_kv * head_dim * 2 (K and V) * 2 bytes (f16) per position), averaged over the positions of tg128
    (p = 0..127, mean positions read = 64.5).
Activations (a few KB per layer) and the KV writes (one position) are ignored.

    bytes_per_token.py model.gguf [--n-gen 128]
"""
import argparse
import os
import sys

from gguf import GGUFReader


def _field(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None:
        return default
    v = f.contents()
    return v


def bytes_per_token(path, n_gen=128, kv_bytes_per_elem=2):
    r = GGUFReader(path)
    arch = _field(r, "general.architecture")
    n_layer = int(_field(r, f"{arch}.block_count"))
    n_head = int(_field(r, f"{arch}.attention.head_count"))
    n_kv = int(_field(r, f"{arch}.attention.head_count_kv", n_head))
    n_embd = int(_field(r, f"{arch}.embedding_length"))
    head_dim = int(_field(r, f"{arch}.attention.key_length", n_embd // n_head))
    v_dim = int(_field(r, f"{arch}.attention.value_length", head_dim))
    names = {t.name: t for t in r.tensors}
    tied = "output.weight" not in names
    emb = names["token_embd.weight"]
    vocab = int(emb.shape[1])
    block = sum(int(t.n_bytes) for t in r.tensors if t.name.startswith("blk."))
    other = sum(int(t.n_bytes) for t in r.tensors if t.name in ("output_norm.weight", "rope_freqs.weight"))
    if tied:
        head = int(emb.n_bytes)
        lookup = 0
    else:
        head = int(names["output.weight"].n_bytes)
        lookup = int(emb.n_bytes) // vocab
    mean_positions = (n_gen + 1) / 2.0           # tg: position p reads p+1 cached positions, p = 0..n_gen-1
    kv = n_layer * n_kv * (head_dim + v_dim) * kv_bytes_per_elem * mean_positions
    total = block + other + head + lookup + kv
    return dict(model=os.path.basename(path), arch=arch, tied_head=tied, block_bytes=block, other_bytes=other,
                head_bytes=head, lookup_bytes=lookup, kv_bytes=kv, total_bytes=total,
                file_bytes=os.path.getsize(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="+")
    ap.add_argument("--n-gen", type=int, default=128)
    a = ap.parse_args()
    print(f"{'model':<36} {'tied':>5} {'blocks MB':>10} {'head MB':>9} {'kv MB':>7} {'total MB':>9} {'file MB':>8}")
    for m in a.model:
        d = bytes_per_token(m, a.n_gen)
        print(f"{d['model']:<36} {str(d['tied_head']):>5} {d['block_bytes']/1e6:>10.1f} {d['head_bytes']/1e6:>9.1f} "
              f"{d['kv_bytes']/1e6:>7.2f} {d['total_bytes']/1e6:>9.1f} {d['file_bytes']/1e6:>8.1f}")


if __name__ == "__main__":
    main()
