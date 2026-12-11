"""Download and tokenize a deterministic FineWeb-Edu shard into uint16 memmap files:
  - data/val.bin   (exact 2,097,152 tokens = 2M held-out validation tokens)
  - data/train.bin (default 1B tokens; compatible with fast-weight-precond/residual-decomp .bin shards)

Usage:
  python3 prepare_data.py --out_dir data --train_tokens 1000000000 --val_tokens 2097152
"""

import argparse
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data")
    ap.add_argument("--train_tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val_tokens", type=int, default=2_097_152)
    ap.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", type=str, default="sample-10BT")
    args = ap.parse_args()

    import tiktoken
    from datasets import load_dataset

    os.makedirs(args.out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    val_path = os.path.join(args.out_dir, "val.bin")
    train_path = os.path.join(args.out_dir, "train.bin")
    if os.path.exists(val_path) and os.path.exists(train_path):
        print(f"Found existing {val_path} and {train_path}; skipping download.")
        return

    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    val_buf = np.empty(args.val_tokens, dtype=np.uint16)
    train_mm = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=(args.train_tokens,))

    val_idx = 0
    train_idx = 0
    for doc in ds:
        toks = enc.encode_ordinary(doc["text"])
        toks.append(eot)
        arr = np.array(toks, dtype=np.uint16)
        pos = 0
        if val_idx < args.val_tokens:
            take = min(args.val_tokens - val_idx, len(arr))
            val_buf[val_idx : val_idx + take] = arr[:take]
            val_idx += take
            pos = take
        if pos < len(arr) and train_idx < args.train_tokens:
            rem = arr[pos:]
            take = min(args.train_tokens - train_idx, len(rem))
            train_mm[train_idx : train_idx + take] = rem[:take]
            train_idx += take
            if train_idx % 50_000_000 < take:
                print(f"Tokenized {train_idx / 1e6:.1f}M / {args.train_tokens / 1e6:.1f}M train tokens")
        if train_idx >= args.train_tokens:
            break

    val_buf.tofile(val_path)
    train_mm.flush()
    print(f"Done! val={val_idx} tokens ({val_path}), train={train_idx} tokens ({train_path})")


if __name__ == "__main__":
    main()
