"""4-GPU parallel GPT-2 surprisal scorer for FineWeb-Edu shards (~60-90s for 1B+ tokens on 4x RTX 5090)."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _worker(args_tuple):
    gpu_id, train_path, start, end, model_name, short_window, batch_size = args_tuple
    import torch
    from bagger import score_with_lm

    mm = np.memmap(train_path, dtype=np.uint16, mode="r")
    chunk = np.asarray(mm[start:end], dtype=np.uint16)
    dev = f"cuda:{gpu_id}"
    surp = score_with_lm(chunk, model_name=model_name, device=dev, batch_size=batch_size, short_window=short_window)
    return start, end, surp.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", type=str, required=True)
    ap.add_argument("--out_path", type=str, required=True)
    ap.add_argument("--max_tokens", type=int, default=1_850_000_000, help="Only need to score Phase-1 prefix!")
    ap.add_argument("--model_name", type=str, default="gpt2")
    ap.add_argument("--short_window", type=int, default=0, help="0 = full context, >0 = short window W")
    ap.add_argument("--ngpus", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    out_p = Path(args.out_path)
    if out_p.exists():
        print(f"Found existing {out_p}; skipping.")
        return

    mm = np.memmap(args.train_path, dtype=np.uint16, mode="r")
    n = min(len(mm), args.max_tokens)
    w = args.short_window if args.short_window > 0 else None
    t0 = time.time()
    print(f"[score_4gpu] Scoring {n:,} tokens across {args.ngpus} GPUs (model={args.model_name}, W={w})...")

    # Pre-download model once in parent so workers don't race
    from transformers import AutoModelForCausalLM
    AutoModelForCausalLM.from_pretrained(args.model_name)

    shard = (n + args.ngpus - 1) // args.ngpus
    tasks = []
    for g in range(args.ngpus):
        s = g * shard
        e = min(n, s + shard)
        if s < e:
            tasks.append((g, args.train_path, s, e, args.model_name, w, args.batch_size))

    out = np.empty(n, dtype=np.float16)
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=mp.get_context("spawn")) as ex:
        for s, e, arr in ex.map(_worker, tasks):
            out[s:e] = arr

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, out)
    dt = time.time() - t0
    print(f"[score_4gpu] Done in {dt:.1f}s ({n / dt:,.0f} tok/s) -> {out_p}")


if __name__ == "__main__":
    main()
