"""4-GPU GPT-2 Forward-Attention Weight Scorer for Fixed-s TST.

For every token t inside fixed bag B_i = [i*s, (i+1)*s), computes how much the teacher's
next K future tokens q in [(i+1)*s, (i+1)*s + K) attend to token t (averaged over layers 4..11
and all heads):
    w_t = sum_{q = b_i}^{b_i + K - 1} Attn_teacher(q -> t)

Measures true forward predictive value I(x_t; x_{>t}) instead of backward surprisal.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _worker(args_tuple):
    gpu_id, train_path, start, end, model_name, s, k, block_size, batch_size = args_tuple
    import torch
    from transformers import AutoModel

    dev = f"cuda:{gpu_id}"
    torch.set_float32_matmul_precision("high")
    # Need eager attention to return explicit attention weights [B, H, T, T]
    base = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="eager").to(dev)
    base.eval()

    mm = np.memmap(train_path, dtype=np.uint16, mode="r")
    chunk = np.asarray(mm[start:end], dtype=np.uint16)
    n = len(chunk)
    weights = np.ones(n, dtype=np.float16)

    # Ensure block_size is a multiple of s so bags align cleanly inside blocks
    assert block_size % s == 0
    n_bags_per_blk = block_size // s
    n_blocks = n // block_size
    n_batches = (n_blocks + batch_size - 1) // batch_size

    # Skip bag 0 (position 0 is GPT-2's attention sink!) so zero sink artifacts pollute weights
    valid_bags = n_bags_per_blk - ((k + s - 1) // s)
    bag_idx = torch.arange(1, valid_bags, device=dev)  # [V-1]
    key_pos = bag_idx[:, None] * s + torch.arange(s, device=dev)[None, :]  # [V-1, s]
    qry_pos = (bag_idx[:, None] + 1) * s + torch.arange(k, device=dev)[None, :]  # [V-1, k]
    q_grid = qry_pos[:, :, None].expand(-1, -1, s)
    k_grid = key_pos[:, None, :].expand(-1, k, -1)

    t0 = time.time()
    with torch.no_grad():
        for bi, b0 in enumerate(range(0, n_blocks, batch_size)):
            b1 = min(n_blocks, b0 + batch_size)
            B_cur = b1 - b0
            raw = np.asarray(chunk[b0 * block_size : b1 * block_size], dtype=np.int64).reshape(B_cur, block_size)
            inp = torch.from_numpy(raw).to(dev, non_blocking=True)
            out = base(inp, use_cache=False, output_attentions=True)
            # Average attention over upper semantic/syntactic layers 4..11 and all heads -> [B, T, T]
            attn_mean = torch.stack([a.float().mean(dim=1) for a in out.attentions[4:]], dim=0).mean(dim=0)
            bag_w = attn_mean[:, q_grid, k_grid].sum(dim=2).clamp(min=1e-4)  # [B, V-1, s]
            bag_w_np = bag_w.to(torch.float16).cpu().numpy()

            out_view = weights[b0 * block_size : b1 * block_size].reshape(B_cur, block_size)
            out_view[:, s : valid_bags * s] = bag_w_np.reshape(B_cur, (valid_bags - 1) * s)

            if gpu_id == 0 and ((bi + 1) % max(1, n_batches // 5) == 0 or bi == 2):
                done_toks = b1 * block_size
                dt = max(1e-6, time.time() - t0)
                print(f"  [fwd_attn cuda:0] {done_toks/1e6:.1f}M / {n/1e6:.1f}M ({done_toks/dt/1e6:.2f}M tok/s)", flush=True)

    return start, end, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", type=str, required=True)
    ap.add_argument("--out_path", type=str, required=True)
    ap.add_argument("--max_tokens", type=int, default=1_000_000_000)
    ap.add_argument("--model_name", type=str, default="gpt2")
    ap.add_argument("--s", type=int, default=6)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--block_size", type=int, default=516, help="Multiple of s=6 (~512)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--ngpus", type=int, default=4)
    args = ap.parse_args()

    out_p = Path(args.out_path)
    if out_p.exists():
        print(f"Found existing {out_p}; skipping.")
        return

    mm = np.memmap(args.train_path, dtype=np.uint16, mode="r")
    n = min(len(mm), args.max_tokens)
    # Round shard boundary to multiple of s so bag alignment is exact across GPUs
    shard = (((n + args.ngpus - 1) // args.ngpus) // args.s) * args.s
    t0 = time.time()
    print(f"[score_fwd_attn_4gpu] Scoring {n:,} tokens (s={args.s}, K={args.k}) across {args.ngpus} GPUs...")

    from transformers import AutoModel
    AutoModel.from_pretrained(args.model_name)

    tasks = []
    for g in range(args.ngpus):
        st = g * shard
        en = n if g == args.ngpus - 1 else min(n, st + shard)
        if st < en:
            tasks.append((g, args.train_path, st, en, args.model_name, args.s, args.k, args.block_size, args.batch_size))

    out = np.empty(n, dtype=np.float16)
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=mp.get_context("spawn")) as ex:
        for st, en, arr in ex.map(_worker, tasks):
            out[st:en] = arr

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, out)
    dt = time.time() - t0
    print(f"[score_fwd_attn_4gpu] Done in {dt:.1f}s ({n / dt:,.0f} tok/s) -> {out_p}")


if __name__ == "__main__":
    main()
