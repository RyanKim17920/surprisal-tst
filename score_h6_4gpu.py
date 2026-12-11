"""Ultra-fast 4-GPU GPT-2 Layer-6 hidden-state cosine shift scorer (~2 min for 1B tokens on 4x 5090).

Runs ONLY layers 0..5 of GPT-2 (no layers 6..11, no 50k lm_head, no cross-entropy).
Saves `h6_shift_after[i] = 1 - cos(h_{i-1}, h_{i-2})` (Cut-AFTER shift so semantic pivot closes bag i).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _worker(args_tuple):
    gpu_id, train_path, start, end, model_name, layer_idx, batch_size, block_size = args_tuple
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    dev = f"cuda:{gpu_id}"
    torch.set_float32_matmul_precision("high")
    # Load base GPT2Model (no lm_head!) and truncate to first `layer_idx` blocks for 2x+ speed
    base = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16)
    base.h = base.h[:layer_idx]
    base = base.to(dev)
    base.eval()

    mm = np.memmap(train_path, dtype=np.uint16, mode="r")
    chunk = np.asarray(mm[start:end], dtype=np.uint16)
    n = len(chunk)
    shift = np.zeros(n, dtype=np.float16)

    n_blocks = n // block_size
    n_batches = (n_blocks + batch_size - 1) // batch_size
    t0 = time.time()

    with torch.no_grad():
        for bi, b0 in enumerate(range(0, n_blocks, batch_size)):
            b1 = min(n_blocks, b0 + batch_size)
            B_cur = b1 - b0
            raw = np.asarray(chunk[b0 * block_size : b1 * block_size], dtype=np.int64).reshape(B_cur, block_size)
            inp = torch.from_numpy(raw).to(dev, non_blocking=True)
            h = base(inp, use_cache=False).last_hidden_state  # [B, T, 768]
            hn = F.normalize(h.float(), dim=-1)
            cos_sim = (hn[:, 1:, :] * hn[:, :-1, :]).sum(dim=-1)  # [B, T-1]
            # Cut-AFTER shift: high shift between t-1 and t triggers cut at t+1 (pos index 2..T-1)
            s_after = (1.0 - cos_sim[:, :-1]).to(torch.float16).cpu().numpy()  # [B, T-2]
            out_view = shift[b0 * block_size : b1 * block_size].reshape(B_cur, block_size)
            out_view[:, 2:] = s_after
            if gpu_id == 0 and ((bi + 1) % max(1, n_batches // 5) == 0 or bi == 2):
                done_toks = b1 * block_size
                dt = max(1e-6, time.time() - t0)
                print(f"  [h{layer_idx} cuda:0] {done_toks/1e6:.1f}M / {n/1e6:.1f}M ({done_toks/dt/1e6:.2f}M tok/s)", flush=True)

    return start, end, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", type=str, required=True)
    ap.add_argument("--out_path", type=str, required=True)
    ap.add_argument("--max_tokens", type=int, default=1_000_000_000)
    ap.add_argument("--model_name", type=str, default="gpt2")
    ap.add_argument("--layer_idx", type=int, default=6)
    ap.add_argument("--ngpus", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--block_size", type=int, default=1024)
    args = ap.parse_args()

    out_p = Path(args.out_path)
    if out_p.exists():
        print(f"Found existing {out_p}; skipping.")
        return

    mm = np.memmap(args.train_path, dtype=np.uint16, mode="r")
    n = min(len(mm), args.max_tokens)
    t0 = time.time()
    print(f"[score_h6_4gpu] Scoring {n:,} tokens (GPT-2 L={args.layer_idx}) across {args.ngpus} GPUs...")

    from transformers import AutoModel
    AutoModel.from_pretrained(args.model_name)

    shard = (n + args.ngpus - 1) // args.ngpus
    tasks = []
    for g in range(args.ngpus):
        s = g * shard
        e = min(n, s + shard)
        if s < e:
            tasks.append((g, args.train_path, s, e, args.model_name, args.layer_idx, args.batch_size, args.block_size))

    out = np.empty(n, dtype=np.float16)
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=mp.get_context("spawn")) as ex:
        for s, e, arr in ex.map(_worker, tasks):
            out[s:e] = arr

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, out)
    dt = time.time() - t0
    print(f"[score_h6_4gpu] Done in {dt:.1f}s ({n / dt:,.0f} tok/s) -> {out_p}")


if __name__ == "__main__":
    main()
