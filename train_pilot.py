"""Controlled 125M Pilot Trainer for Surprisal-Budgeted TST vs. Fixed TST vs. NTP.

All comparisons are strictly matched in:
  - Total optimizer steps (and therefore total Transformer FLOPs)
  - Sequence length L, global batch size, LR schedule, and random seed
  - Phase 1 (first `phase1_ratio` of steps, default 0.30) -> Phase 2 (standard s=1 NTP)
  - Validation strictly evaluated on exact `eval_tokens` of standard s=1 NTP
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from bagger import (
    PMIPhraseScorer,
    SmoothedTrigramScorer,
    compute_word_and_clause_masks,
    compute_word_starts,
    pack_fixed_bags,
    pack_pmi_phrase_bags,
    pack_random_matching_histogram,
    pack_surprisal_bags,
    pack_surprisal_bags_after,
    pack_top_score_cuts,
    score_with_lm,
    tune_pmi_thresh_for_target_s,
    tune_tau_after_for_target_s,
    tune_tau_for_target_s,
    tune_top_score_for_target_s,
)
from model import ModelConfig, TSTTransformer


class BagStreamDataset:
    """Vectorized ragged bag streamer: packs [B, L, s_max] tensors with zero inner Python loops.
    When fixed_horizon_k > 0, also returns exact next-K raw tokens [B, L, K] and raw token
    end-positions pos_ids [B, L] relative to each sequence start.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        seq_len: int,
        s_max: int,
        fixed_horizon_k: int = 0,
        max_rope_len: int = 16384,
        token_surp: np.ndarray | None = None,
        surp_weight_beta: float = 0.0,
        recency_gamma: float = 0.0,
    ):
        self.tokens = tokens
        self.offsets = offsets
        self.n_bags = len(offsets) - 1
        self.n_tokens = len(tokens)
        self.seq_len = seq_len
        self.s_max = s_max
        self.fixed_horizon_k = fixed_horizon_k
        self.max_rope_len = max_rope_len
        self.token_surp = token_surp
        self.surp_weight_beta = surp_weight_beta
        self.recency_gamma = recency_gamma
        self.ar_smax = np.arange(s_max, dtype=np.int64)[None, None, :]  # [1, 1, s_max]
        self.ar_k = np.arange(max(1, fixed_horizon_k), dtype=np.int64)[None, None, :]  # [1, 1, K]
        self.cursor = 0

    def next_batch(self, batch_size: int, device: str):
        if self.fixed_horizon_k > 0:
            L = self.seq_len
            total_bags = batch_size * L
            if self.cursor + total_bags + 4 > self.n_bags:
                self.cursor = 0
            b0 = self.cursor
            self.cursor += total_bags

            starts = self.offsets[b0 : b0 + total_bags].reshape(batch_size, L)
            ends = self.offsets[b0 + 1 : b0 + total_bags + 1].reshape(batch_size, L)
            lens = np.minimum(ends - starts, self.s_max)

            mask = self.ar_smax < lens[:, :, None]
            idx = np.minimum(starts[:, :, None] + self.ar_smax, self.n_tokens - 1)
            in_tokens = np.where(mask, self.tokens[idx], 0).astype(np.int64, copy=False)

            in_weights = None
            if self.token_surp is not None and self.surp_weight_beta > 0.0:
                s_vals = np.maximum(np.asarray(self.token_surp[idx], dtype=np.float32), 1e-4)
                w_np = np.where(mask, np.power(s_vals, self.surp_weight_beta), 0.0).astype(np.float32, copy=False)
                in_weights = torch.from_numpy(w_np).to(device, non_blocking=True)
            elif self.recency_gamma > 0.0:
                # Distance from bag end: last token has dist=1, first token has dist=len
                dist = np.maximum(lens[:, :, None] - self.ar_smax, 1).astype(np.float32)
                w_np = np.where(mask, np.power(dist, -self.recency_gamma), 0.0).astype(np.float32, copy=False)
                in_weights = torch.from_numpy(w_np).to(device, non_blocking=True)

            tgt_idx = np.minimum(ends[:, :, None] + self.ar_k, self.n_tokens - 1)
            tgt_tokens = self.tokens[tgt_idx].astype(np.int64, copy=False)

            pos_ids = np.clip((ends - 1) - starts[:, :1], 0, self.max_rope_len - 1).astype(np.int64, copy=False)
            raw_toks_seen = int(lens.sum())
            return (
                torch.from_numpy(in_tokens).to(device, non_blocking=True),
                torch.from_numpy(mask).to(device, non_blocking=True),
                torch.from_numpy(tgt_tokens).to(device, non_blocking=True),
                torch.from_numpy(pos_ids).to(device, non_blocking=True),
                in_weights,
                raw_toks_seen,
            )

        L = self.seq_len + 1  # L bags -> L-1 input/target pairs
        total_bags = batch_size * L
        if self.cursor + total_bags > self.n_bags:
            self.cursor = 0
        b0 = self.cursor
        self.cursor += total_bags

        starts = self.offsets[b0 : b0 + total_bags].reshape(batch_size, L)
        ends = self.offsets[b0 + 1 : b0 + total_bags + 1].reshape(batch_size, L)
        lens = np.minimum(ends - starts, self.s_max)

        mask = self.ar_smax < lens[:, :, None]
        idx = np.minimum(starts[:, :, None] + self.ar_smax, self.n_tokens - 1)
        bag_tokens = np.where(mask, self.tokens[idx], 0).astype(np.int64, copy=False)
        raw_toks_seen = int(lens.sum())

        return (
            torch.from_numpy(bag_tokens).to(device, non_blocking=True),
            torch.from_numpy(mask).to(device, non_blocking=True),
            raw_toks_seen,
        )


class NTPStreamDataset:
    """Vectorized sequential s=1 NTP stream from a 1D token array."""

    def __init__(self, tokens: np.ndarray, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len
        self.n = len(tokens)
        self.cursor = 0

    def next_batch(self, batch_size: int, device: str):
        L = self.seq_len + 1
        need = batch_size * L
        if self.cursor + need > self.n:
            self.cursor = 0
        chunk = self.tokens[self.cursor : self.cursor + need].reshape(batch_size, L).astype(np.int64, copy=False)
        self.cursor += need
        return torch.from_numpy(chunk).to(device, non_blocking=True), batch_size * self.seq_len


@torch.no_grad()
def evaluate_ntp(
    model: TSTTransformer,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    eval_tokens: int,
    device: str,
    use_bf16: bool,
) -> float:
    """Evaluate standard s=1 NTP loss over an exact physical token budget `eval_tokens`."""
    model.eval()
    tokens_per_batch = batch_size * seq_len
    n_batches = max(1, eval_tokens // tokens_per_batch)
    loader = NTPStreamDataset(val_tokens, seq_len)
    total_loss = 0.0
    amp_dev = "cuda" if device.startswith("cuda") else "cpu"
    for _ in range(n_batches):
        inp, _ = loader.next_batch(batch_size, device)
        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model.forward_ntp(inp)
        total_loss += loss.item()
    model.train()
    return total_loss / n_batches


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def get_or_compute_surp(args, train_tokens: np.ndarray) -> np.ndarray:
    """Load cached float16 surprisal scores if available, else compute and save."""
    cache_path = Path(args.surp_cache) if args.surp_cache else None
    if cache_path is not None and cache_path.exists():
        print(f"  Loading cached surprisal from {cache_path}...")
        surp = np.load(cache_path, mmap_mode="r")
        if len(surp) >= len(train_tokens):
            return np.asarray(surp[: len(train_tokens)], dtype=np.float32)

    w = 8 if args.mode == "lm_short" else None
    t0 = time.time()
    print(f"  Scoring {len(train_tokens):,} tokens with {args.scorer_model} (short_window={w})...")
    surp = score_with_lm(
        train_tokens,
        model_name=args.scorer_model,
        device=args.device,
        short_window=w,
        local_files_only=args.local_files_only,
    )
    print(f"  Scored in {time.time() - t0:.1f}s ({len(train_tokens) / max(1e-6, time.time() - t0):,.0f} tok/s)")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, surp.astype(np.float16))
        print(f"  Saved float16 surprisal cache to {cache_path}")
    return surp


def build_bag_offsets(args, phase1_tokens: np.ndarray, vocab_size: int, tokenizer=None) -> np.ndarray:
    """Build Phase-1 bag offsets according to `--mode`."""
    mode = args.mode
    if mode == "ntp":
        return pack_fixed_bags(len(phase1_tokens), 1)
    if mode == "fixed":
        return pack_fixed_bags(len(phase1_tokens), int(round(args.target_s)))

    is_ws, is_cb = (None, None)
    if tokenizer is not None and (args.respect_words or mode in ("pmi_phrase", "lm_clause", "random_clause")):
        is_ws, is_cb = compute_word_and_clause_masks(phase1_tokens, tokenizer)
        if not args.respect_words and mode not in ("pmi_phrase", "lm_clause", "random_clause"):
            is_ws = None

    if mode == "pmi_phrase":
        # Fit on first 20M tokens, calibrate threshold on out-of-sample slice [20M, 20.5M]
        fit_n = min(len(phase1_tokens), 20_000_000)
        scorer = PMIPhraseScorer(min_count=5).fit(phase1_tokens[:fit_n], vocab_size)
        cohesion = scorer.score_transitions(phase1_tokens)
        cal_start = fit_n if len(phase1_tokens) > fit_n + 500_000 else 0
        thresh = tune_pmi_thresh_for_target_s(
            cohesion,
            args.target_s,
            s_max=args.s_max,
            is_word_start=is_ws,
            is_clause_break=is_cb,
            sample_start=cal_start,
        )
        print(f"  [pmi_phrase] calibrated cohesion thresh={thresh:.3f} (out-of-sample start={cal_start:,})")
        return pack_pmi_phrase_bags(cohesion, thresh, s_max=args.s_max, is_word_start=is_ws, is_clause_break=is_cb)

    if mode == "ngram":
        fit_n = min(len(phase1_tokens), 5_000_000)
        scorer = SmoothedTrigramScorer().fit(phase1_tokens[:fit_n], vocab_size)
        surp = scorer.score(phase1_tokens)
        cal_start = fit_n if len(phase1_tokens) > fit_n + 300_000 else 0
        tau = tune_tau_for_target_s(surp, args.target_s, s_max=args.s_max, is_word_start=is_ws, sample_start=cal_start)
        return pack_surprisal_bags(surp, tau, s_max=args.s_max, is_word_start=is_ws)

    if mode == "lm_after":
        surp = get_or_compute_surp(args, phase1_tokens)
        tau = tune_tau_after_for_target_s(surp, args.target_s, s_max=args.s_max)
        print(f"  [lm_after] calibrated Cut-AFTER tau={tau:.3f} bits")
        return pack_surprisal_bags_after(surp, tau, s_max=args.s_max)

    if mode == "hidden_cos_after":
        assert args.surp_cache and Path(args.surp_cache).exists(), "--surp_cache (from score_h6_4gpu.py) required!"
        scores = np.asarray(np.load(args.surp_cache, mmap_mode="r")[: len(phase1_tokens)], dtype=np.float32)
        th = tune_top_score_for_target_s(scores, args.target_s, s_max=args.s_max)
        print(f"  [hidden_cos_after] calibrated Cut-AFTER shift thresh={th:.4f}")
        return pack_top_score_cuts(scores, th, s_max=args.s_max)

    if mode in ("lm_full", "lm_short", "lm_clause", "random", "random_clause"):
        surp = get_or_compute_surp(args, phase1_tokens)
        cb_use = is_cb if mode in ("lm_clause", "random_clause") else None
        tau = tune_tau_for_target_s(surp, args.target_s, s_max=args.s_max, is_word_start=is_ws, is_clause_break=cb_use)
        offs = pack_surprisal_bags(surp, tau, s_max=args.s_max, is_word_start=is_ws, is_clause_break=cb_use)
        if mode in ("random", "random_clause"):
            return pack_random_matching_histogram(len(phase1_tokens), offs, seed=args.seed)
        return offs

    raise ValueError(f"Unknown mode: {mode}")


def load_token_array(path_str: str) -> np.ndarray:
    """Load either uint16 raw .bin memmap or .npy token array."""
    p = Path(path_str)
    if p.suffix == ".bin":
        return np.memmap(p, dtype=np.uint16, mode="r")
    return np.load(p, mmap_mode="r")


def load_data(args):
    """Load pre-tokenized .bin/.npy shards or generate structured smoke-test data."""
    if args.smoke_test:
        rng = np.random.default_rng(args.seed)
        pattern = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)
        chunks = []
        for _ in range(400):
            if rng.random() < 0.6:
                chunks.append(pattern)
            else:
                chunks.append(rng.integers(100, 500, size=6, dtype=np.int32))
        all_toks = np.concatenate(chunks)
        split = int(0.85 * len(all_toks))
        return all_toks[:split], all_toks[split:], 1024, None

    train_tokens = load_token_array(args.train_path)
    val_tokens = load_token_array(args.val_path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=args.local_files_only)
    return train_tokens, val_tokens, len(tok), tok


def main():
    p = argparse.ArgumentParser(description="Surprisal-Budgeted TST Pilot Trainer")
    p.add_argument(
        "--mode",
        choices=[
            "ntp",
            "fixed",
            "random",
            "random_clause",
            "ngram",
            "pmi_phrase",
            "lm_full",
            "lm_short",
            "lm_clause",
            "lm_after",
            "hidden_cos_after",
        ],
        default="fixed",
    )
    p.add_argument("--arch", choices=["64m", "125m"], default="64m")
    p.add_argument("--target_s", type=float, default=6.0)
    p.add_argument("--s_max", type=int, default=12)
    p.add_argument("--phase1_ratio", type=float, default=0.30, help="Fraction of steps in TST Phase 1 (Nous: 0.30)")
    p.add_argument("--phase2_offset", type=int, default=0, help="Start offset in train_tokens for Phase 2 (0 = auto disjoint if room)")
    p.add_argument("--pool_norm", choices=["mean", "sqrt"], default="mean")
    p.add_argument("--mce_weighting", choices=["bag", "token"], default="bag")
    p.add_argument("--fixed_horizon_k", type=int, default=0, help="If >0, predict next fixed K raw tokens (no Jensen penalty)")
    p.add_argument("--power_alpha", type=float, default=1.25, help="Power-law MCE decay exponent (Nous: 1.25; 0=uniform)")
    p.add_argument("--surp_weight_beta", type=float, default=0.0, help="If >0, weight tokens inside each bag by cache_score^beta")
    p.add_argument("--recency_gamma", type=float, default=0.0, help="If >0, zero-teacher recency weights (s - k)^(-gamma) inside bags")
    p.add_argument("--true_pos_rope", action="store_true", help="Use exact raw token end-position in RoPE during Phase 1")
    p.add_argument("--respect_words", action="store_true")

    # Invariant physical training & eval budgets
    p.add_argument("--total_compute_tokens", type=int, default=1_000_000_000, help="steps * global_bs * seq_len")
    p.add_argument("--warmup_compute_tokens", type=int, default=20_000_000)
    p.add_argument("--eval_tokens", type=int, default=2_097_152)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    # Data, scorer & runtime
    p.add_argument("--train_path", type=str, default="data/train.bin")
    p.add_argument("--val_path", type=str, default="data/val.bin")
    p.add_argument("--tokenizer", type=str, default="gpt2")
    p.add_argument("--scorer_model", type=str, default="gpt2")
    p.add_argument("--surp_cache", type=str, default="")
    p.add_argument("--score_only", action="store_true", help="Only compute & save --surp_cache, then exit")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_json", type=str, default="")
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    if args.smoke_test:
        args.device = "cpu"
        args.seq_len = 32
        args.batch_size = 4
        args.grad_accum = 1
        args.total_compute_tokens = 2560  # 20 steps
        args.warmup_compute_tokens = 512
        args.eval_tokens = 512

    train_tokens, val_tokens, vocab_size, tokenizer = load_data(args)

    if args.score_only:
        get_or_compute_surp(args, train_tokens)
        return

    if args.smoke_test:
        cfg = ModelConfig(vocab_size=vocab_size, d_model=128, n_layers=2, n_heads=4, d_ff=384, max_seq_len=args.seq_len + 1)
    elif args.arch == "64m":
        cfg = ModelConfig(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=8, d_ff=1376, max_seq_len=args.seq_len + 1)
    else:
        cfg = ModelConfig(vocab_size=vocab_size, d_model=768, n_layers=12, n_heads=12, d_ff=2048, max_seq_len=args.seq_len + 1)

    model = TSTTransformer(cfg).to(args.device)
    n_params = model.count_parameters()
    if args.compile and args.device.startswith("cuda"):
        model = torch.compile(model)
    use_bf16 = args.device.startswith("cuda")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, args.total_compute_tokens // tokens_per_step)
    warmup_steps = max(1, args.warmup_compute_tokens // tokens_per_step)
    phase1_steps = 0 if args.mode == "ntp" else int(round(total_steps * args.phase1_ratio))

    print(
        f"[surprisal-tst] mode={args.mode} target_s={args.target_s} params={n_params/1e6:.2f}M "
        f"steps={total_steps} (phase1={phase1_steps}, phase2={total_steps-phase1_steps}) device={args.device}"
    )

    bag_loader = None
    actual_avg_s = 1.0
    if phase1_steps > 0:
        # Only pack the exact prefix needed for Phase 1 (+1% safety margin) so cache hits cleanly
        needed_p1_raw = int(phase1_steps * tokens_per_step * args.target_s * 1.01) + 1_000_000
        p1_slice = train_tokens[: min(len(train_tokens), needed_p1_raw)]
        offsets = build_bag_offsets(args, p1_slice, vocab_size, tokenizer)
        sizes = np.diff(offsets)
        actual_avg_s = float(sizes.mean())
        print(f"  Phase-1 bags built: n_bags={len(sizes):,} actual_avg_s={actual_avg_s:.3f} ± {sizes.std():.3f}")
        p1_surp = None
        if args.surp_weight_beta > 0.0:
            p1_surp = get_or_compute_surp(args, p1_slice)
            print(f"  Teacher-weighted superposition enabled: beta={args.surp_weight_beta:.2f}")
        bag_loader = BagStreamDataset(
            p1_slice,
            offsets,
            args.seq_len,
            args.s_max,
            fixed_horizon_k=args.fixed_horizon_k,
            max_rope_len=cfg.max_rope_len,
            token_surp=p1_surp,
            surp_weight_beta=args.surp_weight_beta,
            recency_gamma=args.recency_gamma,
        )

    p2_off = args.phase2_offset
    if p2_off > 0 and p2_off < len(train_tokens):
        ntp_loader = NTPStreamDataset(train_tokens[p2_off:], args.seq_len)
    else:
        ntp_loader = NTPStreamDataset(train_tokens, args.seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    t0 = time.time()
    total_raw_tokens = 0
    history = []
    amp_dev = "cuda" if use_bf16 else "cpu"

    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, warmup_steps, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        in_phase1 = step < phase1_steps
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                if in_phase1:
                    if args.fixed_horizon_k > 0:
                        bt, bm, tgt, pos_ids, in_w, rtoks = bag_loader.next_batch(args.batch_size, args.device)
                        loss = model.forward_tst_fixed_horizon(
                            bt,
                            bm,
                            tgt,
                            pos_ids=pos_ids if args.true_pos_rope else None,
                            in_weights=in_w,
                            pool_norm=args.pool_norm,
                            power_alpha=args.power_alpha,
                        )
                    else:
                        bt, bm, rtoks = bag_loader.next_batch(args.batch_size, args.device)
                        loss = model.forward_tst(bt, bm, pool_norm=args.pool_norm, mce_weighting=args.mce_weighting)
                else:
                    inp, rtoks = ntp_loader.next_batch(args.batch_size, args.device)
                    loss = model.forward_ntp(inp)
                loss = loss / args.grad_accum
            loss.backward()
            step_loss += loss.item()
            total_raw_tokens += rtoks

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == phase1_steps - 1 or step == total_steps - 1 or (step + 1) % max(1, total_steps // 10) == 0:
            val_loss = evaluate_ntp(model, val_tokens, args.seq_len, args.batch_size, args.eval_tokens, args.device, use_bf16)
            elapsed = time.time() - t0
            rec = {
                "step": step + 1,
                "phase": 1 if in_phase1 else 2,
                "train_loss": round(step_loss, 4),
                "val_ntp_loss": round(val_loss, 4),
                "raw_tokens": total_raw_tokens,
                "wall_sec": round(elapsed, 2),
                "raw_tok_per_sec": round(total_raw_tokens / max(1e-6, elapsed), 1),
            }
            history.append(rec)
            print(
                f"  step {step+1:5d}/{total_steps} [P{rec['phase']}] train={step_loss:.4f} "
                f"val_ntp={val_loss:.4f} raw_toks={total_raw_tokens:,} ({rec['raw_tok_per_sec']:,.0f} tok/s)"
            )

    summary = {
        "mode": args.mode,
        "target_s": args.target_s,
        "actual_avg_s": actual_avg_s,
        "phase1_ratio": args.phase1_ratio,
        "pool_norm": args.pool_norm,
        "mce_weighting": args.mce_weighting,
        "params": n_params,
        "total_steps": total_steps,
        "total_raw_tokens": total_raw_tokens,
        "final_val_ntp_loss": history[-1]["val_ntp_loss"],
        "history": history,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"DONE: final_val_ntp_loss={summary['final_val_ntp_loss']:.4f}")


if __name__ == "__main__":
    main()
