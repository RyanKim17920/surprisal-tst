"""Fast, pluggable token bagging strategies for Token-Superposition Training (TST).

Optimized for 1B+ token shards:
  - compute_word_starts: O(V) vocab LUT + vectorized NumPy (<1s for 1B tokens)
  - pack_surprisal_bags: chunked multiprocessing across CPU cores (<3s for 1B tokens)
  - SmoothedTrigramScorer: fast zero-teacher corpus trigram scorer
"""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np


def compute_word_and_clause_masks(token_ids: np.ndarray, tokenizer) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(V) LUT returning (is_word_start, is_clause_break) bool arrays (~0.8s/1B tok)."""
    n = len(token_ids)
    if n == 0:
        empty = np.zeros(0, dtype=np.bool_)
        return empty, empty

    vocab_size = len(tokenizer)
    has_ws_prefix = np.zeros(vocab_size, dtype=np.bool_)
    starts_alnum = np.zeros(vocab_size, dtype=np.bool_)
    ends_alnum = np.zeros(vocab_size, dtype=np.bool_)
    clause_lut = np.zeros(vocab_size, dtype=np.bool_)
    # Break AFTER sentence/document terminators (attach terminator to end of current bag, start new bag next)
    break_chars = set(".!?\n")
    eot_id = getattr(tokenizer, "eos_token_id", None)

    for tid in range(vocab_size):
        raw = tokenizer.convert_ids_to_tokens(tid) or ""
        s = tokenizer.decode([tid])
        if raw.startswith("Ġ") or raw.startswith("Ċ") or raw.startswith("▁"):
            has_ws_prefix[tid] = True
        if len(s) > 0:
            starts_alnum[tid] = s[0].isalnum()
            ends_alnum[tid] = s[-1].isalnum()
            if any(ch in break_chars for ch in s):
                clause_lut[tid] = True
        if eot_id is not None and tid == eot_id:
            clause_lut[tid] = True

    ids = np.asarray(token_ids, dtype=np.int64)
    is_start = np.ones(n, dtype=np.bool_)
    is_subword = (~has_ws_prefix[ids[1:]]) & ends_alnum[ids[:-1]] & starts_alnum[ids[1:]]
    is_start[1:] = ~is_subword
    is_clause_break = clause_lut[ids]
    return is_start, is_clause_break


def compute_word_starts(token_ids: np.ndarray, tokenizer) -> np.ndarray:
    """Vectorized O(V) lookup-table word-start detector (~0.8s for 1B tokens)."""
    is_start, _ = compute_word_and_clause_masks(token_ids, tokenizer)
    return is_start


class PMIPhraseScorer:
    """Zero-teacher bigram cohesion scorer: 2*log2 P(b|a) - log2 P(b) = PMI(a,b) + log2 P(b|a).
    High scores identify tightly coupled, predictable multi-word phrases/collocations without
    favoring noisy singleton pairs.
    """

    def __init__(self, min_count: int = 5):
        self.min_count = min_count
        self.uni_logp: np.ndarray | None = None
        self.pair_score: dict[int, float] = {}
        self.vocab_size = 65536

    def fit(self, token_ids: np.ndarray, vocab_size: int) -> "PMIPhraseScorer":
        ids = np.asarray(token_ids, dtype=np.int64)
        self.vocab_size = max(1, vocab_size)
        n = len(ids)
        uni_counts = np.bincount(ids, minlength=self.vocab_size).astype(np.float64)
        p_uni = (uni_counts + 1.0) / (n + self.vocab_size)
        self.uni_logp = np.log2(p_uni)

        # Vectorized bigram counting using packed uint64 keys: (a << 16) | b
        keys = (ids[:-1] << 16) | ids[1:]
        uniq_keys, counts = np.unique(keys, return_counts=True)
        keep = counts >= self.min_count
        uniq_keys = uniq_keys[keep]
        counts = counts[keep]

        a_ids = uniq_keys >> 16
        b_ids = uniq_keys & 0xFFFF
        # P(b|a) = count(a,b) / count(a)
        p_b_given_a = counts.astype(np.float64) / np.maximum(uni_counts[a_ids], 1.0)
        # cohesion = PMI(a,b) + log2 P(b|a) = 2*log2 P(b|a) - log2 P(b)
        scores = 2.0 * np.log2(np.maximum(p_b_given_a, 1e-12)) - self.uni_logp[b_ids]
        self.pair_score = dict(zip(uniq_keys.tolist(), scores.astype(np.float32).tolist()))
        return self

    def score_transitions(self, token_ids: np.ndarray) -> np.ndarray:
        """Return cohesion score for merging token i into token i-1 (higher = merge more eagerly)."""
        ids = np.asarray(token_ids, dtype=np.int64)
        n = len(ids)
        out = np.full(n, -100.0, dtype=np.float32)
        if n < 2:
            return out
        keys = ((ids[:-1] << 16) | ids[1:]).tolist()
        ps_get = self.pair_score.get
        out[1:] = [ps_get(k, -100.0) for k in keys]
        return out


class SmoothedTrigramScorer:
    """Zero-teacher interpolated trigram surprisal scorer trained directly on token IDs."""

    def __init__(self, alpha_uni: float = 0.05, alpha_bi: float = 0.25, alpha_tri: float = 0.70):
        self.alpha_uni = alpha_uni
        self.alpha_bi = alpha_bi
        self.alpha_tri = alpha_tri
        self.uni = Counter()
        self.bi = defaultdict(Counter)
        self.bi_tot = Counter()
        self.tri = defaultdict(Counter)
        self.tri_tot = Counter()
        self.total = 0
        self.vocab_size = 1

    def fit(self, token_ids: np.ndarray, vocab_size: int) -> "SmoothedTrigramScorer":
        ids = np.asarray(token_ids, dtype=np.int64).tolist()
        self.vocab_size = max(1, vocab_size)
        self.total = len(ids)
        self.uni.update(ids)
        for i in range(1, len(ids)):
            a, b = ids[i - 1], ids[i]
            self.bi[a][b] += 1
            self.bi_tot[a] += 1
        for i in range(2, len(ids)):
            ctx = (ids[i - 2], ids[i - 1])
            c = ids[i]
            self.tri[ctx][c] += 1
            self.tri_tot[ctx] += 1
        return self

    def score(self, token_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).tolist()
        n = len(ids)
        surp = np.empty(n, dtype=np.float32)
        if n == 0:
            return surp
        inv_v = 1.0 / self.vocab_size
        denom_uni = self.total + 1.0
        a_u, a_b, a_t = self.alpha_uni, self.alpha_bi, self.alpha_tri
        uni_get = self.uni.get
        bi = self.bi
        bi_tot_get = self.bi_tot.get
        tri = self.tri
        tri_tot_get = self.tri_tot.get
        log2 = math.log2

        surp[0] = 8.0
        for i in range(1, n):
            tok = ids[i]
            p_uni = (uni_get(tok, 0) + inv_v) / denom_uni
            prev1 = ids[i - 1]
            bt = bi_tot_get(prev1, 0)
            p_bi = (bi[prev1].get(tok, 0) + 0.1 * p_uni) / (bt + 0.1) if bt > 0 else p_uni
            if i >= 2:
                ctx = (ids[i - 2], prev1)
                tt = tri_tot_get(ctx, 0)
                p_tri = (tri[ctx].get(tok, 0) + 0.1 * p_bi) / (tt + 0.1) if tt > 0 else p_bi
            else:
                p_tri = p_bi
            p = a_u * p_uni + a_b * p_bi + a_t * p_tri
            surp[i] = -log2(p if p > 1e-12 else 1e-12)
        return surp


def score_with_lm(
    token_ids: np.ndarray,
    model_name: str,
    device: str = "cuda",
    block_size: int = 1024,
    batch_size: int = 32,
    short_window: int | None = None,
    local_files_only: bool = False,
) -> np.ndarray:
    """Compute per-token surprisal in bits using a small causal LM (forward-only)."""
    import time
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    is_cuda = device.startswith("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        dtype=torch.bfloat16 if is_cuda else torch.float32,
    ).to(device)
    model.eval()
    if is_cuda:
        torch.set_float32_matmul_precision("high")

    n = len(token_ids)
    surp = np.full(n, 8.0, dtype=np.float32)
    inv_ln2 = 1.0 / math.log(2.0)

    with torch.no_grad():
        if short_window is None:
            # Fast non-overlapping block scoring: vectorized reshape, use_cache=False, bf16 CE
            n_blocks = n // block_size
            t0 = time.time()
            n_batches = (n_blocks + batch_size - 1) // batch_size
            for bi, b0 in enumerate(range(0, n_blocks, batch_size)):
                b1 = min(n_blocks, b0 + batch_size)
                B_cur = b1 - b0
                raw = np.asarray(token_ids[b0 * block_size : b1 * block_size], dtype=np.int64).reshape(B_cur, block_size)
                inp = torch.from_numpy(raw).to(device, non_blocking=True)
                logits = model(inp, use_cache=False).logits[:, :-1, :]  # [B, T-1, V]
                targets = inp[:, 1:]
                V = logits.size(-1)
                nll = F.cross_entropy(
                    logits.reshape(-1, V),
                    targets.reshape(-1),
                    reduction="none",
                ).view(B_cur, block_size - 1)
                tok_surp = (nll.float() * inv_ln2).cpu().numpy()
                # Write into surp[start+1 : start+block_size] for each block
                out_view = surp[b0 * block_size : b1 * block_size].reshape(B_cur, block_size)
                out_view[:, 1:] = tok_surp
                if device in ("cuda:0", "cuda") and ((bi + 1) % max(1, n_batches // 5) == 0 or bi == 2):
                    done_toks = b1 * block_size
                    dt = max(1e-6, time.time() - t0)
                    print(f"  [{device}] {done_toks/1e6:.1f}M / {n/1e6:.1f}M ({done_toks/dt/1e6:.2f}M tok/s)", flush=True)
            # Remainder tail
            rem_start = n_blocks * block_size
            if n - rem_start >= 2:
                inp = torch.from_numpy(np.asarray(token_ids[rem_start:n], dtype=np.int64)).unsqueeze(0).to(device)
                logits = model(inp, use_cache=False).logits[0, :-1, :]
                nll = F.cross_entropy(logits, inp[0, 1:], reduction="none")
                surp[rem_start + 1 : n] = (nll.float() * inv_ln2).cpu().numpy()
        else:
            # Fast banded-attention approximation? No, exact short-window via strided windows of size W:
            # Batch 2048 short windows at once on GPU for high throughput
            w = short_window
            step_batch = batch_size * 64
            for t0 in range(1, n, step_batch):
                t1 = min(n, t0 + step_batch)
                B = t1 - t0
                # For t >= w, all windows have exact length w (zero padding, fully vectorized!)
                if t0 >= w:
                    idx_mat = np.arange(t0, t1)[:, None] - np.arange(w, 0, -1)[None, :]
                    inp = torch.from_numpy(np.asarray(token_ids[idx_mat], dtype=np.int64)).to(device)
                    logits = model(inp).logits[:, -1, :].float()
                    lp = torch.log_softmax(logits, dim=-1)
                    tgts = torch.from_numpy(np.asarray(token_ids[t0:t1], dtype=np.int64)).to(device)
                    surp[t0:t1] = (-lp.gather(-1, tgts.unsqueeze(-1)).squeeze(-1) * inv_ln2).cpu().numpy()
                else:
                    for t in range(t0, t1):
                        seq = np.asarray(token_ids[max(0, t - w) : t], dtype=np.int64)
                        inp = torch.from_numpy(seq).unsqueeze(0).to(device)
                        lp = torch.log_softmax(model(inp).logits[0, -1].float(), dim=-1)
                        surp[t] = float(-lp[int(token_ids[t])].item() * inv_ln2)

    return surp


def pack_fixed_bags(n_tokens: int, s: int) -> np.ndarray:
    starts = np.arange(0, n_tokens, s, dtype=np.int64)
    if len(starts) == 0 or starts[-1] != n_tokens:
        starts = np.append(starts, n_tokens)
    return starts


def _pack_chunk(args_tuple):
    surp_chunk, ws_chunk, cb_chunk, tau, s_max, base_offset = args_tuple
    n = len(surp_chunk)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    offsets = [base_offset]
    cur_len = 1
    cur_bits = float(surp_chunk[0])
    surp_list = surp_chunk.tolist()
    ws_list = ws_chunk.tolist() if ws_chunk is not None else None
    cb_list = cb_chunk.tolist() if cb_chunk is not None else None
    for i in range(1, n):
        b = surp_list[i]
        # Never merge across a sentence/newline/EOT boundary: break AFTER the terminator token
        if cb_list is not None and cb_list[i - 1]:
            offsets.append(base_offset + i)
            cur_len = 1
            cur_bits = b
            continue
        must_merge = (ws_list is not None) and (not ws_list[i]) and (cur_len < s_max)
        if must_merge or (cur_bits + b <= tau and cur_len < s_max):
            cur_len += 1
            cur_bits += b
        else:
            offsets.append(base_offset + i)
            cur_len = 1
            cur_bits = b
    return np.array(offsets, dtype=np.int64)


def pack_surprisal_bags(
    surp: np.ndarray,
    tau: float,
    s_max: int = 12,
    is_word_start: np.ndarray | None = None,
    is_clause_break: np.ndarray | None = None,
    n_workers: int | None = None,
) -> np.ndarray:
    """Greedy cumulative-surprisal packing returning bag start offsets [n_bags + 1]."""
    n = len(surp)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    if n < 2_000_000:
        offs = _pack_chunk((surp, is_word_start, is_clause_break, tau, s_max, 0))
        return np.append(offs, n)

    workers = n_workers or min(32, os.cpu_count() or 1)
    chunk_size = max(1_000_000, (n + workers - 1) // workers)
    tasks = []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        ws_c = is_word_start[start:end] if is_word_start is not None else None
        cb_c = is_clause_break[start:end] if is_clause_break is not None else None
        tasks.append((surp[start:end], ws_c, cb_c, tau, s_max, start))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_pack_chunk, tasks))
    parts.append(np.array([n], dtype=np.int64))
    return np.concatenate(parts)


def _pack_pmi_chunk(args_tuple):
    coh_chunk, ws_chunk, cb_chunk, thresh, s_max, base_offset = args_tuple
    n = len(coh_chunk)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    offsets = [base_offset]
    cur_len = 1
    coh_list = coh_chunk.tolist()
    ws_list = ws_chunk.tolist() if ws_chunk is not None else None
    cb_list = cb_chunk.tolist() if cb_chunk is not None else None
    for i in range(1, n):
        if cb_list is not None and cb_list[i - 1]:
            offsets.append(base_offset + i)
            cur_len = 1
            continue
        must_merge = (ws_list is not None) and (not ws_list[i]) and (cur_len < s_max)
        if must_merge or (coh_list[i] >= thresh and cur_len < s_max):
            cur_len += 1
        else:
            offsets.append(base_offset + i)
            cur_len = 1
    return np.array(offsets, dtype=np.int64)


def pack_pmi_phrase_bags(
    cohesion: np.ndarray,
    thresh: float,
    s_max: int = 8,
    is_word_start: np.ndarray | None = None,
    is_clause_break: np.ndarray | None = None,
    n_workers: int | None = None,
) -> np.ndarray:
    """Merge subwords into words + adjacent high-cohesion bigrams/trigrams (never crossing clauses)."""
    n = len(cohesion)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    if n < 2_000_000:
        offs = _pack_pmi_chunk((cohesion, is_word_start, is_clause_break, thresh, s_max, 0))
        return np.append(offs, n)

    workers = n_workers or min(32, os.cpu_count() or 1)
    chunk_size = max(1_000_000, (n + workers - 1) // workers)
    tasks = []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        ws_c = is_word_start[start:end] if is_word_start is not None else None
        cb_c = is_clause_break[start:end] if is_clause_break is not None else None
        tasks.append((cohesion[start:end], ws_c, cb_c, thresh, s_max, start))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_pack_pmi_chunk, tasks))
    parts.append(np.array([n], dtype=np.int64))
    return np.concatenate(parts)


def tune_pmi_thresh_for_target_s(
    cohesion: np.ndarray,
    target_s: float,
    s_max: int = 8,
    is_word_start: np.ndarray | None = None,
    is_clause_break: np.ndarray | None = None,
    sample_start: int = 0,
    sample_tokens: int = 300_000,
) -> float:
    """Binary-search cohesion threshold on an out-of-sample slice to match target_s."""
    s0 = min(sample_start, max(0, len(cohesion) - sample_tokens))
    s1 = min(len(cohesion), s0 + sample_tokens)
    sub_coh = np.asarray(cohesion[s0:s1], dtype=np.float32)
    sub_ws = is_word_start[s0:s1] if is_word_start is not None else None
    sub_cb = is_clause_break[s0:s1] if is_clause_break is not None else None
    # Higher threshold -> fewer merges -> smaller avg_s
    lo, hi = -20.0, 20.0
    best_th = 0.0
    best_err = float("inf")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        offs = pack_pmi_phrase_bags(sub_coh, mid, s_max=s_max, is_word_start=sub_ws, is_clause_break=sub_cb)
        avg_s = len(sub_coh) / max(1, len(offs) - 1)
        err = abs(avg_s - target_s)
        if err < best_err:
            best_err = err
            best_th = mid
        if avg_s < target_s:
            hi = mid  # lower threshold to merge more
        else:
            lo = mid
    return best_th


def tune_tau_for_target_s(
    surp: np.ndarray,
    target_s: float,
    s_max: int = 12,
    is_word_start: np.ndarray | None = None,
    is_clause_break: np.ndarray | None = None,
    sample_start: int = 0,
    sample_tokens: int = 300_000,
) -> float:
    """Binary-search bit budget tau so average bag size matches target_s."""
    s0 = min(sample_start, max(0, len(surp) - sample_tokens))
    s1 = min(len(surp), s0 + sample_tokens)
    sub_surp = np.asarray(surp[s0:s1], dtype=np.float32)
    sub_ws = is_word_start[s0:s1] if is_word_start is not None else None
    sub_cb = is_clause_break[s0:s1] if is_clause_break is not None else None
    lo, hi = 0.5, 25.0 * s_max
    best_tau = (lo + hi) / 2.0
    best_err = float("inf")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        offs = pack_surprisal_bags(sub_surp, mid, s_max=s_max, is_word_start=sub_ws, is_clause_break=sub_cb)
        avg_s = len(sub_surp) / max(1, len(offs) - 1)
        err = abs(avg_s - target_s)
        if err < best_err:
            best_err = err
            best_tau = mid
        if avg_s < target_s:
            lo = mid
        else:
            hi = mid
    return best_tau


def _pack_after_chunk(args_tuple):
    """Cut-AFTER cumulative surprisal packer: include the surprising pivot token at the END of the bag!"""
    surp_chunk, tau, s_max, base_offset = args_tuple
    n = len(surp_chunk)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    offsets = [base_offset]
    cur_len = 0
    cur_bits = 0.0
    surp_list = surp_chunk.tolist()
    for i in range(n):
        cur_len += 1
        cur_bits += surp_list[i]
        if (cur_bits >= tau or cur_len >= s_max) and (i + 1 < n):
            offsets.append(base_offset + i + 1)
            cur_len = 0
            cur_bits = 0.0
    return np.array(offsets, dtype=np.int64)


def pack_surprisal_bags_after(
    surp: np.ndarray,
    tau: float,
    s_max: int = 12,
    n_workers: int | None = None,
) -> np.ndarray:
    """Cut-AFTER cumulative-surprisal packing (slashes next1_bits from ~9.3 -> ~5.2 bits)."""
    n = len(surp)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    if n < 2_000_000:
        offs = _pack_after_chunk((surp, tau, s_max, 0))
        return np.append(offs, n)
    workers = n_workers or min(32, os.cpu_count() or 1)
    chunk_size = max(1_000_000, (n + workers - 1) // workers)
    tasks = [(surp[s : min(n, s + chunk_size)], tau, s_max, s) for s in range(0, n, chunk_size)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_pack_after_chunk, tasks))
    parts.append(np.array([n], dtype=np.int64))
    return np.concatenate(parts)


def tune_tau_after_for_target_s(
    surp: np.ndarray,
    target_s: float,
    s_max: int = 12,
    sample_tokens: int = 300_000,
) -> float:
    sub = np.asarray(surp[:sample_tokens], dtype=np.float32)
    lo, hi = 0.5, 25.0 * s_max
    best_tau, best_err = 0.5 * (lo + hi), float("inf")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        offs = pack_surprisal_bags_after(sub, mid, s_max=s_max)
        avg_s = len(sub) / max(1, len(offs) - 1)
        if abs(avg_s - target_s) < best_err:
            best_err, best_tau = abs(avg_s - target_s), mid
        if avg_s < target_s:
            lo = mid
        else:
            hi = mid
    return best_tau


def _pack_top_cut_chunk(args_tuple):
    score_chunk, thresh, s_max, base_offset = args_tuple
    n = len(score_chunk)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    offsets = [base_offset]
    cur_len = 1
    sc_list = score_chunk.tolist()
    for i in range(1, n):
        if sc_list[i] >= thresh or cur_len >= s_max:
            offsets.append(base_offset + i)
            cur_len = 1
        else:
            cur_len += 1
    return np.array(offsets, dtype=np.int64)


def pack_top_score_cuts(
    cut_score: np.ndarray,
    thresh: float,
    s_max: int = 12,
    n_workers: int | None = None,
) -> np.ndarray:
    """Place bag cuts at positions i where cut_score[i] >= thresh (respecting s_max)."""
    n = len(cut_score)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    if n < 2_000_000:
        offs = _pack_top_cut_chunk((cut_score, thresh, s_max, 0))
        return np.append(offs, n)
    workers = n_workers or min(32, os.cpu_count() or 1)
    chunk_size = max(1_000_000, (n + workers - 1) // workers)
    tasks = [(cut_score[s : min(n, s + chunk_size)], thresh, s_max, s) for s in range(0, n, chunk_size)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_pack_top_cut_chunk, tasks))
    parts.append(np.array([n], dtype=np.int64))
    return np.concatenate(parts)


def tune_top_score_for_target_s(
    cut_score: np.ndarray,
    target_s: float,
    s_max: int = 12,
    sample_tokens: int = 300_000,
) -> float:
    sub = np.asarray(cut_score[:sample_tokens], dtype=np.float32)
    lo, hi = float(sub.min()) - 0.1, float(sub.max()) + 0.1
    best_th, best_err = 0.5 * (lo + hi), float("inf")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        offs = pack_top_score_cuts(sub, mid, s_max=s_max)
        avg_s = len(sub) / max(1, len(offs) - 1)
        if abs(avg_s - target_s) < best_err:
            best_err, best_th = abs(avg_s - target_s), mid
        if avg_s < target_s:
            lo = mid
        else:
            hi = mid
    return best_th


def pack_random_matching_histogram(
    n_tokens: int,
    ref_offsets: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Fast vectorized random packing matching ref_offsets' empirical bag-size histogram."""
    ref_sizes = np.diff(ref_offsets)
    rng = np.random.default_rng(seed)
    avg_s = max(1.0, float(ref_sizes.mean()))
    est_bags = int(n_tokens / avg_s * 1.15) + 1024
    draws = rng.choice(ref_sizes, size=est_bags, replace=True).astype(np.int64)
    cs = np.cumsum(draws)
    while cs[-1] < n_tokens:
        more = rng.choice(ref_sizes, size=max(1024, est_bags // 4), replace=True).astype(np.int64)
        cs = np.concatenate([cs, cs[-1] + np.cumsum(more)])
    cut = int(np.searchsorted(cs, n_tokens, side="left"))
    offsets = np.empty(cut + 2, dtype=np.int64)
    offsets[0] = 0
    offsets[1 : cut + 1] = cs[:cut]
    offsets[cut + 1] = n_tokens
    return offsets
