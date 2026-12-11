"""Modernized Dense Transformer (RoPE + QK-Norm + SwiGLU + Pre-RMSNorm) with vectorized TST support."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 2048  # SwiGLU hidden dim (~8/3 * d_model)
    max_seq_len: int = 1024
    max_rope_len: int = 16384  # supports true raw-token positions up to 16x seq_len
    rope_theta: float = 10000.0
    tie_embeddings: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    # x: [B, H, T, D]
    if pos_ids is None:
        T = x.size(2)
        c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    else:
        # pos_ids: [B, T] -> [B, 1, T, D/2]
        c = cos[pos_ids].unsqueeze(1).to(x.dtype)
        s = sin[pos_ids].unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin, pos_ids=pos_ids)
        k = apply_rope(self.k_norm(k), cos, sin, pos_ids=pos_ids)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.res_scale * self.attn(self.norm1(x), cos, sin, pos_ids=pos_ids)
        x = x + self.res_scale * self.mlp(self.norm2(x))
        return x


class TSTTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        rope_len = max(cfg.max_seq_len, cfg.max_rope_len)
        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, rope_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_hidden(self, x: torch.Tensor, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, pos_ids=pos_ids)
        return self.final_norm(x)

    def forward_ntp(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Standard s=1 next-token prediction cross-entropy loss."""
        x = self.tok_emb(input_ids[:, :-1])
        h = self.forward_hidden(x)
        logits = self.lm_head(h)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))

    def forward_tst(
        self,
        bag_tokens: torch.Tensor,
        bag_mask: torch.Tensor,
        pool_norm: str = "mean",
        mce_weighting: str = "bag",
    ) -> torch.Tensor:
        """Vectorized Token-Superposition forward pass + Multi-Hot Cross-Entropy (MCE) loss.

        Args:
            bag_tokens: [B, L, s_max] int64 token IDs (padded with 0).
            bag_mask:   [B, L, s_max] bool mask (True = valid token).
            pool_norm:  'mean' (1/s_i) or 'sqrt' (1/sqrt(s_i) variance-preserving).
            mce_weighting: 'bag' (Nous MCE: equal weight per bag) or 'token' (equal weight per token).
        """
        in_tokens = bag_tokens[:, :-1, :]
        in_mask = bag_mask[:, :-1, :]
        tgt_tokens = bag_tokens[:, 1:, :]
        tgt_mask = bag_mask[:, 1:, :]

        emb = self.tok_emb(in_tokens) * in_mask.unsqueeze(-1)
        lens = in_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(emb.dtype)
        denom = lens.sqrt() if pool_norm == "sqrt" else lens
        x = emb.sum(dim=2) / denom

        h = self.forward_hidden(x)
        logits = self.lm_head(h)  # [B, L-1, V]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        nll = -log_probs.gather(dim=-1, index=tgt_tokens) * tgt_mask.float()

        if mce_weighting == "token":
            return nll.sum() / tgt_mask.float().sum().clamp(min=1.0)
        # Default 'bag': exact Nous Multi-Hot Cross-Entropy
        tgt_lens = tgt_mask.float().sum(dim=-1).clamp(min=1.0)
        return (nll.sum(dim=-1) / tgt_lens).mean()

    def forward_tst_fixed_horizon(
        self,
        in_tokens: torch.Tensor,
        in_mask: torch.Tensor,
        tgt_tokens: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        in_weights: torch.Tensor | None = None,
        pool_norm: str = "sqrt",
        power_alpha: float = 1.25,
    ) -> torch.Tensor:
        """TST with true-token-position RoPE + fixed-horizon power-law MCE + optional per-token weights.

        When `in_weights` is provided ([B, L, s_max] non-negative weights, e.g. surprisal^beta):
            x_i = (sum_t w_t * e_t) / sqrt(sum_t w_t^2)
        which preserves exact unit-variance input norm ||x_i|| = R for every bag and reduces
        identically to `pool_norm='sqrt'` when w_t = 1.
        """
        emb = self.tok_emb(in_tokens)
        if in_weights is not None:
            w = in_weights.float() * in_mask.float()
            denom = w.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            w_norm = (w / denom).to(emb.dtype)
            x = (emb * w_norm.unsqueeze(-1)).sum(dim=2)
        else:
            emb = emb * in_mask.unsqueeze(-1)
            lens = in_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(emb.dtype)
            denom = lens.sqrt() if pool_norm == "sqrt" else lens
            x = emb.sum(dim=2) / denom

        h = self.forward_hidden(x, pos_ids=pos_ids)
        logits = self.lm_head(h)  # [B, L, V]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        nll = -log_probs.gather(dim=-1, index=tgt_tokens)  # [B, L, K]

        K = tgt_tokens.size(-1)
        if power_alpha > 0.0:
            w = torch.arange(1, K + 1, device=logits.device, dtype=torch.float32).pow(-power_alpha)
            w = w / w.sum()
            return (nll * w).sum(dim=-1).mean()
        return nll.mean()
