"""Bidirectional ORF context encoder and normalized family retrieval head."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    input_dim: int = 128
    width: int = 768
    heads: int = 12
    layers: int = 12
    ff_width: int = 3072
    dropout: float = 0.1
    max_tokens: int = 1024


def rotary(q: Tensor, k: Tensor, ordered: bool) -> tuple[Tensor, Tensor]:
    if not ordered:
        return q, k
    half = q.shape[-1] // 2
    positions = torch.arange(q.shape[-2], device=q.device, dtype=torch.float32)
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=q.device) / half)
    phase = positions[:, None] * freq[None, :]
    cos, sin = phase.cos()[None, None], phase.sin()[None, None]

    def turn(x: Tensor) -> Tensor:
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    return turn(q), turn(k)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.width // cfg.heads
        if self.head_dim % 2:
            raise ValueError("head dimension must be even for RoPE")
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.dropout = cfg.dropout
        self.gap_bias = nn.Embedding(32, cfg.heads)
        nn.init.zeros_(self.gap_bias.weight)

    def forward(self, x: Tensor, valid: Tensor, gaps: Tensor, ordered: bool) -> Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = [a.transpose(1, 2) for a in (q, k, v)]
        q, k = rotary(q, k, ordered)
        bias = torch.zeros(batch, self.heads, length, length, device=x.device, dtype=q.dtype)
        if ordered:
            # Cumulative genomic coordinate from clipped inter-ORF bp gaps.
            coord = torch.cumsum(gaps.float().clamp(-4096, 4096), dim=1)
            bp = (coord[:, :, None] - coord[:, None, :]).abs()
            bucket = torch.floor(torch.log2(bp + 1)).long().clamp(max=31)
            bias = self.gap_bias(bucket).permute(0, 3, 1, 2).to(q.dtype)
        bias = bias.masked_fill(~valid[:, None, None, :], torch.finfo(q.dtype).min)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(batch, length, width)
        return self.out(y) * valid.unsqueeze(-1)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.ff = nn.Sequential(nn.Linear(cfg.width, cfg.ff_width), nn.GELU(),
                                nn.Dropout(cfg.dropout), nn.Linear(cfg.ff_width, cfg.width))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, valid: Tensor, gaps: Tensor, ordered: bool) -> Tensor:
        x = x + self.drop(self.attn(self.norm1(x), valid, gaps, ordered))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x * valid.unsqueeze(-1)


class ORFContextModel(nn.Module):
    """Inputs are standardized PCA vectors; masked features are hidden entirely."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vector_proj = nn.Sequential(nn.Linear(cfg.input_dim, cfg.width), nn.GELU(),
                                         nn.Linear(cfg.width, cfg.width))
        self.kind = nn.Embedding(4, cfg.width)  # pad, known, orphan, singleton
        self.strand = nn.Embedding(3, cfg.width)  # unknown, plus, minus
        self.numeric = nn.Linear(4, cfg.width)  # log size, dispersion, log length, contig edge
        self.mask_token = nn.Parameter(torch.zeros(cfg.width))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.input_dim)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.07)))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, vectors: Tensor, kinds: Tensor, strand: Tensor, numeric: Tensor,
                gaps: Tensor, valid: Tensor, hidden: Tensor, ordered: bool = True) -> Tensor:
        if vectors.shape[1] > self.cfg.max_tokens:
            raise ValueError("sequence exceeds max_tokens; use overlapping windows")
        x = self.vector_proj(vectors) + self.kind(kinds) + self.numeric(numeric)
        if ordered:
            x = x + self.strand(strand)
        x = torch.where(hidden.unsqueeze(-1), self.mask_token, x)
        x = x * valid.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, valid, gaps, ordered)
        return F.normalize(self.head(self.norm(x)), dim=-1)

    def logits(self, queries: Tensor, bank: Tensor, log_q: Tensor | None = None) -> Tensor:
        scores = F.normalize(queries, dim=-1) @ F.normalize(bank, dim=-1).T
        scores = scores / self.log_temperature.exp().clamp(0.02, 1.0)
        if log_q is not None:
            scores = scores - log_q
        return scores
