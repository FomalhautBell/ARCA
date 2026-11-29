"""Mask sampler and sampled retrieval objective for ORF context pretraining."""
from __future__ import annotations

import random

import torch
from torch import Tensor
import torch.nn.functional as F


def sample_mask(family: Tensor, valid: Tensor, rng: random.Random) -> Tensor:
    """Half ratio masks, half k=1..8 masks with structured positions."""
    result = torch.zeros_like(valid)
    for b in range(valid.shape[0]):
        positions = valid[b].nonzero(as_tuple=True)[0].tolist()
        if not positions:
            continue
        if rng.random() < 0.5:
            k = max(1, round(len(positions) * rng.random()))
        else:
            u = rng.random()
            k = rng.randint(1, 3) if u < 0.6 else rng.randint(4, 5) if u < 0.85 else rng.randint(6, 8)
            k = min(k, len(positions))
        shape = rng.random()
        if shape < 0.55:
            chosen = rng.sample(positions, k)
        elif shape < 0.75:
            start = rng.randrange(len(positions) - k + 1)
            chosen = positions[start:start+k]
        elif shape < 0.85:
            anchor = rng.choice(positions)
            f = int(family[b, anchor])
            same = [p for p in positions if f >= 0 and int(family[b, p]) == f]
            chosen = same[:k] if same else [anchor]
            chosen += rng.sample([p for p in positions if p not in chosen], k - len(chosen))
        else:
            near = rng.choice(positions)
            chosen = sorted(positions, key=lambda p: abs(p - near))[:max(1, k // 2)]
            chosen += rng.sample([p for p in positions if p not in chosen], k - len(chosen))
        result[b, chosen] = True
    return result


def reverse_batch(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    """Reverse ORF order and flip strand; preserves genomic distance magnitudes."""
    result = {key: value.clone() for key, value in batch.items()}
    for b in range(batch['valid'].shape[0]):
        n = int(batch['valid'][b].sum())
        if n == 0:
            continue
        for key, value in batch.items():
            if key == 'gaps':
                result[key][b, 0] = 0
                if n > 1:
                    result[key][b, 1:n] = value[b, 1:n].flip(0)
            elif value.ndim >= 2:
                result[key][b, :n] = value[b, :n].flip(0)
        result['strand'][b, :n] = torch.where(result['strand'][b, :n] == 1, 2,
                                              torch.where(result['strand'][b, :n] == 2, 1,
                                                          result['strand'][b, :n]))
    return result


def retrieval_loss(model, batch: dict[str, Tensor], bank: Tensor, log_q: Tensor,
                   masked: Tensor, rng: random.Random, random_negatives: int = 4096,
                   hard_neighbors: Tensor | None = None, hard_per_target: int = 256,
                   ordered: bool = True, cosine_weight: float = 0.05) -> tuple[Tensor, dict]:
    query = model(batch['vectors'], batch['kinds'], batch['strand'], batch['numeric'],
                  batch['gaps'], batch['valid'], masked, ordered)
    active = masked & batch['valid']
    targets = batch['family'][active].long()
    q = query[active]
    known = targets >= 0
    if not known.any():
        # Keep the graph connected for all-singleton smoke batches.
        loss = (q * 0).sum()
        return loss, {'masked': int(active.sum()), 'family_targets': 0}
    targets = targets[known]
    q = q[known]
    positives = targets.unique()
    # Draw from the same size-weighted Q used in the logQ correction.
    random_ids = torch.multinomial(log_q.exp(),
                                   min(random_negatives, bank.shape[0]),
                                   replacement=True)
    pools = [positives, random_ids]
    if hard_neighbors is not None:
        pools.append(hard_neighbors[targets, :hard_per_target].reshape(-1))
    candidates = torch.cat(pools).unique()
    # Searchsorted gives the exact positive column after candidate deduplication.
    columns = torch.searchsorted(candidates, targets)
    scores = model.logits(q, bank[candidates], log_q[candidates])
    per_target = F.cross_entropy(scores, columns, reduction='none')
    weights = torch.where(batch['kinds'][active][known] == 2, 0.3, 1.0)
    loss = (per_target * weights).sum() / weights.sum().clamp_min(1)
    if cosine_weight:
        cosine = 1 - F.cosine_similarity(q, bank[targets], dim=-1)
        loss = loss + cosine_weight * (cosine * weights).sum() / weights.sum().clamp_min(1)
    return loss, {'masked': int(active.sum()), 'family_targets': int(targets.numel()),
                  'candidates': int(candidates.numel())}
