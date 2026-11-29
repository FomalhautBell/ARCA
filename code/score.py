"""Exact subset table and k-set dependence statistics (k <= 8)."""
from __future__ import annotations

import itertools
import math
import random

import torch
from torch import Tensor


def subset_logprobs(model, batch: dict[str, Tensor], bank: Tensor, log_q: Tensor,
                    positions: list[int], ordered: bool) -> dict[tuple[int, int], float]:
    """Return v_j(T), where j and other selected members T are hidden."""
    if len(positions) < 2 or len(positions) > 8:
        raise ValueError('set size must be 2..8')
    if batch['vectors'].shape[0] != 1:
        raise ValueError('scoring expects one genome/window')
    targets = batch['family'][0, positions].long()
    if (targets < 0).any():
        raise ValueError('scoring members must have family labels in the candidate bank')
    table = {}
    model.eval()
    with torch.inference_mode():
        for mask in range(1, 1 << len(positions)):
            hidden = torch.zeros_like(batch['valid'])
            active = [j for j in range(len(positions)) if mask & (1 << j)]
            hidden[0, [positions[j] for j in active]] = True
            q = model(batch['vectors'], batch['kinds'], batch['strand'], batch['numeric'],
                      batch['gaps'], batch['valid'], hidden, ordered)
            q = q[0, [positions[j] for j in active]]
            scores = model.logits(q, bank, log_q).log_softmax(dim=-1)
            for row, j in enumerate(active):
                table[j, mask ^ (1 << j)] = float(scores[row, targets[j]])
    return table


def statistics(table: dict[tuple[int, int], float], k: int, seed: int = 7,
               sampled_orders: int = 64) -> dict:
    """All terms are differences of probabilities normalized over one bank."""
    full = (1 << k) - 1

    def removed(j: int, other_mask: int) -> float:
        return table[j, 0] - table[j, other_mask]

    def tc(mask: int) -> float:
        members = [j for j in range(k) if mask & (1 << j)]
        if len(members) < 2:
            return 0.0
        if len(members) <= 6:
            orders = itertools.permutations(members)
        else:
            rng = random.Random(seed + mask)
            orders = [rng.sample(members, len(members)) for _ in range(sampled_orders)]
        values = []
        for order in orders:
            remaining = mask
            total = 0.0
            for j in order:
                other = remaining ^ (1 << j)
                total += table[j, other] - table[j, mask ^ (1 << j)]
                remaining = other
            values.append(total)
        return sum(values) / len(values)

    costs = [removed(j, full ^ (1 << j)) for j in range(k)]
    total_corr = tc(full)
    necessity = min(total_corr - tc(full ^ (1 << j)) for j in range(k))
    residuals = {}
    for j in range(k):
        others = full ^ (1 << j)
        residuals[str(j)] = removed(j, others) - sum(
            removed(j, 1 << i) for i in range(k) if i != j)
    return {'k': k, 'cohesion_mean': sum(costs) / k,
            'cohesion_min': min(costs), 'total_correlation': total_corr,
            'total_correlation_per_link': total_corr / (k - 1),
            'necessity_min': necessity, 'member_removal_costs': costs,
            'additive_residuals': residuals,
            'pair_dependencies': {f'{i}->{j}': removed(j, 1 << i)
                                  for i in range(k) for j in range(k) if i != j},
            'order_samples': math.factorial(k) if k <= 6 else sampled_orders}


def score_both(model, batch: dict[str, Tensor], bank: Tensor, log_q: Tensor,
               positions: list[int]) -> dict:
    output = {}
    for ordered, name in ((True, 'pos'), (False, 'nopos')):
        output[name] = statistics(subset_logprobs(model, batch, bank, log_q,
                                                 positions, ordered), len(positions))
    output['position_contribution_tc'] = (output['pos']['total_correlation'] -
                                          output['nopos']['total_correlation'])
    return output
