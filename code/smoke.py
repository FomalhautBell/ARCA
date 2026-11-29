"""One CPU optimizer step and exact full-bank score, with no training launch."""
import json
import random

import torch
import torch.nn.functional as F

from model import ModelConfig, ORFContextModel
from training import retrieval_loss, sample_mask
from score import score_both


def main():
    torch.manual_seed(7)
    rng = random.Random(7)
    cfg = ModelConfig(width=64, heads=4, layers=2, ff_width=128, dropout=0,
                      max_tokens=32)
    model = ORFContextModel(cfg)
    bank = F.normalize(torch.randn(96, 128), dim=-1)
    family = torch.randint(0, 96, (2, 16))
    vectors = bank[family].clone()
    batch = {'vectors': vectors, 'kinds': torch.ones(2, 16, dtype=torch.long),
             'strand': torch.randint(1, 3, (2, 16)),
             'numeric': torch.zeros(2, 16, 4),
             'gaps': torch.full((2, 16), 100.0),
             'valid': torch.ones(2, 16, dtype=torch.bool), 'family': family}
    hidden = sample_mask(family, batch['valid'], rng)
    log_q = torch.zeros(96)
    loss, info = retrieval_loss(model, batch, bank, log_q, hidden, rng,
                                random_negatives=32, ordered=True)
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-1e-4)
    with torch.no_grad():
        for ordered in (True, False):
            query = model(batch['vectors'], batch['kinds'], batch['strand'],
                          batch['numeric'], batch['gaps'], batch['valid'], hidden, ordered)
            lp = model.logits(query[hidden], bank).log_softmax(-1)
            assert lp.shape == (int(hidden.sum()), len(bank)) and torch.isfinite(lp).all()
    scored = score_both(model, batch={k: v[:1] for k, v in batch.items()},
                        bank=bank, log_q=log_q, positions=[1, 3, 5])
    assert scored['pos']['k'] == 3 and scored['nopos']['k'] == 3
    print(json.dumps({'ok': True, 'loss': float(loss.detach()), **info,
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'tc_pos': scored['pos']['total_correlation']}))


if __name__ == '__main__':
    main()
