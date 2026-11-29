"""Module recovery evaluation shared by A1–A3 and B1.

The primary B1 readout is mean log P(family | all module members masked).
Each module is compared with 100 seeded random, same-genome, same-k ORF sets.
No distance/frequency matching or subset-dependence score is used for B1.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
from model import ModelConfig, ORFContextModel  # noqa: E402
from score import statistics  # noqa: E402

ACCESSIONS = {'T4': 'NC_000866.4', 'T7': 'NC_001604.1', 'lambda': 'NC_001416.1'}


def load_model(checkpoint: Path, device: str):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = ModelConfig(**saved['config'])
    model = ORFContextModel(cfg)
    model.load_state_dict(saved['model'])
    return model.to(device).eval(), int(saved['step'])


def load_bank(bank_path: Path, device: str):
    bank = torch.from_numpy(np.load(bank_path / 'vectors.npy').copy()).to(device)
    sizes = torch.from_numpy(np.load(bank_path / 'sizes.npy').astype(np.float32)).to(device)
    return bank, (sizes / sizes.sum()).clamp_min(1e-12).log()


def load_genome(dataset: Path, accession: str, device: str):
    path = dataset / accession / f'{accession}.npz'
    with np.load(path, allow_pickle=False) as z:
        genes = z['genes'].astype(str).tolist()
        fields = {k: torch.from_numpy(z[k].astype(np.int64 if k in
                  ('kinds', 'strand', 'family') else np.float32, copy=True)).to(device)
                  for k in ('vectors', 'kinds', 'strand', 'numeric', 'gaps', 'family')}
    fields['valid'] = torch.ones(len(genes), dtype=torch.bool, device=device)
    return genes, fields


def one_batch(data: dict, positions: list[list[int]]):
    b, n = len(positions), len(data['family'])
    batch = {key: val.unsqueeze(0).expand(b, *val.shape) for key, val in data.items()}
    hidden = torch.zeros((b, n), dtype=torch.bool, device=data['family'].device)
    for i, pos in enumerate(positions):
        hidden[i, pos] = True
    return batch, hidden


def retrieval_scores(model, data, positions, bank, log_q, ordered, batch_size):
    result = []
    with torch.inference_mode():
        for lo in range(0, len(positions), batch_size):
            chunk = positions[lo:lo + batch_size]
            batch, hidden = one_batch(data, chunk)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                enabled=data['family'].device.type == 'cuda'):
                q = model(batch['vectors'], batch['kinds'], batch['strand'],
                          batch['numeric'], batch['gaps'], batch['valid'],
                          hidden, ordered)
                q = q[hidden]
                targets = batch['family'][hidden].long()
                logits = model.logits(q, bank, log_q).float()
                value = logits.gather(1, targets[:, None]).squeeze(1) - logits.logsumexp(1)
            result.extend(value.reshape(len(chunk), -1).mean(1).cpu().tolist())
    return result


def dependence_scores(model, data, positions, bank, log_q, ordered, seed,
                      batch_size=4):
    table = {}
    masks = list(range(1, 1 << len(positions)))
    with torch.inference_mode():
        for lo in range(0, len(masks), batch_size):
            chunk = masks[lo:lo + batch_size]
            active = [[j for j in range(len(positions)) if mask & (1 << j)]
                      for mask in chunk]
            hidden_positions = [[positions[j] for j in js] for js in active]
            batch, hidden = one_batch(data, hidden_positions)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                enabled=data['family'].device.type == 'cuda'):
                q = model(batch['vectors'], batch['kinds'], batch['strand'],
                          batch['numeric'], batch['gaps'], batch['valid'],
                          hidden, ordered)
                logits = model.logits(q[hidden], bank, log_q).float()
                targets = batch['family'][hidden].long()
                values = (logits.gather(1, targets[:, None]).squeeze(1) -
                          logits.logsumexp(1)).cpu().tolist()
            offset = 0
            for mask, js in zip(chunk, active):
                for j, v in zip(js, values[offset:offset + len(js)]):
                    table[j, mask ^ (1 << j)] = v
                offset += len(js)
    s = statistics(table, len(positions), seed=seed)
    pair = list(s['pair_dependencies'].values())
    return {'pairwise_mean': float(np.mean(pair)), 'total_correlation': s['total_correlation'],
            'total_correlation_per_link': s['total_correlation_per_link']}


def prepare_sets(audit: list[dict], genomes: dict, n_decoys: int, seed: int):
    rng = random.Random(seed)
    sets = []
    for module in audit:
        if module['status'] != 'eligible':
            continue
        genes, data = genomes[module['accession']]
        lookup = {g: i for i, g in enumerate(genes)}
        wanted = [m['gene'] for m in module['resolved']]
        if not all(g in lookup for g in wanted):
            raise ValueError(f"missing converted gene: {module['name']}")
        positive = [lookup[g] for g in wanted]
        if any(int(data['family'][i]) < 0 for i in positive):
            raise ValueError(f"family target absent: {module['name']}")
        pool = [i for i in range(len(genes)) if i not in positive and int(data['family'][i]) >= 0]
        if len(pool) < len(positive):
            raise ValueError(f"too few decoy ORFs: {module['name']}")
        decoys, seen = [], set()
        while len(decoys) < n_decoys:
            choice = tuple(sorted(rng.sample(pool, len(positive))))
            if choice not in seen:
                seen.add(choice)
                decoys.append(list(choice))
        sets.append({'phage': module['phage'], 'accession': module['accession'],
                     'module': module['name'], 'k': len(positive), 'strength': module['strength'],
                     'positive': positive, 'decoys': decoys,
                     'positive_genes': wanted,
                     'decoy_genes': [[genes[i] for i in d] for d in decoys]})
    return sets


def auc_one(positive: float, negatives: list[float]):
    return sum((positive > v) + .5 * (positive == v) for v in negatives) / len(negatives)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / 'B1/module_audit.json').read_text())
    needed = {x['accession'] for x in audit if x['status'] == 'eligible'}
    genomes = {a: load_genome(args.dataset, a, args.device) for a in needed}
    sets = prepare_sets(audit, genomes, args.decoys, args.seed)
    if args.only_modules:
        sets = [entry for entry in sets if entry['module'] in args.only_modules]
        absent = set(args.only_modules) - {entry['module'] for entry in sets}
        if absent:
            raise ValueError(f'unknown or ineligible modules: {sorted(absent)}')
    (args.out / 'sampled_sets.json').write_text(json.dumps(sets, indent=2))
    model, step = load_model(args.checkpoint, args.device)
    bank, log_q = load_bank(args.bank, args.device)
    output_path = args.out / 'scores.jsonl'
    done = {}
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            row = json.loads(line)
            done[(row['module'], row['mode'], row['metric'])] = row
    with output_path.open('a', buffering=1) as fh:
        for entry in sets:
            data = genomes[entry['accession']][1]
            positions = [entry['positive'], *entry['decoys']]
            for mode in args.modes:
                ordered = mode == 'ordered'
                if args.scorer == 'retrieval':
                    key = (entry['module'], mode, 'retrieval')
                    if key in done:
                        continue
                    scores = retrieval_scores(model, data, positions, bank, log_q,
                                              ordered, args.batch_size)
                    metrics = {'retrieval': scores}
                else:
                    metrics = {'pairwise_mean': [], 'total_correlation_per_link': []}
                    for ix, pos in enumerate(positions):
                        stat = dependence_scores(model, data, pos, bank, log_q,
                                                 ordered, args.seed + ix, args.batch_size)
                        for name in metrics:
                            metrics[name].append(stat[name])
                        if ix % 10 == 0:
                            print(json.dumps({'event': 'progress', 'module': entry['module'],
                                              'mode': mode, 'sets_done': ix + 1,
                                              'sets_total': len(positions)}), flush=True)
                for metric, values in metrics.items():
                    key = (entry['module'], mode, metric)
                    if key in done:
                        continue
                    row = {'checkpoint': str(args.checkpoint), 'step': step,
                           'module': entry['module'], 'phage': entry['phage'],
                           'k': entry['k'], 'strength': entry['strength'],
                           'mode': mode, 'metric': metric, 'positive': values[0],
                           'decoys': values[1:], 'auc': auc_one(values[0], values[1:])}
                    fh.write(json.dumps(row) + '\n')
                    print(json.dumps({'event': 'result', 'module': entry['module'],
                                      'mode': mode, 'metric': metric, 'auc': row['auc']}), flush=True)
    rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    summary = {'checkpoint': str(args.checkpoint), 'step': step, 'seed': args.seed,
               'decoys_per_module': args.decoys, 'scorer': args.scorer,
               'modules_eligible': len(sets), 'modules_skipped': len(audit) - len(sets),
               'results': {}}
    for mode in args.modes:
        for metric in ({'retrieval'} if args.scorer == 'retrieval' else
                       {'pairwise_mean', 'total_correlation_per_link'}):
            items = [r for r in rows if r['mode'] == mode and r['metric'] == metric]
            summary['results'][f'{mode}/{metric}'] = {
                'modules_done': len(items), 'macro_auc': float(np.mean([x['auc'] for x in items])) if items else None,
                'macro_auc_k_ge_3': float(np.mean([x['auc'] for x in items if x['k'] >= 3]))
                if any(x['k'] >= 3 for x in items) else None}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'event': 'summary', **summary}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True,
                   help='datasets/full/examples directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--scorer', choices=['retrieval', 'dependence'], default='retrieval')
    p.add_argument('--modes', choices=['ordered', 'unordered'], nargs='+', default=['ordered'])
    p.add_argument('--decoys', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=261018)
    p.add_argument('--only-modules', nargs='+')
    run(p.parse_args())
