"""Cache per-ORF ESM-C embeddings for labels absent from the family bank.

Run this before preparing examples. A small CPU invocation is suitable for smoke;
full preprocessing should wait for GPU capacity and use batched inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
ROOT = Path('/data/tangchuqi/2604MICRO')
os.environ.setdefault('HF_HOME', str(ROOT / 'ESM-C' / '.hf_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein

from prepare_examples import load_labels
AA_RE = re.compile('[^ACDEFGHIKLMNPQRSTVWYBXZJUO]')


def read_faa(path: Path) -> dict[str, str]:
    result, name, chunks = {}, None, []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('>'):
                if name is not None:
                    result[name] = AA_RE.sub('X', ''.join(chunks).upper().replace('*', '')) or 'X'
                name, chunks = line[1:].split()[0], []
            elif line:
                chunks.append(line)
        if name is not None:
            result[name] = AA_RE.sub('X', ''.join(chunks).upper().replace('*', '')) or 'X'
    return result


def run(genes_tsv: Path, faa: Path, bank: Path, out: Path, device: str,
        limit: int = 0, blank_only: bool = False, model=None,
        labels: dict[str, int] | None = None, batch_tokens: int = 8192) -> dict:
    labels = labels if labels is not None else load_labels(bank)
    with genes_tsv.open(newline='') as fh:
        missing = [r['gene'] for r in csv.DictReader(fh, delimiter='\t')
                   if (not r.get('phrog', '').strip() if blank_only else
                       r.get('phrog', '').strip() not in labels)]
    if limit:
        missing = missing[:limit]
    seqs = read_faa(faa)
    absent = [g for g in missing if g not in seqs]
    if absent:
        raise ValueError(f'{len(absent)} missing protein sequences, first={absent[0]}')
    pca = np.load(ROOT / 'ESMPCA' / 'family_medoid_pca128_v1' / 'medoid_esmc_pca128.npz')
    scaler = np.load(bank / 'scaler.npz')
    vectors = np.zeros((len(missing), 128), dtype=np.float32)
    if missing:
        if model is None:
            model = ESMC.from_pretrained('esmc_600m', device=torch.device(device))
        model.eval()
        tokens = [model.encode(ESMProtein(sequence=seqs[gene][:4096])).sequence for gene in missing]
        order = sorted(range(len(tokens)), key=lambda i: int(tokens[i].numel()))
        batches, current, count = [], [], 0
        for i in order:
            need = int(tokens[i].numel())
            if current and count + need > batch_tokens:
                batches.append(current)
                current, count = [], 0
            current.append(i)
            count += need
        if current:
            batches.append(current)
        with torch.inference_mode():
            for indices in batches:
                lens = [int(tokens[i].numel()) for i in indices]
                padded = torch.full((len(indices), max(lens)), 1, dtype=torch.long, device=device)
                for j, i in enumerate(indices):
                    padded[j, :lens[j]] = tokens[i].to(device)
                output = model.forward(sequence_tokens=padded).embeddings.float()
                for j, i in enumerate(indices):
                    raw = (output[j, 1:lens[j]-1].mean(0).cpu().numpy() if lens[j] > 2 else
                           output[j, :lens[j]].mean(0).cpu().numpy())
                    pca_vec = (raw - pca['mean']) @ pca['components'].T
                    vectors[i] = (pca_vec - scaler['mean']) / scaler['std']
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, genes=np.asarray(missing), vectors=vectors)
    result = {'genes': len(missing), 'out': str(out), 'device': device}
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--genes-tsv', type=Path)
    p.add_argument('--faa', type=Path)
    p.add_argument('--genome-list', type=Path, help='TSV: genes_tsv, faa; one model load for many genomes')
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--blank-only', action='store_true', help='smoke a true unlabelled ORF with a partial bank')
    p.add_argument('--batch-tokens', type=int, default=8192)
    a = p.parse_args()
    if a.genome_list:
        labels = load_labels(a.bank)
        model = ESMC.from_pretrained('esmc_600m', device=torch.device(a.device))
        with a.genome_list.open(newline='') as fh:
            for row in csv.DictReader(fh, delimiter='\t'):
                genes_tsv, faa = Path(row['genes_tsv']), Path(row['faa'])
                out = a.out / f'{genes_tsv.stem.removesuffix("_genes")}.npz'
                if out.exists():
                    continue
                run(genes_tsv, faa, a.bank, out, a.device, a.limit, a.blank_only,
                    model, labels, a.batch_tokens)
    else:
        if a.genes_tsv is None or a.faa is None:
            p.error('give --genes-tsv and --faa, or --genome-list')
        run(a.genes_tsv, a.faa, a.bank, a.out, a.device, a.limit, a.blank_only,
            batch_tokens=a.batch_tokens)
