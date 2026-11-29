"""Write compact, reproducible markdown summaries from saved score rows."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def mean(values):
    return sum(values) / len(values) if values else None


def num(value):
    return 'pending' if value is None else f'{value:.3f}'


def write_b1():
    output = HERE / 'B1'
    data = rows(output / 'main_200k/scores.jsonl')
    audit = json.loads((output / 'module_audit.json').read_text())
    text = ['# B1 known-module benchmark', '',
            'Checkpoint: main step 200,000. Each complete module is compared with 100 '
            'random same-genome ORF sets of the same k, using seed 261018. The score is '
            'mean log probability of member families under a joint mask.', '',
            f"Eligible: {sum(x['status'] == 'eligible' for x in audit)}; skipped: "
            f"{sum(x['status'] == 'skip' for x in audit)}. "
            f"Macro AUROC: **{num(mean([x['auc'] for x in data]))}**; "
            f"k ≥ 3: **{num(mean([x['auc'] for x in data if x['k'] >= 3]))}**.", '',
            '| Phage | Module | k | AUROC |', '| --- | --- | ---: | ---: |']
    for x in data:
        text.append(f"| {x['phage']} | {x['module']} | {x['k']} | {x['auc']:.3f} |")
    text.extend(['', 'By phage: ' + '; '.join(
        f'{phage} {num(mean([x["auc"] for x in data if x["phage"] == phage]))} '
        f'(n={sum(x["phage"] == phage for x in data)})'
        for phage in ('lambda', 'T7', 'T4')) + '.', ''])
    text.extend(['', '## Skipped', ''])
    for x in audit:
        if x['status'] == 'skip':
            text.append(f"- {x['phage']} {x['name']}: {', '.join(x['missing'])}.")
    text.extend(['', '## Interpretation', '',
                 'These reference genomes occurred in model pretraining. This is an '
                 'exploratory within-training-set check and may be optimistic. Several '
                 'modules overlap, so their AUROCs are not independent. Random controls '
                 'were matched only by genome and k; distance, strand and family-frequency '
                 'effects remain potential confounders. The complete control sets and '
                 'scores are saved in `main_200k/`.', ''])
    (output / 'report.md').write_text('\n'.join(text))


def write_a1():
    output = HERE / 'A1'
    data = rows(output / 'main_30pct/scores.jsonl')
    by_mode = {mode: {x['module']: x for x in data if x['mode'] == mode}
               for mode in ('ordered', 'unordered')}
    common = sorted(set(by_mode['ordered']) & set(by_mode['unordered']))
    text = ['# A1 position and strand ablation', '',
            'Existing 30%-position-dropout checkpoint, step 200,000; identical '
            '100 random controls in both inference modes.', '',
            f"Ordered macro AUROC: **{num(mean([by_mode['ordered'][m]['auc'] for m in common]))}**; "
            f"unordered: **{num(mean([by_mode['unordered'][m]['auc'] for m in common]))}**; "
            f"paired difference: **{num(mean([by_mode['ordered'][m]['auc'] - by_mode['unordered'][m]['auc'] for m in common]))}**.", '',
            '| Module | Ordered | Unordered | Difference |',
            '| --- | ---: | ---: | ---: |']
    for m in common:
        a, b = by_mode['ordered'][m]['auc'], by_mode['unordered'][m]['auc']
        text.append(f'| {m} | {a:.3f} | {b:.3f} | {a-b:+.3f} |')
    text.extend(['', 'The separate 0%-position-dropout training comparison is prepared '
                 'in `train_ordered0.sh` and requires a newly trained checkpoint. '
                 'The same reference genomes were in pretraining.', ''])
    (output / 'report.md').write_text('\n'.join(text))


def write_a2():
    output = HERE / 'A2'
    data = rows(output / 'main_mixed/scores.jsonl')
    text = ['# A2 set-size training ablation', '',
            f"Mixed-k main checkpoint benchmark macro AUROC: **{num(mean([x['auc'] for x in data]))}**.", '',
            'The k=1/2-only training script is `train_k12.sh`; the controlled comparison '
            'needs its step-200,000 checkpoint. Both scripts retain `loss.jsonl`, '
            '`progress.json` and checkpoints.', '']
    (output / 'report.md').write_text('\n'.join(text))


def write_a3():
    output = HERE / 'A3'
    data = rows(output / 'main_200k/scores.jsonl')
    names = ('pairwise_mean', 'total_correlation_per_link')
    text = ['# A3 scoring ablation', '',
            'Existing main checkpoint, ordered inference; identical 100 random '
            'same-genome same-k controls.', '',
            '| Metric | Modules done | Macro AUROC | k ≥ 3 AUROC |',
            '| --- | ---: | ---: | ---: |']
    for name in names:
        found = [x for x in data if x['metric'] == name]
        text.append(f'| {name} | {len(found)} | {num(mean([x["auc"] for x in found]))} '
                    f'| {num(mean([x["auc"] for x in found if x["k"] >= 3]))} |')
    paired = {}
    for item in data:
        paired.setdefault(item['module'], {'k': item['k']})[item['metric']] = item['auc']
    text.extend(['', '| Module | k | Pairwise | TC/link | TC − pairwise |',
                 '| --- | ---: | ---: | ---: | ---: |'])
    for module, values in paired.items():
        if all(name in values for name in names):
            pair, tc = values['pairwise_mean'], values['total_correlation_per_link']
            text.append(f'| {module} | {values["k"]} | {pair:.3f} | {tc:.3f} | {tc-pair:+.3f} |')
    text.extend(['', 'Regenerate this report with `write_reports.py` after the full '
                 'subset evaluation finishes. Scores for incomplete modules are not '
                 'included in the aggregate. These genomes were in pretraining; '
                 'the modules overlap and the controls are random within genome.', ''])
    (output / 'report.md').write_text('\n'.join(text))


if __name__ == '__main__':
    write_b1()
    write_a1()
    write_a2()
    write_a3()
