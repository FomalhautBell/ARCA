# ORF context evaluations

`B1` is the known-module benchmark from `AUROC.md`. Each confirmed module is scored
against 100 seeded random ORF sets from the same genome with the same set size.
The readout is the mean log probability of the member families when all members
are masked. `sampled_sets.json` records every control. Macro AUROC averages the
one-positive-versus-100-controls AUC across modules. No distance, family-frequency,
strand or orphan matching is performed.

`A1` compares ordered and unordered inference for the same checkpoint and provides
a 0%-position-dropout training script to compare with the existing 30% model.
`A2` provides a k=1/2-only training script to compare with the existing mixed-k
model on the same benchmark. The two new models must be trained from scratch with
the original 50-step, 5,000-genome, then full-data schedule before final A1/A2
comparisons are interpretable. Training scripts retain loss and progress records.
`A3` compares mean directed pair dependence with total correlation per link.

`B1/module_audit.json` records the independent gene-table check. Lambda accession
is `NC_001416.1`; `NC_000866.4` is T4. Modules missing an independently represented
training ORF are skipped. All three genomes occurred in pretraining, so this is
an exploratory benchmark with training-set leakage.
