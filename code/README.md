# ORF context model: smoke-stage implementation

Remote working directory: `/data/tangchuqi/261015ORFRoPE`. Source data under
`/data/tangchuqi/2604MICRO` and `/data/tangchuqi/All_Phages` is read only.

## Implemented

- `prepare_bank.py`: joins four family target manifests to the PCA-128 Zarrs by
  `target_index`, validates shape/labels, writes a frozen per-dimension scaler.
- `scan_phage_singletons.py`: scans all phage FASTA, gene, and protein files into
  a resumable singleton manifest and an ANI genome list. It retains unassigned
  protein ORFs of at least 5 aa and clips sequences after 4,096 aa.
- `embed_singletons_gpu.py`: applies ESM-C 600M, the frozen PCA-128 transform,
  and the same bank scaler on GPU. It writes a resumable Zarr matrix and
  `progress.json` with completed/total ORFs, fraction, rate, and ETA.
- `index_singletons.py`: builds a SQLite gene-to-row index for direct lookup
  from the singleton Zarr matrix.
- `prepare_examples.py`: builds ordered contig tensors from `*_genes.tsv`,
  separating known, orphan and singleton tokens and requiring singleton vectors.
- `model.py`: pre-LN bidirectional RoPE encoder, gap bias, optional order/strand
  removal, and temperature-scaled retrieval head.
- `training.py`: mixed ratio/k-set masks, structured subsets, reversal,
  sampled InfoNCE with logQ and near-family negatives.
- `score.py`: full-bank-normalized subset probabilities and exact k-set
  statistics for k <= 8, in both ordered and unordered modes.
- `cluster_ani_full.py`: skani sparse triangle and ANI/AF connected components
  for the complete phage list, with an atomic reusable edge table.
- `train_run.py`: ANI-balanced training with per-step loss, validation loss,
  resumable model and optimizer checkpoints, and PID/command history.
- `bulk_prepare_examples.py`: cached, parallel conversion of genome gene tables
  into the ordered ORF tensors used by training.

## Staged preparation

Use `/data/tangchuqi/miniconda3/envs/ESMENV/bin/python`. `smoke.py` is a tiny
CPU forward/backward test and cannot launch the 12-layer training job.

1. Build the complete bank: `prepare_bank.py --out ../bank`.
2. Scan `All_Phages` with `scan_phage_singletons.py`, then run
   `embed_singletons_gpu.py` on the resulting manifest. Run
   `index_singletons.py` with its `singleton_manifest.tsv` and the embedding
   output directory. `prepare_examples.py --singletons` accepts that directory.
3. Run `cluster_ani_full.py` on `phage_genomes.txt` (95% ANI and at least 50%
   alignment fraction on both genomes). Set aside genus/family held-out
   validation genomes before training.
4. Prepare per-contig examples with `prepare_examples.py`; build PCA nearest
   neighbors with `prepare_hard_neighbors.py` and a project-local `faiss-cpu`.
5. Create a manifest with columns `path,ani_cluster,split`. `train_run.py`
   rejects an ANI cluster spread across splits.

## Current training stage

The initial run uses one representative from each of 5,000 ANI clusters, a
cluster-disjoint validation split, and size-weighted random negatives. It logs
every step in `training/main/loss.jsonl`, periodic status in
`training/main/progress.json`, and process history in `training/main/runs.jsonl`
and `process.json`. Checkpoints are in `training/main/latest.pt`. The full
genome example set is prepared separately in `datasets/full`. The continuation
uses `--upgrade-manifest` and switches to that full set after a checkpoint once
its final manifest reports all genomes converted with zero errors; the switch
is recorded in `runs.jsonl` and the main log.
An independent `archive_milestones.py` watcher keeps verified snapshots at
steps 50,000, 70,000, ..., 190,000 under `training/main/archives/`, while
`latest.pt` remains the rolling resume checkpoint. Its event history is in
`training/main/archives/archive_events.jsonl` and its console log is in
`logs/archive_milestones.log`.

## Known gaps for the later full study

The old PCA family arrays are medoids rather than true centroids. Family
dispersion and member-level PCA vectors are unavailable, so the dispersion
scalar is zero and member-vector augmentation is not implemented yet. The
training driver still lacks the order-consistency regularizer, genus/family
split construction, and a full candidate-search/FDR pipeline. The initial
training phase has a cosine learning-rate schedule and ANI-disjoint validation
loss. Hard-neighbor negatives require the complete neighbor table and are not
used in the initial phase. Do not treat the initial run as final study evidence.

## Smoke evidence (2026-10-15, server local time)

- 16 real family PCA-128 vectors loaded with the expected four-tier alignment.
- Tiny CPU encoder: one backward/update step and k=3 ordered/unordered full-bank
  subset scoring completed with finite outputs (`smoke.py`, 88,897 parameters).
- One truly unlabelled phage ORF, `MGV-GENOME-0060036_1`, was embedded by
  ESM-C on CPU into a finite `(1,128)` singleton cache.
- skani 0.4.0 clustered identical lambda FASTA copies together (2 to 1),
  and left T4, T7, lambda in three separate clusters (3 to 3).
- A 16-family near-neighbor table was built (`16 x 4`).
- The GPU batched smoke embedded 100 real singleton ORFs into a finite
  `(100, 128)` array. A 4,946-aa ORF also embedded successfully.
- skani 1,000-genome sparse triangle yielded 3,117 candidate edges and 538
  connected components after 95% ANI / 50% bidirectional AF filtering.

These are function and alignment smokes. They do not validate full-scale
runtime, biological ranking, or model quality.
