# B1 known-module benchmark

Checkpoint: main step 200,000. Each complete module is compared with 100 random same-genome ORF sets of the same k, using seed 261018. The score is mean log probability of member families under a joint mask.

Eligible: 13; skipped: 3. Macro AUROC: **0.791**; k ≥ 3: **0.857**.

| Phage | Module | k | AUROC |
| --- | --- | ---: | ---: |
| lambda | dna_packaging | 3 | 0.990 |
| lambda | red | 2 | 0.320 |
| lambda | red_gam | 3 | 0.370 |
| lambda | replication_initiation | 2 | 0.530 |
| T7 | replisome | 3 | 0.470 |
| T7 | head_packaging | 5 | 0.970 |
| T4 | polymerase_holoenzyme | 4 | 1.000 |
| T4 | primosome | 3 | 0.990 |
| T4 | full_replisome | 8 | 0.990 |
| T4 | packaging_motor | 3 | 1.000 |
| T4 | baseplate_wedge | 5 | 1.000 |
| T4 | long_tail_fiber | 4 | 0.980 |
| T4 | long_tail_fiber_chaperones | 6 | 0.670 |

By phage: lambda 0.552 (n=4); T7 0.720 (n=2); T4 0.947 (n=7).


## Skipped

- lambda head_assembly: nu3 (5132..5737 lies within the C ORF).
- lambda lysis: Rz1 (46186..46368 lies within the Rz ORF).
- lambda tail_length: G/GT frameshift product is not an independently verified training ORF.

## Interpretation

These reference genomes occurred in model pretraining. This is an exploratory within-training-set check and may be optimistic. Several modules overlap, so their AUROCs are not independent. Random controls were matched only by genome and k; distance, strand and family-frequency effects remain potential confounders. The complete control sets and scores are saved in `main_200k/`.
