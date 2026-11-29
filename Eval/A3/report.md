# A3 scoring ablation

Existing main checkpoint, ordered inference; identical 100 random same-genome same-k controls.

| Metric | Modules done | Macro AUROC | k ≥ 3 AUROC |
| --- | ---: | ---: | ---: |
| pairwise_mean | 13 | 0.870 | 0.847 |
| total_correlation_per_link | 13 | 0.852 | 0.826 |

| Module | k | Pairwise | TC/link | TC − pairwise |
| --- | ---: | ---: | ---: | ---: |
| dna_packaging | 3 | 0.250 | 0.110 | -0.140 |
| red | 2 | 0.990 | 0.990 | +0.000 |
| red_gam | 3 | 1.000 | 1.000 | +0.000 |
| replication_initiation | 2 | 1.000 | 1.000 | +0.000 |
| replisome | 3 | 0.920 | 0.850 | -0.070 |
| head_packaging | 5 | 0.910 | 0.990 | +0.080 |
| polymerase_holoenzyme | 4 | 1.000 | 1.000 | +0.000 |
| primosome | 3 | 0.780 | 0.170 | -0.610 |
| full_replisome | 8 | 1.000 | 1.000 | +0.000 |
| packaging_motor | 3 | 0.990 | 0.990 | +0.000 |
| baseplate_wedge | 5 | 0.490 | 0.980 | +0.490 |
| long_tail_fiber | 4 | 0.990 | 1.000 | +0.010 |
| long_tail_fiber_chaperones | 6 | 0.990 | 1.000 | +0.010 |

Regenerate this report with `write_reports.py` after the full subset evaluation finishes. Scores for incomplete modules are not included in the aggregate. These genomes were in pretraining; the modules overlap and the controls are random within genome.
