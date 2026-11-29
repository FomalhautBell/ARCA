# A1 position and strand ablation

Existing 30%-position-dropout checkpoint, step 200,000; identical 100 random controls in both inference modes.

Ordered macro AUROC: **0.791**; unordered: **0.662**; paired difference: **0.129**.

| Module | Ordered | Unordered | Difference |
| --- | ---: | ---: | ---: |
| baseplate_wedge | 1.000 | 1.000 | +0.000 |
| dna_packaging | 0.990 | 1.000 | -0.010 |
| full_replisome | 0.990 | 0.570 | +0.420 |
| head_packaging | 0.970 | 0.970 | +0.000 |
| long_tail_fiber | 0.980 | 0.600 | +0.380 |
| long_tail_fiber_chaperones | 0.670 | 0.060 | +0.610 |
| packaging_motor | 1.000 | 1.000 | +0.000 |
| polymerase_holoenzyme | 1.000 | 0.390 | +0.610 |
| primosome | 0.990 | 0.030 | +0.960 |
| red | 0.320 | 0.530 | -0.210 |
| red_gam | 0.370 | 0.500 | -0.130 |
| replication_initiation | 0.530 | 1.000 | -0.470 |
| replisome | 0.470 | 0.950 | -0.480 |

The separate 0%-position-dropout training comparison is prepared in `train_ordered0.sh` and requires a newly trained checkpoint. The same reference genomes were in pretraining.
