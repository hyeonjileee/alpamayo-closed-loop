# Input ablation (w05, 4582 decisions, 550 inputs per candidate; 5-seed ensemble, 5 scene-grouped folds, picks within the 5 pairs x 3 k)

| inputs | realized change, margin 0 | margin 0.01 (changed) | within-decision corr | vs full |
|---|---|---|---|---|
| full | -0.0023 | -0.0020 (31%) | +0.118 | +0.0000 |
| without gate + kinematics | -0.0015 | -0.0007 (32%) | +0.095 | +0.0013 |
| without scene | -0.0010 | -0.0014 (35%) | +0.095 | +0.0006 |
| without rear | -0.0010 | +0.0001 (30%) | +0.102 | +0.0021 |
| without history | -0.0007 | -0.0007 (36%) | +0.102 | +0.0013 |
| without candidate geometry | -0.0004 | -0.0008 (33%) | +0.079 | +0.0013 |
