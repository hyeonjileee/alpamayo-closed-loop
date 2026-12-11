# Loss variants (w05, 5-seed ensemble, 5 scene-grouped folds; realized cost change of picks ± SE, share changed)

| loss | margin 0.005 | margin 0.01 | margin 0.02 |
|---|---|---|---|
| Huber (as vf_train) | -0.0008 ± 0.0007 (57%) | -0.0008 ± 0.0006 (32%) | -0.0001 ± 0.0005 (11%) |
| Huber + pairwise rank 0.05 | -0.0016 ± 0.0009 (96%) | -0.0015 ± 0.0009 (92%) | -0.0017 ± 0.0009 (84%) |
| Huber + pairwise rank 0.2 | -0.0010 ± 0.0010 (97%) | -0.0010 ± 0.0010 (95%) | -0.0014 ± 0.0009 (89%) |
