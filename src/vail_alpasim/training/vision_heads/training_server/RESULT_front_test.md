# Scene inputs: VLM hidden vs front / side camera CNN (w05, 5-seed ensemble, 5 scene-grouped folds; realized cost change ± SE, share changed)

| scene block | margin 0.005 | margin 0.01 | margin 0.02 |
|---|---|---|---|
| A VLM hidden (prompt + CoC end) | -0.0021 ± 0.0007 (58%) | -0.0020 ± 0.0006 (31%) | -0.0004 ± 0.0004 (12%) |
| B front / side CNN PCA 64 | -0.0003 ± 0.0008 (56%) | +0.0002 ± 0.0007 (29%) | +0.0004 ± 0.0005 (10%) |
| C VLM prompt end + front / side CNN | -0.0016 ± 0.0007 (55%) | -0.0010 ± 0.0006 (29%) | -0.0001 ± 0.0005 (11%) |
