# Front / side camera grids in the value function: trained on dev (gcol + b1), 10 seeds each, scored once on the b2 holdout

b2: 4628 decisions in 364 scenes; always keeping Q3 realizes an expected scene-score loss of 0.1657 per decision (the baseline; lower is better). Cells: share of decisions changed / realized change vs Q3 ± SE (scene-clustered). Camera grids found for 100.0% of dev and 100.0% of b2 decisions.

| variant | inputs (non-constant) | b2 mean rule | b2 all-agree | b2 vs ref (mean rule, paired) | seeds 0-4 / 5-9 ensembles (b2, mean rule) | dev in-sample (mean rule) |
|---|---|---|---|---|---|---|
| ref | 182 | 16.2% / -0.00319 ± 0.00209 | 4.1% / -0.00025 ± 0.00092 | — | -0.00289 / -0.00275 | 19.8% / -0.01089 ± 0.00142 |
| cam | 182 | 15.8% / +0.00335 ± 0.00389 | 2.9% / +0.00174 ± 0.00205 | +0.00654 ± 0.00377 | +0.00378 / +0.00423 | 20.5% / -0.01086 ± 0.00152 |
| +cam | 246 | 18.1% / -0.00140 ± 0.00197 | 4.1% / -0.00002 ± 0.00090 | +0.00179 ± 0.00104 | -0.00142 / -0.00141 | 25.1% / -0.01325 ± 0.00160 |
| +front | 214 | 16.3% / -0.00244 ± 0.00170 | 4.0% / -0.00092 ± 0.00064 | +0.00075 ± 0.00110 | -0.00243 / -0.00216 | 21.7% / -0.01195 ± 0.00150 |
| +side | 214 | 14.0% / -0.00193 ± 0.00186 | 2.6% / +0.00021 ± 0.00107 | +0.00126 ± 0.00081 | -0.00155 / -0.00166 | 19.4% / -0.01124 ± 0.00147 |

b2 has been scored by many designs today (selection by repeated looks); a winner here needs a second holdout before it counts. Baseline loss 0.1657.
