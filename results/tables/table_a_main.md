### Table A. Baseline, V1, V2 and the pre-set criteria

| eval 441 | Baseline | V1 | V2 | Criterion | V1 meets | V2 meets |
|---|---:|---:|---:|---:|---:|---:|
| Passed scenes | 271 | 305 | 407 | > Baseline | yes | yes |
| Failed scenes | 170 | 136 | 34 | < Baseline | yes | yes |
| Mean scene score | 0.5782 | 0.6523 | 0.9027 | > Baseline (3 decimals) | yes | yes |
| Mean progress | 0.7684 | 0.8243 | 0.9243 | diagnostic |  |  |
| 4 m deviation scenes | 104 | 66 | 21 | diagnostic |  |  |
| Off-road scenes | 49 | 43 | 4 | diagnostic |  |  |
| At-fault collision scenes | 17 | 27 | 9 | diagnostic |  |  |
| Peak VRAM | 23,552 MiB (23.0 GiB) | 16,074 MiB (15.7 GiB) | 15,850 MiB (15.5 GiB) | <= 16 GiB (16,384 MiB) | yes | yes |
| Latency per Drive call | 1.10 s | 0.23 s | 0.22 s | <= Baseline | yes | yes |
| Wall clock, 987 official rollouts | over the limit (not submittable) | 9,960 s | 10,162 s | <= 14,400 s | yes | yes |

- eval 441 = NVIDIA nurec_curated_val, one rollout per scene, scorer AlpaSim PR #215 (commit 1b024f0).
- Scene score = min(progress / 0.8, 1), 0 for a failed scene. A scene fails on a 4 m lateral deviation from the human path, off-road, or an at-fault (front or lateral) collision.
- Mean progress = mean over the 441 scenes of the progress along the human path (a failed scene stops at the failure).
- Peak VRAM, latency and wall clock are reported measurements (results/runtime.csv lists the source of each); they are not recomputed here.
