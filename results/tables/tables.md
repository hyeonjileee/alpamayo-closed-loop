### Table A. Baseline, V1, V2 and the pre-set criteria

| eval 441 | Baseline | V1 | V2 | Criterion | V1 meets | V2 meets |
|---|---:|---:|---:|---:|---:|---:|
| Passed scenes | 271 | 305 | 407 | > Baseline | yes | yes |
| Failed scenes | 170 | 136 | 34 | < Baseline | yes | yes |
| Mean scene score | 0.5782 | 0.6523 | 0.9027 | > Baseline (3 decimals) | yes | yes |
| 4 m deviation scenes | 104 | 66 | 21 | diagnostic |  |  |
| Off-road scenes | 49 | 43 | 4 | diagnostic |  |  |
| At-fault collision scenes | 17 | 27 | 9 | diagnostic |  |  |
| Peak VRAM | 23,552 MiB (23.0 GiB) | 16,074 MiB (15.7 GiB) | 15,850 MiB (15.5 GiB) | <= 16 GiB (16,384 MiB) | yes | yes |
| Latency per Drive call | 1.10 s | 0.23 s | 0.22 s | <= Baseline | yes | yes |
| Wall clock, 987 official rollouts | over the limit (not submittable) | 9,960 s | 10,162 s | <= 14,400 s | yes | yes |

- eval 441 = NVIDIA nurec_curated_val, one rollout per scene, scorer AlpaSim PR #215 (commit 1b024f0).
- Scene score = min(progress / 0.8, 1), 0 for a failed scene. A scene fails on a 4 m lateral deviation from the human path, off-road, or an at-fault (front or lateral) collision.
- Peak VRAM, latency and wall clock are reported measurements (results/runtime.csv lists the source of each); they are not recomputed here.

### Table C. Failed scenes by driving situation

| Situation (scenes) | Baseline failed | V1 failed | V2 failed | V2: 4 m deviation | V2: off-road | V2: at-fault collision |
|---|---:|---:|---:|---:|---:|---:|
| Straight (226) | 74 (33 %) | 55 (24 %) | 11 (5 %) | 5 | 1 | 5 |
| Gentle curve (101) | 55 (54 %) | 39 (39 %) | 7 (7 %) | 5 | 0 | 2 |
| Lane change / shift (37) | 7 (19 %) | 5 (14 %) | 1 (3 %) | 1 | 0 | 0 |
| Left turn (34) | 19 (56 %) | 19 (56 %) | 9 (26 %) | 5 | 2 | 2 |
| Right turn (39) | 13 (33 %) | 16 (41 %) | 3 (8 %) | 2 | 1 | 0 |
| U-turn (4) | 2 (50 %) | 2 (50 %) | 3 (75 %) | 3 | 0 | 0 |
| All (441) | 170 | 136 | 34 | 21 | 4 | 9 |

- Situation from the human (GT) path: net yaw for turns (60-150 deg) and U-turns (>= 150 deg); straight paths split into straight, gentle curve and lane change / shift by their lateral shape (src/vail_alpasim/eval/scene_composition.py).
