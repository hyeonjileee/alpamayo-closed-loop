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

### Table B. Stage-by-stage changes (eval 441)

| Stage | Passed | Change | Failed | Mean score | 4 m deviation | Off-road | At-fault collision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 271 |  | 170 | 0.5782 | 104 | 49 | 17 |
| V1 | 305 | +34 | 136 | 0.6523 | 66 | 43 | 27 |
| + Replan 1.6 s | 325 | +20 | 116 | 0.6886 | 69 | 34 | 13 |
| + SFT | 365 | +40 | 76 | 0.7892 | 41 | 28 | 7 |
| + LoLa-DAgger (lateral) = VAIL | 393 | +28 | 48 | 0.8524 | 33 | 8 | 7 |
| + LoLa-DAgger (longitudinal) | 389 | -4 | 52 | 0.8510 | 36 | 9 | 7 |
| + Safety Harness | 398 | +9 | 43 | 0.8727 | 32 | 6 | 5 |
| + HIL-DAgger | 398 | +0 | 43 | 0.8746 | 28 | 7 | 8 |
| V2 = VAIL++ (+ harness refinement) | 407 | +9 | 34 | 0.9027 | 21 | 4 | 9 |

- Each row adds one change to the row above. LoLa-DAgger (lateral) is the VAIL submission; the last row is the submitted V2 (VAIL++).
- Stage rows are 441-scene runs assembled from the training server's evaluation logs (reruns of infrastructure errors replace the failed attempt).

### Table B2. Leaderboard submissions

| Submission | Passed (eval 441) | Mean score (eval 441) | Official wall clock (987 rollouts) |
|---|---:|---:|---:|
| V1 | 305 | 0.6523 | 9,960 s |
| + LoLa-DAgger (lateral) = VAIL | 393 | 0.8524 | 10,445 s |
| VAIL+ | 400 | 0.8803 | 10,041 s |
| V2 = VAIL++ (+ harness refinement) | 407 | 0.9027 | 10,162 s |

- Official wall clock comes from the PAI-AV evaluation (limit 14,400 s); eval 441 columns from results/.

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
