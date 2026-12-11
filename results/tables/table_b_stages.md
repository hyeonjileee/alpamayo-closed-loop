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
