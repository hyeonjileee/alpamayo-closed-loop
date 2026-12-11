# Risk head feasibility, step 1a (D429)

14105 decisions, 1108 drives, 1101 scenes (gcol / b1 / b2). Negatives (passing drives, t >= 3 s): 10361. Positives (0.2-4.8 s before the failure): corridor 274 in 84 drives, offroad 123 in 41 drives, rear 106 in 35 drives, front 35 in 11 drives.
Head coverage: rear 95%, front 95%, side_left 63%, side_right 63%. Rows missing truth: t_rear_gap 0%, t_left_dx 34%, t_edge0 0%, t_pedge20 0%.
Open-loop label (sent plan, event within 3.2 s) on all decisions: corridor 5.42%, offroad 3.57%, rear 0.84%, front 0.42%; on the negatives: corridor 1.74%, offroad 1.11%, rear 0.30%, front 0.19%.

Criterion (fixed): FA@R50 <= 6.25 % (share of normal decisions flagged when half of the pre-failure decisions are caught).

## References (no learning)

| kind | reference | recall (decisions) | FA on normal decisions | failing drives caught | passing drives with a false firing |
|---|---|---|---|---|---|
| corridor | sent plan event within 3.2 s (geometry oracle) | 61% | 1.74% | 96% | 5.5% |
| corridor | sent plan event within 4.8 s (geometry oracle) | 86% | 2.78% | 98% | 9.0% |
| corridor | edge barrier, true edges | 0% | 0.00% | 0% | 0.0% |
| offroad | sent plan event within 3.2 s (geometry oracle) | 70% | 1.11% | 93% | 6.5% |
| offroad | sent plan event within 4.8 s (geometry oracle) | 84% | 3.48% | 95% | 14.6% |
| offroad | edge barrier, true edges | 0% | 0.00% | 0% | 0.0% |
| rear | sent plan event within 3.2 s (geometry oracle) | 63% | 0.30% | 94% | 1.6% |
| rear | sent plan event within 4.8 s (geometry oracle) | 89% | 0.50% | 97% | 2.7% |
| rear | rear escape A, true follower | 11% | 0.42% | 29% | 3.0% |
| front | sent plan event within 3.2 s (geometry oracle) | 51% | 0.19% | 82% | 1.5% |
| front | sent plan event within 4.8 s (geometry oracle) | 60% | 0.91% | 82% | 6.1% |

## Learned risk heads (out of fold, 5 scene folds)

| kind | inputs | target | model | AUC | FA@R50 (90 % interval) | criterion | recall @ FA 2 % | recall @ FA 5 % | failing drives caught @R50 | passing drives with a false firing @R50 |
|---|---|---|---|---|---|---|---|---|---|---|
| corridor | run | cl | logit | 0.773 | 13.9% (8.7%-19.1%) | fail | 15% | 30% | 68% | 40% |
| corridor | run | cl | boost | 0.800 | 13.8% (9.2%-17.6%) | fail | 23% | 34% | 65% | 41% |
| corridor | run | ol | logit | 0.718 | 18.9% (15.3%-25.2%) | fail | 10% | 19% | 75% | 49% |
| corridor | run | ol | boost | 0.748 | 16.6% (13.1%-23.3%) | fail | 13% | 29% | 73% | 47% |
| corridor | route | cl | logit | 0.769 | 14.8% (9.4%-19.2%) | fail | 15% | 30% | 69% | 41% |
| corridor | route | cl | boost | 0.980 | 0.7% (0.4%-1.0%) | pass | 77% | 91% | 76% | 5% |
| corridor | route | ol | logit | 0.718 | 19.8% (15.1%-25.2%) | fail | 10% | 19% | 76% | 50% |
| corridor | route | ol | boost | 0.898 | 3.3% (2.5%-4.0%) | pass | 40% | 60% | 89% | 16% |
| corridor | perfect | cl | logit | 0.753 | 14.6% (10.2%-21.5%) | fail | 14% | 26% | 71% | 43% |
| corridor | perfect | cl | boost | 0.979 | 0.7% (0.5%-1.0%) | pass | 78% | 90% | 76% | 5% |
| corridor | perfect | ol | logit | 0.710 | 20.4% (16.9%-25.8%) | fail | 11% | 20% | 73% | 55% |
| corridor | perfect | ol | boost | 0.896 | 3.4% (2.6%-4.1%) | pass | 36% | 60% | 88% | 18% |
| corridor | perfect+ | cl | logit | 0.757 | 13.2% (9.9%-19.5%) | fail | 14% | 27% | 69% | 41% |
| corridor | perfect+ | cl | boost | 0.980 | 0.6% (0.4%-0.9%) | pass | 79% | 89% | 77% | 4% |
| corridor | perfect+ | ol | logit | 0.714 | 18.9% (15.2%-24.9%) | fail | 10% | 21% | 71% | 52% |
| corridor | perfect+ | ol | boost | 0.899 | 3.1% (2.5%-3.7%) | pass | 37% | 60% | 89% | 16% |
| offroad | run | cl | logit | 0.671 | 19.1% (8.0%-37.9%) | fail | 22% | 31% | 71% | 52% |
| offroad | run | cl | boost | 0.727 | 14.3% (7.8%-23.2%) | fail | 20% | 33% | 73% | 43% |
| offroad | run | ol | logit | 0.754 | 18.6% (9.5%-26.0%) | fail | 17% | 27% | 63% | 50% |
| offroad | run | ol | boost | 0.794 | 12.8% (9.3%-15.8%) | fail | 14% | 24% | 68% | 39% |
| offroad | route | cl | logit | 0.671 | 17.9% (7.9%-36.8%) | fail | 19% | 30% | 68% | 51% |
| offroad | route | cl | boost | 0.773 | 9.1% (4.5%-14.4%) | fail | 25% | 42% | 76% | 33% |
| offroad | route | ol | logit | 0.745 | 19.2% (11.1%-26.5%) | fail | 16% | 28% | 66% | 53% |
| offroad | route | ol | boost | 0.808 | 11.0% (7.4%-15.7%) | fail | 15% | 28% | 68% | 37% |
| offroad | perfect | cl | logit | 0.715 | 13.2% (8.2%-27.5%) | fail | 21% | 33% | 68% | 43% |
| offroad | perfect | cl | boost | 0.822 | 3.8% (1.8%-9.4%) | pass | 41% | 54% | 73% | 16% |
| offroad | perfect | ol | logit | 0.796 | 10.1% (6.5%-14.9%) | fail | 18% | 34% | 66% | 32% |
| offroad | perfect | ol | boost | 0.834 | 6.7% (3.2%-13.0%) | fail | 31% | 46% | 68% | 25% |
| offroad | perfect+ | cl | logit | 0.767 | 11.1% (6.1%-16.6%) | fail | 24% | 37% | 73% | 37% |
| offroad | perfect+ | cl | boost | 0.882 | 0.3% (0.1%-0.5%) | pass | 72% | 79% | 78% | 2% |
| offroad | perfect+ | ol | logit | 0.848 | 4.4% (2.2%-7.9%) | pass | 37% | 55% | 73% | 19% |
| offroad | perfect+ | ol | boost | 0.934 | 0.9% (0.6%-1.1%) | pass | 77% | 80% | 85% | 6% |
| rear | run | cl | logit | 0.824 | 5.3% (2.9%-13.1%) | pass | 28% | 47% | 69% | 24% |
| rear | run | cl | boost | 0.810 | 6.7% (4.2%-11.4%) | fail | 27% | 42% | 69% | 28% |
| rear | run | ol | logit | 0.824 | 5.3% (3.0%-7.8%) | pass | 32% | 48% | 74% | 27% |
| rear | run | ol | boost | 0.794 | 7.5% (2.9%-10.8%) | fail | 33% | 45% | 74% | 31% |
| rear | route | cl | logit | 0.825 | 4.8% (3.0%-11.3%) | pass | 29% | 52% | 69% | 23% |
| rear | route | cl | boost | 0.852 | 4.7% (3.3%-9.9%) | pass | 27% | 52% | 66% | 21% |
| rear | route | ol | logit | 0.824 | 4.9% (3.2%-7.6%) | pass | 32% | 51% | 74% | 26% |
| rear | route | ol | boost | 0.784 | 6.2% (3.1%-11.9%) | pass | 36% | 46% | 74% | 28% |
| rear | perfect | cl | logit | 0.817 | 4.4% (2.0%-9.8%) | pass | 39% | 51% | 66% | 21% |
| rear | perfect | cl | boost | 0.853 | 1.7% (0.8%-10.7%) | pass | 51% | 57% | 66% | 10% |
| rear | perfect | ol | logit | 0.829 | 3.5% (2.1%-6.8%) | pass | 38% | 55% | 77% | 18% |
| rear | perfect | ol | boost | 0.825 | 1.6% (1.0%-5.9%) | pass | 53% | 58% | 77% | 10% |
| rear | perfect+ | cl | logit | 0.814 | 6.1% (2.5%-10.9%) | pass | 36% | 48% | 66% | 28% |
| rear | perfect+ | cl | boost | 0.858 | 1.9% (0.9%-9.6%) | pass | 51% | 57% | 71% | 10% |
| rear | perfect+ | ol | logit | 0.827 | 3.7% (2.4%-7.6%) | pass | 34% | 57% | 77% | 20% |
| rear | perfect+ | ol | boost | 0.830 | 1.6% (0.9%-5.8%) | pass | 54% | 58% | 77% | 10% |
| front | run | cl | logit | 0.464 | 59.3% (40.1%-75.4%) | fail | 6% | 6% | 82% | 93% |
| front | run | cl | boost | 0.474 | 49.1% (34.2%-70.2%) | fail | 0% | 6% | 82% | 90% |
| front | run | ol | logit | 0.611 | 31.4% (20.0%-50.2%) | fail | 9% | 11% | 64% | 72% |
| front | run | ol | boost | 0.597 | 34.6% (9.9%-62.9%) | fail | 3% | 11% | 64% | 75% |
| front | route | cl | logit | 0.424 | 67.9% (43.1%-75.0%) | fail | 3% | 3% | 73% | 96% |
| front | route | cl | boost | 0.486 | 45.2% (38.7%-60.9%) | fail | 0% | 0% | 82% | 89% |
| front | route | ol | logit | 0.584 | 35.0% (23.9%-60.2%) | fail | 6% | 11% | 73% | 78% |
| front | route | ol | boost | 0.605 | 31.2% (23.4%-54.9%) | fail | 0% | 6% | 73% | 75% |
| front | perfect | cl | logit | 0.535 | 52.6% (22.6%-62.5%) | fail | 3% | 9% | 73% | 92% |
| front | perfect | cl | boost | 0.490 | 53.7% (33.0%-68.3%) | fail | 0% | 0% | 73% | 92% |
| front | perfect | ol | logit | 0.660 | 30.2% (13.8%-44.3%) | fail | 6% | 9% | 73% | 79% |
| front | perfect | ol | boost | 0.551 | 34.1% (23.2%-71.7%) | fail | 9% | 14% | 73% | 77% |
| front | perfect+ | cl | logit | 0.557 | 52.4% (17.6%-61.1%) | fail | 3% | 6% | 73% | 92% |
| front | perfect+ | cl | boost | 0.470 | 59.7% (35.1%-77.7%) | fail | 0% | 3% | 82% | 94% |
| front | perfect+ | ol | logit | 0.626 | 29.6% (14.6%-46.2%) | fail | 3% | 9% | 73% | 78% |
| front | perfect+ | ol | boost | 0.558 | 36.1% (19.8%-71.8%) | fail | 9% | 14% | 82% | 78% |

(134 s)
