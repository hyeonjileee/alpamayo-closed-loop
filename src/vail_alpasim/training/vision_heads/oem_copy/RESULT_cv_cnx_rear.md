# Heads by protocol D356: convnext_t stage3, rear, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 87526 frames in 51 s, 21.0 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 11 ([12, 10, 5, 12, 11]) | 0.991 | 0.829 | 0.795 | +0.195 | 0.790 | 0.850 |
| gcol | 15514 | 1 | 10 ([10, 11, 9, 8, 12]) | 0.988 | 0.816 | 0.791 | +0.197 | 0.783 | 0.855 |
| b1 | 16055 | 0 | 10 ([12, 7, 10, 7, 10]) | 0.989 | 0.811 | 0.789 | +0.200 | 0.791 | 0.870 |
| b1 | 16055 | 1 | 9 ([8, 12, 9, 6, 11]) | 0.988 | 0.803 | 0.803 | +0.185 | 0.804 | 0.844 |
| gcol | | mean (range) | | 0.990 (0.988-0.991) | 0.822 (0.816-0.829) | 0.793 (0.791-0.795) | +0.196 | 0.787 (0.783-0.790) | 0.853 (0.850-0.855) |
| b1 | | mean (range) | | 0.988 (0.988-0.989) | 0.807 (0.803-0.811) | 0.796 (0.789-0.803) | +0.192 | 0.797 (0.791-0.804) | 0.857 (0.844-0.870) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.966 | 0.976, appr_rec 0.785 | 0.845, fast_slow 0.648 | 0.794
- b1: near 0.978 | 0.984, appr_rec 0.768 | 0.843, fast_slow 0.704 | 0.812

SUMMARY convnext_t rear: OOF key AUC gcol 0.793 / b1 0.796; at decisions 0.787 / 0.797; cross-set at decisions 0.853 / 0.857
final head: all 31569 sequences, 10 epochs
