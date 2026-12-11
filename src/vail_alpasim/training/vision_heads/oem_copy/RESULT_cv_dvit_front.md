# Heads by protocol D356: dinov3_vits16p stage3, front, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 43763 frames in 25 s, 10.5 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 7 ([11, 5, 5, 7, 7]) | 0.963 | 0.883 | 0.888 | +0.075 | 0.886 | 0.912 |
| gcol | 15514 | 1 | 6 ([9, 5, 6, 4, 7]) | 0.961 | 0.888 | 0.883 | +0.078 | 0.883 | 0.915 |
| b1 | 16055 | 0 | 10 ([11, 10, 4, 9, 10]) | 0.981 | 0.909 | 0.896 | +0.085 | 0.894 | 0.889 |
| b1 | 16055 | 1 | 8 ([8, 11, 5, 10, 4]) | 0.976 | 0.896 | 0.888 | +0.088 | 0.888 | 0.892 |
| gcol | | mean (range) | | 0.962 (0.961-0.963) | 0.885 (0.883-0.888) | 0.886 (0.883-0.888) | +0.077 | 0.885 (0.883-0.886) | 0.913 (0.912-0.915) |
| b1 | | mean (range) | | 0.979 (0.976-0.981) | 0.902 (0.896-0.909) | 0.892 (0.888-0.896) | +0.087 | 0.891 (0.888-0.894) | 0.891 (0.889-0.892) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.975 | 0.976, appr_rec 0.822 | 0.875, fast_slow 0.879 | 0.915, lead_moving 0.886 | 0.900
- b1: near 0.973 | 0.979, appr_rec 0.842 | 0.819, fast_slow 0.894 | 0.887, lead_moving 0.866 | 0.875

SUMMARY dinov3_vits16p front: OOF key AUC gcol 0.886 / b1 0.892; at decisions 0.885 / 0.891; cross-set at decisions 0.913 / 0.891
final head: all 31569 sequences, 7 epochs
