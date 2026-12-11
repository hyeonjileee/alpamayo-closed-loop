# Heads by protocol D356: convnext_t stage3, front, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 43763 frames in 29 s, 10.5 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 7 ([9, 7, 5, 9, 7]) | 0.968 | 0.873 | 0.860 | +0.108 | 0.857 | 0.909 |
| gcol | 15514 | 1 | 7 ([12, 7, 5, 6, 10]) | 0.970 | 0.884 | 0.867 | +0.103 | 0.868 | 0.911 |
| b1 | 16055 | 0 | 7 ([3, 9, 4, 7, 7]) | 0.973 | 0.907 | 0.883 | +0.090 | 0.878 | 0.886 |
| b1 | 16055 | 1 | 9 ([12, 10, 5, 9, 6]) | 0.985 | 0.905 | 0.888 | +0.097 | 0.886 | 0.893 |
| gcol | | mean (range) | | 0.969 (0.968-0.970) | 0.878 (0.873-0.884) | 0.864 (0.860-0.867) | +0.105 | 0.863 (0.857-0.868) | 0.910 (0.909-0.911) |
| b1 | | mean (range) | | 0.979 (0.973-0.985) | 0.906 (0.905-0.907) | 0.885 (0.883-0.888) | +0.094 | 0.882 (0.878-0.886) | 0.890 (0.886-0.893) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.968 | 0.974, appr_rec 0.787 | 0.867, fast_slow 0.872 | 0.921, lead_moving 0.838 | 0.888
- b1: near 0.968 | 0.976, appr_rec 0.812 | 0.806, fast_slow 0.903 | 0.905, lead_moving 0.869 | 0.869

SUMMARY convnext_t front: OOF key AUC gcol 0.864 / b1 0.885; at decisions 0.863 / 0.882; cross-set at decisions 0.910 / 0.890
final head: all 31569 sequences, 7 epochs
