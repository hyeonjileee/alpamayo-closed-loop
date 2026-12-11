# Heads by protocol D356: dinov3_cnx_t stage3, rear, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 87526 frames in 47 s, 21.0 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 10 ([12, 8, 12, 10, 8]) | 0.986 | 0.870 | 0.852 | +0.134 | 0.851 | 0.914 |
| gcol | 15514 | 1 | 10 ([6, 12, 11, 10, 9]) | 0.985 | 0.868 | 0.839 | +0.146 | 0.836 | 0.891 |
| b1 | 16055 | 0 | 11 ([7, 9, 12, 11, 12]) | 0.990 | 0.902 | 0.876 | +0.113 | 0.880 | 0.903 |
| b1 | 16055 | 1 | 6 ([6, 5, 8, 4, 12]) | 0.973 | 0.882 | 0.890 | +0.082 | 0.889 | 0.885 |
| gcol | | mean (range) | | 0.986 (0.985-0.986) | 0.869 (0.868-0.870) | 0.846 (0.839-0.852) | +0.140 | 0.844 (0.836-0.851) | 0.902 (0.891-0.914) |
| b1 | | mean (range) | | 0.981 (0.973-0.990) | 0.892 (0.882-0.902) | 0.883 (0.876-0.890) | +0.098 | 0.885 (0.880-0.889) | 0.894 (0.885-0.903) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.980 | 0.982, appr_rec 0.843 | 0.899, fast_slow 0.760 | 0.856
- b1: near 0.983 | 0.990, appr_rec 0.883 | 0.902, fast_slow 0.849 | 0.835

SUMMARY dinov3_cnx_t rear: OOF key AUC gcol 0.846 / b1 0.883; at decisions 0.844 / 0.885; cross-set at decisions 0.902 / 0.894
final head: all 31569 sequences, 10 epochs
