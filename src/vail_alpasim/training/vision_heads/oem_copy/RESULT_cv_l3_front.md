# Heads by protocol D356: resnet18 layer3, front, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 43763 frames in 24 s, 7.3 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 10 ([10, 10, 5, 4, 10]) | 0.966 | 0.851 | 0.855 | +0.111 | 0.858 | 0.892 |
| gcol | 15514 | 1 | 8 ([7, 8, 9, 7, 12]) | 0.956 | 0.853 | 0.852 | +0.104 | 0.856 | 0.897 |
| b1 | 16055 | 0 | 10 ([7, 12, 4, 12, 10]) | 0.964 | 0.890 | 0.864 | +0.100 | 0.859 | 0.866 |
| b1 | 16055 | 1 | 9 ([4, 10, 5, 9, 11]) | 0.971 | 0.897 | 0.886 | +0.084 | 0.883 | 0.880 |
| gcol | | mean (range) | | 0.961 (0.956-0.966) | 0.852 (0.851-0.853) | 0.854 (0.852-0.855) | +0.108 | 0.857 (0.856-0.858) | 0.894 (0.892-0.897) |
| b1 | | mean (range) | | 0.967 (0.964-0.971) | 0.893 (0.890-0.897) | 0.875 (0.864-0.886) | +0.092 | 0.871 (0.859-0.883) | 0.873 (0.866-0.880) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.971 | 0.968, appr_rec 0.786 | 0.850, fast_slow 0.854 | 0.904, lead_moving 0.848 | 0.868
- b1: near 0.972 | 0.978, appr_rec 0.794 | 0.775, fast_slow 0.885 | 0.889, lead_moving 0.837 | 0.857

SUMMARY resnet18 front: OOF key AUC gcol 0.854 / b1 0.875; at decisions 0.857 / 0.871; cross-set at decisions 0.894 / 0.873
final head: all 31569 sequences, 9 epochs
