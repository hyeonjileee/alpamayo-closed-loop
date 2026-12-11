# Heads by protocol D356: resnet18 layer3, rear, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 87526 frames in 42 s, 14.6 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 12 ([12, 9, 12, 12, 9]) | 0.983 | 0.809 | 0.774 | +0.210 | 0.768 | 0.835 |
| gcol | 15514 | 1 | 8 ([12, 6, 8, 10, 7]) | 0.952 | 0.812 | 0.764 | +0.188 | 0.762 | 0.840 |
| b1 | 16055 | 0 | 11 ([8, 12, 11, 11, 12]) | 0.981 | 0.772 | 0.806 | +0.176 | 0.802 | 0.844 |
| b1 | 16055 | 1 | 11 ([12, 7, 11, 10, 12]) | 0.978 | 0.755 | 0.784 | +0.194 | 0.788 | 0.825 |
| gcol | | mean (range) | | 0.967 (0.952-0.983) | 0.810 (0.809-0.812) | 0.769 (0.764-0.774) | +0.199 | 0.765 (0.762-0.768) | 0.838 (0.835-0.840) |
| b1 | | mean (range) | | 0.980 (0.978-0.981) | 0.763 (0.755-0.772) | 0.795 (0.784-0.806) | +0.185 | 0.795 (0.788-0.802) | 0.835 (0.825-0.844) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.969 | 0.967, appr_rec 0.745 | 0.838, fast_slow 0.634 | 0.765
- b1: near 0.972 | 0.979, appr_rec 0.780 | 0.801, fast_slow 0.714 | 0.777

SUMMARY resnet18 rear: OOF key AUC gcol 0.769 / b1 0.795; at decisions 0.765 / 0.795; cross-set at decisions 0.838 / 0.835
final head: all 31569 sequences, 11 epochs
