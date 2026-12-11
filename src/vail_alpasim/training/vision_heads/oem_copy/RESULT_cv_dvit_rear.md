# Heads by protocol D356: dinov3_vits16p stage3, rear, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 87526 frames in 45 s, 21.0 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 10 ([3, 10, 11, 9, 11]) | 0.986 | 0.799 | 0.782 | +0.204 | 0.779 | 0.887 |
| gcol | 15514 | 1 | 9 ([8, 10, 11, 9, 9]) | 0.986 | 0.809 | 0.801 | +0.185 | 0.802 | 0.872 |
| b1 | 16055 | 0 | 10 ([10, 11, 6, 10, 10]) | 0.989 | 0.820 | 0.836 | +0.153 | 0.832 | 0.798 |
| b1 | 16055 | 1 | 10 ([11, 10, 10, 11, 9]) | 0.990 | 0.815 | 0.817 | +0.173 | 0.818 | 0.840 |
| gcol | | mean (range) | | 0.986 (0.986-0.986) | 0.804 (0.799-0.809) | 0.792 (0.782-0.801) | +0.194 | 0.790 (0.779-0.802) | 0.879 (0.872-0.887) |
| b1 | | mean (range) | | 0.990 (0.989-0.990) | 0.817 (0.815-0.820) | 0.826 (0.817-0.836) | +0.163 | 0.825 (0.818-0.832) | 0.819 (0.798-0.840) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.982 | 0.986, appr_rec 0.715 | 0.824, fast_slow 0.721 | 0.867
- b1: near 0.981 | 0.983, appr_rec 0.767 | 0.765, fast_slow 0.776 | 0.759

SUMMARY dinov3_vits16p rear: OOF key AUC gcol 0.792 / b1 0.826; at decisions 0.790 / 0.825; cross-set at decisions 0.879 / 0.819
final head: all 31569 sequences, 10 epochs
