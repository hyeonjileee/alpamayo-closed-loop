# Heads by protocol D356: dinov3_cnx_t stage3, front, 0.4 s x 7 (sets gcol 15514 / b1 16055 sequences; 5 scene folds x seeds [0, 1]; epochs by inner-validation key AUC, cap 12; encoded 43763 frames in 31 s, 10.5 GiB)

| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |
|---|---|---|---|---|---|---|---|---|---|
| gcol | 15514 | 0 | 7 ([12, 6, 5, 7, 8]) | 0.962 | 0.901 | 0.892 | +0.071 | 0.887 | 0.915 |
| gcol | 15514 | 1 | 11 ([11, 12, 5, 9, 11]) | 0.984 | 0.901 | 0.908 | +0.076 | 0.906 | 0.929 |
| b1 | 16055 | 0 | 9 ([9, 11, 3, 6, 9]) | 0.982 | 0.928 | 0.905 | +0.077 | 0.899 | 0.912 |
| b1 | 16055 | 1 | 10 ([12, 9, 4, 11, 10]) | 0.981 | 0.922 | 0.907 | +0.075 | 0.904 | 0.914 |
| gcol | | mean (range) | | 0.973 (0.962-0.984) | 0.901 (0.901-0.901) | 0.900 (0.892-0.908) | +0.073 | 0.897 (0.887-0.906) | 0.922 (0.915-0.929) |
| b1 | | mean (range) | | 0.982 (0.981-0.982) | 0.925 (0.922-0.928) | 0.906 (0.905-0.907) | +0.076 | 0.901 (0.899-0.904) | 0.913 (0.912-0.914) |

single AUCs at decisions, mean of the seeds (out of fold | cross-set):
- gcol: near 0.978 | 0.979, appr_rec 0.850 | 0.895, fast_slow 0.895 | 0.926, lead_moving 0.879 | 0.901
- b1: near 0.974 | 0.982, appr_rec 0.850 | 0.864, fast_slow 0.910 | 0.919, lead_moving 0.882 | 0.894

SUMMARY dinov3_cnx_t front: OOF key AUC gcol 0.900 / b1 0.906; at decisions 0.897 / 0.901; cross-set at decisions 0.922 / 0.913
final head: all 31569 sequences, 9 epochs
