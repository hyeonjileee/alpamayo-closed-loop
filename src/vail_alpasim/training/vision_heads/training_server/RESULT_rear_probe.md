# Rear-camera vector probe (w05 decisions, D313)
4620 decisions; follower in lane within 15 m: 16.8%; closing follower (TTC < 6 s): 5.1%

| inputs | AUC follower < 15 m | AUC closing follower | R^2 rear gap (clipped 0-40 m) |
|---|---|---|---|
| A kinematics | 0.850 | 0.613 | 0.201 |
| D rear vector | 0.834 | 0.628 | 0.274 |
| C kinematics + rear | 0.880 | 0.607 | 0.340 |

Grid features (2 x 3 average of ResNet18 layer4 per image, both rear cameras; same probes and folds):

| inputs | AUC follower < 15 m | AUC closing follower | R^2 rear gap |
|---|---|---|---|
| grid latest PCA 32 | 0.906 | 0.729 | 0.439 |
| grid latest + 0.3 s change PCA 64 | 0.918 | 0.689 | 0.473 |
