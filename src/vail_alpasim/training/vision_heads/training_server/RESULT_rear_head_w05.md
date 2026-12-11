# Rear head vs linear probe (w05: 4620 decisions; follower < 15 m 16.8%, closing follower 5.1%)
| features / model | AUC follower < 15 m | AUC closing follower | R^2 gap | R^2 closing speed (follower < 40 m) |
|---|---|---|---|---|
| linear PCA 32 (deployed) | 0.901 | 0.712 | 0.422 | 0.004 |
| ridge, PCA 256 of the grid | 0.921 | 0.698 | 0.485 | 0.004 |
| head MLP (latest + 4-frame mean) | 0.935 | 0.764 | 0.546 | -0.018 |
