
## rear: 15514 sequences (decision-time 4453), 370 scenes; near 13.0%, closing 4.4%, within 30 m 25.9% (fast 486, slow 871)
| inputs | set | AUC near | AUC closing | AUC fast vs slow | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|---|
| depth now only | all | 0.949 | 0.740 | 0.470 | 0.510 | -0.069 | nan |
| depth now only | decision times | 0.942 | 0.742 | 0.464 | 0.489 | -0.067 | nan |
| depth now + slopes 2.4 s / 0.8 s (time-aware) | all | 0.932 | 0.769 | 0.554 | 0.463 | 0.072 | nan |
| depth now + slopes 2.4 s / 0.8 s (time-aware) | decision times | 0.925 | 0.769 | 0.537 | 0.440 | 0.071 | nan |

## front: 15514 sequences (decision-time 4453), 370 scenes; near 17.5%, closing 4.9%, within 30 m 23.1% (fast 783, slow 897)
| inputs | set | AUC near | AUC closing | AUC fast vs slow | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|---|
| depth now only | all | 0.853 | 0.600 | 0.742 | 0.281 | 0.035 | 0.890 |
| depth now only | decision times | 0.847 | 0.582 | 0.755 | 0.275 | 0.032 | 0.887 |
| depth now + slopes 2.4 s / 0.8 s (time-aware) | all | 0.807 | 0.540 | 0.748 | 0.244 | 0.045 | 0.898 |
| depth now + slopes 2.4 s / 0.8 s (time-aware) | decision times | 0.787 | 0.514 | 0.744 | 0.226 | 0.032 | 0.890 |
