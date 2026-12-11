# Rear encoders for the rear head (gcol_early: 1690 decisions, latest frame of both rear cameras; follower < 15 m 11.5%, closing 4.2%)
| encoder | frames | AUC follower < 15 m | AUC closing follower | R^2 gap | R^2 closing speed (< 40 m) | inputs |
|---|---|---|---|---|---|---|
| ResNet18 (deployed) | latest | 0.907 | 0.702 | 0.248 | -0.013 | 6144 |
| ConvNeXt-Tiny | latest | 0.864 | 0.747 | 0.162 | -0.076 | 9216 |
| Depth Anything V2-S tokens | latest | 0.867 | 0.785 | 0.272 | -0.072 | 4608 |
| Depth Anything V2-S depth map | latest | 0.828 | 0.729 | 0.367 | -0.040 | 96 |
| ResNet18 (deployed) | 4 frames 0.4 s apart | 0.903 | 0.727 | 0.181 | -0.033 | 24576 |
| ConvNeXt-Tiny | 4 frames 0.4 s apart | 0.884 | 0.734 | 0.132 | -0.030 | 36864 |
| Depth Anything V2-S tokens | 4 frames 0.4 s apart | 0.842 | 0.738 | 0.262 | -0.024 | 18432 |
| Depth Anything V2-S depth map | 4 frames 0.4 s apart | 0.860 | 0.718 | 0.291 | -0.072 | 384 |
| ResNet18 (deployed) | 4 frames 0.8 s apart | 0.898 | 0.680 | 0.134 | -0.024 | 24576 |
| ConvNeXt-Tiny | 4 frames 0.8 s apart | 0.852 | 0.744 | 0.093 | -0.005 | 36864 |
| Depth Anything V2-S tokens | 4 frames 0.8 s apart | 0.834 | 0.745 | 0.282 | -0.027 | 18432 |
| Depth Anything V2-S depth map | 4 frames 0.8 s apart | 0.822 | 0.763 | 0.259 | -0.061 | 384 |
