# Head vetoes on the vfg2b value function (g2 out-of-fold picks, out-of-fold DINOv3 heads, thresholds 0.5)

head coverage of the decisions: rear 92%, front 92%, side_left 44%, side_right 44% (side heads exist on b1 only)
heads firing: side occupied left 10.1% / right 10.8%, front closing 9.4%, rear closing 6.2% of decisions

## all candidates (vfg2b)

| veto | changed | picks vetoed | realized vs Q3 ± SE | paired vs no veto ± SE | gcol | b1 | new overlaps vs Q3: front / rear / side | vetoed picks truly hazardous |
|---|---|---|---|---|---|---|---|---|
| none | 21.1% | 0 | -0.00493 ± 0.00091 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 19 / 1 / 18 | 0 of 0 |
| SV | 20.6% | 59 | -0.00481 ± 0.00088 | +0.00012 ± 0.00023 | +0.00000 ± 0.00000 | +0.00025 ± 0.00047 | 16 / 1 / 14 | 43 of 59 |
| FV | 20.7% | 80 | -0.00480 ± 0.00090 | +0.00013 ± 0.00020 | +0.00029 ± 0.00034 | -0.00004 ± 0.00019 | 19 / 1 / 18 | 13 of 80 |
| RV | 21.0% | 16 | -0.00492 ± 0.00091 | +0.00002 ± 0.00002 | +0.00004 ± 0.00004 | -0.00000 ± 0.00001 | 19 / 1 / 18 | 6 of 16 |
| SV+FV+RV | 20.1% | 154 | -0.00466 ± 0.00087 | +0.00027 ± 0.00030 | +0.00033 ± 0.00035 | +0.00021 ± 0.00051 | 16 / 1 / 14 | 61 of 154 |

## lk + ts only

| veto | changed | picks vetoed | realized vs Q3 ± SE | paired vs no veto ± SE | gcol | b1 | new overlaps vs Q3: front / rear / side | vetoed picks truly hazardous |
|---|---|---|---|---|---|---|---|---|
| none | 19.5% | 0 | -0.00553 ± 0.00081 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 16 / 2 / 17 | 0 of 0 |
| SV | 18.9% | 56 | -0.00531 ± 0.00078 | +0.00021 ± 0.00022 | +0.00000 ± 0.00000 | +0.00044 ± 0.00045 | 14 / 2 / 14 | 40 of 56 |
| FV | 19.2% | 64 | -0.00534 ± 0.00081 | +0.00019 ± 0.00019 | +0.00029 ± 0.00034 | +0.00008 ± 0.00012 | 16 / 2 / 17 | 11 of 64 |
| RV | 19.4% | 15 | -0.00551 ± 0.00081 | +0.00002 ± 0.00002 | +0.00004 ± 0.00004 | -0.00001 ± 0.00001 | 16 / 2 / 17 | 6 of 15 |
| SV+FV+RV | 18.6% | 134 | -0.00511 ± 0.00078 | +0.00042 ± 0.00029 | +0.00032 ± 0.00034 | +0.00051 ± 0.00047 | 14 / 2 / 14 | 56 of 134 |

## lk picks by how far they move the plan sideways (lk + ts candidate set, no veto)

| sideways shift at 3.2 s | lk picks | realized ± SE | share of lk's total gain | new overlaps (any kind) |
|---|---|---|---|---|
| 0-0.5 m | 549 | -0.0133 ± 0.0031 | 14% | 3 |
| 0.5-1.0 m | 445 | -0.0155 ± 0.0044 | 13% | 2 |
| 1.0-1.5 m | 184 | -0.0365 ± 0.0134 | 13% | 2 |
| 1.5-max m | 560 | -0.0544 ± 0.0117 | 59% | 24 |

lk shift capped at 1.5 m (bigger lk shifts cannot be picked): realized -0.00324 vs uncapped -0.00553, paired +0.00229 ± 0.00066

lk shift capped at 1.0 m (bigger lk shifts cannot be picked): realized -0.00247 vs uncapped -0.00553, paired +0.00306 ± 0.00072
