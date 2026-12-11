# 'Faster only when a follower is coming' gate (g2 out-of-fold picks, out-of-fold DINOv3 heads, thresholds 0.5)

rear head says a follower is approaching in 57.5% of decisions; front head says no lead within 20 m in 70.3%

## all candidates (vfg2b)

| gate | changed | faster picks | realized vs Q3 ± SE | paired vs no gate ± SE | gcol | b1 | p_partial | p_rear | p_front | new overlaps front / rear |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 21.1% | 1140 | -0.00493 ± 0.00091 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | -0.0036 | -0.0014 | +0.0005 | 19 / 1 |
| G1 rear approaching | 19.8% | 852 | -0.00447 ± 0.00088 | +0.00046 ± 0.00026 | +0.00072 ± 0.00041 | +0.00019 ± 0.00032 | -0.0028 | -0.0014 | +0.0005 | 18 / 1 |
| G2 rear approaching or open road | 20.8% | 1095 | -0.00502 ± 0.00090 | -0.00008 ± 0.00009 | -0.00000 ± 0.00003 | -0.00017 ± 0.00019 | -0.0034 | -0.0014 | +0.0005 | 19 / 1 |

## lk + ts only

| gate | changed | faster picks | realized vs Q3 ± SE | paired vs no gate ± SE | gcol | b1 | p_partial | p_rear | p_front | new overlaps front / rear |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 19.5% | 964 | -0.00553 ± 0.00081 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | -0.0018 | -0.0009 | +0.0003 | 16 / 2 |
| G1 rear approaching | 18.3% | 707 | -0.00499 ± 0.00080 | +0.00054 ± 0.00024 | +0.00070 ± 0.00041 | +0.00037 ± 0.00026 | -0.0012 | -0.0008 | +0.0003 | 15 / 2 |
| G2 rear approaching or open road | 19.3% | 931 | -0.00553 ± 0.00081 | +0.00000 ± 0.00002 | +0.00000 ± 0.00003 | -0.00000 ± 0.00001 | -0.0017 | -0.0009 | +0.0003 | 16 / 2 |
