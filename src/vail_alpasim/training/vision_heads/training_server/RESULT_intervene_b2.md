# Intervention policy (act only when Q3's plan is predicted to fail), dev = gcol + b1 (9343), holdout = b2 (4628)

Q3 'fails' (front/side overlap, corridor exit within 3.2 s, or p_rear > 0.3): dev 6.3%, b2 10.2%

## B_R3 (vfg2b)
- detector out-of-fold on dev, threshold chosen on dev: P > 0.456 (acts on 50.0% of dev decisions, dev gain -0.00394); b2 AUC 0.753
- b2 HOLDOUT: deployed rule (switch whenever the value function wants) -0.00003 ± 0.00152, switches 20.5%
- b2 HOLDOUT: intervention policy -0.00042 ± 0.00140; acts on 66.9%, switches 17.5%; of the acted decisions 14% were true Q3 failures (recall 89%)
- (upper bound with a perfect detector: -0.00544)

- b2 HOLDOUT, a-priori rate top 6.3 % (= dev failure rate): -0.00012 ± 0.00077; acts on 15.1%, switches 6.0%, precision 29%, recall 43%; dev gain at that rate -0.00192
- b2 HOLDOUT, a-priori rate top 10 %: +0.00017 ± 0.00088; acts on 20.4%, switches 7.5%, precision 25%, recall 50%; dev gain at that rate -0.00198

## BHxd_R3 (heads input)
- detector out-of-fold on dev, threshold chosen on dev: P > 0.456 (acts on 50.0% of dev decisions, dev gain -0.00335); b2 AUC 0.755
- b2 HOLDOUT: deployed rule (switch whenever the value function wants) +0.00078 ± 0.00120, switches 10.9%
- b2 HOLDOUT: intervention policy +0.00071 ± 0.00119; acts on 67.6%, switches 9.5%; of the acted decisions 13% were true Q3 failures (recall 89%)
- (upper bound with a perfect detector: -0.00275)

- b2 HOLDOUT, a-priori rate top 6.3 % (= dev failure rate): -0.00050 ± 0.00075; acts on 15.7%, switches 3.9%, precision 29%, recall 44%; dev gain at that rate -0.00137
- b2 HOLDOUT, a-priori rate top 10 %: -0.00035 ± 0.00084; acts on 21.1%, switches 5.1%, precision 26%, recall 53%; dev gain at that rate -0.00172

