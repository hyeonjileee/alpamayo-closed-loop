# Label horizon check (audit 3): corridor exit of the plan within 3.2 s (the label) vs within 6.4 s (the whole plan)

| plans | n | exit within 3.2 s | exit within 6.4 s | exits that only appear after 3.2 s |
|---|---|---|---|---|
| g2 Q3 plan, all decisions | 9343 | 4.3% | 9.0% | 4.7% |
| g2 lk (k 1) candidate, all decisions where it exists | 5906 | 4.5% | 8.3% | 3.8% |
| g2 lk PICKS (B_R3 out of fold) | 1694 | 6.2% | 11.9% | 5.7% |
| same decisions, Q3 plan | 1694 | 8.7% | 16.2% | 7.5% |
| val182 closed loop lk picks (vfg2b_cd0) | 430 | 14.9% | 28.4% | 13.5% |
| val182 closed loop Q3 kept | 1904 | 5.0% | 13.8% | 8.8% |

with a late-exit term (weight 0.5) added to both the pick and Q3: realized vs Q3 all -0.00654 (label as trained -0.00493); lk picks -0.0369 (as trained -0.0277)

with a late-exit term (weight 0.9) added to both the pick and Q3: realized vs Q3 all -0.00782 (label as trained -0.00493); lk picks -0.0442 (as trained -0.0277)
