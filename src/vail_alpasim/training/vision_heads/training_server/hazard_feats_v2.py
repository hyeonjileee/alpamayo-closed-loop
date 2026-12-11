"""v2 state transforms (<SRV>-f5 after D323): hazard_feats.feats + the human path's curvature ahead and the lateral acceleration it asks
at the current speed, for the lateral-exit model (turn entries faster than the human push the car outward)."""
import numpy as np, pandas as pd
import hazard_feats as H1


def feats(D):
    F = H1.feats(D)
    c = lambda x, lo, hi: np.clip(x, lo, hi)
    F["lat"] = F["lat"].assign(turn10=c(np.abs(D.turn_10), 0, 1.5), turn25=c(np.abs(D.turn_25), 0, 2.0),
                               latacc10=c(D.latacc_10, 0, 8) / 2, latacc25=c(D.latacc_25, 0, 8) / 2)
    return F
