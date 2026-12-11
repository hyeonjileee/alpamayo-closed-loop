"""State transforms of the event-risk models (D314), shared by hazard_fit.py (fit, conda env with sklearn) and cand_outcomes.py
(candidate end states, alpasim env)."""
import numpy as np, pandas as pd


def feats(D):
    c = lambda x, lo, hi: np.clip(x, lo, hi)
    lead = (D.lead_gap < 99).astype(float); rear = (D.rear_gap < 99).astype(float)
    return {
        "front": pd.DataFrame({"inv_ttc": c(1 / np.maximum(D.lead_ttc, 0.1), 0, 3), "inv_hw": c(1 / np.maximum(D.lead_headway, 0.1), 0, 5) * lead,
                               "gap": c(D.lead_gap, -2, 60) / 60 * lead, "close": c(D.lead_close, -10, 15) * lead, "lead": lead,
                               "v": D.v / 10, "a": c(D.a, -5, 5)}),
        "rear": pd.DataFrame({"inv_ttc": c(1 / np.maximum(D.rear_ttc, 0.1), 0, 3), "gap": c(D.rear_gap, -2, 60) / 60 * rear,
                              "close": c(D.rear_close, -10, 15) * rear, "rear": rear, "lag": c(D.lag, -40, 40) / 10,
                              "behind": c(-D.lag, 0, 40) / 10, "v": D.v / 10, "slow": c(D.v_gt - D.v, -10, 10), "a": c(D.a, -5, 5)}),
        "side": pd.DataFrame({"side_gap": c(D.side_gap, -1, 9), "near": c(D.n_near, 0, 30) / 10, "alat": np.abs(D.lat).clip(0, 5),
                              "v": D.v / 10, "alatv": np.abs(D.lat_v).clip(0, 3)}),
        "lat": pd.DataFrame({"alat": np.abs(D.lat).clip(0, 6), "alat2": np.abs(D.lat).clip(0, 6) ** 2, "away": (np.sign(D.lat) * D.lat_v).clip(-3, 3),
                             "ahead": np.abs(D.head_err).clip(0, 1), "v": D.v / 10}),
        # pace: the drive ends without a terminal event but under 80 % progress (score < 1); a drive-level label at every state
        "partial": pd.DataFrame({"lag": c(D.lag, -40, 40) / 10, "behind": c(-D.lag, 0, 40) / 10, "slow": c(D.v_gt - D.v, -10, 10),
                                 "v": D.v / 10, "vgt": D.v_gt / 10, "prog": c(D.prog, 0, 1), "t": D.t_rel / 10, "stop": (D.v < 0.5).astype(float)})}
