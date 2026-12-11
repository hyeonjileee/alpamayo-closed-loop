#!/usr/bin/env python3
"""[v2, <SRV>-f5 after D323: lateral model with curvature ahead] Event-risk models for the value-function criterion (D314). From vf/hazard_rows.parquet (G1 225 closed-loop drives, every 0.5 s):
P(event within H s | state now) for front collision, rear-end hit, side collision and lateral exit (corridor / offroad), as small
logistic models on monotone transforms of the state (so they can be evaluated at a candidate's 3.2 s end state), checked against a
gradient-boosted model on the same inputs (how much a richer model would add) with 5-fold scene-grouped CV: AUC, average precision,
Brier, and calibration by risk decile. Writes the coefficients (vf/hazard_models_v2.json) and RESULT_hazard_v2.md.
    python -I hazard_fit.py"""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
import sys
sys.path.insert(0, "<SFT_ROOT>/analysis/qsel/gate/vf/")
from hazard_feats_v2 import feats
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_hazard_v2.md", "w").write("\n".join(OUT) + "\n")


def main():
    D = pd.read_feather(V + "hazard_rows_v2.feather"); F = feats(D); groups = D.scene.to_numpy()
    part = (D.passed & (D.score < 0.999)).astype(int)
    for H in (3, 5, 8): D[f"ev_partial_{H}"] = part          # drive-level: the same label for every H   # feather copy: the conda env with sklearn cannot read this parquet
    say("# Event-risk models for the value-function criterion (D314)")
    say(f"{len(D)} states (every 0.5 s of {D.groupby(['run', 'scene']).ngroups} scored G1 225 drives, runs {sorted(D.run.unique())}); 5-fold CV grouped by scene")
    say(); say("| event | H | positives | AUC logistic | AUC boosted | AP logistic | AP boosted | Brier logistic | base rate |")
    say("|---|---|---|---|---|---|---|---|---|")
    models = {}
    for ev, X in F.items():
        for H in (3, 5, 8):
            y = D[f"ev_{ev}_{H}"].to_numpy(); pl = np.zeros(len(y)); pb = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, groups):
                lr = LogisticRegression(C=1.0, max_iter=2000).fit(X.iloc[tr], y[tr]); pl[te] = lr.predict_proba(X.iloc[te])[:, 1]
                gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15).fit(X.iloc[tr], y[tr]); pb[te] = gb.predict_proba(X.iloc[te])[:, 1]
            say(f"| {ev} | {H} s | {int(y.sum())} | {roc_auc_score(y, pl):.3f} | {roc_auc_score(y, pb):.3f} | {average_precision_score(y, pl):.3f} | "
                f"{average_precision_score(y, pb):.3f} | {brier_score_loss(y, pl):.4f} | {y.mean():.4f} |")
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
            models[f"{ev}_{H}"] = {"features": list(X.columns), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
            if H == 5:
                q = pd.qcut(pl, 10, labels=False, duplicates="drop")
                cal = pd.DataFrame({"q": q, "p": pl, "y": y}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
                models[f"{ev}_{H}"]["calibration"] = cal.round(4).to_dict("list")
    pp = D[part == 1].drop_duplicates(["run", "scene"])
    models["loss"] = {"partial_mean_loss": float(1 - pp.score.mean()), "partial_drives": int(len(pp)),
                      "rule": "at-fault collision / offroad / corridor exit -> score 0; rear-end -> min(progress / 0.8, 1); else min(progress / 0.8, 1)"}
    say(); say(f"partial passes: {len(pp)} drives, mean score {pp.score.mean():.3f} (loss {1 - pp.score.mean():.3f} each)")
    json.dump(models, open(V + "hazard_models_v2.json", "w"), indent=1)
    say(); say("Calibration (H = 5 s, logistic, out of fold): predicted vs observed rate by risk decile")
    for ev in F:
        c = models[f"{ev}_5"]["calibration"]
        say(f"- {ev}: " + ", ".join(f"{p:.3f}/{o:.3f}" for p, o in zip(c["p"], c["y"])))
    say(); say("Coefficients (H = 5 s, all data): " + "; ".join(f"{ev}: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(models[f'{ev}_5']['features'], models[f'{ev}_5']['coef'])) for ev in F))


if __name__ == "__main__":
    main()
