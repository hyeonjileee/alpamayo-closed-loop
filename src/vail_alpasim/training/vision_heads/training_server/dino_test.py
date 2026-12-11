#!/usr/bin/env python3
"""ResNet18 vs DINOv2-small for the rear-camera vector (D325 test). On the w05 decisions:
  1. probe (as rear_probe.py): follower in the lane band within 15 m, closing follower (TTC < 6 s), rear gap - from PCA 32 of each feature
  2. value function (as vf_train.py, 5 seeds, 5 scene-grouped folds): the rear block filled with each encoder's grid (PCA 32)
    python -I dino_test.py -> RESULT_dino_test.md"""
import glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import rear_probe as RP, vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_dino_test.md", "w").write("\n".join(OUT) + "\n")


def pcs(raw, n):
    mu = raw.mean(0); U, S, Vt = np.linalg.svd(raw - mu, full_matrices=False); return (raw - mu) @ Vt[:n].T


def main():
    torch.set_num_threads(4)
    R = pd.read_parquet(V + "rows_w05.parquet"); RN = np.load(V + "rear_w05.npz", allow_pickle=True); DN = np.load(V + "rear_dino_w05.npz", allow_pickle=True)
    rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in ("<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun") for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    ys, keep = [], []
    for s, g in R.groupby("session_uuid"):
        if s not in rd: continue
        z = np.load(f"{rd[s]}/rollout_slim.npz")
        for r in g.itertuples(): ys.append(RP.rear_truth(z, int(r.t0_us))); keep.append(r.Index)
    R = R.loc[keep].reset_index(drop=True); gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys])
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    pn = {k: i for i, k in enumerate(RN["key"])}; pd_ = {k: i for i, k in enumerate(DN["key"])}
    res_grid = RN["grid"][[pn[k] for k in R.key]][:, :, 0].reshape(len(R), -1).astype(np.float64)
    dino_grid = DN["grid"][[pd_[k] for k in R.key]][:, :, 0].reshape(len(R), -1).astype(np.float64)
    dino_cls = DN["cls"][[pd_[k] for k in R.key]].reshape(len(R), -1).astype(np.float64)
    say("# Rear-camera encoder: ResNet18 vs DINOv2-small (w05 decisions)")
    say(f"{len(R)} decisions; follower within 15 m {near.mean():.1%}, closing follower {closing.mean():.1%}")
    say(); say("## 1. Probe (5-fold by scene, linear)"); say("| features (PCA 32) | AUC follower < 15 m | AUC closing follower | R^2 rear gap |"); say("|---|---|---|---|")
    groups = R.scene_id.to_numpy(); u = np.unique(groups); np.random.default_rng(0).shuffle(u)
    for name, raw in (("ResNet18 2x3 grid", res_grid), ("DINOv2-small 2x3 grid", dino_grid), ("DINOv2-small CLS", dino_cls)):
        X = pcs(raw, 32); X = (X - X.mean(0)) / (X.std(0) + 1e-6); p1 = np.zeros(len(X)); p2 = np.zeros(len(X)); pg = np.zeros(len(X)); yg = np.clip(gap, 0, 40)
        for part in np.array_split(u, 5):
            te = np.isin(groups, part); tr = ~te
            w, b = RP.logit_fit(X[tr], near[tr], lam=10.0); p1[te] = X[te] @ w + b
            w, b = RP.logit_fit(X[tr], closing[tr], lam=10.0); p2[te] = X[te] @ w + b
            A = np.c_[X[tr], np.ones(tr.sum())]; wr = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ yg[tr]); pg[te] = np.c_[X[te], np.ones(te.sum())] @ wr
        r2 = 1 - ((pg - yg) ** 2).sum() / ((yg - yg.mean()) ** 2).sum()
        say(f"| {name} | {RP.auc(near, p1):.3f} | {RP.auc(closing, p2):.3f} | {r2:.3f} |")
    # 2. value function with each rear encoder
    d = T.build("w05"); cols = d["cols"]; jd = cols.index(("0.5|0.5", 1.0)); D = d["Y"] - d["Y"][:, [jd]]
    chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]; folds = list(T.group_folds(d["scene"], 5))
    say(); say("## 2. Value function (w05, default 0.5|0.5, 5 seeds; realized cost change ± SE, share changed)"); say("| rear encoder | margin 0.005 | margin 0.01 | margin 0.02 |"); say("|---|---|---|---|")
    rear_res = d["rear"]; dd = DN["grid"][[pd_[k] for k in d["L"].key]].astype(np.float32)
    for name, rear in (("ResNet18", rear_res), ("DINOv2-small", dd)):
        d["rear"] = rear; P = {}
        P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
        P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
        X = T.inputs(d, P, None); oof = np.zeros_like(D)
        for tr, te in folds:
            oof[te] = np.mean([T.predict(T.fit(X[tr], D[tr], sd), X[te]) for sd in range(5)], 0)
        out = []
        for m in (0.005, 0.01, 0.02):
            p = oof[:, S5] - oof[:, [jd]]; p[:, S5.index(jd)] = 0.0; j = np.array(S5)[p.argmin(1)]; j[p.min(1) > -m] = jd
            g = D[np.arange(len(D)), j]; out.append(f"{g.mean():+.4f} ± {g.std() / np.sqrt(len(g)):.4f} ({np.mean(j != jd):.0%})")
        say(f"| {name} | " + " | ".join(out) + " |")


if __name__ == "__main__":
    main()
