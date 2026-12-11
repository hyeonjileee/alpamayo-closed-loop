#!/usr/bin/env python3
"""rear_probe.py with the 2 x 3 grid features (where in the rear images the car is) instead of the global average (D314 follow-up):
does keeping the position in the image help to see a closing follower? Randomised PCA (torch.pca_lowrank), few threads.
    OMP_NUM_THREADS=6 python -I rear_probe_grid.py -> appended to RESULT_rear_probe.md"""
import glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import rear_probe as RP  # noqa: E402
torch.set_num_threads(6)
R = pd.read_parquet(V + "rows_w05.parquet"); RE = np.load(V + "rear_w05.npz", allow_pickle=True)
rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in ("<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun") for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
rpos = {k: i for i, k in enumerate(RE["key"])}; ys, keep = [], []
for s, g in R.groupby("session_uuid"):
    if s not in rd: continue
    z = np.load(f"{rd[s]}/rollout_slim.npz")
    for r in g.itertuples(): ys.append(RP.rear_truth(z, int(r.t0_us))); keep.append(r.Index)
R = R.loc[keep].reset_index(drop=True); gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys])
near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
G = RE["grid"][[rpos[k] for k in R.key]].astype(np.float32)
def pcs(raw, n):
    X = torch.tensor(raw); mu = X.mean(0); U, S, Vt = torch.pca_lowrank(X - mu, q=n, center=False, niter=4); return ((X - mu) @ Vt).numpy().astype(np.float64)
sets = {"grid latest PCA 32": pcs(G[:, :, 0].reshape(len(G), -1), 32),
        "grid latest + 0.3 s change PCA 64": pcs(np.concatenate([G[:, :, 0].reshape(len(G), -1), (G[:, :, 0] - G[:, :, 3]).reshape(len(G), -1)], 1), 64)}
groups = R.scene_id.to_numpy(); u = np.unique(groups); np.random.default_rng(0).shuffle(u); out = []
for name, X in sets.items():
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); p1 = np.zeros(len(X)); p2 = np.zeros(len(X)); pg = np.zeros(len(X)); yg = np.clip(gap, 0, 40)
    for part in np.array_split(u, 5):
        te = np.isin(groups, part); tr = ~te
        w, b = RP.logit_fit(X[tr], near[tr], lam=10.0); p1[te] = X[te] @ w + b
        w, b = RP.logit_fit(X[tr], closing[tr], lam=10.0); p2[te] = X[te] @ w + b
        A = np.c_[X[tr], np.ones(tr.sum())]; wr = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ yg[tr]); pg[te] = np.c_[X[te], np.ones(te.sum())] @ wr
    r2 = 1 - ((pg - yg) ** 2).sum() / ((yg - yg.mean()) ** 2).sum()
    out.append(f"| {name} | {RP.auc(near, p1):.3f} | {RP.auc(closing, p2):.3f} | {r2:.3f} |")
with open(V + "RESULT_rear_probe.md", "a") as f:
    f.write("\nGrid features (2 x 3 average of ResNet18 layer4 per image, both rear cameras; same probes and folds):\n\n| inputs | AUC follower < 15 m | AUC closing follower | R^2 rear gap |\n|---|---|---|---|\n" + "\n".join(out) + "\n")
print("\n".join(out))
