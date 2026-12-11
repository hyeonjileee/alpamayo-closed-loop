#!/usr/bin/env python3
"""Rear-camera vector: the latest frame's ResNet18 2 x 3 grid (deployed) vs + its change over 0.3 s (frame 0 - frame 3, motion: a closing
follower grows between frames), same size (PCA 32), on the w05 decisions (screening only, 441 scenes; to be confirmed on gcol). As
dino_test.py: 1. linear probe (follower within 15 m, closing follower TTC < 6 s, rear gap; 5 scene folds) 2. value function CV (5 seeds).
    python -I rear_motion_test.py -> RESULT_rear_motion.md"""
import glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import rear_probe as RP, vf_features as F, vf_train as T  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_rear_motion.md", "w").write("\n".join(OUT) + "\n")


def pcs(raw, n):
    mu = raw.mean(0); U, S, Vt = np.linalg.svd(raw - mu, full_matrices=False); return (raw - mu) @ Vt[:n].T


def variants(g):
    """g (n, 2 cams, 4 frames, 3072) -> per-camera blocks (n, 2, 1, d) that F.rear_raw flattens"""
    f0, f3 = g[:, :, 0], g[:, :, 3]
    return {"latest frame (deployed)": f0[:, :, None], "latest + change over 0.3 s": np.concatenate([f0, f0 - f3], -1)[:, :, None],
            "mean of 4 frames": g.mean(2)[:, :, None]}


def main():
    torch.set_num_threads(4)
    R = pd.read_parquet(V + "rows_w05.parquet"); RN = np.load(V + "rear_w05.npz", allow_pickle=True)
    rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in ("<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun") for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    ys, keep = [], []
    for s, g in R.groupby("session_uuid"):
        if s not in rd: continue
        z = np.load(f"{rd[s]}/rollout_slim.npz")
        for r in g.itertuples(): ys.append(RP.rear_truth(z, int(r.t0_us))); keep.append(r.Index)
    R = R.loc[keep].reset_index(drop=True); gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys])
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    pn = {k: i for i, k in enumerate(RN["key"])}; G = RN["grid"][[pn[k] for k in R.key]].astype(np.float64)
    say("# Rear-camera vector: latest frame vs + motion (w05 decisions, screening; ResNet18 layer4 2 x 3 grid, frames 0.1 s apart)")
    say(f"{len(R)} decisions; follower within 15 m {near.mean():.1%}, closing follower {closing.mean():.1%}")
    say(); say("## 1. Probe (5-fold by scene, linear, PCA 32)"); say("| features | AUC follower < 15 m | AUC closing follower | R^2 rear gap |"); say("|---|---|---|---|")
    groups = R.scene_id.to_numpy(); u = np.unique(groups); np.random.default_rng(0).shuffle(u)
    for name, blk in variants(G).items():
        raw = blk[:, :, 0].reshape(len(R), -1); X = pcs(raw, 32); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        p1 = np.zeros(len(X)); p2 = np.zeros(len(X)); pg = np.zeros(len(X)); yg = np.clip(gap, 0, 40)
        for part in np.array_split(u, 5):
            te = np.isin(groups, part); tr = ~te
            w, b = RP.logit_fit(X[tr], near[tr], lam=10.0); p1[te] = X[te] @ w + b
            w, b = RP.logit_fit(X[tr], closing[tr], lam=10.0); p2[te] = X[te] @ w + b
            A = np.c_[X[tr], np.ones(tr.sum())]; wr = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ yg[tr]); pg[te] = np.c_[X[te], np.ones(te.sum())] @ wr
        r2 = 1 - ((pg - yg) ** 2).sum() / ((yg - yg.mean()) ** 2).sum()
        say(f"| {name} | {RP.auc(near, p1):.3f} | {RP.auc(closing, p2):.3f} | {r2:.3f} |")
    d = T.build("w05"); cols = d["cols"]; jd = cols.index(("0.5|0.5", 1.0)); D = d["Y"] - d["Y"][:, [jd]]
    chosen = ["0.5|0.5", "2|2", "0.25|0.25", "0.25|2", "2|0.25"]; S5 = [i for i, c in enumerate(cols) if c[0] in chosen]; folds = list(T.group_folds(d["scene"], 5))
    say(); say("## 2. Value function (w05 labels before the 16:31 cost fix, default 0.5|0.5, 5 seeds; realized cost change ± SE, share changed)")
    say("| rear vector | margin 0.005 | margin 0.01 | margin 0.02 |"); say("|---|---|---|---|")
    Gd = RN["grid"][[pn[k] for k in d["L"].key]].astype(np.float32)
    for name in ("latest frame (deployed)", "mean of 4 frames"):
        d["rear"] = variants(Gd)[name].astype(np.float32); P = {}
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
