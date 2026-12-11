#!/usr/bin/env python3
"""Does the rear-camera vector see the car behind? (D313 check before the value function relies on it.)
For every w05 decision tick: the truth from the logged actor boxes (rollout_slim; same definitions as hazard_data.py) - a box in the
lane band behind within 15 m, closing (rear TTC < 6 s), the rear gap - and how well it is predicted (5-fold CV by scene, logistic /
ridge in numpy) from: A ego kinematics only, B + scene vectors (front cameras, what the value function has without rear cameras),
C + rear-camera vector (ResNet18 PCA), D rear-camera vector alone. AUC / R^2 out of fold.
    python -I rear_probe.py -> RESULT_rear_probe.md"""
import glob, os, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import hazard_data as HD, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_rear_probe.md", "w").write("\n".join(OUT) + "\n")


def rear_truth(z, t):
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); yaw = np.unwrap(HD.yaw_of(z["ego_quat"].astype(float)))
    i = int(np.clip(np.searchsorted(et, t), 2, len(et) - 3)); h = np.array([np.cos(yaw[i]), np.sin(yaw[i])]); n = np.array([-h[1], h[0]])
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2)
    c = ex[i] + np.array([[h[0], -h[1]], [h[1], h[0]]]) @ off; vel = (ex[i + 2] - ex[i - 2]) / max((et[i + 2] - et[i - 2]) / 1e6, 1e-3)
    hl = z["ego_aabb"][0] / 2; best = (99.0, 0.0)
    for j in range(len(z["act_ids"])):
        k = z["act_idx"] == j; at = z["act_t"][k].astype(np.int64)
        if len(at) < 2 or t < at.min() or t > at.max(): continue
        o = np.argsort(at); at = at[o]; ax = z["act_xyz"][k][o][:, :2].astype(float)
        q = np.array([np.interp(t, at, ax[:, 0]), np.interp(t, at, ax[:, 1])]); d = q - c; dx, dy = d @ h, d @ n
        if dx < 0 and abs(dy) < HD.LANE:
            j0 = max(np.searchsorted(at, t) - 1, 0); j1 = min(j0 + 1, len(at) - 1)
            va = (ax[j1] - ax[j0]) / max((at[j1] - at[j0]) / 1e6, 1e-3) if j1 > j0 else np.zeros(2)
            gap = -dx - hl - z["act_dims"][j][0] / 2
            if gap < best[0]: best = (gap, float((va - vel) @ h))
    return best


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def logit_fit(X, y, lam=1.0, it=200):
    w = np.zeros(X.shape[1]); b = np.log(max(y.mean(), 1e-4) / max(1 - y.mean(), 1e-4))
    for _ in range(it):      # Newton steps on the L2-penalised log-likelihood
        p = 1 / (1 + np.exp(-(X @ w + b))); g = X.T @ (p - y) + lam * w; gb = (p - y).sum()
        Wt = p * (1 - p); H = X.T @ (X * Wt[:, None]) + lam * np.eye(X.shape[1]); w -= np.linalg.solve(H, g); b -= gb / max(Wt.sum(), 1e-6)
    return w, b


def main():
    R = pd.read_parquet(V + "rows_w05.parquet"); RE = np.load(V + "rear_w05.npz", allow_pickle=True)
    rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in ("<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun") for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    rpos = {k: i for i, k in enumerate(RE["key"])}; ys, keep = [], []
    for s, g in R.groupby("session_uuid"):
        if s not in rd: continue
        z = np.load(f"{rd[s]}/rollout_slim.npz")
        for r in g.itertuples():
            ys.append(rear_truth(z, int(r.t0_us))); keep.append(r.Index)
    R = R.loc[keep].reset_index(drop=True); gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys])
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    rear = RE["glob"][[rpos[k] for k in R.key]].astype(np.float64); raw = np.array([F.rear_raw(x) for x in rear])
    mu = raw.mean(0); U, S, Vt = np.linalg.svd(raw - mu, full_matrices=False); Xr = (raw - mu) @ Vt[:32].T
    # ego kinematics from the pack's ego poses: 16 points over the last 1.5 s in the t0 rig frame (as the model's ego history)
    Xk = []
    for pk, g in R.groupby("pack", sort=False):
        z = np.load(f"{pk}/scene.npz"); et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); yw = HD.yaw_of(z["ego_quat"].astype(float))
        for r in g.itertuples():
            ts = int(r.t0_us) - np.arange(15, -1, -1) * 100_000; i0 = int(np.clip(np.searchsorted(et, int(r.t0_us)), 0, len(et) - 1))
            q = np.column_stack([np.interp(ts, et, ex[:, 0]), np.interp(ts, et, ex[:, 1])]) - ex[i0]; c, sn = np.cos(yw[i0]), np.sin(yw[i0])
            Xk.append((r.Index, F.kinematics(np.column_stack([c * q[:, 0] + sn * q[:, 1], -sn * q[:, 0] + c * q[:, 1], np.zeros(16)]))))
    Xk = np.array([v for _, v in sorted(Xk, key=lambda t: t[0])])
    sets = {"A kinematics": Xk, "D rear vector": Xr, "C kinematics + rear": np.concatenate([Xk, Xr], 1)}
    say("# Rear-camera vector probe (w05 decisions, D313)")
    say(f"{len(R)} decisions; follower in lane within 15 m: {near.mean():.1%}; closing follower (TTC < 6 s): {closing.mean():.1%}")
    say(); say("| inputs | AUC follower < 15 m | AUC closing follower | R^2 rear gap (clipped 0-40 m) |"); say("|---|---|---|---|")
    groups = R.scene_id.to_numpy(); u = np.unique(groups); np.random.default_rng(0).shuffle(u)
    for name, X in sets.items():
        X = (X - X.mean(0)) / (X.std(0) + 1e-6); p1 = np.zeros(len(X)); p2 = np.zeros(len(X)); pg = np.zeros(len(X)); yg = np.clip(gap, 0, 40)
        for part in np.array_split(u, 5):
            te = np.isin(groups, part); tr = ~te
            w, b = logit_fit(X[tr], near[tr]); p1[te] = X[te] @ w + b
            w, b = logit_fit(X[tr], closing[tr]); p2[te] = X[te] @ w + b
            A = np.c_[X[tr], np.ones(tr.sum())]; wr = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ yg[tr]); pg[te] = np.c_[X[te], np.ones(te.sum())] @ wr
        r2 = 1 - ((pg - yg) ** 2).sum() / ((yg - yg.mean()) ** 2).sum()
        say(f"| {name} | {auc(near, p1):.3f} | {auc(closing, p2):.3f} | {r2:.3f} |")


if __name__ == "__main__":
    main()
