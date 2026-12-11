#!/usr/bin/env python3
"""Rear "head": instead of handing the value function 32 PCA dims of the rear ResNet18 grid,
learn the follower directly from the logged tracks (rear_probe.rear_truth: gap to the nearest follower in the lane band, its closing
speed) and hand over a few numbers. Here only the perception part, out of fold (5 scene folds), against the linear PCA-32 probe:
  linear   logistic / ridge on PCA 32 of the latest frame grid (the deployed rear block)
  ridge    the same on PCA 256 (17:2x: Newton on all 6,144 dims took > 20 min per fit)
  head     small MLP (latest grid + 4-frame mean, 12,288 -> 256 -> 64 -> 4: follower < 15 m, closing follower, gap, closing speed)
    python -I rear_head_test.py [--rows vf/rows_w05.parquet --rear vf/rear_w05.npz --roots ...] -> RESULT_rear_head_<name>.md"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import rear_probe as RP  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + f"RESULT_rear_head_{NAME[0]}.md", "w").write("\n".join(OUT) + "\n")


NAME = ["w05"]


def pcs(tr, te, n):
    mu = tr.mean(0); U, S, Vt = np.linalg.svd(tr - mu, full_matrices=False); return (tr - mu) @ Vt[:n].T, (te - mu) @ Vt[:n].T


def head_fit(Xtr, Ytr, seed, epochs=40):
    torch.manual_seed(seed); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-3
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(Xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, 64), torch.nn.GELU(), torch.nn.Linear(64, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Y = torch.tensor(Ytr, dtype=torch.float32); n = len(X)
    pw = torch.tensor([(1 - Ytr[:, 0].mean()) / max(Ytr[:, 0].mean(), 1e-3), (1 - Ytr[:, 1].mean()) / max(Ytr[:, 1].mean(), 1e-3)]).clamp(max=20.0)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for b in range(0, n, 128):
            ib = perm[b:b + 128]; o = net(X[ib]); y = Y[ib]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(o[:, :2], y[:, :2], pos_weight=pw) \
                + torch.nn.functional.huber_loss(o[:, 2], y[:, 2] / 10.0) + torch.nn.functional.huber_loss(o[:, 3], y[:, 3] / 3.0)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, mu, sd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", default=V + "rows_w05.parquet"); ap.add_argument("--rear", default=V + "rear_w05.npz")
    ap.add_argument("--roots", nargs="+", default=["<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun"]); ap.add_argument("--name", default="w05"); a = ap.parse_args()
    NAME[0] = a.name; torch.set_num_threads(6)
    R = pd.read_parquet(a.rows); RN = np.load(a.rear, allow_pickle=True)
    rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in a.roots for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    ys, keep = [], []
    for s, g in R.groupby("session_uuid"):
        if s not in rd: continue
        z = np.load(f"{rd[s]}/rollout_slim.npz")
        for r in g.itertuples(): ys.append(RP.rear_truth(z, int(r.t0_us))); keep.append(r.Index)
    R = R.loc[keep].reset_index(drop=True); gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys])
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    yg = np.clip(gap, 0, 40); yc = np.where(gap < 40, np.clip(close, -10, 10), 0.0)
    pn = {k: i for i, k in enumerate(RN["key"])}; G = RN["grid"][[pn[k] for k in R.key]].astype(np.float32)
    lat = G[:, :, 0].reshape(len(R), -1); full = np.concatenate([lat, G.mean(2).reshape(len(R), -1)], 1)
    say(f"# Rear head vs linear probe ({a.name}: {len(R)} decisions; follower < 15 m {near.mean():.1%}, closing follower {closing.mean():.1%})")
    say("| features / model | AUC follower < 15 m | AUC closing follower | R^2 gap | R^2 closing speed (follower < 40 m) |"); say("|---|---|---|---|---|")
    groups = R.scene_id.to_numpy(); u = np.unique(groups); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 5)
    res = {k: np.zeros((len(R), 4)) for k in ("linear PCA 32 (deployed)", "ridge, PCA 256 of the grid", "head MLP (latest + 4-frame mean)")}
    for part in folds:
        te = np.isin(groups, part); tr = ~te
        for name, (Xa, Xb) in (("linear PCA 32 (deployed)", pcs(lat[tr], lat[te], 32)), ("ridge, PCA 256 of the grid", pcs(lat[tr], lat[te], 256))):
            mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; A, B = (Xa - mu) / sd, (Xb - mu) / sd; lam = 10.0 if A.shape[1] <= 64 else 100.0
            w, b = RP.logit_fit(A, near[tr], lam=lam); res[name][te, 0] = B @ w + b
            w, b = RP.logit_fit(A, closing[tr], lam=lam); res[name][te, 1] = B @ w + b
            for c, y in ((2, yg), (3, yc)):
                A1 = np.c_[A, np.ones(len(A))]; wr = np.linalg.solve(A1.T @ A1 + (30 if lam == 10.0 else 300) * np.eye(A1.shape[1]), A1.T @ y[tr]); res[name][te, c] = np.c_[B, np.ones(len(B))] @ wr
        Ytr = np.c_[near[tr], closing[tr], yg[tr], yc[tr]]
        outs = []
        for sd_ in range(3):
            net, mu, sdv = head_fit(full[tr], Ytr, sd_)
            with torch.no_grad(): outs.append(net(torch.tensor((full[te] - mu) / sdv, dtype=torch.float32)).numpy())
        o = np.mean(outs, 0); res["head MLP (latest + 4-frame mean)"][te] = np.c_[o[:, 0], o[:, 1], o[:, 2] * 10.0, o[:, 3] * 3.0]
    r2 = lambda p, y, m=None: 1 - (((p - y) ** 2)[m].sum() / ((y[m] - y[m].mean()) ** 2).sum()) if m is not None else 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    fm = gap < 40
    for name, p in res.items():
        say(f"| {name} | {RP.auc(near, p[:, 0]):.3f} | {RP.auc(closing, p[:, 1]):.3f} | {r2(p[:, 2], yg):.3f} | {r2(p[:, 3], yc, fm):.3f} |")


if __name__ == "__main__":
    main()
