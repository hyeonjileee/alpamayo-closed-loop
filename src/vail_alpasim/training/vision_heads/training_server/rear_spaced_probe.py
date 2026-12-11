#!/usr/bin/env python3
"""Spaced rear frames: does a 4-frame window with gaps let the rear head see the follower's speed, and does the fast
JPEG path (1/4-scale decode) keep the accuracy? On rear_spaced.py features (training scenes), rear truth from the slim tracks
(rear_probe.rear_truth), 5 scene folds, 3 seeds of the head MLP (as rear_head_test.py):
  latest frame | 4 frames 0.4 s apart | 4 frames 0.8 s apart  (frames concatenated, both cameras), path A (deployed decode) and B (fast)
Targets: follower within 15 m, closing follower (TTC < 6 s), gap, closing speed (followers within 40 m).
    python -I rear_spaced_probe.py --feats F.npz --rows R --roots ... --name N -> RESULT_rear_spaced_<N>.md"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import rear_head_test as RH, rear_probe as RP  # noqa: E402
OUT = []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feats", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--name", required=True); a = ap.parse_args(); torch.set_num_threads(6)
    say = lambda s="": (print(s, flush=True), OUT.append(s), open(V + f"RESULT_rear_spaced_{a.name}.md", "w").write("\n".join(OUT) + "\n"))
    Z = np.load(a.feats); R = pd.read_parquet(a.rows).set_index("key"); keys = list(Z["key"]); offs = list(Z["offs"])
    rd = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in a.roots for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    ys, keep = [], []
    for i, k in enumerate(keys):
        s = R.loc[k, "session_uuid"]
        if s not in rd or not Z["ok"][i].all(): continue        # all 6 frame times present (early decisions lack the 2.4 s-old frame)
        keep.append(i); ys.append((s, int(R.loc[k, "t0_us"])))
    cache = {}
    tr_ = []
    for s, t in ys:
        if s not in cache: cache[s] = np.load(f"{rd[s]}/rollout_slim.npz")
        tr_.append(RP.rear_truth(cache[s], t))
    keep = np.array(keep); gap = np.array([y[0] for y in tr_]); close = np.array([y[1] for y in tr_])
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    yg = np.clip(gap, 0, 40); yc = np.where(gap < 40, np.clip(close, -10, 10), 0.0); fm = gap < 40
    scene = np.array([R.loc[keys[i], "scene_id"] for i in keep]); n = len(keep)
    say(f"# Spaced rear frames ({a.name}: {n} decisions; follower < 15 m {near.mean():.1%}, closing follower {closing.mean():.1%}, followers within 40 m {fm.mean():.1%})")
    say("| frames | JPEG path | AUC follower < 15 m | AUC closing follower | R^2 gap | R^2 closing speed (< 40 m) | inputs |"); say("|---|---|---|---|---|---|---|")
    u = np.unique(scene); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 5)
    sel = {"latest frame": [0], "4 frames 0.4 s apart": [offs.index(o) for o in (0, 4, 8, 12)], "4 frames 0.8 s apart": [offs.index(o) for o in (0, 8, 16, 24)]}
    for path in ("A", "B"):
        G = Z[f"grid{path}"][keep].astype(np.float32)
        for name, idx in sel.items():
            X = G[:, :, idx].reshape(n, -1); P = np.zeros((n, 4))
            for part in folds:
                te = np.isin(scene, part); trm = ~te; Ytr = np.c_[near[trm], closing[trm], yg[trm], yc[trm]]; outs = []
                for sd in range(3):
                    net, mu, sdv = RH.head_fit(X[trm], Ytr, sd)
                    with torch.no_grad(): outs.append(net(torch.tensor((X[te] - mu) / sdv, dtype=torch.float32)).numpy())
                o = np.mean(outs, 0); P[te] = np.c_[o[:, 0], o[:, 1], o[:, 2] * 10.0, o[:, 3] * 3.0]
            r2 = lambda p, y, m: 1 - ((p - y) ** 2)[m].sum() / ((y[m] - y[m].mean()) ** 2).sum()
            say(f"| {name} | {path} | {RP.auc(near, P[:, 0]):.3f} | {RP.auc(closing, P[:, 1]):.3f} | {r2(P[:, 2], yg, np.ones(n, bool)):.3f} | {r2(P[:, 3], yc, fm):.3f} | {X.shape[1]} |")


if __name__ == "__main__":
    main()
