#!/usr/bin/env python3
"""Time-aware rear / front heads, redo with metric depth (D345).
Per frame: the Depth Anything V2 Metric map (depth_frames.py, 63 x 112, metres) min-pooled to 7 x 14 cells (the nearest thing in each
cell). Sequences end at EVERY 0.4 s frame time with 2.4 s of history (not only at decisions: ~4x the data). Per cell, from the frame ages
(explicit seconds): the depth now, the least-squares slope over the 7 frames (2.4 s) and over the last 3 (0.8 s). Heads (MLP, 5 scene
folds, 3 seeds, CPU) on:
  depth now only | depth now + slopes (time-aware)
Targets at the sequence end: rear - follower < 15 m, closing follower (TTC < 6 s), gap, closing speed (followers < 40 m), FAST vs SLOW
approach (followers < 30 m: closing > 2 m/s vs 0-1 m/s); front - lead < 20 m, closing lead (TTC < 4 s), gap, closing speed (leads < 60 m),
lead moving (> 1 m/s, leads < 30 m), FAST vs SLOW approach as rear. Scored on all sequences and on the decision-time ones.
    python -I temporal_depth.py --data <SFT_ROOT>/vf_frames/gcol --depth <SFT_ROOT>/vf_frames/gcol_depth.npz -> RESULT_temporal_depth.md"""
import argparse
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov"); FRONT = ("camera_front_wide_120fov",)
STEP = 400_000; K = 7; GH, GW = 7, 14
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_temporal_depth.md", "w").write("\n".join(OUT) + "\n")


def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")


def r2(p, y, m):
    return float(1 - ((p - y)[m] ** 2).sum() / max(((y[m] - y[m].mean()) ** 2).sum(), 1e-9)) if m.sum() > 2 else float("nan")


def fit_predict(Xtr, Ytr, Mtr, Xte, nb, seed, epochs=40):
    torch.manual_seed(seed); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-3
    net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(Xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 64), torch.nn.GELU(), torch.nn.Linear(64, Ytr.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Ytr, dtype=torch.float32); Mt = torch.tensor(Mtr, dtype=torch.float32)
    pw = torch.tensor([(1 - Ytr[:, i].mean()) / max(Ytr[:, i].mean(), 1e-3) for i in range(nb)]).clamp(max=20)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 256):
            ib = perm[b:b + 256]; o = net(Xt[ib]); m = Mt[ib]
            lb = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :nb], Yt[ib, :nb], pos_weight=pw, reduction="none") * m[:, :nb]).sum() / m[:, :nb].sum().clamp(min=1)
            lr_ = (torch.nn.functional.huber_loss(o[:, nb:], Yt[ib, nb:], reduction="none", delta=0.25) * m[:, nb:]).sum() / m[:, nb:].sum().clamp(min=1)
            loss = lb + lr_; opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(torch.tensor((Xte - mu) / sd, dtype=torch.float32)).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--depth", required=True); a = ap.parse_args(); torch.set_num_threads(16)
    Z = np.load(a.depth, allow_pickle=True); dep = Z["depth"]; dpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(Z["session"], Z["cam"], Z["t"]))}
    TR = pd.read_parquet(f"{a.data}/truth.parquet").drop_duplicates(["session", "t"]).set_index(["session", "t"]); DE = pd.read_parquet(f"{a.data}/decisions.parquet")
    scene_of = dict(zip(DE.session, DE.scene)); dec_t = set(zip(DE.session, DE.t0.astype(np.int64)))
    # min-pooled cell depth per frame
    cells = torch.nn.functional.max_pool2d(-torch.tensor(dep.astype(np.float32))[:, None], kernel_size=(9, 8))[:, 0].neg().reshape(len(dep), -1).numpy()   # 7 x 14
    cells = np.clip(cells, 0.5, 80.0)
    ages = np.arange(K) * 0.4; A = np.c_[ages, np.ones(K)]; A3 = np.c_[ages[:3], np.ones(3)]
    P7 = np.linalg.pinv(A); P3 = np.linalg.pinv(A3)          # slope rows: d(depth)/d(age); approaching -> depth smaller now -> slope > 0
    seqs = {"rear": [], "front": []}
    for s, g in TR.reset_index().groupby("session"):
        ts = set(int(t) for t in g.t)
        for t in sorted(ts):
            if not all(t - k * STEP in ts for k in range(K)): continue
            for gname, cams in (("rear", REAR), ("front", FRONT)):
                rows = [[dpos.get((s, c, t - k * STEP)) for k in range(K)] for c in cams]
                if any(x is None for r in rows for x in r): continue
                seqs[gname].append((s, t, rows))
    for gname, cams in (("rear", REAR), ("front", FRONT)):
        S = seqs[gname]; n = len(S)
        cur = np.stack([np.concatenate([cells[r[0]] for r in rows]) for _, _, rows in S])
        sl7 = np.stack([np.concatenate([(P7[0] @ cells[r]) for r in rows]) for _, _, rows in S])
        sl3 = np.stack([np.concatenate([(P3[0] @ cells[r[:3]]) for r in rows]) for _, _, rows in S])
        tz = TR.loc[[(s, t) for s, t, _ in S]]; gap = tz[f"{gname}_gap"].to_numpy(float); close = tz[f"{gname}_close"].to_numpy(float)
        scene = np.array([scene_of.get(s, s) for s, _, _ in S]); isdec = np.array([(s, t) in dec_t for s, t, _ in S])
        if gname == "rear":
            near_m, ttc_m, gclip, sclip = 15.0, 6.0, 40.0, 10.0; moving = None
        else:
            near_m, ttc_m, gclip, sclip = 20.0, 4.0, 60.0, 15.0; moving = (tz.front_speed.to_numpy(float) > 1.0)
        near = gap < near_m; closing = (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < ttc_m); in30 = gap < 30
        fast = in30 & (close > 2.0); slow = in30 & (close > 0.0) & (close < 1.0); fs_m = fast | slow
        Y = np.c_[near, closing, fast, np.clip(gap, 0, gclip) / 10, np.where(gap < gclip, np.clip(close, -sclip, sclip), 0) / 3].astype(np.float32)
        M = np.c_[np.ones(n), np.ones(n), fs_m, np.ones(n), gap < gclip].astype(np.float32)
        say(f"\n## {gname}: {n} sequences (decision-time {isdec.sum()}), {len(set(scene))} scenes; near {near.mean():.1%}, closing {closing.mean():.1%}, within 30 m {in30.mean():.1%} (fast {fast.sum()}, slow {slow.sum()})")
        say("| inputs | set | AUC near | AUC closing | AUC fast vs slow | R^2 gap | R^2 closing speed | AUC lead moving |"); say("|---|---|---|---|---|---|---|---|")
        u = np.unique(scene); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 5)
        for iname, X in (("depth now only", np.log(cur)), ("depth now + slopes 2.4 s / 0.8 s (time-aware)", np.c_[np.log(cur), sl7, sl3])):
            P = np.zeros((n, Y.shape[1]))
            for part in folds:
                te = np.isin(scene, part); tr = ~te
                P[te] = np.mean([fit_predict(X[tr], Y[tr], M[tr], X[te], 3, sd) for sd in range(3)], 0)
            for setname, sm in (("all", np.ones(n, bool)), ("decision times", isdec)):
                mv = auc(moving[sm & in30], (tz.ego_speed.to_numpy(float) - P[:, 4] * 3)[sm & in30]) if moving is not None else float("nan")
                say(f"| {iname} | {setname} | {auc(near[sm], P[sm, 0]):.3f} | {auc(closing[sm], P[sm, 1]):.3f} | {auc(fast[sm & fs_m], P[sm & fs_m, 2]):.3f} | "
                    f"{r2(P[:, 3] * 10, np.clip(gap, 0, gclip), sm):.3f} | {r2(P[:, 4] * 3, np.where(gap < gclip, np.clip(close, -sclip, sclip), 0), sm & (gap < gclip)):.3f} | {mv:.3f} |")


if __name__ == "__main__":
    main()
