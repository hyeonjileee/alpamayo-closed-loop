#!/usr/bin/env python3
"""Encoder comparison for the time-aware heads, by the user's protocol (D356, 10-25 01:4x via <SRV>-75): one (encoder, group) per run, the encoder frozen, temporal_heads3's 0.4 s x 7 head (STHead, same targets, pos_weight on all rows,
dropout 0.1, weight decay 0.01), on each frame set (gcol, b1):
  - 5 scene folds (the same for every encoder and seed) x 2 seeds
  - in each fold 15 % of the training scenes are an inner validation; the head trains up to --emax epochs on the rest and after every epoch
    the inner-validation KEY AUC (mean of AUC near, fast vs slow, approaching vs receding) is recorded; E* = median over the folds of the
    best epoch; then each fold is retrained on ALL its training scenes for E* epochs -> out of fold
  - reported per seed and as mean (range): train (in-fold, 3,000 training sequences per fold) / inner validation (best epoch) / out of fold /
    gap (train - out of fold), for all sequence ends and for decision times; the single AUCs too
  - cross-set: trained on all of gcol for its E* -> all of b1, and b1 -> gcol (2 seeds); if it ranks the encoders differently from the out-of-
    fold scores, it decides (D356)
b1 sequence ends are thinned to every other 0.2 s end (decisions always kept). OOF (mean of the seeds) per set for the value function:
<out>_<group>_<set>_oof.npz (keys P_0.4x7 / P7); --final adds a head on all rows of both sets (seed 0, E* = the median of all) for the driver.
    python heads_cv.py --enc convnext_t --group rear --data /data/gcol /data/b1 --weights /data/weights --out /data/RESULT_cv_cnx_rear.md"""
import argparse, os, time
import numpy as np, pandas as pd, torch
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temporal_heads3 as TH, heads_common as HC  # noqa: E402

AGES = [0, 4, 8, 12, 16, 20, 24]
DEV = TH.DEV


def keyauc(T, P, rows):
    Y = T["Y"]; fs = (T["fast"] | T["slow"]) if "fast" in T else None
    a = [TH.auc(Y[rows, 0], P[rows, 0]), TH.auc(T["appr"][rows & (T["appr"] | T["rece"])], P[rows & (T["appr"] | T["rece"]), 4])]
    if fs is not None:
        a.append(TH.auc(T["fast"][rows & fs], P[rows & fs, 2]))
    a = [x for x in a if np.isfinite(x)]
    return float(np.mean(a)) if a else float("nan")


def single(T, P, rows):
    Y = T["Y"]; o = {"near": TH.auc(Y[rows, 0], P[rows, 0]), "appr_rec": TH.auc(T["appr"][rows & (T["appr"] | T["rece"])], P[rows & (T["appr"] | T["rece"]), 4])}
    if "fast" in T:
        fs = rows & (T["fast"] | T["slow"]); o["fast_slow"] = TH.auc(T["fast"][fs], P[fs, 2])
        if T["g"] == "front": w = rows & T["in30"]; o["lead_moving"] = TH.auc(T["mv"][w], P[w, 3])
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--enc", required=True); ap.add_argument("--layer", type=int, default=3); ap.add_argument("--group", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="gcol and b1 frame sets (one set only: no cross-set, e.g. side on b1)"); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--emax", type=int, default=12); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--final", action="store_true"); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    g = a.group; cams = TH.CAMS[g]; NC, CH = TH.CELLS[(a.enc, a.layer)]; say = lambda s="": TH.say(a.out, s)
    names = [os.path.basename(d.rstrip("/")) for d in a.data]; NS = len(a.data)
    # rows of both sets in one index space (one feature tensor)
    SEQ, KEYS, SETI, SC, DEC, TRS = [], [], [], [], [], []
    FRall = []
    for si, d in enumerate(a.data):
        f = pd.read_parquet(f"{d}/frames.parquet"); f["path"] = [os.path.join(d, x) for x in f.file]
        tr = pd.read_parquet(f"{d}/truth.parquet").drop_duplicates(["session", "t"]); de = pd.read_parquet(f"{d}/decisions.parquet")
        if a.limit:
            keep = f.session.drop_duplicates().iloc[:a.limit]; f = f[f.session.isin(keep)]; tr = tr[tr.session.isin(keep)]
        f = f[f.cam.isin(cams)].reset_index(drop=True); off = sum(len(x) for x in FRall); FRall.append(f)
        fpos = {(s, c, int(t)): off + i for i, (s, c, t) in enumerate(zip(f.session, f.cam, f.t))}
        dec = set(zip(de.session, de.t0.astype(np.int64))); scene = dict(zip(f.session, f.scene)); TRS.append(tr.set_index(["session", "t"]))
        for s, grp in tr.groupby("session"):
            ts = sorted(int(t) for t in grp.t)
            for j, t in enumerate(ts):
                if names[si] != "gcol" and (s, t) not in dec and j % 2: continue          # b1: every other 0.2 s end, decisions always
                ids = [[fpos.get((s, c, t - k * 100_000)) for k in AGES] for c in cams]
                if any(x is None for r in ids for x in r): continue
                SEQ.append(ids); KEYS.append((s, t)); SETI.append(si); SC.append(scene.get(s, s)); DEC.append((s, t) in dec)
    FR = pd.concat(FRall, ignore_index=True); seq = np.array(SEQ); used, inv = np.unique(seq, return_inverse=True); seq = inv.reshape(seq.shape)
    SETI, SC, DEC = np.array(SETI), np.array(SC), np.array(DEC); n = len(seq)
    t0 = time.time(); F = TH.encode(list(FR.path.iloc[used]), a.weights, a.layer, a.enc)
    say(f"# Heads by protocol D356: {a.enc} {'layer' if a.enc == 'resnet18' else 'stage'}{a.layer}, {g}, 0.4 s x 7 (sets " + " / ".join(f"{names[i]} {np.sum(SETI == i)}" for i in range(NS)) +
        f" sequences; {a.folds} scene folds x seeds {a.seeds}; epochs by inner-validation key AUC, cap {a.emax}; encoded {len(used)} frames in "
        f"{time.time() - t0:.0f} s, {F.numel() * 2 / 2 ** 30:.1f} GiB)")
    # targets per set (truth tables differ), then stacked in row order
    T = {}
    parts = []
    for si in range(NS):
        idx = np.flatnonzero(SETI == si); keys = [KEYS[i] for i in idx]; tz = TRS[si].loc[keys]
        parts.append((idx, HC.targets(g, tz, TRS[si], keys, AGES)))
    for k in parts[0][1]:
        if k == "g": T[k] = g; continue
        v0 = parts[0][1][k]
        if isinstance(v0, np.ndarray):
            out = np.zeros((n,) + v0.shape[1:], v0.dtype)
            for idx, Tp in parts: out[idx] = Tp[k]
            T[k] = out
        else:
            T[k] = v0
    Y, Mk, fa, fm = T["Y"], T["Mk"], T["fa"], T["fm"]
    Yd, Md, FAd, FMd = (torch.from_numpy(x).to(DEV) for x in (Y, Mk, fa, fm)); S = torch.from_numpy(seq).to(DEV); ages_t = torch.tensor([x / 10 for x in AGES], device=DEV)
    nb = TH.NB

    def train(rows, epochs, seed, val=None):
        torch.manual_seed(seed); model = TH.STHead(len(cams), TH.NOUT, ncell=NC, nch=CH).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        pw = torch.tensor([min((1 - float(Y[rows, i].mean())) / max(float(Y[rows, i].mean()), 1e-3), 20) for i in range(nb)], device=DEV)
        hist = []
        for ep in range(epochs):
            model.train(); perm = np.random.default_rng(1000 * seed + ep).permutation(rows)
            for b in range(0, len(perm), 32):
                ib = torch.from_numpy(perm[b:b + 32]).to(DEV); f = F[S[ib].reshape(-1)].reshape(len(ib), len(cams), len(AGES), NC, CH)
                o, fg = model(f, ages_t); y = Yd[ib]; m = Md[ib]
                lb = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :nb], y[:, :nb], pos_weight=pw, reduction="none") * m[:, :nb]).sum() / m[:, :nb].sum().clamp(min=1)
                lr_ = (torch.nn.functional.huber_loss(o[:, nb:], y[:, nb:], reduction="none", delta=0.25) * m[:, nb:]).sum() / m[:, nb:].sum().clamp(min=1)
                la = (torch.nn.functional.huber_loss(fg, FAd[ib], reduction="none", delta=0.25) * FMd[ib]).sum() / FMd[ib].sum().clamp(min=1)
                loss = lb + lr_ + 0.3 * la; opt.zero_grad(); loss.backward(); opt.step()
            if val is not None:
                vm = np.zeros(n, bool); vm[val] = True; hist.append(keyauc(T, pred(model, val, full=True), vm))
        return model, hist

    def pred(model, rows, full=False):
        model.eval(); P = np.zeros((n if full else len(rows), TH.NOUT))
        with torch.no_grad():
            for b in range(0, len(rows), 64):
                ib = torch.from_numpy(rows[b:b + 64]).to(DEV); f = F[S[ib].reshape(-1)].reshape(len(ib), len(cams), len(AGES), NC, CH)
                o = model(f, ages_t)[0].cpu().numpy()
                if full: P[rows[b:b + 64]] = o
                else: P[b:b + len(o)] = o
        return P

    estar, R = {}, {}
    for si in range(NS):
        rows_s = np.flatnonzero(SETI == si); u = np.unique(SC[rows_s]); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, a.folds)
        for seed in a.seeds:
            P = np.full((n, TH.NOUT), np.nan); PT = np.full((n, TH.NOUT), np.nan); best_ep, best_val = [], []
            for fi, part in enumerate(folds):
                te = rows_s[np.isin(SC[rows_s], part)]; tr = rows_s[~np.isin(SC[rows_s], part)]
                trs = np.unique(SC[tr]); np.random.default_rng(7 + fi).shuffle(trs); hv = np.isin(SC[tr], trs[:max(1, int(0.15 * len(trs)))])
                _, hist = train(tr[~hv], a.emax, seed, val=tr[hv]); hist = np.array(hist, float); ok = np.isfinite(hist).any()
                best_ep.append(int(np.nanargmax(hist)) + 1 if ok else a.emax); best_val.append(float(np.nanmax(hist)) if ok else float("nan"))
            E = max(1, int(np.median(best_ep))); estar[(si, seed)] = E
            for fi, part in enumerate(folds):
                te = rows_s[np.isin(SC[rows_s], part)]; tr = rows_s[~np.isin(SC[rows_s], part)]
                model, _ = train(tr, E, seed); P[te] = pred(model, te)
                sub = np.random.default_rng(fi).choice(tr, min(len(tr), 3000), replace=False); PT[sub] = pred(model, sub)
            R[(si, seed)] = dict(P=P, PT=PT, best_ep=best_ep, best_val=best_val, E=E)
            print(f"{g} {names[si]} seed {seed}: best epochs {best_ep} -> E* {E}", flush=True)
    # cross-set
    X = {}
    for si in (range(2) if NS == 2 else []):
        Esi = max(1, int(np.median([estar[(si, sd)] for sd in a.seeds]))); src = np.flatnonzero(SETI == si); dst = np.flatnonzero(SETI == 1 - si)
        for seed in a.seeds:
            model, _ = train(src, Esi, seed); X[(si, seed)] = pred(model, dst, full=True)
    # report
    say("\n| set | rows | seed | E* (best epochs per fold) | key AUC train | key AUC inner val | key AUC out of fold | gap train - OOF | OOF at decisions | cross-set (trained on the other set) at decisions |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for si in range(NS):
        rs = SETI == si; dm = rs & DEC
        for seed in a.seeds:
            r = R[(si, seed)]; okT = np.isfinite(r["PT"][:, 0]) & rs
            ktr, kval, koof, kdec = keyauc(T, np.nan_to_num(r["PT"]), okT), float(np.nanmean(r["best_val"])) if np.isfinite(r["best_val"]).any() else float("nan"), keyauc(T, np.nan_to_num(r["P"]), rs), keyauc(T, np.nan_to_num(r["P"]), dm)
            kx = keyauc(T, X[(1 - si, seed)], dm) if NS == 2 else float("nan")
            summ.setdefault(si, []).append((ktr, kval, koof, kdec, kx))
            say(f"| {names[si]} | {rs.sum()} | {seed} | {r['E']} ({r['best_ep']}) | {ktr:.3f} | {kval:.3f} | {koof:.3f} | {ktr - koof:+.3f} | {kdec:.3f} | {kx:.3f} |")
    for si in range(NS):
        v = np.array(summ[si]); mn, lo, hi = v.mean(0), v.min(0), v.max(0)
        say(f"| {names[si]} | | mean (range) | | {mn[0]:.3f} ({lo[0]:.3f}-{hi[0]:.3f}) | {mn[1]:.3f} ({lo[1]:.3f}-{hi[1]:.3f}) | {mn[2]:.3f} ({lo[2]:.3f}-{hi[2]:.3f}) | "
            f"{mn[0] - mn[2]:+.3f} | {mn[3]:.3f} ({lo[3]:.3f}-{hi[3]:.3f}) | {mn[4]:.3f} ({lo[4]:.3f}-{hi[4]:.3f}) |")
    say("\nsingle AUCs at decisions, mean of the seeds (out of fold | cross-set):")
    for si in range(NS):
        dm = (SETI == si) & DEC; Po = np.nanmean([R[(si, sd)]["P"] for sd in a.seeds], 0)
        Px = np.mean([X[(1 - si, sd)] for sd in a.seeds], 0) if NS == 2 else np.zeros_like(Po)
        so, sx = single(T, np.nan_to_num(Po), dm), single(T, Px, dm)
        say(f"- {names[si]}: " + ", ".join(f"{k} {so[k]:.3f} | {sx[k]:.3f}" if NS == 2 else f"{k} {so[k]:.3f}" for k in so))
        rows = np.flatnonzero(SETI == si)
        np.savez(a.out.replace(".md", f"_{g}_{names[si]}_oof.npz"), session=np.array([KEYS[i][0] for i in rows]), t=np.array([KEYS[i][1] for i in rows]),
                 **{"P_0.4x7": Po[rows], "P7": Po[rows]})
    say(f"\nSUMMARY {a.enc} {g}: OOF key AUC " + " / ".join(f"{names[i]} {np.mean([x[2] for x in summ[i]]):.3f}" for i in range(NS)) + "; at decisions "
        + " / ".join(f"{np.mean([x[3] for x in summ[i]]):.3f}" for i in range(NS)) + "; cross-set at decisions " + " / ".join(f"{np.mean([x[4] for x in summ[i]]):.3f}" for i in range(NS)))
    if a.final:
        Eall = max(1, int(np.median(list(estar.values())))); model, _ = train(np.arange(n), Eall, 0)
        torch.save({"state": model.state_dict(), "group": g, "cams": cams, "ages": [x / 10 for x in AGES], "layer": a.layer, "enc": a.enc, "nout": TH.NOUT,
                    "ncell": NC, "nch": CH, "epochs": Eall}, a.out.replace(".md", f"_{g}_final.pt"))
        say(f"final head: all {n} sequences, {Eall} epochs")


if __name__ == "__main__":
    main()
