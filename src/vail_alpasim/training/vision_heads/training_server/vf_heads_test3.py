#!/usr/bin/env python3
"""Value function: which inputs and candidates make the best picks in open loop (v3 of the heads test; D349). On g2 (= gcol + b1), out of fold (5 scene folds x 3 seeds, the same folds for all):
  A      pairs x 3 k                                   B      A + geometric candidates lk / go / ts
  AH     A + time-aware heads                          BH     B + time-aware heads
  BHnolk BH without lk                                 BL     B + latest-frame heads (what the time axis adds)
Heads = the out-of-fold outputs of temporal_heads3 (rear / front / side_left / side_right, 7 each + a 'missing' flag per group; side
exists on b1 only). Rules Pareto / lambda 0.02 / 0.05 x margins 0.005 / 0.01. One criterion: the realized cost change vs Q3 (lower is
better). For reference only: vs A, decisions with a lead / follower within 30 m, picks moving > 0.3 m toward an occupied side lane, and
go precision (a picked go was truly cheaper than Q3 and not farther from the human) / recall (go truly better by > 0.005 and not farther
from the human, and picked) - the human's own move decides, so moving up behind a standing lead (red light) counts as right when it is.
    fit:  python -I vf_heads_test3.py --tag g2 --geo geo_gcol.parquet geo_b1.parquet --heads F [F ...] --hkey P7 --variant BH
    eval: python -I vf_heads_test3.py --tag g2 --geo geo_gcol.parquet geo_b1.parquet --eval --truth DIR [DIR ...]
    final (the driver's model, all decisions): ... --variant BH --heads F [F ...] --hkey P7 --final --lam 0.05
      -> vf_model_<tag>_<variant>.npz (format of vf_train_geo.py + heads_* entries: the driver appends the 32 head inputs last)"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T, vf_train_geo as VG  # noqa: E402
GROUPS = ("rear", "front", "side_left", "side_right"); NH = 7
VARIANTS = ("A", "AH", "B", "BH", "BHnolk", "BL", "K", "KH")
HEAD_COLS = list(range(NH))   # --heads-cls: only the 5 classification outputs (+ flag); the gap / closing-speed regressions had R^2 < 0 on gcol
# K / KH (10-25 01:1x, from the vfg1p scene analysis: its gains came from k 1.05 picks, its 3 lateral exits followed pair switches during
# lateral manoeuvres): only Q3's own plan re-timed (q3 x k 0.95 / 1 / 1.05), without / with the heads
COOLDOWN = 3       # the closed-loop driver keeps the default for 3 decisions after a switch (vfg1 / vfg1p de facto, ctx_h explicitly)
if not os.path.exists("/.dockerenv") and os.environ.get("CUDA_VISIBLE_DEVICES") is None:
    T.DEV = "cpu"  # on this host only with an explicit CUDA_VISIBLE_DEVICES (the collections own the local GPUs; review 10-25)


def nframes(key):
    """frames of a head output key: P1 / P_T1 -> 1, P7 / P_0.4x7 -> 7, P13 / P_0.2x13 -> 13, P_EF0+0.4 -> 2"""
    k = key[2:] if key.startswith("P_") else key[1:]
    return len(k[2:].split("+")) if k.startswith("EF") else (1 if k in ("1", "T1") else int(k.split("x")[-1]) if "x" in k else int(k))
OUT = []


def say(tag, s=""):
    print(s, flush=True); OUT.append(s); open(V + f"RESULT_vf_heads3_{tag}.md", "w").write("\n".join(OUT) + "\n")


def fit_reg(X, D, M, seed, epochs=60, hidden=(256, 128), drop=0.1, wd=1e-4):
    """vf_train_geo.fit_masked with the MLP size / dropout / weight decay as arguments (same saved layout: 3 linear layers)"""
    torch.manual_seed(seed); n, C, f = X.shape; H = 1 if D.ndim == 2 else D.shape[-1]; dev = T.DEV
    mu = X.reshape(-1, f).mean(0); sd = X.reshape(-1, f).std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(f, hidden[0]), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden[0], hidden[1]), torch.nn.GELU(),
                              torch.nn.Dropout(drop), torch.nn.Linear(hidden[1], H)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    Dn = D if D.ndim == 3 else D[..., None]; Mn = np.broadcast_to(M[..., None], Dn.shape) & np.isfinite(Dn)
    sc = np.array([1.0] + [float(np.nanstd(np.where(Mn[..., h], Dn[..., h], np.nan)) / max(np.nanstd(np.where(Mn[..., 0], Dn[..., 0], np.nan)), 1e-9)) for h in range(1, H)])
    Xt = torch.tensor((X - mu) / sd, device=dev); Dt = torch.tensor(np.nan_to_num(Dn / sc), dtype=torch.float32, device=dev); Mt = torch.tensor(Mn, dtype=torch.float32, device=dev)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n, device=dev)
        for b in range(0, n, 64):
            ib = perm[b:b + 64]; pred = net(Xt[ib])
            l = torch.nn.functional.huber_loss(pred, Dt[ib], delta=0.1, reduction="none") * Mt[ib]
            loss = l.sum() / Mt[ib].sum().clamp(min=1.0); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); net.head_scale = sc
    return _strip(net), mu, sd


def _strip(net):
    """the saved layout expects Linear layers at indices 0 / 3 / 5 (vf_train_geo.fit_masked): drop the 2nd dropout, keep head_scale"""
    s = torch.nn.Sequential(net[0], net[1], net[2], net[3], net[4], net[6]).cpu(); s.head_scale = net.head_scale; s.eval()
    return s


def heads_matrix(keys, files, hkey):
    """per decision: 7 head outputs + a missing flag per group (later files override earlier ones)"""
    HF = {}
    for f in files:
        g = next((x for x in GROUPS if f.endswith(f"_{x}_oof.npz")), None)
        if g is None: continue
        z = np.load(f, allow_pickle=True)
        if hkey not in z.files: print(f"{f}: no {hkey}", flush=True); continue
        P = z[hkey]; HF.setdefault(g, {}).update({(str(s), int(t)): P[i] for i, (s, t) in enumerate(zip(z["session"], z["t"]))})
    if not files: raise SystemExit("heads: no OOF file matched")
    H = np.zeros((len(keys), len(GROUPS) * (NH + 1)), np.float32)
    for gi, g in enumerate(GROUPS):
        o = gi * (NH + 1)
        for i, k in enumerate(keys):
            v = HF.get(g, {}).get(k)
            if v is None: H[i, o + NH] = 1.0
            else: H[i, o:o + min(len(v), NH)] = v[:NH]
    return H, {g: float(np.mean(H[:, gi * (NH + 1) + NH] == 0)) for gi, g in enumerate(GROUPS)}


def data(tag, geos):
    gp = V + f"geo_{tag}.parquet"
    if not os.path.exists(gp):
        pd.concat([pd.read_parquet(g if g.startswith("/") else V + g) for g in geos], ignore_index=True).to_parquet(gp, index=False)
    VG.TAG[0] = tag + "_h3"; d = VG.build_geo(tag, gp)
    keys = [(str(s_), int(t_)) for s_, t_ in zip(d["sess"], d["t0"].astype(np.int64))]
    cols = d["cols"]; jd = cols.index(T.DEFAULT)
    D = d["Y"] - d["Y"][:, [jd]]; GTv = d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"]); GD = GTv - GTv[:, [jd]]
    return d, keys, cols, jd, D, GD


def subsets(d, cols, C):
    chosen, _, _ = T.choose_pairs(d["Y"][:, :C - 9], cols[:C - 9], d["pairs"][:-3])
    SA = [i for i, c in enumerate(cols) if c[0] in chosen]; geo = [i for i, c in enumerate(cols) if c[0] in VG.TYPES]
    SK = [i for i, c in enumerate(cols) if c[0] == T.DEFAULT[0]]
    return chosen, {"A": SA, "AH": SA, "B": SA + geo, "BH": SA + geo, "BHnolk": SA + [i for i in geo if cols[i][0] != "lk"], "BL": SA + geo, "K": SK, "KH": SK}


def fit(a):
    d, keys, cols, jd, D, GD = data(a.tag, a.geo); n = len(D); avail = d["avail"]; torch.set_num_threads(8); hdim = 0
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(r) for r in d["rear"]]), 32)
    for blk in a.drop:      # 10-25 07:3x: a zeroed projection makes the block (now and
        # in the 3-decision history) a constant 0, which the driver zeroes too (constant training inputs), so a final model stays loadable
        if blk == "scene": P["scene_p"] = np.zeros_like(P["scene_p"]); P["scene_c"] = np.zeros_like(P["scene_c"])
        elif blk == "rear": P["rear"] = np.zeros_like(P["rear"])
        else: raise SystemExit(f"--drop: unknown block {blk} (scene / rear)")
    X = T.inputs(d, P, None); C = X.shape[1]; chosen, S = subsets(d, cols, C); S = S[a.variant]
    if a.variant in ("AH", "BH", "BHnolk", "BL", "KH"):
        files = [f for h in a.heads for f in sorted(glob.glob(h))]
        H, cov = heads_matrix(keys, files, "P1" if a.variant == "BL" else a.hkey)
        if a.heads_cls:
            H = H.copy()
            for gi in range(len(GROUPS)): H[:, gi * (NH + 1) + 5:gi * (NH + 1) + NH] = 0.0
        print(f"heads {a.variant} ({'P1' if a.variant == 'BL' else a.hkey}): coverage {cov}", flush=True)
        if min(cov.get("rear", 0), cov.get("front", 0)) <= 0: raise SystemExit(f"heads: rear / front coverage 0 ({cov})")
        X = np.concatenate([X, np.repeat(H[:, None], C, 1)], -1); hdim = H.shape[1]
    else: cov = {}
    TGT = np.stack([D, GD], -1); cm = np.zeros(C, bool); cm[S] = True; M = avail & cm; oof = np.zeros(TGT.shape); hk = "P1" if a.variant == "BL" else a.hkey
    hid = tuple(int(x) for x in a.hidden.split(","))
    FIT = (lambda X_, D_, M_, sd_: VG.fit_masked(X_, D_, M_, sd_, a.epochs)) if (hid == (256, 128) and a.dropout == 0.1 and a.wd == 1e-4) else \
          (lambda X_, D_, M_, sd_: fit_reg(X_, D_, M_, sd_, a.epochs, hid, a.dropout, a.wd))
    if a.final:
        models = [FIT(X.astype(np.float32), TGT, M, sd) for sd in range(a.seeds)]; W = {}
        for i, (net, mu, sd_) in enumerate(models):
            W[f"m{i}_mu"], W[f"m{i}_sd"] = mu, sd_; W[f"m{i}_scale"] = net.head_scale.astype(np.float32)
            for j, li in enumerate([0, 3, 5]):
                W[f"m{i}_W{j}"] = net[li].weight.detach().cpu().numpy(); W[f"m{i}_b{j}"] = net[li].bias.detach().cpu().numpy()
        types = [t for t in VG.TYPES if any(cols[i][0] == t for i in S)]
        out = V + f"vf_model_{a.tag}_{a.label or a.variant}.npz"
        np.savez(out, n_models=a.seeds, pairs=np.array(d["pairs"]), chosen=np.array(list(chosen) + types), kgrid=np.array(T.KS), gate_cols=np.array(d["gate_cols"]),
                 default_pair=T.DEFAULT[0], n_out=2, gt_lambda=a.lam, heads_dim=hdim, heads_groups=np.array(GROUPS), heads_nh=NH,
                 heads_key=hk if hdim else "", heads_cov=np.array([cov.get(g, 0.0) for g in GROUPS]), heads_files=np.array(a.heads or []),
                 heads_frames_groups=np.array([g for g in GROUPS if cov.get(g, 0) > 0]), heads_frames_n=np.array([nframes(hk) for g in GROUPS if cov.get(g, 0) > 0]), **P, **W)
        print(f"FINAL_DONE {out}: candidates {list(chosen) + types}, heads_dim {hdim}, inputs {X.shape[-1]}", flush=True); return
    oof_seeds = np.full((a.seeds,) + TGT.shape, np.nan, np.float32) if a.save_seeds else None
    oof_tr = np.full(TGT.shape, np.nan)       # in-fold predictions of 3,000 training decisions per fold: the train side of the overfitting gap
    for fi, (tr, te) in enumerate(T.group_folds(d["scene"], 5)):
        ms = [FIT(X[tr].astype(np.float32), TGT[tr], M[tr], sd) for sd in range(a.seeds)]
        pr_ = [T.predict(m_, X[te].astype(np.float32)) for m_ in ms]; oof[te] = np.mean(pr_, 0)
        if a.save_seeds: oof_seeds[:, te] = np.stack(pr_)     # 10-25 09:0x: per-seed predictions for the 'all models agree' rule
        sub = np.random.default_rng(fi).choice(tr, min(len(tr), 3000), replace=False)
        oof_tr[sub] = np.mean([T.predict(m_, X[sub].astype(np.float32)) for m_ in ms], 0)
    lab = a.label or a.variant
    np.savez(V + f"oof3_{a.tag}_{lab}.npz", oof=oof, oof_tr=oof_tr, S=np.array(S), chosen=np.array(chosen), hkey=hk, heads=np.array(a.heads or []), variant=a.variant,
             cov=np.array([cov.get(g, 0.0) for g in GROUPS]), **({'oof_seeds': oof_seeds} if a.save_seeds else {}))
    print(f"FIT_DONE {lab} ({n} decisions, {len(S)} candidates, {X.shape[-1]} inputs, device {T.DEV})", flush=True)


def evaluate(a):
    d, keys, cols, jd, D, GD = data(a.tag, a.geo); n = len(D); avail = d["avail"]; r = np.arange(n); tag = a.tag
    TR = pd.concat([pd.read_parquet(f"{x}/truth.parquet") for x in a.truth]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    num = lambda c: TR[c].to_numpy(float) if c in TR else np.full(n, np.nan)
    lead_in, rear_in = num("front_gap") < 30, num("rear_gap") < 30
    lo, ro = np.abs(num("left_dx")) < 10, np.abs(num("right_dx")) < 10
    gy = d["G"][:, :, F.GEO.index(32), 1]; dgy = gy - gy[:, [jd]]
    gocols = [i for i, c in enumerate(cols) if c[0] == "go"]; stopped = avail[:, gocols].any(1)
    go_right = stopped & (avail[:, gocols] & (D[:, gocols] < -0.005) & (GD[:, gocols] <= 0)).any(1)     # some go k truly better and not farther
    stand10 = stopped & (num("front_gap") < 10) & (num("front_speed") < 0.5)
    say(tag, f"# Value function variants, open loop ({tag}: {n} decisions, {len(set(d['scene']))} scenes; out of fold, 5 scene folds)")
    say(tag, f"reference subsets: lead within 30 m {lead_in.sum()}, follower within 30 m {rear_in.sum()}, left lane occupied (10 m) {lo.sum()}, "
             f"right {ro.sum()}; stopped with go {stopped.sum()} (go truly right {go_right.sum()}, lead standing within 10 m {stand10.sum()})")
    labs = sorted([f[len(V + f"oof3_{tag}_"):-4] for f in glob.glob(V + f"oof3_{tag}_*.npz")], key=lambda x: (x != "A", x))
    oofs = {v: np.load(V + f"oof3_{tag}_{v}.npz", allow_pickle=True) for v in labs}
    vv = {v: (str(z["variant"]) if "variant" in z.files else v) for v, z in oofs.items()}
    say(tag, "variants: " + ", ".join(f"{v} (heads {'P1' if vv[v] == 'BL' else str(z['hkey'])})" if vv[v] in ("AH", "BH", "BHnolk", "BL", "KH") else v for v, z in oofs.items()))
    say(tag); say(tag, "| variant | rule | margin | changed | realized vs Q3 ± SE | vs A ± SE | train (in-fold) vs out-of-fold, same decisions | lead present | follower present | toward occupied side: share / cost | go picks: n / precision / recall / lead standing < 10 m | lk / go / ts picks |")
    say(tag, "|---|---|---|---|---|---|---|---|---|---|---|---|")

    order = np.lexsort((d["t0"], d["sess"]))

    def pick(oof, S, rule, m):
        pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf) if rule.startswith("pareto") else pc + float(rule.split()[1]) * pg
        q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -m] = jd
        if rule.endswith("cd3"):         # the driver's pause: the default for COOLDOWN decisions after each switch, per drive in time order
            left, prev = 0, None
            for i in order:
                if d["sess"][i] != prev: left, prev = 0, d["sess"][i]
                if left > 0: j[i] = jd; left -= 1
                elif j[i] != jd: left = COOLDOWN
        return j
    best = []
    for m in (0.005, 0.01):
        for rule in ("pareto", "pareto cd3", "lambda 0.02", "lambda 0.05", "lambda 0.05 cd3"):
            picks, gaps = {}, {}
            for v, z in oofs.items():
                S = list(z["S"]); picks[v] = pick(z["oof"], S, rule, m)
                if "oof_tr" in z.files:
                    ok = np.isfinite(z["oof_tr"][:, jd, 0]); jt = pick(np.nan_to_num(z["oof_tr"]), S, rule, m)
                    gaps[v] = f"{D[r, jt][ok].mean():+.4f} vs {D[r, picks[v]][ok].mean():+.4f}"
            for v, j in picks.items():
                g = D[r, j]; dd = g - D[r, picks["A"]] if "A" in picks else np.full(n, np.nan); typ = np.array([cols[x][0] for x in j])
                tow = (lo & (dgy[r, j] > 0.3)) | (ro & (dgy[r, j] < -0.3)); occ = lo | ro
                gp = typ == "go"; prec = np.mean((g[gp] < 0) & (GD[r, j][gp] <= 0)) if gp.any() else np.nan; rec = np.mean(gp[go_right]) if go_right.any() else np.nan
                say(tag, f"| {v} | {rule} | {m} | {np.mean(j != jd):.1%} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | {np.nanmean(dd):+.4f} ± {np.nanstd(dd) / np.sqrt(n):.4f} | {gaps.get(v, '-')} | "
                         f"{g[lead_in].mean():+.4f} | {g[rear_in].mean():+.4f} | {np.mean(tow[occ]) if occ.any() else np.nan:.1%} / {g[tow].mean() if tow.any() else np.nan:+.4f} | "
                         f"{gp.sum()} / {prec:.0%} / {rec:.0%} / {np.sum(gp & stand10)} | {np.sum(typ == 'lk')} / {gp.sum()} / {np.sum(typ == 'ts')} |")
                best.append((g.mean(), g.std() / np.sqrt(n), v, rule, m))
    best.sort(); say(tag); say(tag, "lowest realized cost: " + "; ".join(f"{v} {rule} m{m}: {b:+.4f} ± {se:.4f}" for b, se, v, rule, m in best[:5]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--geo", nargs="+", required=True)
    ap.add_argument("--heads", nargs="*", default=[]); ap.add_argument("--hkey", default="P7"); ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--eval", action="store_true"); ap.add_argument("--truth", nargs="*", default=[]); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--final", action="store_true"); ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--label", default=None, help="name of the OOF file / table row (default: the variant), e.g. BH_P13")
    ap.add_argument("--heads-cls", action="store_true", help="zero the two regression outputs of every head group (classification outputs + flag only)")
    ap.add_argument("--save-seeds", action="store_true", help="also save each seed's out-of-fold predictions (oof_seeds)")
    ap.add_argument("--drop", nargs="*", default=[], help="input blocks replaced by constant 0: scene (VLM hidden PCA at prompt / CoC end), rear (rear-camera grid PCA)")
    ap.add_argument("--hidden", default="256,128"); ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--wd", type=float, default=1e-4); a = ap.parse_args()
    evaluate(a) if a.eval else fit(a)


if __name__ == "__main__":
    main()
