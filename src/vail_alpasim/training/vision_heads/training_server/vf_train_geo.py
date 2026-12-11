#!/usr/bin/env python3
"""Value function with the geometric candidates (D326 / D328): vf_train.py's data, model and picks, plus lk / go / ts (geo_outcomes.py)
as three more candidate types x 3 k. A candidate that does not exist at a decision (go only when stopped, lk / ts only where the route
covers the car) keeps the default's geometry in its inputs and is masked in the loss and in the picks.
Out of fold, same folds and seeds for both:
  A  picks within the pair set x 3 k (as vf_train.py)
  B  picks within the pair set + lk / go / ts x 3 k
Reported: realized cost change vs the default (Q3, k 1) ± SE, the paired B - A difference ± SE, GT terms, risks, overlaps, how often each
type is picked, and the same in the three D323 situations (stopped: go exists; lane: lk moves the plan > 1 m at 3.2 s; turn: ts holds
it back > 0.5 m at 3.2 s). Gate for adding the types (D328): B beats A by > 2 SE (paired) and B beats the default by > 2 SE, at the
operating point (lambda by vf_train's 80 % rule, margin by the runner's rule), each gain also >= MIN_GAIN. D329: lk picks split into right blocks (the
default moves > 0.5 m sideways against the route over 3.2 s, the human on the same stretch < 0.5 m) and wrong blocks (the human also
> 0.5 m); lk stays out if wrong > right. Then Bn (+ go / ts only, the B model with lk masked) is judged the same way.
D329 definition under review (16:5x, SFT session / <SRV>-7d: the route-relative 0.5 m counts lane-keeping wobble and route offsets as the
human's movement): all three are counted - route (as above), gt (lk pick brings the plan > 10 cm closer to / farther from the human
path, mean over 0.4-3.2 s), lane (lane_moves.py: the human keeps <= 0.5 m / changes >= 1.5 m / in between, against the lanes) - and
JM_D329=route|gt|lane picks the one the gate uses; default gt (right = the lk pick brings the plan
> 10 cm closer to the human path, wrong = > 10 cm farther; lk stays out if farther > closer). Other values: the gate keeps lk out.
Writes RESULT_vf_geo_<tag>.md, vf_cv_<tag>geo.json, vf_model_<tag>geo.npz (B, for ctx_geo).
    python -I vf_train_geo.py --tag g1 --geo vf/geo_gcol.parquet [--seeds 5]"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import vf_features as F, vf_train as T  # noqa: E402
TYPES = ("lk", "go", "ts")
MIN_GAIN = 0.0005    # 16:4x: a gain must also be this large (per decision); with few changed picks the SE is ~0 and -0.0001 passed 2 SE
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + f"RESULT_vf_geo_{TAG[0]}.md", "w").write("\n".join(OUT) + "\n")


TAG = [""]


def build_geo(tag, geo_path):
    d = T.build(tag); n = len(d["Y"]); C0 = len(d["cols"]); kpos = {k: i for i, k in enumerate(d["L"].key)}
    Gq = pd.read_parquet(geo_path); Gq = Gq[Gq.key.isin(kpos)]
    q = Gq[(Gq.pair == "q3") & (Gq.k == 1.0)]
    if "q3" in d["pairs"] and len(q):     # the q3 rows of both scripts come from the same sent plan
        jq = d["cols"].index(("q3", 1.0)); dq = np.abs(q.cost.to_numpy() - d["Y"][q.key.map(kpos).to_numpy(), jq])
        say(f"parity geo_outcomes q3 vs cand_outcomes q3 (k 1): {len(q)} decisions, |cost diff| median {np.median(dq):.6f}, max {dq.max():.4f}")
    Gx = Gq[Gq.pair.isin(TYPES)]
    cols = d["cols"] + [(t, k) for t in TYPES for k in T.KS]; ci = {c: i for i, c in enumerate(cols)}; C = len(cols)
    Y = np.full((n, C), np.nan); Y[:, :C0] = d["Y"]
    G = np.full((n, C, len(F.GEO), 2), np.nan); G[:, :C0] = d["G"]
    comp = {c: np.full((n, C), np.nan) for c in d["comp"]}
    for c in comp: comp[c][:, :C0] = d["comp"][c]
    RF = np.zeros((n, C, F.NROUTE)); RF[:, :C0] = d["RF"]
    r_i = Gx.key.map(kpos).to_numpy(); c_i = np.array([ci[(p, float(k))] for p, k in zip(Gx.pair, Gx.k)], dtype=int)
    Y[r_i, c_i] = Gx.cost.to_numpy()
    for j, h in enumerate(F.GEO):
        G[r_i, c_i, j, 0] = Gx[f"gx_{h}"].to_numpy(); G[r_i, c_i, j, 1] = Gx[f"gy_{h}"].to_numpy()
    for c in comp:
        if c in Gx: comp[c][r_i, c_i] = Gx[c].astype(float).to_numpy()
    if "rf_0" in Gx:
        for q_ in range(F.NROUTE): RF[r_i, c_i, q_] = Gx[f"rf_{q_}"].to_numpy()
    avail = np.isfinite(Y); jd = cols.index(T.DEFAULT)
    for j in range(C0, C):
        miss = ~avail[:, j]; G[miss, j] = G[miss, jd]; RF[miss, j] = RF[miss, jd]
    one = Gq[(Gq.k == 1.0) & Gq.pair.isin(TYPES)]
    sit = pd.DataFrame(index=d["L"].key)
    sit["stopped"] = sit.index.isin(set(one.key[one.pair == "go"]))
    lk = one[one.pair == "lk"].set_index("key").lk_shift32; ts = one[one.pair == "ts"].set_index("key").ts_back32
    sit["lane"] = sit.index.map(lk).fillna(0.0).to_numpy() > 1.0; sit["turn"] = sit.index.map(ts).fillna(0.0).to_numpy() > 0.5
    q1 = Gq[(Gq.pair == "q3") & (Gq.k == 1.0)].set_index("key")
    mv = {c: sit.index.map(q1[c]).to_numpy(float) if c in q1 else np.full(n, np.nan) for c in ("lat_move_default", "lat_move_human")}
    d.update(Y=Y, G=G, comp=comp, RF=RF, cols=cols, pairs=d["pairs"] + list(TYPES), avail=avail, sit={c: sit[c].to_numpy() for c in sit}, mv=mv)
    return d


def fit_masked(X, D, M, seed, epochs=60):
    """vf_train.fit with the loss on existing candidates only (M n x C)"""
    torch.manual_seed(seed); n, C, f = X.shape; H = 1 if D.ndim == 2 else D.shape[-1]; dev = T.DEV
    mu = X.reshape(-1, f).mean(0); sd = X.reshape(-1, f).std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(f, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Linear(128, H)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Dn = D if D.ndim == 3 else D[..., None]; Mn = np.broadcast_to(M[..., None], Dn.shape) & np.isfinite(Dn)
    sc = np.array([1.0] + [float(np.nanstd(np.where(Mn[..., h], Dn[..., h], np.nan)) / max(np.nanstd(np.where(Mn[..., 0], Dn[..., 0], np.nan)), 1e-9)) for h in range(1, H)])
    Xt = torch.tensor((X - mu) / sd, device=dev); Dt = torch.tensor(np.nan_to_num(Dn / sc), dtype=torch.float32, device=dev); Mt = torch.tensor(Mn, dtype=torch.float32, device=dev)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for b in range(0, n, 64):
            ib = perm[b:b + 64]; pred = net(Xt[ib])
            l = torch.nn.functional.huber_loss(pred, Dt[ib], delta=0.1, reduction="none") * Mt[ib]
            loss = l.sum() / Mt[ib].sum().clamp(min=1.0); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); net.head_scale = sc
    return net.cpu(), mu, sd


def pick(score, S, jd, avail, m):
    p = score[:, S] - score[:, [jd]]; p[~avail[:, S]] = np.inf; p[:, S.index(jd)] = 0.0
    j = np.array(S)[p.argmin(1)]; j[p.min(1) > -m] = jd
    return j


def reserve_gpu(tag):
    """while the fits run on a GPU, hold it with a gpu_res_* file so a closed loop that starts meanwhile (vf_dagger2's next batch,
    run_cl_vf.sh isfree) waits instead of starting its renderer and driver next to us (10-24 15:4x: side fits on a collection GPU made
    its renderer run out of memory, 9 infra failures)"""
    import atexit
    g = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not g or not torch.cuda.is_available(): return
    f = f"<SFT_ROOT>/dagger/logs/gpu_res_vfgeo_{tag}_g{g}"; open(f, "w").write(g + "\n")
    atexit.register(lambda: os.path.exists(f) and os.remove(f))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--geo", required=True); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--lane", default=None); a = ap.parse_args(); TAG[0] = a.tag
    reserve_gpu(a.tag); torch.set_num_threads(a.threads); d = build_geo(a.tag, a.geo); n = len(d["Y"]); cols = d["cols"]
    LN = pd.read_parquet(a.lane).set_index("key") if a.lane else None
    lmd = d["L"].key.map(LN.lane_move_default).to_numpy(float) if LN is not None else np.full(n, np.nan)
    lmh = d["L"].key.map(LN.lane_move_human).to_numpy(float) if LN is not None else np.full(n, np.nan)
    D329 = os.environ.get("JM_D329", "gt").strip().lower(); jd = cols.index(T.DEFAULT); C0 = len(cols) - 3 * len(T.KS)   # D329 default gt: via <SRV>-7d
    D = d["Y"] - d["Y"][:, [jd]]; r = np.arange(n); avail = d["avail"]
    say(f"# Value function + geometric candidates ({a.tag}, default {T.DEFAULT[0]}; D326 / D328)")
    say(f"{n} decisions of {len(set(d['sess']))} drives ({len(set(d['scene']))} scenes); candidate existence: " +
        ", ".join(f"{t} {avail[:, cols.index((t, 1.0))].mean():.0%}" for t in TYPES))
    chosen, log, _ = T.choose_pairs(d["Y"][:, :C0], cols[:C0], d["pairs"][:-3])
    SA = [i for i, c in enumerate(cols) if c[0] in chosen]; SB = SA + [i for i, c in enumerate(cols) if c[0] in TYPES]
    say(f"pair set {chosen}")
    oa = np.min(D[:, SA], 1); ob = np.nanmin(np.where(avail[:, SB], D[:, SB], np.nan), 1)
    say(); say("## 1. Oracle (best candidate per decision, cost change vs the default; < 0 = better)")
    say(f"- pair set x 3 k: {oa.mean():+.4f}; + geometric types: {ob.mean():+.4f} (decisions where a geometric candidate is the best and beats the set by > 0.01: {np.mean(ob < oa - 0.01):.1%})")
    for t in TYPES:
        jt = [cols.index((t, k)) for k in T.KS]; ot = np.nanmin(np.where(avail[:, jt], D[:, jt], np.nan), 1); has = np.isfinite(ot)
        if has.any():
            say(f"- {t}: exists in {has.sum()} decisions; its best k vs the default {np.nanmean(ot):+.4f}; better than the pair set's best by > 0.01 in {np.mean(ot[has] < oa[has] - 0.01):.1%}; "
                + (f"GT lateral change {np.nanmean(np.nanmin(d['comp']['gt_lat'][has][:, jt], 1) - d['comp']['gt_lat'][has, jd]) * 100:+.1f} cm (best of 3 k)" if "gt_lat" in d["comp"] else ""))
    for nm, s in d["sit"].items():
        if s.any(): say(f"- situation {nm} ({s.sum()} decisions): oracle set {oa[s].mean():+.4f}, + geometric {ob[s].mean():+.4f}")
    P = {}
    P["scene_p_mu"], P["scene_p"], _ = T.pca(d["hid_p"], 32); P["scene_c_mu"], P["scene_c"], _ = T.pca(d["hid_c"], 32)
    P["rear_mu"], P["rear"], _ = T.pca(np.array([F.rear_raw(x) for x in d["rear"]]), 32)
    X = T.inputs(d, P, chosen + list(TYPES))
    USE_GT = "gt_lat" in d["comp"] and os.environ.get("JM_VF_GT", "1") == "1"
    if USE_GT:
        GTv = d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"]); TGT = np.stack([D, GTv - GTv[:, [jd]]], -1)
    else:
        TGT = D
    say(f"inputs: {X.shape[-1]} per candidate; heads: {TGT.shape[-1] if TGT.ndim == 3 else 1}")
    oofA = np.zeros(TGT.shape); oofB = np.zeros(TGT.shape)
    for tr, te in T.group_folds(d["scene"], 5):
        cA = np.zeros(len(cols), bool); cA[SA] = True; MA = avail & cA        # A: trained on the pair set only (as vf_train with the extra columns masked)
        oofA[te] = np.mean([T.predict(fit_masked(X[tr], TGT[tr], MA[tr], s, a.epochs), X[te]) for s in range(a.seeds)], 0)
        oofB[te] = np.mean([T.predict(fit_masked(X[tr], TGT[tr], avail[tr], s, a.epochs), X[te]) for s in range(a.seeds)], 0)
    LAMS = (0.0, 0.005, 0.01, 0.02, 0.05) if USE_GT else (0.0,)
    jlk = [cols.index(("lk", k)) for k in T.KS]; SBn = [x for x in SB if x not in jlk]
    mvd, mvh = np.abs(d["mv"]["lat_move_default"]), np.abs(d["mv"]["lat_move_human"])
    say(); say("## 2. Picks out of fold (default fixed at 0; switch when the best score < -margin; score = cost + lambda x GT-return)")
    say("| set | lambda | margin | changed | geometric picks (lk / go / ts) | lk D329: route right/wrong, gt closer/farther, lane keep/mid/change | realized ± SE | vs A ± SE (paired) | GT lateral (cm) | front | rear | lat | partial | overlaps pick / default | stopped | lane | turn |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    table = []
    for lam in LAMS:
        for m in (0.0, 0.005, 0.01, 0.02, 0.04):
            res = {}
            for nm, oof, S in (("A", oofA, SA), ("B", oofB, SB), ("Bn", oofB, SBn)):
                sc_ = oof[..., 0] + lam * oof[..., 1] if USE_GT else oof
                res[nm] = pick(sc_, S, jd, avail, m)
            for nm in ("A", "B", "Bn"):
                j = res[nm]; g = D[r, j]; cmp = {c: v[r, j] - v[:, jd] for c, v in d["comp"].items()}; dd = g - D[r, res["A"]]
                geo = [int(np.sum([cols[x][0] == t for x in j])) for t in TYPES]
                lk = np.isin(j, jlk); right = int(np.sum(lk & (mvd > 0.5) & (mvh <= 0.5))); wrong = int(np.sum(lk & (mvd > 0.5) & (mvh > 0.5)))
                dg = d["comp"]["gt_lat"][r, j] - d["comp"]["gt_lat"][:, jd] if "gt_lat" in d["comp"] else np.full(n, np.nan)
                closer = int(np.sum(lk & (dg < -0.10))); farther = int(np.sum(lk & (dg > 0.10)))
                am, ah = np.abs(lmd), np.abs(lmh); lr = int(np.sum(lk & (am > 0.5) & (ah <= 0.5))); lmid = int(np.sum(lk & (am > 0.5) & (ah > 0.5) & (ah < 1.5))); lw = int(np.sum(lk & (am > 0.5) & (ah >= 1.5)))
                st = " | ".join(f"{g[s_].mean():+.4f}" if s_.any() else "-" for s_ in d["sit"].values())
                gl = float(np.nanmean(cmp["gt_lat"]) * 100) if "gt_lat" in cmp else np.nan; gn = float(np.nanmean(cmp["gt_lon"]) * 100) if "gt_lon" in cmp else np.nan
                say(f"| {nm} | {lam} | {m} | {np.mean(j != jd):.1%} | {geo[0]} / {geo[1]} / {geo[2]} | route {right}/{wrong}, gt {closer}/{farther}, lane {lr}/{lmid}/{lw} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | "
                    f"{dd.mean():+.4f} ± {dd.std() / np.sqrt(n):.4f} | {gl:+.2f} | {np.nanmean(cmp['p_front']):+.4f} | {np.nanmean(cmp['p_rear']):+.4f} | {np.nanmean(cmp['p_lat']):+.4f} | "
                    f"{np.nanmean(cmp['p_partial']):+.4f} | {int(np.nansum(d['comp']['coll'][r, j]))} / {int(np.nansum(d['comp']['coll'][:, jd]))} | {st} |")
                table.append({"set": nm, "lambda": lam, "margin": m, "changed": float(np.mean(j != jd)), "realized": float(g.mean()), "realized_se": float(g.std() / np.sqrt(n)),
                              "vs_A": float(dd.mean()), "vs_A_se": float(dd.std() / np.sqrt(n)), "gt_lat_cm": gl, "gt_lon_cm": gn, "geo_picks": dict(zip(TYPES, geo)),
                              "lk_right": right, "lk_wrong": wrong, "lk_closer": closer, "lk_farther": farther, "lk_lane_right": lr, "lk_lane_mid": lmid, "lk_lane_wrong": lw, "overlaps_pick": int(np.nansum(d["comp"]["coll"][r, j])), "overlaps_default": int(np.nansum(d["comp"]["coll"][:, jd]))})

    def operating(nm):
        """lambda by vf_train's rule (>= 80 % of the best significant gain, then the most GT gain), margin by the runner's (largest within 90 % of the best)"""
        sig = [t for t in table if t["set"] == nm and t["margin"] > 0 and t["realized"] < -2 * t["realized_se"] and t["realized"] <= -MIN_GAIN]
        if not sig: return None
        best = min(t["realized"] for t in sig); lam = 0.0
        if USE_GT:
            lam = min([t for t in sig if t["realized"] <= 0.8 * best], key=lambda t: np.nan_to_num(t["gt_lat_cm"]) + 0.5 * np.nan_to_num(t["gt_lon_cm"]))["lambda"]
        rows = [t for t in sig if t["lambda"] == lam]; b2 = min(t["realized"] for t in rows)
        return max((t for t in rows if t["realized"] <= 0.9 * b2), key=lambda t: t["margin"])

    final, op = (), None
    for nm, types in (("B", TYPES), ("Bn", ("go", "ts"))):
        o = operating(nm)
        if o is None:
            say(f"- {nm}: no gain over the default by > 2 SE and >= {MIN_GAIN} at any margin > 0"); continue
        ok = o["vs_A"] < -2 * o["vs_A_se"] and o["vs_A"] <= -MIN_GAIN
        blk = {"route": o["lk_wrong"] <= o["lk_right"], "gt": o["lk_farther"] <= o["lk_closer"], "lane": o["lk_lane_wrong"] <= o["lk_lane_right"]}.get(D329, False) if nm == "B" else True
        say(f"- {nm} operating point lambda {o['lambda']} margin {o['margin']}: realized {o['realized']:+.4f} ± {o['realized_se']:.4f}, vs A {o['vs_A']:+.4f} ± {o['vs_A_se']:.4f}"
            f" ({'beats A' if ok else 'not distinguishable from A'}), geometric picks {o['geo_picks']}" + (f", lk D329 route {o['lk_right']}/{o['lk_wrong']}, gt {o['lk_closer']}/{o['lk_farther']}, lane {o['lk_lane_right']}/{o['lk_lane_mid']}/{o['lk_lane_wrong']} -> "
             f"{('ok (' + D329 + ')') if blk else ('FAIL (' + D329 + ')' if D329 else 'pending: the D329 definition is with the user, lk not deployable')}" if nm == "B" else ""))
        if ok and blk:
            final, op = types, o; break
    say(); say(f"gate (D328 + D329): {'PASS with ' + ' / '.join(final) if final else 'FAIL'}" + (f" (lambda {op['lambda']}, margin {op['margin']})" if op else ""))
    lam_star = op["lambda"] if op else 0.0
    json.dump({"tag": a.tag, "n": n, "chosen": chosen, "types": list(final), "gt_lambda": lam_star, "margin": op["margin"] if op else None, "gate": bool(final),
               "operating": op, "cv_all": table}, open(V + f"vf_cv_{a.tag}geo.json", "w"), indent=1)
    GTc = (d["comp"]["gt_lat"] + 0.5 * np.nan_to_num(d["comp"]["gt_lon"])) if "gt_lat" in d["comp"] else np.zeros_like(D)
    np.savez(V + f"vf_oof_{a.tag}geo.npz", key=d["L"].key.to_numpy(), oof=oofB if oofB.ndim == 3 else np.stack([oofB, np.zeros_like(oofB)], -1), D=D, DG=GTc - GTc[:, [jd]],
             S=np.array(SB), jd=jd, avail=avail, cols=np.array([f"{p_}@{k_}" for p_, k_ in cols]), **{f"comp_{c}": v for c, v in d["comp"].items()})      # for rule_compare.py (17:3x)
    keep = avail.copy()
    for t in TYPES:
        if t not in final: keep[:, [cols.index((t, k)) for k in T.KS]] = False
    models = [fit_masked(X, TGT, keep, s, a.epochs) for s in range(a.seeds)]
    W = {}
    for i, (net, mu, sd) in enumerate(models):
        W[f"m{i}_mu"], W[f"m{i}_sd"] = mu, sd; W[f"m{i}_scale"] = net.head_scale.astype(np.float32)
        for j, li in enumerate([0, 3, 5]):
            W[f"m{i}_W{j}"] = net[li].weight.detach().numpy(); W[f"m{i}_b{j}"] = net[li].bias.detach().numpy()
    np.savez(V + f"vf_model_{a.tag}geo.npz", n_models=a.seeds, pairs=np.array(d["pairs"]), chosen=np.array(chosen + list(final)), kgrid=np.array(T.KS),
             gate_cols=np.array(d["gate_cols"]), default_pair=T.DEFAULT[0], n_out=TGT.shape[-1] if TGT.ndim == 3 else 1, gt_lambda=lam_star, **P, **W)
    say(f"wrote vf_model_{a.tag}geo.npz (candidates {chosen + list(final)})")


if __name__ == "__main__":
    main()
