#!/usr/bin/env python3
"""Step 1a of the risk-head plan: can a decision-level risk head tell the moments right before a failure
from normal driving well enough to be worth acting on? Rows: risk1a_build.py (every fresh-plan decision of gcol / b1 / b2).

Fixed before any result (D429):
  positives  per kind (corridor exit / offroad / rear-end hit / front collision): decisions 0.2-4.8 s before the drive's failure of that
             kind (the step-0 moment window)
  negatives  decisions of passing drives at t >= 3 s
  criterion  at the threshold that catches half of the positives (per decision), the share of negatives flagged (FA@R50) must be <= 6.25 %
             (= recall / 8: a false trigger that switches to a rule variant makes a new event 6.4 % of the time, and about 1 in 5 failure
             moments has an escape, so below this the expected new events stay under the expected fixes)
  inputs     run      = ego speed / accel / yaw rate, the sent plan's shape, the 10-25 out-of-fold head outputs (rear / front / side x 7 +
                        missing flags), CoC words / perplexity / nav = what the driver has today without the vision module
             route    = run + the sent plan against the human path (stands in for the accumulated route, median 0.33 m from it)
             perfect  = route + truth a perfect perception would give now (follower / lead gap and closing, side cars, the ego box's
                        road-edge distance now and 0.4 s ago) = the ceiling for any vision module that reads the scene at the car
             perfect+ = perfect + the true road-edge distance of the sent plan's boxes 1.0-3.2 s ahead (perfect forward perception)
  targets    cl = positives vs negatives directly; ol = the sent plan has an event of that kind within 3.2 s (step-0 evaluator), trained
             on every decision. Both reported, neither chosen on the test folds
  models     logistic regression (standardised, median-imputed + missing flags, C 0.1) and gradient boosting (sklearn HGB, 200 trees,
             depth 3, leaf 40, lr 0.05, l2 1, balanced class weight); settings fixed here, never tuned
  folds      5 scene folds over the three pools (scene-disjoint pools), the same folds for every row of the table; out-of-fold scores
  intervals  90 % scene-cluster bootstrap (500) of FA@R50
  references the sent plan's own events (the geometry oracle = step 0) and the hand rules with perfect perception: rear escape A
             (follower TTC < 2 s now and 0.4 s ago, own speed <= 5 m/s) and the edge barrier (ego margin < 0.8 m now and 0.4 s ago,
             the plan's margin 1.0-2.0 s ahead < 0.15 m now and 0.4 s ago, speed >= 3 m/s)
    <HOME>/anaconda3/bin/python risk1a_fit.py  -> oracle0/risk1a/RESULT_risk1a.md"""
import glob, re, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; O = V + "oracle0/risk1a/"
KIND = {"fail: lat_exit": "corridor", "fail: offroad": "offroad", "partial: collision_rear": "rear", "fail: collision_front": "front",
        "fail: collision_lateral": "side", "pass": "pass", "partial: none": "partial_none"}
KINDS = ("corridor", "offroad", "rear", "front")
GROUPS = ("rear", "front", "side_left", "side_right"); NH = 7
WORDS = {"w_lanechange": r"lane change|change lanes?|merge|move (?:to|into) the (?:left|right)", "w_turn": r"\bturn", "w_stop": r"\bstop",
         "w_yield": r"yield|give way", "w_slow": r"slow|decelerat|reduce speed", "w_go": r"resume|accelerat|speed up|proceed|go ahead",
         "w_lead": r"lead vehicle|vehicle ahead|car ahead", "w_light": r"traffic light|red light|green light", "w_ped": r"pedestrian|cyclist",
         "w_nudge": r"nudge|offset|bias|keep (?:to the )?(?:left|right)|edge", "w_pass": r"pass|overtake|around", "w_keep": r"keep lane|stay in"}
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(O + "RESULT_risk1a.md", "w").write("\n".join(OUT) + "\n")


def heads(keys):
    files = sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")) + sorted(glob.glob("<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_*_oof.npz"))
    HF = {}
    for f in files:
        g = next((x for x in GROUPS if f.endswith(f"_{x}_oof.npz")), None)
        if g is None: continue
        z = np.load(f, allow_pickle=True); P = z["P7"]
        HF.setdefault(g, {}).update({(str(s), int(t)): P[i] for i, (s, t) in enumerate(zip(z["session"], z["t"]))})
    H = np.zeros((len(keys), len(GROUPS) * (NH + 1)), np.float32); names = []
    for gi, g in enumerate(GROUPS):
        o = gi * (NH + 1); names += [f"h_{g}{j}" for j in range(NH)] + [f"h_{g}_missing"]
        for i, k in enumerate(keys):
            v = HF.get(g, {}).get(k)
            if v is None: H[i, o + NH] = 1.0
            else: H[i, o:o + NH] = v[:NH]
    return pd.DataFrame(H, columns=names)


def folds(scenes, k=5, seed=0):
    u = np.array(sorted(set(scenes))); rng = np.random.default_rng(seed); rng.shuffle(u); f = {s: i % k for i, s in enumerate(u)}
    return np.array([f[s] for s in scenes])


class Logit:
    def __init__(self): self.m = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    def prep(self, X, fit=False):
        X = np.asarray(X, float); miss = ~np.isfinite(X)
        if fit:
            self.med = np.nanmedian(np.where(miss, np.nan, X), 0); self.med = np.where(np.isfinite(self.med), self.med, 0.0)
            self.keep = miss.any(0)
        X = np.where(miss, self.med, X); X = np.concatenate([X, miss[:, self.keep].astype(float)], 1)
        if fit: self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return (X - self.mu) / self.sd
    def fit(self, X, y): self.m.fit(self.prep(X, True), y); return self
    def score(self, X): return self.m.decision_function(self.prep(X))


class Boost:
    def __init__(self): self.m = HistGradientBoostingClassifier(max_iter=200, max_depth=3, min_samples_leaf=40, learning_rate=0.05, l2_regularization=1.0,
                                                                 class_weight="balanced", random_state=0)
    def fit(self, X, y): self.m.fit(np.asarray(X, float), y); return self
    def score(self, X): return self.m.decision_function(np.asarray(X, float))


def metrics(s, y, scene, boot=500, seed=1):
    """AUC, FA@R50, R@FA2, R@FA5 (per decision); 90 % scene-bootstrap interval of FA@R50"""
    def core(s, y):
        p, n = s[y == 1], s[y == 0]
        if len(p) < 3 or len(n) < 10: return np.nan, np.nan, np.nan, np.nan
        thr = np.quantile(p, 0.5); fa = float(np.mean(n >= thr))
        r2 = float(np.mean(p > np.quantile(n, 0.98))); r5 = float(np.mean(p > np.quantile(n, 0.95)))
        return float(roc_auc_score(y, s)), fa, r2, r5
    auc, fa, r2, r5 = core(s, y)
    us = np.unique(scene); idx = {u: np.flatnonzero(scene == u) for u in us}; rng = np.random.default_rng(seed); bs = []
    for _ in range(boot):
        ii = np.concatenate([idx[u] for u in rng.choice(us, len(us))]); bs.append(core(s[ii], y[ii])[1])
    lo, hi = np.nanquantile(bs, [0.05, 0.95])
    return dict(auc=auc, fa=fa, fa_lo=lo, fa_hi=hi, r2=r2, r5=r5)


def drive_level(s, y, sess, thr_from_pos=True):
    """share of failing drives with >= 1 positive decision above the R50 threshold; share of passing drives with >= 1 negative above it"""
    thr = np.quantile(s[y == 1], 0.5); P = pd.DataFrame({"s": s, "y": y, "sess": sess})
    hit = P[P.y == 1].groupby("sess").s.max() >= thr; fal = P[P.y == 0].groupby("sess").s.max() >= thr
    return float(hit.mean()), float(fal.mean())


def main():
    t_s = time.time()
    X = pd.read_feather(O + "rows.feather"); X["dk"] = X.drive_kind.map(KIND).fillna("other")
    G = pd.read_feather(O + "gate.feather").set_index("key")      # rows_<pool>.parquet (key, nav_text, coc, ppl), saved as feather for this pyarrow
    X = X.join(G, on="key"); keys = list(zip(X.session.astype(str), X.t0_us.astype(np.int64)))
    Hd = heads(keys); X = pd.concat([X.reset_index(drop=True), Hd], axis=1)
    cov = {g: float((X[f"h_{g}_missing"] == 0).mean()) for g in GROUPS}
    coc = X.coc.fillna("").str.lower()
    for k, rx in WORDS.items(): X[k] = coc.str.contains(rx, regex=True).astype(float)
    nav = X.nav_text.fillna("").str.lower(); X["g_nav_left"] = nav.str.contains("left").astype(float); X["g_nav_right"] = nav.str.contains("right").astype(float)
    X["g_nav_dist"] = pd.to_numeric(nav.str.extract(r"in (\d+)m")[0], errors="coerce"); X["g_ppl"] = X.ppl.astype(float)
    # truth-derived extras (perfect perception)
    clos = lambda g, c: np.where(X[c] > 0.1, X[g] / X[c].clip(lower=0.1), 99.0)
    X["t_rear_ttc"] = np.minimum(clos("t_rear_gap", "t_rear_close"), 99.0); X["t_front_ttc"] = np.minimum(clos("t_front_gap", "t_front_close"), 99.0)
    X["t_rear_ttc_p4"] = np.minimum(clos("t_rear_gap_p4", "t_rear_close_p4"), 99.0)
    X["t_pedge_min"] = X[["t_pedge10", "t_pedge15", "t_pedge20"]].min(axis=1)
    RUN = [c for c in X.columns if c.startswith(("f_", "h_", "w_", "g_"))]
    ROUTE = RUN + [c for c in X.columns if c.startswith("r_")]
    NOW = ["t_rear_gap", "t_rear_close", "t_front_gap", "t_front_close", "t_front_speed", "t_left_dx", "t_left_dy", "t_left_rel", "t_right_dx",
           "t_right_dy", "t_right_rel", "t_rear_gap_p4", "t_rear_close_p4", "t_front_gap_p4", "t_front_close_p4", "t_edge0", "t_edge_p4",
           "t_rear_ttc", "t_front_ttc", "t_rear_ttc_p4"]
    PERF = ROUTE + [c for c in NOW if c in X]; PERFP = PERF + ["t_pedge10", "t_pedge15", "t_pedge20", "t_pedge32", "t_pedge_p4", "t_pedge_min"]
    # the vision module's edge reading instead of the truth (approximation, fixed before results): E6 on val182 near range (true margin
    # < 2 m) has median |error| 0.30 m, bias +0.07 m (reads the edge farther), over-reads > 0.5 m in 24 % of rows with true margin < 1 m
    # (EDGE_ACCURACY.md) -> error = 0.07 + Laplace(0, 0.45) per decision (median |e| 0.31 m, P(e > 0.43) 19 %), the 0.4 s-ago reading
    # shares it plus N(0, 0.1)
    rng = np.random.default_rng(7); e = 0.07 + rng.laplace(0.0, 0.45, len(X))
    X["v_edge0"] = np.maximum(X.t_edge0 + e, 0.0); X["v_edge_p4"] = np.maximum(X.t_edge_p4 + e + rng.normal(0.0, 0.1, len(X)), 0.0)
    TIERS = {"run": RUN, "route": ROUTE, "route+edge~": ROUTE + ["v_edge0", "v_edge_p4"], "route+edge": ROUTE + ["t_edge0", "t_edge_p4"],
             "perfect": PERF, "perfect+": PERFP}
    dt = X.dt_to_event.to_numpy(float)
    pos = {k: ((X.dk == k) & (dt > 0.2) & (dt <= 4.8)).to_numpy() for k in KINDS}
    neg = ((X.dk == "pass") & (X.t_rel >= 3.0)).to_numpy()
    ol = {"corridor": X.corr_t <= 3.2, "offroad": X.off_t <= 3.2, "rear": (X.coll_kind == "rear") & (X.coll_t <= 3.2), "front": (X.coll_kind == "front") & (X.coll_t <= 3.2)}
    ol = {k: v.fillna(False).to_numpy() for k, v in ol.items()}
    fo = folds(X.scene.astype(str).to_numpy()); scene = X.scene.astype(str).to_numpy(); sess = X.session.astype(str).to_numpy()
    say("# Risk head feasibility, step 1a (D429)\n")
    say(f"{len(X)} decisions, {X.session.nunique()} drives, {X.scene.nunique()} scenes (gcol / b1 / b2). Negatives (passing drives, t >= 3 s): {neg.sum()}. "
        f"Positives (0.2-4.8 s before the failure): " + ", ".join(f"{k} {pos[k].sum()} in {X.session[pos[k]].nunique()} drives" for k in KINDS) + ".")
    say(f"Head coverage: " + ", ".join(f"{g} {v:.0%}" for g, v in cov.items()) + ". Rows missing truth: " + ", ".join(f"{c} {X[c].isna().mean():.0%}" for c in ("t_rear_gap", "t_left_dx", "t_edge0", "t_pedge20")) + ".")
    say(f"Open-loop label (sent plan, event within 3.2 s) on all decisions: " + ", ".join(f"{k} {ol[k].mean():.2%}" for k in KINDS) + "; on the negatives: " + ", ".join(f"{k} {ol[k][neg].mean():.2%}" for k in KINDS) + ".\n")
    say(f"Previous-plan edge rows present: {X.t_pedge_p4.notna().mean():.0%}.")
    say("Criterion (fixed): FA@R50 <= 6.25 % (share of normal decisions flagged when half of the pre-failure decisions are caught).\n")
    # references: geometry oracle and hand rules with perfect perception
    say("## References (no learning)\n")
    say("| kind | reference | recall (decisions) | FA on normal decisions | failing drives caught | passing drives with a false firing |")
    say("|---|---|---|---|---|---|")
    v0 = X.f_v0.to_numpy(float)
    rear_rule = ((X.t_rear_ttc < 2.0) & (X.t_rear_ttc_p4 < 2.0) & (v0 <= 5.0)).to_numpy()
    edge_rule = ((X.t_edge0 < 0.8) & (X.t_edge_p4 < 0.8) & (X.t_pedge_min < 0.15) & (X.t_pedge_p4 < 0.15) & (v0 >= 3.0)).to_numpy()
    refs = [(k, "sent plan event within 3.2 s (geometry oracle)", ol[k]) for k in KINDS]
    refs += [(k, "sent plan event within 4.8 s (geometry oracle)", {"corridor": X.corr_t <= 4.8, "offroad": X.off_t <= 4.8, "rear": (X.coll_kind == "rear") & (X.coll_t <= 4.8),
                                                                   "front": (X.coll_kind == "front") & (X.coll_t <= 4.8)}[k].fillna(False).to_numpy()) for k in KINDS]
    refs += [("rear", "rear escape A, true follower", rear_rule), ("offroad", "edge barrier, true edges", edge_rule), ("corridor", "edge barrier, true edges", edge_rule)]
    for k, name, f in sorted(refs, key=lambda r: KINDS.index(r[0])):
        P = pd.DataFrame({"f": f, "sess": sess})
        say(f"| {k} | {name} | {f[pos[k]].mean():.0%} | {f[neg].mean():.2%} | {P[pos[k]].groupby('sess').f.max().mean():.0%} | {P[neg].groupby('sess').f.max().mean():.1%} |")
    say("")
    # learned heads
    say("## Learned risk heads (out of fold, 5 scene folds)\n")
    say("| kind | inputs | target | model | AUC | FA@R50 (90 % interval) | criterion | recall @ FA 2 % | recall @ FA 5 % | failing drives caught @R50 | passing drives with a false firing @R50 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    res = []; SC = {}
    for k in KINDS:
        ev = pos[k] | neg; y_ev = pos[k][ev].astype(int)
        for tier, cols in TIERS.items():
            A = X[cols].to_numpy(float)
            for tgt in ("cl", "ol"):
                for mname, M in (("logit", Logit), ("boost", Boost)):
                    s = np.full(len(X), np.nan)
                    for f in range(5):
                        te = fo == f
                        if tgt == "cl": tr = (~te) & ev; ytr = pos[k][tr].astype(int)
                        else: tr = ~te; ytr = ol[k][tr].astype(int)
                        if ytr.sum() < 5: continue
                        m = M().fit(A[tr], ytr); s[te] = m.score(A[te])
                    ok = ev & np.isfinite(s)
                    mt = metrics(s[ok], pos[k][ok].astype(int), scene[ok]); hit, fal = drive_level(s[ok], pos[k][ok].astype(int), sess[ok])
                    verdict = "pass" if mt["fa"] <= 0.0625 else "fail"
                    res.append(dict(kind=k, tier=tier, target=tgt, model=mname, **mt, drive_hit=hit, drive_false=fal)); SC[(k, tier, tgt, mname)] = s
                    say(f"| {k} | {tier} | {tgt} | {mname} | {mt['auc']:.3f} | {mt['fa']:.1%} ({mt['fa_lo']:.1%}-{mt['fa_hi']:.1%}) | {verdict} | {mt['r2']:.0%} | {mt['r5']:.0%} | {hit:.0%} | {fal:.0%} |")
            print(f"  {k} {tier} done, {time.time() - t_s:.0f} s", flush=True)
    pd.DataFrame(res).to_feather(O + "risk1a_metrics.feather")
    say("\n## Break-even per kind (added after the first results; the fixed criterion above pools the kinds)\n")
    say("Same arithmetic as the criterion with each kind's own numbers: positives' share of all decisions, the step-0 strict escape share "
        "(noise +4 + rules, perfect pick: corridor 7 %, offroad 55 %, rear 52 %, front 38 %), harm 6.4 % per false trigger. "
        "Net events avoided per 1,000 decisions at R50 = 1000 x (pos share x 0.5 x escape - neg share x FA x 0.064).\n")
    ESC = {"corridor": 0.07, "offroad": 0.55, "rear": 0.52, "front": 0.38}; pn, nn = len(X), neg.sum()
    say("| kind | positives' share | break-even FA@R50 | best FA@R50 run | best route+edge~ | best perfect | net per 1,000 at those (run / route+edge~ / perfect) |")
    say("|---|---|---|---|---|---|---|")
    Rr = pd.DataFrame(res)
    for k in KINDS:
        ps = pos[k].sum() / pn; be = ps * 0.5 * ESC[k] / (nn / pn * 0.064)
        best = {t: Rr[(Rr.kind == k) & (Rr.tier == t)].fa.min() for t in ("run", "route+edge~", "perfect")}
        net = {t: 1000 * (ps * 0.5 * ESC[k] - nn / pn * best[t] * 0.064) for t in best}
        say(f"| {k} | {ps:.2%} | {be:.1%} | {best['run']:.1%} | {best['route+edge~']:.1%} | {best['perfect']:.1%} | {net['run']:+.2f} / {net['route+edge~']:+.2f} / {net['perfect']:+.2f} |")
    say("\n'best' = the lowest of the 4 model x target rows, an optimistic pick.")
    # best operating point instead of R50 (added after the first results): net(thr) = pos share x recall x escape - neg share x FA x 0.064,
    # threshold and row chosen on the same out-of-fold scores (optimistic); the hand rules have fixed thresholds. The edge barrier with the
    # vision-like edge: the same error e on the ego and the plan margins
    say("\n## Best operating point (added after the first results; threshold and row picked on the same data = optimistic for the heads)\n")
    X["v_pedge_min"] = X.t_pedge_min + e; X["v_pedge_p4"] = X.t_pedge_p4 + e
    eb_v = ((X.v_edge0 < 0.8) & (X.v_edge_p4 < 0.8) & (X.v_pedge_min < 0.15) & (X.v_pedge_p4 < 0.15) & (v0 >= 3.0)).to_numpy()
    say("| kind | inputs | best net per 1,000 decisions | its recall / FA | hand rule: net per 1,000 (recall / FA) |")
    say("|---|---|---|---|---|")
    for k in ("offroad", "rear", "corridor"):
        ps, ns = pos[k].sum() / pn, nn / pn
        for tier in ("run", "route", "route+edge~", "route+edge", "perfect"):
            best = (-np.inf, 0, 0)
            for (kk, tt, tg, mn), s in SC.items():
                if kk != k or tt != tier: continue
                ok = (pos[k] | neg) & np.isfinite(s); sp, sn = s[ok & pos[k]], s[ok & neg]
                for thr in np.unique(np.quantile(np.concatenate([sp, sn]), np.linspace(0.5, 0.9999, 400))):
                    r, f = float(np.mean(sp >= thr)), float(np.mean(sn >= thr)); nt = 1000 * (ps * r * ESC[k] - ns * f * 0.064)
                    if nt > best[0]: best = (nt, r, f)
            rule = {"offroad": {"route+edge": edge_rule, "perfect": edge_rule, "route+edge~": eb_v}, "rear": {"perfect": rear_rule}}.get(k, {}).get(tier)
            rs = "" if rule is None else f"{1000 * (ps * rule[pos[k]].mean() * ESC[k] - ns * rule[neg].mean() * 0.064):+.2f} ({rule[pos[k]].mean():.0%} / {rule[neg].mean():.2%})"
            say(f"| {k} | {tier} | {best[0]:+.2f} | {best[1]:.0%} / {best[2]:.2%} | {rs} |")
    say("\nHand rules: offroad = the edge barrier stand-in (true edges for route+edge / perfect, vision-like for route+edge~), rear = rear escape A "
        "(true follower). The deployed barrier only nudges the plan 0.15-0.3 m, so its real harm per false firing is far below the 6.4 % used here.")
    say(f"\n({time.time() - t_s:.0f} s)")


if __name__ == "__main__":
    main()
