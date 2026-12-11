#!/usr/bin/env python3
"""How to combine the two heads: out of fold, the same predictions,
  lambda   score = cost + lambda x GT (vf_train.py's rule; lambda 0 = cost only)
  pareto   no lambda: only candidates whose predicted cost change < 0 AND predicted GT change <= 0 vs the default may be picked; the
           lowest predicted cost among them, if below -margin
Reported per rule and margin: share of picks changed, realized cost change ± SE, realized GT lateral / gap change (cm), front / lateral risk,
corridor exits of the picks vs the default (cexit, when the outcomes have it). Inputs: vf_oof_<tag>.npz (vf_train.py) or
vf_oof_<tag>geo.npz (vf_train_geo.py, set B with its candidate mask).
    python -I rule_compare.py <tag> [--geo]  -> RESULT_rules_<tag>.md"""
import argparse, sys
import numpy as np
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--geo", action="store_true"); a = ap.parse_args()
    z = np.load(V + f"vf_oof_{a.tag}{'geo' if a.geo else ''}.npz", allow_pickle=True)
    oof, D, jd = z["oof"], z["D"], int(z["jd"])
    if "DG" in z.files:            # vf_train_geo.py
        S = [int(x) for x in z["S"]]; avail = z["avail"]; comp = {k[5:]: z[k] for k in z.files if k.startswith("comp_")}
    else:                          # vf_train.py: the comps from its own build, aligned by key
        import vf_train as T
        d = T.build(a.tag); kpos = {k: i for i, k in enumerate(d["L"].key)}; idx = np.array([kpos[k] for k in z["key"]])
        comp = {c: v[idx] for c, v in d["comp"].items()}; S = [int(x) for x in z["S5"]]; avail = np.ones(D.shape, bool)
    n = len(D); r = np.arange(n); out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    say(f"# Combining the cost and GT heads ({a.tag}{' + geometric' if a.geo else ''}; {n} decisions, out of fold)")
    names = [str(c) for c in z["cols"]] if "cols" in z.files else [str(i) for i in range(D.shape[1])]
    say("| rule | margin | changed | realized cost change ± SE | GT lateral (cm) | GT gap (cm) | front risk | lat risk | exits pick / default | picked (top 4) |")
    say("|---|---|---|---|---|---|---|---|---|---|")

    def report(name, m, j):
        g = D[r, j]; cm = {c: v[r, j] - v[:, jd] for c, v in comp.items()}
        ex = f"{int(np.nansum(comp['cexit'][r, j]))} / {int(np.nansum(comp['cexit'][:, jd]))}" if "cexit" in comp else "n/a"
        gl = np.nanmean(cm["gt_lat"]) * 100 if "gt_lat" in cm else np.nan; gn = np.nanmean(cm["gt_lon"]) * 100 if "gt_lon" in cm else np.nan
        say(f"| {name} | {m} | {np.mean(j != jd):.1%} | {g.mean():+.4f} ± {g.std() / np.sqrt(n):.4f} | {gl:+.2f} | {gn:+.2f} | "
            f"{np.nanmean(cm.get('p_front', np.full(n, np.nan))):+.4f} | {np.nanmean(cm.get('p_lat', np.full(n, np.nan))):+.4f} | {ex} | "
            + ", ".join(f"{names[c]} {k}" for c, k in sorted(zip(*np.unique(j[j != jd], return_counts=True)), key=lambda t: -t[1])[:4]) + " |")

    if oof.ndim == 2: oof = np.stack([oof, np.zeros_like(oof)], -1)      # a one-head model: no GT prediction (pareto = cost only)
    pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    for m in (0.005, 0.01, 0.02):
        for lam in (0.0, 0.005, 0.01, 0.02, 0.05):
            p = pc + lam * pg; p = p[:, S].copy(); p[~avail[:, S]] = np.inf; p[:, S.index(jd)] = 0.0
            j = np.array(S)[p.argmin(1)]; j[p.min(1) > -m] = jd; report(f"lambda {lam}", m, j)
        p = pc[:, S].copy(); ok = (pc[:, S] < 0) & (pg[:, S] <= 0) & avail[:, S]; p[~ok] = np.inf; p[:, S.index(jd)] = 0.0
        j = np.array(S)[p.argmin(1)]; j[p.min(1) > -m] = jd; report("pareto (no lambda)", m, j)
    open(V + f"RESULT_rules_{a.tag}{'geo' if a.geo else ''}.md", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
