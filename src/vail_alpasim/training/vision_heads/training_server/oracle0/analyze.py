#!/usr/bin/env python3
"""Step 0 tables from eval.py's cands parquet: how often the sent plan already shows the logged failure, and how often a candidate family
holds an escape (no event within H) at the moments where the sent plan has one; with progress kept (station gain >= 0.8 x the sent plan's,
or >= the sent plan's - 1 m; no condition when the sent plan gains < 2 m). Per moment and per drive (some moment of the drive escapes).
    python -I analyze.py [cands.parquet]"""
import sys
import numpy as np, pandas as pd
O = "<SFT_ROOT>/analysis/qsel/gate/vf/oracle0/"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
MARGIN = "--margin" in sys.argv; sys.argv = [x for x in sys.argv if x != "--margin"]
KIND = {"corridor": "corridor", "offroad": "offroad", "front": "front", "side": "side", "rear": "rear"}


def main():
    R = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else O + "cands.parquet")
    S = R[R.family == "sent"].set_index("key")
    S["dtb"] = pd.cut(S.dt_to_event, [0, 1.6, 3.2, 4.8], labels=["<=1.6", "1.6-3.2", "3.2-4.8"])
    fams = [f for f in ("struct", "pair", "q3raw", "seed", "coc", "seed_d", "coc_d", "pair_d") if f in set(R.family)]
    for H in (3.2, 4.8):
        a = f"adv{int(H * 10)}"; ev = S.first_t <= H + 1e-9
        print(f"\n=== H = {H} s: sent plan with an event {ev.sum()}/{len(S)} moments, of the logged kind {(ev & (S['first'] == S.kind.map(KIND))).sum()}")
        base = S[ev]; rows = []
        C = R[R.key.isin(base.index) & R.family.isin(fams)].copy()
        C["free"] = ~(C.first_t <= H + 1e-9); sa = base[a].reindex(C.key).to_numpy()
        if MARGIN: C["free"] = ~(C.first_m_t <= H + 1e-9)     # robust escape: no event even with the margins (eval.py M_*)
        C["p08"] = C.free & ((sa < 2.0) | (C[a].to_numpy() >= 0.8 * sa)); C["p1"] = C.free & ((sa < 2.0) | (C[a].to_numpy() >= sa - 1.0))
        for fam in fams + ["ALL"]:
            c = C if fam == "ALL" else C[C.family == fam]
            g = c.groupby("key")[["free", "p08", "p1"]].any().reindex(base.index).fillna(False)
            g["kind"], g["dtb"], g["session"] = base.kind, base.dtb, base.session
            n_c = c.groupby("key").size().median() if len(c) else 0
            row = {"family": fam, "cands": int(n_c), "moments": len(g), "free": g.free.mean(), "free_prog0.8": g.p08.mean(), "free_prog-1m": g.p1.mean()}
            for k in ("corridor", "offroad", "rear", "front", "side"):
                row[f"{k}(p0.8)"] = f"{g.p08[g.kind == k].mean():.2f}/{(g.kind == k).sum()}"
            d = g.groupby("session")[["free", "p08"]].any(); row["drives_p0.8"] = f"{d.p08.mean():.2f}/{len(d)}"
            rows.append(row)
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        if "struct" in fams:
            c = C[C.family == "struct"]
            t = c.groupby(["cand", c.key.map(base.kind)]).p08.mean().unstack().round(2); print("struct variants, escape with progress >= 0.8 x, by logged kind:"); print(t)
        g = C.groupby(["key", "family"]).p08.any().unstack().reindex(base.index).fillna(False)
        g["dtb"] = base.dtb; print("escape with progress >= 0.8 x by time to the logged event:"); print(g.groupby("dtb", observed=True).mean().round(2))


if __name__ == "__main__":
    main()
