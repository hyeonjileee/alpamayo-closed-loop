#!/usr/bin/env python3
"""Step 0 (D426), the model-sample families from gen.py:
  1 reproduction: Q3's raw seed-42 plan (logged CoC) vs the plan the driver sent (difference = the route guard's shift, or a broken replay)
  2 CoC diversity: how often the 4 new CoCs differ from the logged one
  3 escape at the failure moments (sent plan has an event within H; candidate event-free within H, progress >= 0.8 x the sent plan's):
    delta forms (sent + the candidate's difference from Q3's raw plan; comparable with struct) and equal-size subsets: seed 4 / 15, CoC 4,
    pair 25, all model samples, struct 10, everything; strict and with margins
  4 the same candidates at the control moments (passing drives, sent plan event-free): share with a new event (mean over candidates = a
    random pick; any = the worst pick)
    python -I analyze2.py [--cands cands_v2.parquet] [--ctrl cands_ctrl_v2.parquet]"""
import argparse, glob
import numpy as np, pandas as pd
O = "<SFT_ROOT>/analysis/qsel/gate/vf/oracle0/"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
KINDS = ("corridor", "offroad", "rear", "front", "side")


def subsets(R):
    s, c = R.family, R.cand
    sn = lambda n: (s == "seed_d") & c.isin([f"s{i}" for i in range(1, n + 1)])      # extra noise samples besides the deployed seed 42
    return {"seed1_d": sn(1), "seed2_d": sn(2), "seed4_d": sn(4), "seed8_d": sn(8), "seed15_d": s == "seed_d", "coc4_d": s == "coc_d", "pair25_d": s == "pair_d",
            "model_d": s.isin(["seed_d", "coc_d", "pair_d"]), "struct10": s == "struct", "all": s.isin(["seed_d", "coc_d", "pair_d", "struct"]),
            "seed15_raw": s == "seed", "coc4_raw": s == "coc", "pair25_raw": s == "pair"}


def escape(R, H, margin):
    a = f"adv{int(H * 10)}"; S = R[R.family == "sent"].set_index("key"); Q = R[R.family == "q3raw"].set_index("key")
    out = []
    for name, m in subsets(R).items():
        ref = Q if name.endswith("_raw") else S                           # raw candidates are judged against Q3's raw plan
        base = ref.index[ref.first_t <= H + 1e-9]
        C = R[m & R.key.isin(base)].copy()
        if not len(C): continue
        ev = (C.first_m_t if margin else C.first_t) <= H + 1e-9; sa = ref[a].reindex(C.key).to_numpy()
        C["esc"] = ~ev & ((sa < 2.0) | (C[a].to_numpy() >= 0.8 * sa))
        g = C.groupby("key").esc.any().reindex(base).fillna(False); kind = ref.kind.reindex(base)
        row = {"set": name, "cands": int(C.groupby("key").size().median()), "moments": len(base), "escape": round(g.mean(), 3)}
        for k in KINDS: row[k] = f"{g[kind == k].mean():.2f}/{(kind == k).sum()}"
        row["drives"] = round(g.groupby(ref.session.reindex(base)).any().mean(), 3); out.append(row)
    return pd.DataFrame(out)


def harm(R, H, margin):
    S = R[R.family == "sent"].set_index("key"); ok = S.index[~((S.first_m_t if margin else S.first_t) <= H + 1e-9)]; out = []   # margin harm: where the sent plan is margin-free
    for name, m in subsets(R).items():
        if name.endswith("_raw"): continue
        C = R[m & R.key.isin(ok)].copy()
        if not len(C): continue
        C["ev"] = (C.first_m_t if margin else C.first_t) <= H + 1e-9
        out.append({"set": name, "moments": C.key.nunique(), "new_event_random_pick": round(C.ev.mean(), 4), "any_cand_new_event": round(C.groupby("key").ev.any().mean(), 3)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cands", default=O + "cands_v2.parquet"); ap.add_argument("--ctrl", default=O + "cands_ctrl_v2.parquet"); a = ap.parse_args()
    R = pd.read_parquet(a.cands)
    # 1 reproduction (world plans are rebuilt here from gen + slim would need eval; use eval's numbers: q3raw's events vs sent's)
    S = R[R.family == "sent"].set_index("key"); Q = R[R.family == "q3raw"].set_index("key")
    k = S.index.intersection(Q.index)
    for H in (3.2, 4.8):
        es, eq = (S.first_t.reindex(k) <= H + 1e-9), (Q.first_t.reindex(k) <= H + 1e-9)
        print(f"H {H}: sent event {es.mean():.3f}, Q3 raw (no guard) event {eq.mean():.3f}; both {(es & eq).mean():.3f}, sent only {(es & ~eq).mean():.3f}, raw only {(~es & eq).mean():.3f}")
    z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(O + "gen_s*.npz"))]
    if z:
        M = pd.read_parquet(O + "rows_moments.parquet").set_index("key")
        rc = np.concatenate([x["recheck"] for x in z]); print(f"prefill reuse re-check (seed 42 twice): max {rc.max():.2e} over {len(rc)} states")
        txt = np.concatenate([x["coc_text"] for x in z]); keys = np.concatenate([x["key"] for x in z]); logged = M.coc.reindex(keys).to_numpy()
        if not txt.size: print("no new CoCs (noise only, user 10-29 15:1x)"); txt = None
    if z and txt is not None:
        same = np.array([[t == l for t in row] for row, l in zip(txt, logged)]); empty = np.array([[t == "" for t in row] for row in txt])
        print(f"new CoCs: {txt.size}; same as the logged CoC {same.mean():.3f}, invalid {empty.mean():.3f}; states where all 4 equal the logged one {same.all(1).mean():.3f}; "
              f"distinct texts per state (logged + 4) median {np.median([len(set(list(r) + [l])) for r, l in zip(txt, logged)]):.0f}")
    for margin in (False, True):
        for H in (3.2, 4.8):
            print(f"\n=== failure moments, H {H} s, {'with margins' if margin else 'strict'}: escape (progress >= 0.8 x)"); print(escape(R, H, margin).to_string(index=False))
    try:
        C = pd.read_parquet(a.ctrl)
        for margin in (False, True):
            for H in (3.2, 4.8):
                print(f"\n=== control moments, H {H} s, {'with margins' if margin else 'strict'}: new events where the sent plan has none"); print(harm(C, H, margin).to_string(index=False))
    except FileNotFoundError:
        print("no control candidates yet")


if __name__ == "__main__":
    main()
