#!/usr/bin/env python3
"""Red-light proxy validation, step 5: precision of the proxy and cleaner variants against the visual labels (red_proxy_labels.py),
scene-clustered bootstrap 90 % CI (one event per scene in the sample, so the bootstrap is over events = scenes), and the yield of each
variant over all GT-follow events by split (val182 / 441-eval scenes excluded from the train count).
    python -I red_proxy_eval.py -> stdout (copied into RED_LIGHT_PROXY.md)"""
import numpy as np, pandas as pd
VR = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15"; RNG = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float)
    if not len(x): return (np.nan, np.nan, np.nan)
    b = [RNG.choice(x, len(x)).mean() for _ in range(4000)]; return (x.mean(), np.percentile(b, 5), np.percentile(b, 95))


def main():
    L = pd.read_parquet(f"{VR}/red_proxy_labels.parquet"); F = pd.read_parquet(f"{VR}/red_proxy_features.parquet")
    E = pd.read_parquet(f"{VR}/red_proxy_events.parquet")
    L = L.merge(E[["session", "t_mid", "dur", "trunc_end", "trunc_start", "stop_dist", "lead_gap", "vru"]], left_on=["session", "t0"], right_on=["session", "t_mid"], how="left")
    L = L.merge(F[["session", "t_mid", "cross_n", "stop_sign", "yield_sign", "wl_type", "wl_implicit"]], on=["session", "t_mid"], how="left")
    L.to_parquet(f"{VR}/red_proxy_joined.parquet", index=False)
    P = L[L.kind == "P"].copy()
    print("## sample: label at the event frame by kind\n"); print(pd.crosstab(L.kind, L.L0, margins=True).to_string()); print()
    def row(name, m):
        x = P[m]; r = ci(x.L0 == "R"); lc = ci(x.L0.isin(["R", "G", "U"])); rk = ci((x[x.L0 != "U"].L0 == "R")) if (x.L0 != "U").any() else (np.nan,) * 3
        print(f"| {name} | {len(x)} | {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] | {rk[0]:.2f} [{rk[1]:.2f}, {rk[2]:.2f}] | {lc[0]:.2f} [{lc[1]:.2f}, {lc[2]:.2f}] | "
              f"{int((x.L0 == 'N').sum())} / {int((x.L0 == 'G').sum())} / {int((x.L0 == 'U').sum())} |")
    print("| variant (sample P events) | n | P(red) | P(red), U dropped | P(signal-controlled: R/G/U) | N / G / U |\n|---|---|---|---|---|---|")
    st = (P.stop_sign.fillna(0) > 0) | (P.yield_sign.fillna(0) > 0)
    variants = {"proxy (stand >= 2 s, line <= 15 m, no lead <= 15 m)": np.ones(len(P), bool),
                "+ no map stop / yield sign": ~st,
                "+ dur >= 4 s": P.dur >= 4, "+ cross flow >= 1": P.cross_n >= 1, "+ cross flow >= 2": P.cross_n >= 2,
                "+ no sign + dur >= 4 s": ~st & (P.dur >= 4), "+ no sign + cross >= 1": ~st & (P.cross_n >= 1),
                "+ no sign + dur >= 4 s + cross >= 1": ~st & (P.dur >= 4) & (P.cross_n >= 1),
                "+ drives off inside the window": ~P.trunc_end.astype(bool), "+ no sign + drives off": ~st & ~P.trunc_end.astype(bool),
                "+ no sign + dur >= 4 + drives off": ~st & (P.dur >= 4) & ~P.trunc_end.astype(bool)}
    for k, m in variants.items(): row(k, np.asarray(m))
    print("\n## the P events that are not red (visual)\n"); print(P[P.L0 != "R"][["sample", "scene", "L0", "L1", "note", "dur", "cross_n", "stop_sign", "yield_sign", "wl_type", "trunc_end"]].assign(scene=lambda d: d.scene.str[7:15]).to_string(index=False))
    G = P[~P.trunc_end.astype(bool) & (P.L0 == "R")]
    print(f"\n## green onset: P events that drive off inside the window and were red at the event: {len(G)}; later frame (1.2 s after drive-off) "
          f"green {int((G.L1 == 'G').sum())}, still red {int((G.L1 == 'R').sum())}, other {int((~G.L1.isin(['G', 'R'])).sum())}")
    # yield over all GT-follow events
    v182 = {"clipgt-" + x.strip() for x in open("<SFT_ROOT>/analysis/perc/v182.txt")}
    ex441 = set()
    try: ex441 = {("clipgt-" + x.strip()) if not x.startswith("clipgt") else x.strip() for x in open("<HOME>/remote441_hyb_lond50/scenes/eval441.txt")}
    except FileNotFoundError: pass
    A = F[F.kind == "P"].copy(); A["held"] = A.scene.isin(v182) | A.scene.isin(ex441)
    sA = (A.stop_sign.fillna(0) > 0) | (A.yield_sign.fillna(0) > 0)
    print(f"\n## yield over all GT-follow drives (P events; val182 / 441 scenes excluded from train: {int(A.held.sum())} events)\n")
    for nm, m in (("proxy", np.ones(len(A), bool)), ("no sign", ~sA), ("no sign + dur >= 4 s", ~sA & (A.dur >= 4)), ("no sign + dur >= 4 + drives off", ~sA & (A.dur >= 4) & ~A.trunc_end.astype(bool))):
        x = A[m & ~A.held]; print(f"- {nm}: {len(x)} events, {x.scene.nunique()} scenes, standing frames {int(((x.i1 - x.i0 + 1)).sum())} "
                                    f"(train {int((x.split == 'train').sum())} ev / h3 {int((x.split == 'h3').sum())} / b2hold {int((x.split == 'b2hold').sum())})")


if __name__ == "__main__":
    main()
