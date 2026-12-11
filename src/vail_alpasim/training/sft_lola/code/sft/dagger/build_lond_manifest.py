#!/usr/bin/env python3
"""lonD manifests (D158, D159, D161; SFT session 10-15; DAGGER.md 15.5, 15.12): the collection model's own on-track
moments (lond_states.py) next to the lonh SFT composition (build_lon_manifest.py -> lon_h.parquet).

On-policy rows (DAgger rows in train_dagger.py), from on-track fresh plans with a label, a pack, a CoC, no route-prompt
conflict (nav_conflict.py, D91):
  CoC filter  dropped when the model's own CoC contradicts the human's action (D155, D156): GO / ROLL / ACCEL / MACC
              with a stop / yield / wait / slow CoC, HOLD / STOP / SLOW with an accelerate / resume CoC, PLAIN with a
              stop / yield / wait CoC
  kind        faster   d3 > 0.3 m (the plan is behind the human)            learn the human's speed, speed not held
              slower   d3 < -0.3 m and (the human brakes (dh25 < -1 m/s) or HOLD / STOP / SLOW or the model's own CoC
                       says stop / yield / wait / slow), CoC not "go". The CoC case was added 10-15 after the label review:
                       the plan sped up to 12 km/h under "Wait for a gap ..." while the human waited at 5 km/h
                                                                            learn the human's speed, speed not held
              right    |d3| <= 0.3 m                                         learn the human's speed and hold P4b's
              hold     d3 < -0.3 m otherwise (the car is a little ahead of a human who does not brake): band H, the
                       acceleration loss is off (--dagger-accel-off-bands H), the speed is held to the start model only.
                       Being ahead earns nothing in the score and being behind costs (DAGGER.md 15.12 item 4)
  weight      clip(|d3|, 0.3, 3) for faster / slower, 0.3 for right / hold; no scene above 1 % of the on-policy weight
  validation  scenes with crc32(scene_id) % 10 == 0 are held out (<out>_val.parquet), never drawn
Arms (share of the 6,000 draws):
  lond     on-policy 25 % (--dagger-frac 0.25), SFT events 25 % and plain 50 % (lon_h.parquet rescaled to 1/3 : 2/3)
  lond50   on-policy 50 % (--dagger-frac 0.5), SFT plain 50 %, no SFT events (D161: lonD-50)
  lonb     two-sided (D172): on-policy 50 % where EVERY plan-ahead moment (d3 < -0.3 m) is a
           slower lesson (learn the human's speed; lonD-50 held 166 of them at P4b's speed), dropped only when the human
           brakes (dh25 < -1) while the model's own CoC says go; SFT 50 % = plain 40 % (held) + 10 % "do not close in"
           lessons (LEAD / STOP / SLOW / HOLD moments where P4b's open-loop plan is > 0.3 m ahead of the human at 3 s,
           learn the human's speed, weight clip(p4b_lon3, 0.3, 3); LEAD / STOP / SLOW / HOLD with a go CoC dropped).
           Speed balance: per band the shift is brought to |shift| <= 0.05 m (lonD-50: capped at +0.3 m) by scaling the
           dominant side (on-policy faster rows, or on-policy slower + SFT slower rows), iterated with the final
           renormalisation of both sources so the reported shift is the one the draws carry.
Speed balance (D155): per human-speed band, the shift the loss settles at if the model cannot tell the band's rows apart,
1.25 sum(W d) / sum(W c) over all drawn rows at their final draw share (SFT events d = -p4b_lon3, plain d = 0, on-policy
d = d3; c = 1.25 learned only, 1.25 + kw learned and held, kw held only; kw = keep weight x5 when boosted). Above 0.3 m
the dominant side of the on-policy faster / slower rows in that band is shrunk until it holds.
Writes <out>_sft.parquet (--manifest), <out>_dag.parquet + <out>_dag.labels.npz (--dagger-manifest, --dagger-labels),
<out>_val.parquet, <out>_valdag.parquet + <out>_valdag.labels.npz (held-out moments for eval_dagger.py run and
lond_val_summary.py), <out>.json.

    python build_lond_manifest.py --states 'S*.parquet' --nav 'N*.parquet' --coc C1 C2 --packs P --arm lond --out M/lond
"""
from __future__ import annotations

import argparse
import glob
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from build_lon_manifest import BOOST_HEADING, BOOST_SPEED, C_MAIN, CAP_PUSH, KEEP_BOOST, KEEP_W, coc_class, keep_boosted

FAST_G, SLOW_G = ("GO", "ROLL", "ACCEL", "MACC"), ("HOLD", "STOP", "SLOW")
CAP_SCENE = 0.01
BANDS = [-1, 0.5, 8.33, 15, 99]
BAND_NAMES = ["standstill", "<30 km/h", "30-54", ">=54"]
ARMS = {"lond": {"dagger_frac": 0.25, "sft_event": 1 / 3}, "lond50": {"dagger_frac": 0.50, "sft_event": 0.0},
        # lonA "keep up" (D164 proposal): asymmetric, see LONA below
        "lona": {"dagger_frac": 0.40, "sft_event": None},
        # lonB two-sided (D172): see LONB below
        "lonb": {"dagger_frac": 0.50, "sft_event": None}}
# lonA shares of ALL draws: on-policy 40 % = faster 20 % + slower <= 5 % + right / hold the rest; SFT 60 % = faster 15 %
# (GO / ROLL / ACCEL / MACC, P4b behind by > 0.3 m) + stop-on-time 5 % (STOP, P4b ahead by > 0.5 m) + anchors 10 % (event
# moments where P4b is already right, held) + plain 30 % (held). No zero-push balance: only the faster side is capped.
LONA = {"op_faster": 0.20, "op_slower_max": 0.05, "sft_faster": 0.15, "sft_stop": 0.05, "sft_anchor": 0.10, "sft_plain": 0.30}
CAP_FASTER_LONA = 0.5
LONB = {"sft_plain": 0.40, "sft_slower": 0.10}   # shares of ALL draws (on-policy 50 %)
CAP_PUSH_LONB = 0.05
LONB_SLOW_G = ("LEAD", "STOP", "SLOW", "HOLD")


def coc_lookup(dirs: list[str], sessions) -> dict:
    """session -> {t0_us: (coc, nav, coc_file)} from coc_from_rollout.py folders (first folder that has the session)."""
    out = {}
    for su in sessions:
        for d in dirs:
            f = Path(d) / f"{su}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True)
                ok = z["ok"].astype(bool) if "ok" in z.files else np.ones(len(z["t0_us"]), bool)
                out[su] = {int(t): (str(c), str(n), str(f)) for t, c, n, k in zip(z["t0_us"], z["coc"], z["nav"], ok) if k}
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True, help="glob of lond_states.py outputs")
    ap.add_argument("--nav", required=True, help="glob of nav_conflict.py outputs for those states")
    ap.add_argument("--coc", nargs="+", required=True, help="coc_from_rollout.py folders")
    ap.add_argument("--packs", required=True, help="pack.py output folder (one sub-folder per session)")
    ap.add_argument("--sft", default="<SFT_ROOT>/dagger/manifest/lon_h.parquet")
    ap.add_argument("--arm", choices=sorted(ARMS), default="lond")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arm = ARMS[a.arm]
    rep: dict = {"arm": a.arm, **arm}

    # ---------------- on-policy rows ----------------
    S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.states))], ignore_index=True)
    rep["fresh_plans"], rep["on_track"] = int(len(S)), int(S.on_track.sum())
    S = S[S.ok.astype(bool)].copy()
    N = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.nav))], ignore_index=True)
    N["session_uuid"] = [Path(x).parts[-2] for x in N.asl]
    S = S.merge(N[["session_uuid", "t0_us", "nav_conflict"]], on=["session_uuid", "t0_us"], how="left")
    rep["dropped_nav_conflict"] = int(S.nav_conflict.fillna(False).astype(bool).sum())
    S = S[~S.nav_conflict.fillna(False).astype(bool)]
    C = coc_lookup(a.coc, S.session_uuid.unique())
    got = [C.get(su, {}).get(int(t)) for su, t in zip(S.session_uuid, S.t0_us)]
    S["coc"] = [g[0] if g else None for g in got]
    S["nav_text"] = [g[1] if g else None for g in got]
    S["coc_file"] = [g[2] if g else None for g in got]
    rep["dropped_no_coc"] = int(S.coc.isna().sum())
    S = S[S.coc.notna()]
    S["pack"] = [str(Path(a.packs) / su) for su in S.session_uuid]
    have = S.pack.map(lambda p: Path(p, "scene.npz").exists())
    rep["dropped_no_pack"] = int((~have).sum())
    S = S[have].copy()
    S["cc"] = coc_class(S.coc)
    contra = ((S.group.isin(FAST_G) & S.cc.isin(["stop", "slow"])) | (S.group.isin(SLOW_G) & (S.cc == "go"))
              | ((S.group == "PLAIN") & (S.cc == "stop")))
    rep["dropped_coc_contradicting"] = int(contra.sum())
    S = S[~contra].copy()
    braking = (S.dh25 < -1.0) | S.group.isin(SLOW_G) | S.cc.isin(["stop", "slow"])   # 10-15: + own CoC says stop / slow / wait
    if a.arm == "lonb":   # two-sided: every plan-ahead moment is a slower lesson, unless the human brakes against a go CoC
        contra_b = (S.d3 < -0.3) & (S.cc == "go") & (S.dh25 < -1.0)
        rep["dropped_lonb_brake_under_go"] = int(contra_b.sum())
        S = S[~contra_b].copy()
        S["kind"] = np.select([S.d3 > 0.3, S.d3 < -0.3], ["faster", "slower"], "right")
    else:
        S["kind"] = np.select([S.d3 > 0.3, (S.d3 < -0.3) & braking & (S.cc != "go"), S.d3.abs() <= 0.3],
                              ["faster", "slower", "right"], "hold")
    S["keep_accel"] = np.where(S.kind.isin(["right", "hold"]), 1.0, 0.0)
    S["band"] = np.where(S.kind == "hold", "H", "L")
    S["speed_mps"] = S.v_gt
    val = S.scene_id.map(lambda s: zlib.crc32(s.encode()) % 10 == 0)
    S[val].to_parquet(f"{a.out}_val.parquet")
    V = S[val]                                            # held-out on-policy moments in the eval_dagger.py format
    vcols = ["moment_id", "scene_id", "t0_us", "pack", "nav_text", "coc_file", "asl", "run_dir", "session_uuid", "kind",
             "group", "cc", "coc", "d3", "d16", "lag", "d", "v", "v_gt", "dh25", "dt_onset_s"]
    V[vcols].to_parquet(f"{a.out}_valdag.parquet")
    if len(V):
        np.savez(f"{a.out}_valdag.labels.npz", keys=V.moment_id.to_numpy().astype(str),
                 future_xyz=np.stack([np.asarray(x, np.float32).reshape(64, 3) for x in V.future_xyz]),
                 future_rot=np.stack([np.asarray(x, np.float32).reshape(64, 3, 3) for x in V.future_rot]),
                 valid=np.stack([np.asarray(x, bool) for x in V.loss_mask]))
    rep["validation_rows"], rep["validation_scenes"] = int(val.sum()), int(S[val].scene_id.nunique())
    D = S[~val].copy()
    rep["onpolicy_rows"], rep["onpolicy_scenes"] = int(len(D)), int(D.scene_id.nunique())
    rep["kind_counts"] = D.kind.value_counts().to_dict()
    rep["group_counts"] = D.group.value_counts().to_dict()
    D["w"] = np.where(D.kind.isin(["faster", "slower"]), D.d3.abs().clip(0.3, 3.0), 0.3)
    cap = max(CAP_SCENE, 2.0 / max(D.scene_id.nunique(), 1))   # 1 % needs >= 100 scenes (small test runs: 2 / scenes)
    rep["scene_cap"] = round(cap, 4)
    for _ in range(20):                                   # no scene above the cap of the on-policy weight
        sc = D.groupby("scene_id").w.sum()
        big = sc[sc > cap * D.w.sum()]
        if big.empty:
            break
        for s_, t_ in big.items():
            D.loc[D.scene_id == s_, "w"] *= cap * D.w.sum() / t_
    D["w"] /= D.w.sum()
    if a.arm == "lona":                                   # fixed kind shares inside the on-policy part
        f0 = ARMS["lona"]["dagger_frac"]
        sh = {"faster": LONA["op_faster"] / f0}
        nat_slow = float(D.loc[D.kind == "slower", "w"].sum())
        sh["slower"] = min(LONA["op_slower_max"] / f0, nat_slow) if nat_slow > 0 else 0.0
        rest = 1.0 - sh["faster"] - sh["slower"]
        for k, x in sh.items():
            m = D.kind == k
            if m.any():
                D.loc[m, "w"] *= x / D.loc[m, "w"].sum()
        m = D.kind.isin(["right", "hold"])
        if m.any():
            D.loc[m, "w"] *= rest / D.loc[m, "w"].sum()
        D["w"] /= D.w.sum()
    D["kw"] = KEEP_W * np.where((D.v_gt < BOOST_SPEED) | (D.heading_change_5s_deg.abs() > BOOST_HEADING), KEEP_BOOST, 1.0)
    D["bandv"] = pd.cut(D.v_gt, BANDS, labels=BAND_NAMES).astype(str)

    # ---------------- SFT rows (lon_h composition, rescaled) ----------------
    H = pd.read_parquet(a.sft)
    tr = H.split == "train"
    ev = tr & (H.weight > 0) & (H.lon_group != "PLAIN")
    pl = tr & (H.weight > 0) & (H.lon_group == "PLAIN")
    if a.arm == "lona":
        sf = 1 - arm["dagger_frac"]
        meas = tr & H.p4b_lon3.notna() & (H.p4b_pathdev3 <= 0.5) & (H.lon_group != "PLAIN")
        delta = -H.p4b_lon3
        contra_h = ((H.lon_group.isin(FAST_G) & H.cc.isin(["stop", "slow"])) | (H.lon_group.isin(SLOW_G) & (H.cc == "go"))
                    | ((H.lon_group == "LEAD") & (H.cc == "go")))
        fast_h = meas & H.lon_group.isin(FAST_G) & (delta > 0.3) & ~H.cc.isin(["stop", "slow"])
        stop_h = meas & (H.lon_group == "STOP") & (delta < -0.5) & (H.cc != "go")
        anch_h = meas & (delta.abs() < 0.3) & ~contra_h
        H["weight"] = 0.0
        H.loc[fast_h, "weight"] = delta[fast_h].clip(0.3, 3.0)
        H.loc[stop_h, "weight"] = delta[stop_h].abs().clip(0.3, 3.0)
        H.loc[anch_h, "weight"] = 1.0
        H.loc[pl, "weight"] = 1.0                             # plain driving, uniform (as lon_h), held
        for m, x in ((fast_h, LONA["sft_faster"]), (stop_h, LONA["sft_stop"]), (anch_h, LONA["sft_anchor"]), (pl, LONA["sft_plain"])):
            if m.any():
                H.loc[m, "weight"] *= (x / sf) / H.loc[m, "weight"].sum()
        H.loc[pl & ~(H.weight > 0), "weight"] = 0.0
        H["keep_accel"] = np.where(fast_h | stop_h, 0.0, 1.0)
        H["lona_kind"] = np.select([fast_h, stop_h, anch_h, pl], ["faster", "stop", "anchor", "plain"], "")
        ev = fast_h | stop_h | anch_h
        rep["sft_rows_by_kind"] = {k: int((H.lona_kind == k).sum()) for k in ["faster", "stop", "anchor", "plain"]}
        H["kw"] = KEEP_W * np.where(keep_boosted(H), KEEP_BOOST, 1.0)
        H["d"] = np.where(ev, delta.fillna(0.0), 0.0)
        H["bandv"] = pd.cut(H.v_now, BANDS, labels=BAND_NAMES).astype(str)
    elif a.arm == "lonb":
        sf = 1 - arm["dagger_frac"]
        meas = tr & H.p4b_lon3.notna() & (H.p4b_pathdev3 <= 0.5)
        contra_h = H.lon_group.isin(LONB_SLOW_G) & (H.cc == "go")
        slow_h = meas & H.lon_group.isin(LONB_SLOW_G) & (H.p4b_lon3 > 0.3) & ~contra_h
        H["weight"] = 0.0
        H.loc[slow_h, "weight"] = H.loc[slow_h, "p4b_lon3"].clip(0.3, 3.0)
        H.loc[pl, "weight"] = 1.0
        for m, x in ((slow_h, LONB["sft_slower"]), (pl, LONB["sft_plain"])):
            H.loc[m, "weight"] *= (x / sf) / H.loc[m, "weight"].sum()
        H["keep_accel"] = np.where(slow_h, 0.0, 1.0)
        H["lonb_kind"] = np.select([slow_h, pl], ["slower", "plain"], "")
        ev = slow_h
        rep["sft_rows_by_kind"] = {"slower": int(slow_h.sum()), "plain": int((pl & (H.weight > 0)).sum())}
        rep["sft_slower_rows_by_group"] = H.loc[slow_h, "lon_group"].value_counts().to_dict()
        H["kw"] = KEEP_W * np.where(keep_boosted(H), KEEP_BOOST, 1.0)
        H["d"] = np.where(slow_h, -H.p4b_lon3.fillna(0.0), 0.0)
        H["bandv"] = pd.cut(H.v_now, BANDS, labels=BAND_NAMES).astype(str)
    elif arm["sft_event"] > 0:
        H.loc[ev, "weight"] *= arm["sft_event"] / H.loc[ev, "weight"].sum()
    else:
        H.loc[ev, "weight"] = 0.0
    if a.arm not in ("lona", "lonb"):
        H.loc[pl, "weight"] *= (1 - arm["sft_event"]) / H.loc[pl, "weight"].sum()
        H["kw"] = KEEP_W * np.where(keep_boosted(H), KEEP_BOOST, 1.0)
        H["d"] = np.where(ev, -H.p4b_lon3.fillna(0.0), 0.0)
        H["bandv"] = pd.cut(H.v_now, BANDS, labels=BAND_NAMES).astype(str)

    # ---------------- speed balance per band, over all draws ----------------
    f = arm["dagger_frac"]
    bal = {}
    if a.arm == "lonb":
        def band_shift(b):
            hs = tr & (H.weight > 0) & (H.bandv == b)
            Wh = (1 - f) * H.loc[hs, "weight"].to_numpy() / H.loc[tr & (H.weight > 0), "weight"].sum()
            num = C_MAIN * (Wh * H.loc[hs, "d"].to_numpy()).sum()
            den = (Wh * (C_MAIN + H.loc[hs, "keep_accel"].to_numpy() * H.loc[hs, "kw"].to_numpy())).sum()
            ds = D.bandv == b
            W = f * D.loc[ds, "w"].to_numpy() / D.w.sum()
            kind = D.loc[ds, "kind"].to_numpy(); kw = D.loc[ds, "kw"].to_numpy()
            c = np.where(kind == "right", C_MAIN + kw, C_MAIN)
            num += C_MAIN * (W * D.loc[ds, "d3"].to_numpy()).sum()
            den += (W * c).sum()
            return float(num / max(den, 1e-12))
        first = {b: round(band_shift(b), 3) for b in BAND_NAMES}
        cuts = {b: {"faster_x": 1.0, "slower_x": 1.0} for b in BAND_NAMES}
        for _ in range(30):                                # iterate: each cut renormalises both sources
            done = True
            for b in BAND_NAMES:
                s0 = band_shift(b)
                if abs(s0) <= CAP_PUSH_LONB:
                    continue
                done = False
                if s0 > 0:
                    mD, mH = (D.bandv == b) & (D.kind == "faster"), None
                else:
                    mD, mH = (D.bandv == b) & (D.kind == "slower"), tr & (H.bandv == b) & (H.lonb_kind == "slower")
                wD0 = D.loc[mD, "w"].copy(); wH0 = H.loc[mH, "weight"].copy() if mH is not None else None
                lo, hi = 0.0, 1.0
                for _ in range(50):
                    mid = (lo + hi) / 2
                    D.loc[mD, "w"] = wD0 * mid
                    if mH is not None:
                        H.loc[mH, "weight"] = wH0 * mid
                    if (band_shift(b) > CAP_PUSH_LONB * 0.5) == (s0 > 0):
                        hi = mid
                    else:
                        lo = mid
                D.loc[mD, "w"] = wD0 * lo
                if mH is not None:
                    H.loc[mH, "weight"] = wH0 * lo
                cuts[b]["faster_x" if s0 > 0 else "slower_x"] *= lo
            if done:
                break
        for b in BAND_NAMES:
            bal[b] = {"onpolicy_rows": int((D.bandv == b).sum()), "shift_before_m": first[b],
                      "faster_cut_x": round(cuts[b]["faster_x"], 3), "slower_cut_x": round(cuts[b]["slower_x"], 3),
                      "shift_after_m": round(band_shift(b), 3)}
    for b in (BAND_NAMES if a.arm != "lonb" else []):
        hs = tr & (H.weight > 0) & (H.bandv == b)
        Wh = (1 - f) * H.loc[hs, "weight"].to_numpy()
        num_h = C_MAIN * (Wh * H.loc[hs, "d"].to_numpy()).sum()
        den_h = (Wh * (C_MAIN + H.loc[hs, "keep_accel"].to_numpy() * H.loc[hs, "kw"].to_numpy())).sum()
        ds = D.bandv == b
        d3 = D.loc[ds, "d3"].to_numpy(); kind = D.loc[ds, "kind"].to_numpy(); kw = D.loc[ds, "kw"].to_numpy()
        w0 = D.loc[ds, "w"].to_numpy()
        learn = kind != "hold"
        c = np.where(np.isin(kind, ["faster", "slower"]), C_MAIN, np.where(kind == "right", C_MAIN + kw, kw))

        def shift(w):
            W = f * w
            return float((num_h + C_MAIN * (W * d3 * learn).sum()) / max(den_h + (W * c).sum(), 1e-12))
        before, cut = shift(w0), 1.0
        w1 = w0.copy()
        if a.arm == "lona":
            hf = hs & (H.keep_accel == 0) & (H.d > 0)            # SFT faster pushes in this band
            fast_d = kind == "faster"
            def shift2(x):
                Wh2 = Wh * np.where(hf[hs].to_numpy(), x, 1.0)
                n2 = C_MAIN * (Wh2 * H.loc[hs, "d"].to_numpy()).sum()
                d2 = (Wh2 * (C_MAIN + H.loc[hs, "keep_accel"].to_numpy() * H.loc[hs, "kw"].to_numpy())).sum()
                W = f * np.where(fast_d, w0 * x, w0)
                return float((n2 + C_MAIN * (W * d3 * learn).sum()) / max(d2 + (W * c).sum(), 1e-12))
            before = shift2(1.0)
            if before > CAP_FASTER_LONA:
                lo, hi = 0.0, 1.0
                for _ in range(60):
                    mid = (lo + hi) / 2
                    if shift2(mid) > CAP_FASTER_LONA:
                        hi = mid
                    else:
                        lo = mid
                cut = lo
                H.loc[hf, "weight"] *= cut
                w1 = np.where(fast_d, w0 * cut, w0)
                D.loc[ds, "w"] = w1
            bal[b] = {"onpolicy_rows": int(ds.sum()), "shift_before_m": round(before, 3), "faster_cut_x": round(cut, 3),
                      "shift_after_m": round(shift2(cut), 3)}
            continue
        if abs(before) > CAP_PUSH:
            side = (kind == "faster") if before > 0 else (kind == "slower")
            sgn = 1.0 if before > 0 else -1.0
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if sgn * shift(np.where(side, w0 * mid, w0)) > CAP_PUSH:
                    hi = mid
                else:
                    lo = mid
            cut = lo
            w1 = np.where(side, w0 * cut, w0)
            D.loc[ds, "w"] = w1
        bal[b] = {"onpolicy_rows": int(ds.sum()), "shift_before_m": round(before, 3), "faster_cut_x" if before > 0 else "slower_cut_x": round(cut, 3),
                  "shift_after_m": round(shift(w1), 3)}
    rep["speed_balance_by_band"] = bal
    D["weight"] = D.w / D.w.sum()
    rep["onpolicy_draw_share_by_kind"] = (D.groupby("kind").weight.sum() * f).round(4).to_dict()
    rep["onpolicy_max_scene_share"] = round(float(D.groupby("scene_id").weight.sum().max()), 4)
    if a.arm == "lonb":
        H.loc[tr, "weight"] /= H.loc[tr, "weight"].sum()
        rep["sft_draw_share"] = {k: round(float(H.loc[tr & (H.lonb_kind == k), "weight"].sum() * (1 - f)), 4) for k in ["slower", "plain"]}
    elif a.arm == "lona":
        H.loc[tr, "weight"] /= H.loc[tr, "weight"].sum()      # SFT weights back to 1 after the faster-side cut
        rep["sft_draw_share"] = {k: round(float(H.loc[H.lona_kind == k, "weight"].sum() * (1 - f)), 4) for k in ["faster", "stop", "anchor", "plain"]}
    else:
        rep["sft_draw_share"] = {"events": round(float(H.loc[ev, "weight"].sum() * (1 - f)), 4), "plain": round(float(H.loc[pl, "weight"].sum() * (1 - f)), 4)}

    # ---------------- write ----------------
    H.drop(columns=["kw", "d", "bandv"]).to_parquet(f"{a.out}_sft.parquet")
    cols = ["moment_id", "scene_id", "t0_us", "pack", "nav_text", "coc_file", "weight", "band", "keep_accel", "speed_mps",
            "heading_change_5s_deg", "accel_1p6", "kind", "group", "cc", "coc", "d3", "d16", "lag", "d", "v", "v_gt", "dh25",
            "dt_onset_s", "session_uuid", "asl", "run_dir"]
    D[cols].to_parquet(f"{a.out}_dag.parquet")
    np.savez(f"{a.out}_dag.labels.npz", keys=D.moment_id.to_numpy().astype(str),
             future_xyz=np.stack([np.asarray(x, np.float32).reshape(64, 3) for x in D.future_xyz]),
             future_rot=np.stack([np.asarray(x, np.float32).reshape(64, 3, 3) for x in D.future_rot]),
             valid=np.stack([np.asarray(x, bool) for x in D.loss_mask]))
    Path(f"{a.out}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
