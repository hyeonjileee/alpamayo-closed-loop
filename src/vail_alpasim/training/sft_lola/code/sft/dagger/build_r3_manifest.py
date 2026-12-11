#!/usr/bin/env python3
"""R3 manifests (D186, D187; SFT session 10-18): longitudinal RECOVERY lessons at the collection model's own off-track
moments, next to the lonB on-track two-sided rows, both from the P4b collection (902 scenes; no new drives).

Rows (DAgger rows in train_dagger.py, speed channel learned, curvature held to the start model by --main-curv-off +
keep):
  recovery  labels_r3.parquet (labels.py = planner v3p at laterally-near, longitudinally-off fresh plans: behind
            0.5-15 m or ahead 0.5-5 m; the planner's speed = the human's speed at the car's place, IDM / ACC gap to the
            logged lead, stop rules; no catch-up of the time lag). Only labels that passed (ok) and have no route-prompt
            conflict (nav_conflict.py). deficit d3 = label arc length at 3 s - the executed plan's progress at 3 s (P3
            from lond_states.py; + = the plan was behind the label = a "faster" lesson, - = "slower").
            kind: rec_faster (d3 > 0.3), rec_slower (d3 < -0.3), rec_right (|d3| <= 0.3: speed held too)
            weight clip(|d3|, 0.3, 3) (0.3 for rec_right); ahead rows whose label brakes harder than --ahead-amin are
            dropped (D186 addendum: the ahead labels brake hardest; a rear hit is not visible to the cameras)
  on-track  lonb_dag.parquet + lonb_dag.labels.npz (D172 rows: faster / slower / right, human label re-anchored)
  SFT       lonb_sft.parquet with the human-state "slower" lessons zeroed (D178, D182) and plain rescaled to the SFT share
Shares of ALL draws (--dagger-frac 0.5): recovery 0.30, on-track 0.20, SFT plain 0.50.
Speed balance per human-speed band (D155 method, lonB iteration): the shift the loss settles at over recovery + on-track
rows is brought to |shift| <= --cap-push (0.05 m; the second R3 arm uses 0.15 m, D189) by scaling the dominant side
(faster or slower rows of that band).
Validation: scenes with crc32 % 10 == 0 held out of both DAgger sources (<out>_valdag.parquet + .labels.npz for the
on-track moments as in lonB; <out>_valrec.parquet + .labels.npz for the recovery moments; eval_dagger.py run format).
No scene above 1 % of the DAgger weight.

    python build_r3_manifest.py --labels R3/labels_r3.parquet --states R3/states_r3.parquet --nav 'R3/nav_b*.parquet' \
        --coc C/b* --packs P/r3 --lonb-dag M/lonb_dag.parquet --lonb-labels M/lonb_dag.labels.npz \
        --lonb-sft M/lonb_sft.parquet --out M/r3
"""
from __future__ import annotations

import argparse
import glob
import json
import zlib
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I drops the script folder
from build_lon_manifest import BOOST_HEADING, BOOST_SPEED, C_MAIN, KEEP_BOOST, KEEP_W, keep_boosted
from build_lond_manifest import BANDS, BAND_NAMES, coc_lookup

SHARES = {"recovery": 0.30, "ontrack": 0.20, "plain": 0.50}
CAP_PUSH = 0.05
CAP_SCENE = 0.01


def arc3(fx: np.ndarray) -> float:
    """Arc length of a (64, 3) label up to its 3.0 s point (index 29), from the car (origin)."""
    p = np.vstack([[0.0, 0.0], np.asarray(fx, np.float32).reshape(64, 3)[:30, :2]])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--nav", required=True, help="glob of nav_conflict.py outputs for the labels")
    ap.add_argument("--coc", nargs="+", required=True)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--lonb-dag", required=True)
    ap.add_argument("--lonb-labels", required=True)
    ap.add_argument("--lonb-sft", required=True)
    ap.add_argument("--ahead-amin", type=float, default=-2.0, help="drop ahead rows whose label brakes harder than this")
    ap.add_argument("--cap-push", type=float, default=CAP_PUSH, help="largest |speed shift| per band after balance (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep: dict = {"shares": SHARES, "cap_push": a.cap_push}

    # ---------------- recovery rows ----------------
    L = pd.read_parquet(a.labels)
    rep["labels_total"], rep["labels_ok"] = int(len(L)), int(L.ok.astype(bool).sum())
    rep["dropped_why"] = L[~L.ok.astype(bool)].why.value_counts().to_dict()
    L = L[L.ok.astype(bool)].copy()
    S = pd.read_parquet(a.states)[["moment_id", "P3", "H3", "d3", "lag", "v", "v_gt", "group", "dh25", "accel_1p6",
                                   "heading_change_5s_deg", "kind", "val", "scene_id", "session_uuid", "run_dir", "asl", "t0_us"]]
    L = L.drop(columns=[c for c in S.columns if c in L.columns and c != "moment_id"]).merge(S, on="moment_id", how="inner")
    N = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.nav))], ignore_index=True)
    N["session_uuid"] = [Path(x).parts[-2] for x in N.asl]
    L = L.merge(N[["session_uuid", "t0_us", "nav_conflict"]], on=["session_uuid", "t0_us"], how="left")
    rep["dropped_nav_conflict"] = int(L.nav_conflict.fillna(False).astype(bool).sum())
    L = L[~L.nav_conflict.fillna(False).astype(bool)].copy()
    C = coc_lookup(a.coc, L.session_uuid.unique())
    got = [C.get(su, {}).get(int(t)) for su, t in zip(L.session_uuid, L.t0_us)]
    L["coc"] = [g[0] if g else None for g in got]
    L["nav_text"] = [g[1] if g else None for g in got]
    L["coc_file"] = [g[2] if g else None for g in got]
    rep["dropped_no_coc"] = int(L.coc.isna().sum())
    L = L[L.coc.notna()].copy()
    L["pack"] = [str(Path(a.packs) / su) for su in L.session_uuid]
    have = L.pack.map(lambda p: Path(p, "scene.npz").exists())
    rep["dropped_no_pack"] = int((~have).sum())
    L = L[have].copy()
    L["lab_arc3"] = [arc3(fx) for fx in L.future_xyz]
    L["d3_label"] = L.lab_arc3 - L.P3                      # + = the plan was behind the label
    hard = (L.kind == "ahead") & (L.a_min < a.ahead_amin)
    rep["dropped_ahead_hard_brake"] = int(hard.sum())
    L = L[~hard].copy()
    L["rkind"] = np.select([L.d3_label > 0.3, L.d3_label < -0.3], ["rec_faster", "rec_slower"], "rec_right")
    L["keep_accel"] = np.where(L.rkind == "rec_right", 1.0, 0.0)
    L["band"] = "L"
    L["speed_mps"] = L.v_gt
    L["kw"] = KEEP_W * np.where((L.v_gt < BOOST_SPEED) | (L.heading_change_5s_deg.abs() > BOOST_HEADING), KEEP_BOOST, 1.0)
    L["bandv"] = pd.cut(L.v_gt, BANDS, labels=BAND_NAMES).astype(str)
    L["src"] = "recovery"
    L["d"] = L.d3_label
    L["w"] = np.where(L.rkind == "rec_right", 0.3, L.d3_label.abs().clip(0.3, 3.0))
    rep["recovery_rows"] = int(len(L)); rep["recovery_kind_counts"] = L.rkind.value_counts().to_dict()
    rep["recovery_by_state_kind"] = L.groupby("kind").d3_label.agg(["size", "mean"]).round(3).to_dict("index")
    rep["recovery_label_accel"] = {"a_min_p10": round(float(L.a_min.quantile(0.1)), 2), "a_min_med": round(float(L.a_min.median()), 2),
                                   "a_max_med": round(float(L.a_max.median()), 2), "a_max_p90": round(float(L.a_max.quantile(0.9)), 2)}

    # ---------------- on-track rows (lonB) ----------------
    B = pd.read_parquet(a.lonb_dag)
    Z = np.load(a.lonb_labels)
    lab_b = {str(k): (fx, fr, v) for k, fx, fr, v in zip(Z["keys"], Z["future_xyz"], Z["future_rot"], Z["valid"])}
    B = B[B.moment_id.isin(lab_b)].copy()
    B["src"] = "ontrack"; B["rkind"] = B.kind; B["d"] = B.d3
    B["w"] = np.where(B.kind.isin(["faster", "slower"]), B.d3.abs().clip(0.3, 3.0), 0.3)
    B["kw"] = KEEP_W * np.where((B.v_gt < BOOST_SPEED) | (B.heading_change_5s_deg.abs() > BOOST_HEADING), KEEP_BOOST, 1.0)
    B["bandv"] = pd.cut(B.v_gt, BANDS, labels=BAND_NAMES).astype(str)
    rep["ontrack_rows"] = int(len(B)); rep["ontrack_kind_counts"] = B.kind.value_counts().to_dict()

    # ---------------- validation split (held-out scenes, both sources) ----------------
    val_r = L.scene_id.map(lambda s: zlib.crc32(s.encode()) % 10 == 0)
    rep["val_recovery_rows"], rep["val_recovery_scenes"] = int(val_r.sum()), int(L[val_r].scene_id.nunique())
    V = L[val_r]
    vcols = ["moment_id", "scene_id", "t0_us", "pack", "nav_text", "coc_file", "asl", "run_dir", "session_uuid", "kind", "rkind",
             "group", "coc", "d3_label", "lab_arc3", "P3", "H3", "lag", "v", "v_gt", "a_min", "a_max", "cand"]
    V[vcols].to_parquet(f"{a.out}_valrec.parquet")
    if len(V):
        np.savez(f"{a.out}_valrec.labels.npz", keys=V.moment_id.to_numpy().astype(str),
                 future_xyz=np.stack([np.asarray(x, np.float32).reshape(64, 3) for x in V.future_xyz]),
                 future_rot=np.stack([np.asarray(x, np.float32).reshape(64, 3, 3) for x in V.future_rot]),
                 valid=np.stack([np.asarray(x, bool) for x in V.loss_mask]))
    L = L[~val_r].copy()
    val_b = B.scene_id.map(lambda s: zlib.crc32(s.encode()) % 10 == 0)   # lonB already held these out; keep the rule
    B = B[~val_b].copy()

    # ---------------- scene cap and source shares ----------------
    for D in (L, B):
        cap = max(CAP_SCENE, 2.0 / max(D.scene_id.nunique(), 1))
        for _ in range(20):
            sc = D.groupby("scene_id").w.sum()
            big = sc[sc > cap * D.w.sum()]
            if big.empty:
                break
            for s_, t_ in big.items():
                D.loc[D.scene_id == s_, "w"] *= cap * D.w.sum() / t_
    f = SHARES["recovery"] + SHARES["ontrack"]                       # --dagger-frac
    L["w"] *= (SHARES["recovery"] / f) / L.w.sum()
    B["w"] *= (SHARES["ontrack"] / f) / B.w.sum()

    # ---------------- SFT rows: plain only ----------------
    H = pd.read_parquet(a.lonb_sft)
    tr = H.split == "train"
    if "lonb_kind" in H:
        H.loc[tr & (H.lonb_kind == "slower"), "weight"] = 0.0
    pl = tr & (H.weight > 0)
    H.loc[pl, "weight"] /= H.loc[pl, "weight"].sum()
    H["keep_accel"] = 1.0
    rep["sft_plain_rows"] = int(pl.sum())

    # ---------------- speed balance per band over recovery + on-track ----------------
    D = pd.concat([L, B], ignore_index=True)
    D["c"] = np.where(D.rkind.isin(["rec_right", "right"]), C_MAIN + D.kw, C_MAIN)
    D["learn"] = 1.0

    def shift(b):
        x = D[D.bandv == b]
        W = f * x.w
        return float(C_MAIN * (W * x.d).sum() / max((W * x.c).sum(), 1e-12))
    first = {b: round(shift(b), 3) for b in BAND_NAMES}
    cuts = {b: {"faster_x": 1.0, "slower_x": 1.0} for b in BAND_NAMES}
    for _ in range(40):
        done = True
        for b in BAND_NAMES:
            s0 = shift(b)
            if abs(s0) <= a.cap_push:
                continue
            done = False
            side = D.rkind.isin(["rec_faster", "faster"]) if s0 > 0 else D.rkind.isin(["rec_slower", "slower"])
            m = (D.bandv == b) & side
            w0 = D.loc[m, "w"].copy()
            lo, hi = 0.0, 1.0
            for _ in range(50):
                mid = (lo + hi) / 2
                D.loc[m, "w"] = w0 * mid
                if (shift(b) > a.cap_push * 0.5) == (s0 > 0):
                    hi = mid
                else:
                    lo = mid
            D.loc[m, "w"] = w0 * lo
            cuts[b]["faster_x" if s0 > 0 else "slower_x"] *= lo
        if done:
            break
    rep["speed_balance_by_band"] = {b: {"rows": int((D.bandv == b).sum()), "shift_before_m": first[b],
                                        "faster_cut_x": round(cuts[b]["faster_x"], 3), "slower_cut_x": round(cuts[b]["slower_x"], 3),
                                        "shift_after_m": round(shift(b), 3)} for b in BAND_NAMES}
    D["weight"] = D.w / D.w.sum()
    rep["dagger_draw_share"] = {k: round(float(v * f), 4) for k, v in D.groupby("src").weight.sum().items()}
    rep["dagger_draw_share_by_kind"] = {k: round(float(v * f), 4) for k, v in D.groupby("rkind").weight.sum().items()}
    rep["max_scene_share"] = round(float(D.groupby("scene_id").weight.sum().max()), 4)

    # ---------------- write ----------------
    H.to_parquet(f"{a.out}_sft.parquet")
    cols = ["moment_id", "scene_id", "t0_us", "pack", "nav_text", "coc_file", "weight", "band", "keep_accel", "speed_mps",
            "heading_change_5s_deg", "accel_1p6", "kind", "rkind", "src", "group", "coc", "d", "lag", "v", "v_gt",
            "session_uuid", "asl", "run_dir"]
    for c in cols:
        if c not in D:
            D[c] = None
    D[cols].to_parquet(f"{a.out}_dag.parquet")
    fx, fr, va = [], [], []
    for _, r in D.iterrows():
        if r.src == "recovery":
            fx.append(np.asarray(r.future_xyz, np.float32).reshape(64, 3)); fr.append(np.asarray(r.future_rot, np.float32).reshape(64, 3, 3))
            va.append(np.asarray(r.loss_mask, bool))
        else:
            x, rr, v = lab_b[r.moment_id]; fx.append(x); fr.append(rr); va.append(v)
    np.savez(f"{a.out}_dag.labels.npz", keys=D.moment_id.to_numpy().astype(str), future_xyz=np.stack(fx),
             future_rot=np.stack(fr), valid=np.stack(va))
    Path(f"{a.out}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
