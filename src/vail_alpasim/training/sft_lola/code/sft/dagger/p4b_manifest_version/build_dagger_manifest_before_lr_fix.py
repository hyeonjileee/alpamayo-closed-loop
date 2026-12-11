#!/usr/bin/env python3
"""DAgger manifest: the DAgger rows train_dagger.py draws from, with their weights (DAGGER.md 8), and their labels.

A row is a selected state (states.py) that has
  - a label that passed every check, in the image too (labels.py + label_qa.py: ok)
  - the CoC the driver generated at that tick (coc_from_rollout.py) -> inference ticks only, unless --coc-extra
    names a folder with generated CoC for grid ticks (gen_coc in a new folder, DAGGER.md 7)
  - a pack holding its frames (pack.py)
Weights (DAGGER.md 8 "DAgger plan", D80; same multipliers as evidence/aggrevate/combine.py):
  band shares   A 20 . B 20 . C 20 . D 30 . E 10 %  (bands missing from the data: their share is spread over the rest)
  inside a band (2 if the excursion ended in a failure and >= 1 s was left, else 1)
                x 1.5 if moving outward >= 0.2 m/s  x 1.5 if the human was at >= 54 km/h
  left / right  inside (band x speed bin) both sides get the same total weight; factor clipped to 0.5-2
  rounds        --round-share r1=0.7,r0=0.3 inside every band when several rounds are given
  accel_1p6     the label's mean acceleration over its first 1.6 s, as build_manifest.py defines it for SFT rows
                (car speed at t0 = v); train_dagger.py balances the DAgger draws on it like the SFT draws (D57, D92)
Writes <out>.parquet (moment_id, scene_id, t0_us, pack, nav_text, coc_file, weight, band, ...) and <out>.labels.npz
(keys, future_xyz (N, 64, 3), future_rot (N, 64, 3, 3)).

    python build_dagger_manifest.py --states s.parquet --labels l_qa.parquet --coc <SFT_ROOT>/dagger/coc/r0 \
        --packs <SFT_ROOT>/dagger/packs/r0 --out <SFT_ROOT>/dagger/manifest/mini_r0
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BAND_SHARE = {"A": 0.10, "B": 0.20, "C": 0.20, "D": 0.30, "E": 0.10, "F": 0.10}   # F: 1-4 s before a failure (D86)
SPEED_BINS = [-np.inf, 15.0, 25.0, np.inf]          # < 54, 54-90, >= 90 km/h
# a CoC that announces a lane change (the same pattern as build_manifest.py's coc_lane_change tag). The label follows
# the human, so where the human kept its lane the label undoes or skips the announced change (readiness audit: ~10% of
# DAgger draws); kept (DAGGER.md 1.3), flagged so results can be split
LANE_RE = re.compile(r"\b(?:lane change|change lanes?|changing lanes?|overtak\w*|pass(?:ing)? the|"
                     r"(?:move|merge|shift)\w* (?:in)?to the (?:left|right) lane)\b", re.I)


def coc_ticks(coc_dir: Path, sessions) -> dict:
    """session -> {t0_us: (nav text, CoC text)} for the ticks whose CoC was found."""
    out = {}
    for su in sessions:
        p = coc_dir / f"{su}.npz"
        if p.exists():
            z = np.load(p)
            out[su] = {int(t): (str(n), str(c)) for t, n, c, ok in zip(z["t0_us"], z["nav"], z["coc"], z["ok"]) if ok}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True, help="labels parquet(s) after label_qa merge")
    ap.add_argument("--coc", nargs="+", required=True, help="CoC folder per round, same order as --states")
    ap.add_argument("--packs", nargs="+", required=True, help="pack root per round, same order as --states")
    ap.add_argument("--round-share", default="", help="e.g. r1=0.7,r0=0.3")
    ap.add_argument("--nav-conflict", nargs="*", default=[], help="nav_conflict.py outputs; flagged rows are dropped (D91)")
    ap.add_argument("--drop-map-trap-scenes", action="store_true", help="also drop every row of a scene with a map-trap state")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    parts = []
    for sp, cp, pp in zip(args.states, args.coc, args.packs):
        st = pd.read_parquet(sp)
        st = st[st.selected].copy()
        cocs = coc_ticks(Path(cp), st.session_uuid.unique())
        st["has_coc"] = [int(t) in cocs.get(su, {}) for su, t in zip(st.session_uuid, st.t0_us)]
        st["nav_text"] = [cocs.get(su, {}).get(int(t), ("", ""))[0] for su, t in zip(st.session_uuid, st.t0_us)]
        st["coc_text"] = [cocs.get(su, {}).get(int(t), ("", ""))[1] for su, t in zip(st.session_uuid, st.t0_us)]
        st["coc_file"] = [str(Path(cp) / f"{su}.npz") for su in st.session_uuid]
        st["pack"] = [str(Path(pp) / su) for su in st.session_uuid]
        st["has_pack"] = [(Path(p) / "meta.json").exists() and int(t) in set(json.loads((Path(p) / "meta.json").read_text()).get("t0s", []))
                          for p, t in zip(st.pack, st.t0_us)]
        parts.append(st)
    st = pd.concat(parts, ignore_index=True)
    lab = pd.concat([pd.read_parquet(p) for p in args.labels], ignore_index=True)
    # scenes with a map error (some state there had the human's own drive offroad by the scorer, labels.map_trap):
    # those states already have no label; with --drop-map-trap-scenes the scene's other labels go too (10-09: 28 of
    # 1,357 mini scenes, 11 more labels), so nothing is learned next to a mapped edge that is out of place
    trap_scenes = set(lab.loc[lab.why.astype(str) == "map_trap", "scene_id"]) if "why" in lab else set()
    lab = lab[lab.ok.astype(bool)]
    lab["key"] = lab.asl + "|" + lab.t0_us.astype(np.int64).astype(str)
    lab = lab.drop_duplicates("key").set_index("key")
    st["key"] = st.asl + "|" + st.t0_us.astype(np.int64).astype(str)
    st["has_label"] = st.key.isin(lab.index)
    n0 = len(st)
    keep = st.has_label & st.has_coc & st.has_pack
    why = {"no_label": int((~st.has_label).sum()), "no_coc": int((~st.has_coc).sum()), "no_pack": int((~st.has_pack).sum())}
    m = st[keep].copy()
    # route prompt vs the label's turn at a junction (D91: such rows are DROPPED). The label
    # follows the human's path; where the human turned at a junction the prompt did not announce ('Continue
    # straight', or the other way) the direction is not in the model's inputs (figure 14). nav_conflict.py finds
    # them with the map's lane graph (a plain curve is not a conflict). label_turn_deg / turn_vs_prompt are the
    # cruder heading-only check, kept for reference.
    Lr = lab.loc[m.key]
    dyaw = np.array([np.degrees(np.arctan2(np.asarray(r, float).reshape(64, 3, 3)[-1, 1, 0], np.asarray(r, float).reshape(64, 3, 3)[-1, 0, 0]))
                     for r in Lr.future_rot])
    nv = m.nav_text.str.lower()
    m["label_turn_deg"] = dyaw
    m["coc_lane_change"] = m.coc_text.str.contains(LANE_RE).to_numpy()
    fx15 = np.stack([np.asarray(x, np.float64).reshape(64, 3)[15, :2] for x in Lr.future_xyz])
    m["accel_1p6"] = 2 * (np.hypot(fx15[:, 0], fx15[:, 1]) - m.v.to_numpy(float) * 1.6) / 1.6 ** 2
    m["turn_vs_prompt"] = ((nv.str.contains("straight") & (np.abs(dyaw) > 60)) | (nv.str.contains("left") & (dyaw < -30))
                           | (nv.str.contains("right") & (dyaw > 30))).to_numpy()
    nc = (pd.concat([pd.read_parquet(f, columns=["asl", "t0_us", "nav_conflict"]) for f in args.nav_conflict], ignore_index=True)
          if args.nav_conflict else pd.DataFrame(columns=["asl", "t0_us", "nav_conflict"]))
    nc_key = set(nc[nc.nav_conflict.astype(bool)].asl + "|" + nc[nc.nav_conflict.astype(bool)].t0_us.astype(np.int64).astype(str))
    m["nav_conflict"] = m.key.isin(nc_key).to_numpy()
    n_nav = int(m.nav_conflict.sum())
    if args.nav_conflict:
        m = m[~m.nav_conflict].copy()
    n_trap = int(m.scene_id.isin(trap_scenes).sum())
    if args.drop_map_trap_scenes:
        m = m[~m.scene_id.isin(trap_scenes)].copy()
    # weights
    m["w_in"] = (np.where(m.exc_failed & (m.ttf_s >= 1.0), 2.0, 1.0) * np.where(m.u >= 0.2, 1.5, 1.0)
                 * np.where(m.fast, 1.5, 1.0))
    m["spd"] = pd.cut(m.v_gt, SPEED_BINS, labels=["<54", "54-90", ">=90"])
    m["side"] = np.sign(m.d).astype(int)
    lr = np.ones(len(m))
    for _, g in m.groupby(["band", "spd"], observed=True):
        tot = g.w_in.sum()
        for sgn in (-1, 1):
            idx = g.index[g.side == sgn]
            if len(idx) and tot > 0:
                f = np.clip(0.5 * tot / m.loc[idx, "w_in"].sum(), 0.5, 2.0)
                lr[m.index.get_indexer(idx)] = f
    m["w_lr"] = lr
    shares = {b: s for b, s in BAND_SHARE.items() if (m.band == b).any()}
    z = sum(shares.values())
    shares = {b: s / z for b, s in shares.items()}
    rshare = dict(kv.split("=") for kv in args.round_share.split(",") if kv) if args.round_share else {}
    m["weight"] = 0.0
    for b, s in shares.items():
        gb = m.band == b
        if rshare and m["round"].nunique() > 1:
            for rnd, rs in rshare.items():
                gr = gb & (m["round"] == rnd)
                raw = m.loc[gr, "w_in"] * m.loc[gr, "w_lr"]
                if raw.sum() > 0:
                    m.loc[gr, "weight"] = s * float(rs) * raw / raw.sum()
        else:
            raw = m.loc[gb, "w_in"] * m.loc[gb, "w_lr"]
            m.loc[gb, "weight"] = s * raw / raw.sum()
    m["weight"] = m.weight / m.weight.mean()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["moment_id", "round", "scene_id", "session_uuid", "asl", "run_dir", "t0_us", "pack", "nav_text", "coc_file",
            "weight", "band", "d", "ad", "psi", "lag", "v", "v_gt", "u", "fast", "is_inf", "exc_failed", "ttf_s", "w_in", "w_lr",
            "label_turn_deg", "turn_vs_prompt", "accel_1p6", "coc_lane_change", "coc_text"]
    m[cols].to_parquet(f"{out}.parquet")
    L = lab.loc[m.key]
    assert "loss_mask" in L, "labels have no loss_mask column (labels.py writes it); refusing to mark every point valid"
    valid = np.stack([np.asarray(v, bool) for v in L.loss_mask])
    np.savez(f"{out}.labels.npz", keys=m.moment_id.to_numpy().astype(str),
             future_xyz=np.stack([np.asarray(x, np.float32).reshape(64, 3) for x in L.future_xyz]),
             future_rot=np.stack([np.asarray(x, np.float32).reshape(64, 3, 3) for x in L.future_rot]),
             valid=valid)
    share = (m.groupby("band").weight.sum() / m.weight.sum()).round(3).to_dict()
    print(f"selected {n0} -> rows {len(m)} (missing {why}); by band {m.band.value_counts().sort_index().to_dict()}; "
          f"weight share {share}; failed-excursion rows {int(m.exc_failed.sum())}; fast {int(m.fast.sum())}; "
          f"draw share of x2 rows {float(m.weight[m.exc_failed & (m.ttf_s >= 1)].sum() / m.weight.sum()):.3f}; "
          f"route-prompt conflicts at junctions dropped {n_nav} (heading-only check among kept rows {int(m.turn_vs_prompt.sum())}); "
          f"rows in map-trap scenes {n_trap} ({'dropped' if args.drop_map_trap_scenes else 'kept'}); "
          f"accel_1p6 mean {m.accel_1p6.mean():+.3f}, weighted {np.average(m.accel_1p6, weights=m.weight):+.3f} m/s^2 "
          f"(before train_dagger.py's balance); CoC announces a lane change {int(m.coc_lane_change.sum())} rows "
          f"({float(m.weight[m.coc_lane_change].sum() / m.weight.sum()):.3f} of the weight); "
          f"loss-masked rows {int((~valid).any(1).sum())} ({float((~valid).any(1).mean()):.3f})")


if __name__ == "__main__":
    main()
