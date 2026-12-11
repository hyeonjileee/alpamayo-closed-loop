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
  left / right  inside every (round x band x speed bin), bins < 54 / 54-72 / 72-90 / >= 90 km/h, the two sides are
                scaled so that the weighted sum of the signed offset d is zero (the labels' net sideways push is zero)
                and the group keeps its total weight; factors clipped to 0.1-10 (10-12 D137;
                clip widened from 0.25-4 in D139). Gate (D139): the manifest is NOT written if, with the final weights,
                the B-D rows of a speed bin have |weighted mean d| > 0.05 m, or any (round x band x speed bin) group with
                >= 20 rows has > 0.10 m - a net push spreads to all driving (R1A drifted left on 441, P4b right at speed).
                Before (P4b, R1A, R1B): equal side weight per (band x speed bin) with both rounds pooled, bins < 54 /
                54-90 / >= 90, clip 0.5-2 - the round share then re-normalised each round, so a round kept its own
                side skew (r1 >= 72 km/h B-D: 63 % of the weight pushed left), and the wide 54-90 bin hid opposite
                skews inside it (oracle/v3/build_dagger_manifest_before_lr_fix.py)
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
LR_BINS = [-np.inf, 15.0, 20.0, 25.0, np.inf]      # < 54, 54-72, 72-90, >= 90 km/h (left/right balance, D137)
LR_CLIP = (0.1, 10.0)                              # side factor range (D139: 0.25-4 left r0 72-90 km/h at +0.06 m)
LR_GATE_BIN = 0.05                                 # D139 gate: |weighted mean d| of the off-path bands per speed bin
LR_GATE_GROUP = 0.10                               # D139 gate: same per (round x band x speed bin) with >= 20 rows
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
    ap.add_argument("--lr-target-fast", type=float, default=0.0,
                    help="target weighted mean d (m, + = car left of the path, labels push right) for the speed bins >= 54 km/h "
                         "in --lr-target-bands; < 54 km/h and other bands keep 0 (D143 R1D: +0.10)")
    ap.add_argument("--lr-target-bands", default="BCDF", help="bands that get --lr-target-fast")
    ap.add_argument("--gate-tol", type=float, default=None,
                    help="gate tolerance |weighted mean d - target| for the B-D speed bins and every (round x band x bin) group "
                         "with >= 20 rows (default: D139's 0.05 / 0.10)")
    ap.add_argument("--ess-ref", type=Path, default=None,
                    help="reference manifest: refuse if a B-D speed bin's ESS falls below half of the reference's, or a row "
                         "carries > 25 %% of its (round x band x bin) group with >= 20 rows")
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
    m["spd"] = pd.cut(m.v_gt, LR_BINS, labels=["<54", "54-72", "72-90", ">=90"])
    m["side"] = np.sign(m.d).astype(int)
    lr = np.ones(len(m))
    lr_report = []
    fast_bins = {"54-72", "72-90", ">=90"}
    def lr_target(key) -> float:                          # (round, band, spd) -> target weighted mean d (D143)
        return args.lr_target_fast if (key[1] in args.lr_target_bands and key[2] in fast_bins) else 0.0
    for key, g in m.groupby(["round", "band", "spd"], observed=True):
        push = g.w_in * g.d.abs()                         # each row's sideways pull back toward the path, ~ |d|
        left, right = push[g.side > 0].sum(), push[g.side < 0].sum()
        tgt = lr_target(key)
        if left > 0 and right > 0 and tgt == 0.0:
            fl = np.clip(0.5 * (left + right) / left, LR_CLIP[0], LR_CLIP[1])
            fr = np.clip(0.5 * (left + right) / right, LR_CLIP[0], LR_CLIP[1])
            f = np.where(g.side > 0, fl, np.where(g.side < 0, fr, 1.0))
            f = f * g.w_in.sum() / (g.w_in * f).sum()     # the group keeps its total weight
            lr[m.index.get_indexer(g.index)] = f
        elif left > 0 and right > 0:                      # D143: weighted mean d = tgt, side weight total kept
            wl, wr = g.w_in[g.side > 0].sum(), g.w_in[g.side < 0].sum()
            W, S = g.w_in.sum(), wl + wr
            fl = (tgt * W + right * S / wr) / (left + right * wl / wr)
            fr = (S - fl * wl) / wr
            fl, fr = np.clip(fl, LR_CLIP[0], LR_CLIP[1]), np.clip(fr, LR_CLIP[0], LR_CLIP[1])
            f = np.where(g.side > 0, fl, np.where(g.side < 0, fr, 1.0))
            f = f * W / (g.w_in * f).sum()
            lr[m.index.get_indexer(g.index)] = f
        w = g.w_in * lr[m.index.get_indexer(g.index)]
        lr_report.append((*key, len(g), float((w * g.d).sum() / w.sum()), float((g.w_in * g.d).sum() / g.w_in.sum())))
    m["w_lr"] = lr
    rep = pd.DataFrame(lr_report, columns=["round", "band", "spd", "n", "wmean_d_after", "wmean_d_before"])
    worst = rep[rep.n >= 20].assign(a=lambda x: x.wmean_d_after.abs()).sort_values("a").tail(3)
    print("left/right: weighted mean d per (round, band, speed bin), worst groups with >= 20 rows after balancing:",
          "; ".join(f"{r.round} {r.band} {r.spd} n{r.n} {r.wmean_d_before:+.3f} -> {r.wmean_d_after:+.3f}" for r in worst.itertuples()))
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
    bad = []
    tol_bin = args.gate_tol if args.gate_tol is not None else LR_GATE_BIN
    tol_grp = args.gate_tol if args.gate_tol is not None else LR_GATE_GROUP
    bd = m[m.band.isin(list("BCD"))]
    for spd, g in bd.groupby("spd", observed=True):
        v = float((g.weight * g.d).sum() / g.weight.sum())
        t = args.lr_target_fast if ("B" in args.lr_target_bands and spd in fast_bins) else 0.0
        print(f"left/right gate: B-D {spd} n{len(g)} weighted mean d {v:+.3f} m (target {t:+.3f})")
        if abs(v - t) > tol_bin:
            bad.append(f"B-D {spd} {v:+.3f} vs {t:+.3f}")
    for key, g in m.groupby(["round", "band", "spd"], observed=True):
        if len(g) >= 20:
            v = float((g.weight * g.d).sum() / g.weight.sum())
            if abs(v - lr_target(key)) > tol_grp:
                bad.append(f"{key} n{len(g)} {v:+.3f} vs {lr_target(key):+.3f}")
    if args.ess_ref is not None:                          # D143: the side factors must not concentrate the weight
        ref = pd.read_parquet(args.ess_ref)
        ref["spd"] = pd.cut(ref.v_gt, LR_BINS, labels=["<54", "54-72", "72-90", ">=90"])
        ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
        for spd, g in bd.groupby("spd", observed=True):
            gr = ref[ref.band.isin(list("BCD")) & (ref.spd == spd)]
            e_new, e_ref = ess(g.weight), ess(gr.weight)
            print(f"ESS B-D {spd}: {e_new:.0f} (reference {e_ref:.0f}, {e_new / e_ref:.2f}x)")
            if e_new < 0.5 * e_ref:
                bad.append(f"ESS B-D {spd} {e_new:.0f} < half of {e_ref:.0f}")
        for key, g in m.groupby(["round", "band", "spd"], observed=True):
            if len(g) >= 20:
                share = float(g.weight.max() / g.weight.sum())
                if share > 0.25:
                    bad.append(f"{key} n{len(g)}: one row carries {share:.2f} of the group")
    if bad:
        raise SystemExit("LEFT/RIGHT GATE FAIL (D139), manifest not written: " + "; ".join(bad))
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
