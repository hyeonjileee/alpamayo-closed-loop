#!/usr/bin/env python3
"""Driving-situation composition of two small closed-loop test sets (R1 26, test35).

Reads the human (GT) rig trajectory and the logged traffic tracks straight from each scene's
usdz (alpasim_utils.artifact.Artifact). Rig and tracks share one frame in the usdz (checked
against the rollout.asl actor poses, which match to ~1 cm). The usdz is used rather than
rollout.asl because it has actor classes (label_class) and every track, and it is available
for all scenes of both sets.

--crosscheck additionally loads one kept rollout.asl per scene and compares the net yaw of
si.ego_recorded_ground_truth_trajectory with the usdz value (they must agree).

Usage:
  .venv/bin/python plugins/sh_driver/experiments/1119_scene_composition/scene_composition.py \
      [--crosscheck]
Writes scenes.csv next to this script.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import glob
import json
import logging
from pathlib import Path

import numpy as np
import shapely

logging.disable(logging.WARNING)  # csaps smoothing warnings from TrafficObjects

from alpasim_utils.artifact import Artifact  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ROOT = {
    "R1_26": Path("<NUREC_ROOT>/data_2601/sample_set/26.01_release"),
    "test35": Path("<NUREC_ROOT>/data_2604/sample_set/26.04_release"),
}
R1_PLAN = REPO / "plugins/sh_driver/experiments/1118_jmv1_ppt_scenes/plans/r1cfg.json"
TEST40_LIST = REPO / "plugins/jm_driver/scenes/scene_ids_2604_tmp_test_40.txt"
EVAL441 = REPO / "plugins/sh_driver/experiments/1117_jmv1_demo/data/pairing/pairs_full.csv"
ASL_RUNS = {
    "R1_26": REPO / "plugins/sh_driver/experiments/1118_jmv1_ppt_scenes/runs/r1cfg/"
    "nocfg_r1s26-retry_2601",
    "test35": REPO / "plugins/jm_driver/experiments/0908_w8_vs_q3_action_n32_2604_test40/runs/"
    "w8_n32_full_seed42_40scene",
}

VEHICLE = {"automobile", "heavy_truck", "bus", "other_vehicle", "train_or_tram_car"}
TRAILER = {"trailer"}  # not counted (it is the back of a truck already counted) but can be a lead
VRU_PED = {"person", "stroller"}
VRU_CYC = {"rider"}

DT = 0.1  # s, design doc §4.3 resampling
NEAR_M = 30.0
LANE_HALF_M = 1.8  # lateral offset from the GT path counted as "ego lane"
LEAD_MIN_S = 3.0  # cumulative time a lead must be present to count
STOP_KMH = 1.0
STOP_MIN_S = 1.0
MOVING_MPS = 1.0  # an actor is "moving" if its track speed exceeds this


# ----------------------------------------------------------------------------- scene lists
def scene_lists() -> list[tuple[str, str, int | None, str, str]]:
    """(set, uuid, test40_index, subset, category)."""
    eval441 = {r["scene"].removeprefix("clipgt-") for r in csv.DictReader(open(EVAL441))}
    out = []
    for s in json.load(open(R1_PLAN))["jobs"][0]["scenes"]:
        u = s.removeprefix("clipgt-")
        assert u not in eval441
        out.append(("R1_26", u, None, "random_2601", ""))
    cat, idx = "", 0
    for line in open(TEST40_LIST):
        line = line.strip()
        if line.startswith("# ") and line[2:3].isdigit() and ". " in line:
            cat = line.split(". ", 1)[1]
        elif line.startswith("clipgt-"):
            idx += 1
            u = line.removeprefix("clipgt-")
            if u in eval441:  # 4cb05d65 b40f4729 4176f31d fcd8cc77 780ece49
                continue
            sub = "long_tail" if idx <= 20 else "random"
            out.append(("test35", u, idx, sub, cat if idx <= 20 else ""))
    return out


# ----------------------------------------------------------------------------- geometry
def resample(t_s: np.ndarray, xy: np.ndarray, yaw: np.ndarray):
    tg = np.arange(0.0, t_s[-1] + 1e-9, DT)
    yu = np.unwrap(yaw)  # unwrap on native samples, then resample, then unwrap again
    yr = np.unwrap(np.interp(tg, t_s, yu))
    p = np.stack([np.interp(tg, t_s, xy[:, 0]), np.interp(tg, t_s, xy[:, 1])], 1)
    return tg, p, yr


def speed_kmh(p: np.ndarray) -> np.ndarray:
    v = np.linalg.norm(np.gradient(p, DT, axis=0), axis=1)
    k = 5  # 0.5 s moving average
    v = np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return v * 3.6


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def situation(net: float) -> str:
    a = abs(net)
    if a < 60:
        return "straight"
    if a < 150:
        return "left_turn" if net > 0 else "right_turn"
    return "u_turn"


def path_ahead(p: np.ndarray, i: int, yaw_i_end: float, length: float = 45.0):
    """GT path from sample i onward, extended straight past the recording end."""
    seg = p[i:]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    seg = seg[: max(int(np.searchsorted(d, length)) + 1, 1)]
    if d[min(len(d) - 1, len(seg) - 1)] < length:
        h = np.array([np.cos(yaw_i_end), np.sin(yaw_i_end)])
        seg = np.vstack([seg, seg[-1] + h * length])
    # drop duplicate points (ego standing still) so the LineString is valid
    keep = np.r_[True, np.linalg.norm(np.diff(seg, axis=0), axis=1) > 1e-3]
    seg = seg[keep]
    if len(seg) < 2:
        h = np.array([np.cos(yaw_i_end), np.sin(yaw_i_end)])
        seg = np.vstack([seg[0], seg[0] + h * length])
    return shapely.LineString(seg)


# ----------------------------------------------------------------------------- per scene
def analyse(set_name: str, uuid: str) -> dict:
    usdz = next(iter(Artifact.discover_from_glob(str(ROOT[set_name] / uuid / "*.usdz")).values()))
    rig = usdz.rig.trajectory
    ts = rig.timestamps_us.astype(np.int64)
    t_s = (ts - ts[0]) / 1e6
    xy = np.asarray(rig.positions)[:, :2].astype(float)
    yaw = np.asarray(rig.yaws, dtype=float)

    # yaw convention check: Trajectory.yaws vs path heading where the ego moves
    d = np.diff(xy, axis=0)
    mv = np.linalg.norm(d, axis=1) > 0.3
    head_err = (
        float(np.degrees(np.median(np.abs(np.angle(np.exp(1j * (yaw[:-1][mv] - np.arctan2(d[mv, 1], d[mv, 0]))))))))
        if mv.any()
        else float("nan")
    )

    tg, p, yr = resample(t_s, xy, yaw)
    rel = np.degrees(yr - yr[0])
    net = float(rel[-1])
    max_exc = float(np.max(np.abs(rel)))
    v = speed_kmh(p)
    dist = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

    stop_runs = [r for r in runs(v < STOP_KMH) if (r[1] - r[0]) * DT >= STOP_MIN_S]
    start_still = bool(v[:5].max() < STOP_KMH and v.max() > 5)
    stationary = bool(v.max() < 5)
    stops_mid = [r for r in stop_runs if r[0] > 0]  # comes to a stop after moving
    stop_s = float(sum((b - a) * DT for a, b in stop_runs))

    # ---- traffic
    n_veh = n_veh_mov = n_ped = n_cyc = 0
    peak_veh = np.zeros(len(tg), int)
    lead_mask = np.zeros(len(tg), bool)
    lead_min_gap = np.inf
    paths = {}
    for obj in usdz.traffic_objects.values():
        cls = obj.label_class
        if cls not in VEHICLE | TRAILER | VRU_PED | VRU_CYC:
            continue
        ot = obj.trajectory.timestamps_us.astype(np.int64)
        lo, hi = max(ot[0], ts[0]), min(ot[-1], ts[-1])
        if hi <= lo:
            continue
        sel = (ts[0] + tg * 1e6 >= lo) & (ts[0] + tg * 1e6 <= hi)
        if not sel.any():
            continue
        oxy = np.asarray(obj.trajectory.positions)[:, :2].astype(float)
        tq = ts[0] + tg[sel] * 1e6
        a_xy = np.stack([np.interp(tq, ot, oxy[:, 0]), np.interp(tq, ot, oxy[:, 1])], 1)
        dd = np.linalg.norm(a_xy - p[sel], axis=1)
        near = dd < NEAR_M
        if not near.any():
            continue
        if len(ot) > 1:
            ov = np.linalg.norm(np.diff(oxy, axis=0), axis=1) / np.maximum(np.diff(ot) / 1e6, 1e-3)
            moving = bool(np.percentile(ov, 90) > MOVING_MPS)
        else:
            moving = False
        if cls in VRU_PED:
            n_ped += 1
            continue
        if cls in VRU_CYC:
            n_cyc += 1
            continue
        idx = np.flatnonzero(sel)
        if cls in VEHICLE:
            n_veh += 1
            n_veh_mov += moving
            peak_veh[idx[near]] += 1
        # lead: on the GT path ahead (lateral < LANE_HALF_M), same direction, its rear end
        # 0..30 m ahead of the rig origin (s measured along the GT path)
        half_len = float(obj.aabb.x) / 2
        oyaw = np.unwrap(np.asarray(obj.trajectory.yaws, dtype=float))
        a_yaw = np.interp(tq, ot, oyaw)
        for k, i in enumerate(idx):
            if dd[k] > NEAR_M + half_len + 2:
                continue
            if i not in paths:
                paths[i] = path_ahead(p, i, yr[-1])
            ln = paths[i]
            pt = shapely.Point(a_xy[k])
            s = ln.project(pt)
            if s <= 0.5 or s - half_len > NEAR_M:
                continue
            if ln.distance(pt) > LANE_HALF_M:
                continue
            q = ln.interpolate(min(s + 1.0, ln.length))
            q0 = ln.interpolate(max(s - 1.0, 0.0))
            ph = np.arctan2(q.y - q0.y, q.x - q0.x)
            if abs(np.angle(np.exp(1j * (a_yaw[k] - ph)))) > np.radians(45):
                continue
            lead_mask[i] = True
            lead_min_gap = min(lead_min_gap, s - half_len)
    lead_s = float(lead_mask.sum() * DT)

    labels = {}
    lj = ROOT[set_name] / uuid / "labels.json"
    if lj.exists():
        L = json.load(open(lj))
        labels = {f"lbl_{k}": "|".join(map(str, v)) if isinstance(v, list) else str(v) for k, v in L.items()}

    return dict(
        gt_dur_s=round(float(tg[-1]), 1),
        gt_net_yaw_deg=round(net, 1),
        situation=situation(net),
        gt_max_abs_yaw_deg=round(max_exc, 1),
        yaw_vs_heading_med_err_deg=round(head_err, 2),
        gt_dist_m=round(dist, 1),
        gt_mean_kmh=round(float(v.mean()), 1),
        gt_max_kmh=round(float(v.max()), 1),
        gt_start_kmh=round(float(v[:5].mean()), 1),
        gt_end_kmh=round(float(v[-5:].mean()), 1),
        gt_stop_total_s=round(stop_s, 1),
        gt_stops=bool(stop_runs),
        gt_comes_to_stop=bool(stops_mid),
        gt_starts_from_standstill=start_still,
        gt_stationary=stationary,
        n_veh_30m=n_veh,
        n_veh_moving_30m=n_veh_mov,
        peak_veh_30m=int(peak_veh.max()),
        mean_veh_30m=round(float(peak_veh.mean()), 1),
        n_ped_30m=n_ped,
        n_rider_30m=n_cyc,
        lead_s=round(lead_s, 1),
        lead_frac=round(lead_s / max(tg[-1], DT), 2),
        has_lead=lead_s >= LEAD_MIN_S,
        lead_min_gap_m=round(lead_min_gap, 1) if np.isfinite(lead_min_gap) else "",
        **labels,
    )


def derived(r: dict) -> dict:
    a, m = abs(r["gt_net_yaw_deg"]), r["gt_max_abs_yaw_deg"]
    if r["situation"] != "straight":
        shape = r["situation"]
    elif a >= 15 or m >= 20:
        shape = "gentle_curve"
    elif m >= 4 and a < 0.6 * m:
        shape = "swerve_or_lane_change"  # yaw goes out and comes back
    else:
        shape = "straight"
    v = r["gt_mean_kmh"]
    band = "<20" if v < 20 else ("20-60" if v <= 60 else ">60")
    pk = r["peak_veh_30m"]
    dens = "low" if pk <= 5 else ("medium" if pk <= 12 else "high")
    if r["gt_stationary"]:
        sg = "stationary"
    elif r["gt_starts_from_standstill"] and r["gt_comes_to_stop"]:
        sg = "start_and_stop"
    elif r["gt_starts_from_standstill"]:
        sg = "start_from_standstill"
    elif r["gt_comes_to_stop"]:
        sg = "comes_to_stop"
    else:
        sg = "no_stop"
    return dict(shape=shape, speed_band_mean_kmh=band, density_band=dens, stop_go=sg)


# ----------------------------------------------------------------------------- cross-check
def asl_net_yaw(set_name: str, uuid: str) -> tuple[float, float] | None:
    from omegaconf import OmegaConf

    from eval.asl_loader import load_scenario_eval_input_from_asl
    from eval.schema import EvalConfig

    run = ASL_RUNS[set_name]
    f = sorted(glob.glob(str(run / "rollouts" / f"clipgt-{uuid}" / "*" / "rollout.asl")))
    if not f:
        return None
    cfg = OmegaConf.merge(OmegaConf.structured(EvalConfig), OmegaConf.load(run / "eval-config.yaml"))
    si = asyncio.run(load_scenario_eval_input_from_asl(f[0], cfg, {}, {"run_uuid": "x", "run_name": "x"}))
    g = si.ego_recorded_ground_truth_trajectory
    t = (g.timestamps_us.astype(np.int64) - int(g.timestamps_us[0])) / 1e6
    _, _, yr = resample(t, np.asarray(g.positions)[:, :2], np.asarray(g.yaws, dtype=float))
    return float(np.degrees(yr[-1] - yr[0])), float(t[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crosscheck", action="store_true")
    ap.add_argument("--out", default=str(HERE / "scenes.csv"))
    a = ap.parse_args()
    rows = []
    for set_name, uuid, i40, sub, cat in scene_lists():
        r = dict(set=set_name, scene=f"clipgt-{uuid}", short=uuid[:8], test40_index=i40 or "",
                 subset=sub, longtail_category=cat, dropped_in_34=(uuid.startswith("febd36c4")))
        r.update(analyse(set_name, uuid))
        r.update(derived(r))
        if a.crosscheck:
            c = asl_net_yaw(set_name, uuid)
            r["asl_net_yaw_deg"] = "" if c is None else round(c[0], 1)
            r["asl_gt_dur_s"] = "" if c is None else round(c[1], 1)
        rows.append(r)
        print(f"{set_name:7s} {uuid[:8]} {r['situation']:10s} net={r['gt_net_yaw_deg']:7.1f} "
              f"max={r['gt_max_abs_yaw_deg']:6.1f} v={r['gt_mean_kmh']:5.1f}/{r['gt_max_kmh']:5.1f} "
              f"veh={r['n_veh_30m']:3d} pk={r['peak_veh_30m']:2d} ped={r['n_ped_30m']:2d} "
              f"lead={r['lead_s']:4.1f}s {r['stop_go']} {r.get('asl_net_yaw_deg', '')}", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
