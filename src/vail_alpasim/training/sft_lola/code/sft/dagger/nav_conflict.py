#!/usr/bin/env python3
"""Route prompt vs the label's turn at a junction (such labels are dropped, D91).

A label follows the human's path. Where that path turns at a junction the route prompt did not announce
('Continue straight', or the other direction), the label's direction is not in the model's inputs (figure 14:
prompt 'Continue straight' at every inference, the human turned 87 deg left at a T-junction).

A plain curve is NOT a conflict: the road shows where it goes (figure 05, a loop ramp under 'Continue straight').
So the test uses the map's lane graph:
  branch   the end of a lane the human drove (a predecessor P) where more than one successor starts, lying on the
           human path inside the first `horizon_s` of the label (4 s of the label's own path, at least 20 m)
  options  each successor's heading change over its first 25 m, from P's end heading (left +)
  turn     the human's own heading change over the 25 m of path after the branch point
  choice   the options differ by more than 30 deg
  conflict the human turned more than 30 deg at a choice the prompt did not announce:
           'straight' prompts when a straighter option existed (by more than 30 deg) or every option turned
           (a T-junction), 'left' prompts vs a right turn, 'right' prompts vs a left turn
(First version, 10-09 03:00, measured each lane's whole start-to-end heading change: it flagged 457 of 3,091 rows,
most of them turns past the label window or overlapping turn connectors at a junction entry; the label's own
6.4 s heading change had a median of 7.8 deg in those rows.)

    python nav_conflict.py --labels labels_qa.parquet --coc <SFT_ROOT>/dagger/coc/r0 --out nav_conflict.parquet [--workers 8]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

TURN_DEG = 30.0        # a lane that turns more than this is a left / right movement
BEHIND_M = 15.0        # branch points this far behind the car still count while the human's turn goes on
CHOICE_DEG = 30.0      # sibling successors that differ by more than this make a real choice of direction


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _heading_at(P: np.ndarray, d: float) -> float:
    """Heading (rad) of a polyline at arc distance d from its start (clamped to its length)."""
    seg = np.hypot(*np.diff(P[:, :2], axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    i = int(np.clip(np.searchsorted(cum, min(d, cum[-1] - 1e-6), side="right") - 1, 0, len(seg) - 1))
    return math.atan2(P[i + 1, 1] - P[i, 1], P[i + 1, 0] - P[i, 0])


def _human_lanes(T, s_from: float, s_to: float, step: float = 2.0) -> list:
    """Lanes the human drove between two arc positions, in order (best match per sample: the candidate lane whose
    centreline stays closest to the human path over the next 8 m)."""
    g, vm = T.gt, T.vmap
    seq = []
    for s in np.arange(s_from, s_to + 1e-6, step):
        X, Y, Z, YAW, _ = [float(v) for v in g.at(s)]
        cands = vm.get_current_lane(np.array([X, Y, Z, YAW]), max_dist=2.5, max_heading_error=math.radians(45))
        if not cands:
            continue
        ahead = np.array([[float(v) for v in g.at(s + d)[:2]] for d in (2.0, 4.0, 6.0, 8.0)])

        def fit(l):
            C = np.asarray(l.center.points, dtype=float)[:, :2]
            dd = np.min(np.hypot(C[None, :, 0] - ahead[:, None, 0], C[None, :, 1] - ahead[:, None, 1]), axis=1)
            return float(np.mean(dd))
        best = min(cands, key=fit)
        if not seq or seq[-1].id != best.id:
            seq.append(best)
    return seq


def branch_turns(T, s_from: float, s_to: float, look_m: float = 25.0) -> list[dict]:
    """Junction choices on the human path whose branch point lies in [s_from, s_to]:
    [{s, human_deg, options_deg}] (degrees, left +)."""
    from trajdata.maps.vec_map_elements import MapElementType
    L = T.vmap.elements[MapElementType.ROAD_LANE]
    g = T.gt
    out, seen = [], set()
    for lane in _human_lanes(T, s_from - 10.0, s_to + 10.0):
        for P in [lane] + [L[pid] for pid in lane.prev_lanes if pid in L]:
            if P.id in seen:
                continue
            seen.add(P.id)
            Pp = np.asarray(P.center.points, dtype=float)
            if len(Pp) < 2:
                continue
            end = Pp[-1, :2]
            h_P = math.atan2(Pp[-1, 1] - Pp[-2, 1], Pp[-1, 0] - Pp[-2, 0])
            # options: P's successors, plus those of P's same-direction neighbour lanes ending at the same place
            # (a turn-only lane next to a through lane, an exit lane next to the main road: the choice of lane IS
            # the choice of direction; 10-09 audit: the first rule found only ~38% of un-announced junction turns)
            succ = set(P.next_lanes)
            for aid in list(P.adj_lanes_left) + list(P.adj_lanes_right):
                A = L.get(aid)
                if A is None:
                    continue
                Ap = np.asarray(A.center.points, dtype=float)
                if len(Ap) < 2:
                    continue
                h_A = math.atan2(Ap[-1, 1] - Ap[-2, 1], Ap[-1, 0] - Ap[-2, 0])
                if abs(_wrap_deg(math.degrees(h_A - h_P))) < 30.0 and float(np.hypot(*(Ap[-1, :2] - end))) < 10.0:
                    succ |= set(A.next_lanes)
            if len(succ) < 2:
                continue
            _, j = T._gt_tree.query(end)
            if np.hypot(g.x[j] - end[0], g.y[j] - end[1]) > 3.0:
                continue                                   # this predecessor is not on the human path
            s_b = float(g.s[j])
            if not (s_from - BEHIND_M <= s_b <= s_to):
                continue                                   # a branch up to 15 m behind still counts while its turn
                                                           # is not done (09: the car is already in the junction)
            h_in = h_P
            opts = []
            for sid in succ:
                if sid in L:
                    C = np.asarray(L[sid].center.points, dtype=float)
                    if len(C) >= 2:
                        opts.append(round(_wrap_deg(math.degrees(_heading_at(C, look_m) - h_in)), 1))
            if len(opts) < 2 or max(opts) - min(opts) <= CHOICE_DEG:
                continue                                   # no real choice of direction here
            s_e = min(s_b + look_m, float(g.L_rec), s_to)  # only the part of the turn the label itself drives
            human = _wrap_deg(math.degrees(float(g.at(s_e)[3]) - float(g.at(s_b)[3])))
            s_r = max(s_b, s_from + 1.0)                   # the car's own place when the branch is behind it
            remaining = _wrap_deg(math.degrees(float(g.at(max(s_e, s_r)) [3]) - float(g.at(s_r)[3])))
            out.append({"s": round(s_b, 1), "human_deg": round(human, 1), "remaining_deg": round(remaining, 1),
                        "options_deg": sorted(opts)})
    return out


def crossing_turns(T, s_from: float, s_to: float, half_m: float = 12.5) -> list[dict]:
    """Turns of the human path inside an intersection even where the lane graph shows no split (a turn-only lane
    with one successor, a large junction): the 25 m heading change of the human path peaks above 30 deg at a place
    where some mapped lane crosses it (heading 30-150 deg off the human's). [{s, human_deg, remaining_deg, via}]"""
    g, vm = T.gt, T.vmap
    ss = np.arange(s_from, s_to + 1e-6, 2.0)
    if not len(ss):
        return []
    yaw = lambda s: float(g.at(min(max(s, 0.0), float(g.L_rec)))[3])
    h = np.array([_wrap_deg(math.degrees(yaw(min(s + half_m, s_to)) - yaw(max(s - half_m, s_from)))) for s in ss])
    i = int(np.argmax(np.abs(h)))
    if abs(h[i]) <= TURN_DEG:
        return []
    s_m = float(ss[i])
    for d in (0.0, -4.0, 4.0):
        X, Y, Z, YAW, _ = [float(v) for v in g.at(s_m + d)]
        for l in vm.get_current_lane(np.array([X, Y, Z, YAW]), max_dist=4.0, max_heading_error=math.pi):
            C = np.asarray(l.center.points, dtype=float)
            j = int(np.argmin(np.hypot(C[:, 0] - X, C[:, 1] - Y)))
            j2 = min(j + 1, len(C) - 1); j1 = j2 - 1
            hl = math.atan2(C[j2, 1] - C[j1, 1], C[j2, 0] - C[j1, 0])
            dd = abs(_wrap_deg(math.degrees(hl - YAW)))
            if 30.0 <= dd <= 150.0:
                rem = _wrap_deg(math.degrees(yaw(min(s_m + half_m, s_to)) - yaw(max(s_m - half_m, s_from))))
                return [{"s": round(s_m, 1), "human_deg": round(float(h[i]), 1), "remaining_deg": round(rem, 1),
                         "options_deg": [], "via": "crossing"}]
    return []


def prompt_dir(nav: str | None) -> str | None:
    if not nav:
        return None
    n = nav.lower()
    if "left" in n:
        return "left"
    if "right" in n:
        return "right"
    if "straight" in n or "continue" in n:
        return "straight"
    return None


def is_conflict(nav: str | None, turns: list[dict]) -> bool:
    d = prompt_dir(nav)
    if d is None:
        return False
    for b in turns:
        h = b["human_deg"]
        if abs(h) <= TURN_DEG or abs(b.get("remaining_deg", h)) <= TURN_DEG:
            continue                                       # the human went (about) straight, or the turn is done
        if d == "straight":
            if b.get("via") == "crossing":
                return True                                # a turn inside an intersection the prompt did not announce
            straighter = min(abs(o) for o in b["options_deg"]) < abs(h) - CHOICE_DEG
            all_turn = min(abs(o) for o in b["options_deg"]) > TURN_DEG
            if straighter or all_turn:
                return True
        elif (d == "left" and h < 0) or (d == "right" and h > 0):
            return True
    return False


def _one(asl, run_dir, rows, horizon_s):
    import rollout_io as rio
    import planner as PL
    import sim as S
    R = rio.load_rollout(asl, run_dir)
    T = PL.Teacher(R)
    csv = R.csv.drop_duplicates("timestamp_us").set_index("timestamp_us")
    out = []
    for r in rows:
        try:
            pose = S.csv_pose(csv.loc[int(r["t0_us"])])
            s0 = T._s_of(pose)
            fx = np.asarray(r["future_xyz"], dtype=float).reshape(64, 3)
            k = int(round(horizon_s * 10))
            path = float(np.sum(np.hypot(*np.diff(np.r_[np.zeros((1, 2)), fx[:k, :2]], axis=0).T)))
            turns = branch_turns(T, s0 - 1.0, s0 + path)
            if not any(abs(b["human_deg"]) > TURN_DEG for b in turns):
                turns += crossing_turns(T, s0, s0 + path)
            out.append({"asl": asl, "t0_us": int(r["t0_us"]), "s0": s0, "path_m": path, "branch_turns": str(turns),
                        "n_turning_branches": sum(abs(b["human_deg"]) > TURN_DEG for b in turns)})
        except Exception as e:
            out.append({"asl": asl, "t0_us": int(r["t0_us"]), "error": repr(e)[:200] + traceback.format_exc()[-200:]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--coc", required=True, help="CoC folder (per-session npz with t0_us, nav, ok)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon-s", type=float, default=6.4)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    L = pd.read_parquet(args.labels)
    L = L[L.ok.astype(bool)]
    groups = list(L.groupby(["asl", "run_dir"]))
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_one, a, rd, g[["t0_us", "future_xyz"]].to_dict("records"), args.horizon_s) for (a, rd), g in groups]
        for i, f in enumerate(as_completed(futs)):
            rows += f.result()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(futs)} rollouts, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    navs = []
    cache = {}
    for a, t in zip(df.asl, df.t0_us):
        su = Path(a).parts[-2]
        if su not in cache:
            f = Path(args.coc) / f"{su}.npz"
            cache[su] = np.load(f, allow_pickle=True) if f.exists() else None
        z = cache[su]
        nav = None
        if z is not None:
            k = np.flatnonzero((z["t0_us"] == int(t)) & z["ok"].astype(bool))
            nav = str(z["nav"][k[0]]) if len(k) else None
        navs.append(nav)
    df["nav"] = navs
    df["nav_conflict"] = [is_conflict(n, eval(b)) if isinstance(b, str) else False for n, b in zip(df.nav, df.branch_turns)]
    df.to_parquet(args.out)
    print(f"labels {len(df)} (errors {int(df.get('error', pd.Series(dtype=object)).notna().sum())}); with a turning branch "
          f"{int((df.n_turning_branches.fillna(0) > 0).sum())}; prompt conflicts {int(df.nav_conflict.sum())} -> {args.out}")


if __name__ == "__main__":
    main()
