#!/usr/bin/env python3
"""Step 4-② part 2: map-based tags for the selected states.

The scene's vector map comes straight from its USDZ (alpasim_utils Artifact, the
same map the AlpaSim offroad/lane scorers use, in the rollout's local frame).
For each state the GT vehicle centre (rig + rig_to_aabb along the heading) is
followed from t0 to t0 + 5 s at 0.5 s steps:

  gt_lane_change   the lane under the GT switches to a left/right neighbour
                   (adj_lanes_left/right), not to a successor (next_lanes)
  near_road_edge   the GT centre comes within 1.5 m of a road edge in the next 3 s
                   (the vehicle side within about 0.5 m; ~5 % of states in a test)
  junction         the GT passes a lane with a wait (stop) line within 5 s

Writes states_map.parquet (states.parquet + map columns, tags merged).

    python map_tags.py --states <SFT_ROOT>/states --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCENES = Path("<HOME>/jm/SFT/scenes/scenes.csv")


def yaw_of(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def densify(poly: np.ndarray, step: float = 0.5) -> np.ndarray:
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def scene_tags(scene: str, usdz: str, pack: str, t0s: list[int]) -> dict:
    from alpasim_utils.artifact import Artifact
    from scipy.spatial import cKDTree
    from trajdata.maps.vec_map_elements import MapElementType

    vmap = Artifact(source=usdz).map
    z = np.load(Path(pack) / "scene.npz")
    meta = json.loads((Path(pack) / "meta.json").read_text())
    gt_t, gt_xyz, gt_yaw = z["gt_t"], z["gt_xyz"], np.unwrap(yaw_of(z["gt_quat"]))
    off = float(meta.get("rig_to_aabb_x", 1.4))

    def centre(t):
        yaw = np.interp(t, gt_t, gt_yaw)
        x = np.interp(t, gt_t, gt_xyz[:, 0]) + off * np.cos(yaw)
        y = np.interp(t, gt_t, gt_xyz[:, 1]) + off * np.sin(yaw)
        zz = np.interp(t, gt_t, gt_xyz[:, 2])
        return np.stack([x, y, zz, yaw], -1)

    edges = [np.asarray(e.polyline.xyz)[:, :2] for e in vmap.elements.get(MapElementType.ROAD_EDGE, {}).values()]
    edge_tree = cKDTree(np.concatenate([densify(e) for e in edges if len(e) >= 2])) if edges else None

    def lane_at(p):
        try:
            cands = vmap.get_current_lane(p, max_dist=2.0, max_heading_error=np.pi / 6)
        except Exception:
            cands = []
        if not cands:
            return None
        return min(cands, key=lambda ln: float(np.min(np.linalg.norm(np.asarray(ln.center.xyz)[:, :2] - p[:2], axis=1))))

    out = {}
    for t0 in t0s:
        pts = centre(np.arange(t0, t0 + 5_000_001, 500_000))
        lanes = [lane_at(p) for p in pts]
        change, junction = "", False
        prev = None
        for ln in lanes:
            if ln is None:
                continue
            # splits/merges are everywhere in the lane graph (turn pockets, ramps) and
            # tagged 56 % of states in a 20-scene test; a stop line is the specific signal
            if len(ln.wait_line_ids) > 0:
                junction = True
            if prev is not None and ln.id != prev.id and ln.id not in prev.next_lanes:
                if ln.id in prev.adj_lanes_left:
                    change = change or "left"
                elif ln.id in prev.adj_lanes_right:
                    change = change or "right"
            prev = ln
        edge_d = np.nan
        if edge_tree is not None:
            near = centre(np.arange(t0, t0 + 3_000_001, 250_000))
            edge_d = float(edge_tree.query(near[:, :2])[0].min())
        tags = []
        if change:
            tags.append("gt_lane_change")
        if np.isfinite(edge_d) and edge_d < 1.5:
            tags.append("near_road_edge")
        if junction:
            tags.append("junction")
        out[t0] = {"map_tags": ",".join(tags), "lane_change_dir": change, "edge_dist_m": round(edge_d, 2),
                   "lane_found_frac": round(sum(l is not None for l in lanes) / len(lanes), 2)}
    return {"scene": scene, "rows": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True, help="dir with states.parquet")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t_start = time.monotonic()
    st = pd.read_parquet(args.states / "states.parquet")
    usdz = pd.read_csv(SCENES).set_index("scene_id").usdz
    jobs = st.groupby("scene_id").agg(pack=("pack", "first"), t0s=("t0_us", list))
    res, errors = {}, []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(scene_tags, s, usdz[s], r.pack, r.t0s): s for s, r in jobs.iterrows()}
        for f, s in futs.items():
            try:
                res[s] = f.result()["rows"]
            except Exception as e:  # keep going; the scene simply gets no map tags
                errors.append({"scene": s, "error": repr(e)[:300]})
    extra = pd.DataFrame([{"scene_id": s, "t0_us": t, **v} for s, rows in res.items() for t, v in rows.items()])
    st = st.merge(extra, on=["scene_id", "t0_us"], how="left")
    st["map_tags"] = st["map_tags"].fillna("")
    st["tags"] = [",".join(x for x in (a.split(",") + b.split(",")) if x) for a, b in zip(st.tags, st.map_tags)]
    st.to_parquet(args.states / "states_map.parquet", index=False)
    summary = {"states": len(st), "scenes": len(jobs), "map_errors": len(errors),
               "map_tags": st.map_tags.str.get_dummies(sep=",").sum().to_dict(),
               "lane_found_frac_mean": round(float(st.lane_found_frac.mean()), 3),
               "all_tags": st.tags.str.get_dummies(sep=",").sum().sort_values(ascending=False).to_dict(),
               "untagged": int((st.tags == "").sum()), "seconds": round(time.monotonic() - t_start, 1)}
    (args.states / "map_summary.json").write_text(json.dumps({**summary, "errors": errors[:20]}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
