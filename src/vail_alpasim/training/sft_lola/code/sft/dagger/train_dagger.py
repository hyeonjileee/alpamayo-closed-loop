#!/usr/bin/env python3
"""DAgger training: sft/train.py's q3_fm loop on a mix of SFT rows and DAgger rows (DAGGER.md 8). Runs inside the
submission image, like train.py.

This is a copy of train.py's main loop (train.py is frozen while the SFT queue uses it, DAGGER.md 13) with these
changes only; everything else (q3_fm objective, Q3 inside the loss, anchor, chain draws, seed-42 fraction, LoRA,
optimiser, schedule, logging) is train.py's:

  rows      SFT rows from the SFT manifest (subset train, drawn with the manifest weights and the acceleration
            balance against SFT validation, as train.py does) and DAgger rows from a DAgger manifest (drawn with its
            own weights and, D92, the same acceleration balance against SFT validation, raked to keep the band
            shares: the band shares and the x2 failed-excursion factor tilted them to braking, weighted accel_1p6
            -0.10 vs -0.04 m/s^2), in fixed shares (--dagger-frac), shuffled together
  DAgger    label  = the recovery planner's trajectory (labels.py: 64 positions + rotations in the t0 ego frame,
  rows               checked in the image by label_qa.py), turned into the action by the same gt_action
            CoC    = what the driver generated at that tick (coc_from_rollout.py, per session), with its perplexity
            nav    = the driver's nav text at that tick (audit)
            inputs = frames / ego history from the DAgger pack (pack.py; same format as the SFT packs)
            tags   = "dagger" (never "plain", so a keep loss would not pull them back)
  curvature --curv-on all | dagger | none: which rows get the speed-scaled curvature weight (--curv-speed-ref,
  weight    --curv-speed-max). D79 put it on DAgger rows and kept the SFT rows on the start model's own loss; the
            start model is WK@final (D82), which was itself trained with it on all rows, so "all" keeps both
  start     --init-lora (the start model's LoRA)
  accel off --dagger-accel-off-bands (default none, 10-09 probe 2): DAgger rows of these bands get no acceleration
            loss (curvature only). The fit probe (D99) learned their braking as a slow-down everywhere, even in
            lagging (E) states and near the path (A). --dagger-accel-on-ids F.parquet (default none, 10-11 P5c): the
            rows listed there (moment_id, optional w_lon weight) keep the acceleration loss even in an accel-off band
            (B-D rows off the path both sideways and in pace, list by the SFT session, D117)
  keep ref  --keep-ref L.pt --keep-channels both --keep-on sft (default off, 10-09 P2): the keep loss pulls the SFT rows'
            velocities toward the start model's own (a frozen copy of its LoRA in buffers), on both channels with
            the main loss's channel weights, so normal driving is held while the DAgger rows teach the recovery.
            Without --keep-ref the keep loss pulls toward the pre-SFT model (lora_disabled), curvature only.
  keep boost --keep-boost 5 --keep-boost-heading 15 --keep-boost-tags turn,gt_lane_change --keep-boost-speed 1.94 (default
            off, 10-10 P3, D108): the SFT rows where P2 broke in closed loop (big turns, lane changes, stopping) get the
            keep weight times the boost. --keep-boost-decel A --keep-boost-decel-speed V (P4): also rows slowing down
            (a1.6 < A) below V. --keep-boost-accel A --keep-boost-accel-speed V (default off, 10-11 P5a): also rows
            speeding up (a1.6 > A) below V, against the slow pull-away that ends passes early (rear-ended, D86)
  lon phase --main-curv-off --keep-accel-col keep_accel (default off, 10-14 D153, SFT session): a longitudinal-only phase.
            The main (and anchor) loss sees the acceleration channel only; the keep loss toward --keep-ref holds the
            curvature channel with the same speed-scaled weight the main loss would have used ((v/R)^2, so high-speed
            steering is held as tightly as it was taught), and the acceleration channel with the per-row weight from the
            SFT manifest column (0 = learn this row's speed freely, 1 = also hold its speed to the reference). Use with
            --keep-channels both --keep-on sft and --dagger-frac 0 (no DAgger rows).
  actions   --dagger-actions (default none, D100 P1): an npz of normalized target actions per moment (on-policy
            labels: the model's own sample or an SDEdit completion of the planner label) used instead of
            gt_action(label); the label file still gives the speed for the curvature weight and the loss mask.
            Planner labels learned directly spread their average tendency (turning less, a speed bias) over normal
            driving (D100)

    # mini test (DAGGER.md 1.2 e): one GPU, 4,000 draws
    python train_dagger.py --dagger-manifest dm.parquet --dagger-labels labels.npz --init-lora WK.pt \
        --out <SFT_ROOT>/dagger/runs/mini_r0 --samples 4000 --batch 16 --lr 1e-4 --objective q3_fm \
        --curv-speed-ref 5 --curv-speed-max 25 --curv-on all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # sft/
import data                                                          # noqa: E402
import lora as lora_mod                                              # noqa: E402
import runtime_io                                                    # noqa: E402
import train as T                                                    # noqa: E402  (flow_batch, onpolicy_states, draw_order, Prefetch)


class DaggerPrefetch(T.Prefetch):
    """train.Prefetch for mixed rows: DAgger rows carry their own label, CoC table and nav."""

    def __init__(self, inputs, rows, coc_dir, slack, labels, threads: int = 4, depth: int = 8):
        self.labels = labels
        self.dcoc: dict[str, dict] = {}
        super().__init__(inputs, rows, coc_dir, slack, threads, depth)

    def _dagger_coc(self, coc_file: str, t0: int) -> tuple[str, float]:
        with self.lock:
            if coc_file not in self.dcoc:
                z = np.load(coc_file)
                self.dcoc[coc_file] = {int(t): (str(c), float(p)) for t, c, p, ok in zip(z["t0_us"], z["coc"], z["ppl"], z["ok"]) if ok}
                if len(self.dcoc) > 512:
                    self.dcoc.pop(next(iter(self.dcoc)))
            return self.dcoc[coc_file][t0]

    def _work(self):
        while True:
            with self.lock:
                i = next(self.idx, None)
            if i is None:
                self.q.put(None)
                return
            r = self.rows[i]
            try:
                if r.get("source") == "dagger":
                    mi = self.inputs.make(r["pack"], int(r["t0_us"]), r["nav_text"], self.slack, with_label=False)
                    lab = self.labels[r["moment_id"]]
                    fx, fr, vm = lab[:3]
                    if len(lab) > 3:                       # --dagger-actions: the target action itself
                        mi["label_action"] = torch.from_numpy(lab[3])[None]
                    mi["future_xyz"] = torch.from_numpy(fx)[None, None]
                    mi["future_rot"] = torch.from_numpy(fr)[None, None]
                    mi["loss_mask"] = vm
                    mi["coc"], mi["ppl"] = self._dagger_coc(r["coc_file"], int(r["t0_us"]))
                    mi["plain"] = False
                else:
                    mi = self.inputs.make(r["pack"], int(r["t0_us"]), r["nav_text"], self.slack, with_label=True)
                    mi["coc"] = self._coc(r["scene_id"], int(r["t0_us"]))
                    mi["ppl"] = self.cocs[r["scene_id"]][int(r["t0_us"])]["ppl"]
                    tags = r.get("tags")
                    mi["plain"] = not (tags.strip() if isinstance(tags, str) else "")
                mi["nav"] = r["nav_text"]
                mi["row"] = i
                self.q.put(mi)
            except Exception as e:
                self.q.put({"error": repr(e)[:300], "row": i})


class lora_reference:
    """`with lora_reference(): ...` runs the expert with the reference LoRA (--keep-ref, e.g. WK@final) instead of the
    one being trained. lora.lora_disabled() runs the pre-SFT model, so the old keep loss pulled toward that, undoing
    the SFT (<SRV>-53 / <SRV>-81, 10-09). The reference sits in buffers; the trained parameters are never touched."""
    active = False

    def __enter__(self):
        self.prev, lora_reference.active = lora_reference.active, True

    def __exit__(self, *exc):
        lora_reference.active = self.prev


_lora_forward = lora_mod.LoRALinear.forward


def _forward_with_reference(self, x):
    if lora_reference.active and hasattr(self, "ref_A"):
        h = self.dropout(x)
        return self.base(x) + (h @ self.ref_A.to(h.dtype).T @ self.ref_B.to(h.dtype).T) * self.scaling
    return _lora_forward(self, x)


lora_mod.LoRALinear.forward = _forward_with_reference


def attach_reference(model, path, device) -> int:
    sd = torch.load(path, map_location="cpu")
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, lora_mod.LoRALinear):
            mod.register_buffer("ref_A", sd[f"{name}.lora_A"].to(device, torch.float32), persistent=False)
            mod.register_buffer("ref_B", sd[f"{name}.lora_B"].to(device, torch.float32), persistent=False)
            n += 1
    return n


def load_labels(path: str) -> dict:
    """moment_id -> (future_xyz, future_rot, loss mask over the 64 points; False = past the recording)."""
    z = np.load(path)
    # no silent fallback (readiness audit): without the mask every made-up point past the recording would be learned
    assert "valid" in z.files, f"{path} has no 'valid' loss mask (build_dagger_manifest.py writes it)"
    valid = z["valid"]
    return {str(k): (fx.astype(np.float32), fr.astype(np.float32), v.astype(np.float32))
            for k, fx, fr, v in zip(z["keys"], z["future_xyz"], z["future_rot"], valid)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("<SFT_ROOT>/manifest.parquet"), help="SFT manifest")
    ap.add_argument("--coc-dir", type=Path, default=Path("<SFT_ROOT>/coc"), help="SFT CoC folder")
    ap.add_argument("--dagger-manifest", type=Path, required=True)
    ap.add_argument("--dagger-labels", type=Path, required=True)
    ap.add_argument("--dagger-frac", type=float, default=0.4)
    ap.add_argument("--curv-on", choices=["all", "dagger", "none"], default="all")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", default="train")
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--k-draws", type=int, default=4)
    ap.add_argument("--uncond", type=float, default=0.5)
    ap.add_argument("--early-weight", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--pose-slack", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--no-accel-balance", action="store_true")
    ap.add_argument("--no-dagger-accel-balance", action="store_true", help="balance the SFT rows only (before D92)")
    ap.add_argument("--dagger-keep-cols", action="store_true",
                    help="lonD (D158, default off): DAgger rows carry --keep-accel-col and the keep-boost inputs "
                         "(speed_mps, heading_change_5s_deg, accel_1p6) from the DAgger manifest and are boosted like SFT "
                         "rows; rows in --dagger-accel-off-bands keep their speed-channel keep (held only)")
    ap.add_argument("--weight-mix", type=float, default=1.0)
    ap.add_argument("--attn-lr-mult", type=float, default=1.0)
    ap.add_argument("--keep-weight", type=float, default=0.0)
    ap.add_argument("--keep-on", choices=["plain", "all", "sft"], default="plain",
                    help="rows with the keep loss: plain SFT rows (no tags), all rows, or every SFT row")
    ap.add_argument("--keep-ref", type=Path, default=None,
                    help="keep toward this LoRA (e.g. the start model WK@final) instead of the pre-SFT model")
    ap.add_argument("--keep-boost", type=float, default=1.0,
                    help="keep weight multiplier on SFT rows that match --keep-boost-tags / -heading / -speed (P3)")
    ap.add_argument("--keep-boost-tags", default="", help="comma list of tag substrings, e.g. turn,gt_lane_change")
    ap.add_argument("--keep-boost-heading", type=float, default=0.0, help="|heading change over 5 s| above this (deg)")
    ap.add_argument("--keep-boost-speed", type=float, default=0.0, help="GT speed below this (m/s)")
    ap.add_argument("--keep-boost-decel", type=float, default=0.0,
                    help="GT acceleration at 1.6 s below this (m/s^2, negative; 0 = off) ...")
    ap.add_argument("--keep-boost-decel-speed", type=float, default=8.33, help="... at GT speed below this (m/s)")
    ap.add_argument("--keep-boost-accel", type=float, default=0.0,
                    help="GT acceleration at 1.6 s above this (m/s^2, positive; 0 = off) ...")
    ap.add_argument("--keep-boost-accel-speed", type=float, default=11.1, help="... at GT speed below this (m/s)")
    ap.add_argument("--keep-channels", choices=["curv", "both"], default="curv",
                    help="keep loss on curvature only (old) or on both channels with the main loss's channel weights")
    ap.add_argument("--curv-weight", type=float, default=1.0)
    ap.add_argument("--main-curv-off", action="store_true",
                    help="D153 lon phase: the main and anchor losses use the acceleration channel only (keep is unchanged)")
    ap.add_argument("--keep-accel-col", default=None,
                    help="D153 lon phase: SFT manifest column with the per-row weight of the acceleration channel in the keep "
                         "loss (with --keep-channels both; rows without it count 1)")
    # defaults = the decided mini-test recipe (D85: curvature weighting on every row, as WK@final was trained:
    # runs/v2_WK/args.json curv_speed_ref 5, max 25); sft/train.py's defaults (0, 6) would silently turn it off
    ap.add_argument("--curv-speed-ref", type=float, default=5.0)
    ap.add_argument("--curv-speed-max", type=float, default=25.0)
    ap.add_argument("--log-samples", action="store_true")
    ap.add_argument("--init-lora", type=Path, required=True,
                    help="start LoRA (DAgger continues the start model, D71/D82: <SFT_ROOT>/runs/v2_WK/lora_final.pt)")
    ap.add_argument("--objective", choices=["fm_branches", "q3_onpolicy", "q3_fm"], default="q3_fm")
    ap.add_argument("--step-weight", choices=["velocity", "endpoint"], default="velocity")
    ap.add_argument("--chain-draws", type=int, default=2)
    ap.add_argument("--anchor", type=float, default=0.25)
    ap.add_argument("--seed42-frac", type=float, default=0.5)
    ap.add_argument("--allow-config-mismatch", action="store_true",
                    help="run even if the SFT-row settings differ from the start model's own args.json")
    ap.add_argument("--dagger-actions", type=Path, default=None,
                    help="npz (keys, action (n, 64, 2) normalized): DAgger targets used as they are instead of "
                         "gt_action(label); the label file still gives the speed for the curvature weight and the "
                         "loss mask (on-policy labels, D100 P1)")
    ap.add_argument("--dagger-accel-off-bands", default="",
                    help="DAgger bands trained on curvature only, e.g. ABCD (default: none)")
    ap.add_argument("--dagger-accel-on-ids", type=Path, default=None,
                    help="parquet (moment_id, optional w_lon): these DAgger rows keep the acceleration loss (times "
                         "w_lon) even in an --dagger-accel-off-bands band (P5c; default: none)")
    ap.add_argument("--max-dagger-input-errors", type=float, default=0.01,
                    help="stop if more than this share of DAgger rows fail to load (after 200 of them)")
    args = ap.parse_args()
    T.args = args                                     # train.onpolicy_states reads train.args
    # the SFT rows must be drawn and weighted the way the start model was trained (D71, D85; readiness audit): WK@final
    # used weights + curvature 5/25, the v3 runs (B64, B32) uniform draws without curvature weighting
    start_args = Path(args.init_lora).parent / "args.json"
    if start_args.exists():
        sa = json.loads(start_args.read_text())
        want = {"uniform": bool(sa.get("uniform", False)), "weight_mix": float(sa.get("weight_mix", 1.0)),
                "no_accel_balance": bool(sa.get("no_accel_balance", False)), "subset": sa.get("subset"),
                "objective": sa.get("objective"), "rank": sa.get("rank"), "alpha": sa.get("alpha"),
                "k_draws": sa.get("k_draws"), "uncond": sa.get("uncond"), "early_weight": sa.get("early_weight"),
                "keep_weight": sa.get("keep_weight"), "curv_weight": sa.get("curv_weight"), "step_weight": sa.get("step_weight"),
                "chain_draws": sa.get("chain_draws"), "anchor": sa.get("anchor"), "seed42_frac": sa.get("seed42_frac")}
        if args.keep_ref is not None:
            want.pop("keep_weight")                   # a keep loss toward the start model is new here on purpose
        cur = {k: getattr(args, k) for k in want}
        cur["alpha"] = args.alpha or 2.0 * args.rank      # main() resolves the default the same way
        if args.curv_on != "dagger":                  # curvature weighting on the SFT rows must match the start model
            want.update(curv_speed_ref=float(sa.get("curv_speed_ref", 0.0)), curv_speed_max=float(sa.get("curv_speed_max", 6.0)))
            cur.update(curv_speed_ref=args.curv_speed_ref, curv_speed_max=args.curv_speed_max)
        bad = {k: (cur[k], want[k]) for k in want if want[k] is not None and cur[k] != want[k]}
        if bad and not args.allow_config_mismatch:
            raise SystemExit(f"settings differ from the start model ({start_args}): {bad} (this run, start model). "
                             "Match them (e.g. a uniform start model: --uniform --curv-on dagger) or pass --allow-config-mismatch")
    elif not args.allow_config_mismatch:
        raise SystemExit(f"no {start_args} to check the SFT-row settings against; pass --allow-config-mismatch to run anyway")

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}"
    torch.cuda.set_device(local)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    alpha = args.alpha or 2.0 * args.rank
    slack = args.pose_slack if args.pose_slack is not None else int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)

    import pandas as pd
    from q2b04 import modeling
    # --- SFT rows: exactly train.py's selection, weights and acceleration balance
    full = pd.read_parquet(args.manifest)
    man = data.select_subset(full, args.subset)
    weights = np.ones(len(man)) if args.uniform else man["weight"].to_numpy(float)
    if not args.uniform and args.weight_mix != 1.0:
        weights = (1.0 - args.weight_mix) + args.weight_mix * weights
    accel_fix = {}
    edges = [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf]
    val_bins = pd.cut(full.loc[full.split == "val", "accel_1p6"], edges, labels=False) if "accel_1p6" in full else None
    if not args.no_accel_balance and "accel_1p6" in man:
        bins = pd.cut(man["accel_1p6"], edges, labels=False).to_numpy()
        for b in range(len(edges) - 1):
            idx = bins == b
            want = float((val_bins == b).mean())
            have = weights[idx].sum() / weights.sum()
            if have > 0:
                weights[idx] *= want / have
                accel_fix[b] = round(want / have, 3)
    assert np.isfinite(weights).all() and (weights > 0).any(), "SFT weights not finite / all zero"
    n_d = int(round(args.samples * args.dagger_frac))
    n_s = args.samples - n_d
    order_s = T.draw_order(weights, n_s, args.seed)
    extra_s = [c for c in ("heading_change_5s_deg", "speed_mps", "accel_1p6") if c in man]
    if args.keep_accel_col:
        assert args.keep_accel_col in man, f"--keep-accel-col {args.keep_accel_col} not in the SFT manifest"
        assert args.keep_channels == "both", "--keep-accel-col needs --keep-channels both"
        extra_s.append(args.keep_accel_col)
    rows_s = man.iloc[order_s][["scene_id", "t0_us", "pack", "nav_text", "tags"] + extra_s].assign(source="sft").to_dict("records")

    def keep_boosted(r) -> bool:                       # --keep-boost-*: SFT rows held harder to the start model (P3)
        tags = r.get("tags") if isinstance(r.get("tags"), str) else ""
        if args.keep_boost_tags and any(t and t in tags for t in args.keep_boost_tags.split(",")):
            return True
        h = r.get("heading_change_5s_deg")
        if args.keep_boost_heading > 0 and h is not None and abs(float(h)) > args.keep_boost_heading:
            return True
        v = r.get("speed_mps")
        if args.keep_boost_speed > 0 and v is not None and float(v) < args.keep_boost_speed:
            return True
        a = r.get("accel_1p6")                         # P4: slowing down at low speed (approaching a stop / a lead)
        if (args.keep_boost_decel < 0 and a is not None and v is not None and float(a) < args.keep_boost_decel
                and float(v) < args.keep_boost_decel_speed):
            return True
        return bool(args.keep_boost_accel > 0 and a is not None and v is not None   # P5a: pulling away / speeding up
                    and float(a) > args.keep_boost_accel and float(v) < args.keep_boost_accel_speed)
    for r in rows_s:
        r["keep_boost"] = keep_boosted(r)
    # --- DAgger rows
    dm = pd.read_parquet(args.dagger_manifest)
    dw = dm["weight"].to_numpy(float)
    assert np.isfinite(dw).all() and (dw > 0).all(), "DAgger weights not finite / positive"
    accel_fix_d = {}
    if not (args.no_accel_balance or args.no_dagger_accel_balance) and "accel_1p6" in dm and val_bins is not None:
        # D92: D57's rule inside the DAgger rows, raked so the band shares stay exactly as the manifest set them
        # (iterative proportional fitting over band x acceleration bin). Mini r0 v2: weighted accel_1p6 -0.101 ->
        # -0.037 (SFT val -0.039); F still brakes (-0.54 -> -0.35), E still speeds up (+0.53 -> +0.49)
        dbins = pd.cut(dm["accel_1p6"], edges, labels=False).to_numpy()
        want = np.array([float((val_bins == b).mean()) for b in range(len(edges) - 1)])
        bands = dm["band"].to_numpy()
        band_share = {b: dw[bands == b].sum() / dw.sum() for b in np.unique(bands)}
        dw0 = dw.copy()
        for _ in range(100):
            for b in range(len(edges) - 1):
                idx = dbins == b
                if dw[idx].sum() > 0:
                    dw[idx] *= want[b] / (dw[idx].sum() / dw.sum())
            for bb, sh in band_share.items():
                idx = bands == bb
                dw[idx] *= sh / (dw[idx].sum() / dw.sum())
        dw = dw / dw.mean()
        accel_fix_d = {"mean_before": round(float(np.average(dm["accel_1p6"], weights=dw0)), 4),
                       "mean_after": round(float(np.average(dm["accel_1p6"], weights=dw)), 4),
                       "factor_min": round(float((dw / (dw0 / dw0.mean())).min()), 3),
                       "factor_max": round(float((dw / (dw0 / dw0.mean())).max()), 3)}
    order_d = T.draw_order(dw, n_d, args.seed + 1)

    def drawn(df, order):                              # what the draws really hold (train.py's drawn_mean_accel)
        if "accel_1p6" not in df:
            return None
        a = df["accel_1p6"].to_numpy(float)[order]
        a = a[np.isfinite(a)]
        return {"mean": round(float(a.mean()), 4),
                "bins": [round(float(x), 4) for x in np.bincount(pd.cut(a, edges, labels=False), minlength=5) / len(a)]}
    extra_d = []
    if args.dagger_keep_cols:                      # lonD (D158): per-row speed hold and keep boost for the DAgger rows
        extra_d = [c for c in ("speed_mps", "heading_change_5s_deg", "accel_1p6") if c in dm]
        if args.keep_accel_col:
            assert args.keep_accel_col in dm, f"--dagger-keep-cols: {args.keep_accel_col} not in the DAgger manifest"
            extra_d.append(args.keep_accel_col)
    rows_d = dm.iloc[order_d][["moment_id", "scene_id", "t0_us", "pack", "nav_text", "coc_file"]
                              + (["band"] if "band" in dm else []) + extra_d].assign(source="dagger", tags="dagger").to_dict("records")
    if args.dagger_keep_cols:
        for r in rows_d:
            r["keep_boost"] = keep_boosted(r)
    assert not args.dagger_accel_off_bands or "band" in dm, "--dagger-accel-off-bands needs a band column"
    accel_on = {}                                  # --dagger-accel-on-ids: moment_id -> acceleration weight (P5c)
    if args.dagger_accel_on_ids is not None:
        ids = pd.read_parquet(args.dagger_accel_on_ids)
        w_lon = ids["w_lon"].astype(float) if "w_lon" in ids else pd.Series(1.0, index=ids.index)
        accel_on = dict(zip(ids["moment_id"].astype(str), w_lon))
        unknown = set(accel_on) - set(dm["moment_id"].astype(str))
        assert not unknown, f"{len(unknown)} --dagger-accel-on-ids rows not in the DAgger manifest"
        assert all(np.isfinite(w) and w >= 0 for w in accel_on.values()), "w_lon not finite / negative"
    labels = load_labels(str(args.dagger_labels))
    missing = {r["moment_id"] for r in rows_d} - set(labels)
    assert not missing, f"{len(missing)} DAgger rows without a label"
    if args.dagger_actions is not None:            # on-policy targets (D100 P1): the action replaces gt_action(label)
        za = np.load(args.dagger_actions)
        acts = {str(k): a.astype(np.float32) for k, a in zip(za["keys"], za["action"])}
        missing = {r["moment_id"] for r in rows_d} - set(acts)
        assert not missing, f"{len(missing)} DAgger rows without a target action"
        labels = {k: (*v, acts[k]) for k, v in labels.items() if k in acts}
    rows_all = rows_s + rows_d
    rng = random.Random(args.seed)
    rng.shuffle(rows_all)
    rows = rows_all[rank::world]

    model = runtime_io.load_model(device)
    processor = runtime_io.load_processor(model)
    inputs = data.Inputs(processor, model.tokenizer)
    policy = bm = None
    if args.objective in ("q3_onpolicy", "q3_fm"):
        import jm_b858q3_runtime.model as bm
        ckpts, _ = bm.validate_q_root(Path("/app/jm_b858q3/checkpoints/b858_q3"))
        policy = bm.Float32QEnsemblePolicy(ckpts, device=torch.device(device), action_penalty=0.0)
    names = lora_mod.inject(model, rank=args.rank, alpha=alpha)
    if args.init_lora is not None:
        lora_mod.load_state_dict(model, torch.load(args.init_lora, map_location="cpu"))
    n_ref = attach_reference(model, args.keep_ref, device) if args.keep_ref is not None else 0
    trainable, total = lora_mod.freeze_except_lora(model)
    params = lora_mod.parameters(model)
    attn = [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B")) and ".self_attn." in n]
    other = [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B")) and ".self_attn." not in n]
    opt = torch.optim.AdamW([{"params": other, "lr": args.lr}, {"params": attn, "lr": args.lr * args.attn_lr_mult}],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps = math.ceil(len(rows) / args.batch)
    warm = max(1, int(args.warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, steps - warm))))))
    tw = torch.ones(data.N_FUTURE, device=device)
    tw[:16] = args.early_weight
    tw = tw / tw.mean()
    cw = torch.tensor([1.0, args.curv_weight], device=device)

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "args.json").write_text(json.dumps({**vars(args), "alpha": alpha, "pose_slack": slack,
                                                         "world": world}, indent=1, default=str))
    log = (args.out / "train.jsonl").open("a") if rank == 0 else None
    if args.log_samples:  # every rank writes its own file; rank 0 may not have created the folder yet (D89, B32 10-09 01:37)
        args.out.mkdir(parents=True, exist_ok=True)
    slog = (args.out / f"samples.r{rank}.jsonl").open("a") if args.log_samples else None

    def note(**kw):
        if log:
            print(json.dumps(kw), file=log, flush=True)

    note(event="start", lora_linears=len(names), trainable=trainable, total=total, sft_rows=len(man), dagger_rows=len(dm),
         draws_sft=n_s, draws_dagger=n_d, draws_per_gpu=len(rows), steps=steps, objective=args.objective,
         chain_draws=args.chain_draws, anchor=args.anchor, world=world, accel_balance=accel_fix,
         dagger_unique_drawn=len({r["moment_id"] for r in rows_d}), curv_on=args.curv_on,
         curv_speed_ref=args.curv_speed_ref, curv_speed_max=args.curv_speed_max, init_lora=str(args.init_lora),
         accel_balance_dagger=accel_fix_d, drawn_accel_sft=drawn(man, order_s), drawn_accel_dagger=drawn(dm, order_d),
         val_accel_bins=[round(float(x), 4) for x in np.bincount(val_bins.dropna().astype(int), minlength=5) / val_bins.notna().sum()]
         if val_bins is not None else None,
         dagger_band_draws=dm["band"].iloc[order_d].value_counts(normalize=True).round(4).to_dict() if "band" in dm else None,
         dagger_accel_off_bands=args.dagger_accel_off_bands,
         dagger_accel_on_ids=dict(file=str(args.dagger_accel_on_ids), rows=len(accel_on),
                                  drawn=sum(str(r["moment_id"]) in accel_on for r in rows_d),
                                  w_lon_mean=round(float(np.mean(list(accel_on.values()))), 4))
         if args.dagger_accel_on_ids is not None else None,
         dagger_actions=str(args.dagger_actions) if args.dagger_actions else None,
         lon_phase=dict(main_curv_off=args.main_curv_off, keep_accel_col=args.keep_accel_col),
         keep=dict(weight=args.keep_weight, on=args.keep_on, ref=str(args.keep_ref) if args.keep_ref else None,
                   channels=args.keep_channels, ref_linears=n_ref, boost=args.keep_boost, boost_tags=args.keep_boost_tags,
                   boost_heading=args.keep_boost_heading, boost_speed=args.keep_boost_speed,
                   boost_decel=args.keep_boost_decel, boost_decel_speed=args.keep_boost_decel_speed,
                   boost_accel=args.keep_boost_accel, boost_accel_speed=args.keep_boost_accel_speed,
                   boosted_share_sft=round(float(np.mean([bool(r.get("keep_boost")) for r in rows_s])), 4) if rows_s else None,
                   boosted_share_dagger=round(float(np.mean([bool(r.get("keep_boost")) for r in rows_d])), 4) if args.dagger_keep_cols and rows_d else None),
         dagger_keep_cols=bool(args.dagger_keep_cols))
    random.seed(args.seed * 1000 + rank)
    gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + rank)
    torch.manual_seed(args.seed * 1000 + rank)
    dtype = torch.bfloat16
    seen, step, t0 = 0, 0, time.monotonic()

    def fresh(errors=0):
        return {"loss": 0.0, "coc": 0.0, "prompt": 0.0, "n": 0, "errors": errors, "by_k": {}, "w": [], "ch": [], "keep": [],
                "src": {"sft": [], "dagger": []}}
    acc = fresh()
    n_src = {"sft": 0, "dagger": 0}
    err_src = {"sft": 0, "dagger": 0}
    opt.zero_grad(set_to_none=True)
    for item in DaggerPrefetch(inputs, rows, args.coc_dir, slack, labels):
        src_i = rows[item["row"]]["source"]
        n_src[src_i] += 1
        if "error" in item:
            acc["errors"] += 1
            err_src[src_i] += 1
            note(event="input_error", source=src_i, **item)
            # errors are skipped rows: too many DAgger ones would silently shrink the DAgger share (readiness audit)
            if n_src["dagger"] >= 200 and err_src["dagger"] / n_src["dagger"] > args.max_dagger_input_errors:
                raise RuntimeError(f"DAgger input errors {err_src['dagger']}/{n_src['dagger']} over {args.max_dagger_input_errors:.0%}")
            continue
        fx, fr = item.pop("future_xyz"), item.pop("future_rot")
        coc = item.pop("coc")
        ppl, nav = item.pop("ppl"), item.pop("nav")
        plain = item.pop("plain", False)
        lmask = item.pop("loss_mask", None)
        label_action = item.pop("label_action", None)
        row = rows[item.pop("row")]
        src = row["source"]
        tw_r = tw if lmask is None else tw * torch.as_tensor(lmask, device=device)   # DAgger: no loss past the recording
        v_gt = float(torch.linalg.norm(fx.reshape(-1, fx.shape[-1])[15, :2])) / 1.6
        cw_s = cw.clone()
        if args.curv_speed_ref > 0 and (args.curv_on == "all" or (args.curv_on == "dagger" and src == "dagger")):
            cw_s[1] *= min(args.curv_speed_max, max(1.0, (v_gt / args.curv_speed_ref) ** 2))
        cw_speed0 = float(cw_s[0])                         # lonD (D159): the speed weight before an accel-off band zeroes it
        if src == "dagger" and str(row.get("moment_id")) in accel_on:
            cw_s[0] *= accel_on[str(row["moment_id"])]     # listed rows keep the acceleration loss (P5c)
        elif src == "dagger" and row.get("band") and row["band"] in args.dagger_accel_off_bands:
            cw_s[0] = 0.0                                  # curvature only (the logged per-channel loss stays unweighted)
        mi = inputs.helper.to_device(item, device)
        context = modeling.prepare_forced_coc(model, mi, coc, device, max_tokens=128)
        if label_action is not None:
            action = label_action.to(device).reshape(-1, *model.action_space.get_action_space_dims()).to(dtype)
        else:
            action = runtime_io.gt_action(model, mi["ego_history_xyz"], mi["ego_history_rot"],
                                          fx.to(device), fr.to(device)).to(dtype)
        for k, x_k, t_k, w_k, prev_k, x0 in T.onpolicy_states(context, policy, modeling, bm, nav, ppl, gen, args,
                                                                device, dtype):
            a32 = action.float()
            if args.objective == "q3_fm":
                x_k = t_k * a32 + (1 - t_k) * x0
                target = a32 - x0
            else:
                target = (a32 - x_k) / (1.0 - t_k)
            with torch.autocast("cuda", dtype=dtype):
                vc = runtime_io.velocity(context, x_k, t_k, "coc")
                vp = runtime_io.velocity(context, x_k, t_k, "prompt")
            if args.objective == "q3_fm":
                with torch.no_grad():
                    st = modeling.make_state(bm.q_command(nav), k, 10, float(t_k.flatten()[0]), 0.1, 1.0, prev_k,
                                             x_k, vc.detach(), vp.detach())
                    w_k = float(policy.select(ppl, st)[0])
            vmix = vp.float() + w_k * (vc.float() - vp.float())
            sw = float(1 - t_k.flatten()[0]) ** 2 if args.step_weight == "endpoint" else 1.0

            cw_main = cw_s.clone()
            if args.main_curv_off:
                cw_main[1] = 0.0                           # D153: the main loss teaches speed only

            def mse(v):
                return sw * (((v.float() - target) ** 2) * tw_r[None, :, None] * cw_main).mean()
            l_mix, l_c, l_p = mse(vmix), mse(vc), mse(vp)
            l_keep = torch.zeros((), device=vmix.device)
            if args.keep_weight > 0 and (plain or args.keep_on == "all" or (args.keep_on == "sft" and src == "sft")):
                ref_ctx = lora_reference() if args.keep_ref is not None else lora_mod.lora_disabled()
                with torch.no_grad(), ref_ctx, torch.autocast("cuda", dtype=dtype):
                    vc0 = runtime_io.velocity(context, x_k, t_k, "coc")
                    vp0 = runtime_io.velocity(context, x_k, t_k, "prompt")
                vmix0 = vp0.float() + w_k * (vc0.float() - vp0.float())
                if args.keep_channels == "both":
                    cw_k = cw_s.clone()                    # curvature: the speed-scaled weight, even with --main-curv-off
                    if args.dagger_keep_cols and src == "dagger":
                        cw_k[0] = cw_speed0                # lonD "hold" rows: speed loss off, speed hold on (D159)
                    if args.keep_accel_col:
                        ka = row.get(args.keep_accel_col)
                        cw_k[0] *= 1.0 if ka is None or not np.isfinite(float(ka)) else float(ka)
                    l_keep = sw * (((vmix - vmix0) ** 2) * tw_r[None, :, None] * cw_k).mean()
                else:
                    l_keep = sw * (((vmix[..., 1] - vmix0[..., 1]) ** 2) * tw[None, :]).mean()
                acc["keep"].append(float(l_keep.detach()))
            kw = args.keep_weight * (args.keep_boost if row.get("keep_boost") else 1.0)
            loss = (l_mix + args.anchor * 0.5 * (l_c + l_p) + kw * l_keep) / (args.chain_draws * args.batch)
            loss.backward()
            with torch.no_grad():
                ch = (sw * ((vmix.float() - target) ** 2 * tw_r[None, :, None]).mean(dim=(0, 1))).tolist()
                acc["ch"].append(ch)
                acc["src"][src].append(ch)
            if slog:
                print(json.dumps({"source": src, "id": row.get("moment_id") or f"{row['scene_id']}|{int(row['t0_us'])}",
                                  "v": round(v_gt, 2), "k": k, "t": round(float(t_k.flatten()[0]), 3), "w": float(w_k),
                                  "l_accel": round(ch[0], 5), "l_curv": round(ch[1], 5), "cw": round(float(cw_s[1]), 3)}),
                      file=slog, flush=True)
            acc["by_k"][k] = acc["by_k"].get(k, []) + [round(float(l_mix.detach()) / sw, 4)]
            acc["w"].append(w_k)
            acc["loss"] += float(l_mix.detach()) / args.chain_draws
            acc["coc"] += float(l_c.detach())
            acc["prompt"] += float(l_p.detach())
        acc["n"] += 1
        seen += 1
        del context, mi
        if seen % args.batch == 0:
            if world > 1:
                for p in params:
                    if p.grad is not None:
                        torch.distributed.all_reduce(p.grad)
                        p.grad /= world
            grad = torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n = max(1, acc["n"])

            def src_mean(s, c):
                v = acc["src"][s]
                return round(float(np.mean([x[c] for x in v])), 5) if v else None
            note(event="step", step=step, seen=seen * world, loss=round(acc["loss"] / n, 5),
                 loss_coc=round(acc["coc"] / max(1, n * args.chain_draws), 5),
                 loss_prompt=round(acc["prompt"] / max(1, n * args.chain_draws), 5),
                 grad_norm=round(float(grad), 4), lr=round(sched.get_last_lr()[0], 8),
                 sec_per_sample=round((time.monotonic() - t0) / seen, 2), input_errors=acc["errors"],
                 input_errors_by_source=dict(err_src), rows_by_source=dict(n_src),
                 mean_w=round(float(np.mean(acc["w"])), 3) if acc["w"] else None,
                 loss_accel=round(float(np.mean([c[0] for c in acc["ch"]])), 5) if acc["ch"] else None,
                 loss_curv=round(float(np.mean([c[1] for c in acc["ch"]])), 5) if acc["ch"] else None,
                 sft_accel=src_mean("sft", 0), sft_curv=src_mean("sft", 1),
                 dagger_accel=src_mean("dagger", 0), dagger_curv=src_mean("dagger", 1),
                 loss_keep=round(float(np.mean(acc["keep"])), 6) if acc["keep"] else None,
                 loss_by_k={int(k): round(float(np.mean(v)), 4) for k, v in sorted(acc["by_k"].items())})
            acc = fresh(acc["errors"])
            if rank == 0 and step % args.save_every == 0:
                torch.save(lora_mod.state_dict(model), args.out / f"lora_step{step}.pt")
    if world > 1:
        torch.distributed.barrier()
    if rank == 0:
        torch.save(lora_mod.state_dict(model), args.out / "lora_final.pt")
        note(event="done", steps=step, seen=seen * world, wall_s=round(time.monotonic() - t0, 1),
             input_errors_by_source=dict(err_src), rows_by_source=dict(n_src))
        print(f"saved {args.out / 'lora_final.pt'}")
    if world > 1:
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
