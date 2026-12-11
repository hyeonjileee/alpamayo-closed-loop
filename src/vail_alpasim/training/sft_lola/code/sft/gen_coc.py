#!/usr/bin/env python3
"""Step 4-③: for every selected state, run the submission model exactly as the
driver does and keep its CoC, perplexity, Q3 weights and plan. Runs inside the
submission image (one process per GPU, sharded by scene).

Exactness: the inputs are assembled with the runtime's own classes —
SessionCpuImageCache (cached per-image processor output + template) with the B858
route message builder, then replace_cached_navigation_tokens for the nav text —
and inference repeats B858Q3RouteAdaptiveModel._run_inference step by step under
the same no_grad + bf16 autocast scope: same-generation CoC with seeds 42/123/1042/
2042/3042, forced-CoC prefill, Q3 CFG with diffusion seed 42, action_to_traj.
`--verify` replays a recorded B858 closed-loop rollout (packed with pack_scenes.py)
and compares input_ids, CoC and prediction SHA-256 with the driver's audit log.

    # verify against a closed-loop rollout (pack + audit + adaptive-cache of that chunk)
    python gen_coc.py --verify --pack <SFT_ROOT>/packs/verify/<scene> \
        --audit <chunk>/driver/b858-q3-audit.jsonl --cache <chunk>/driver/adaptive-cache.jsonl --session <uuid>
    # generate
    python gen_coc.py --states <SFT_ROOT>/states_off1/states_map.parquet --out <SFT_ROOT>/coc --worker 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import runtime_io  # sets sys.path for the bundle, overlay and vendored torchao
import data

CAMERAS = runtime_io.CAMERAS
TICK = 100_000


class Runner:
    def __init__(self, device: str):
        import jm_b858q3_runtime.model as bm  # patches q2b04.modeling.make_state like the driver
        from q2b04 import modeling

        self.bm, self.modeling = bm, modeling
        self.device = torch.device(device)
        self.model = runtime_io.load_model(device)
        self.processor = runtime_io.load_processor(self.model)
        self.data = data.Inputs(self.processor, self.model.tokenizer)
        checkpoints, contract = bm.validate_q_root(Path("/app/jm_b858q3/checkpoints/b858_q3"))
        self.policy = bm.Float32QEnsemblePolicy(checkpoints, device=self.device, action_penalty=0.0)
        self.q_contract = contract

    def inputs(self, pack, t0: int, nav: str, pose_slack_us: int = 0):
        mi = self.data.make(str(pack), int(t0), nav, pose_slack_us)
        return self.data.helper.to_device(mi, self.device)

    def infer(self, model_inputs, nav: str) -> dict:
        bm, modeling = self.bm, self.modeling
        ids = model_inputs["tokenized_data"]["input_ids"].detach().cpu()[0]
        input_sha = hashlib.sha256(np.asarray(ids.numpy(), dtype=np.int64).tobytes()).hexdigest()
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16):
            attempts = 0
            for seed in bm.GENERATION_SEEDS:  # B858Q3RouteAdaptiveModel._generate_valid_coc
                attempts += 1
                bm._seed_everything(seed)
                text, ppl, extra = modeling.generate_coc(
                    self.model, model_inputs, seed=seed, top_p=bm.GENERATION_TOP_P,
                    temperature=bm.GENERATION_TEMPERATURE, max_tokens=bm.GENERATION_MAX_TOKENS)
                coc = bm._clean_coc_text(text)
                ppl = float(ppl) if ppl is not None else math.nan
                ntok = int(extra.get("generated_token_count", 0))
                if coc and math.isfinite(ppl) and ppl > 0 and ntok > 0:
                    break
            else:
                raise RuntimeError("no valid CoC")
            context = modeling.prepare_forced_coc(self.model, model_inputs, coc, str(self.device),
                                                  max_tokens=bm.GENERATION_MAX_TOKENS)
            bm._seed_everything(bm.DIFFUSION_SEED)
            action, guidance = modeling.sample_with_policy(context, bm.q_command(nav), ppl, policy=self.policy,
                                                           seed=bm.DIFFUSION_SEED, fixed_weight=1.0)
            pred_xyz, pred_rot = self.model.action_space.action_to_traj(action, context.history_xyz, context.history_rot)
        if pred_xyz.ndim == 3 and pred_xyz.shape[0] == 1:
            pred_xyz = pred_xyz[:, None, None]
            pred_rot = pred_rot[:, None, None]
        native = pred_xyz.detach().float().cpu().numpy()
        rot = pred_rot.detach().float().cpu().numpy()[0, 0, 0]
        return {"coc": coc, "ppl": ppl, "seed": seed, "attempts": attempts, "tokens": ntok,
                "weights": [float(g["weight"]) for g in guidance],
                "pred_xyz": native[0, 0, 0].astype(np.float32),
                "pred_yaw": np.arctan2(rot[:, 1, 0], rot[:, 0, 0]).astype(np.float32),
                "input_sha": input_sha, "coc_sha": hashlib.sha256(coc.encode()).hexdigest(),
                "pred_sha": hashlib.sha256(native.tobytes()).hexdigest()}


def _infer_with_coc(self, model_inputs, nav: str, coc: str, ppl: float, fixed_w: float | None = None) -> dict:
    """Same as infer() after CoC generation: the VLM is frozen, so the deployed model
    regenerates this exact CoC; only the expert (and Q's choices) can differ."""
    bm, modeling = self.bm, self.modeling
    with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16):
        context = modeling.prepare_forced_coc(self.model, model_inputs, coc, str(self.device),
                                              max_tokens=bm.GENERATION_MAX_TOKENS)
        bm._seed_everything(bm.DIFFUSION_SEED)
        action, guidance = modeling.sample_with_policy(
            context, bm.q_command(nav), ppl, policy=None if fixed_w is not None else self.policy,
            seed=bm.DIFFUSION_SEED, fixed_weight=1.0 if fixed_w is None else float(fixed_w))
        pred_xyz, _ = self.model.action_space.action_to_traj(action, context.history_xyz, context.history_rot)
    native = pred_xyz.detach().float().cpu().numpy().reshape(-1, 3)
    return {"pred_xyz": native.astype(np.float32), "weights": [float(g["weight"]) for g in guidance]}


Runner.infer_with_coc = _infer_with_coc


def verify(args) -> int:
    run = Runner(args.device)
    pack = Path(args.pack)
    z = np.load(pack / "scene.npz")
    nav_by_t = dict(zip(z["nav_t"].tolist(), z["nav_text"].tolist()))
    used = [r for r in map(json.loads, open(args.cache)) if r.get("source") == "inference"
            and r.get("session_uuid") == args.session]
    audit = [r for r in map(json.loads, open(args.audit)) if r.get("event") == "inference"
             and r.get("session_uuid") == args.session]
    frames = np.sort(z["frames_camera_front_wide_120fov"][:, 1])
    report = []
    for u, a in list(zip(used, audit))[: args.max_calls]:
        t_nav = int(u["sim_time_us"])
        nav = nav_by_t.get(t_nav, "")
        want = {"input": a["prompt"]["input_ids_sha256"], "coc": a["coc_sha256"], "pred": a["prediction_sha256"]}
        tried = []
        for name, t0 in (("sim", t_nav), ("query", int(u["query_time_us"]))):
            t0 = int(frames[frames <= t0].max())  # latest frame the driver had
            for slack in (0, TICK):
                got = run.infer(run.inputs(pack, t0, nav, slack), nav)
                ok = {"input": got["input_sha"] == want["input"], "coc": got["coc_sha"] == want["coc"],
                      "pred": got["pred_sha"] == want["pred"]}
                tried.append({"t0": name, "pose_slack": slack, **ok, "coc_text": got["coc"]})
                if all(ok.values()):
                    break
            if all(tried[-1][k] for k in ("input", "coc", "pred")):
                break
        report.append({"call": a["call_index"], "nav": nav, "tried": tried})
        print(json.dumps(report[-1]), flush=True)
    passed = sum(all(r["tried"][-1][k] for k in ("input", "coc", "pred")) for r in report)
    print(json.dumps({"verified_calls": len(report), "bitwise_match": passed}))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0 if passed == len(report) and passed > 0 else 1


def generate(args) -> int:
    """Workers claim scenes with an O_EXCL lock file, so GPUs can be added or
    removed at any time; a finished scene is <scene>.npz, an abandoned one keeps
    its .lock (remove it by hand to retry)."""
    import os
    import random
    import pandas as pd
    st = pd.read_parquet(args.states)
    scenes = sorted(st.scene_id.unique())
    random.Random(args.worker).shuffle(scenes)  # spread workers over the list
    args.out.mkdir(parents=True, exist_ok=True)
    run = Runner(args.device)
    log = (args.out / f"gen_worker{args.worker}.jsonl").open("a")
    t_start, n_done = time.monotonic(), 0
    for s in scenes:
        dst, lock = args.out / f"{s}.npz", args.out / f"{s}.lock"
        if dst.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        rows = st[st.scene_id == s].sort_values("t0_us")
        pack = rows.pack.iloc[0]
        res, errors = [], []
        for t0, nav in zip(rows.t0_us.tolist(), rows.nav_text.tolist()):
            try:
                res.append((t0, run.infer(run.inputs(pack, int(t0), nav, args.pose_slack), nav)))
            except Exception as e:
                errors.append({"t0": int(t0), "error": repr(e)[:300]})
        if res:
            tmp = args.out / f"{s}.tmp.npz"
            np.savez_compressed(
                tmp, t0_us=np.array([t for t, _ in res], np.int64),
                coc=np.array([r["coc"] for _, r in res]), ppl=np.array([r["ppl"] for _, r in res]),
                seed=np.array([r["seed"] for _, r in res]), tokens=np.array([r["tokens"] for _, r in res]),
                weights=np.array([r["weights"] for _, r in res], np.float32),
                pred_xyz=np.stack([r["pred_xyz"] for _, r in res]), pred_yaw=np.stack([r["pred_yaw"] for _, r in res]),
                input_sha=np.array([r["input_sha"] for _, r in res]))
            tmp.rename(dst)
            lock.unlink(missing_ok=True)
        n_done += len(res)
        print(json.dumps({"scene": s, "states": len(res), "errors": errors[:3], "n_errors": len(errors),
                          "sec_per_state": round((time.monotonic() - t_start) / max(1, n_done), 2)}), file=log, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pack"); ap.add_argument("--audit"); ap.add_argument("--cache"); ap.add_argument("--session")
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--states", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--worker", type=int, default=0, help="worker id (log name, scene order seed)")
    ap.add_argument("--pose-slack", type=int, default=0, help="use ego poses up to t0 + this (us); set by --verify")
    args = ap.parse_args()
    return verify(args) if args.verify else generate(args)


if __name__ == "__main__":
    sys.exit(main())
