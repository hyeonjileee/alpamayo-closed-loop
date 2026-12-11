"""Training/eval inputs from scene packs, built with the runtime's own code.

One module used by gen_coc.py (CoC + plan generation, verified bitwise against the
driver's audit), train.py and eval_openloop.py, so all three see the same inputs:

  frames      4 cameras x frames at t0-0.3 .. t0 s, camera order by CAMERA_NAME_TO_INDEX,
              decoded JPEG as rendered (no rectification in the submission config)
  tokens      SessionCpuImageCache (runtime image cache) with the B858 route message
              template, then replace_cached_navigation_tokens with the state's nav text
  history     alpasim_driver build_ego_history over the ego poses the driver had
              (timestamps <= t0 + pose_slack)
  label       recorded GT rig trajectory at t0 + 0.1..6.4 s, in the same t0 frame the
              history uses (pose of the ego trajectory at t0, as build_ego_history does)

Image-dependent pieces need the submission image; future_label() runs anywhere with
alpasim_utils (used on CPU for baseline errors).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TICK = 100_000
N_FUTURE = 64
CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov",
           "camera_cross_right_120fov", "camera_front_tele_30fov")


@lru_cache(maxsize=64)
def load_pack(pack: str):
    z = np.load(Path(pack) / "scene.npz")
    return {k: z[k] for k in ("ego_t", "ego_xyz", "ego_quat", "gt_t", "gt_xyz", "gt_quat")}


def _ego_traj(z, t0: int, slack: int):
    from alpasim_utils.geometry import Trajectory
    keep = z["ego_t"] <= t0 + slack
    order = np.argsort(z["ego_t"][keep], kind="stable")
    return Trajectory(z["ego_t"][keep][order].astype(np.uint64),
                      z["ego_xyz"][keep][order].astype(np.float32),
                      z["ego_quat"][keep][order].astype(np.float32))


def future_label(z, t0: int, slack: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """GT future (64, 3) positions and (64, 3, 3) rotations in the t0 ego frame."""
    from alpasim_utils.geometry import Trajectory
    pose0 = _ego_traj(z, t0, slack).interpolate(np.array([t0], np.uint64)).last_pose
    gt = Trajectory(z["gt_t"].astype(np.uint64), z["gt_xyz"].astype(np.float32), z["gt_quat"].astype(np.float32))
    fut = gt.interpolate((t0 + np.arange(1, N_FUTURE + 1) * TICK).astype(np.uint64)).transform(pose0.inverse())
    return np.asarray(fut.positions, np.float32), np.asarray(fut.rotation_matrices(), np.float32)


def frames_for(pack: str, t0: int, order) -> list[tuple[str, int, np.ndarray]]:
    from PIL import Image
    out = []
    for cam in order:
        for k in (3, 2, 1, 0):
            ts = t0 - k * TICK
            out.append((cam, ts, np.asarray(Image.open(Path(pack) / "frames" / cam / f"{ts}.jpg").convert("RGB"))))
    return out


class Inputs:
    """Runtime-identical model inputs. Needs the submission image."""

    def __init__(self, processor, tokenizer):
        from alpamayo1_5 import helper
        from alpamayo15_runtime.adaptive_image_cache import SessionCpuImageCache
        from alpasim_driver.models.alpamayo_base import CAMERA_NAME_TO_INDEX, build_ego_history
        from route_nav.alpamayo15 import (CONTINUE_STRAIGHT, create_navigation_message,
                                          replace_cached_navigation_tokens)
        self.helper, self.Cache, self.build_ego_history = helper, SessionCpuImageCache, build_ego_history
        self.replace_nav, self.straight = replace_cached_navigation_tokens, CONTINUE_STRAIGHT
        self.processor, self.tokenizer = processor, tokenizer
        import threading
        self.lock = threading.Lock()  # the runtime also serialises processor calls (processor_lock)
        self.order = sorted(CAMERAS, key=lambda c: CAMERA_NAME_TO_INDEX[c])

        def builder(flattened_frames):  # B858Q3RouteAdaptiveModel._create_cached_message
            return create_navigation_message(
                helper_module=helper, flattened_frames=flattened_frames, camera_ids=list(CAMERAS),
                camera_name_to_index=CAMERA_NAME_TO_INDEX, context_length=4, nav_text=CONTINUE_STRAIGHT)
        self.builder = builder

    def history(self, z, t0: int, slack: int):
        keep = z["ego_t"] <= t0 + slack
        poses = [SimpleNamespace(timestamp_us=int(t), pose=SimpleNamespace(
                    vec=SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])),
                    quat=SimpleNamespace(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))))
                 for t, p, q in zip(z["ego_t"][keep], z["ego_xyz"][keep], z["ego_quat"][keep])]
        return self.build_ego_history(poses, t0, 16, 0.1)

    def make(self, pack: str, t0: int, nav: str, slack: int = 0, with_label: bool = False) -> dict:
        """CPU tensors; move with helper.to_device(...) before use."""
        z = load_pack(pack)
        cache = self.Cache(processor=self.processor, message_builder=self.builder, max_frames_per_camera=4,
                           processor_lock=self.lock)
        result = cache.prepare(frames_for(pack, t0, self.order))
        tokenized = self.replace_nav(result.tokenized_data, tokenizer=self.tokenizer,
                                     nav_text=nav, template_nav_text=self.straight)
        hx, hr = self.history(z, t0, slack)
        out = {"tokenized_data": tokenized, "ego_history_xyz": hx, "ego_history_rot": hr}
        if with_label:
            import torch
            fx, fr = future_label(z, t0, slack)
            out["future_xyz"] = torch.from_numpy(fx)[None, None]
            out["future_rot"] = torch.from_numpy(fr)[None, None]
        return out


def coc_table(coc_dir: Path, scene: str) -> dict[int, dict]:
    p = Path(coc_dir) / f"{scene}.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    return {int(t): {"coc": str(c), "ppl": float(pp), "pred_xyz": x}
            for t, c, pp, x in zip(z["t0_us"], z["coc"], z["ppl"], z["pred_xyz"])}


def scene_meta(pack: str) -> dict:
    return json.loads((Path(pack) / "meta.json").read_text())


def select_subset(man, name: str):
    """train | val | pilot_train (300 train scenes) | pilot_val (1,000 val states)."""
    if name == "train":
        out = man[man.split == "train"]
    elif name == "val":
        out = man[man.split == "val"]
    elif name == "pilot_train":
        out = man[man.pilot_scene]
    elif name == "pilot_val":
        out = man[man.pilot_val]
    else:
        raise ValueError(f"unknown subset {name!r}")
    return out.reset_index(drop=True)
