#!/usr/bin/env python3
"""Step 3 driver: run the whole scene pool through AlpaSim, in parallel, resumable.

Splits the pool into chunks of one harmonizer setting, assigns each chunk a GPU
slot, and keeps every slot busy. A chunk that finishes leaves its output in
<SFT_ROOT>/<mode>/<chunk>/ with a chunk-manifest.json; on restart those are
skipped, so this can be stopped and resumed at any time.

Slots are declared, not guessed, because the two modes have different shapes:

  gtfollow    no model inference (CPU starter driver), so a slot is just a
              renderer + physics on one GPU. Several slots fit per GPU.
  closedloop  the submission driver (~15.7 GB) must sit on its own GPU, apart
              from the renderer (~8-11 GB); a slot names both.

Progress, throughput and failures are written to state.json next to the outputs,
and a failed chunk is retried once with its scenes split in half (so one bad
scene cannot cost a whole chunk).

    python orchestrate.py --mode gtfollow --harmonizer off \
        --slots "2:,3:" --chunk-size 12
    python orchestrate.py --mode closedloop --harmonizer off \
        --slots "1:0,3:2" --chunk-size 12
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SCENES = Path("<HOME>/jm/SFT/scenes/scenes.csv")
ROOT = Path("<SFT_ROOT>")
PY = "<ALPASIM_ROOT>/.venv/bin/python"
DRIVER_IMAGE: str | None = None
NRE_CACHE_SIZE: int | None = None


@dataclass
class Slot:
    name: str
    render_gpu: int
    driver_gpu: int | None
    port_base: int
    driver_port: int
    busy: bool = False


@dataclass
class State:
    path: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    data: dict = field(default_factory=dict)

    def load(self) -> None:
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"chunks": {}}

    def update(self, chunk: str, **fields) -> None:
        with self.lock:
            self.data["chunks"].setdefault(chunk, {}).update(fields)
            self.data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            done = [c for c in self.data["chunks"].values() if c.get("status") == "done"]
            scenes = sum(c.get("n_scenes", 0) for c in done)
            wall = sum(c.get("wall_s", 0) for c in done)
            self.data["summary"] = {"chunks_done": len(done), "scenes_done": scenes,
                                    "sec_per_scene_per_slot": round(wall / scenes, 1) if scenes else None}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)


def chunk_dirs(out_root: Path, chunk: str) -> Path:
    return out_root / chunk


def already_done(out_root: Path, chunk: str) -> bool:
    manifest = chunk_dirs(out_root, chunk) / "chunk-manifest.json"
    if not manifest.exists():
        return False
    try:
        return json.loads(manifest.read_text()).get("sim_returncode") == 0
    except json.JSONDecodeError:
        return False


def run_chunk(slot: Slot, mode: str, harmonizer: str, chunk: str, scenes: list[str],
              out_root: Path, state: State, timeout_s: float) -> bool:
    out = chunk_dirs(out_root, chunk)
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=False)
    cmd = [PY, str(HERE / "run_chunk.py"), "--mode", mode, "--harmonizer", harmonizer,
           "--out", str(out), "--render-gpu", str(slot.render_gpu),
           "--port-base", str(slot.port_base), "--driver-port", str(slot.driver_port),
           "--timeout-s", str(timeout_s), "--scenes", *scenes]
    if slot.driver_gpu is not None:
        cmd += ["--driver-gpu", str(slot.driver_gpu)]
    if NRE_CACHE_SIZE:
        cmd += ["--nre-cache-size", str(NRE_CACHE_SIZE)]
    if DRIVER_IMAGE:
        cmd += ["--driver-image", DRIVER_IMAGE]
    t0 = time.monotonic()
    state.update(chunk, status="running", slot=slot.name, n_scenes=len(scenes),
                 started=time.strftime("%H:%M:%S"))
    with (out.parent / f"{chunk}.log").open("w") as log:
        out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    wall = round(time.monotonic() - t0, 1)
    ok = proc.returncode == 0 and already_done(out_root, chunk)
    info = {}
    manifest = chunk_dirs(out_root, chunk) / "chunk-manifest.json"
    if manifest.exists():
        try:
            m = json.loads(manifest.read_text())
            info = {"results": len(m.get("results") or []), "asl": len(m.get("asl") or []),
                    "asl_mb": round(sum(a["mb"] for a in (m.get("asl") or [])), 1)}
        except json.JSONDecodeError:
            pass
    state.update(chunk, status="done" if ok else "failed", wall_s=wall,
                 sec_per_scene=round(wall / max(1, len(scenes)), 1), **info)
    return ok


def worker(slot: Slot, queue: list[tuple[str, list[str]]], qlock: threading.Lock, mode: str,
           harmonizer: str, out_root: Path, state: State, timeout_s: float, retries: dict) -> None:
    while True:
        with qlock:
            if not queue:
                return
            chunk, scenes = queue.pop(0)
        ok = run_chunk(slot, mode, harmonizer, chunk, scenes, out_root, state, timeout_s)
        if not ok and len(scenes) > 1 and retries.get(chunk, 0) < 1:
            retries[chunk] = retries.get(chunk, 0) + 1
            half = len(scenes) // 2
            with qlock:
                queue.append((f"{chunk}a", scenes[:half]))
                queue.append((f"{chunk}b", scenes[half:]))
            state.update(chunk, status="split", note="retrying as two halves")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gtfollow", "closedloop"], required=True)
    ap.add_argument("--harmonizer", choices=["on", "off"], required=True)
    ap.add_argument("--split", default="train,val", help="which scene splits to run")
    ap.add_argument("--slots", required=True,
                    help="comma list of render_gpu:driver_gpu (driver blank for gtfollow), "
                         "e.g. '2:,3:' or '1:0,3:2'")
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="first N scenes only (timing runs)")
    ap.add_argument("--scene-file", type=Path, default=None, help="only these scene ids (reruns)")
    ap.add_argument("--scene-list", type=Path, default=None,
                    help="run exactly these scene ids (e.g. the 441 eval set), bypassing scenes.csv")
    ap.add_argument("--driver-image", default=None, help="closedloop driver image (default: B858 submission)")
    ap.add_argument("--select-harmonizer", choices=["on", "off"], default=None,
                    help="pick the scenes assigned to this harmonizer setting in scenes.csv, "
                         "but render with --harmonizer (default: same as --harmonizer)")
    ap.add_argument("--nre-cache-size", type=int, default=None,
                    help="renderer scene cache per chunk (default: topology's 5; 3 lets harmonizer-on slots share a GPU with the driver)")
    ap.add_argument("--port-base", type=int, default=32000)
    ap.add_argument("--driver-port-base", type=int, default=33000)
    ap.add_argument("--timeout-s", type=float, default=6 * 3600)
    ap.add_argument("--out-root", type=Path, default=None)
    args = ap.parse_args()
    global DRIVER_IMAGE, NRE_CACHE_SIZE
    DRIVER_IMAGE = args.driver_image
    NRE_CACHE_SIZE = args.nre_cache_size

    df = pd.read_csv(SCENES, dtype={"release": str})
    wanted = set(args.split.split(","))
    df = df[df.split.isin(wanted) & (df.harmonizer == (args.select_harmonizer or args.harmonizer))]
    scenes = df.scene_id.tolist()
    if args.scene_list:
        scenes = [x for x in args.scene_list.read_text().split() if x]
    if args.scene_file:
        keep = set(args.scene_file.read_text().split())
        scenes = [x for x in scenes if x in keep]
    if args.limit:
        scenes = scenes[: args.limit]
    out_root = args.out_root or ROOT / f"{args.mode}_{args.harmonizer}"
    out_root.mkdir(parents=True, exist_ok=True)

    chunks = [(f"c{i:04d}", scenes[i:i + args.chunk_size])
              for i in range(0, len(scenes), args.chunk_size)]
    todo = [(c, s) for c, s in chunks if not already_done(out_root, c)]
    state = State(out_root / "state.json")
    state.load()
    state.data["config"] = {"mode": args.mode, "harmonizer": args.harmonizer,
                            "scenes": len(scenes), "chunks": len(chunks), "todo": len(todo),
                            "chunk_size": args.chunk_size, "slots": args.slots,
                            "select_harmonizer": args.select_harmonizer or args.harmonizer,
                            "nre_cache_size": args.nre_cache_size,
                            "scene_ids": scenes}

    slots = []
    for i, spec in enumerate(args.slots.split(",")):
        render, _, driver = spec.partition(":")
        slots.append(Slot(name=f"s{i}", render_gpu=int(render),
                          driver_gpu=int(driver) if driver else None,
                          port_base=args.port_base + 100 * i,
                          driver_port=args.driver_port_base + 10 * i))
    if args.mode == "closedloop" and any(s.driver_gpu is None for s in slots):
        ap.error("closedloop slots need a driver gpu, e.g. '1:0,3:2'")

    print(json.dumps({"scenes": len(scenes), "chunks": len(chunks), "todo": len(todo),
                      "slots": [s.name + f"(r{s.render_gpu}" +
                                (f",d{s.driver_gpu})" if s.driver_gpu is not None else ")")
                                for s in slots], "out": str(out_root)}, indent=1))
    qlock, retries = threading.Lock(), {}
    threads = [threading.Thread(target=worker, args=(s, todo, qlock, args.mode, args.harmonizer,
                                                     out_root, state, args.timeout_s, retries),
                                daemon=False) for s in slots]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    state.update("_run", status="finished", wall_s=round(time.monotonic() - t0, 1))
    print(json.dumps(state.data.get("summary", {}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
