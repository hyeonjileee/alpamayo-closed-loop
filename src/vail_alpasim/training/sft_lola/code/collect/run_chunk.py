#!/usr/bin/env python3
"""Run one chunk of scenes through AlpaSim for SFT collection.

Two modes, both on the ec2 evaluation preset (deploy=local):

  gtfollow    ego follows the recorded GT for the whole rollout; the driver is
              still called every tick so every camera frame is logged to the ASL.
              Driver = CPU starter-kit driver (its output is replaced by GT).
  closedloop  the evaluation contract unchanged; driver = submission image
              (B858 Q3) with action cache N (default 16).

The renderer harmonizer follows the per-scene assignment (on|off); a chunk holds
scenes of one assignment. GPU-using services (renderer, physics, runtime) are
pinned to --render-gpu; the closed-loop driver to --driver-gpu. Full ASLs are
kept (images included). GPU memory is sampled every 5 s to gpu-samples.jsonl.

    <ALPASIM_ROOT>/.venv/bin/python run_chunk.py \
        --mode gtfollow --harmonizer on --scenes clipgt-... --out <SFT_ROOT>/smoke/x \
        --render-gpu 2 --port-base 31000 --driver-port 31700
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

ALPASIM = Path("<ALPASIM_ROOT>")
WS_CONFIGS = Path("<HOME>/alpasim_ws/configs")
SFT_CONFIGS = Path(__file__).resolve().parent / "configs"
STARTER_IMAGE = "alpasim-e2e-starter-driver:latest"
B858_IMAGE = "jm-a15-b858q3-route:20260923-v1"
B858_FILES = {
    "adaptive-cache.jsonl": "/tmp/jm-w8-driver/adaptive-cache.jsonl",
    "b858-q3-audit.jsonl": "/tmp/jm-w8-driver/b858-q3-audit.jsonl",
    "guard-report.json": "/tmp/jm-w8-driver/guard-report.json",
}


def now() -> str:
    return datetime.now(UTC).isoformat()


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def image_digest(image: str) -> str:
    return run(["docker", "image", "inspect", "--format", "{{.Id}}", image]).stdout.strip()


def wait_driver_ready(port: int, timeout_s: float) -> float:
    """The B858 driver opens its port before the model is loaded and answers
    get_version with UNAVAILABLE until then; the runtime probes once and exits.
    Poll get_version until it succeeds."""
    import grpc
    from alpasim_grpc.v0.common_pb2 import Empty
    from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as ch:
            try:
                EgodriverServiceStub(ch).get_version(Empty(), timeout=10)
                return time.monotonic() - t0
            except grpc.RpcError:
                pass
        time.sleep(5)
    raise TimeoutError(f"driver on {port} not ready after {timeout_s}s")


def wait_port(port: int, timeout_s: float) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return time.monotonic() - t0
        time.sleep(2)
    raise TimeoutError(f"port {port} not open after {timeout_s}s")


class GpuSampler(threading.Thread):
    def __init__(self, path: Path, period_s: float = 5.0):
        super().__init__(daemon=True)
        self.path, self.period, self.stop_flag = path, period_s, threading.Event()

    def run(self) -> None:
        with self.path.open("a") as f:
            while not self.stop_flag.is_set():
                gpus = run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"]).stdout.strip().splitlines()
                apps = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"]).stdout.strip().splitlines()
                f.write(json.dumps({"t": time.time(), "gpus": gpus, "apps": apps}) + "\n")
                f.flush()
                self.stop_flag.wait(self.period)


def wizard(args, out: Path, env: dict) -> None:
    scenes = ",".join(repr(s) for s in args.scenes)
    cmd = [
        str(ALPASIM / ".venv/bin/alpasim_wizard"), "+e2e_challenge=ec2", "deploy=local", "topology=1gpu",
        f"hydra.searchpath=[file://{WS_CONFIGS},file://{SFT_CONFIGS}]", "+local_nurec=disks",
        f"+sft_mode={args.mode}", f"+sft_harmonizer={args.harmonizer}",
        f"wizard.log_dir={out}", f"wizard.baseport={args.port_base}", "wizard.run_method=NONE",
        f"scenes.scene_ids=[{scenes}]",
        # both NuRec catalogs (the ec2/base default lists only 26.01), as curated_train.yaml does
        f"scenes.scenes_csv=['{ALPASIM}/data/scenes/sim_scenes.csv','{ALPASIM}/data/scenes/sim_scenes_2604.csv']",
        "runtime.simulation_config.n_rollouts=1",
        f"runtime.endpoints.driver.n_concurrent_rollouts={args.concurrent}",
        f"runtime.nr_workers={args.concurrent}",
        "+runtime.endpoints.startup_timeout_s=900",
    ]
    if args.nre_cache_size:
        # renderer scene cache (1gpu topology: 5). Each cached scene holds ~1.3 GB with the harmonizer on, so 5 does
        # not fit beside the driver on one 32 GB card (10-03 closedloop_on: 44 % OOM); 3 = 2 concurrent + 1
        cmd.append(f"defines.nre_cache_size={args.nre_cache_size}")
    (out / "wizard-command.json").write_text(json.dumps(cmd, indent=1))
    with (out / "wizard.log").open("w") as log:
        r = subprocess.run(cmd, cwd=ALPASIM, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"wizard failed ({r.returncode}), see {out / 'wizard.log'}")


def pin(out: Path, gpu: int) -> Path:
    src = out / "docker-compose.yaml"
    d = yaml.safe_load(src.read_text())
    for name, svc in d["services"].items():
        devs = svc.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")
        if devs:
            svc["deploy"]["resources"]["reservations"]["devices"] = [
                {"driver": "nvidia", "device_ids": [str(gpu)], "capabilities": ["gpu"]}]
    dst = out / "docker-compose.pinned.yaml"
    dst.write_text(yaml.safe_dump(d, sort_keys=False))
    return dst


def start_driver(args, name: str) -> dict:
    run(["docker", "rm", "-f", name])
    base = ["docker", "run", "-d", "--name", name, "--init", "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,size=2g", "-p", f"127.0.0.1:{args.driver_port}:6789"]
    if args.mode == "gtfollow":
        cmd = base + ["--cpus", "4", "--tmpfs", "/run:rw,nosuid,nodev,size=64m",
                      "-e", "ALPASIM_DRIVER_HOST=0.0.0.0", "-e", "ALPASIM_DRIVER_PORT=6789", STARTER_IMAGE]
        image = STARTER_IMAGE
    else:
        cmd = base + ["--gpus", f"device={args.driver_gpu}", "--user", "10001:10001",
                      "-e", f"JM_FIXED_CACHE_TICKS={args.cache_ticks}", args.driver_image]
        image = args.driver_image
    r = run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"driver start failed: {r.stderr}")
    port_s = wait_port(args.driver_port, 1800)
    ready_s = wait_driver_ready(args.driver_port, 1800)
    return {"image": image, "digest": image_digest(image), "command": cmd,
            "port_open_s": round(port_s, 1), "model_ready_s": round(ready_s, 1)}


def stop_driver(args, name: str, out: Path) -> None:
    ddir = out / "driver"
    ddir.mkdir(exist_ok=True)
    if args.mode == "closedloop":
        for fname, path in B858_FILES.items():
            r = run(["docker", "exec", name, "cat", path])
            (ddir / fname).write_text(r.stdout if r.returncode == 0 else f"capture failed: {r.stderr}")
    with (ddir / "driver-container.log").open("w") as f:
        subprocess.run(["docker", "logs", name], stdout=f, stderr=subprocess.STDOUT)
    run(["docker", "rm", "-f", name])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gtfollow", "closedloop"], required=True)
    ap.add_argument("--harmonizer", choices=["on", "off"], required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--render-gpu", type=int, required=True)
    ap.add_argument("--driver-gpu", type=int, default=None)
    ap.add_argument("--port-base", type=int, required=True)
    ap.add_argument("--driver-port", type=int, required=True)
    ap.add_argument("--concurrent", type=int, default=2)
    ap.add_argument("--cache-ticks", type=int, default=16)
    ap.add_argument("--nre-cache-size", type=int, default=None, help="renderer scene cache (default: topology's 5)")
    ap.add_argument("--driver-image", default=B858_IMAGE, help="closedloop driver image (SFT images for eval)")
    ap.add_argument("--timeout-s", type=float, default=8 * 3600)
    args = ap.parse_args()
    if args.mode == "closedloop" and args.driver_gpu is None:
        ap.error("--driver-gpu is required for closedloop")
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    # the out-root name is part of the project (container) name: two orchestrators running at once
    # (10-06 F3: pilot b and d) both had chunk c0000, and the second one's `docker rm -f` removed
    # the first one's driver
    project = f"sft-{args.mode}-{out.parent.name}-{out.name}".lower().replace("_", "-")
    env = dict(os.environ, PATH=f"{Path.home()}/.local/bin:{Path.home()}/.cargo/bin:" + os.environ["PATH"],
               ALPASIM_DRIVER_HOST="localhost", ALPASIM_DRIVER_PORT=str(args.driver_port),
               CONTESTANT_IMAGE=STARTER_IMAGE if args.mode == "gtfollow" else args.driver_image,
               COMPOSE_PROJECT_NAME=project, PYTHONUNBUFFERED="1")
    manifest = {"started": now(), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "project": project, "renderer_digest": image_digest("nvcr.io/nvidia/nre/nre-ga:26.04"),
                "base_digest": image_digest("alpasim-base:0.89.0")}
    sampler = GpuSampler(out / "gpu-samples.jsonl")
    sampler.start()
    driver_name = f"{project}-driver"
    t0 = time.monotonic()
    try:
        wizard(args, out, env)
        compose = pin(out, args.render_gpu)
        manifest["driver"] = start_driver(args, driver_name)
        manifest["sim_started"] = now()
        with (out / "compose.log").open("w") as log:
            p = subprocess.Popen(["docker", "compose", "-f", str(compose), "up", "--remove-orphans",
                                  "--exit-code-from", "runtime-0"], cwd=out, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=args.timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = "timeout"
        manifest["sim_returncode"] = rc
    finally:
        subprocess.run(["docker", "compose", "-f", str(out / "docker-compose.pinned.yaml"), "down",
                        "--remove-orphans"], cwd=out, env=env, capture_output=True)
        stop_driver(args, driver_name, out)
        sampler.stop_flag.set()
        manifest["finished"] = now()
        manifest["wall_s"] = round(time.monotonic() - t0, 1)
        summ = out / "aggregate/results-summary.json"
        if summ.exists():
            rows = json.loads(summ.read_text()).get("rollouts") or []
            manifest["results"] = [{k: r.get(k) for k in ("clipgt_id", "score", "passed", "failure_reason", "status")}
                                   for r in rows]
        asls = sorted(out.glob("rollouts/*/*/rollout.asl"))
        manifest["asl"] = [{"path": str(a.relative_to(out)), "mb": round(a.stat().st_size / 1e6, 1)} for a in asls]
        (out / "chunk-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest.get(k) for k in ("sim_returncode", "wall_s", "results", "asl")}, indent=1))
    return 0 if manifest.get("sim_returncode") == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
