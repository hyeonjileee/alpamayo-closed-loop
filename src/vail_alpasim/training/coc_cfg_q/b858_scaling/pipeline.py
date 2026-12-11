"""SSH-independent serial queue. No worker may change another experiment."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import plan as p

STATE = p.ROOT / "runs/state.json"
PYTHON = p.REPO / ".venv/bin/python"


def stages():
    own = lambda *args: [str(PYTHON), str(p.ROOT / "engine.py"), *map(str, args)]
    result = [{"name": "gpu_smoke", "cmd": own("smoke"), "gpu_mib": 50000}]
    for arm in p.ARMS:
        for stage in range(5 if arm == "base120" else 1, 7):
            for action in ("capture", "train"):
                result.append(
                    {
                        "name": f"{arm}_{action}_{stage}",
                        "cmd": own(action, "--arm", arm, "--stage", stage),
                        "gpu_mib": 50000,
                    }
                )
    result.append({"name": "bf16_coc400", "cmd": own("bf16-coc"), "gpu_mib": 50000})
    for backbone, arms in (("w8", (*p.ARMS, "fixed")), ("bf16", ("q3", "fixed"))):
        for arm in arms:
            result.append(
                {
                    "name": f"eval_{backbone}_{arm}",
                    "cmd": own("evaluate", "--arm", arm, "--backbone", backbone),
                    "gpu_mib": 50000,
                }
            )
    result.append(
        {
            "name": "analyze_eval758",
            "cmd": [str(PYTHON), str(p.ROOT / "analyze.py")],
            "gpu_mib": 0,
        }
    )
    for arm in p.ARMS:
        for n in (32, 1):
            for count in (1, 40):
                result.append(
                    {
                        "name": f"closed_{arm}_n{n}_{count}",
                        "cmd": [
                            str(PYTHON),
                            str(p.ROOT / "closedloop.py"),
                            "--arm",
                            arm,
                            "--cache-n",
                            str(n),
                            "--scenes",
                            str(count),
                        ],
                        "gpu_mib": 50000,
                        "disk_gib": 35,
                    }
                )
    result.append(
        {
            "name": "analyze_closedloop",
            "cmd": [str(PYTHON), str(p.ROOT / "closedloop.py"), "--analyze"],
            "gpu_mib": 0,
        }
    )
    return result


def write_state(**details):
    current = p.read(STATE) if STATE.exists() else {"completed_stages": []}
    current.update(
        details, updated_at_unix=time.time(), supervisor_pid=os.getpid(), gpu_uuid=p.GPU
    )
    p.write(STATE, current)


def wait_resources(stage):
    while True:
        disk = shutil.disk_usage(p.ROOT).free / 2**30
        info = subprocess.run(
            [
                "nvidia-smi",
                f"--id={p.GPU}",
                "--query-gpu=index,uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        index, uuid, free = [x.strip() for x in info.stdout.strip().split(",")]
        if index != "1" or uuid != p.GPU:
            raise RuntimeError("Physical GPU1 identity mismatch")
        if int(free) >= stage["gpu_mib"] and disk >= stage.get("disk_gib", 25):
            return
        write_state(
            status="waiting_for_resources",
            stage=stage["name"],
            gpu_free_mib=int(free),
            disk_free_gib=disk,
            required_gpu_mib=stage["gpu_mib"],
            required_disk_gib=stage.get("disk_gib", 25),
        )
        time.sleep(30)


def worker():
    env = p.environment()
    lock = (p.ROOT / "runs/pipeline.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = stages()
    p.immutable(p.ROOT / "queue.json", queue)
    try:
        for index, stage in enumerate(queue):
            state = p.read(STATE) if STATE.exists() else {"completed_stages": []}
            if stage["name"] in state["completed_stages"]:
                continue
            p.check_frozen()
            write_state(
                status="checking_resources",
                stage=stage["name"],
                stage_index=index,
                total_stages=len(queue),
                child_pid=None,
            )
            wait_resources(stage)
            log = p.ROOT / "runs/logs" / f"{stage['name']}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            with log.open("a", buffering=1) as stream:
                stream.write(f"\nSTART {time.time()} {stage['cmd']!r}\n")
                child = subprocess.Popen(
                    stage["cmd"],
                    cwd=p.REPO,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                while child.poll() is None:
                    write_state(
                        status="running",
                        stage=stage["name"],
                        child_pid=child.pid,
                        log=str(log),
                        elapsed_stage_s=time.monotonic() - started,
                    )
                    time.sleep(10)
            if child.returncode != 0:
                raise RuntimeError(f"{stage['name']} exited {child.returncode}; {log}")
            state = p.read(STATE)
            write_state(
                status="stage_complete",
                child_pid=None,
                completed_stages=[*state["completed_stages"], stage["name"]],
            )
        write_state(
            status="complete",
            stage="all_experiments_complete",
            child_pid=None,
            finished_at_unix=time.time(),
        )
    except BaseException as error:
        write_state(status="failed", error=str(error), traceback=traceback.format_exc())
        raise


def launch():
    env = p.environment()
    if STATE.exists():
        state = p.read(STATE)
        pid = state.get("supervisor_pid")
        if pid and state.get("status") not in ("failed", "complete"):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(
                    f"Existing supervisor {pid}; refusing duplicate launch"
                )
    p.check_frozen()
    with (p.ROOT / "runs/supervisor.log").open("a") as log:
        child = subprocess.Popen(
            [str(PYTHON), str(p.ROOT / "pipeline.py"), "--worker"],
            cwd=p.REPO,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    p.write(
        p.ROOT / "runs/launch.json",
        {
            "pid": child.pid,
            "launched_at_unix": time.time(),
            "gpu_uuid": p.GPU,
            "ssh_independent": True,
            "reboot_persistent": False,
            "state": str(STATE),
        },
    )
    print(
        json.dumps({"pid": child.pid, "state": str(STATE), "stages": len(stages())}),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    elif not sys.argv[1:]:
        launch()
    else:
        raise SystemExit("usage: pipeline.py [--worker]")
