"""Run B858 Eval758 alongside C1566; preserve the frozen serial queue."""

import argparse
import fcntl
import os
import shutil
import subprocess
import time
import traceback
from collections import Counter

import plan as p
import priority_openloop as helper

ROOT = p.ROOT / "runs/priority_b858_openloop"
OUTPUT = p.ROOT / "runs/eval/w8/B858"
PYTHON = p.REPO / ".venv/bin/python"
SCRIPT = p.ROOT / "priority_b858.py"
COMMAND = [
    str(PYTHON),
    str(p.ROOT / "engine.py"),
    "evaluate",
    "--arm",
    "B858",
    "--backbone",
    "w8",
]
# Only changes this process's read-only verification helper, not its source or outputs.
helper.ARMS = ("base120", "A558", "B858")


def state(status, **extra):
    path = ROOT / "state.json"
    value = p.read(path) if path.exists() else {}
    value.update(
        status=status,
        supervisor_pid=os.getpid(),
        updated_at_unix=time.time(),
        gpu_uuid=p.GPU,
        scenes_complete=helper.progress("B858"),
        scenes_requested=758,
        training_state=str(p.ROOT / "runs/state.json"),
        **extra,
    )
    p.write(path, value)


def check_no_serial_collision():
    main = p.read(p.ROOT / "runs/state.json")
    if main.get("stage") == "eval_w8_B858" and main.get("status") in {
        "running",
        "checking_resources",
        "waiting_for_resources",
    }:
        raise RuntimeError(
            "Serial queue is already evaluating B858; refusing duplicate"
        )


def report():
    import numpy as np

    helper.verify_completed("B858")
    plan = p.read(p.ROOT / "plan.json")
    ids = plan["eval_ids"]
    commands = np.asarray([plan["rows"][sid]["command"] for sid in ids])
    releases = np.asarray([plan["rows"][sid]["release"] for sid in ids])
    names = [f"B858_q{i}" for i in range(1, 7)]
    arrays = {name: np.zeros((758, 5)) for name in names}
    counts = {name: Counter() for name in names}
    for i, sid in enumerate(ids):
        row = p.read(OUTPUT / "scenes" / f"{sid}.json")
        for name, rollouts in row["conditions"].items():
            assert [v["seed"] for v in rollouts] == [42, 123]
            arrays[name][i] = np.mean(
                [
                    [v["reward"], *[v["metrics"][m] for m in helper.METRICS[1:]]]
                    for v in rollouts
                ],
                axis=0,
            )
            for v in rollouts:
                counts[name].update(map(str, v["selected_weights"]))
    summaries = {}
    for name, data in arrays.items():

        def metric(mask, data=data):
            return dict(zip(helper.METRICS, data[mask].mean(0).tolist(), strict=True))

        summaries[name] = {
            "mean": metric(np.ones(758, dtype=bool)),
            "command": {c: metric(commands == c) for c in p.COMMANDS},
            "release": {r: metric(releases == r) for r in ("2601", "2604")},
            "macro": dict(
                zip(
                    helper.METRICS,
                    np.mean(
                        [data[commands == c].mean(0) for c in p.COMMANDS], axis=0
                    ).tolist(),
                    strict=True,
                )
            ),
            "action_counts": dict(counts[name]),
        }
    p.write(
        ROOT / "summary.json",
        {
            "status": "complete",
            "scenes": 758,
            "seeds": [42, 123],
            "policies": summaries,
            "validation_sha256": p.sha(OUTPUT / "validation.json"),
            "scope": "B858 early open-loop evaluation; not final all-arm model selection",
        },
    )
    lines = [
        "# B858 Q1–Q6 — Eval758",
        "",
        "758 scenes; same native W8 CoC/PPL, seeds 42/123, ten diffusion steps.",
        "",
        "| Policy | Reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{summaries[name]['mean'][m]:.6f}" for m in helper.METRICS)
            + " |"
        )
    lines.extend(
        [
            "",
            "Command/release/macro metrics and all action counts: summary.json.",
            "This benchmark is also used for Q selection, not untouched confirmation.",
        ]
    )
    p.destination(ROOT / "summary.md").write_text("\n".join(lines) + "\n")


def worker(lock_fd):
    lock = os.fdopen(lock_fd, "a")
    child = None
    try:
        env = p.environment()
        p.check_frozen()
        import engine

        checkpoints = {
            f"B858_q{i}": engine.checkpoint_info(p.checkpoint("B858", i))
            for i in range(1, 7)
        }
        p.immutable(
            ROOT / "execution_contract.json",
            {
                "script_sha256": p.sha(SCRIPT),
                "helper_sha256": p.sha(helper.__file__),
                "plan_sha256": p.sha(p.ROOT / "plan.json"),
                "source_contract_sha256": p.sha(p.ROOT / "source_contract.json"),
                "policies": checkpoints,
                "command": COMMAND,
                "gpu_uuid": p.GPU,
                "seeds": [42, 123],
                "steps": 10,
                "scenes": 758,
                "canonical_output": str(OUTPUT),
                "serial_queue_reuses_outputs": True,
            },
        )
        state("preflight_complete", child_pid=None, started_at_unix=time.time())
        if not (OUTPUT / "validation.json").exists():
            while True:
                check_no_serial_collision()
                free = helper.gpu_free()
                disk = shutil.disk_usage(p.ROOT).free / 2**30
                if free >= 75000 and disk >= 35:
                    break
                state("waiting_for_resources", gpu_free_mib=free, disk_free_gib=disk)
                time.sleep(10)
            p.check_frozen()
            log = ROOT / "B858.log"
            with log.open("a", buffering=1) as stream:
                stream.write(f"\nSTART {time.time()} {COMMAND!r}\n")
                child = subprocess.Popen(
                    COMMAND,
                    cwd=p.REPO,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
                started = time.monotonic()
                while child.poll() is None:
                    state(
                        "running",
                        child_pid=child.pid,
                        log=str(log),
                        elapsed_eval_s=time.monotonic() - started,
                    )
                    time.sleep(10)
            if child.returncode != 0:
                raise RuntimeError(f"B858 evaluator exited {child.returncode}; {log}")
        helper.verify_completed("B858")
        state("analyzing", child_pid=None)
        report()
        state(
            "complete",
            child_pid=None,
            finished_at_unix=time.time(),
            summary=str(ROOT / "summary.md"),
        )
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()  # Only this supervisor's own evaluator, never training.
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        state(
            "failed", child_pid=None, error=str(error), traceback=traceback.format_exc()
        )
        raise
    finally:
        lock.close()


def launch():
    env = p.environment()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p.check_frozen()
        check_no_serial_collision()
        with (ROOT / "supervisor.log").open("a") as stream:
            child = subprocess.Popen(
                [str(PYTHON), str(SCRIPT), "--worker", "--lock-fd", str(lock.fileno())],
                cwd=p.REPO,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        p.write(
            ROOT / "launch.json",
            {
                "pid": child.pid,
                "launched_at_unix": time.time(),
                "gpu_uuid": p.GPU,
                "ssh_independent": True,
                "reboot_persistent": False,
                "state": str(ROOT / "state.json"),
            },
        )
        print(
            f"B858 priority supervisor PID {child.pid}; {ROOT / 'state.json'}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args.lock_fd)
    else:
        launch()
