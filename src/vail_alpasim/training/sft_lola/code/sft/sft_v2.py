#!/usr/bin/env python3
"""SFT v2 (D66): train short, lateral-safe variants on the full training set, pick by a rule that
looks at lateral and longitudinal separately, check the finalists in closed loop on the validation
scenes, then run the 441 on the winner.

Why (SFT441_REPORT.md, SFT_REVIEW.md): every 4,000-sample pilot run improved the lateral error
(1.6 s 0.084-0.101 m vs 0.111 before SFT) while the 17 h main run (3.9x larger weight change)
lost it (0.113, plain-driving lateral spread +41 %). Within the short runs, uniform weights gave
the best 3 s lateral error.

D67 (10-07 09:30): the memorization check showed that long training made the lateral error worse even on
the training states, and only above ~72 km/h; a normalized curvature error becomes a lateral position error
~ v^2 (24x more than the same acceleration error at 90 km/h), so the loss hardly sees lateral precision at
speed. The arms therefore test a speed-scaled curvature weight (train.py --curv-speed-ref), and the main-run
checkpoint 900 (the 441 candidate of section C) competes in the validation closed loop.

Stages (state in <SFT_ROOT>/pipeline/v2_state.json; restart-safe, running containers are adopted):
  T  arms from v2_arms.json: each starts as soon as its GPUs are idle (cand441's 441 and reruns respected;
     a 441 slot with no chunk left is released right away, GPUs 0-1 stay for its rerun), train.py, then the
     pilot_val evaluations of its checkpoints on any free GPU (10-07 09:50). The "_ref" entry (checkpoint 900) runs the
     validation closed loop on its own slot meanwhile; stage V waits for it before using that slot's GPU.
     "Free" = not cand441's, no running container holds it (docker DeviceIDs), < 1.5 GB used, 3 checks 30 s apart.
  S  summary + pick (rule below) -> v2_pick.json
  V  closed-loop on the 182 validation scenes for the two finalists (2 slots each), paired with the
     original model's runs of the same scenes; 900 (from T) and pilot d (F3) compete too
  F  441 closed-loop for the winner (4 slots), infra / renderer-OOM reruns, report section D
     (skipped when the winner is 900: its 441 is section C)

Pick rule (fixed before the results; D66, D67 adds the high-speed guard and 900):
  guard   |lateral| 1.6 s and plain-driving |lateral| 1.6 s not worse than before SFT by more than
          1 paired SE, |lateral| 3 s at GT speed >= 72 km/h not worse than before SFT by more than 1 paired SE,
          overall 1.6 s error lower than before SFT
  rank    by |lateral| 3 s; the finalists are the best two (if only one passes, it and pilot d)
  winner  among the finalists, 900 and pilot d (its F3 run on the same scenes): candidates within 1 paired SE
          of the highest closed-loop score on the validation scenes count as tied; among those, the one
          with the smallest |lateral| 3 s

    nohup python sft_v2.py > /dev/null 2>&1 &
"""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SFT = Path("<HOME>/jm/SFT")
CODE = SFT / "sft"
D = Path("<SFT_ROOT>")
P = D / "pipeline"
PY = "<ALPASIM_ROOT>/.venv/bin/python"
IMG = "jm-a15-b858q3-route:20260923-v1"
STATE, LOG, ARMS = P / "v2_state.json", P / "v2.log", P / "v2_arms.json"
KEY = ["scene_id", "t0_us"]


def say(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")
    eta_row(msg) if msg.startswith(("V2 ", "V2:")) else None


def eta_row(text: str) -> None:
    with open(P / "eta_md.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        e = SFT / "ETA.md"
        s = e.read_text().rstrip("\n") + f"\n| {time.strftime('%m-%d %H:%M')} | (auto) {text.replace('|', '/')} |\n"
        tmp = e.with_suffix(".v2.tmp")
        tmp.write_text(s)
        tmp.replace(e)


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def mark(stage: str, **kw) -> None:
    s = state()
    s[stage] = {"status": "done", "at": time.strftime("%F %T"), **kw}
    STATE.write_text(json.dumps(s, indent=1, ensure_ascii=False))


def running_container(marker: str) -> str | None:
    out = subprocess.run(["docker", "ps", "--no-trunc", "--format", "{{.ID}}\t{{.Command}}"], capture_output=True, text=True).stdout
    return next((l.split("\t")[0] for l in out.splitlines() if marker in l), None)


def docker_cmd(gpus, args: list[str], name: str) -> list[str]:
    gpus = [gpus] if isinstance(gpus, int) else list(gpus)
    dev = f"device={gpus[0]}" if len(gpus) == 1 else '"device=' + ",".join(map(str, gpus)) + '"'
    return ["docker", "run", "--rm", "--name", name, "--gpus", dev, "--ipc=host", "-v", f"{CODE}:/work/sft:ro",
            "-v", "<SFT_ROOT>:<SFT_ROOT>", "-w", "/work/sft", "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "--entrypoint", "python", IMG, *args]


def gpu_mem() -> dict[int, int]:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    return {int(a): int(b) for a, b in (l.split(",") for l in q)}


def container_gpus() -> set[int]:
    """GPUs given to any running container (docker DeviceIDs). A container that has just started holds no memory yet,
    so the memory check alone lets two jobs onto one GPU (10-07 09:31: a diag check died of OOM on GPU 3)."""
    ids = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True).stdout.split()
    if not ids:
        return set()
    out = subprocess.run(["docker", "inspect", "-f", "{{json .HostConfig.DeviceRequests}}", *ids], capture_output=True, text=True).stdout
    gpus = set()
    for line in out.splitlines():
        for req in json.loads(line) or [] if line.strip().startswith(("[", "null")) else []:
            gpus |= {0, 1, 2, 3} if req.get("Count") == -1 else {int(x) for x in req.get("DeviceIDs") or [] if str(x).isdigit()}
    return gpus


def reserved() -> set[int]:
    """GPUs that cand441.py (the 441 of checkpoint 900 and its reruns) still needs.
    During its main run, GPUs 0 and 1 stay reserved for the rerun (cand441.py reruns on 1:0, plus 3:2 only when
    GPUs 2 and 3 are both idle), and every other GPU is released as soon as no 441 chunk can land on it any more:
    all chunks handed out, none waiting to be split and retried, and that slot's last chunk finished (10-07 09:50)."""
    if not subprocess.run(["pgrep", "-f", "python cand441.py"], capture_output=True, text=True).stdout.strip():
        return set()
    log = (P / "cand441.log").read_text() if (P / "cand441.log").exists() else ""
    if "report C rc" in log:
        return set()
    if "infra scenes -> rerun on" in log:
        slots = log.split("infra scenes -> rerun on")[-1].split("\n")[0].strip()
        return {int(x) for sl in slots.split(",") for x in sl.split(":")}
    allg = {0, 1, 2, 3}
    if "441 slots" not in log or " finished rc=" in log:  # not started / between the main run and the rerun decision
        return allg
    try:
        slots = log.split("441 slots")[-1].split("\n")[0].strip().split(",")
        run_line = next(l for l in reversed(log.splitlines()) if "orchestrate.py" in l and "--out-root" in l)
        st = json.loads((Path(run_line.split("--out-root")[-1].split()[0]) / "state.json").read_text())
        ch = {k: v for k, v in st.get("chunks", {}).items() if not k.startswith("_")}
        main = [k for k in ch if len(k) == 5]  # c0000 ... (split halves are c0000a, c0000b, ...)
        pending = len(main) < st["config"]["chunks"]
        pending |= any(v["status"] == "split" and not {k + "a", k + "b"} <= ch.keys() for k, v in ch.items())
        pending |= any(v["status"] == "failed" and v.get("n_scenes", 1) > 1 for v in ch.values())  # about to be split
        if pending or any(v["status"] not in ("done", "running", "split", "failed") for v in ch.values()):
            return allg
        busy = {int(x) for v in ch.values() if v["status"] == "running" for x in slots[int(v["slot"][1:])].split(":")}
        return {0, 1} | busy
    except (StopIteration, OSError, ValueError, KeyError, IndexError):
        return allg


def ref_running(out: Path) -> bool:
    return bool(subprocess.run(["pgrep", "-f", f"{out}"], capture_output=True, text=True).stdout.strip())


def ckpt(arm: str, step) -> Path:
    return D / f"runs/v2_{arm}" / ("lora_final.pt" if step == "final" else f"lora_step{step}.pt")


def eval_out(arm: str, step) -> Path:
    return D / f"eval/v2_{arm}_{step}.parquet"


# ------------------------------------------------------------------------------------------- T
def stage_t(arms: dict) -> None:
    """Each arm trains on its own GPUs (torchrun), then its listed checkpoints are evaluated on pilot_val
    on the same GPUs, as soon as its training ends."""
    SKIP = ("lr", "samples", "note", "gpus", "batch", "save_every", "eval_steps")  # the rest become train.py flags

    def train(k, a):
        extra = []
        for x, v in a.items():
            if x not in SKIP:
                extra += [f"--{x.replace('_', '-')}"] + ([] if v is True else [str(v)])
        run = ["-m", "torch.distributed.run", "--nproc_per_node", str(len(a["gpus"])), "train.py"] if len(a["gpus"]) > 1 else ["train.py"]
        return docker_cmd(a["gpus"], [*run, "--manifest", str(D / "manifest.parquet"), "--subset", "train", "--samples", str(a["samples"]),
                                      "--batch", str(a["batch"]), "--lr", str(a["lr"]), "--rank", "16", "--objective", "q3_fm",
                                      "--out", str(D / f"runs/v2_{k}"), "--save-every", str(a["save_every"]), *extra], f"sft-v2-train-{k}")

    def evaluate(g, k, step):
        return docker_cmd(g, ["eval_openloop.py", "--manifest", str(D / "manifest.parquet"), "--subset", "pilot_val",
                              "--lora", str(ckpt(k, step)), "--rank", "16", "--out", str(eval_out(k, step))], f"sft-v2-eval-{k}-{step}")

    procs = {}  # key -> (phase, gpus, Popen)
    todo = {k: [st for st in a["eval_steps"] if not eval_out(k, st).exists()] for k, a in arms.items()}
    waiting = {}  # arm -> consecutive idle checks of its GPUs (3 x 30 s before it starts)
    for k, a in arms.items():
        if not ckpt(k, "final").exists():
            cid = running_container(f"--out {D}/runs/v2_{k} ")
            if cid:
                procs[(k, "train")] = ("train", a["gpus"], subprocess.Popen(["docker", "wait", cid], stdout=open(P / f"v2_train_{k}.log", "a"),
                                                                           stderr=subprocess.STDOUT))
                say(f"V2 {k} training resumed (GPU {a['gpus']})")
            else:
                waiting[k] = 0
    ref = REF.get("name")
    ref_out = D / f"cl_val_{ref}" if ref else None
    ref_wait = 0 if ref and not cl_finished(ref_out) and not ref_running(ref_out) else None
    idle = {}  # GPU -> consecutive idle checks, for the evaluations
    while procs or any(todo.values()) or waiting:
        mem, res = gpu_mem(), reserved() | container_gpus()  # not free: cand441's GPUs and any GPU a container holds
        for k in list(waiting):
            g = arms[k]["gpus"]
            waiting[k] = waiting[k] + 1 if all(mem.get(x, 0) < 1500 and x not in res for x in g) else 0
            if waiting[k] >= 3:
                del waiting[k]
                procs[(k, "train")] = ("train", g, subprocess.Popen(train(k, arms[k]), stdout=open(P / f"v2_train_{k}.log", "a"),
                                                                   stderr=subprocess.STDOUT))
                say(f"V2 {k} training started (GPU {g}): {arms[k].get('note', '')}")
        if ref_wait is not None:
            g = [int(x) for x in REF["slot"].split(":")]
            ref_wait = ref_wait + 1 if all(mem.get(x, 0) < 1500 and x not in res for x in g) else 0
            if ref_wait >= 3:
                ref_wait = None
                subprocess.Popen([PY, "-c", f"import sft_v2 as v; from pathlib import Path; v.closedloop({ref!r}, Path({str(SFT / 'scenes/val182.txt')!r}), "
                                  f"Path({str(ref_out)!r}), {REF['slot']!r}, {REF['port']}, None, None)"], cwd=CODE, stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
                say(f"V2 reference {ref} validation closed-loop run started (slot {REF['slot']})")
        for key, (ph, gp, pr) in list(procs.items()):
            if pr.poll() is not None:
                del procs[key]
                if ph == "train":
                    say(f"V2 {key[0]} training finished (exit {pr.returncode})")
                    if not ckpt(key[0], "final").exists():  # failed: evaluate the checkpoints it left, else T would wait forever
                        todo[key[0]] = [st for st in todo[key[0]] if st != "final" and ckpt(key[0], st).exists()]
                        say(f"V2 {key[0]} training failed: no final checkpoint, remaining evaluations {todo[key[0]] or 'none'}")
                else:
                    say(f"v2 {key[0]} {key[1]} on GPU {gp} exit {pr.returncode}")
        # checkpoint evaluations run on any GPU free for three checks in a row (the arms' start rule), not only the
        # arm's own (10-07 09:50, no idle GPUs): a step checkpoint once its file is 2 min old (torch.save is not
        # atomic), the final one once training exited. Held: GPUs of running jobs, of arms still waiting to train, of
        # the reference closed loop (it takes GPU 3 first when the diag check ends), cand441's, and any container's.
        held = {g for (ph, gp, pr) in procs.values() for g in (gp if isinstance(gp, list) else [gp])} | res
        held |= {g for k in waiting for g in arms[k]["gpus"]}
        if ref and (ref_wait is not None or ref_running(ref_out)):
            held |= {int(x) for x in REF["slot"].split(":")}
        for g in mem:
            idle[g] = idle.get(g, 0) + 1 if g not in held and mem[g] < 1500 else 0
        ready = [(k, st) for k in arms for st in todo[k]
                 if ((k, "train") not in procs and ckpt(k, "final").exists() if st == "final"
                     else ckpt(k, st).exists() and time.time() - ckpt(k, st).stat().st_mtime > 120)]
        for g, (k, st) in zip([g for g in sorted(mem) if idle[g] >= 3], ready):
            todo[k].remove(st)
            idle[g] = 0
            procs[(k, f"eval{st}")] = ("eval", g, subprocess.Popen(evaluate(g, k, st), stdout=open(P / f"v2_eval_{k}.log", "a"),
                                                                   stderr=subprocess.STDOUT))
            say(f"v2 {k}@{st} evaluation started on GPU {g}")
        time.sleep(30)
    mark("T", arms=list(arms))


def cl_finished(out: Path) -> bool:
    st = out / "state.json"
    return st.exists() and json.loads(st.read_text()).get("chunks", {}).get("_run", {}).get("status") == "finished"


# ------------------------------------------------------------------------------------------- S
def split_stats(f: Path, base: pd.DataFrame) -> dict:
    d = pd.read_parquet(f).merge(base[KEY + ["lat_1.6s", "lat_3s", "plain", "fast"]].rename(columns={"lat_1.6s": "b16", "lat_3s": "b3"}), on=KEY)
    dl = d["lat_1.6s"].abs() - d["b16"].abs()
    dp = (d["lat_1.6s"].abs() - d["b16"].abs())[d.plain]
    dh = (d["lat_3s"].abs() - d["b3"].abs())[d.fast]  # GT speed >= 72 km/h (D67)
    se = lambda x: float(x.std(ddof=1) / len(x) ** 0.5)
    return {"err16": float(d["err_1.6s"].mean()), "lat16": float(d["lat_1.6s"].abs().mean()), "dlat16": float(dl.mean()), "se16": se(dl),
            "plain16": float(d.loc[d.plain, "lat_1.6s"].abs().mean()), "dplain": float(dp.mean()), "seplain": se(dp),
            "fast_lat3": float(d.loc[d.fast, "lat_3s"].abs().mean()), "dfast3": float(dh.mean()), "sefast3": se(dh),
            "lat3": float(d["lat_3s"].abs().mean()), "lon16": float(d["lon_1.6s"].abs().mean()), "lonbias": float(d["lon_1.6s"].mean()),
            "spread16": float(d["lat_1.6s"].std())}


def stage_s(arms: dict) -> None:
    base = pd.read_parquet(D / "eval/pilot_base.parquet")
    base["plain"] = base.tags.fillna("") == ""
    sp = pd.read_parquet(D / "manifest.parquet", columns=KEY + ["speed_mps"])
    base = base.merge(sp, on=KEY, how="left")
    base["fast"] = base.speed_mps >= 20.0  # 72 km/h
    b_err = float(base["err_1.6s"].mean())
    rows = {f"{k}@{st}": split_stats(eval_out(k, st), base) for k, a in arms.items() for st in a["eval_steps"] if eval_out(k, st).exists()}
    rows["pilotd"] = split_stats(D / "eval/pilot_d.parquet", base)
    if REF.get("name"):
        rows[REF["name"]] = split_stats(D / f"eval/main_lora_step{REF['name'][6:]}.parquet", base)
    ok = {c: v for c, v in rows.items() if "@" in c and v["dlat16"] <= v["se16"] and v["dplain"] <= v["seplain"]
          and v["dfast3"] <= v["sefast3"] and v["err16"] < b_err}
    best_per_arm = {}
    for c in sorted(ok, key=lambda c: ok[c]["lat3"]):
        best_per_arm.setdefault(c.split("@")[0], c)
    ranked = sorted(best_per_arm.values(), key=lambda c: ok[c]["lat3"])
    finalists = ranked[:2] if len(ranked) >= 2 else ranked + ["pilotd"]
    (P / "v2_pick.json").write_text(json.dumps({"rows": rows, "passed_guard": list(ok), "best_per_arm": best_per_arm, "finalists": finalists,
                                                  "rule": __doc__.split("Pick rule")[1].split("nohup")[0].strip()}, indent=1, ensure_ascii=False))
    say(f"V2 open-loop decision: passed the rules {list(ok) or 'none'}, best per arm {best_per_arm}, finalists {finalists}")
    mark("S", finalists=finalists)


# ------------------------------------------------------------------------------------------- V / F
def lora_of(name: str) -> str:
    if name == "pilotd":
        return str(D / "runs/pilot_d/lora_final.pt")
    if name.startswith("v1step"):  # main-run checkpoint, image jm-a15-b858q3-sft:v1stepN built by cand441.py
        return str(D / f"runs/main_v1/lora_step{name[6:]}.pt")
    arm, step = name.split("@")
    return str(ckpt(arm, step))


def tag_of(name: str) -> str:  # docker tag / directory friendly: "W@400" -> "v2w400", "v1step900" stays
    if name.startswith("v1step"):
        return name
    return "v2" + name.replace("@", "").replace("final", "f").lower()


def build(name: str) -> None:
    """One image at a time: build.sh copies the LoRA to deploy/overlay/lora.pt, so two builds at once could swap them.
    Afterwards the LoRA inside the image must hash the same as the source file."""
    tag = tag_of(name)
    subprocess.run([str(SFT / "deploy/build.sh"), lora_of(name), tag, "16"], stdout=open(LOG, "a"), stderr=subprocess.STDOUT, check=True)
    src = subprocess.run(["sha256sum", lora_of(name)], capture_output=True, text=True).stdout.split()[0]
    got = (SFT / f"deploy/build-{tag}.sha256").read_text().split()[0]
    if src != got:
        raise RuntimeError(f"image {tag} holds a different LoRA ({got[:12]} != {src[:12]})")
    say(f"image jm-a15-b858q3-sft:{tag} built, LoRA sha {src[:12]} checked")


def closedloop(name: str, scene_list: Path, out: Path, slots: str, port: int, scenes_csv: Path | None,
               rerun_slots: str | None = "1:0") -> None:
    """Closed loop of one image on a scene list, then (rerun_slots given) its infra / renderer-OOM scenes again with
    driver and renderer on different GPUs. rerun_slots must be GPUs this run owns; None = later, via rerun_infra()."""
    tag = tag_of(name)
    if cl_finished(out):
        if rerun_slots:
            rerun_infra(name, scene_list, out, rerun_slots, port)
        return
    orch = [PY, "orchestrate.py", "--mode", "closedloop", "--harmonizer", "off", "--scene-list", str(scene_list), "--slots", slots,
            "--chunk-size", "12", "--driver-image", f"jm-a15-b858q3-sft:{tag}", "--port-base", str(port), "--driver-port-base", str(port + 1000),
            "--out-root", str(out)]
    pre_code = ("import sys; from pathlib import Path; import prefetch; "
                + (f"prefetch.SCENES = Path({str(scenes_csv)!r}); " if scenes_csv else "")
                + f"sys.argv = ['prefetch.py', '--out-root', {str(out)!r}]; sys.exit(prefetch.main())")
    orch_p = subprocess.Popen(orch, cwd=SFT / "collect", stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    time.sleep(20)
    pre = subprocess.Popen([PY, "-c", pre_code], cwd=SFT / "collect", stdout=open(P / f"v2_prefetch_{name}.log", "a"), stderr=subprocess.STDOUT)
    orch_p.wait()
    pre.terminate()
    if rerun_slots:
        rerun_infra(name, scene_list, out, rerun_slots, port)


def rerun_infra(name: str, scene_list: Path, out: Path, slots: str, port: int) -> None:
    sys.path.insert(0, str(CODE))
    import report_sft441 as rep
    if cl_finished(Path(str(out) + "_rerun")):
        return
    bad = [x for x, r in rep.results([out]).items() if rep.is_infra(r)]
    if bad:
        f = P / f"v2_infra_{out.name}.txt"
        f.write_text("\n".join(bad) + "\n")
        subprocess.run([PY, "orchestrate.py", "--mode", "closedloop", "--harmonizer", "off", "--scene-list", str(scene_list),
                        "--scene-file", str(f), "--slots", slots, "--chunk-size", "3", "--driver-image", f"jm-a15-b858q3-sft:{tag_of(name)}",
                        "--port-base", str(port + 500), "--driver-port-base", str(port + 1500), "--out-root", str(out) + "_rerun"],
                       cwd=SFT / "collect", stdout=open(LOG, "a"), stderr=subprocess.STDOUT)


def scores(roots: list[Path], ids: list[str]) -> pd.Series:
    sys.path.insert(0, str(CODE))
    import report_sft441 as rep
    res = rep.results(roots)
    return pd.Series({x: float(res[x].get("score") or 0) for x in ids if not rep.is_infra(res.get(x))})


def stage_v() -> None:
    fin = state()["S"]["finalists"]
    val = SFT / "scenes/val182.txt"
    run_dir = {n: (D / "cl_val_pilot_d" if n == "pilotd" else D / f"cl_val_{tag_of(n)}") for n in fin}  # pilot d: reuse its F3 run
    for name in fin:
        if name != "pilotd":
            build(name)
    procs = []
    for i, (name, slots, rslots, port) in enumerate(zip(fin, ("0:0,1:1", "2:2,3:3"), ("1:0", "3:2"), (40000, 42000))):
        if name == "pilotd":
            continue
        ref = REF.get("name")
        ref_gpus = {int(x) for x in REF.get("slot", "").split(":") if x}
        if ref and ref_gpus & {int(x) for sl in slots.split(",") for x in sl.split(":")}:
            while ref_running(D / f"cl_val_{ref}"):  # the reference still holds one of these GPUs (10-07 09:50)
                time.sleep(60)
        procs.append(subprocess.Popen([PY, "-c", f"import sft_v2 as v; from pathlib import Path; v.closedloop({name!r}, Path({str(val)!r}), "
                                       f"Path({str(run_dir[name])!r}), {slots!r}, {port}, None, {rslots!r})"], cwd=CODE,
                                      stdout=open(LOG, "a"), stderr=subprocess.STDOUT))
        time.sleep(60)
    say(f"V2 validation closed-loop runs started: {fin}")
    for pr in procs:
        pr.wait()
    ref = REF.get("name")
    if ref:  # the reference started in stage T on its own slot; wait for it, or finish it now
        ref_out = D / f"cl_val_{ref}"
        while ref_running(ref_out):
            time.sleep(60)
        closedloop(ref, val, ref_out, "0:0,1:1,2:2,3:3", REF["port"], None, "1:0,3:2")  # finishes it if needed, then its reruns
        run_dir[ref] = ref_out
    ids = [x for x in val.read_text().split() if x]
    base = scores([D / r for r in ("closedloop_off", "closedloop_off_part2", "closedloop_off_rerun", "closedloop_off_part2_rerun")], ids)
    runs = {n: scores([run_dir[n], Path(str(run_dir[n]) + "_rerun")], ids) for n in fin}
    runs["pilotd(F3)"] = scores([D / "cl_val_pilot_d"], ids)
    if ref:
        runs[ref] = scores([run_dir[ref], Path(str(run_dir[ref]) + "_rerun")], ids)
    common = sorted(set(base.index).intersection(*[set(v.index) for v in runs.values()]))
    summ = {"n": len(common), "base": round(float(base[common].mean()), 4)}
    for n, v in runs.items():
        dd = v[common] - base[common]
        summ[n] = {"score": round(float(v[common].mean()), 4), "pass": int((v[common] > 0).sum()),
                   "vs_base": f"{dd.mean():+.4f} ± {dd.std(ddof=1) / len(dd) ** 0.5:.4f}"}
    lat3 = json.loads((P / "v2_pick.json").read_text())["rows"]
    cands = list(dict.fromkeys(fin + ["pilotd"] + ([ref] if ref else [])))  # pilot d (F3) and 900 always compete
    key_of = lambda n: "pilotd(F3)" if n == "pilotd" else n
    top = max(cands, key=lambda n: float(runs[key_of(n)][common].mean()))
    tied = []  # candidates the top one does not beat by more than 1 paired SE (the top one included)
    for n in cands:
        dd = runs[key_of(top)][common] - runs[key_of(n)][common]
        if n == top or dd.mean() <= float(dd.std(ddof=1) / len(dd) ** 0.5):
            tied.append(n)
    win = min(tied, key=lambda n: lat3[n]["lat3"])
    summ["tied_with_top"] = tied
    summ["winner"] = win
    (P / "v2_closedloop_val.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    say(f"V2 validation closed-loop decision: {json.dumps(summ, ensure_ascii=False)}")
    mark("V", winner=win)


def stage_f() -> None:
    win = state()["V"]["winner"]
    if win.startswith("v1step"):
        say(f"V2 441 skipped: winner {win} already has a 441 result (SFT441_REPORT.md section C)")
        mark("F", winner=win, skipped=True)
        return
    out = D / f"eval441_sft_{tag_of(win)}"
    build(win)
    closedloop(win, SFT / "scenes/eval441.txt", out, "0:0,1:1,2:2,3:3", 44000, D / "eval441_sft_v1_meta/eval441_scenes.csv", "1:0,3:2")
    subprocess.run([PY, "-c", f"import report_sft441 as r, sys; from pathlib import Path; "
                    f"b, s = r.section_h([Path('{out}'), Path('{out}_rerun')], 'D. SFT v2 winner {win} 441', ref=r.SFT_ROOTS, label='SFT v2 {win} 441 auto report (D)'); "
                    f"r.write_section('D', b); r.eta_row(s); print(b)"], cwd=CODE, stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    say(f"V2 441 finished ({win}): SFT441_REPORT.md section D")
    mark("F", winner=win)


REF: dict = {}


def main() -> int:
    cfg = json.loads(ARMS.read_text())
    arms = {k: v for k, v in cfg.items() if not k.startswith("_")}
    REF.update(cfg.get("_ref", {}))
    for name, fn in (("T", lambda: stage_t(arms)), ("S", lambda: stage_s(arms)), ("V", stage_v), ("F", stage_f)):
        if state().get(name, {}).get("status") != "done":
            fn()
    say("V2 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
