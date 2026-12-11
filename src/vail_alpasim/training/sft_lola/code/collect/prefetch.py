#!/usr/bin/env python3
"""Keep the scenes the running chunks will open next in the page cache.

The scene usdz files sit on USB spinning disks (<DATA_ROOT>, <DATA_ROOT>). When every
slot loads its own scene at once, the disk seeks between them and gives
~50-65 MB/s, so slots wait on the disk and the GPUs take turns sitting idle.
This reads the files the slots will open next, one at a time per disk, so the
disk streams sequentially and the renderer and physics read from RAM instead.

Only the parts of a usdz the services read are fetched: every zip member but
volume.nurec (the NRend volume, unused with --no-enable-nrend), about 2/3 of
the file, in one contiguous stretch.

Runs beside orchestrate.py and only reads its state.json and the runtime logs,
so it can be started and stopped at any time without touching the run.

    python prefetch.py --out-root <SFT_ROOT>/gtfollow_off

Each scene's setup time (cameras requested -> session started) is logged as
"ready" (prefetched before the job asked for it) or "late", with running medians.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SCENES = Path("<HOME>/jm/SFT/scenes/scenes.csv")
POLL_S = 3
BLOCK = 8 << 20
QUEUE_AHEAD = 32 << 20
# Page-cache residency can't be checked here: the exFAT files are root-owned and
# read-only to us, so mincore() reports every page resident and RWF_NOWAIT is
# unsupported. A file fetched within FRESH_S counts as cached; the cache
# (~180 GB) is far larger than the lookahead, and re-reading a cached file costs
# no disk time anyway.
FRESH_S = 900
LINE = re.compile(r"^(\d\d):(\d\d):(\d\d\.\d+) .*?(?:Requesting available cameras for "
                  r"scene_id='([^']+)'|Session STARTING: .*scene=(\S+))", re.M)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def needed_ranges(path: str, skip: set[str]) -> list[tuple[int, int]]:
    """Byte ranges of the usdz holding every member except those in `skip`."""
    size = os.path.getsize(path)
    with zipfile.ZipFile(path) as z:
        infos = sorted(z.infolist(), key=lambda i: i.header_offset)
        ends = [i.header_offset for i in infos[1:]] + [z.start_dir]
    ranges, pos = [], 0
    for info, end in zip(infos, ends):
        if info.filename in skip:
            if info.header_offset > pos:
                ranges.append((pos, info.header_offset))
            pos = end
    if pos < size:
        ranges.append((pos, size))
    return ranges


def readahead_step(path: str) -> int:
    """Most one WILLNEED call reads ahead: max(max_sectors_kb, read_ahead_kb) of the disk."""
    dev = os.stat(path).st_dev
    node = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve()
    queue = node / "queue" if (node / "queue").exists() else node.parent / "queue"
    try:
        return max(int((queue / f).read_text()) for f in ("max_sectors_kb", "read_ahead_kb")) << 10
    except (OSError, ValueError):
        return 128 << 10


def read_through(path: str, skip: set[str]) -> int:
    """Read the needed ranges once, front to back, so they land in the page cache.

    Plain reads only keep one small readahead in flight, so with the job's own
    loads on the same disk this file got a 1/N share (~10 MB/s). WILLNEED hints
    keep QUEUE_AHEAD bytes of contiguous reads queued instead; the scheduler
    serves them in sector order, so the disk mostly stays on this file.
    """
    step, n = readahead_step(path), 0
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        for a, b in needed_ranges(path, skip):
            hinted = a & ~4095  # page-aligned, so each hint covers exactly `step`
            while a < b:
                while hinted < min(b, a + QUEUE_AHEAD):
                    os.posix_fadvise(fd, hinted, min(step, b - hinted), os.POSIX_FADV_WILLNEED)
                    hinted += step
                if not (k := len(os.pread(fd, min(BLOCK, b - a), a))):
                    break
                a += k
                n += k
    finally:
        os.close(fd)
    return n


def seconds(h: str, m: str, s: str) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


@dataclass
class LogTail:
    """Parses only what was appended to a runtime worker log since the last poll."""
    path: Path
    offset: int = 0
    inode: int = 0
    requested: dict[str, float] = field(default_factory=dict)
    started: dict[str, float] = field(default_factory=dict)

    def poll(self) -> None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        if st.st_ino != self.inode or st.st_size < self.offset:
            self.offset, self.inode = 0, st.st_ino
            self.requested.clear()
            self.started.clear()
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n") + 1  # a partial last line waits for the next poll
        self.offset += end
        for h, m, s, asked, began in LINE.findall(data[:end].decode(errors="ignore")):
            if asked:
                self.requested.setdefault(asked, seconds(h, m, s))
            else:
                self.started.setdefault(began, seconds(h, m, s))


class Plan:
    """The scenes the slots will open next, most urgent first.

    Depth -1: a worker is loading it now. A miss must be fetched here too: the
    deep queue below starves the job's own reader (~1 MB/s), while the pages
    fetched here serve its reads. Depth 0, 1, ... are the next unstarted scenes
    of each running chunk; the first scenes of the chunks queued next follow
    from depth 1.
    """

    def __init__(self, out_root: Path, split: str, ahead: int, next_chunks: int) -> None:
        self.out_root, self.ahead, self.next_chunks = out_root, ahead, next_chunks
        self.state_path = out_root / "state.json"
        cfg = json.loads(self.state_path.read_text())["config"]
        df = pd.read_csv(SCENES, dtype={"release": str})
        if cfg.get("scene_ids"):
            # orchestrate.py records the exact list it chunks (scene files, reruns,
            # scenes rendered with a harmonizer setting other than their assignment)
            df = df.set_index("scene_id").loc[cfg["scene_ids"]].reset_index()
        else:
            df = df[df.split.isin(set(split.split(","))) & (df.harmonizer == cfg["harmonizer"])]
            df = df.iloc[: cfg["scenes"]]
        self.scenes = df.scene_id.tolist()
        self.usdz = {s: os.path.realpath(p) for s, p in zip(df.scene_id, df.usdz)}
        self.size = cfg["chunk_size"]
        self.tails: dict[Path, LogTail] = {}
        self.asked: set[str] = set()
        self.timed: set[str] = set()
        self.items: list[tuple[int, str, str]] = []
        self.finished = False

    def chunk_scenes(self, name: str) -> list[str]:
        """c0360 -> its scenes; a retried half c0360a / c0360b -> that half."""
        m = re.fullmatch(r"c(\d+)([ab]*)", name)
        i = int(m.group(1))
        part = self.scenes[i:i + self.size]
        for h in m.group(2):
            half = len(part) // 2
            part = part[:half] if h == "a" else part[half:]
        return part

    def queued(self, chunks: dict) -> list[str]:
        """Chunks the orchestrator has not started yet, in the order it pops them."""
        names = [f"c{i:04d}" for i in range(0, len(self.scenes), self.size)]
        names += [c + h for c, v in chunks.items() if v.get("status") == "split" for h in "ab"]
        return [c for c in names if c not in chunks
                and not (self.out_root / c / "chunk-manifest.json").exists()]

    def refresh(self) -> tuple[list[str], list[tuple[str, float]]]:
        """Rebuild the plan. Returns the scenes newly asked for and the newly
        started ones with their setup seconds."""
        chunks = json.loads(self.state_path.read_text()).get("chunks", {})
        self.finished = chunks.get("_run", {}).get("status") == "finished"
        items, asked_now, setups = [], [], []
        for c in [c for c, v in chunks.items() if v.get("status") == "running"]:
            tails = [self.tails.setdefault(p, LogTail(p))
                     for p in sorted((self.out_root / c / "txt-logs").glob("runtime_worker_*.log"))]
            for t in tails:
                t.poll()
                asked_now += [s for s in t.requested if s not in self.asked]
                self.asked |= t.requested.keys()
                setups += [(s, (t0 - t.requested[s]) % 86400) for s, t0 in t.started.items()
                           if s in t.requested and s not in self.timed]
                self.timed |= t.started.keys()
                items += [(-1, c, s) for s in t.requested if s not in t.started]
            todo = [s for s in self.chunk_scenes(c) if s not in self.asked]
            items += [(d, c, s) for d, s in enumerate(todo[: self.ahead])]
        for c in self.queued(chunks)[: self.next_chunks]:
            items += [(d + 1, c, s) for d, s in enumerate(self.chunk_scenes(c)[: self.ahead])]
        self.items = sorted(items, key=lambda x: x[0])  # stable: running chunks first per depth
        return asked_now, setups


class Fetcher:
    """One reader thread per disk, so each disk only ever streams one file."""

    def __init__(self, plan: Plan, skip: set[str]) -> None:
        self.plan, self.skip = plan, skip
        self.fetched: dict[str, float] = {}  # usdz path -> monotonic time the read finished
        self.bytes = 0

    def fresh(self, scene: str) -> bool:
        t = self.fetched.get(self.plan.usdz[scene])
        return t is not None and time.monotonic() - t < FRESH_S

    def run(self, disk: str) -> None:
        while True:
            target = next(((d, c, s) for d, c, s in self.plan.items
                           if self.plan.usdz[s].split("/")[1] == disk and not self.fresh(s)),
                          None)
            if target is None:
                time.sleep(POLL_S)
                continue
            depth, chunk, scene = target
            path = self.plan.usdz[scene]
            t0 = time.monotonic()
            try:
                n = read_through(path, self.skip)
            except (OSError, zipfile.BadZipFile) as e:
                log(f"read failed {path}: {e}")
                self.fetched[path] = time.monotonic()  # don't spin on a bad file
                continue
            dt = max(time.monotonic() - t0, 1e-3)
            self.fetched[path] = time.monotonic()
            self.bytes += n
            log(f"fetch {disk} {chunk} d{depth} {scene} {n / 1e9:.2f} GB in {dt:.0f}s "
                f"({n / 1e6 / dt:.0f} MB/s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True, help="the orchestrator's output dir")
    ap.add_argument("--split", default="train,val", help="same as orchestrate.py --split")
    ap.add_argument("--ahead", type=int, default=3, help="scenes to keep ready per running chunk")
    ap.add_argument("--next-chunks", type=int, default=2, help="queued chunks to warm up as well")
    ap.add_argument("--skip-members", default="volume.nurec",
                    help="usdz members not to fetch (comma list; empty to fetch whole files)")
    ap.add_argument("--idle-exit-s", type=float, default=1800,
                    help="exit when the job has asked for no scene this long")
    args = ap.parse_args()

    plan = Plan(args.out_root, args.split, args.ahead, args.next_chunks)
    plan.refresh()  # scenes asked for before we started are not ours to time
    fetcher = Fetcher(plan, {m for m in args.skip_members.split(",") if m})
    disks = sorted({p.split("/")[1] for p in plan.usdz.values()})
    for d in disks:
        threading.Thread(target=fetcher.run, args=(d,), daemon=True).start()
    log(f"prefetching for {args.out_root}: disks {disks}, ahead {args.ahead}, "
        f"next chunks {args.next_chunks}, skipping {sorted(fetcher.skip)}")

    ready: set[str] = set()
    setup: dict[str, list[float]] = {"ready": [], "late": []}
    last_ask = last_report = time.monotonic()
    while not plan.finished and time.monotonic() - last_ask < args.idle_exit_s:
        time.sleep(POLL_S)
        try:
            asked, started = plan.refresh()
        except (OSError, json.JSONDecodeError) as e:
            log(f"refresh failed: {e}")
            continue
        for s in asked:
            last_ask = time.monotonic()
            if fetcher.fresh(s):
                ready.add(s)
        for s, sec in started:
            kind = "ready" if s in ready else "late"
            setup[kind].append(sec)
            log(f"setup {kind:5s} {s} {sec:.0f}s")
        if time.monotonic() - last_report > 300:
            last_report = time.monotonic()
            med = {k: f"{statistics.median(v):.0f}s (n={len(v)})" if v else "-" for k, v in setup.items()}
            log(f"summary: median setup ready {med['ready']}, late {med['late']}; "
                f"fetched {fetcher.bytes / 1e9:.0f} GB")
    log("orchestrator finished" if plan.finished else "no scene asked for a while")
    return 0


if __name__ == "__main__":
    sys.exit(main())
