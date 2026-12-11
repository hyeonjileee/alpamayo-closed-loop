"""CPU checks for the B858 priority supervisor; no GPU inference."""

import fcntl

import priority_b858 as job
import pytest


def test_exact_canonical_evaluation_command():
    assert job.COMMAND[2:] == ["evaluate", "--arm", "B858", "--backbone", "w8"]
    assert job.OUTPUT == job.p.ROOT / "runs/eval/w8/B858"


def test_duplicate_launch_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job.p, "environment", dict)
    monkeypatch.setattr(
        job.subprocess, "Popen", lambda *a, **kw: pytest.fail("Duplicate spawn")
    )
    with (tmp_path / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            job.launch()


def test_serial_evaluation_collision_refused(monkeypatch):
    monkeypatch.setattr(
        job.p, "read", lambda path: {"stage": "eval_w8_B858", "status": "running"}
    )
    with pytest.raises(RuntimeError, match="refusing duplicate"):
        job.check_no_serial_collision()
    monkeypatch.setattr(
        job.p, "read", lambda path: {"stage": "C1566_capture_3", "status": "running"}
    )
    job.check_no_serial_collision()
