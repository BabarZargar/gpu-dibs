"""Log-path validation, log tails and status files."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gpu_dibs.jobs import (
    MAX_STATUS_BYTES,
    JobStatus,
    LogPathError,
    clean_log_line,
    crash_tail,
    read_log_tail,
    read_status,
    safe_log_path,
    scan_status_dir,
    status_path,
    tail_lines,
    write_status,
)

ME = os.getuid()


def own(user: str) -> int:
    return ME


# --------------------------------------------------------------- path safety


@pytest.mark.parametrize(
    "name",
    ["../etc/passwd", "..", ".hidden", "a/b", "/etc/passwd", "", "x" * 65, "bad\x00name", "a b", "~root", "-n"],
)
def test_safe_log_path_rejects_bad_names(tmp_path, name):
    with pytest.raises(LogPathError):
        safe_log_path(tmp_path, name)


def test_safe_log_path_accepts_normal_names(tmp_path):
    assert safe_log_path(tmp_path, "bert_base-v2.1") == (tmp_path / "bert_base-v2.1.log").resolve()


def test_safe_log_path_rejects_symlink_escape(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (logs / "evil.log").symlink_to(secret)
    with pytest.raises(LogPathError):
        safe_log_path(logs, "evil")
    assert read_log_tail(logs, "evil", 5).error.startswith("invalid log path")


def test_safe_log_path_requires_absolute_dir():
    with pytest.raises(LogPathError):
        safe_log_path(Path("relative/dir"), "job")


# ------------------------------------------------------------------- tails


def test_tail_cleans_progress_bars_and_colours(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("start\n\x1b[32mgreen\x1b[0m\nepoch 1:  10%\repoch 1:  50%\repoch 1: 100%\n\nboom\n")
    assert tail_lines(log, 10) == ["start", "green", "epoch 1: 100%", "boom"]
    assert tail_lines(log, 2) == ["epoch 1: 100%", "boom"]


def test_tail_of_large_file_reads_only_the_end(tmp_path):
    log = tmp_path / "big.log"
    log.write_text("".join(f"line {i}\n" for i in range(100_000)))
    assert tail_lines(log, 3) == ["line 99997", "line 99998", "line 99999"]


def test_read_log_tail_messages(tmp_path):
    assert read_log_tail(tmp_path, "missing", 5).error == "no log file found"
    log = tmp_path / "locked.log"
    log.write_text("secret\n")
    log.chmod(0)
    try:
        if os.geteuid() != 0:
            assert read_log_tail(tmp_path, "locked", 5).error == "log not readable by the bot"
    finally:
        log.chmod(0o600)


def test_crash_tail_drops_gpu_run_bookkeeping_lines():
    lines = [
        "[2026-12-05 14:26] GPU 1 is free -> running (env x), log: /data/alice/secret/path.log",
        "command: python train.py --token abc",
        "epoch 1",
        "RuntimeError: CUDA out of memory",
        "[2026-12-05 14:27] finished with exit code 1",
    ]
    assert crash_tail(lines, 10) == ["epoch 1", "RuntimeError: CUDA out of memory"]
    assert crash_tail(lines, 1) == ["RuntimeError: CUDA out of memory"]


def test_clean_log_line():
    assert clean_log_line("a\rb\r") == "b"
    assert clean_log_line("\x1b[1;31mERR\x1b[0m") == "ERR"


# ------------------------------------------------------------- status files


def status(**kw) -> JobStatus:
    base = dict(name="train", user="alice", state="running", gpu=1, pid=123, created_at=1000.0, started_at=1010.0)
    base.update(kw)
    return JobStatus(**base)


def test_status_roundtrip(tmp_path):
    st = status()
    path = write_status(tmp_path, st)
    assert path == status_path(tmp_path, "alice", "train")
    assert read_status(path, own) == st
    assert json.loads(path.read_text())["v"] == 1
    assert "command" not in path.read_text()


def test_status_write_skipped_if_dir_missing(tmp_path):
    assert write_status(tmp_path / "nope", status()) is None


def test_forged_status_is_rejected(tmp_path):
    path = write_status(tmp_path, status(user="bob"))
    assert read_status(path, lambda user: ME + 1) is None  # file owner != bob


def test_oversized_and_invalid_status_rejected(tmp_path):
    big = tmp_path / "x__big.json"
    big.write_text("{" + " " * MAX_STATUS_BYTES + "}")
    bad = tmp_path / "x__bad.json"
    bad.write_text('{"v": 1, "name": "../x", "user": "alice", "state": "running", "created_at": 1}')
    junk = tmp_path / "x__junk.json"
    junk.write_text("not json")
    link = tmp_path / "x__link.json"
    link.symlink_to(write_status(tmp_path, status()))
    for p in (big, bad, junk, link):
        assert read_status(p, own) is None
    assert [s.name for s in scan_status_dir(tmp_path, own)] == ["train"]


def test_event_kinds_and_keys():
    assert status(state="waiting").event_kind is None
    assert status(state="running").event_kind == "job_started"
    assert status(state="finished", exit_code=0).event_kind == "job_finished"
    assert status(state="crashed", exit_code=1).event_kind == "job_crashed"
    assert status(state="running").event_key != status(state="crashed").event_key
