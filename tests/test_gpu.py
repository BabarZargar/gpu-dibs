"""nvidia-smi parsing, /proc user resolution and the fake reader."""

from __future__ import annotations

import os
import pytest

from gpu_dibs.gpu import (
    ROOT_OR_CONTAINER,
    UNKNOWN_CONTAINER,
    FakeReader,
    GpuReadError,
    ProcResolver,
    script_name,
    parse_apps_csv,
    parse_gpu_csv,
    short_gpu_name,
)

SMI = """0, NVIDIA L4, 23034, 15000, 8034, 100, 71, GPU-aaa
1, NVIDIA A10, 23028, 600, 22428, [N/A], 40, GPU-bbb
"""


def test_parse_gpu_csv_handles_na():
    rows = parse_gpu_csv(SMI)
    assert [r["index"] for r in rows] == [0, 1]
    assert rows[0]["free"] == 8034 and rows[0]["util"] == 100
    assert rows[1]["util"] is None


def test_parse_gpu_csv_rejects_garbage():
    with pytest.raises(GpuReadError):
        parse_gpu_csv("0, NVIDIA L4, [N/A], [N/A], [N/A], 0, 30, GPU-a\n")
    with pytest.raises(GpuReadError):
        parse_gpu_csv("only, three, fields\n")


def test_parse_apps_csv():
    assert parse_apps_csv("GPU-aaa, 4101, 14950\nGPU-bbb, 77, [N/A]\nbad line\n") == [
        ("GPU-aaa", 4101, 14950.0),
        ("GPU-bbb", 77, None),
    ]


class FakePw:
    def __init__(self, name: str) -> None:
        self.pw_name = name


def make_proc(root, pid: int, uid: int, name: str = "python") -> None:
    d = root / str(pid)
    d.mkdir()
    (d / "status").write_text(f"Name:\t{name}\nState:\tR\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")


def test_proc_resolver_labels(tmp_path):
    users = {1001: "alice"}

    def getpwuid(uid):
        if uid not in users:
            raise KeyError(uid)
        return FakePw(users[uid])

    make_proc(tmp_path, 10, 1001)
    make_proc(tmp_path, 11, 0, "python3")
    make_proc(tmp_path, 12, 4242)
    r = ProcResolver(tmp_path, getpwuid)
    assert r.resolve(10) == ("alice", "python")
    assert r.resolve(11) == (ROOT_OR_CONTAINER, "python3")
    assert r.resolve(12) == ("uid 4242", "python")
    assert r.resolve(99) == (UNKNOWN_CONTAINER, "?")


@pytest.mark.parametrize(
    "argv, name",
    [
        (["python", "scripts/finetune.py", "--token", "s3cret"], "finetune.py"),
        (["/home/a/env/bin/python3.12", "-u", "-W", "ignore", "-Xdev", "/data/a/private/eval.py"], "eval.py"),
        (["python", "-m", "torch.distributed.run", "x.py"], "torch.distributed.run"),
        (["python", "-um", "pkg.train"], "pkg.train"),
        (["python", "-m", "ipykernel_launcher", "-f", "/run/k.json"], "jupyter notebook"),
        (["python", "-c", "password = 'x'"], None),
        (["python", "-uc", "secret"], None),
        (["python", "-"], None),
        (["python"], None),
        (["VLLM::EngineCore"], None),
        (["ollama", "serve", "--key=s3cret"], None),
        ([""], None),
        (["python", "a`b*c.py"], "a?b?c.py"),
    ],
)
def test_script_name_never_leaks_arguments(argv, name):
    assert script_name(argv) == name


def test_resolver_reads_script_and_start_time(tmp_path):
    make_proc(tmp_path, 10, 1001)
    make_proc(tmp_path, 11, 0)
    for pid in (10, 11):
        (tmp_path / str(pid) / "cmdline").write_bytes(b"python\0/data/a/train.py\0--key\0s3cret\0")
    hz = os.sysconf("SC_CLK_TCK")
    (tmp_path / "10" / "stat").write_text("10 (my (odd) name) S " + "0 " * 18 + f"{50 * hz} 0 0")
    (tmp_path / "stat").write_text("cpu 1 2\nbtime 1000\n")
    names = lambda uid: FakePw("alice")  # noqa: E731
    r = ProcResolver(tmp_path, names)
    assert r.resolve(10) == ("alice", "train.py")
    assert r.resolve(11) == (ROOT_OR_CONTAINER, "python")  # never looked at for root/containers
    assert r.started_at(10) == 1050
    assert r.started_at(11) is None and r.started_at(99) is None
    assert ProcResolver(tmp_path, names, scripts=False).resolve(10) == ("alice", "python")


def test_short_name():
    assert short_gpu_name("NVIDIA A10") == "A10"
    assert short_gpu_name("Tesla V100-SXM2-32GB") == "V100-SXM2-32GB"


def test_fake_reader_sequence_and_hold():
    data = {
        "gpus": [{"index": 0, "name": "NVIDIA L4", "total_gb": 24}],
        "steps": [
            {"repeat": 2, "state": {"0": {"used_gb": 20, "util": 90}}},
            {"repeat": 1, "error": "boom"},
            {"repeat": 1, "state": {}},
        ],
    }
    r = FakeReader(data)
    assert r.total_polls == 4
    assert r.read()[0].free_gb == pytest.approx(4)
    r.read()
    with pytest.raises(GpuReadError):
        r.read()
    idle = r.read()[0]
    assert idle.util_pct == 0 and idle.free_gb > 23
    assert r.read() == (idle,)  # holds the last state


@pytest.mark.parametrize(
    "data",
    [
        {"gpus": [], "steps": []},
        {"gpus": [{"index": 0, "name": "x", "total_gb": 8}], "steps": [{"state": {"3": {}}}]},
        {"gpus": [{"index": 0, "name": "x", "total_gb": 8}], "steps": [{"state": {"0": {"used_gb": 9}}}]},
        {"steps": []},
    ],
)
def test_fake_reader_validation(data):
    with pytest.raises(ValueError):
        FakeReader(data)
