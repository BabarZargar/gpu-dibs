"""Shared test helpers."""

from __future__ import annotations

import pytest

from gpu_dibs.config import Config, FreeRules
from gpu_dibs.gpu import GpuProcess, GpuState


def make_gpu(
    index: int = 1,
    free_gb: float = 20.0,
    util: float | None = 0.0,
    total_gb: float = 24.0,
    procs: tuple[GpuProcess, ...] = (),
) -> GpuState:
    return GpuState(
        index=index,
        name="NVIDIA A10",
        mem_total_mb=total_gb * 1024,
        mem_used_mb=(total_gb - free_gb) * 1024,
        mem_free_mb=free_gb * 1024,
        util_pct=util,
        temp_c=40.0,
        processes=procs,
    )


FREE = dict(free_gb=22.0, util=0.0)
BUSY = dict(free_gb=1.0, util=99.0)


@pytest.fixture
def rules() -> FreeRules:
    return FreeRules()  # 16 GB, 10 %, 3 min stable, 1 min busy, 15 min cooldown


@pytest.fixture
def cfg() -> Config:
    return Config(server_name="test-host")
