"""The live dashboard: classification, drawing, and one message edited in place."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from conftest import make_gpu
from PIL import Image

from gpu_dibs.config import Config, ConfigError, parse_config
from gpu_dibs.dashboard import (
    ACTIVE, FREE, IDLE, PARTIAL, IdleTracker, build_dashboard, dashboard_text, presence_text, render_png, users_of,
)
from gpu_dibs.gpu import FakeReader, GpuProcess, Snapshot
from gpu_dibs.jobs import JobStatus
from gpu_dibs.monitor import SimClock
from gpu_dibs.store import Store

ALICE = GpuProcess(1, "alice", "python", 4096)


def dash(gpus, idle=None, now=1000.0, statuses=(), alive=lambda s: True, cfg=Config(server_name="host")):
    return build_dashboard(cfg, Snapshot(tuple(gpus), now, "nvml"), idle or IdleTracker(), statuses, now, alive)


def job(name, state, **kw):
    return JobStatus(name=name, user="alice", state=state, gpu=kw.get("gpu"), pid=1, created_at=0.0, started_at=kw.get("started"))


def test_idle_needs_held_memory_for_the_whole_time():
    held = make_gpu(1, free_gb=4, util=0, procs=(ALICE,))
    idle = IdleTracker()
    idle.update([held], 0)
    assert dash([held], idle, now=599).tiles[0].state == PARTIAL
    assert dash([held], idle, now=600).tiles[0].state == IDLE
    idle.update([make_gpu(1, free_gb=4, util=80)], 630)  # any work resets it
    idle.update([held], 660)
    assert dash([held], idle, now=700).tiles[0].state == PARTIAL
    empty = make_gpu(1, free_gb=23.9, util=0)
    idle.update([empty], 0)
    assert idle.idle_seconds(1, 9999) is None and dash([empty], idle).tiles[0].state == FREE


def test_unknown_utilisation_is_never_called_idle_or_free():
    gpu = make_gpu(1, free_gb=22, util=None)
    idle = IdleTracker()
    idle.update([gpu], 0)
    assert dash([gpu], idle, now=9999).tiles[0].state == ACTIVE


def test_users_are_summed_and_sorted():
    procs = (ALICE, GpuProcess(2, "bob", "python", 8192), GpuProcess(3, "alice", "python", 1024),
             GpuProcess(4, "unknown (container)", "?", None))
    assert users_of(make_gpu(procs=procs)) == (("bob", 8.0), ("alice", 5.0), ("unknown (container)", None))


def test_jobs_list_waiting_first_and_drops_dead_ones():
    jobs = [job("run", "running", gpu=1, started=10.0), job("wait", "waiting"), job("dead", "waiting"), job("old", "finished")]
    d = dash([make_gpu()], statuses=jobs, alive=lambda s: s.name != "dead")
    assert [r[0] for r in d.jobs] == ["wait", "run"]
    assert (d.jobs_waiting, d.jobs_running) == (1, 1)


def test_text_and_presence():
    d = dash([make_gpu(0, free_gb=22), make_gpu(1, free_gb=1.3, util=100)])
    assert "<t:1000:R>" in dashboard_text(d) and "🟢 **GPU 0 (A10)** 22.0 GB free" in dashboard_text(d)
    assert presence_text(d) == "GPU0 free | GPU1 1G free"
    many = dash([make_gpu(i) for i in range(64)])
    assert len(presence_text(many)) <= 128 and len(dashboard_text(many)) <= 2000


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("count", [0, 1, 2, 5, 10])
def test_picture_draws_for_any_gpu_count(theme, count):
    procs = tuple(GpuProcess(i, f"üser-with-a-very-long-name-{i}", "python", 100) for i in range(6))
    gpus = [make_gpu(i, free_gb=3, util=None if i else 0, procs=procs) for i in range(count)]
    idle = IdleTracker()
    idle.update(gpus, 0)
    png = render_png(dash(gpus, idle, now=9999, statuses=[job(f"j{i}", "waiting") for i in range(9)]), theme)
    assert Image.open(io.BytesIO(png)).width == 1520 and len(png) < 500_000


def test_config():
    base = {"discord": {"enabled": False}}
    assert parse_config(base, {}).dashboard.channel_id is None
    assert parse_config({**base, "dashboard": {"channel_id": 6, "disks": ["/data"]}}, {}).dashboard.channel_id == 6
    for bad in ({"theme": "pink"}, {"disks": ["data"]}, {"update_seconds": 1}):
        with pytest.raises(ConfigError, match="dashboard"):
            parse_config({**base, "dashboard": bad}, {})


def test_bot_edits_one_message_and_reposts_if_deleted(tmp_path):
    import discord

    from gpu_dibs.bot import GpuDibsBot

    cfg = parse_config(
        {
            "discord": {"guild_id": 1, "alerts_channel_id": 2, "commands_channel_ids": [3], "watchers_role_id": 5},
            "dashboard": {"channel_id": 6},
            "jobs": {"status_dir": str(tmp_path)},
        },
        {"GPU_DIBS_DISCORD_TOKEN": "token"},
    )
    calls: list[tuple[str, int]] = []
    deleted: set[int] = set()

    class Channel:
        next_id = 100

        async def send(self, text, *, file, silent):
            assert silent and file.filename == "gpu-dashboard.png"
            self.next_id += 1
            calls.append(("send", self.next_id))
            return SimpleNamespace(id=self.next_id)

        def get_partial_message(self, mid):
            async def edit(*, content, attachments):
                if mid in deleted:
                    raise discord.NotFound(SimpleNamespace(status=404, reason="gone"), "Unknown Message")
                assert len(attachments) == 1
                calls.append(("edit", mid))

            return SimpleNamespace(edit=edit)

    async def scenario():
        reader = FakeReader({"gpus": [{"index": 0, "name": "L4", "total_gb": 24}], "steps": [{"state": {}}]})
        store = Store(":memory:")
        channel = Channel()
        for restart in range(2):  # the message ID survives a restart
            bot = GpuDibsBot(cfg, store, reader, SimClock(0), 30)
            bot.get_channel = lambda cid: channel if cid == 6 else None

            async def presence(**kw):
                assert kw["activity"].name == "GPU0 free"

            bot.change_presence = presence
            await bot.update_dashboard(Snapshot((make_gpu(0),), 1000.0, "nvml"))
            if restart:
                deleted.add(101)
                await bot.update_dashboard(Snapshot((make_gpu(0),), 1060.0, "nvml"))
            await bot.close()

    asyncio.run(scenario())
    assert calls == [("send", 101), ("edit", 101), ("send", 102)]
