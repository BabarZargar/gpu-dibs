"""The live dashboard: classification, drawing, and one message edited in place."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from conftest import make_gpu
from PIL import Image

from gpu_dibs.config import Config, ConfigError, DashboardSettings, parse_config
from gpu_dibs.dashboard import (
    ACTIVE, FREE, IDLE, SLOT_S, IdleTracker, Usage, build_dashboard, dashboard_text, headline, holders, presence_text,
    render_png, span,
)
from gpu_dibs.gpu import FakeReader, GpuProcess, Snapshot
from gpu_dibs.jobs import JobStatus
from gpu_dibs.monitor import SimClock
from gpu_dibs.store import Store

ALICE = GpuProcess(1, "alice", "python", 4096)


def dash(gpus, idle=None, now=1000.0, statuses=(), alive=lambda s: True, cfg=Config(server_name="host"), usage=Usage()):
    return build_dashboard(cfg, Snapshot(tuple(gpus), now, "nvml"), idle or IdleTracker(), statuses, now, alive, usage=usage)


def job(name, state, **kw):
    return JobStatus(name=name, user="alice", state=state, gpu=kw.get("gpu"), pid=1, created_at=0.0, started_at=kw.get("started"))


def test_idle_needs_held_memory_for_the_whole_time():
    held = make_gpu(1, free_gb=4, util=0, procs=(ALICE,))
    idle = IdleTracker()
    idle.update([held], 0)
    assert dash([held], idle, now=599).tiles[0].state == ACTIVE
    assert dash([held], idle, now=600).tiles[0].state == IDLE
    idle.update([make_gpu(1, free_gb=4, util=80)], 630)  # any work resets it
    idle.update([held], 660)
    assert dash([held], idle, now=700).tiles[0].state == ACTIVE
    empty = make_gpu(1, free_gb=23.9, util=0)
    idle.update([empty], 0)
    assert idle.idle_seconds(1, 9999) is None and dash([empty], idle).tiles[0].state == FREE


def test_unknown_utilisation_is_never_called_idle_or_free():
    gpu = make_gpu(1, free_gb=22, util=None)
    idle = IdleTracker()
    idle.update([gpu], 0)
    assert dash([gpu], idle, now=9999).tiles[0].state == ACTIVE


def test_holders_merge_containers_and_skip_tiny_ones():
    procs = (ALICE, GpuProcess(2, "bob", "python", 8192), GpuProcess(3, "alice", "python", 1024),
             GpuProcess(4, "unknown (container)", "?", None), GpuProcess(5, "root/container", "?", None),
             GpuProcess(6, "gdm", "Xorg", 4))
    who = holders(make_gpu(free_gb=8, procs=procs))  # 16 GB used, 13 of them explained
    assert [u for u, _ in who] == ["bob", "alice", "container"]
    assert [round(gb) for _, gb in who] == [8, 5, 3]
    assert holders(make_gpu(free_gb=23.9, procs=(procs[-1],))) == ()


def test_people_get_different_colours_before_any_history():
    gpus = [make_gpu(0, free_gb=4, procs=(ALICE,)), make_gpu(1, free_gb=4, procs=(GpuProcess(2, "bob", "p", 4096),))]
    assert dash(gpus).usage.colours == {"alice": 0, "bob": 1}
    assert dash(gpus, usage=Usage(colours={"bob": 0})).usage.colours == {"bob": 0, "alice": 1}


def test_headline_and_span():
    free, part, full = make_gpu(0, free_gb=22), make_gpu(1, free_gb=12.9, util=90), make_gpu(1, free_gb=0.4, util=90)
    assert headline(dash([free, make_gpu(1, free_gb=22)])) == "Both GPUs are free"
    assert headline(dash([free, part])) == "GPU 0 is free"
    assert headline(dash([full, part])) == "12 GB free on GPU 1"
    assert headline(dash([full])) == "The GPU is full"
    assert [span(x) for x in (0, 3599, 5400, 3 * 86400)] == ["0 min", "59 min", "1 h", "3 days"]


def test_usage_history_shares_hours_and_marks_gaps():
    store = Store(":memory:")
    t0 = 1000 * SLOT_S
    both = make_gpu(1, free_gb=12, util=90, procs=(GpuProcess(1, "alice", "p", 9 * 1024), GpuProcess(2, "bob", "p", 3 * 1024)))
    empty = make_gpu(1, free_gb=24)
    for i in range(60):  # one full slot shared 3:1
        store.record_usage([both], t0 + i * 30, 30)
    for i in range(40):  # next slot: free for 20 of 30 minutes, then shared again
        store.record_usage([empty], t0 + SLOT_S + i * 30, 30)
    for i in range(40, 60):
        store.record_usage([both], t0 + SLOT_S + i * 30, 30)
    now = t0 + 2 * SLOT_S - 30
    use = store.load_usage(now)
    assert list(use.day[1][-3:]) == [None, "alice", ""] and len(use.day[1]) == 48
    assert {u: round(h, 3) for u, h in use.hours} == {"alice": 0.5, "bob": 0.167}
    assert use.since == {(1, "alice"): t0 + SLOT_S + 1200, (1, "bob"): t0 + SLOT_S + 1200}
    assert use.colours == {"alice": 0, "bob": 1}
    assert dash([both], now=now, usage=use).tiles[0].held_s == 570
    store.record_usage([both], now + 3600, 0)  # bot was down for an hour: "held since" starts again
    assert store.load_usage(now + 3600).since[(1, "alice")] == now + 3600
    store.record_usage([empty], now + 9 * 86400, 0)  # old slots are dropped, colours stay
    late = store.load_usage(now + 9 * 86400)
    assert late.hours == [] and late.day == {} and late.colours["bob"] == 1


def test_jobs_show_everyones_scripts_and_the_waiting_queue():
    procs = (GpuProcess(1, "bob", "train.py", 9000, 400.0), GpuProcess(2, "bob", "train.py", 100, 100.0),  # one job
             GpuProcess(3, "carol", "eval.py", 2000), GpuProcess(4, "gdm", "Xorg", 4),
             GpuProcess(5, "root/container", "python", 3000))
    queue = [job("run", "running", gpu=1, started=10.0), job("wait", "waiting"), job("dead", "waiting"), job("old", "finished")]
    d = dash([make_gpu(1, free_gb=8, util=90, procs=procs)], statuses=queue, alive=lambda s: s.name != "dead")
    assert d.jobs == (("wait", "alice", "waiting 16 min"), ("train.py", "bob", "GPU 1, 15 min"), ("eval.py", "carol", "GPU 1"))
    assert (d.jobs_waiting, d.jobs_running) == (1, 2)
    assert d.tiles[0].held_s == 900  # from the process itself, not only from when recording began


def test_text_and_presence():
    d = dash([make_gpu(0, free_gb=22), make_gpu(1, free_gb=1.3, util=100)])
    assert "<t:1000:R>" in dashboard_text(d) and "🟢 **GPU 0 (A10)** 22.0 GB free" in dashboard_text(d)
    assert presence_text(d) == "GPU0 free | GPU1 1G free"
    many = dash([make_gpu(i) for i in range(64)])
    assert len(presence_text(many)) <= 128 and len(dashboard_text(many)) <= 2000


@pytest.mark.parametrize("hours", [True, False])
@pytest.mark.parametrize("count", [0, 1, 2, 5, 40])
def test_picture_draws_for_any_gpu_count(hours, count):
    procs = tuple(GpuProcess(i, f"üser-with-a-very-long-name-{i}", "python", 100) for i in range(6))
    gpus = [make_gpu(i, free_gb=3, util=None if i else 0, procs=procs) for i in range(count)]
    idle = IdleTracker()
    idle.update(gpus, 0)
    png = render_png(dash(gpus, idle, now=9999, statuses=[job(f"j{i}", "waiting") for i in range(9)],
                          cfg=Config(server_name="host", dashboard=DashboardSettings(show_hours=hours))))
    assert Image.open(io.BytesIO(png)).width == 1140 and len(png) < 500_000


def test_config():
    base = {"discord": {"enabled": False}}
    assert parse_config(base, {}).dashboard.channel_id is None
    assert parse_config({**base, "dashboard": {"channel_id": 6, "disks": ["/data"]}}, {}).dashboard.channel_id == 6
    for bad in ({"show_hours": "no"}, {"disks": ["data"]}, {"update_seconds": 1}):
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
            bot._set_latest(Snapshot((make_gpu(0),), 940.0, "nvml"))
            bot._set_latest(Snapshot((make_gpu(0),), 1000.0, "nvml"))
            assert store.load_usage(1000.0).day[0][-1] == ""  # recorded, and free
            await bot.update_dashboard(Snapshot((make_gpu(0),), 1000.0, "nvml"))
            if restart:
                deleted.add(101)
                await bot.update_dashboard(Snapshot((make_gpu(0),), 1060.0, "nvml"))
            await bot.close()

    asyncio.run(scenario())
    assert calls == [("send", 101), ("edit", 101), ("send", 102)]


def test_picture_lists_eight_people_then_counts_the_rest(monkeypatch):
    from gpu_dibs import dashboard

    drawn = []
    real = dashboard._Canvas.text
    monkeypatch.setattr(dashboard._Canvas, "text", lambda c, x, y, t, *a, **k: (drawn.append(t), real(c, x, y, t, *a, **k)))
    people = [f"user{i}" for i in range(10)]
    procs = (GpuProcess(1, "a_long_username", "finetune.py", 9000, 0.0),)
    usage = Usage(hours=[(u, 50.0 - i) for i, u in enumerate(people)])
    render_png(dash([make_gpu(0, free_gb=8, procs=procs)], now=1500.0, usage=usage))
    assert [t for t in drawn if t in people] == people[:8]
    assert "2 more" in drawn
    assert len(set(dashboard.PEOPLE)) >= dashboard.MAX_PEOPLE  # nobody listed shares a colour by default
    assert ", GPU 0, 25 min" in drawn  # kept whole, separate from the name that may be shortened
