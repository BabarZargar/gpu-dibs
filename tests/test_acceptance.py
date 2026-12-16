"""End-to-end checks of the acceptance criteria that can run without a GPU or Discord."""

from __future__ import annotations

import asyncio
import io
import json
import os
import pwd
from pathlib import Path

from gpu_dibs.cli import example_fake_script, main, simulate
from gpu_dibs.config import Config, DiscordSettings, UserLink
from gpu_dibs.gpu import FakeReader, GpuReadError
from gpu_dibs.jobs import read_status, status_path
from gpu_dibs.monitor import Engine, JobRelay, SimClock, run_monitor
from gpu_dibs.store import Store

ROOT = Path(__file__).resolve().parents[1]
ME = pwd.getpwuid(os.getuid()).pw_name


def test_fake_busy_free_busy_posts_exactly_one_free_and_one_busy():
    out = io.StringIO()
    counts = simulate(FakeReader.from_file(example_fake_script()), Config(), ["16", "6"], out)
    assert counts["gpu_free"] == 1
    assert counts["gpu_busy"] == 1
    assert counts["warning"] == 1  # the scripted NVML failure warns once, not every poll
    assert counts["notify"] == 2  # /notify 16 (GPU 1) and /notify 6 (partly-used GPU 0), once each
    assert "pending notify=0" in out.getvalue()


def test_notify_survives_restart_and_fires_once(tmp_path):
    db = tmp_path / "state.db"
    cfg = Config(server_name="t")
    store = Store(db)
    store.add_notify(discord_id=42, channel_id=7, gb=16, gpu=None, max_util=None, dm=False, now=0, ttl_s=86400)
    store.close()  # "bot restart"

    store = Store(db)
    engine = Engine(cfg, store)
    reader = FakeReader.from_file(example_fake_script())
    pings = []
    for i in range(reader.total_polls):
        try:
            gpus = reader.read()
        except GpuReadError:
            continue  # the script's simulated driver failure
        pings += engine.step(gpus, i * 30.0).notify_hits
    assert [(r.discord_id, g.index) for r, g in pings] == [(42, 1)]
    assert store.list_notify() == []


def test_async_loop_delivers_with_sim_clock():
    store = Store(":memory:")
    alerts, pings = [], []

    async def deliver(alert):
        alerts.append(alert.kind)

    async def notify(req, gpu):
        pings.append(req.id)

    reader = FakeReader.from_file(example_fake_script())
    asyncio.run(
        run_monitor(
            engine=Engine(Config(), store),
            reader=reader,
            relay=None,
            deliver=deliver,
            notify=notify,
            clock=SimClock(real_interval=0, start=0),
            interval_s=30,
            max_polls=reader.total_polls,
        )
    )
    assert alerts.count("gpu_free") == 1 and alerts.count("gpu_busy") == 1
    assert alerts.count("warning") == 2  # "can't read" once + "recovered" once


def _hook_config(tmp_path: Path, logs: Path) -> Path:
    status = tmp_path / "status"
    status.mkdir()
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
[discord]
enabled = false
[jobs]
status_dir = "{status}"
[storage]
state_dir = "{tmp_path / 'state'}"
[[users]]
discord_id = 42
linux_user = "{ME}"
log_dir = "{logs}"
"""
    )
    return cfg


def test_job_hook_and_bot_relay(tmp_path):
    """gpu_run.sh -> `gpu-dibs job` writes status; with no webhook the bot relays each event once."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "demo.log").write_text("epoch 1\nTraceback (most recent call last):\nRuntimeError: CUDA out of memory\n")
    cfg_path = _hook_config(tmp_path, logs)
    common = ["-c", str(cfg_path), "job"]
    assert main([*common, "waiting", "--name", "demo", "--pid", "999"]) == 0
    assert main([*common, "started", "--name", "demo", "--pid", "999", "--gpu", "1"]) == 0

    from gpu_dibs.config import load_config

    cfg = load_config(cfg_path, require_discord=False)
    store = Store(cfg.db_path)
    relay = JobRelay(cfg, store)
    import time

    now = time.time()
    started = relay.scan(now, {1: "GPU 1 (A10)"})
    assert [a.kind for a in started] == ["job_started"]
    assert started[0].mention_user_id == 42
    assert relay.scan(now, {}) == []  # deduplicated

    assert main([*common, "finished", "--name", "demo", "--pid", "999", "--exit-code", "1"]) == 0
    st = read_status(status_path(cfg.jobs.status_dir, ME, "demo"))
    assert st is not None and st.state == "crashed" and st.started_at is not None
    assert set(json.loads(status_path(cfg.jobs.status_dir, ME, "demo").read_text())) == {
        "v", "name", "user", "state", "gpu", "pid", "created_at", "started_at", "ended_at", "exit_code", "alerted",
    }
    (crash,) = relay.scan(time.time(), {})
    assert crash.kind == "job_crashed"
    assert "CUDA out of memory" in crash.code

    store.set_job_alerts(42, False, now)
    assert main([*common, "started", "--name", "demo2", "--pid", "1000"]) == 0
    assert relay.scan(time.time(), {}) == []  # opted out


def test_job_hook_never_fails_without_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_DIBS_STATUS_DIR", str(tmp_path / "missing"))
    assert main(["-c", str(tmp_path / "none.toml"), "job", "started", "--name", "x", "--gpu", "0"]) == 0
    assert main(["-c", str(tmp_path / "none.toml"), "job", "started", "--name", "../bad"]) == 0


def test_example_configs_match_packaged_templates():
    pkg = ROOT / "src" / "gpu_dibs" / "templates"
    assert (ROOT / "config.example.toml").read_text() == (pkg / "config.example.toml").read_text()
    assert (ROOT / ".env.example").read_text() == (pkg / "env.example").read_text()


def test_example_config_parses():
    from gpu_dibs.config import parse_config

    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib

    data = tomllib.loads((ROOT / "config.example.toml").read_text())
    cfg = parse_config(data, {"GPU_DIBS_DISCORD_TOKEN": "x"})
    assert cfg.discord.enabled and cfg.discord.watchers_role_id
    assert [u.linux_user for u in cfg.users] == ["alice", "bob"]
    assert cfg.warnings == ()
    assert isinstance(cfg.discord, DiscordSettings) and isinstance(cfg.users[0], UserLink)


def test_fake_mode_uses_separate_state_file(tmp_path, monkeypatch):
    """`run --fake` must not share the real state.db (pending /notify, announce state)."""
    import gpu_dibs.cli as cli

    opened = []

    class FakeStore(Store):
        def __init__(self, path, **kw):
            opened.append(Path(path).name)
            super().__init__(":memory:")

    async def fake_headless(*args, **kw):
        return 0

    monkeypatch.setattr(cli, "Store", FakeStore)
    monkeypatch.setattr(cli, "_run_headless", fake_headless)
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[discord]\nenabled = false\n[storage]\nstate_dir = "{tmp_path}"\n[jobs]\nstatus_dir = "{tmp_path}/s"\n')
    (tmp_path / "state-fake.db").write_text("stale state from a previous fake run")
    assert main(["-c", str(cfg), "run", "--fake", str(example_fake_script())]) == 0
    assert not (tmp_path / "state-fake.db").exists()  # reset before opening
    assert opened[0] == "state-fake.db"


def test_voice_warnings_are_hidden(caplog):
    import logging

    from gpu_dibs.cli import setup_logging

    setup_logging("INFO", None)
    logging.getLogger().addHandler(caplog.handler)
    logging.getLogger("discord.client").warning("PyNaCl is not installed, voice will NOT be supported")
    logging.getLogger("discord.client").warning("a real problem")
    assert [r.getMessage() for r in caplog.records if r.name == "discord.client"] == ["a real problem"]
