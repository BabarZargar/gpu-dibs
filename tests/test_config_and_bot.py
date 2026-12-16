"""Config validation and the Discord command surface (built offline, no network)."""

from __future__ import annotations

import asyncio

import pytest

from gpu_dibs.config import ConfigError, load_env_file, parse_config

BASE = {
    "discord": {
        "guild_id": 1,
        "alerts_channel_id": 2,
        "commands_channel_ids": [3],
        "watchers_role_id": 5,
    }
}
ENV = {"GPU_DIBS_DISCORD_TOKEN": "token"}


def test_missing_token_is_a_clear_error():
    with pytest.raises(ConfigError, match="GPU_DIBS_DISCORD_TOKEN"):
        parse_config(BASE, {})


def test_headless_needs_no_discord_ids():
    cfg = parse_config({"discord": {"enabled": False}}, {})
    assert not cfg.discord.enabled


@pytest.mark.parametrize(
    "patch, match",
    [
        ({"free": {"free_util_max": 150}}, "free_util_max"),
        ({"server": {"gpu_backend": "cuda"}}, "gpu_backend"),
        ({"users": [{"discord_id": 9, "linux_user": "Bad User"}]}, "Linux username"),
        ({"users": [{"discord_id": 9, "linux_user": "a", "log_dir": "rel"}]}, "absolute"),
        ({"slack": {"enabled": True}}, "GPU_DIBS_SLACK_WEBHOOK"),
        ({"ntfy": {"events": ["gpu_free", "nope"]}}, "unknown events"),
        ({"jobs": {"log_dir_template": "{oops}/x"}}, "log_dir_template"),
    ],
)
def test_invalid_settings(patch, match):
    with pytest.raises(ConfigError, match=match):
        parse_config({**BASE, **patch}, ENV)


def test_typos_become_warnings():
    cfg = parse_config({**BASE, "free": {"free_gb_treshold": 10}, "extra": {}}, ENV)
    assert any("free_gb_treshold" in w for w in cfg.warnings)
    assert any("[extra]" in w for w in cfg.warnings)


def test_secrets_not_in_repr():
    cfg = parse_config(BASE, {**ENV, "GPU_DIBS_DISCORD_JOBS_WEBHOOK": "https://discord.com/api/webhooks/1/SECRET"})
    assert "SECRET" not in repr(cfg) and "token" not in repr(cfg.discord)


def test_env_file_loading(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# c\nA=1\nexport B='two'\nC=\"3\"\nA=ignored\n")
    env_file.chmod(0o644)
    environ = {"C": "keep"}
    warnings = load_env_file(env_file, environ)
    assert environ == {"A": "1", "B": "two", "C": "keep"}
    assert warnings and "chmod 600" in warnings[0]


def test_log_dir_template_and_override():
    cfg = parse_config(
        {
            **BASE,
            "jobs": {"log_dir_template": "/data/{user}/jobs"},
            "users": [
                {"discord_id": 10, "linux_user": "alice"},
                {"discord_id": 11, "linux_user": "bob", "log_dir": "/srv/bob/logs"},
            ],
        },
        ENV,
    )
    assert str(cfg.log_dir_for(cfg.users[0])) == "/data/alice/jobs"
    assert str(cfg.log_dir_for(cfg.users[1])) == "/srv/bob/logs"
    assert cfg.user_by_discord(11).linux_user == "bob"


def test_bot_registers_expected_guild_commands():
    import discord

    from gpu_dibs.bot import GpuDibsBot, parse_gpu_choice
    from gpu_dibs.gpu import FakeReader
    from gpu_dibs.monitor import SimClock
    from gpu_dibs.store import Store

    cfg = parse_config(BASE, ENV)
    reader = FakeReader({"gpus": [{"index": 0, "name": "L4", "total_gb": 24}], "steps": [{"state": {}}]})

    async def build():
        bot = GpuDibsBot(cfg, Store(":memory:"), reader, SimClock(0), 30)
        names = sorted(c.name for c in bot.tree.get_commands(guild=discord.Object(id=1)))
        global_names = [c.name for c in bot.tree.get_commands()]
        intents = bot.intents
        await bot.close()
        return names, global_names, intents

    names, global_names, intents = asyncio.run(build())
    assert names == ["cancel", "help", "jobalerts", "jobs", "mine", "notify", "status", "unwatch", "watch"]
    assert global_names == []  # guild-only: nothing usable in DMs or other servers
    assert intents.guilds and not (intents.members or intents.presences or intents.message_content)
    assert parse_gpu_choice("any", None) == (None, None)
    assert parse_gpu_choice("1", None) == (1, None)
    assert parse_gpu_choice("x; rm -rf /", None)[1] is not None


def test_status_embed_and_views_fit_limits():
    from gpu_dibs.bot import build_status_embed
    from gpu_dibs.config import Config
    from gpu_dibs.gpu import GpuProcess, GpuState, Snapshot
    from gpu_dibs.views import mem_bar, mine_text

    procs = tuple(GpuProcess(pid=i, user=f"user{i}", command="python" * 3, used_mb=500) for i in range(80))
    gpu = GpuState(0, "NVIDIA L4", 24576, 20000, 4576, 100, 70, procs)
    snap = Snapshot((gpu,), 0.0, "fake")
    embed = build_status_embed(Config(), snap)
    assert all(len(f.value) <= 1024 for f in embed.fields)
    assert mem_bar(0.5) == "█████░░░░░"

    from gpu_dibs.jobs import LogTail

    tails = [(f"job{i}", "running", LogTail(lines=tuple("y" * 200 for _ in range(15)))) for i in range(3)]
    assert len(mine_text("alice", snap, tails)) <= 2000
    assert "log not readable by the bot" in mine_text("alice", None, [("j", "x", LogTail(error="log not readable by the bot"))])
