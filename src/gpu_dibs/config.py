"""Configuration loading and validation.

Non-secret settings live in a TOML file (default ``~/.config/gpu-dibs/config.toml``).
Secrets (bot token, webhook URLs, ntfy topic) live in environment variables,
which may be stored in a ``.env`` file in the same folder; it is read
automatically. Nothing lab-specific is hard-coded: every path, ID and threshold
comes from here.
"""

from __future__ import annotations

import os
import pwd
import re
import socket
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on Python 3.10
    import tomli as tomllib

ENV_CONFIG = "GPU_DIBS_CONFIG"
ENV_STATUS_DIR = "GPU_DIBS_STATUS_DIR"
ENV_DISCORD_TOKEN = "GPU_DIBS_DISCORD_TOKEN"
ENV_JOBS_WEBHOOK = "GPU_DIBS_DISCORD_JOBS_WEBHOOK"
ENV_SLACK_WEBHOOK = "GPU_DIBS_SLACK_WEBHOOK"
ENV_NTFY_TOPIC = "GPU_DIBS_NTFY_TOPIC"
ENV_NTFY_TOKEN = "GPU_DIBS_NTFY_TOKEN"

DEFAULT_CONFIG_PATH = Path("~/.config/gpu-dibs/config.toml")
DEFAULT_STATUS_DIR = Path("/tmp/gpu-dibs")
DEFAULT_EVENTS = frozenset({"gpu_free", "job_finished", "job_crashed"})

ALERT_KINDS = frozenset(
    {"gpu_free", "gpu_busy", "job_started", "job_finished", "job_crashed", "warning"}
)
LINUX_USER_RE = re.compile(r"^[a-z_][a-z0-9_.-]{0,31}\$?$")
GPU_BACKENDS = ("auto", "nvml", "smi")
DASHBOARD_THEMES = ("dark", "light")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_MISSING = object()


class ConfigError(ValueError):
    """A missing or invalid setting. The message says what to fix."""


def _default_state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or "~/.local/state"
    return Path(base).expanduser() / "gpu-dibs"


@dataclass(frozen=True)
class FreeRules:
    """When a GPU counts as *fully free* for team announcements."""

    free_gb_threshold: float = 16.0
    free_util_max: float = 10.0
    stable_minutes: float = 3.0
    busy_stable_minutes: float = 1.0
    announce_cooldown_min: float = 15.0


@dataclass(frozen=True)
class NotifySettings:
    """Limits for personal ``/notify`` requests."""

    ttl_hours: float = 24.0
    max_per_user: int = 3


@dataclass(frozen=True)
class DiscordSettings:
    """Discord IDs (from config.toml) and secrets (from the environment)."""

    enabled: bool = False
    guild_id: int = 0
    alerts_channel_id: int = 0
    commands_channel_ids: tuple[int, ...] = ()
    jobs_channel_id: int | None = None
    watchers_role_id: int | None = None
    token: str = field(default="", repr=False)
    jobs_webhook_url: str = field(default="", repr=False)


@dataclass(frozen=True)
class DashboardSettings:
    """The self-updating dashboard message. Off unless a channel is set."""

    channel_id: int | None = None
    update_seconds: float = 60.0
    theme: str = "dark"
    idle_minutes: float = 10.0
    disks: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SlackSettings:
    """Slack incoming-webhook backend (alerts only)."""

    enabled: bool = False
    webhook_url: str = field(default="", repr=False)
    events: frozenset[str] = DEFAULT_EVENTS


@dataclass(frozen=True)
class NtfySettings:
    """ntfy push backend (alerts only)."""

    enabled: bool = False
    server: str = "https://ntfy.sh"
    topic: str = field(default="", repr=False)
    token: str = field(default="", repr=False)
    events: frozenset[str] = DEFAULT_EVENTS
    priority: int = 3


@dataclass(frozen=True)
class JobSettings:
    """Job status files and log locations."""

    status_dir: Path = DEFAULT_STATUS_DIR
    log_dir_template: str = "{home}/gpu_jobs"
    relay_max_age_min: float = 60.0
    mine_tail_lines: int = 15
    crash_tail_lines: int = 10


@dataclass(frozen=True)
class UserLink:
    """One Discord user mapped to one Linux account."""

    discord_id: int
    linux_user: str
    log_dir: Path | None = None


@dataclass(frozen=True)
class Config:
    """The whole validated configuration."""

    server_name: str = field(default_factory=socket.gethostname)
    poll_seconds: float = 30.0
    gpu_backend: str = "auto"
    free: FreeRules = field(default_factory=FreeRules)
    notify: NotifySettings = field(default_factory=NotifySettings)
    discord: DiscordSettings = field(default_factory=DiscordSettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)
    slack: SlackSettings = field(default_factory=SlackSettings)
    ntfy: NtfySettings = field(default_factory=NtfySettings)
    jobs: JobSettings = field(default_factory=JobSettings)
    users: tuple[UserLink, ...] = ()
    state_dir: Path = field(default_factory=_default_state_dir)
    log_file: Path | None = None
    log_level: str = "INFO"
    source_path: Path | None = None
    warnings: tuple[str, ...] = ()

    @property
    def log_path(self) -> Path:
        """Rotating log file location."""
        return self.log_file or self.state_dir / "gpu-dibs.log"

    @property
    def db_path(self) -> Path:
        """SQLite file holding /notify requests and announce state."""
        return self.state_dir / "state.db"

    def user_by_discord(self, discord_id: int) -> UserLink | None:
        """Return the mapping for a Discord user ID, if any."""
        return next((u for u in self.users if u.discord_id == discord_id), None)

    def user_by_linux(self, linux_user: str) -> UserLink | None:
        """Return the mapping for a Linux username, if any."""
        return next((u for u in self.users if u.linux_user == linux_user), None)

    def log_dir_for(self, link: UserLink) -> Path:
        """The only folder whose logs the bot will read for this user."""
        if link.log_dir is not None:
            return link.log_dir
        try:
            home = pwd.getpwnam(link.linux_user).pw_dir
        except KeyError:
            home = f"/home/{link.linux_user}"
        return Path(self.jobs.log_dir_template.format(user=link.linux_user, home=home)).expanduser()


class _Section:
    """Typed accessor for one TOML table that remembers which keys were used."""

    def __init__(self, data: Any, name: str) -> None:
        if not isinstance(data, dict):
            raise ConfigError(f"[{name}] must be a table")
        self.data: dict[str, Any] = data
        self.name = name
        self.used: set[str] = set()

    def get(self, key: str, kind: type, default: Any = _MISSING) -> Any:
        self.used.add(key)
        if key not in self.data:
            if default is _MISSING:
                raise ConfigError(f"[{self.name}] '{key}' is required")
            return default
        value = self.data[key]
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if isinstance(value, bool) and kind is not bool:
            raise ConfigError(f"[{self.name}] '{key}' must be {kind.__name__}, got {value!r}")
        if not isinstance(value, kind):
            raise ConfigError(f"[{self.name}] '{key}' must be {kind.__name__}, got {value!r}")
        return value

    def number(self, key: str, default: float, *, lo: float, hi: float) -> float:
        value = self.get(key, float, default)
        if not lo <= value <= hi:
            raise ConfigError(f"[{self.name}] '{key}' must be between {lo} and {hi}, got {value}")
        return value

    def integer(self, key: str, default: int, *, lo: int, hi: int) -> int:
        value = self.get(key, int, default)
        if not lo <= value <= hi:
            raise ConfigError(f"[{self.name}] '{key}' must be between {lo} and {hi}, got {value}")
        return value

    def snowflake(self, key: str, *, required: bool) -> int | None:
        value = self.get(key, int, _MISSING if required else None)
        if value is None:
            return None
        if value <= 0:
            raise ConfigError(f"[{self.name}] '{key}' must be a Discord ID (a large positive number)")
        return value

    def events(self, key: str) -> frozenset[str]:
        value = self.get(key, list, sorted(DEFAULT_EVENTS))
        bad = [v for v in value if v not in ALERT_KINDS]
        if bad:
            raise ConfigError(
                f"[{self.name}] '{key}' has unknown events {bad}; allowed: {sorted(ALERT_KINDS)}"
            )
        return frozenset(value)

    def unknown_keys(self) -> list[str]:
        return [f"[{self.name}] unknown setting '{k}' (typo?)" for k in self.data if k not in self.used]


def load_env_file(path: Path, environ: dict[str, str] | None = None) -> list[str]:
    """Load ``KEY=VALUE`` lines from a .env file without overriding existing variables.

    Returns warnings (for example, if the file is readable by other users).
    """
    env = os.environ if environ is None else environ
    warnings: list[str] = []
    if not path.is_file():
        return warnings
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        warnings.append(f"{path} is readable by other users; run: chmod 600 {path}")
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in env:
            env[key] = value
    return warnings


def default_config_path() -> Path:
    """``$GPU_DIBS_CONFIG`` if set, else ``~/.config/gpu-dibs/config.toml``."""
    env = os.environ.get(ENV_CONFIG)
    return Path(env).expanduser() if env else DEFAULT_CONFIG_PATH.expanduser()


def load_config(path: Path | None = None, *, require_discord: bool = True) -> Config:
    """Read the TOML file (plus its .env) and return a validated :class:`Config`."""
    path = (path or default_config_path()).expanduser()
    if not path.is_file():
        raise ConfigError(f"config file not found: {path} (create one with `gpu-dibs init`)")
    env_warnings = load_env_file(path.parent / ".env")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    cfg = parse_config(data, os.environ, require_discord=require_discord, source_path=path)
    if env_warnings:
        cfg = _with_warnings(cfg, env_warnings)
    return cfg


def load_config_optional(path: Path | None = None) -> Config | None:
    """Like :func:`load_config` but returns None if there is no config file.

    Used by the job hook, which must work (status file only) without a config.
    """
    path = (path or default_config_path()).expanduser()
    if not path.is_file():
        return None
    return load_config(path, require_discord=False)


def _with_warnings(cfg: Config, extra: list[str]) -> Config:
    from dataclasses import replace

    return replace(cfg, warnings=cfg.warnings + tuple(extra))


def parse_config(
    data: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    require_discord: bool = True,
    source_path: Path | None = None,
) -> Config:
    """Validate a parsed TOML document. Pure: secrets come from ``env``."""
    known_tables = {"server", "free", "notify", "discord", "dashboard", "jobs", "slack", "ntfy", "logging", "storage", "users"}
    warnings = [f"unknown section [{k}] (typo?)" for k in data if k not in known_tables]
    sections: list[_Section] = []

    def section(name: str) -> _Section:
        s = _Section(data.get(name, {}), name)
        sections.append(s)
        return s

    server = section("server")
    server_name = server.get("name", str, socket.gethostname())
    poll_seconds = server.number("poll_seconds", 30.0, lo=2, hi=3600)
    backend = server.get("gpu_backend", str, "auto")
    if backend not in GPU_BACKENDS:
        raise ConfigError(f"[server] 'gpu_backend' must be one of {GPU_BACKENDS}")

    f = section("free")
    free = FreeRules(
        free_gb_threshold=f.number("free_gb_threshold", 16.0, lo=0.1, hi=4096),
        free_util_max=f.number("free_util_max", 10.0, lo=0, hi=100),
        stable_minutes=f.number("stable_minutes", 3.0, lo=0, hi=1440),
        busy_stable_minutes=f.number("busy_stable_minutes", 1.0, lo=0, hi=1440),
        announce_cooldown_min=f.number("announce_cooldown_min", 15.0, lo=0, hi=10080),
    )

    n = section("notify")
    notify = NotifySettings(
        ttl_hours=n.number("ttl_hours", 24.0, lo=0.1, hi=24 * 30),
        max_per_user=n.integer("max_per_user", 3, lo=1, hi=50),
    )

    d = section("discord")
    discord_enabled = d.get("enabled", bool, True)
    must = discord_enabled and require_discord
    commands = d.get("commands_channel_ids", list, [])
    if any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in commands):
        raise ConfigError("[discord] 'commands_channel_ids' must be a list of channel IDs")
    discord = DiscordSettings(
        enabled=discord_enabled,
        guild_id=d.snowflake("guild_id", required=must) or 0,
        alerts_channel_id=d.snowflake("alerts_channel_id", required=must) or 0,
        commands_channel_ids=tuple(commands),
        jobs_channel_id=d.snowflake("jobs_channel_id", required=False),
        watchers_role_id=d.snowflake("watchers_role_id", required=False),
        token=env.get(ENV_DISCORD_TOKEN, "").strip(),
        jobs_webhook_url=env.get(ENV_JOBS_WEBHOOK, "").strip(),
    )
    if must:
        if not discord.token:
            raise ConfigError(f"Discord is enabled but {ENV_DISCORD_TOKEN} is not set (put it in .env)")
        if not discord.commands_channel_ids:
            raise ConfigError("[discord] 'commands_channel_ids' needs at least one channel ID")
    if discord_enabled and not discord.watchers_role_id:
        warnings.append("[discord] watchers_role_id not set: free-GPU posts won't ping anyone and /watch is off")

    b = section("dashboard")
    theme = b.get("theme", str, "dark")
    if theme not in DASHBOARD_THEMES:
        raise ConfigError(f"[dashboard] 'theme' must be one of {DASHBOARD_THEMES}")
    disks = b.get("disks", list, [])
    if any(not isinstance(p, str) or not Path(p).is_absolute() for p in disks):
        raise ConfigError("[dashboard] 'disks' must be a list of absolute paths")
    dashboard = DashboardSettings(
        channel_id=b.snowflake("channel_id", required=False),
        update_seconds=b.number("update_seconds", 60.0, lo=15, hi=3600),
        theme=theme,
        idle_minutes=b.number("idle_minutes", 10.0, lo=0, hi=1440),
        disks=tuple(Path(p) for p in disks),
    )

    j = section("jobs")
    status_dir = Path(j.get("status_dir", str, str(DEFAULT_STATUS_DIR))).expanduser()
    if env.get(ENV_STATUS_DIR):
        status_dir = Path(env[ENV_STATUS_DIR]).expanduser()
    template = j.get("log_dir_template", str, "{home}/gpu_jobs")
    try:
        template.format(user="u", home="/h")
    except (KeyError, IndexError, ValueError) as exc:
        raise ConfigError(f"[jobs] 'log_dir_template' may only use {{user}} and {{home}}: {exc}") from exc
    jobs = JobSettings(
        status_dir=status_dir,
        log_dir_template=template,
        relay_max_age_min=j.number("relay_max_age_min", 60.0, lo=1, hi=10080),
        mine_tail_lines=j.integer("mine_tail_lines", 15, lo=1, hi=50),
        crash_tail_lines=j.integer("crash_tail_lines", 10, lo=1, hi=50),
    )
    if not status_dir.is_absolute():
        raise ConfigError("[jobs] 'status_dir' must be an absolute path")

    s = section("slack")
    slack = SlackSettings(
        enabled=s.get("enabled", bool, False),
        webhook_url=env.get(ENV_SLACK_WEBHOOK, "").strip(),
        events=s.events("events"),
    )
    if slack.enabled and not slack.webhook_url:
        raise ConfigError(f"[slack] is enabled but {ENV_SLACK_WEBHOOK} is not set")

    t = section("ntfy")
    ntfy = NtfySettings(
        enabled=t.get("enabled", bool, False),
        server=t.get("server", str, "https://ntfy.sh").rstrip("/"),
        topic=env.get(ENV_NTFY_TOPIC, "").strip(),
        token=env.get(ENV_NTFY_TOKEN, "").strip(),
        events=t.events("events"),
        priority=t.integer("priority", 3, lo=1, hi=5),
    )
    if ntfy.enabled:
        if not ntfy.topic:
            raise ConfigError(f"[ntfy] is enabled but {ENV_NTFY_TOPIC} is not set")
        if not ntfy.server.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise ConfigError("[ntfy] 'server' must be an https:// URL")

    lg = section("logging")
    level = lg.get("level", str, "INFO").upper()
    if level not in LOG_LEVELS:
        raise ConfigError(f"[logging] 'level' must be one of {LOG_LEVELS}")
    log_file_raw = lg.get("file", str, "")

    st = section("storage")
    state_dir_raw = st.get("state_dir", str, "")

    users = _parse_users(data.get("users", []))
    for sec in sections:
        warnings.extend(sec.unknown_keys())

    return Config(
        server_name=server_name,
        poll_seconds=poll_seconds,
        gpu_backend=backend,
        free=free,
        notify=notify,
        discord=discord,
        dashboard=dashboard,
        slack=slack,
        ntfy=ntfy,
        jobs=jobs,
        users=users,
        state_dir=Path(state_dir_raw).expanduser() if state_dir_raw else _default_state_dir(),
        log_file=Path(log_file_raw).expanduser() if log_file_raw else None,
        log_level=level,
        source_path=source_path,
        warnings=tuple(warnings),
    )


def _parse_users(raw: Any) -> tuple[UserLink, ...]:
    if not isinstance(raw, list):
        raise ConfigError("[[users]] must be an array of tables")
    links: list[UserLink] = []
    seen_discord: set[int] = set()
    seen_linux: set[str] = set()
    for i, item in enumerate(raw, start=1):
        sec = _Section(item, f"users #{i}")
        discord_id = sec.snowflake("discord_id", required=True)
        linux_user = sec.get("linux_user", str)
        if not LINUX_USER_RE.fullmatch(linux_user):
            raise ConfigError(f"[users #{i}] '{linux_user}' is not a valid Linux username")
        log_dir_raw = sec.get("log_dir", str, "")
        log_dir = Path(log_dir_raw).expanduser() if log_dir_raw else None
        if log_dir is not None and not log_dir.is_absolute():
            raise ConfigError(f"[users #{i}] 'log_dir' must be an absolute path")
        unknown = sec.unknown_keys()
        if unknown:
            raise ConfigError("; ".join(unknown))
        assert discord_id is not None
        if discord_id in seen_discord or linux_user in seen_linux:
            raise ConfigError(f"[users #{i}] duplicate discord_id or linux_user")
        seen_discord.add(discord_id)
        seen_linux.add(linux_user)
        links.append(UserLink(discord_id=discord_id, linux_user=linux_user, log_dir=log_dir))
    return tuple(links)
