"""Alerts: what to say, and outbound backends (Discord webhook, Slack webhook, ntfy).

Standard library only (urllib), so the job hook works even where the Discord
bot isn't running. Every message is rendered per backend from one
:class:`Alert`, trimmed to that backend's size limit, with mentions locked down
(``allowed_mentions``) so a log line can never ping @everyone.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from . import __version__
from .config import Config
from .gpu import GpuState
from .jobs import JobStatus
from .tracker import GpuEvent, NotifyRequest

log = logging.getLogger(__name__)

DISCORD_LIMIT = 2000
SLACK_LIMIT = 3500
NTFY_LIMIT = 4000
USER_AGENT = f"gpu-dibs/{__version__} (+https://github.com/BabarZargar/gpu-dibs)"

EMOJI = {
    "gpu_free": "🟢",
    "gpu_busy": "🔴",
    "job_started": "▶️",
    "job_finished": "✅",
    "job_crashed": "❌",
    "warning": "⚠️",
    "notify": "🔔",
    "test": "🧪",
}
NTFY_TAGS = {
    "gpu_free": "green_circle",
    "gpu_busy": "red_circle",
    "job_started": "arrow_forward",
    "job_finished": "white_check_mark",
    "job_crashed": "x",
    "warning": "warning",
    "notify": "bell",
    "test": "test_tube",
}


class DeliveryError(Exception):
    """A backend could not deliver a message."""


@dataclass(frozen=True)
class Alert:
    """One message, independent of where it is sent. Text fields are plain text."""

    kind: str
    title: str
    body: tuple[str, ...] = ()
    code: str | None = None
    mention_user_id: int | None = None
    mention_role_id: int | None = None
    at: float = 0.0


# ------------------------------------------------------------------- rendering

_MD_SPECIAL = "\\*_~|`>#-"


def escape_md(text: str) -> str:
    """Escape Discord/Slack markdown so job names like ``my_job`` render literally."""
    return "".join("\\" + c if c in _MD_SPECIAL else c for c in text)


def sanitize_code(text: str) -> str:
    """Make text safe inside a ``` block (no early close)."""
    return text.replace("```", "`​`​`")


def fit_code_block(lines: Iterable[str], budget: int) -> str:
    """A ``` block of the *last* lines that fit in ``budget`` characters ('' if none fit)."""
    lines = [sanitize_code(line) for line in lines]
    overhead = len("```\n\n```")
    kept: list[str] = []
    used = overhead
    for line in reversed(lines):
        line = line if len(line) <= 300 else line[:297] + "..."
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    if not kept:
        return ""
    kept.reverse()
    if len(kept) < len(lines) and used + 2 <= budget:
        kept.insert(0, "…")
    return "```\n" + "\n".join(kept) + "\n```"


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_discord(alert: Alert, limit: int = DISCORD_LIMIT) -> str:
    """Discord markdown with mention, bold title, body, timestamp and log block."""
    head = f"{EMOJI.get(alert.kind, '')} **{escape_md(alert.title)}**".strip()
    if alert.mention_role_id:
        head = f"<@&{alert.mention_role_id}> {head}"
    if alert.mention_user_id:
        head = f"<@{alert.mention_user_id}> {head}"
    lines = [head, *(escape_md(b) for b in alert.body)]
    if alert.at:
        lines.append(f"-# <t:{int(alert.at)}:f>")
    text = _trim("\n".join(lines), limit)
    if alert.code:
        block = fit_code_block(alert.code.splitlines(), limit - len(text) - 1)
        if block:
            text += "\n" + block
    return text


def _local_time(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(ts))


def render_plain(alert: Alert, limit: int, *, code_fence: bool) -> str:
    """Plain text for Slack/ntfy (no Discord mentions; absolute local time)."""
    lines = list(alert.body)
    if alert.at:
        lines.append(_local_time(alert.at))
    text = _trim("\n".join(lines), limit)
    if alert.code:
        if code_fence:
            block = fit_code_block(alert.code.splitlines(), limit - len(text) - 1)
        else:
            tail = alert.code.splitlines()
            block = ""
            while tail:
                block = "\n".join(tail)
                if len(text) + len(block) + 1 <= limit:
                    break
                tail = tail[1:]
                block = ""
        if block:
            text += "\n" + block
    return text


# --------------------------------------------------------------------- HTTP


def post_json(
    url: str, payload: dict[str, Any], *, headers: dict[str, str] | None = None, timeout: float = 10, attempts: int = 3
) -> None:
    """POST JSON with retries on network errors, 5xx and 429 (honouring ``retry_after``)."""
    body = json.dumps(payload).encode()
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT, **(headers or {})}
    last: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https URLs validated by callers
                resp.read()
                return
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                wait = _retry_after(exc)
            elif 500 <= exc.code < 600:
                wait = 2.0**attempt
            else:
                detail = exc.read()[:200].decode(errors="replace")
                raise DeliveryError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            wait = 2.0**attempt
        if attempt + 1 < attempts:
            time.sleep(min(wait, 30.0))
    raise DeliveryError(f"giving up after {attempts} attempts: {last}")


def _retry_after(exc: urllib.error.HTTPError) -> float:
    try:
        data = json.loads(exc.read() or b"{}")
        return float(data.get("retry_after", 1.0))
    except (ValueError, AttributeError):
        header = exc.headers.get("Retry-After") if exc.headers else None
        try:
            return float(header) if header else 1.0
        except ValueError:
            return 1.0


# ------------------------------------------------------------------- backends


class Backend(Protocol):
    name: str
    events: frozenset[str]

    def send(self, alert: Alert) -> None: ...


class DiscordWebhook:
    """Posts to a Discord channel webhook; only the alert's own user/role can be pinged."""

    name = "discord-webhook"
    PREFIXES = (
        "https://discord.com/api/webhooks/",
        "https://discordapp.com/api/webhooks/",
        "https://canary.discord.com/api/webhooks/",
        "https://ptb.discord.com/api/webhooks/",
    )

    def __init__(self, url: str, events: Iterable[str]) -> None:
        if not url.startswith(self.PREFIXES):
            raise ValueError("Discord webhook URL must start with https://discord.com/api/webhooks/")
        self.url = url
        self.events = frozenset(events)

    def payload(self, alert: Alert) -> dict[str, Any]:
        allowed: dict[str, Any] = {"parse": []}
        if alert.mention_user_id:
            allowed["users"] = [str(alert.mention_user_id)]
        if alert.mention_role_id:
            allowed["roles"] = [str(alert.mention_role_id)]
        return {"content": render_discord(alert), "username": "gpu-dibs", "allowed_mentions": allowed}

    def send(self, alert: Alert) -> None:
        post_json(self.url, self.payload(alert))


class SlackWebhook:
    """Posts to a Slack incoming webhook (alerts only)."""

    name = "slack"

    def __init__(self, url: str, events: Iterable[str]) -> None:
        if not url.startswith("https://hooks.slack.com/"):
            raise ValueError("Slack webhook URL must start with https://hooks.slack.com/")
        self.url = url
        self.events = frozenset(events)

    @staticmethod
    def escape(text: str) -> str:
        """Slack only needs &, < and > escaped (it has no backslash escapes)."""
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def payload(self, alert: Alert) -> dict[str, Any]:
        title = f"{EMOJI.get(alert.kind, '')} *{self.escape(alert.title)}*".strip()
        rest = render_plain(alert, SLACK_LIMIT - len(title) - 100, code_fence=True)
        return {"text": _trim(f"{title}\n{self.escape(rest)}".rstrip(), SLACK_LIMIT)}

    def send(self, alert: Alert) -> None:
        post_json(self.url, self.payload(alert))


class Ntfy:
    """Publishes to an ntfy topic using ntfy's JSON API (UTF-8 safe)."""

    name = "ntfy"

    def __init__(self, server: str, topic: str, events: Iterable[str], *, token: str = "", priority: int = 3) -> None:
        self.server = server.rstrip("/")
        self.topic = topic
        self.token = token
        self.priority = priority
        self.events = frozenset(events)

    def payload(self, alert: Alert) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "title": _trim(alert.title, 200),
            "message": render_plain(alert, NTFY_LIMIT, code_fence=False) or alert.title,
            "tags": [NTFY_TAGS.get(alert.kind, "computer")],
            "priority": 4 if alert.kind == "job_crashed" else self.priority,
        }

    def send(self, alert: Alert) -> None:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else None
        post_json(self.server, self.payload(alert), headers=headers)


class Dispatcher:
    """Fans one alert out to every backend subscribed to its kind."""

    def __init__(self, backends: list[Backend]) -> None:
        self.backends = backends

    @classmethod
    def from_config(cls, cfg: Config, *, include_jobs_webhook: bool = True) -> Dispatcher:
        backends: list[Backend] = []
        if include_jobs_webhook and cfg.discord.jobs_webhook_url:
            backends.append(
                DiscordWebhook(cfg.discord.jobs_webhook_url, {"job_started", "job_finished", "job_crashed", "test"})
            )
        if cfg.slack.enabled:
            backends.append(SlackWebhook(cfg.slack.webhook_url, cfg.slack.events | {"test"}))
        if cfg.ntfy.enabled:
            backends.append(
                Ntfy(cfg.ntfy.server, cfg.ntfy.topic, cfg.ntfy.events | {"test"}, token=cfg.ntfy.token, priority=cfg.ntfy.priority)
            )
        return cls(backends)

    def wants(self, kind: str) -> bool:
        return any(kind in b.events for b in self.backends)

    def has(self, name: str) -> bool:
        return any(b.name == name for b in self.backends)

    def send(self, alert: Alert) -> int:
        """Send to all subscribed backends; returns how many succeeded. Never raises."""
        ok = 0
        for backend in self.backends:
            if alert.kind not in backend.events:
                continue
            try:
                backend.send(alert)
                ok += 1
            except Exception as exc:  # noqa: BLE001 - one backend must not break the others
                log.warning("%s delivery failed for %s: %s", backend.name, alert.kind, exc)
        return ok


# ------------------------------------------------------------- alert builders


def format_duration(seconds: float | None) -> str:
    """``8100`` -> ``2h 15m``."""
    if seconds is None:
        return "?"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    m, _ = divmod(s, 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    if d:
        return f"{d}d {h}h"
    return f"{h}h {m}m" if h else f"{m}m"


def describe_users(gpu: GpuState, limit: int = 4) -> str:
    """``alice (python), root/container (python)`` for the busiest processes."""
    parts = [f"{p.user} ({p.command})" for p in gpu.processes[:limit]]
    if len(gpu.processes) > limit:
        parts.append(f"+{len(gpu.processes) - limit} more")
    return ", ".join(parts)


def gpu_event_alert(event: GpuEvent, *, server: str, role_id: int | None) -> Alert:
    g = event.gpu
    util = f"{g.util_pct:.0f}%" if g.util_pct is not None else "n/a"
    if event.kind == "gpu_free":
        return Alert(
            kind="gpu_free",
            title=f"{g.label} is free: {g.free_gb:.1f} GB available",
            body=(f"util {util} · {server}",),
            mention_role_id=role_id,
            at=event.at,
        )
    users = describe_users(g)
    return Alert(
        kind="gpu_busy",
        title=f"{g.label} is busy again",
        body=(f"{g.free_gb:.1f} GB free · util {util}" + (f" · now used by {users}" if users else ""),),
        at=event.at,
    )


def notify_alert(req: NotifyRequest, gpu: GpuState, now: float) -> Alert:
    util = f"{gpu.util_pct:.0f}%" if gpu.util_pct is not None else "n/a"
    return Alert(
        kind="notify",
        title=f"{gpu.label} has {gpu.free_gb:.1f} GB free",
        body=(f"You asked for {req.describe()}. Util {util}. Grab it before someone else does!",),
        mention_user_id=req.discord_id,
        at=now,
    )


def job_alert(
    status: JobStatus,
    *,
    server: str,
    now: float,
    gpu_label: str | None = None,
    mention: int | None = None,
    tail: Iterable[str] | None = None,
    tail_note: str | None = None,
) -> Alert:
    """Alert for a job's current state (started / finished / crashed)."""
    where = gpu_label or (f"GPU {status.gpu}" if status.gpu is not None else "a GPU")
    who = f"user {status.user} · {server}"
    if status.state == "running":
        return Alert("job_started", f"Job {status.name} started on {where}", (who,), mention_user_id=mention, at=now)
    took = format_duration(status.duration_s(now))
    if status.state == "finished":
        return Alert(
            "job_finished",
            f"Job {status.name} finished",
            (f"exit code {status.exit_code} · ran {took} on {where}", who),
            mention_user_id=mention,
            at=now,
        )
    lines = list(tail or [])
    body = [f"exit code {status.exit_code} · ran {took} on {where}", who]
    if tail_note:
        body.append(f"(last log lines: {tail_note})")
    return Alert(
        "job_crashed",
        f"Job {status.name} crashed (exit code {status.exit_code})",
        tuple(body),
        code="\n".join(lines) if lines else None,
        mention_user_id=mention,
        at=now,
    )


def warning_alert(text: str, now: float) -> Alert:
    return Alert("warning", text, at=now)
