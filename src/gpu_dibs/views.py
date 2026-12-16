"""Text for slash-command replies. Pure functions (no Discord objects) so they're testable."""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Sequence

from .config import Config, FreeRules
from .gpu import GpuState, Snapshot
from .jobs import JobStatus, LogTail
from .notify import escape_md, fit_code_block, format_duration
from .tracker import is_fully_free

MESSAGE_LIMIT = 2000
FIELD_LIMIT = 1024


def mem_bar(fraction: float, width: int = 10) -> str:
    """``0.6`` -> ``██████░░░░``."""
    fraction = min(1.0, max(0.0, fraction))
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def gpu_flag(gpu: GpuState, rules: FreeRules) -> str:
    if is_fully_free(gpu, rules):
        return "🟢 free"
    if gpu.free_gb >= 1:
        return "🟡 partly free"
    return "🔴 full"


def gpu_status_field(gpu: GpuState, rules: FreeRules) -> tuple[str, str]:
    """(field name, field value) for the /status embed."""
    frac = gpu.mem_used_mb / gpu.mem_total_mb if gpu.mem_total_mb else 0.0
    util = f"{gpu.util_pct:.0f}%" if gpu.util_pct is not None else "n/a"
    temp = f"{gpu.temp_c:.0f}°C" if gpu.temp_c is not None else "n/a"
    lines = [
        f"`{mem_bar(frac)}` {gpu.used_gb:.1f} / {gpu.total_gb:.1f} GB used · **{gpu.free_gb:.1f} GB free**",
        f"util {util} · {temp}",
    ]
    by_user: OrderedDict[str, list[str]] = OrderedDict()
    for p in gpu.processes:
        size = f" {p.used_mb / 1024:.1f} GB" if p.used_mb is not None else ""
        by_user.setdefault(p.user, []).append(f"{p.command}{size}")
    for user, items in by_user.items():
        lines.append(f"• {escape_md(user)}: {escape_md(', '.join(items))}")
    if not gpu.processes:
        lines.append("• no processes")
    return f"{gpu_flag(gpu, rules)} · {gpu.label}", _trim("\n".join(lines), FIELD_LIMIT)


def status_footer(cfg: Config, snap: Snapshot) -> str:
    r = cfg.free
    return (
        f"{cfg.server_name} · via {snap.source} · fully free = ≥{r.free_gb_threshold:g} GB "
        f"and ≤{r.free_util_max:g}% util for {r.stable_minutes:g} min"
    )


def job_state_text(
    s: JobStatus, now: float, labels: dict[int, str], alive: bool | None
) -> str:
    if s.is_active and alive is False:
        return "⚠️ lost (process gone, screen killed?)"
    if s.state == "waiting":
        return f"⏳ waiting for a GPU · {format_duration(now - s.created_at)}"
    if s.state == "running":
        where = labels.get(s.gpu, f"GPU {s.gpu}") if s.gpu is not None else "a GPU"
        return f"🏃 running on {where} · {format_duration(s.duration_s(now))}"
    ago = format_duration(now - s.event_time)
    if s.state == "finished":
        return f"✅ finished {ago} ago (ran {format_duration(s.duration_s(now))})"
    return f"❌ crashed {ago} ago (exit code {s.exit_code})"


def jobs_text(
    statuses: Sequence[JobStatus],
    now: float,
    labels: dict[int, str],
    alive: Callable[[JobStatus], bool | None],
    recent_hours: float = 6,
) -> str:
    """Reply for /jobs: active jobs, then recently ended ones."""
    active = [s for s in statuses if s.is_active]
    recent = [s for s in statuses if not s.is_active and now - s.event_time <= recent_hours * 3600]
    lines: list[str] = []
    if active:
        lines.append(f"**Active jobs ({len(active)})**")
        lines += [f"• `{s.name}` · {escape_md(s.user)} · {job_state_text(s, now, labels, alive(s))}" for s in active]
    else:
        lines.append("No active gpu_run.sh jobs right now.")
    if recent:
        lines.append(f"**Ended in the last {recent_hours:g} h**")
        lines += [f"• `{s.name}` · {escape_md(s.user)} · {job_state_text(s, now, labels, None)}" for s in recent[:10]]
    return _trim("\n".join(lines), MESSAGE_LIMIT)


def mine_text(
    linux_user: str,
    snap: Snapshot | None,
    jobs: Sequence[tuple[str, str, LogTail]],
) -> str:
    """Reply for /mine. ``jobs`` is a list of (job name, state text, log tail)."""
    lines = [f"**Your GPU processes** (Linux user `{escape_md(linux_user)}`)"]
    mine = []
    if snap is not None:
        for g in snap.gpus:
            for p in g.processes:
                if p.user == linux_user:
                    size = f" · {p.used_mb / 1024:.1f} GB" if p.used_mb is not None else ""
                    mine.append(f"• {g.label}: pid {p.pid} `{p.command}`{size}")
    lines += mine or ["• none right now"]
    if not jobs:
        lines.append("**Your gpu_run.sh jobs**\n• no recent jobs or logs found")
        return _trim("\n".join(lines), MESSAGE_LIMIT)
    lines.append("**Your gpu_run.sh jobs**")
    text = "\n".join(lines)
    for i, (name, state, tail) in enumerate(jobs):
        header = f"\n`{name}` · {state}"
        remaining = MESSAGE_LIMIT - len(text) - len(header) - 10
        share = remaining // (len(jobs) - i)
        if tail.error:
            body = f"\n-# {tail.error}"
        else:
            block = fit_code_block(tail.lines, share) if tail.lines else ""
            body = "\n" + block if block else "\n-# (log is empty)"
        text += header + body
    return _trim(text, MESSAGE_LIMIT)


def help_text(cfg: Config) -> str:
    r = cfg.free
    return "\n".join(
        [
            "**gpu-dibs commands**",
            "`/status` – both GPUs: memory, utilisation, temperature, who's using them",
            "`/notify gb:<n> [gpu] [max_util] [dm]` – ping me once when that much memory is free"
            f" for {r.stable_minutes:g} min (memory only unless you set max_util)",
            "`/cancel` – remove my pending /notify requests",
            "`/mine` – my GPU processes and the tail of my gpu_run.sh logs (only you see it)",
            "`/jobs` – gpu_run.sh jobs: waiting, running, recently ended",
            "`/watch` / `/unwatch` – get or stop @-mentions when a GPU is fully free",
            "`/jobalerts on|off` – turn my job start/finish/crash alerts on or off",
            "",
            f"A GPU is announced as *fully free* when it has ≥ {r.free_gb_threshold:g} GB free and"
            f" ≤ {r.free_util_max:g}% utilisation for {r.stable_minutes:g} minutes.",
        ]
    )
