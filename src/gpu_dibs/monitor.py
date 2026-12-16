"""The monitor loop shared by the Discord bot and headless mode.

:class:`Engine` turns GPU snapshots into alerts (synchronous and deterministic,
so tests and ``gpu-dibs simulate`` can drive it directly). :class:`JobRelay`
turns status files into job alerts that the job hook couldn't send itself.
:func:`run_monitor` is the async loop that polls, steps and delivers.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol, Sequence

from .config import Config
from .gpu import GpuReader, GpuReadError, GpuState, Snapshot
from .jobs import JobStatus, crash_tail, read_log_tail, scan_status_dir
from .notify import Alert, gpu_event_alert, job_alert, warning_alert
from .store import Store
from .tracker import FreeTracker, NotifyMatcher, NotifyRequest

log = logging.getLogger(__name__)


class Clock(Protocol):
    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class RealClock:
    """Wall-clock time."""

    def now(self) -> float:
        return time.time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class SimClock:
    """Fake mode: each poll advances simulated time by ``poll_seconds`` but only
    waits ``real_interval`` real seconds, so a 3-minute debounce takes seconds."""

    def __init__(self, real_interval: float, start: float | None = None) -> None:
        self._now = time.time() if start is None else start
        self.real_interval = real_interval

    def now(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        self._now += seconds
        await asyncio.sleep(self.real_interval)


@dataclass
class StepResult:
    alerts: list[Alert] = field(default_factory=list)
    notify_hits: list[tuple[NotifyRequest, GpuState]] = field(default_factory=list)


class Engine:
    """Free/busy announcements and /notify matching for successive snapshots."""

    def __init__(self, cfg: Config, store: Store) -> None:
        self.cfg = cfg
        self.store = store
        saved = store.load_announce()
        self.trackers: dict[int, FreeTracker] = {i: FreeTracker(cfg.free, s) for i, s in saved.items()}
        self.matcher = NotifyMatcher(hold_s=cfg.free.stable_minutes * 60)

    def step(self, gpus: Sequence[GpuState], now: float) -> StepResult:
        result = StepResult()
        for gpu in gpus:
            tracker = self.trackers.setdefault(gpu.index, FreeTracker(self.cfg.free))
            event = tracker.update(gpu, now)
            if event is not None:
                self.store.save_announce(gpu.index, tracker.state)
                role = self.cfg.discord.watchers_role_id if event.kind == "gpu_free" else None
                result.alerts.append(gpu_event_alert(event, server=self.cfg.server_name, role_id=role))
        self.store.purge_expired(now)
        hits = self.matcher.update(self.store.list_notify(), gpus, now)
        for req, gpu in hits:
            # Delete first: a crash mid-delivery must not cause a second ping.
            if self.store.delete_notify(req.id):
                result.notify_hits.append((req, gpu))
        return result


class HealthTracker:
    """Post one warning when GPU reads start failing and one note when they recover."""

    def __init__(self) -> None:
        self.failing_since: float | None = None

    def failure(self, err: Exception, now: float) -> Alert | None:
        log.warning("GPU read failed: %s", err)
        if self.failing_since is not None:
            return None
        self.failing_since = now
        return warning_alert(f"Can't read GPU state ({err}). I'll keep retrying.", now)

    def success(self, now: float) -> Alert | None:
        if self.failing_since is None:
            return None
        self.failing_since = None
        log.info("GPU reads recovered")
        return Alert("warning", "GPU monitoring recovered", at=now)


class JobRelay:
    """Turns status files into job alerts that the hook didn't send (``alerted: false``).

    Only mapped users are relayed; each event once (deduplicated in the store);
    users who turned job alerts off are skipped; events older than
    ``relay_max_age_min`` are ignored so a restart doesn't replay history.
    """

    def __init__(self, cfg: Config, store: Store, scan: Callable[[], list[JobStatus]] | None = None) -> None:
        self.cfg = cfg
        self.store = store
        self._scan = scan or (lambda: scan_status_dir(cfg.jobs.status_dir))
        self._last_prune = 0.0

    def scan(self, now: float, gpu_labels: dict[int, str]) -> list[Alert]:
        alerts: list[Alert] = []
        max_age = self.cfg.jobs.relay_max_age_min * 60
        for status in self._scan():
            if status.event_kind is None or status.alerted:
                continue
            link = self.cfg.user_by_linux(status.user)
            if link is None or now - status.event_time > max_age:
                continue
            key = status.event_key
            if self.store.was_relayed(key):
                continue
            self.store.mark_relayed(key, now)
            if not self.store.job_alerts_enabled(link.discord_id):
                continue
            tail = None
            note = None
            if status.state == "crashed":
                n = self.cfg.jobs.crash_tail_lines
                result = read_log_tail(self.cfg.log_dir_for(link), status.name, n + 3)
                tail, note = crash_tail(result.lines, n), result.error
            alerts.append(
                job_alert(
                    status,
                    server=self.cfg.server_name,
                    now=now,
                    gpu_label=gpu_labels.get(status.gpu) if status.gpu is not None else None,
                    mention=link.discord_id,
                    tail=tail,
                    tail_note=note,
                )
            )
        if now - self._last_prune > 3600:
            self.store.prune_relayed(now - 14 * 86400)
            self._last_prune = now
        return alerts


Deliver = Callable[[Alert], Awaitable[None]]
NotifyDeliver = Callable[[NotifyRequest, GpuState], Awaitable[None]]


async def _safe(coro: Awaitable[None], what: str) -> None:
    try:
        await coro
    except Exception:  # noqa: BLE001 - a failed post must never stop monitoring
        log.exception("failed to deliver %s", what)


async def run_monitor(
    *,
    engine: Engine,
    reader: GpuReader,
    relay: JobRelay | None,
    deliver: Deliver,
    notify: NotifyDeliver,
    clock: Clock,
    interval_s: float,
    on_snapshot: Callable[[Snapshot], None] = lambda s: None,
    stop: asyncio.Event | None = None,
    max_polls: int | None = None,
) -> None:
    """Poll forever (or ``max_polls`` times): read GPUs, step the engine, deliver alerts."""
    health = HealthTracker()
    labels: dict[int, str] = {}
    polls = 0
    while not (stop and stop.is_set()) and (max_polls is None or polls < max_polls):
        polls += 1
        now = clock.now()
        try:
            gpus = await asyncio.to_thread(reader.read)
        except GpuReadError as exc:
            alert = health.failure(exc, now)
            if alert:
                await _safe(deliver(alert), "warning")
        except Exception as exc:  # noqa: BLE001 - unexpected reader bug: report, keep going
            log.exception("unexpected error reading GPUs")
            alert = health.failure(exc, now)
            if alert:
                await _safe(deliver(alert), "warning")
        else:
            recovered = health.success(now)
            if recovered:
                await _safe(deliver(recovered), "recovery note")
            labels = {g.index: g.label for g in gpus}
            on_snapshot(Snapshot(gpus=gpus, taken_at=now, source=getattr(reader, "source", "?")))
            try:
                result = engine.step(gpus, now)
            except Exception:  # noqa: BLE001
                log.exception("engine step failed")
                result = StepResult()
            for alert in result.alerts:
                await _safe(deliver(alert), alert.kind)
            for req, gpu in result.notify_hits:
                await _safe(notify(req, gpu), f"notify #{req.id}")
        if relay is not None:
            try:
                # Runs on the event-loop thread: it touches SQLite (single-threaded
                # connection) and only reads a few small local files.
                job_alerts = relay.scan(time.time(), labels)
            except Exception:  # noqa: BLE001
                log.exception("job relay failed")
                job_alerts = []
            for alert in job_alerts:
                await _safe(deliver(alert), alert.kind)
        await clock.sleep(interval_s)
