"""Pure decision logic: debounce, free/busy transitions, cooldowns and /notify matching.

No I/O and no clocks: callers pass ``now`` in seconds. That keeps the rules easy
to unit-test and lets fake mode run hours of simulated time in a second.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from .config import FreeRules
from .gpu import GpuState


class Debounce:
    """Becomes true once a condition has held *continuously* for ``hold_s`` seconds."""

    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self.since: float | None = None

    def update(self, condition: bool, now: float) -> bool:
        if not condition:
            self.since = None
            return False
        if self.since is None or self.since > now:
            self.since = now
        return now - self.since >= self.hold_s


def is_fully_free(gpu: GpuState, rules: FreeRules) -> bool:
    """Team-announcement rule: enough free memory AND (known) low utilisation."""
    return (
        gpu.free_gb >= rules.free_gb_threshold
        and gpu.util_pct is not None
        and gpu.util_pct <= rules.free_util_max
    )


def has_room(gpu: GpuState, gb: float, max_util: float | None = None) -> bool:
    """Personal rule (/notify, gpu_run.sh): memory only, unless ``max_util`` is given."""
    if gpu.free_gb < gb:
        return False
    if max_util is None:
        return True
    return gpu.util_pct is not None and gpu.util_pct <= max_util


@dataclass
class AnnounceState:
    """What we last told the team about one GPU (persisted across restarts)."""

    announced_free: bool = False
    last_free_at: float | None = None


@dataclass(frozen=True)
class GpuEvent:
    """A transition worth posting."""

    kind: Literal["gpu_free", "gpu_busy"]
    gpu: GpuState
    at: float


class FreeTracker:
    """Per-GPU announcer.

    * ``gpu_free`` once the GPU has been fully free for ``stable_minutes`` and the
      per-GPU cooldown since the previous free announcement has passed.
    * ``gpu_busy`` only if ``gpu_free`` was announced, and only after the GPU has
      been busy for ``busy_stable_minutes`` (so a short blip doesn't post).
    """

    def __init__(self, rules: FreeRules, state: AnnounceState | None = None) -> None:
        self.rules = rules
        self.state = state or AnnounceState()
        self._free = Debounce(rules.stable_minutes * 60)
        self._busy = Debounce(rules.busy_stable_minutes * 60)

    def update(self, gpu: GpuState, now: float) -> GpuEvent | None:
        free = is_fully_free(gpu, self.rules)
        free_long_enough = self._free.update(free, now)
        busy_long_enough = self._busy.update(not free, now)
        if not self.state.announced_free:
            if free_long_enough and self._cooldown_over(now):
                self.state.announced_free = True
                self.state.last_free_at = now
                return GpuEvent("gpu_free", gpu, now)
        elif busy_long_enough:
            self.state.announced_free = False
            return GpuEvent("gpu_busy", gpu, now)
        return None

    def _cooldown_over(self, now: float) -> bool:
        last = self.state.last_free_at
        if last is None or last > now:
            return True
        return now - last >= self.rules.announce_cooldown_min * 60


@dataclass(frozen=True)
class NotifyRequest:
    """A pending ``/notify``: ping ``discord_id`` once a GPU has ``gb`` free."""

    id: int
    discord_id: int
    channel_id: int
    gb: float
    gpu: int | None
    max_util: float | None
    dm: bool
    created_at: float
    expires_at: float

    def describe(self) -> str:
        where = "any GPU" if self.gpu is None else f"GPU {self.gpu}"
        util = f" and utilisation ≤ {self.max_util:g}%" if self.max_util is not None else ""
        return f"{where} with ≥ {self.gb:g} GB free{util}"


class NotifyMatcher:
    """Debounces each (request, GPU) pair; reports requests whose condition held long enough."""

    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self._timers: dict[tuple[int, int], Debounce] = {}

    def update(
        self, requests: Iterable[NotifyRequest], gpus: Sequence[GpuState], now: float
    ) -> list[tuple[NotifyRequest, GpuState]]:
        fired: list[tuple[NotifyRequest, GpuState]] = []
        live: set[tuple[int, int]] = set()
        for req in requests:
            if now >= req.expires_at:
                continue
            best: GpuState | None = None
            for gpu in gpus:
                if req.gpu is not None and gpu.index != req.gpu:
                    continue
                key = (req.id, gpu.index)
                live.add(key)
                timer = self._timers.setdefault(key, Debounce(self.hold_s))
                if timer.update(has_room(gpu, req.gb, req.max_util), now):
                    if best is None or gpu.free_gb > best.free_gb:
                        best = gpu
            if best is not None:
                fired.append((req, best))
        fired_ids = {req.id for req, _ in fired}
        for key in list(self._timers):
            if key not in live or key[0] in fired_ids:
                del self._timers[key]
        return fired
