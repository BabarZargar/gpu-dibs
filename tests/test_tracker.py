"""Debounce, free/busy transitions, cooldown and /notify matching."""

from __future__ import annotations

from conftest import BUSY, FREE, make_gpu

from gpu_dibs.config import FreeRules
from gpu_dibs.tracker import (
    AnnounceState,
    Debounce,
    FreeTracker,
    NotifyMatcher,
    NotifyRequest,
    has_room,
    is_fully_free,
)

POLL = 30.0


def run(tracker: FreeTracker, pattern: list[dict], start: float = 0.0) -> list[tuple[float, str]]:
    """Feed one state per poll; return (time, kind) for every event."""
    events = []
    for i, state in enumerate(pattern):
        now = start + i * POLL
        ev = tracker.update(make_gpu(**state), now)
        if ev:
            events.append((now, ev.kind))
    return events


def test_debounce_needs_continuous_condition():
    d = Debounce(60)
    assert not d.update(True, 0)
    assert not d.update(True, 30)
    assert d.update(True, 60)
    assert not d.update(False, 90)  # broken: restart
    assert not d.update(True, 120)
    assert d.update(True, 180)


def test_busy_free_busy_gives_exactly_one_free_and_one_busy(rules):
    pattern = [BUSY] * 6 + [FREE] * 12 + [BUSY] * 8
    events = run(FreeTracker(rules), pattern)
    assert [k for _, k in events] == ["gpu_free", "gpu_busy"]
    free_at, busy_at = events[0][0], events[1][0]
    assert free_at == 6 * POLL + 180  # free from poll 6, announced after 3 min
    assert busy_at == 18 * POLL + 60  # busy from poll 18, announced after 1 min


def test_short_free_blip_is_not_announced(rules):
    pattern = [BUSY] * 4 + [FREE] * 6 + [BUSY] * 4  # 6 polls = 2.5 min < 3 min
    assert run(FreeTracker(rules), pattern) == []


def test_short_busy_blip_after_announce_is_not_posted(rules):
    pattern = [FREE] * 8 + [BUSY] + [FREE] * 4  # one 30 s blip < 1 min
    assert [k for _, k in run(FreeTracker(rules), pattern)] == ["gpu_free"]


def test_busy_is_never_posted_without_a_free_announcement(rules):
    pattern = [BUSY] * 10 + [FREE] * 2 + [BUSY] * 10
    assert run(FreeTracker(rules), pattern) == []


def test_cooldown_delays_second_free_announcement(rules):
    # free (announced at 3 min) -> busy -> free again quickly
    pattern = [FREE] * 8 + [BUSY] * 4 + [FREE] * 40
    events = run(FreeTracker(rules), pattern)
    kinds = [k for _, k in events]
    assert kinds == ["gpu_free", "gpu_busy", "gpu_free"]
    first_free, second_free = events[0][0], events[2][0]
    assert second_free - first_free >= rules.announce_cooldown_min * 60


def test_high_util_or_low_memory_is_not_fully_free(rules):
    assert is_fully_free(make_gpu(free_gb=22, util=5), rules)
    assert not is_fully_free(make_gpu(free_gb=22, util=50), rules)  # memory free but busy
    assert not is_fully_free(make_gpu(free_gb=9, util=0), rules)
    assert not is_fully_free(make_gpu(free_gb=22, util=None), rules)  # unknown util: don't announce


def test_restored_state_prevents_duplicate_free_after_restart(rules):
    state = AnnounceState(announced_free=True, last_free_at=0.0)
    tracker = FreeTracker(rules, state)
    assert run(tracker, [FREE] * 20, start=100.0) == []
    assert [k for _, k in run(tracker, [BUSY] * 3, start=1000.0)] == ["gpu_busy"]


def test_custom_thresholds():
    rules = FreeRules(free_gb_threshold=8, free_util_max=50, stable_minutes=0, busy_stable_minutes=0)
    events = run(FreeTracker(rules), [dict(free_gb=9, util=40), dict(free_gb=1, util=90)])
    assert [k for _, k in events] == ["gpu_free", "gpu_busy"]


# ------------------------------------------------------------------ /notify


def req(id: int = 1, gb: float = 16, gpu: int | None = None, max_util: float | None = None) -> NotifyRequest:
    return NotifyRequest(id, 42, 7, gb, gpu, max_util, False, 0.0, 10**9)


def test_has_room_is_memory_only_by_default():
    partly_used = make_gpu(free_gb=9, util=100)
    assert has_room(partly_used, 6)
    assert not has_room(partly_used, 6, max_util=10)
    assert not has_room(partly_used, 16)


def test_notify_fires_once_after_debounce():
    m = NotifyMatcher(hold_s=180)
    gpus = [make_gpu(index=0, free_gb=9, util=100), make_gpu(index=1, free_gb=20, util=0)]
    requests = [req(gb=16)]
    fired_at = [t for t in range(0, 600, 30) if m.update(requests, gpus, t)]
    assert fired_at[0] == 180
    # the store deletes fired requests; with it gone nothing fires again
    assert m.update([], gpus, 630) == []


def test_notify_breaks_if_condition_drops_within_window():
    m = NotifyMatcher(hold_s=180)
    free, busy = [make_gpu(index=1, free_gb=20)], [make_gpu(index=1, free_gb=2)]
    r = [req(gb=16)]
    assert m.update(r, free, 0) == []
    assert m.update(r, free, 120) == []
    assert m.update(r, busy, 150) == []  # reset
    assert m.update(r, free, 180) == []
    assert m.update(r, free, 330) == []
    assert m.update(r, free, 360)  # 180 s after 180


def test_notify_specific_gpu_and_best_gpu_choice():
    m = NotifyMatcher(hold_s=0)
    gpus = [make_gpu(index=0, free_gb=17), make_gpu(index=1, free_gb=23)]
    (hit,) = m.update([req(gb=16)], gpus, 0)
    assert hit[1].index == 1  # most free memory wins
    m = NotifyMatcher(hold_s=0)
    (hit,) = m.update([req(gb=16, gpu=0)], gpus, 0)
    assert hit[1].index == 0


def test_notify_partly_used_gpu_with_max_util():
    m = NotifyMatcher(hold_s=0)
    gpus = [make_gpu(index=0, free_gb=9, util=100)]
    assert m.update([req(gb=6)], gpus, 0)
    m = NotifyMatcher(hold_s=0)
    assert m.update([req(gb=6, max_util=10)], gpus, 0) == []


def test_expired_request_never_fires():
    m = NotifyMatcher(hold_s=0)
    expired = NotifyRequest(1, 42, 7, 1, None, None, False, 0.0, 10.0)
    assert m.update([expired], [make_gpu()], 11) == []
