"""SQLite store: /notify requests survive restarts, opt-outs, relay dedup."""

from __future__ import annotations

from gpu_dibs.store import Store
from gpu_dibs.tracker import AnnounceState


def add(store: Store, discord_id: int = 1, gb: float = 16, now: float = 0.0, ttl: float = 3600):
    return store.add_notify(
        discord_id=discord_id, channel_id=9, gb=gb, gpu=None, max_util=None, dm=False, now=now, ttl_s=ttl
    )


def test_notify_requests_survive_restart(tmp_path):
    db = tmp_path / "state.db"
    s = Store(db)
    r = add(s, gb=16)
    s.close()
    s2 = Store(db)
    (loaded,) = s2.list_notify()
    assert loaded == r
    assert (db.stat().st_mode & 0o777) == 0o600


def test_cancel_and_expiry(tmp_path):
    s = Store(":memory:")
    add(s, discord_id=1)
    add(s, discord_id=1)
    add(s, discord_id=2, ttl=10)
    assert s.count_notify(1) == 2
    assert s.cancel_notify(1) == 2
    assert s.purge_expired(now=11) == 1
    assert s.list_notify() == []


def test_announce_state_persists(tmp_path):
    db = tmp_path / "state.db"
    s = Store(db)
    s.save_announce(1, AnnounceState(True, 123.0))
    s.save_announce(1, AnnounceState(False, 456.0))
    s.close()
    assert Store(db).load_announce() == {1: AnnounceState(False, 456.0)}


def test_job_alert_optout_and_readonly(tmp_path):
    db = tmp_path / "state.db"
    s = Store(db)
    assert s.job_alerts_enabled(5)
    s.set_job_alerts(5, False, 0)
    ro = Store.open_readonly(db)
    assert ro is not None and not ro.job_alerts_enabled(5)
    s.set_job_alerts(5, True, 0)
    assert s.job_alerts_enabled(5)
    assert Store.open_readonly(tmp_path / "missing.db") is None


def test_relay_dedup():
    s = Store(":memory:")
    assert not s.was_relayed("k")
    s.mark_relayed("k", 100)
    s.mark_relayed("k", 200)
    assert s.was_relayed("k")
    assert s.prune_relayed(older_than=150) == 1
