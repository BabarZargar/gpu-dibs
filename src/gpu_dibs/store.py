"""Small SQLite store: /notify requests, announce state, job-alert opt-outs, relay dedup.

SQLite is in the standard library, survives restarts, and copes with the bot and
the job hook touching the file at the same time (WAL mode). The file is created
with mode 600 because it holds Discord user IDs.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Sequence

from .dashboard import DAY_SLOTS, SLOT_S, WEEK_S, Usage, holders, is_person
from .gpu import GpuState
from .tracker import AnnounceState, NotifyRequest

SCHEMA = """
CREATE TABLE IF NOT EXISTS notify_requests (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    discord_id  INTEGER NOT NULL,
    channel_id  INTEGER NOT NULL,
    gb          REAL    NOT NULL,
    gpu         INTEGER,
    max_util    REAL,
    dm          INTEGER NOT NULL DEFAULT 0,
    created_at  REAL    NOT NULL,
    expires_at  REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS announce_state (
    gpu_index       INTEGER PRIMARY KEY,
    announced_free  INTEGER NOT NULL,
    last_free_at    REAL
);
CREATE TABLE IF NOT EXISTS job_alert_optout (
    discord_id  INTEGER PRIMARY KEY,
    since       REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS relayed_events (
    key  TEXT PRIMARY KEY,
    at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS dashboard_message (
    channel_id  INTEGER PRIMARY KEY,
    message_id  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS usage_slots (
    slot     INTEGER NOT NULL,  -- half hours since 1970
    gpu      INTEGER NOT NULL,
    user     TEXT    NOT NULL,  -- '' = time this GPU was watched at all
    seconds  REAL    NOT NULL,
    PRIMARY KEY (slot, gpu, user)
);
CREATE TABLE IF NOT EXISTS usage_holds (
    gpu        INTEGER NOT NULL,
    user       TEXT    NOT NULL,  -- '' = nobody
    since      REAL    NOT NULL,
    last_seen  REAL    NOT NULL,
    PRIMARY KEY (gpu, user)
);
CREATE TABLE IF NOT EXISTS user_colours (
    user  TEXT PRIMARY KEY,
    n     INTEGER NOT NULL
);
"""

_NOTIFY_COLS = "id, discord_id, channel_id, gb, gpu, max_util, dm, created_at, expires_at"


class Store:
    """Thin wrapper around one SQLite connection. Use ``":memory:"`` in tests."""

    def __init__(self, path: Path | str, *, readonly: bool = False) -> None:
        self.path = str(path)
        if readonly:
            self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=5)
        else:
            if self.path != ":memory:":
                p = Path(self.path)
                p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if not p.exists():
                    os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600))
            self._db = sqlite3.connect(self.path, timeout=10)
            if self.path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
            self._db.commit()

    @classmethod
    def open_readonly(cls, path: Path) -> Store | None:
        """Open an existing store read-only, or return None if it isn't readable."""
        if not Path(path).is_file():
            return None
        try:
            store = cls(path, readonly=True)
            store._db.execute("SELECT 1 FROM job_alert_optout LIMIT 1")
            return store
        except sqlite3.Error:
            return None

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------- notify requests

    def add_notify(
        self,
        *,
        discord_id: int,
        channel_id: int,
        gb: float,
        gpu: int | None,
        max_util: float | None,
        dm: bool,
        now: float,
        ttl_s: float,
    ) -> NotifyRequest:
        cur = self._db.execute(
            "INSERT INTO notify_requests (discord_id, channel_id, gb, gpu, max_util, dm, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (discord_id, channel_id, gb, gpu, max_util, int(dm), now, now + ttl_s),
        )
        self._db.commit()
        assert cur.lastrowid is not None
        return NotifyRequest(
            id=cur.lastrowid,
            discord_id=discord_id,
            channel_id=channel_id,
            gb=gb,
            gpu=gpu,
            max_util=max_util,
            dm=dm,
            created_at=now,
            expires_at=now + ttl_s,
        )

    def list_notify(self, discord_id: int | None = None) -> list[NotifyRequest]:
        if discord_id is None:
            rows = self._db.execute(f"SELECT {_NOTIFY_COLS} FROM notify_requests ORDER BY id").fetchall()
        else:
            rows = self._db.execute(
                f"SELECT {_NOTIFY_COLS} FROM notify_requests WHERE discord_id = ? ORDER BY id", (discord_id,)
            ).fetchall()
        return [
            NotifyRequest(
                id=r[0],
                discord_id=r[1],
                channel_id=r[2],
                gb=r[3],
                gpu=r[4],
                max_util=r[5],
                dm=bool(r[6]),
                created_at=r[7],
                expires_at=r[8],
            )
            for r in rows
        ]

    def count_notify(self, discord_id: int) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM notify_requests WHERE discord_id = ?", (discord_id,)).fetchone()
        return int(row[0])

    def delete_notify(self, request_id: int) -> bool:
        cur = self._db.execute("DELETE FROM notify_requests WHERE id = ?", (request_id,))
        self._db.commit()
        return cur.rowcount > 0

    def cancel_notify(self, discord_id: int) -> int:
        cur = self._db.execute("DELETE FROM notify_requests WHERE discord_id = ?", (discord_id,))
        self._db.commit()
        return cur.rowcount

    def purge_expired(self, now: float) -> int:
        cur = self._db.execute("DELETE FROM notify_requests WHERE expires_at <= ?", (now,))
        self._db.commit()
        return cur.rowcount

    # -------------------------------------------------------------- announce state

    def load_announce(self) -> dict[int, AnnounceState]:
        rows = self._db.execute("SELECT gpu_index, announced_free, last_free_at FROM announce_state").fetchall()
        return {r[0]: AnnounceState(announced_free=bool(r[1]), last_free_at=r[2]) for r in rows}

    def save_announce(self, gpu_index: int, state: AnnounceState) -> None:
        self._db.execute(
            "INSERT INTO announce_state (gpu_index, announced_free, last_free_at) VALUES (?, ?, ?)"
            " ON CONFLICT(gpu_index) DO UPDATE SET announced_free = excluded.announced_free,"
            " last_free_at = excluded.last_free_at",
            (gpu_index, int(state.announced_free), state.last_free_at),
        )
        self._db.commit()

    # ------------------------------------------------------------ job alert opt-out

    def set_job_alerts(self, discord_id: int, enabled: bool, now: float) -> None:
        if enabled:
            self._db.execute("DELETE FROM job_alert_optout WHERE discord_id = ?", (discord_id,))
        else:
            self._db.execute(
                "INSERT OR REPLACE INTO job_alert_optout (discord_id, since) VALUES (?, ?)", (discord_id, now)
            )
        self._db.commit()

    def job_alerts_enabled(self, discord_id: int) -> bool:
        row = self._db.execute("SELECT 1 FROM job_alert_optout WHERE discord_id = ?", (discord_id,)).fetchone()
        return row is None

    # ----------------------------------------------------------- dashboard message

    def dashboard_message(self, channel_id: int) -> int | None:
        row = self._db.execute(
            "SELECT message_id FROM dashboard_message WHERE channel_id = ?", (channel_id,)
        ).fetchone()
        return int(row[0]) if row else None

    def save_dashboard_message(self, channel_id: int, message_id: int) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO dashboard_message (channel_id, message_id) VALUES (?, ?)", (channel_id, message_id)
        )
        self._db.commit()

    # --------------------------------------------------------------- usage history

    def record_usage(self, gpus: Sequence[GpuState], now: float, elapsed: float) -> None:
        """Add ``elapsed`` seconds of the current holders to the history.

        People sharing a GPU share its time in proportion to their memory, so a
        GPU never gives out more than one GPU hour per hour.
        """
        slot = int(now // SLOT_S)
        for g in gpus:
            who = holders(g)
            total = sum(gb for _, gb in who)
            shares = [("", elapsed), *((user, elapsed * gb / total) for user, gb in who)]
            if elapsed > 0:
                self._db.executemany(
                    "INSERT INTO usage_slots (slot, gpu, user, seconds) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(slot, gpu, user) DO UPDATE SET seconds = seconds + excluded.seconds",
                    [(slot, g.index, user, s) for user, s in shares],
                )
            present = [user for user, _ in who] or [""]
            for user in present:
                self._db.execute(
                    "INSERT INTO usage_holds (gpu, user, since, last_seen) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(gpu, user) DO UPDATE SET last_seen = excluded.last_seen,"
                    # a bot restart is fine; after a longer gap we can't know, so start again
                    " since = CASE WHEN excluded.last_seen - last_seen > 600 THEN excluded.since ELSE since END",
                    (g.index, user, now, now),
                )
                if user and is_person(user):
                    self._db.execute(
                        "INSERT OR IGNORE INTO user_colours (user, n) SELECT ?, COUNT(*) FROM user_colours", (user,)
                    )
            marks = ",".join("?" * len(present))
            self._db.execute(f"DELETE FROM usage_holds WHERE gpu = ? AND user NOT IN ({marks})", (g.index, *present))
        self._db.execute("DELETE FROM usage_slots WHERE slot < ?", (slot - WEEK_S // SLOT_S,))
        self._db.commit()

    def load_usage(self, now: float) -> Usage:
        """History for the dashboard: 24 h per GPU, GPU hours for 7 days, current holds, colours."""
        newest = int(now // SLOT_S)
        first = newest - DAY_SLOTS + 1
        by_slot: dict[tuple[int, int], dict[str, float]] = {}
        for slot, gpu, user, seconds in self._db.execute(
            "SELECT slot, gpu, user, seconds FROM usage_slots WHERE slot BETWEEN ? AND ?", (first, newest)
        ):
            by_slot.setdefault((gpu, slot), {})[user] = seconds

        def main_user(gpu: int, slot: int) -> str | None:
            seen = dict(by_slot.get((gpu, slot), {}))
            watched = seen.pop("", 0.0)
            if not watched:
                return None
            return max(seen, key=lambda u: seen[u]) if sum(seen.values()) > watched / 2 else ""

        day = {gpu: [main_user(gpu, s) for s in range(first, newest + 1)] for gpu in {g for g, _ in by_slot}}
        hours = self._db.execute(
            "SELECT user, SUM(seconds) / 3600 FROM usage_slots WHERE user != '' AND slot > ?"
            " GROUP BY user ORDER BY 2 DESC, 1",
            (newest - WEEK_S // SLOT_S,),
        ).fetchall()
        return Usage(
            day=day,
            hours=[(u, h) for u, h in hours if is_person(u)],
            since={(g, u): t for g, u, t in self._db.execute("SELECT gpu, user, since FROM usage_holds")},
            colours=dict(self._db.execute("SELECT user, n FROM user_colours")),
        )

    # ------------------------------------------------------------------ relay dedup

    def was_relayed(self, key: str) -> bool:
        return self._db.execute("SELECT 1 FROM relayed_events WHERE key = ?", (key,)).fetchone() is not None

    def mark_relayed(self, key: str, now: float) -> None:
        self._db.execute("INSERT OR IGNORE INTO relayed_events (key, at) VALUES (?, ?)", (key, now))
        self._db.commit()

    def prune_relayed(self, older_than: float) -> int:
        cur = self._db.execute("DELETE FROM relayed_events WHERE at < ?", (older_than,))
        self._db.commit()
        return cur.rowcount
