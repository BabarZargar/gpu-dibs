"""Job status files and safe log access.

``gpu_run.sh`` calls ``gpu-dibs job ...`` which writes one small JSON file per job
into a shared folder (default ``/tmp/gpu-dibs``, mode 1777: anyone can create
files, only the owner can replace or delete them). The bot reads that folder for
``/jobs`` and to relay job alerts. Files hold only: job name, user, state, GPU,
pid, timestamps, exit code and whether the alert was already sent. No command
lines, no paths.

The bot trusts a status file only if the file's Unix owner matches the ``user``
inside it, so nobody can forge someone else's job.
"""

from __future__ import annotations

import json
import logging
import os
import pwd
import re
import stat
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
USER_RE = re.compile(r"^[a-z_][a-z0-9_.-]{0,31}\$?$")
STATES = ("waiting", "running", "finished", "crashed")
MAX_STATUS_BYTES = 4096
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


class LogPathError(ValueError):
    """A requested log path is invalid or outside the allowed folder."""


@dataclass(frozen=True)
class JobStatus:
    """Contents of one status file."""

    name: str
    user: str
    state: str
    gpu: int | None
    pid: int | None
    created_at: float
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None
    alerted: bool = False

    @property
    def event_kind(self) -> str | None:
        """Alert kind for this state (``waiting`` has none)."""
        return {"running": "job_started", "finished": "job_finished", "crashed": "job_crashed"}.get(self.state)

    @property
    def event_key(self) -> str:
        """Unique per job run and state, for relay deduplication."""
        return f"{self.user}:{self.name}:{self.created_at:.0f}:{self.state}"

    @property
    def event_time(self) -> float:
        return self.ended_at or self.started_at or self.created_at

    @property
    def is_active(self) -> bool:
        return self.state in ("waiting", "running")

    def duration_s(self, now: float) -> float | None:
        if self.started_at is None:
            return None
        return max(0.0, (self.ended_at or now) - self.started_at)

    def to_json(self) -> str:
        return json.dumps({"v": 1, **asdict(self)}, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Any) -> JobStatus:
        if not isinstance(data, dict) or data.get("v") != 1:
            raise ValueError("not a v1 status object")

        def opt_num(key: str, kind: type) -> Any:
            value = data.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
            return kind(value)

        name, user, state = data.get("name"), data.get("user"), data.get("state")
        if not isinstance(name, str) or not JOB_NAME_RE.fullmatch(name):
            raise ValueError("bad job name")
        if not isinstance(user, str) or not USER_RE.fullmatch(user):
            raise ValueError("bad user")
        if state not in STATES:
            raise ValueError("bad state")
        created = opt_num("created_at", float)
        if created is None:
            raise ValueError("created_at missing")
        return cls(
            name=name,
            user=user,
            state=state,
            gpu=opt_num("gpu", int),
            pid=opt_num("pid", int),
            created_at=created,
            started_at=opt_num("started_at", float),
            ended_at=opt_num("ended_at", float),
            exit_code=opt_num("exit_code", int),
            alerted=bool(data.get("alerted", False)),
        )


def status_path(status_dir: Path, user: str, name: str) -> Path:
    """``<status_dir>/<user>__<name>.json`` after validating both parts."""
    if not USER_RE.fullmatch(user) or not JOB_NAME_RE.fullmatch(name):
        raise ValueError(f"invalid user or job name: {user!r} {name!r}")
    return status_dir / f"{user}__{name}.json"


def ensure_status_dir(path: Path) -> list[str]:
    """Create the shared status folder (mode 1777) if missing; return warnings if it looks unsafe."""
    warnings: list[str] = []
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        path.mkdir(parents=True, exist_ok=True)
        os.chmod(path, 0o1777)
        return warnings
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        warnings.append(f"status dir {path} is not a real directory; job status is disabled")
        return warnings
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == os.getuid() and mode != 0o1777:
        os.chmod(path, 0o1777)
    elif mode & 0o1002 != 0o1002:
        warnings.append(f"status dir {path} should be mode 1777 (sticky + world-writable), is {oct(mode)}")
    return warnings


def write_status(status_dir: Path, status: JobStatus) -> Path | None:
    """Atomically write a status file. Returns None (and logs) if the folder isn't usable."""
    if not status_dir.is_dir():
        log.info("status dir %s does not exist; skipping status file", status_dir)
        return None
    final = status_path(status_dir, status.user, status.name)
    tmp = status_dir / f".{status.user}__{status.name}.{os.getpid()}.tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
        try:
            os.fchmod(fd, 0o644)
            os.write(fd, status.to_json().encode())
        finally:
            os.close(fd)
        os.replace(tmp, final)
        return final
    except OSError as exc:
        log.warning("could not write status file %s: %s", final, exc)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return None


def _uid_of(user: str) -> int | None:
    try:
        return pwd.getpwnam(user).pw_uid
    except KeyError:
        return None


def read_status(path: Path, uid_of: Callable[[str], int | None] = _uid_of) -> JobStatus | None:
    """Read and validate one status file; None if missing, malformed, oversized or forged."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_STATUS_BYTES:
            log.debug("ignoring %s: not a small regular file", path)
            return None
        raw = os.read(fd, MAX_STATUS_BYTES + 1)
    finally:
        os.close(fd)
    try:
        status = JobStatus.from_dict(json.loads(raw))
    except (ValueError, UnicodeDecodeError) as exc:
        log.debug("ignoring %s: %s", path, exc)
        return None
    if uid_of(status.user) != st.st_uid:
        log.warning("ignoring %s: file owner does not match user %r", path, status.user)
        return None
    return status


def scan_status_dir(status_dir: Path, uid_of: Callable[[str], int | None] = _uid_of) -> list[JobStatus]:
    """All valid status files in the folder, newest first."""
    try:
        entries = [p for p in status_dir.iterdir() if p.suffix == ".json" and not p.name.startswith(".")]
    except OSError:
        return []
    found = [s for s in (read_status(p, uid_of) for p in entries) if s is not None]
    found.sort(key=lambda s: s.created_at, reverse=True)
    return found


def process_alive(pid: int | None, user: str, proc_root: Path = Path("/proc")) -> bool | None:
    """True/False if we can tell whether ``pid`` still runs as ``user``; None if unknown."""
    if pid is None or not proc_root.is_dir():
        return None
    try:
        st = os.stat(proc_root / str(pid))
    except FileNotFoundError:
        return False
    except OSError:
        return None
    expected = _uid_of(user)
    return expected is None or st.st_uid == expected


def with_alerted(status: JobStatus, alerted: bool) -> JobStatus:
    return replace(status, alerted=alerted)


# ----------------------------------------------------------------------- logs


def safe_log_path(log_dir: Path, job_name: str) -> Path:
    """Return ``<log_dir>/<job_name>.log`` only if it stays inside ``log_dir``.

    Rejects bad names (``..``, slashes, NUL...) and symlinks that point outside.
    """
    if not isinstance(job_name, str) or not JOB_NAME_RE.fullmatch(job_name):
        raise LogPathError("invalid job name")
    if not log_dir.is_absolute():
        raise LogPathError("log dir must be absolute")
    base = log_dir.resolve()
    candidate = (base / f"{job_name}.log").resolve()  # follows symlinks
    if not candidate.is_relative_to(base):
        raise LogPathError("log path escapes the allowed folder")
    return candidate


def clean_log_line(line: str) -> str:
    """Drop ANSI colours and keep only the last ``\\r`` segment (progress bars)."""
    line = ANSI_RE.sub("", line)
    if "\r" in line:
        parts = [p for p in line.split("\r") if p.strip()]
        line = parts[-1] if parts else ""
    return line.rstrip()


def tail_lines(path: Path, n: int, max_bytes: int = 65536) -> list[str]:
    """Last ``n`` non-empty, cleaned lines of a text file (reads at most ``max_bytes``)."""
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - max_bytes))
        data = fh.read()
    text = data.decode("utf-8", errors="replace")
    lines = [clean_log_line(line) for line in text.split("\n")]
    if size > max_bytes and lines:
        lines = lines[1:]  # first line is probably cut in half
    lines = [line for line in lines if line]
    return lines[-n:]


# gpu_run.sh's own lines ("command: ...", "-> running ... log: /path", "finished with exit
# code N") can reveal paths and full command lines; keep them out of team-visible crash alerts.
RUNNER_LINE_RE = re.compile(
    r"^(command: |\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\] (GPU \d+ is free -> running|finished with exit code))"
)


def crash_tail(lines: list[str] | tuple[str, ...], n: int) -> list[str]:
    """Last ``n`` lines of a job log for a crash alert, without gpu_run.sh's bookkeeping lines."""
    return [line for line in lines if not RUNNER_LINE_RE.match(line)][-n:]


@dataclass(frozen=True)
class LogTail:
    """Result of reading a log: lines, or a human-readable reason why not."""

    lines: tuple[str, ...] = ()
    error: str | None = None


def read_log_tail(log_dir: Path, job_name: str, n: int) -> LogTail:
    """Safe wrapper used by the bot: validates the path and never raises."""
    try:
        path = safe_log_path(log_dir, job_name)
    except LogPathError as exc:
        return LogTail(error=f"invalid log path ({exc})")
    try:
        return LogTail(lines=tuple(tail_lines(path, n)))
    except FileNotFoundError:
        return LogTail(error="no log file found")
    except PermissionError:
        return LogTail(error="log not readable by the bot")
    except OSError as exc:
        return LogTail(error=f"could not read log ({exc.strerror})")


def recent_logs(log_dir: Path, limit: int) -> list[str]:
    """Job names of the most recently modified ``*.log`` files in ``log_dir``."""
    try:
        logs = [p for p in log_dir.iterdir() if p.suffix == ".log" and JOB_NAME_RE.fullmatch(p.stem)]
        logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    return [p.stem for p in logs[:limit]]
