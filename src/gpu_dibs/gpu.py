"""GPU readers: NVML (preferred), ``nvidia-smi`` (fallback) and a scripted fake.

Every reader returns a tuple of :class:`GpuState`. None of them creates a CUDA
context: NVML and nvidia-smi only talk to the driver's management interface,
so the bot itself uses no GPU memory.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import pwd
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

log = logging.getLogger(__name__)

MIB = 1024 * 1024
ROOT_OR_CONTAINER = "root/container"
UNKNOWN_CONTAINER = "unknown (container)"


class GpuReadError(Exception):
    """Reading GPU state failed (driver, NVML or nvidia-smi problem)."""


def short_gpu_name(name: str) -> str:
    """``NVIDIA A10`` -> ``A10``."""
    name = name.strip()
    for prefix in ("NVIDIA ", "Tesla ", "GeForce "):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name or "GPU"


@dataclass(frozen=True)
class GpuProcess:
    """One process using a GPU."""

    pid: int
    user: str
    command: str
    used_mb: float | None = None
    started_at: float | None = None

    @property
    def is_attributable(self) -> bool:
        """True if the process belongs to a real, named, non-root Linux user."""
        return self.user not in (ROOT_OR_CONTAINER, UNKNOWN_CONTAINER) and not self.user.startswith("uid ")


@dataclass(frozen=True)
class GpuState:
    """A single GPU at one point in time. Memory is in MiB, shown as GB (GiB)."""

    index: int
    name: str
    mem_total_mb: float
    mem_used_mb: float
    mem_free_mb: float
    util_pct: float | None
    temp_c: float | None
    processes: tuple[GpuProcess, ...] = ()

    @property
    def free_gb(self) -> float:
        return self.mem_free_mb / 1024

    @property
    def used_gb(self) -> float:
        return self.mem_used_mb / 1024

    @property
    def total_gb(self) -> float:
        return self.mem_total_mb / 1024

    @property
    def short_name(self) -> str:
        return short_gpu_name(self.name)

    @property
    def label(self) -> str:
        """``GPU 1 (A10)``."""
        return f"GPU {self.index} ({self.short_name})"


@dataclass(frozen=True)
class Snapshot:
    """All GPUs at one moment, plus where the data came from."""

    gpus: tuple[GpuState, ...]
    taken_at: float
    source: str


class GpuReader(Protocol):
    """Anything that can return the current GPU states."""

    source: str

    def read(self) -> tuple[GpuState, ...]: ...

    def close(self) -> None: ...


_PYTHON_RE = re.compile(r"^python[0-9.]*$")
_NOTEBOOK = ("ipykernel_launcher", "ipykernel_launcher.py")


def script_name(argv: Sequence[str]) -> str | None:
    """``["python", "-u", "/x/train.py", "--token", "s3cret"]`` -> ``train.py``.

    Returns only the script's file name or the ``-m`` module. Its folder and every
    argument are dropped, because they can hold private paths, tokens or passwords.
    None if this isn't Python running a script (for example ``python -c "..."``).
    """
    if not argv or not _PYTHON_RE.match(argv[0].rsplit("/", 1)[-1]):
        return None
    found = None
    rest = iter(argv[1:])
    for arg in rest:
        if arg in ("-W", "-X"):
            next(rest, None)  # these take a value
        elif arg.startswith(("-W", "-X", "--")):
            continue
        elif arg.startswith("-") and len(arg) > 1:
            flag = next((ch for ch in arg[1:] if ch in "cm"), None)
            if flag == "c":
                return None
            if flag == "m":
                found = arg[arg.index("m") + 1 :] or next(rest, "")
                break
        else:
            found = arg.rsplit("/", 1)[-1]
            break
    if found in _NOTEBOOK:
        return "jupyter notebook"
    if not found or found == "-":
        return None
    return re.sub(r"[^\w.+-]", "?", found)[:48]


class ProcResolver:
    """Map a PID to (Linux username, script or command name) using /proc.

    For Python jobs of real users the script name is taken from
    ``/proc/<pid>/cmdline`` by :func:`script_name`; the rest of the command line is
    thrown away at once and never stored, logged or sent. With ``scripts=False``
    the command line isn't read at all. Processes we can't attribute are labelled
    instead of raising:

    * no /proc entry (e.g. PID from another namespace) -> ``unknown (container)``
    * uid 0 -> ``root/container`` (Docker jobs usually run as root)
    * uid with no passwd entry -> ``uid 1234``
    """

    def __init__(
        self,
        proc_root: Path = Path("/proc"),
        getpwuid: Callable[[int], Any] = pwd.getpwuid,
        *,
        scripts: bool = True,
    ) -> None:
        self.scripts = scripts
        self.proc_root = proc_root
        self._getpwuid = getpwuid

    def resolve(self, pid: int) -> tuple[str, str]:
        try:
            text = (self.proc_root / str(int(pid)) / "status").read_text(errors="replace")
        except OSError:
            return UNKNOWN_CONTAINER, "?"
        name, uid = "?", None
        for line in text.splitlines():
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip() or "?"
            elif line.startswith("Uid:"):
                parts = line.split()
                if len(parts) > 1 and parts[1].isdigit():
                    uid = int(parts[1])
        if uid is None:
            return UNKNOWN_CONTAINER, name
        if uid == 0:
            return ROOT_OR_CONTAINER, name
        try:
            user = self._getpwuid(uid).pw_name
        except KeyError:
            return f"uid {uid}", name
        return user, self._script(pid) or name

    def _script(self, pid: int) -> str | None:
        if not self.scripts:
            return None
        try:
            with open(self.proc_root / str(int(pid)) / "cmdline", "rb") as fh:
                raw = fh.read(65536)
        except OSError:
            return None
        return script_name(raw.decode(errors="replace").rstrip("\0").split("\0"))

    def started_at(self, pid: int) -> float | None:
        """When the process started (Unix time), or None if unknown."""
        try:
            stat = (self.proc_root / str(int(pid)) / "stat").read_text(errors="replace")
            # the name in (...) may contain spaces; starttime is the 20th field after it
            ticks = int(stat.rsplit(")", 1)[1].split()[19])
            boot = next(
                int(line.split()[1])
                for line in (self.proc_root / "stat").read_text().splitlines()
                if line.startswith("btime ")
            )
            return boot + ticks / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError, StopIteration):
            return None


# --------------------------------------------------------------------------- NVML


class NvmlReader:
    """Read GPUs through NVML (package ``nvidia-ml-py``, imported as ``pynvml``)."""

    source = "nvml"

    def __init__(self, resolver: ProcResolver | None = None) -> None:
        try:
            import pynvml  # provided by nvidia-ml-py
        except ImportError as exc:
            raise GpuReadError("nvidia-ml-py is not installed") from exc
        self._nv = pynvml
        self._resolver = resolver or ProcResolver()
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            raise GpuReadError(f"NVML init failed: {exc}") from exc

    def read(self) -> tuple[GpuState, ...]:
        nv = self._nv
        try:
            states = []
            for i in range(nv.nvmlDeviceGetCount()):
                handle = nv.nvmlDeviceGetHandleByIndex(i)
                name = nv.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode(errors="replace")
                mem = nv.nvmlDeviceGetMemoryInfo(handle)
                util = self._optional(lambda: float(nv.nvmlDeviceGetUtilizationRates(handle).gpu))
                temp = self._optional(
                    lambda: float(nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU))
                )
                states.append(
                    GpuState(
                        index=i,
                        name=str(name),
                        mem_total_mb=mem.total / MIB,
                        mem_used_mb=mem.used / MIB,
                        mem_free_mb=mem.free / MIB,
                        util_pct=util,
                        temp_c=temp,
                        processes=self._processes(handle),
                    )
                )
            return tuple(states)
        except nv.NVMLError as exc:
            raise GpuReadError(f"NVML read failed: {exc}") from exc

    def _optional(self, fn: Callable[[], float]) -> float | None:
        try:
            return fn()
        except self._nv.NVMLError:
            return None

    def _processes(self, handle: Any) -> tuple[GpuProcess, ...]:
        nv = self._nv
        used_by_pid: dict[int, float | None] = {}
        for getter in (nv.nvmlDeviceGetComputeRunningProcesses, nv.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                plist = getter(handle)
            except nv.NVMLError:
                continue
            for p in plist:
                used = getattr(p, "usedGpuMemory", None)
                used_mb = used / MIB if isinstance(used, int) and 0 <= used < 2**60 else None
                if used_by_pid.get(p.pid) is None:
                    used_by_pid[p.pid] = used_mb
        return _build_processes(used_by_pid, self._resolver)

    def close(self) -> None:
        try:
            self._nv.nvmlShutdown()
        except Exception:  # noqa: BLE001 - shutdown errors are irrelevant
            pass


def _build_processes(used_by_pid: dict[int, float | None], resolver: ProcResolver) -> tuple[GpuProcess, ...]:
    procs = []
    for pid, used in used_by_pid.items():
        user, command = resolver.resolve(pid)
        procs.append(GpuProcess(pid, user, command, used, resolver.started_at(pid)))
    procs.sort(key=lambda p: -(p.used_mb or 0))
    return tuple(procs)


# --------------------------------------------------------------------- nvidia-smi

GPU_QUERY = (
    "index",
    "name",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "temperature.gpu",
    "uuid",
)


def _num(text: str) -> float | None:
    """Parse an nvidia-smi number; ``[N/A]`` and friends become None."""
    cleaned = text.strip().strip("[]").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_gpu_csv(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=<GPU_QUERY> --format=csv,noheader,nounits``."""
    rows = []
    for rec in csv.reader(io.StringIO(text), skipinitialspace=True):
        if not rec:
            continue
        if len(rec) != len(GPU_QUERY):
            raise GpuReadError(f"unexpected nvidia-smi output: {rec!r}")
        row = dict(zip(GPU_QUERY, (c.strip() for c in rec)))
        index = _num(row["index"])
        total, used, free = _num(row["memory.total"]), _num(row["memory.used"]), _num(row["memory.free"])
        if index is None or total is None or used is None or free is None:
            raise GpuReadError(f"nvidia-smi gave no memory numbers for GPU {row['index']}")
        rows.append(
            {
                "index": int(index),
                "name": row["name"],
                "total": total,
                "used": used,
                "free": free,
                "util": _num(row["utilization.gpu"]),
                "temp": _num(row["temperature.gpu"]),
                "uuid": row["uuid"],
            }
        )
    return rows


def parse_apps_csv(text: str) -> list[tuple[str, int, float | None]]:
    """Parse ``nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory ...``."""
    apps = []
    for rec in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(rec) != 3:
            continue
        pid = _num(rec[1])
        if pid is None:
            continue
        apps.append((rec[0].strip(), int(pid), _num(rec[2])))
    return apps


class SmiReader:
    """Read GPUs by running ``nvidia-smi`` with fixed arguments (never a shell)."""

    source = "nvidia-smi"

    def __init__(self, resolver: ProcResolver | None = None, timeout: float = 20.0) -> None:
        self._resolver = resolver or ProcResolver()
        self._timeout = timeout

    def _run(self, args: list[str]) -> str:
        binary = shutil.which("nvidia-smi")
        if not binary:
            raise GpuReadError("nvidia-smi not found on PATH")
        try:
            result = subprocess.run(
                [binary, *args], capture_output=True, text=True, timeout=self._timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GpuReadError(f"nvidia-smi failed: {exc}") from exc
        if result.returncode != 0:
            raise GpuReadError(f"nvidia-smi exited {result.returncode}: {result.stderr.strip()[:200]}")
        return result.stdout

    def read(self) -> tuple[GpuState, ...]:
        rows = parse_gpu_csv(self._run([f"--query-gpu={','.join(GPU_QUERY)}", "--format=csv,noheader,nounits"]))
        try:
            apps = parse_apps_csv(
                self._run(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
            )
        except GpuReadError as exc:
            log.debug("could not list GPU processes: %s", exc)
            apps = []
        states = []
        for row in rows:
            used_by_pid = {pid: used for uuid, pid, used in apps if uuid == row["uuid"]}
            states.append(
                GpuState(
                    index=row["index"],
                    name=row["name"],
                    mem_total_mb=row["total"],
                    mem_used_mb=row["used"],
                    mem_free_mb=row["free"],
                    util_pct=row["util"],
                    temp_c=row["temp"],
                    processes=_build_processes(used_by_pid, self._resolver),
                )
            )
        return tuple(states)

    def close(self) -> None:
        pass


class AutoReader:
    """NVML when it works, nvidia-smi otherwise; retries NVML every few minutes."""

    RETRY_NVML_S = 300.0

    def __init__(self, resolver: ProcResolver | None = None) -> None:
        self._resolver = resolver or ProcResolver()
        self._smi = SmiReader(self._resolver)
        self._nvml: NvmlReader | None = None
        self._last_nvml_try = 0.0
        self.source = "nvml"
        self._try_nvml()

    def _try_nvml(self) -> None:
        self._last_nvml_try = time.monotonic()
        try:
            self._nvml = NvmlReader(self._resolver)
        except GpuReadError as exc:
            log.warning("NVML unavailable (%s); using nvidia-smi", exc)
            self._nvml = None

    def read(self) -> tuple[GpuState, ...]:
        if self._nvml is None and time.monotonic() - self._last_nvml_try > self.RETRY_NVML_S:
            self._try_nvml()
        if self._nvml is not None:
            try:
                states = self._nvml.read()
                self.source = "nvml"
                return states
            except GpuReadError as exc:
                log.warning("%s; falling back to nvidia-smi", exc)
                self._nvml.close()
                self._nvml = None
        self.source = "nvidia-smi"
        return self._smi.read()

    def close(self) -> None:
        if self._nvml is not None:
            self._nvml.close()


# -------------------------------------------------------------------------- fake


class FakeReader:
    """Replay a scripted sequence of GPU states from JSON (for testing without a GPU).

    Format::

        {"gpus": [{"index": 0, "name": "NVIDIA L4", "total_gb": 24}],
         "steps": [
           {"repeat": 6, "note": "busy",
            "state": {"0": {"used_gb": 23, "util": 99, "temp": 70,
                            "procs": [{"pid": 101, "user": "alice", "command": "python", "used_gb": 22}]}}},
           {"repeat": 2, "error": "simulated NVML failure"}
         ]}

    Each ``read()`` consumes one poll. A GPU missing from a step's ``state`` is idle.
    After the last step the final state is repeated forever.
    """

    source = "fake"

    def __init__(self, data: dict[str, Any]) -> None:
        self._polls: list[tuple[GpuState, ...] | str] = []
        self.notes: list[str] = []
        try:
            meta = {int(g["index"]): (str(g["name"]), float(g["total_gb"])) for g in data["gpus"]}
            for step in data["steps"]:
                repeat = int(step.get("repeat", 1))
                if repeat < 1:
                    raise ValueError("repeat must be >= 1")
                if "error" in step:
                    entry: tuple[GpuState, ...] | str = str(step["error"])
                else:
                    entry = self._build(meta, step.get("state", {}))
                self._polls.extend([entry] * repeat)
                self.notes.extend([str(step.get("note", ""))] * repeat)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid fake GPU script: {exc}") from exc
        if not self._polls:
            raise ValueError("invalid fake GPU script: no steps")
        self._pos = 0

    @classmethod
    def from_file(cls, path: Path) -> FakeReader:
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _build(meta: dict[int, tuple[str, float]], state: dict[str, Any]) -> tuple[GpuState, ...]:
        unknown = {int(k) for k in state} - set(meta)
        if unknown:
            raise ValueError(f"state mentions unknown GPU(s) {sorted(unknown)}")
        gpus = []
        for index, (name, total_gb) in sorted(meta.items()):
            s = state.get(str(index), {})
            used_gb = float(s.get("used_gb", 0.4))
            if not 0 <= used_gb <= total_gb:
                raise ValueError(f"GPU {index}: used_gb must be between 0 and total_gb")
            procs = tuple(
                GpuProcess(
                    pid=int(p["pid"]),
                    user=str(p["user"]),
                    command=str(p.get("command", "python")),
                    used_mb=float(p["used_gb"]) * 1024 if "used_gb" in p else None,
                )
                for p in s.get("procs", [])
            )
            gpus.append(
                GpuState(
                    index=index,
                    name=name,
                    mem_total_mb=total_gb * 1024,
                    mem_used_mb=used_gb * 1024,
                    mem_free_mb=(total_gb - used_gb) * 1024,
                    util_pct=float(s.get("util", 0)),
                    temp_c=float(s.get("temp", 35)),
                    processes=procs,
                )
            )
        return tuple(gpus)

    @property
    def total_polls(self) -> int:
        return len(self._polls)

    @property
    def position(self) -> int:
        return self._pos

    def read(self) -> tuple[GpuState, ...]:
        entry = self._polls[min(self._pos, len(self._polls) - 1)]
        self._pos += 1
        if self._pos == len(self._polls):
            log.info("fake GPU script finished; holding the last state")
        if isinstance(entry, str):
            raise GpuReadError(entry)
        return entry

    def close(self) -> None:
        pass


def make_reader(backend: str, fake_file: Path | None = None, *, scripts: bool = True) -> GpuReader:
    """Create the reader for ``[server] gpu_backend`` (or the fake one)."""
    if fake_file is not None:
        return FakeReader.from_file(fake_file)
    resolver = ProcResolver(scripts=scripts)
    if backend == "nvml":
        return NvmlReader(resolver)
    if backend == "smi":
        return SmiReader(resolver)
    return AutoReader(resolver)
