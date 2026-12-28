"""The live dashboard: one picture of every GPU, plus a short text version.

Discord can't lay out tiles and bars itself, so the bot draws a PNG with Pillow
and keeps replacing it in a single message. Building the data and drawing it are
pure functions (no Discord objects); the bot decides when to post.

"Active" and "idle" are inferred from memory and utilisation. There's no
scheduler here, so nothing is formally *allocated* to anyone.
"""

from __future__ import annotations

import io
import shutil
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import Config
from .gpu import GpuState, Snapshot
from .jobs import JobStatus
from .notify import escape_md, format_duration
from .tracker import is_fully_free

HELD_GB = 1.0  # memory above this means somebody is holding the GPU
IDLE_UTIL = 5.0  # utilisation at or below this counts as doing nothing

ACTIVE, IDLE, PARTIAL, FREE = "active", "idle", "in use", "free"
MAX_JOB_ROWS = 6
MAX_USERS_PER_TILE = 3
CONTENT_LIMIT = 2000


class IdleTracker:
    """Remembers since when each GPU has held memory without doing any work."""

    def __init__(self) -> None:
        self._since: dict[int, float] = {}

    def update(self, gpus: Iterable[GpuState], now: float) -> None:
        idle_now = {
            g.index for g in gpus if g.used_gb >= HELD_GB and g.util_pct is not None and g.util_pct <= IDLE_UTIL
        }
        self._since = {i: self._since.get(i, now) for i in idle_now}

    def idle_seconds(self, index: int, now: float) -> float | None:
        since = self._since.get(index)
        return None if since is None else max(0.0, now - since)


@dataclass(frozen=True)
class Tile:
    """What one GPU square shows."""

    gpu: GpuState
    state: str
    users: tuple[tuple[str, float | None], ...]  # (user, GB or None if unknown), largest first
    idle_s: float | None = None


@dataclass(frozen=True)
class DiskUse:
    path: str
    used: int
    total: int


@dataclass(frozen=True)
class Dashboard:
    server: str
    taken_at: float
    simulated: bool
    tiles: tuple[Tile, ...]
    jobs: tuple[tuple[str, str, str], ...]  # (job name, user, state text)
    jobs_waiting: int
    jobs_running: int
    disks: tuple[DiskUse, ...]


def users_of(gpu: GpuState) -> tuple[tuple[str, float | None], ...]:
    """Total memory per user, largest first. Unknown sizes come last."""
    totals: OrderedDict[str, float | None] = OrderedDict()
    for p in gpu.processes:
        gb = p.used_mb / 1024 if p.used_mb is not None else None
        prev = totals.get(p.user)
        totals[p.user] = gb if prev is None else prev + (gb or 0.0)
    return tuple(sorted(totals.items(), key=lambda kv: -(kv[1] if kv[1] is not None else -1.0)))


def read_disks(paths: Sequence[Path]) -> tuple[DiskUse, ...]:
    """Disk usage for the configured paths; unreadable ones are left out."""
    out = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        # free = what normal users can still write, so root-reserved space counts as used
        out.append(DiskUse(str(path), usage.total - usage.free, usage.total))
    return tuple(out)


def build_dashboard(
    cfg: Config,
    snap: Snapshot,
    idle: IdleTracker,
    statuses: Sequence[JobStatus],
    now: float,
    alive: Callable[[JobStatus], bool | None],
    disks: tuple[DiskUse, ...] = (),
) -> Dashboard:
    """Collect everything the picture needs. ``now`` is real time, used for job ages."""
    tiles = []
    for g in snap.gpus:
        idle_s = idle.idle_seconds(g.index, snap.taken_at)
        if idle_s is not None and idle_s < cfg.dashboard.idle_minutes * 60:
            idle_s = None
        if idle_s is not None:
            state = IDLE
        elif is_fully_free(g, cfg.free):
            state = FREE
        elif g.util_pct is not None and g.util_pct <= IDLE_UTIL:
            state = PARTIAL
        else:
            state = ACTIVE
        tiles.append(Tile(g, state, users_of(g), idle_s))

    active = [s for s in statuses if s.is_active and alive(s) is not False]
    waiting = sorted((s for s in active if s.state == "waiting"), key=lambda s: s.created_at)
    running = sorted((s for s in active if s.state == "running"), key=lambda s: s.started_at or s.created_at)
    rows = [(s.name, s.user, f"waiting {format_duration(now - s.created_at)}") for s in waiting]
    rows += [
        (s.name, s.user, (f"GPU {s.gpu}, " if s.gpu is not None else "") + format_duration(s.duration_s(now)))
        for s in running
    ]
    return Dashboard(
        server=cfg.server_name,
        taken_at=snap.taken_at,
        simulated=snap.source == "fake",
        tiles=tuple(tiles),
        jobs=tuple(rows),
        jobs_waiting=len(waiting),
        jobs_running=len(running),
        disks=disks,
    )


# ------------------------------------------------------------------------ text

_DOT = {ACTIVE: "🔴", PARTIAL: "🔴", IDLE: "🟡", FREE: "🟢"}


def dashboard_text(d: Dashboard) -> str:
    """Message text above the picture: readable on a phone and by screen readers.

    ``<t:…:R>`` is drawn by Discord as "2 minutes ago" and keeps counting, so
    old numbers are obvious if the bot stops.
    """
    title = f"**{escape_md(d.server)}**" + (" · SIMULATED DATA" if d.simulated else "")
    lines = [f"{title} · updated <t:{int(d.taken_at)}:R>"]
    for t in d.tiles:
        util = f"{t.gpu.util_pct:.0f}%" if t.gpu.util_pct is not None else "n/a"
        extra = f" · idle {format_duration(t.idle_s)}" if t.idle_s is not None else ""
        lines.append(f"{_DOT[t.state]} **{t.gpu.label}** {t.gpu.free_gb:.1f} GB free · util {util}{extra}")
    text = "\n".join(lines)
    return text if len(text) <= CONTENT_LIMIT else text[: CONTENT_LIMIT - 1] + "…"


def presence_text(d: Dashboard) -> str:
    """Short status shown under the bot's name (Discord's limit is 128 characters)."""
    parts = [f"GPU{t.gpu.index} " + ("free" if t.state == FREE else f"{t.gpu.free_gb:.0f}G free") for t in d.tiles]
    return " | ".join(parts)[:128]


# --------------------------------------------------------------------- picture

Colour = tuple[int, int, int]


def _hex(value: str) -> Colour:
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


@dataclass(frozen=True)
class Theme:
    page: Colour
    card: Colour
    line: Colour
    ink: Colour
    muted: Colour
    track: Colour
    bar: Colour
    warn_bg: Colour
    # state -> (outline, fill)
    states: dict[str, tuple[Colour, Colour]]


THEMES = {
    "dark": Theme(
        page=_hex("1E1F22"), card=_hex("2B2D31"), line=_hex("3F4147"), ink=_hex("F2F3F5"), muted=_hex("B5BAC1"),
        track=_hex("4A4D55"), bar=_hex("5B9DF5"), warn_bg=_hex("3A3223"),
        states={
            ACTIVE: (_hex("E5575B"), _hex("3B282B")),
            PARTIAL: (_hex("E5575B"), _hex("3B282B")),
            IDLE: (_hex("F0B232"), _hex("3A3223")),
            FREE: (_hex("2EB867"), _hex("20382B")),
        },
    ),
    "light": Theme(
        page=_hex("F5F7F9"), card=_hex("FFFFFF"), line=_hex("D9DEE4"), ink=_hex("16181C"), muted=_hex("555D68"),
        track=_hex("D3D7DD"), bar=_hex("2F7FE6"), warn_bg=_hex("FFF7DF"),
        states={
            ACTIVE: (_hex("D9363B"), _hex("FDEDED")),
            PARTIAL: (_hex("D9363B"), _hex("FDEDED")),
            IDLE: (_hex("D69A0B"), _hex("FFF7DF")),
            FREE: (_hex("1E9E52"), _hex("E8F8EE")),
        },
    ),
}

WIDTH = 760  # layout units; the PNG is SCALE times larger so text stays sharp
SCALE = 2
PAD = 20
GAP = 12


class _Canvas:
    """Pillow drawing in layout units, using Pillow's bundled font (nothing to install)."""

    def __init__(self, height: int, background: Colour) -> None:
        from PIL import Image, ImageDraw

        self.image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), background)
        self._draw = ImageDraw.Draw(self.image)
        self._fonts: dict[int, object] = {}

    def _font(self, size: int):  # type: ignore[no-untyped-def]
        from PIL import ImageFont

        if size not in self._fonts:
            self._fonts[size] = ImageFont.load_default(size * SCALE)
        return self._fonts[size]

    def width(self, text: str, size: int) -> float:
        return self._draw.textlength(text, font=self._font(size)) / SCALE

    def fit(self, text: str, size: int, max_width: float) -> str:
        """Shorten ``text`` with '...' until it fits."""
        text = text.encode("ascii", "replace").decode()  # the bundled font is Latin-only
        if self.width(text, size) <= max_width:
            return text
        while text and self.width(text + "...", size) > max_width:
            text = text[:-1]
        return text + "..."

    def text(
        self, x: float, y: float, text: str, size: int, colour: Colour,
        *, bold: bool = False, right: bool = False, max_width: float | None = None,
    ) -> None:
        text = self.fit(text, size, max_width if max_width is not None else WIDTH)
        self._draw.text(
            (x * SCALE, y * SCALE), text, font=self._font(size), fill=colour,
            anchor="ra" if right else "la", stroke_width=1 if bold else 0, stroke_fill=colour,
        )

    def box(self, x: float, y: float, w: float, h: float, fill: Colour, outline: Colour | None = None, line: int = 1) -> None:
        self._draw.rounded_rectangle(
            (x * SCALE, y * SCALE, (x + w) * SCALE - 1, (y + h) * SCALE - 1),
            radius=8 * SCALE, fill=fill, outline=outline, width=line * SCALE,
        )

    def bar(self, x: float, y: float, w: float, fraction: float, fill: Colour, track: Colour, h: float = 8) -> None:
        def part(width: float, colour: Colour) -> None:
            self._draw.rounded_rectangle(
                (x * SCALE, y * SCALE, (x + width) * SCALE - 1, (y + h) * SCALE - 1), radius=h * SCALE / 2, fill=colour
            )

        part(w, track)
        fraction = min(1.0, max(0.0, fraction))
        if fraction > 0:
            part(max(h, w * fraction), fill)


def _size(num_bytes: int) -> str:
    tb = num_bytes / 1e12
    return f"{tb:.1f} TB" if tb >= 1 else f"{num_bytes / 1e9:.0f} GB"


def render_png(d: Dashboard, theme: str = "dark") -> bytes:
    """Draw the dashboard. Everything is sized first, so any number of GPUs fits."""
    t = THEMES[theme]
    inner = WIDTH - 2 * PAD
    cols = max(1, min(4, len(d.tiles)))
    rows = -(-len(d.tiles) // cols)
    shown_users = max([1, *(min(MAX_USERS_PER_TILE, len(x.users)) for x in d.tiles)])
    tile_w = (inner - GAP * (cols - 1)) / cols
    tile_h = 128 + 22 * shown_users
    idle = [x for x in d.tiles if x.state == IDLE]
    job_rows = d.jobs[:MAX_JOB_ROWS]

    stats: list[tuple[str, str, float]] = []
    busy = sum(x.state == ACTIVE for x in d.tiles)
    used, total = sum(x.gpu.used_gb for x in d.tiles), sum(x.gpu.total_gb for x in d.tiles)
    stats.append(("Active GPUs", f"{busy} / {len(d.tiles)}", busy / len(d.tiles) if d.tiles else 0.0))
    stats.append(("GPU memory", f"{used:.1f} / {total:.1f} GB", used / total if total else 0.0))
    for disk in d.disks[:2]:
        stats.append((f"Disk {disk.path}", f"{_size(disk.used)} / {_size(disk.total)}",
                      disk.used / disk.total if disk.total else 0.0))

    y_stats = 58
    y_tiles = y_stats + 82 + GAP
    y_idle = y_tiles + rows * (tile_h + GAP)
    idle_h = 38 + 24 * len(idle) if idle else 0
    y_jobs = y_idle + (idle_h + GAP if idle else 0)
    more = len(d.jobs) - len(job_rows)
    jobs_h = 42 + 24 * max(1, len(job_rows) + (1 if more else 0))
    c = _Canvas(int(y_jobs + jobs_h + PAD), t.page)

    # header
    c.text(PAD, 18, d.server + ("  (SIMULATED)" if d.simulated else ""), 24, t.ink, bold=True, max_width=inner - 290)
    x = WIDTH - PAD
    for label, state in (("Free", FREE), ("Idle, memory held", IDLE), ("In use", ACTIVE)):
        x -= c.width(label, 15)
        c.text(x, 24, label, 15, t.muted)
        x -= 18
        c.box(x, 26, 13, 13, t.states[state][0])
        x -= 14

    # summary cards
    stat_w = (inner - GAP * (len(stats) - 1)) / len(stats)
    for i, (label, value, fraction) in enumerate(stats):
        sx = PAD + i * (stat_w + GAP)
        c.box(sx, y_stats, stat_w, 82, t.card, t.line)
        c.text(sx + 14, y_stats + 10, label, 15, t.muted, max_width=stat_w - 28)
        c.text(sx + 14, y_stats + 31, value, 20, t.ink, bold=True, max_width=stat_w - 28)
        c.bar(sx + 14, y_stats + 63, stat_w - 28, fraction, t.bar, t.track)

    # GPU tiles
    for i, tile in enumerate(d.tiles):
        g = tile.gpu
        tx = PAD + (i % cols) * (tile_w + GAP)
        ty = y_tiles + (i // cols) * (tile_h + GAP)
        edge, fill = t.states[tile.state]
        c.box(tx, ty, tile_w, tile_h, fill, edge, line=2)
        left, right, room = tx + 14, tx + tile_w - 14, tile_w - 28
        c.text(left, ty + 12, f"GPU {g.index}", 18, t.ink, bold=True)
        name_room = room - c.width(f"GPU {g.index}", 18) - 14
        c.text(right, ty + 14, g.short_name, 15, t.muted, right=True, max_width=name_room)
        util = f"{g.util_pct:.0f}%" if g.util_pct is not None else "n/a"
        c.text(left, ty + 39, util, 28, t.ink, bold=True)
        c.text(left + c.width(util, 28) + 7, ty + 50, "util", 16, t.muted)
        temp = f"{g.temp_c:.0f} C" if g.temp_c is not None else ""
        c.text(right, ty + 50, temp, 16, t.muted, right=True)
        c.bar(left, ty + 80, room, g.used_gb / g.total_gb if g.total_gb else 0.0, t.bar, t.track)
        c.text(left, ty + 95, f"{g.free_gb:.1f} GB free", 16, t.ink, bold=True, max_width=room)
        if cols <= 3:
            c.text(right, ty + 95, f"{g.used_gb:.1f} / {g.total_gb:.1f} GB", 15, t.muted, right=True)
        users = list(tile.users)
        if not users:
            c.text(left, ty + 121, "nobody", 16, t.muted)
        for n, (user, gb) in enumerate(users[:MAX_USERS_PER_TILE]):
            uy = ty + 121 + 22 * n
            hidden = len(users) - MAX_USERS_PER_TILE + 1
            if n == MAX_USERS_PER_TILE - 1 and hidden > 1:
                c.text(left, uy, f"+ {hidden} more", 16, t.muted)
                break
            size = f"{gb:.1f} GB" if gb is not None else ""
            c.text(right, uy, size, 15, t.muted, right=True)
            c.text(left, uy, user, 16, t.ink, max_width=room - c.width(size, 15) - 8)

    # idle warning
    if idle:
        edge, fill = t.states[IDLE]
        c.box(PAD, y_idle, inner, idle_h, t.warn_bg, edge)
        plural = "s" if len(idle) != 1 else ""
        c.text(PAD + 14, y_idle + 10, f"{len(idle)} idle GPU{plural} with memory held", 16, t.ink, bold=True)
        for n, tile in enumerate(idle):
            iy = y_idle + 36 + 24 * n
            who = ", ".join(u for u, _ in tile.users) or "unknown"
            held = f"{tile.gpu.used_gb:.1f} GB, idle {format_duration(tile.idle_s or 0)}"
            c.text(WIDTH - PAD - 14, iy, held, 15, t.muted, right=True)
            c.text(PAD + 14, iy, f"GPU {tile.gpu.index}   {who}", 16, t.ink, max_width=inner - 40 - c.width(held, 15))

    # jobs
    c.box(PAD, y_jobs, inner, jobs_h, t.card, t.line)
    c.text(PAD + 14, y_jobs + 11, "gpu_run.sh jobs", 16, t.ink, bold=True)
    c.text(WIDTH - PAD - 14, y_jobs + 12, f"{d.jobs_waiting} waiting, {d.jobs_running} running", 15, t.muted, right=True)
    if not job_rows:
        c.text(PAD + 14, y_jobs + 38, "No jobs waiting or running", 16, t.muted)
    for n, (name, user, state) in enumerate(job_rows):
        jy = y_jobs + 38 + 24 * n
        c.text(PAD + 14, jy, name, 16, t.ink, max_width=inner * 0.45)
        c.text(PAD + inner * 0.5, jy, user, 16, t.muted, max_width=inner * 0.2)
        c.text(WIDTH - PAD - 14, jy, state, 15, t.muted, right=True, max_width=inner * 0.27)
    if more:
        c.text(PAD + 14, y_jobs + 38 + 24 * len(job_rows), f"+ {more} more (see /jobs)", 16, t.muted)

    out = io.BytesIO()
    c.image.save(out, "PNG")  # no palette step: it costs ~10 MB of RAM to save ~35 kB
    return out.getvalue()
