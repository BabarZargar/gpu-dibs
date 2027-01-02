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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .config import Config
from .gpu import ROOT_OR_CONTAINER, UNKNOWN_CONTAINER, GpuState, Snapshot
from .jobs import JobStatus
from .notify import escape_md
from .tracker import is_fully_free

HELD_GB = 1.0  # a GPU with less memory in use than this can't be "idle but held"
HOLDER_GB = 0.5  # below this it's the driver or a login screen, not somebody's job
SLOT_S = 1800  # history is kept in half-hour slots...
DAY_SLOTS = 48  # ...and the pins show the last 48 of them
WEEK_S = 7 * 86400
IDLE_UTIL = 5.0  # utilisation at or below this counts as doing nothing

ACTIVE, IDLE, FREE = "in use", "idle", "free"
CONTAINER = "container"
MAX_PEOPLE = 8  # rows under the cards
MAX_JOBS = 6
MAX_CARDS = 16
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
class Usage:
    """Recorded history (see ``Store.load_usage``). Empty until the bot has run for a while."""

    # GPU -> one entry per half hour, oldest first: a user, "" for free, None for not recorded
    day: Mapping[int, Sequence[str | None]] = field(default_factory=dict)
    hours: Sequence[tuple[str, float]] = ()  # (user, GPU hours in the last 7 days), most first
    since: Mapping[tuple[int, str], float] = field(default_factory=dict)  # (GPU, user or "" for free) -> start
    colours: Mapping[str, int] = field(default_factory=dict)  # user -> palette number, never changes


@dataclass(frozen=True)
class Tile:
    """What one GPU card shows."""

    gpu: GpuState
    state: str
    holders: tuple[tuple[str, float], ...]  # (user, GB), largest first
    idle_s: float | None = None
    held_s: float | None = None  # how long the main holder has had it, or how long it's been free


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
    usage: Usage = Usage()
    show_hours: bool = True


def span(seconds: float) -> str:
    """``5400`` -> ``1 h``. One unit is enough at a glance."""
    minutes = int(max(0.0, seconds) // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h" if minutes < 48 * 60 else f"{minutes // 1440} days"


def holders(gpu: GpuState) -> tuple[tuple[str, float], ...]:
    """Who holds this GPU's memory, in GB, largest first.

    Containers are merged under one name. Memory of processes whose size the
    driver doesn't report is taken from what's left unexplained. Tiny users
    (a login screen, the driver) are left out.
    """
    sizes: dict[str, float] = {}
    unsized: set[str] = set()
    for p in gpu.processes:
        user = CONTAINER if p.user in (ROOT_OR_CONTAINER, UNKNOWN_CONTAINER) else p.user
        if p.used_mb is None:
            unsized.add(user)
        else:
            sizes[user] = sizes.get(user, 0.0) + p.used_mb / 1024
    left = max(0.0, gpu.used_gb - sum(sizes.values()))
    for user in unsized:
        sizes[user] = sizes.get(user, 0.0) + left / len(unsized)
    return tuple(sorted(((u, gb) for u, gb in sizes.items() if gb >= HOLDER_GB), key=lambda kv: (-kv[1], kv[0])))


def is_person(user: str) -> bool:
    return user != CONTAINER and not user.startswith("uid ")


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


def gpu_jobs(tiles: Iterable[Tile]) -> list[tuple[str, str, int, float | None]]:
    """What people are running, seen from the GPUs: (script, user, GPU, start time).

    This covers everybody, however they started their job. Several processes of one
    script on one GPU are one job. Containers are left out: we can't see inside.
    """
    out = []
    for t in tiles:
        people = {u for u, _ in t.holders if is_person(u)}
        found: dict[tuple[str, str], tuple[float, float | None]] = {}
        for p in t.gpu.processes:
            if p.user not in people:
                continue
            gb, began = found.get((p.command, p.user), (0.0, None))
            starts = [x for x in (began, p.started_at) if x is not None]
            size = p.used_mb / 1024 if p.used_mb is not None else HOLDER_GB  # unknown size: show it
            found[(p.command, p.user)] = (gb + size, min(starts, default=None))
        big = sorted(((k, v) for k, v in found.items() if v[0] >= HOLDER_GB), key=lambda kv: -kv[1][0])
        out += [(name, user, t.gpu.index, began) for (name, user), (_, began) in big]
    return out


def build_dashboard(
    cfg: Config,
    snap: Snapshot,
    idle: IdleTracker,
    statuses: Sequence[JobStatus],
    now: float,
    alive: Callable[[JobStatus], bool | None],
    disks: tuple[DiskUse, ...] = (),
    usage: Usage = Usage(),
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
        else:
            state = ACTIVE
        who = holders(g)
        start = usage.since.get((g.index, who[0][0] if who else ""))
        if who:  # a process can be older than our records, e.g. right after installing
            began = [p.started_at for p in g.processes if p.user == who[0][0] and p.started_at is not None]
            start = min([*began, *([start] if start is not None else [])], default=None)
        held_s = None if start is None else max(0.0, snap.taken_at - start)
        tiles.append(Tile(g, state, who, idle_s, held_s))

    # People without a recorded colour yet still need different ones.
    colours = dict(usage.colours)
    for user in [u for t in tiles for u, _ in t.holders] + [s.user for s in statuses]:
        if is_person(user):
            colours.setdefault(user, len(colours))
    usage = replace(usage, colours=colours)

    active = [s for s in statuses if s.is_active and alive(s) is not False]
    waiting = sorted((s for s in active if s.state == "waiting"), key=lambda s: s.created_at)
    running = gpu_jobs(tiles)
    rows = [(s.name, s.user, f"waiting {span(now - s.created_at)}") for s in waiting]
    for name, user, gpu, began_at in running:
        rows.append((name, user, f"GPU {gpu}" + (f", {span(snap.taken_at - began_at)}" if began_at is not None else "")))
    return Dashboard(
        server=cfg.server_name,
        taken_at=snap.taken_at,
        simulated=snap.source == "fake",
        tiles=tuple(tiles),
        jobs=tuple(rows),
        jobs_waiting=len(waiting),
        jobs_running=len(running),
        disks=disks,
        usage=usage,
        show_hours=cfg.dashboard.show_hours,
    )


# ------------------------------------------------------------------------ text

_DOT = {ACTIVE: "🔴", IDLE: "🟡", FREE: "🟢"}


def dashboard_text(d: Dashboard) -> str:
    """Message text above the picture: readable on a phone and by screen readers.

    ``<t:…:R>`` is drawn by Discord as "2 minutes ago" and keeps counting, so
    old numbers are obvious if the bot stops.
    """
    title = f"**{escape_md(d.server)}**" + (" · SIMULATED DATA" if d.simulated else "")
    lines = [f"{title} · updated <t:{int(d.taken_at)}:R>"]
    for t in d.tiles:
        util = f"{t.gpu.util_pct:.0f}%" if t.gpu.util_pct is not None else "n/a"
        extra = f" · idle {span(t.idle_s)}" if t.idle_s is not None else ""
        lines.append(f"{_DOT[t.state]} **{t.gpu.label}** {t.gpu.free_gb:.1f} GB free · util {util}{extra}")
    text = "\n".join(lines)
    return text if len(text) <= CONTENT_LIMIT else text[: CONTENT_LIMIT - 1] + "…"


def presence_text(d: Dashboard) -> str:
    """Short status shown under the bot's name (Discord's limit is 128 characters)."""
    parts = [f"GPU{t.gpu.index} " + ("free" if t.state == FREE else f"{t.gpu.free_gb:.0f}G free") for t in d.tiles]
    return " | ".join(parts)[:128]


def headline(d: Dashboard) -> str:
    """The answer to "can I run something now?" in one line."""
    n = len(d.tiles)
    if not n:
        return "No GPUs found"
    free = [t.gpu.index for t in d.tiles if t.state == FREE]
    everything = "The GPU is" if n == 1 else "Both GPUs are" if n == 2 else f"All {n} GPUs are"
    if len(free) == n:
        return f"{everything} free"
    if free:
        return f"GPU {free[0]} is free" if len(free) == 1 else f"{len(free)} GPUs are free"
    best = max(d.tiles, key=lambda t: t.gpu.free_gb)
    if best.gpu.free_gb >= 1:
        return f"{int(best.gpu.free_gb)} GB free on GPU {best.gpu.index}"  # rounded down: never promise too much
    return f"{everything} full"


# --------------------------------------------------------------------- picture
#
# Each GPU is drawn as the card it is: memory chips on a green board, with the
# gold edge connector showing the last 24 hours. One colour per person throughout.

Colour = tuple[int, int, int]


def _hex(value: str) -> Colour:
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


BOARD, CARD, TRACE, EMPTY = _hex("0B2621"), _hex("154239"), _hex("2C6155"), _hex("0F332C")
SILK, DIM, GOLD, GREY = _hex("F3F4EA"), _hex("A9C4B8"), _hex("E3BC62"), _hex("8FA39B")
IDLE_INK, ALERT = _hex("FFD98A"), _hex("FF9B73")
PEOPLE = tuple(map(_hex, ("FF8F78", "7FC8F8", "CDA9F7", "F59BC6", "8FE0C0", "7D97F5", "BBDC6C", "D957D0", "1FB8B0", "E04F4F")))
DISK_ALERT = 0.9

WIDTH = 760  # layout units
DRAW = 3  # drawn at 3x, then halved, which smooths the edges
PAD = 20


class _Canvas:
    """Pillow drawing in layout units, using Pillow's bundled font (nothing to install)."""

    def __init__(self, height: int) -> None:
        from PIL import Image, ImageDraw

        self.image = Image.new("RGB", (WIDTH * DRAW, height * DRAW), BOARD)
        self._draw = ImageDraw.Draw(self.image)
        self._fonts: dict[int, object] = {}

    def _font(self, size: int):  # type: ignore[no-untyped-def]
        from PIL import ImageFont

        if size not in self._fonts:
            self._fonts[size] = ImageFont.load_default(size * DRAW)
        return self._fonts[size]

    def width(self, text: str, size: int) -> float:
        return self._draw.textlength(text, font=self._font(size)) / DRAW

    def text(
        self, x: float, y: float, text: str, size: int, colour: Colour = SILK,
        *, bold: bool = False, right: bool = False, room: float = WIDTH,
    ) -> None:
        """``y`` is the baseline. Text that doesn't fit in ``room`` ends in '...'."""
        text = text.encode("ascii", "replace").decode()  # the bundled font is Latin-only
        if self.width(text, size) > room:
            while text and self.width(text + "...", size) > room:
                text = text[:-1]
            text += "..."
        self._draw.text(
            (x * DRAW, y * DRAW), text, font=self._font(size), fill=colour,
            anchor="rs" if right else "ls", stroke_width=1 if bold else 0, stroke_fill=colour,
        )

    def box(
        self, x: float, y: float, w: float, h: float, fill: Colour, radius: float = 0,
        outline: Colour | None = None, line: float = 0, corners: tuple[bool, bool, bool, bool] | None = None,
    ) -> None:
        x0, y0 = x * DRAW, y * DRAW
        self._draw.rounded_rectangle(
            (x0, y0, max(x0, (x + w) * DRAW - 1), max(y0, (y + h) * DRAW - 1)),
            radius * DRAW, fill=fill, outline=outline, width=int(line * DRAW), corners=corners,
        )


def _draw_card(c: _Canvas, t: Tile, d: Dashboard, x: float, y: float, w: float, body: float, compact: bool) -> None:
    g = t.gpu
    left, right, room = x + 16, x + w - 16, w - 32
    if compact:
        left, right, room = x + 12, x + w - 12, w - 24
    free = t.state == FREE

    def colour(user: str) -> Colour:
        return PEOPLE[d.usage.colours.get(user, 0) % len(PEOPLE)] if is_person(user) else GREY

    c.box(x, y, w, body, CARD, 9, GOLD if free else TRACE, 2 if free else 1.2)

    # title and state
    title = f"GPU {g.index}"
    if free:
        label = "Free" if compact else "Up for grabs"
    elif t.state == IDLE:
        label = f"Idle {span(t.idle_s or 0)}"
    else:
        label = "In use"
    label_w = c.width(label, 15)
    c.text(left, y + 28, title, 17)
    if not compact:
        name_x = left + c.width(title, 17) + 8
        c.text(name_x, y + 28, g.short_name, 17, DIM, room=right - label_w - 34 - name_x)
    if free:
        c.box(right - label_w - 20, y + 10, label_w + 20, 26, GOLD, 13)
        c.text(right - 10, y + 28, label, 15, BOARD, right=True)
    else:
        c.text(right, y + 28, label, 15, IDLE_INK if t.state == IDLE else DIM, right=True)

    # memory used is the big number, because the bar right below it shows the same thing
    big, unit, base = (30, 15, y + 66) if compact else (42, 19, y + 78)
    amount = f"{g.used_gb:.0f}" if compact else f"{g.used_gb:.1f}"
    total = f"/ {g.total_gb:.0f} GB" if compact else f"of {g.total_gb:.1f} GB"
    total_x = left + c.width(amount, big) + (5 if compact else 8)
    c.text(left, base, amount, big, bold=True)
    c.text(total_x, base, total, unit)
    if g.temp_c is not None:
        temp, size = f"{g.temp_c:.0f} C", 15 if compact else 17
        if total_x + c.width(total, unit) + 6 <= right - c.width(temp, size):  # never overlap
            c.text(right, base, temp, size, DIM, right=True)

    # memory chips: one per GB (more on big cards), filled by whoever holds them
    chip_y, chip_h = (y + 78, 22) if compact else (y + 94, 34)
    c.box(left, chip_y, room, chip_h, EMPTY)
    if g.total_gb > 0:
        per_gb = room / g.total_gb
        rest = max(0.0, g.used_gb - sum(gb for _, gb in t.holders))
        px = left
        for fill, gb in [*((colour(u), gb) for u, gb in t.holders), (GREY, rest)]:
            width = min(gb * per_gb, left + room - px)
            if width > 0.3:
                c.box(px, chip_y, width, chip_h, fill)
                px += width
        step = next((n for n in (1, 2, 4, 8, 16) if n * per_gb >= 6), 32)
        for gb in range(step, int(g.total_gb) + 1, step):
            if gb < g.total_gb:
                c.box(left + gb * per_gb - 1, chip_y, 2, chip_h, CARD)

    free_y = y + (121 if compact else 151)
    c.text(left, free_y, f"{g.free_gb:.1f} GB free", 16, bold=True)
    util = f"{g.util_pct:.0f}% util" if g.util_pct is not None else "util n/a"
    c.text(right, free_y, util, 15 if compact else 16, right=True)

    # who
    name_y = y + (146 if compact else 177)
    if not t.holders:
        c.text(left, name_y, "Nobody" if compact else "Nobody is using it", 16, DIM)
    lx = left
    for i, (user, gb) in enumerate(t.holders):
        size = f"{gb:.0f} GB" if gb >= 1 else "under 1 GB"
        text = user if compact else f"{user} {size}"
        more = len(t.holders) - i
        reserve = c.width(f"+{more - 1}", 16) + 14 if more > 1 else 0
        if i and lx + 15 + c.width(text, 16) + reserve > right:
            c.text(lx, name_y, f"+{more}", 16, DIM)
            break
        c.box(lx, name_y - 10, 10, 10, colour(user), 2)
        c.text(lx + 15, name_y, text, 16, room=right - lx - 15 - reserve)
        lx += 15 + min(c.width(text, 16), right - lx - 15 - reserve) + 14
    if not compact and t.held_s is not None:
        if t.holders:
            note = f"{t.holders[0][0]} has held it for {span(t.held_s)}"
        else:
            note = f"Unused for {span(t.held_s)}"
        c.text(left, y + body - 12, note, 15, DIM, room=room)

    # edge connector: one pin per half hour
    pin_w = room / DAY_SLOTS
    c.box(left - 6, y + body - 1, room + 12, 25, TRACE, 3, corners=(False, False, True, True))
    day = d.usage.day.get(g.index) or [None] * DAY_SLOTS
    for i, user in enumerate(day):
        pin = EMPTY if user is None else GOLD if user == "" else colour(user)
        c.box(left + i * pin_w + pin_w * 0.12, y + body + 2, pin_w * 0.76, 19, pin, 1)


def render_png(d: Dashboard) -> bytes:
    """Draw the dashboard. Landscape for two GPUs, because Discord limits the height it shows."""
    inner = WIDTH - 2 * PAD
    tiles = d.tiles[:MAX_CARDS]
    hidden = len(d.tiles) - len(tiles)
    compact = len(tiles) > 4
    cols = 4 if compact else max(1, min(2, len(tiles)))
    gap = 12 if compact else 16
    card_w = (inner - gap * (cols - 1)) / cols
    body = 160 if compact else 214
    row_h = body + 30 + gap
    y_cards = 62
    y_cap = y_cards + -(-len(tiles) // cols) * row_h + 10
    y_low = y_cap + 22
    everyone = [(u, h) for u, h in d.usage.hours if h >= 0.1] if d.show_hours else []
    people = everyone[:MAX_PEOPLE]
    more_people = len(everyone) - len(people)
    jobs = d.jobs[:MAX_JOBS]
    more_jobs = len(d.jobs) - len(jobs)
    rows = max(1, len(people) + (1 if more_people else 0), len(jobs) + (1 if more_jobs else 0))
    c = _Canvas(int(y_low + 32 + 24 * rows + 6))

    # headline, and the fullest disks on the right
    disk_x = WIDTH - PAD
    for disk in sorted((x for x in d.disks if x.total), key=lambda x: -x.used / x.total)[:2]:
        share = disk.used / disk.total
        text = f"{disk.path} is {share * 100:.0f}% full"
        c.text(disk_x, 39, text, 16, ALERT if share >= DISK_ALERT else DIM, right=True, room=220)
        disk_x -= min(220, c.width(text, 16)) + 20
    title = headline(d) + (" (simulated)" if d.simulated else "")
    c.text(PAD, 40, title, 25, bold=True, room=disk_x - PAD)

    for i, tile in enumerate(tiles):
        _draw_card(c, tile, d, PAD + (i % cols) * (card_w + gap), y_cards + (i // cols) * row_h, card_w, body, compact)

    caption = "Pins show the last 24 hours, newest on the right. Gold means free."
    if hidden:
        caption = f"{hidden} more GPUs in /status. " + caption
    c.text(WIDTH / 2 + c.width(caption, 15) / 2, y_cap, caption, 15, DIM, right=True)

    # GPU hours per person
    half = (inner - 16) / 2
    if d.show_hours:
        c.text(PAD, y_low + 18, "GPU hours this week", 17, bold=True)
        if not people:
            c.text(PAD, y_low + 44, "No usage recorded yet", 16, DIM)
        for i, (user, hours) in enumerate(people):
            y = y_low + 44 + 24 * i
            fill = PEOPLE[d.usage.colours.get(user, 0) % len(PEOPLE)]
            c.text(PAD, y, user, 16, room=112)
            c.box(PAD + 122, y - 11, max(3, (half - 122 - 56) * hours / people[0][1]), 11, fill, 2)
            c.text(PAD + half, y, f"{hours:.0f} h" if hours >= 10 else f"{hours:.1f} h", 16, right=True)

        if more_people:
            c.text(PAD, y_low + 44 + 24 * len(people), f"{more_people} more", 16, DIM)

    # jobs
    x = PAD + half + 16 if d.show_hours else PAD
    end = WIDTH - PAD
    c.text(x, y_low + 18, "Jobs", 17, bold=True)
    if not jobs:
        c.text(x, y_low + 44, "Nothing waiting or running", 16, DIM)
    else:
        c.text(end, y_low + 18, f"{d.jobs_waiting} waiting, {d.jobs_running} running", 15, DIM, right=True)
    for i, (name, user, state) in enumerate(jobs):
        y = y_low + 44 + 24 * i
        known = user in d.usage.colours
        c.box(x, y - 10, 10, 10, PEOPLE[d.usage.colours[user] % len(PEOPLE)] if known else GREY, 2)
        # the GPU and time always fit; a long job or user name is shortened instead
        state = f", {state}"
        room = end - x - 28 - c.width(state, 15)
        user_w = min(c.width(user, 15), max(room * 0.45, room - c.width(name, 16)))
        c.text(end, y, state, 15, DIM, right=True)
        c.text(end - c.width(state, 15), y, user, 15, DIM, right=True, room=user_w + 0.5)
        c.text(x + 16, y, name, 16, room=room - user_w)
    if more_jobs:
        c.text(x, y_low + 44 + 24 * len(jobs), f"{more_jobs} more in /status", 16, DIM)

    out = io.BytesIO()
    c.image.reduce(2).save(out, "PNG")
    return out.getvalue()
