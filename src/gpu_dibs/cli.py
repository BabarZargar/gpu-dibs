"""Command-line entry point: ``gpu-dibs <command>``.

Commands:
  init        create ~/.config/gpu-dibs/config.toml and .env from templates
  check       validate the config and test reading the GPUs
  run         run the Discord bot (or --headless: Slack/ntfy alerts only)
  simulate    replay a fake GPU script offline and print what would be posted
  status      print the current GPU state in the terminal
  job         job hook called by gpu_run.sh (never fails the job)
  test-alert  send a test message to every configured webhook backend
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import pwd
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import replace
from importlib import resources
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Sequence, TextIO

from . import __version__
from .config import (
    DEFAULT_STATUS_DIR,
    ENV_STATUS_DIR,
    Config,
    ConfigError,
    default_config_path,
    load_config,
    load_config_optional,
)
from .gpu import FakeReader, GpuReader, GpuReadError, GpuState, Snapshot, make_reader, short_gpu_name
from .jobs import (
    JOB_NAME_RE,
    JobStatus,
    crash_tail,
    ensure_status_dir,
    process_alive,
    read_status,
    scan_status_dir,
    status_path,
    tail_lines,
    write_status,
)
from .monitor import Engine, JobRelay, RealClock, SimClock, run_monitor
from .notify import EMOJI, Alert, Dispatcher, job_alert, notify_alert
from .store import Store
from .tracker import NotifyRequest

log = logging.getLogger("gpu_dibs")

EXIT_CONFIG = 2


# --------------------------------------------------------------------- helpers


def setup_logging(level: str, log_file: Path | None) -> None:
    """Log to stderr (journald picks it up) and to a rotating file (1 MB x 3)."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handler = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(fmt)
        root.addHandler(handler)
    logging.getLogger("discord").setLevel(logging.WARNING)
    # gpu-dibs never uses voice, so discord.py's "PyNaCl/davey is not installed" notes are noise.
    logging.getLogger("discord.client").addFilter(lambda r: "voice will NOT be supported" not in r.getMessage())


def _template(name: str) -> str:
    return resources.files("gpu_dibs").joinpath("templates", name).read_text(encoding="utf-8")


def example_fake_script() -> Path:
    """Path to the bundled busy -> free -> busy example."""
    return Path(str(resources.files("gpu_dibs").joinpath("examples", "busy_free_busy.json")))


def _gpu_label(index: int | None) -> str | None:
    """``GPU 1 (A10)`` via a fixed nvidia-smi call, or None."""
    binary = shutil.which("nvidia-smi")
    if index is None or binary is None:
        return None
    try:
        result = subprocess.run(
            [binary, f"--id={int(index)}", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    name = result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ""
    return f"GPU {index} ({short_gpu_name(name)})" if name else None


def _mask(secret: str) -> str:
    return "set" if secret else "NOT SET"


# -------------------------------------------------------------------- commands


def cmd_init(args: argparse.Namespace) -> int:
    path: Path = (args.config or default_config_path()).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists() and not args.force:
        print(f"{path} already exists (use --force to overwrite)")
    else:
        path.write_text(_template("config.example.toml"))
        print(f"wrote {path}")
    env = path.parent / ".env"
    if env.exists():
        print(f"{env} already exists, left unchanged")
    else:
        topic = f"gpu-dibs-{secrets.token_urlsafe(18)}"
        text = _template("env.example").replace("GPU_DIBS_NTFY_TOPIC=\n", f"GPU_DIBS_NTFY_TOPIC={topic}\n")
        fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        print(f"wrote {env} (mode 600, random ntfy topic generated)")
    print("Next: edit both files, then run `gpu-dibs check`.")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config, require_discord=not args.headless)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    d = cfg.discord
    print(f"config:        {cfg.source_path}")
    print(f"server:        {cfg.server_name} · poll every {cfg.poll_seconds:g}s · backend {cfg.gpu_backend}")
    r = cfg.free
    print(
        f"fully free:    >= {r.free_gb_threshold:g} GB and <= {r.free_util_max:g}% util for {r.stable_minutes:g} min;"
        f" busy after {r.busy_stable_minutes:g} min; cooldown {r.announce_cooldown_min:g} min"
    )
    print(f"discord:       {'enabled' if d.enabled else 'disabled'} · token {_mask(d.token)} · jobs webhook {_mask(d.jobs_webhook_url)}")
    if d.enabled:
        print(f"               guild {d.guild_id} · alerts {d.alerts_channel_id} · commands {list(d.commands_channel_ids)}")
        print(f"               jobs channel {d.jobs_channel_id} · watchers role {d.watchers_role_id}")
    b = cfg.dashboard
    print(
        f"dashboard:     channel {b.channel_id} · every {b.update_seconds:g}s"
        if b.channel_id
        else "dashboard:     off (set [dashboard] channel_id to turn it on)"
    )
    print(f"slack:         {'enabled' if cfg.slack.enabled else 'disabled'}")
    print(f"ntfy:          {'enabled' if cfg.ntfy.enabled else 'disabled'} ({cfg.ntfy.server}, topic {_mask(cfg.ntfy.topic)})")
    print(f"status dir:    {cfg.jobs.status_dir} ({'exists' if cfg.jobs.status_dir.is_dir() else 'missing: the bot creates it'})")
    print(f"state:         {cfg.db_path} · log {cfg.log_path}")
    print(f"users:         {len(cfg.users)} mapped")
    for u in cfg.users:
        log_dir = cfg.log_dir_for(u)
        readable = "readable" if os.access(log_dir, os.R_OK | os.X_OK) else "NOT readable by me"
        print(f"  - {u.linux_user} <-> discord {u.discord_id} · logs {log_dir} ({readable})")
    for w in cfg.warnings:
        print(f"warning: {w}")
    if not args.no_gpu:
        try:
            reader = make_reader(cfg.gpu_backend, scripts=cfg.show_script_names)
            gpus = reader.read()
            print(f"gpus:          {len(gpus)} found via {reader.source}: " + ", ".join(g.label for g in gpus))
            reader.close()
        except (GpuReadError, OSError) as exc:
            print(f"gpus:          could not read GPUs: {exc}")
            return 1
    print("OK")
    return 0


def _make_reader_or_fake(cfg: Config, fake: Path | None) -> GpuReader:
    if fake is not None:
        return FakeReader.from_file(fake)
    return make_reader(cfg.gpu_backend, scripts=cfg.show_script_names)


def cmd_run(args: argparse.Namespace) -> int:
    headless = args.headless
    try:
        cfg = load_config(args.config, require_discord=not headless)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    headless = headless or not cfg.discord.enabled
    setup_logging(args.log_level or cfg.log_level, cfg.log_path)
    log.info("gpu-dibs %s starting (%s mode)", __version__, "headless" if headless else "discord")
    for w in cfg.warnings:
        log.warning("config: %s", w)
    for w in ensure_status_dir(cfg.jobs.status_dir):
        log.warning("%s", w)
    try:
        reader = _make_reader_or_fake(cfg, args.fake)
    except (ValueError, OSError) as exc:
        log.error("cannot start GPU reader: %s", exc)
        return EXIT_CONFIG
    if args.fake is not None:
        clock = SimClock(real_interval=args.fake_interval)
        log.info("FAKE MODE: %s, one poll every %gs real time", args.fake, args.fake_interval)
    else:
        clock = RealClock()
    # Fake mode gets its own state file so scripted runs never touch real /notify
    # requests or real announce state.
    db_path = cfg.db_path.with_name("state-fake.db") if args.fake is not None else cfg.db_path
    if args.fake is not None:
        # Each fake run starts clean: simulated clocks run ahead of real time, so a
        # leftover cooldown from the previous fake run would hide the "free" post.
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    store = Store(db_path)
    try:
        if headless:
            return asyncio.run(_run_headless(cfg, store, reader, clock))
        from .bot import run_bot  # imported lazily so `job`/`simulate` don't need discord.py

        return asyncio.run(run_bot(cfg, store, reader, clock, cfg.poll_seconds))
    finally:
        store.close()


async def _run_headless(cfg: Config, store: Store, reader: GpuReader, clock: RealClock | SimClock) -> int:
    dispatcher = Dispatcher.from_config(cfg)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass

    async def deliver(alert: Alert) -> None:
        log.info("alert: %s", alert.title)
        if dispatcher.wants(alert.kind):
            await asyncio.to_thread(dispatcher.send, alert)

    async def notify(req: NotifyRequest, gpu: GpuState) -> None:
        log.warning("ignoring /notify request %s: no Discord in headless mode", req.id)

    try:
        await run_monitor(
            engine=Engine(cfg, store),
            reader=reader,
            relay=JobRelay(cfg, store),
            deliver=deliver,
            notify=notify,
            clock=clock,
            interval_s=cfg.poll_seconds,
            stop=stop,
        )
    finally:
        reader.close()
    return 0


def _parse_notify_spec(spec: str, index: int, now: float) -> NotifyRequest:
    parts = spec.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad --notify {spec!r}; use GB[:GPU|any[:MAXUTIL]]")
    gb = float(parts[0])
    gpu = None if len(parts) < 2 or parts[1] in ("", "any") else int(parts[1])
    max_util = float(parts[2]) if len(parts) == 3 else None
    return NotifyRequest(
        id=index,
        discord_id=1000 + index,
        channel_id=0,
        gb=gb,
        gpu=gpu,
        max_util=max_util,
        dm=False,
        created_at=now,
        expires_at=now + 10**9,
    )


def simulate(reader: FakeReader, cfg: Config, notify_specs: Sequence[str], out: TextIO, verbose: bool = False) -> dict[str, int]:
    """Run the engine over the whole fake script; print what would be posted; return counts."""
    store = Store(":memory:")
    engine = Engine(cfg, store)
    t0 = 0.0
    for i, spec in enumerate(notify_specs, start=1):
        req = _parse_notify_spec(spec, i, t0)
        store.add_notify(
            discord_id=req.discord_id,
            channel_id=0,
            gb=req.gb,
            gpu=req.gpu,
            max_util=req.max_util,
            dm=False,
            now=t0,
            ttl_s=10**9,
        )
    counts = {"gpu_free": 0, "gpu_busy": 0, "notify": 0, "warning": 0}
    poll = cfg.poll_seconds
    total = reader.total_polls
    print(f"simulating {total} polls x {poll:g}s = {total * poll / 60:.1f} min of GPU time", file=out)
    print(
        f"fully free = >= {cfg.free.free_gb_threshold:g} GB and <= {cfg.free.free_util_max:g}% util "
        f"for {cfg.free.stable_minutes:g} min · busy after {cfg.free.busy_stable_minutes:g} min · "
        f"cooldown {cfg.free.announce_cooldown_min:g} min",
        file=out,
    )
    failing = False
    for step in range(total):
        now = t0 + step * poll
        stamp = f"[t+{int(now // 60):02d}:{int(now % 60):02d}]"
        note = reader.notes[step]
        try:
            gpus = reader.read()
        except GpuReadError as exc:
            if not failing:
                counts["warning"] += 1
                print(f"{stamp} #alerts  ⚠️ Can't read GPU state ({exc})", file=out)
            failing = True
            continue
        if failing:
            print(f"{stamp} #alerts  ⚠️ GPU monitoring recovered", file=out)
            failing = False
        if verbose:
            state = " | ".join(
                f"{g.label}: {g.free_gb:.1f} GB free, util {g.util_pct:.0f}%" for g in gpus
            )
            print(f"{stamp}   {state}" + (f"   ({note})" if note else ""), file=out)
        result = engine.step(gpus, now)
        for alert in result.alerts:
            counts[alert.kind] = counts.get(alert.kind, 0) + 1
            ping = " (pings @gpu-watchers)" if alert.mention_role_id else ""
            print(f"{stamp} #alerts  {EMOJI.get(alert.kind, '')} {alert.title}{ping}", file=out)
        for req, gpu in result.notify_hits:
            counts["notify"] += 1
            alert = notify_alert(req, gpu, now)
            print(f"{stamp} /notify  🔔 user{req.id} ({req.describe()}): {alert.title}", file=out)
    left = store.list_notify()
    print(
        "summary: " + " ".join(f"{k}={v}" for k, v in counts.items()) + f" · pending notify={len(left)}",
        file=out,
    )
    store.close()
    return counts


def cmd_simulate(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config, require_discord=False) if args.config else Config(server_name="sim")
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    path = args.file or example_fake_script()
    try:
        reader = FakeReader.from_file(path)
    except (ValueError, OSError) as exc:
        print(f"cannot load {path}: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        simulate(reader, cfg, args.notify, sys.stdout, verbose=args.verbose)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_CONFIG
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config_optional(args.config) or Config()
    try:
        reader = _make_reader_or_fake(cfg, args.fake)
        gpus = reader.read()
    except (GpuReadError, ValueError, OSError) as exc:
        print(f"could not read GPUs: {exc}", file=sys.stderr)
        return 1
    print(f"{'GPU':<14} {'used/total GB':>14} {'free GB':>8} {'util':>5} {'temp':>5}  processes")
    for g in gpus:
        util = f"{g.util_pct:.0f}%" if g.util_pct is not None else "n/a"
        temp = f"{g.temp_c:.0f}C" if g.temp_c is not None else "n/a"
        procs = ", ".join(
            f"{p.user}:{p.command}" + (f"({p.used_mb / 1024:.1f}G)" if p.used_mb is not None else "")
            for p in g.processes
        )
        print(f"{g.label:<14} {g.used_gb:>6.1f}/{g.total_gb:<7.1f} {g.free_gb:>8.1f} {util:>5} {temp:>5}  {procs or '-'}")
    reader.close()
    if args.image:
        # Imported here so the job hook never loads the drawing library.
        from .dashboard import IdleTracker, Usage, build_dashboard, read_disks, render_png

        snap = Snapshot(gpus=gpus, taken_at=time.time(), source=reader.source)
        mapped = {u.linux_user for u in cfg.users}
        jobs = [s for s in scan_status_dir(cfg.jobs.status_dir) if s.user in mapped]
        usage = Usage()
        store = None if args.fake else Store.open_readonly(cfg.db_path)
        if store is not None:
            try:
                usage = store.load_usage(snap.taken_at)
            except sqlite3.Error:
                pass  # state.db from before usage was recorded
            store.close()
        data = build_dashboard(
            cfg, snap, IdleTracker(), jobs, snap.taken_at,
            lambda s: process_alive(s.pid, s.user), read_disks(cfg.dashboard.disks), usage,
        )
        args.image.write_bytes(render_png(data))
        print(f"wrote {args.image}")
    return 0


def cmd_job(args: argparse.Namespace) -> int:
    """Hook for gpu_run.sh. Prints a warning and returns 0 on any problem: never break a job."""
    try:
        _job(args)
    except Exception as exc:  # noqa: BLE001
        print(f"gpu-dibs: job hook problem (ignored): {exc}", file=sys.stderr)
    return 0


def _job(args: argparse.Namespace) -> None:
    user = pwd.getpwuid(os.getuid()).pw_name
    name: str = args.name
    if not JOB_NAME_RE.fullmatch(name):
        print(f"gpu-dibs: job name {name!r} can't be tracked (use letters, digits, . _ -)", file=sys.stderr)
        return
    try:
        cfg = load_config_optional(args.config)
    except ConfigError as exc:
        print(f"gpu-dibs: config problem, sending no alerts: {exc}", file=sys.stderr)
        cfg = None
    status_dir = cfg.jobs.status_dir if cfg else Path(os.environ.get(ENV_STATUS_DIR) or DEFAULT_STATUS_DIR)
    prev = read_status(status_path(status_dir, user, name)) if status_dir.is_dir() else None
    pid = args.pid or os.getppid()
    same_run = prev if prev is not None and prev.pid == pid else None
    now = time.time()

    if args.event == "waiting":
        status = JobStatus(name=name, user=user, state="waiting", gpu=None, pid=pid, created_at=now)
    elif args.event == "started":
        created = same_run.created_at if same_run is not None and same_run.state == "waiting" else now
        status = JobStatus(name=name, user=user, state="running", gpu=args.gpu, pid=pid, created_at=created, started_at=now)
    else:
        rc = args.exit_code if args.exit_code is not None else 0
        status = JobStatus(
            name=name,
            user=user,
            state="finished" if rc == 0 else "crashed",
            gpu=args.gpu if args.gpu is not None else (same_run.gpu if same_run else None),
            pid=pid,
            created_at=same_run.created_at if same_run else now,
            started_at=same_run.started_at if same_run else None,
            ended_at=now,
            exit_code=rc,
        )

    alerted = False
    if status.event_kind is not None and cfg is not None:
        link = cfg.user_by_linux(user)
        mention_raw = args.mention or os.environ.get("GPU_DIBS_MENTION", "")
        mention = int(mention_raw) if mention_raw.strip().isdigit() else (link.discord_id if link else None)
        enabled = True
        if link is not None:
            ro = Store.open_readonly(cfg.db_path)
            if ro is not None:
                enabled = ro.job_alerts_enabled(link.discord_id)
                ro.close()
        dispatcher = Dispatcher.from_config(cfg)
        if not enabled:
            alerted = True  # user opted out: tell the bot not to relay it either
        elif dispatcher.wants(status.event_kind):
            tail: list[str] | None = None
            note = None
            if status.state == "crashed" and args.log:
                try:
                    n = cfg.jobs.crash_tail_lines
                    tail = crash_tail(tail_lines(Path(args.log), n + 3), n)
                except OSError:
                    note = "log not readable"
            alert = job_alert(
                status,
                server=cfg.server_name,
                now=now,
                gpu_label=_gpu_label(status.gpu),
                mention=mention,
                tail=tail,
                tail_note=note,
            )
            alerted = dispatcher.send(alert) > 0
    write_status(status_dir, replace(status, alerted=alerted))


def cmd_test_alert(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config, require_discord=False)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    dispatcher = Dispatcher.from_config(cfg)
    if not dispatcher.backends:
        print("no webhook backends configured (jobs webhook, Slack or ntfy)")
        return 1
    alert = Alert("test", f"Test message from gpu-dibs on {cfg.server_name}", ("If you can read this, alerts work.",), at=time.time())
    ok = dispatcher.send(alert)
    names = ", ".join(b.name for b in dispatcher.backends)
    print(f"sent to {ok}/{len(dispatcher.backends)} backends ({names})")
    return 0 if ok == len(dispatcher.backends) else 1


# ------------------------------------------------------------------------ main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-dibs", description="Shared-GPU availability bot and job alerts.")
    p.add_argument("--version", action="version", version=f"gpu-dibs {__version__}")
    p.add_argument("-c", "--config", type=Path, default=None, help="config file (default: $GPU_DIBS_CONFIG or ~/.config/gpu-dibs/config.toml)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create config.toml and .env from templates")
    s.add_argument("--force", action="store_true", help="overwrite an existing config.toml")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("check", help="validate the config and test reading the GPUs")
    s.add_argument("--headless", action="store_true", help="don't require Discord settings")
    s.add_argument("--no-gpu", action="store_true", help="skip the GPU read test")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("run", help="run the bot")
    s.add_argument("--headless", action="store_true", help="no Discord bot: Slack/ntfy/webhook alerts only")
    s.add_argument("--fake", type=Path, help="replay a fake GPU script (JSON) instead of real GPUs")
    s.add_argument("--fake-interval", type=float, default=2.0, help="real seconds per fake poll (default 2)")
    s.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("simulate", help="replay a fake GPU script offline and print what would be posted")
    s.add_argument("file", type=Path, nargs="?", help="fake GPU script (default: bundled busy->free->busy example)")
    s.add_argument("--notify", action="append", default=[], metavar="GB[:GPU[:MAXUTIL]]", help="add a simulated /notify request (repeatable)")
    s.add_argument("-v", "--verbose", action="store_true", help="print every poll")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("status", help="print current GPU state")
    s.add_argument("--fake", type=Path, help="read the first state of a fake script instead")
    s.add_argument("--image", type=Path, metavar="FILE.png", help="also save the dashboard picture")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("job", help="job hook for gpu_run.sh")
    s.add_argument("event", choices=("waiting", "started", "finished"))
    s.add_argument("--name", required=True, help="job name (the screen session name)")
    s.add_argument("--gpu", type=int, help="GPU index the job runs on")
    s.add_argument("--exit-code", type=int, help="exit code (for 'finished'; non-zero = crashed)")
    s.add_argument("--log", help="the job's log file (for the crash tail)")
    s.add_argument("--pid", type=int, help="PID of the gpu_run.sh process (default: parent PID)")
    s.add_argument("--mention", default="", help="Discord user ID to mention (default: the mapped job owner)")
    s.set_defaults(func=cmd_job)

    s = sub.add_parser("test-alert", help="send a test message to every webhook backend")
    s.set_defaults(func=cmd_test_alert)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
