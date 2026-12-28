"""Discord frontend: slash commands, free-GPU announcements and /notify pings.

Minimal footprint by design: only the ``guilds`` intent (no privileged intents),
no member cache, no message cache. The bot answers only in the configured
guild and command channels, and posts only to channels named in the config.
"""

from __future__ import annotations

import asyncio
import io
import logging
import signal
import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Literal, Optional

import aiohttp
import discord
from discord import app_commands

from . import views
from .config import Config, UserLink
from .dashboard import Dashboard, IdleTracker, Usage, build_dashboard, dashboard_text, presence_text, read_disks, render_png
from .gpu import GpuReader, GpuState, Snapshot
from .jobs import process_alive, read_log_tail, recent_logs, scan_status_dir
from .monitor import Clock, Engine, JobRelay, run_monitor
from .notify import Alert, Dispatcher, notify_alert, render_discord
from .store import Store
from .tracker import NotifyRequest, is_fully_free

log = logging.getLogger(__name__)

NO_ROLE_PERMISSION = (
    "I'm not allowed to change the @gpu-watchers role. Ask a server admin to give my role "
    "**Manage Roles** and drag it above @gpu-watchers in Server Settings → Roles, "
    "or to add/remove the role for you by hand."
)


class GuardedTree(app_commands.CommandTree):
    """Command tree that ignores other guilds and redirects other channels."""

    def __init__(self, client: GpuDibsBot) -> None:
        super().__init__(client)
        self.cfg = client.cfg

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        d = self.cfg.discord
        if interaction.guild_id != d.guild_id:
            return False
        if interaction.channel_id not in d.commands_channel_ids:
            where = " or ".join(f"<#{c}>" for c in d.commands_channel_ids)
            await interaction.response.send_message(f"Please use me in {where}.", ephemeral=True)
            return False
        return True

    async def on_error(self, interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
        name = interaction.command.name if interaction.command else "?"
        log.error("/%s failed", name, exc_info=error)
        msg = "Sorry, something went wrong. The error has been logged."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(msg, ephemeral=True)
            else:
                await interaction.response.send_message(msg, ephemeral=True)
        except discord.HTTPException:
            pass


class GpuDibsBot(discord.Client):
    """The Discord client. Owns the monitor task and the slash commands."""

    def __init__(self, cfg: Config, store: Store, reader: GpuReader, clock: Clock, interval_s: float) -> None:
        intents = discord.Intents.none()
        intents.guilds = True  # channels and roles; nothing privileged
        super().__init__(
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
            member_cache_flags=discord.MemberCacheFlags.none(),
            chunk_guilds_at_startup=False,
            max_messages=None,
        )
        self.cfg = cfg
        self.store = store
        self.reader = reader
        self.clock = clock
        self.interval_s = interval_s
        self.latest: Snapshot | None = None
        self.dispatcher = Dispatcher.from_config(cfg)
        self.engine = Engine(cfg, store)
        self.relay = JobRelay(cfg, store)
        self.guild_obj = discord.Object(id=cfg.discord.guild_id)
        self.tree = GuardedTree(self)
        self._monitor_task: asyncio.Task[None] | None = None
        self.idle = IdleTracker()
        self._dashboard_task: asyncio.Task[None] | None = None
        register_commands(self)

    # ------------------------------------------------------------------ lifecycle

    async def setup_hook(self) -> None:
        synced = await self.tree.sync(guild=self.guild_obj)
        log.info("synced %d slash commands to guild %s", len(synced), self.cfg.discord.guild_id)
        self._monitor_task = asyncio.create_task(self._run_monitor(), name="gpu-monitor")
        self._monitor_task.add_done_callback(self._monitor_done)
        if self.cfg.dashboard.channel_id:
            self._dashboard_task = asyncio.create_task(self._run_dashboard(), name="dashboard")

    async def _run_monitor(self) -> None:
        await self.wait_until_ready()
        await run_monitor(
            engine=self.engine,
            reader=self.reader,
            relay=self.relay,
            deliver=self.deliver,
            notify=self.notify_user,
            clock=self.clock,
            interval_s=self.interval_s,
            on_snapshot=self._set_latest,
        )

    def _monitor_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.critical("monitor loop died; exiting so the service manager restarts us", exc_info=exc)
            asyncio.ensure_future(self.close())

    def _set_latest(self, snap: Snapshot) -> None:
        previous, self.latest = self.latest, snap
        self.idle.update(snap.gpus, snap.taken_at)
        if self.cfg.dashboard.channel_id:
            # Count at most a few polls: while reads fail we don't know who used the GPU.
            elapsed = snap.taken_at - previous.taken_at if previous else 0.0
            try:
                self.store.record_usage(snap.gpus, snap.taken_at, max(0.0, min(elapsed, 3 * self.cfg.poll_seconds)))
            except sqlite3.Error as exc:  # history is nice to have; alerts must go on
                log.warning("could not record GPU usage: %s", exc)

    async def on_ready(self) -> None:
        assert self.user is not None
        log.info("connected to Discord as %s (id %s)", self.user, self.user.id)
        d = self.cfg.discord
        guild = self.get_guild(d.guild_id)
        if guild is None:
            log.error("the bot is not in guild %s; invite it with the OAuth2 URL from the setup guide", d.guild_id)
            return
        for cid in (d.alerts_channel_id, *d.commands_channel_ids, d.jobs_channel_id, self.cfg.dashboard.channel_id):
            if cid and guild.get_channel(cid) is None:
                log.warning("channel %s not found in %s (check config.toml)", cid, guild.name)
        if d.watchers_role_id and guild.get_role(d.watchers_role_id) is None:
            log.warning("watchers role %s not found in %s", d.watchers_role_id, guild.name)

    # ------------------------------------------------------------------ dashboard

    async def _run_dashboard(self) -> None:
        """Refresh the dashboard message forever. Problems are logged, never fatal."""
        await self.wait_until_ready()
        shown_at: float | None = None
        last_error = ""
        while not self.is_closed():
            snap = self.latest
            # No new reading: leave the message alone so its "updated … ago" keeps growing.
            if snap is None or snap.taken_at == shown_at:
                await asyncio.sleep(2)
                continue
            try:
                await self.update_dashboard(snap)
                shown_at = snap.taken_at
                if last_error:
                    log.info("dashboard updates recovered")
                last_error = ""
            except Exception as exc:  # noqa: BLE001 - the dashboard must never stop the bot
                error = f"{type(exc).__name__}: {exc}"
                if error != last_error:  # once per problem, not once a minute
                    log.warning("can't update the dashboard (will keep trying): %s", error)
                last_error = error
            await asyncio.sleep(self.cfg.dashboard.update_seconds)

    def _draw_dashboard(self, snap: Snapshot, usage: Usage) -> tuple[Dashboard, bytes]:
        """Reads small files and draws the PNG; runs in a worker thread."""
        mapped = {u.linux_user for u in self.cfg.users}
        statuses = [s for s in scan_status_dir(self.cfg.jobs.status_dir) if s.user in mapped]
        data = build_dashboard(
            self.cfg, snap, self.idle, statuses, time.time(),
            lambda s: process_alive(s.pid, s.user), read_disks(self.cfg.dashboard.disks), usage,
        )
        return data, render_png(data)

    async def update_dashboard(self, snap: Snapshot) -> None:
        """Edit the one dashboard message, or post it if it doesn't exist (any more)."""
        channel_id = self.cfg.dashboard.channel_id
        assert channel_id is not None
        usage = self.store.load_usage(snap.taken_at)  # SQLite stays on this thread
        data, png = await asyncio.to_thread(self._draw_dashboard, snap, usage)
        text = dashboard_text(data)

        def picture() -> discord.File:
            return discord.File(io.BytesIO(png), filename="gpu-dashboard.png", description="GPU dashboard")

        channel = self.get_channel(channel_id) or await self.fetch_channel(channel_id)
        message_id = self.store.dashboard_message(channel_id)
        posted = False
        if message_id is not None:
            try:
                message = channel.get_partial_message(message_id)  # type: ignore[union-attr]
                await message.edit(content=text, attachments=[picture()])
                posted = True
            except discord.NotFound:
                log.info("the dashboard message was deleted; posting a new one")
        if not posted:
            sent = await channel.send(text, file=picture(), silent=True)  # type: ignore[union-attr]
            self.store.save_dashboard_message(channel_id, sent.id)
        await self.change_presence(activity=discord.CustomActivity(name=presence_text(data)))

    # ------------------------------------------------------------------- delivery

    async def _post(self, channel_id: int, alert: Alert) -> None:
        channel = self.get_channel(channel_id) or await self.fetch_channel(channel_id)
        mentions = discord.AllowedMentions(
            everyone=False,
            users=[discord.Object(alert.mention_user_id)] if alert.mention_user_id else False,
            roles=[discord.Object(alert.mention_role_id)] if alert.mention_role_id else False,
        )
        await channel.send(render_discord(alert), allowed_mentions=mentions)  # type: ignore[union-attr]

    async def deliver(self, alert: Alert) -> None:
        """Post an alert to its Discord channel, then to Slack/ntfy if subscribed."""
        d = self.cfg.discord
        if alert.kind.startswith("job_"):
            if not self.dispatcher.has("discord-webhook") and d.jobs_channel_id:
                await self._post(d.jobs_channel_id, alert)
        else:
            await self._post(d.alerts_channel_id, alert)
        if self.dispatcher.wants(alert.kind):
            await asyncio.to_thread(self.dispatcher.send, alert)

    async def notify_user(self, req: NotifyRequest, gpu: GpuState) -> None:
        """Fire one /notify request: DM if asked (falling back to a mention), else mention."""
        alert = notify_alert(req, gpu, self.clock.now())
        if req.dm:
            try:
                user = self.get_user(req.discord_id) or await self.fetch_user(req.discord_id)
                await user.send(render_discord(replace(alert, mention_user_id=None)))
                return
            except discord.HTTPException as exc:
                log.info("DM to %s failed (%s); mentioning in channel instead", req.discord_id, exc)
        channels = self.cfg.discord.commands_channel_ids
        channel_id = req.channel_id if req.channel_id in channels else channels[0]
        await self._post(channel_id, alert)


# --------------------------------------------------------------------- helpers


def build_status_embed(cfg: Config, snap: Snapshot) -> discord.Embed:
    any_free = any(is_fully_free(g, cfg.free) for g in snap.gpus)
    embed = discord.Embed(
        title="GPU status",
        colour=discord.Colour.green() if any_free else discord.Colour.orange(),
        timestamp=datetime.fromtimestamp(snap.taken_at, tz=timezone.utc),
    )
    for gpu in snap.gpus:
        name, value = views.gpu_status_field(gpu, cfg.free)
        embed.add_field(name=name, value=value, inline=False)
    embed.set_footer(text=views.status_footer(cfg, snap))
    return embed


def build_jobs_text(cfg: Config, snap: Snapshot | None) -> str:
    mapped = {u.linux_user for u in cfg.users}
    statuses = [s for s in scan_status_dir(cfg.jobs.status_dir) if s.user in mapped]
    labels = {g.index: g.label for g in snap.gpus} if snap else {}
    return views.jobs_text(statuses, time.time(), labels, lambda s: process_alive(s.pid, s.user))


def build_mine_text(cfg: Config, link: UserLink, snap: Snapshot | None) -> str:
    now = time.time()
    log_dir = cfg.log_dir_for(link)
    labels = {g.index: g.label for g in snap.gpus} if snap else {}
    statuses = [s for s in scan_status_dir(cfg.jobs.status_dir) if s.user == link.linux_user][:3]
    entries = [
        (
            s.name,
            views.job_state_text(s, now, labels, process_alive(s.pid, s.user)),
            read_log_tail(log_dir, s.name, cfg.jobs.mine_tail_lines),
        )
        for s in statuses
    ]
    if not entries:
        entries = [
            (name, "log file", read_log_tail(log_dir, name, cfg.jobs.mine_tail_lines))
            for name in recent_logs(log_dir, 2)
        ]
    return views.mine_text(link.linux_user, snap, entries)


def parse_gpu_choice(raw: str, snap: Snapshot | None) -> tuple[int | None, str | None]:
    """'any' / '1' -> (index or None, error message or None)."""
    text = raw.strip().lower()
    if text in ("", "any"):
        return None, None
    if not text.isdigit():
        return None, "`gpu` must be a GPU number or `any`."
    index = int(text)
    if snap is not None and index not in {g.index for g in snap.gpus}:
        return None, f"There's no GPU {index}. GPUs here: {', '.join(str(g.index) for g in snap.gpus)}."
    return index, None


# -------------------------------------------------------------------- commands


def register_commands(bot: GpuDibsBot) -> None:
    """Define all slash commands and add them to the bot's guild."""
    cfg = bot.cfg
    store = bot.store

    @app_commands.command(name="status", description="Both GPUs: memory, utilisation, temperature and users")
    async def status(interaction: discord.Interaction) -> None:
        if bot.latest is None:
            await interaction.response.send_message("No GPU reading yet; try again in a few seconds.", ephemeral=True)
            return
        await interaction.response.send_message(embed=build_status_embed(cfg, bot.latest))

    @app_commands.command(name="notify", description="Ping me once a GPU has this much free memory")
    @app_commands.describe(
        gb="GB of free GPU memory you need",
        gpu="Which GPU (default: any)",
        max_util="Also require utilisation at or below this % (default: memory only)",
        dm="Send me a DM instead of a mention here",
    )
    async def notify(
        interaction: discord.Interaction,
        gb: app_commands.Range[int, 1, 1024],
        gpu: str = "any",
        max_util: Optional[app_commands.Range[int, 0, 100]] = None,
        dm: bool = False,
    ) -> None:
        snap = bot.latest
        index, error = parse_gpu_choice(gpu, snap)
        if error is None and snap is not None:
            targets = [g for g in snap.gpus if index is None or g.index == index]
            biggest = max((g.total_gb for g in targets), default=0.0)
            if targets and gb > biggest:
                error = f"{gb} GB will never be free: the largest matching GPU has {biggest:.0f} GB."
        if error is None and store.count_notify(interaction.user.id) >= cfg.notify.max_per_user:
            error = f"You already have {cfg.notify.max_per_user} pending requests. Use `/cancel` first."
        if error:
            await interaction.response.send_message(error, ephemeral=True)
            return
        req = store.add_notify(
            discord_id=interaction.user.id,
            channel_id=interaction.channel_id or cfg.discord.commands_channel_ids[0],
            gb=float(gb),
            gpu=index,
            max_util=float(max_util) if max_util is not None else None,
            dm=dm,
            now=bot.clock.now(),
            ttl_s=cfg.notify.ttl_hours * 3600,
        )
        how = "DM" if dm else "mention"
        await interaction.response.send_message(
            f"OK! I'll {how} you once {req.describe()} for {cfg.free.stable_minutes:g} min. "
            f"The request expires in {cfg.notify.ttl_hours:g} h. `/cancel` removes it.",
            ephemeral=True,
        )

    @notify.autocomplete("gpu")
    async def gpu_autocomplete(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        choices = [app_commands.Choice(name="any GPU", value="any")]
        if bot.latest is not None:
            choices += [
                app_commands.Choice(name=f"{g.label} · {g.free_gb:.1f} GB free now", value=str(g.index))
                for g in bot.latest.gpus
            ]
        return [c for c in choices if current.lower() in c.name.lower()][:25]

    @app_commands.command(name="cancel", description="Remove your pending /notify requests")
    async def cancel(interaction: discord.Interaction) -> None:
        n = store.cancel_notify(interaction.user.id)
        msg = f"Removed {n} pending request{'s' if n != 1 else ''}." if n else "You have no pending /notify requests."
        await interaction.response.send_message(msg, ephemeral=True)

    @app_commands.command(name="mine", description="Your GPU processes and the tail of your gpu_run.sh logs (private)")
    async def mine(interaction: discord.Interaction) -> None:
        link = cfg.user_by_discord(interaction.user.id)
        if link is None:
            await interaction.response.send_message(
                "Your Discord account isn't linked to a Linux user yet. "
                "Ask the bot admin to add you under [[users]] in config.toml.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        text = await asyncio.to_thread(build_mine_text, cfg, link, bot.latest)
        await interaction.followup.send(text, ephemeral=True)

    @app_commands.command(name="jobs", description="gpu_run.sh jobs: waiting, running and recently ended")
    async def jobs(interaction: discord.Interaction) -> None:
        await interaction.response.defer(thinking=True)
        text = await asyncio.to_thread(build_jobs_text, cfg, bot.latest)
        await interaction.followup.send(text)

    async def set_watch(interaction: discord.Interaction, on: bool) -> None:
        role_id = cfg.discord.watchers_role_id
        guild = interaction.guild
        member = interaction.user
        if not role_id or guild is None or not isinstance(member, discord.Member):
            await interaction.response.send_message(
                "The @gpu-watchers role isn't set up for this bot. Ask an admin.", ephemeral=True
            )
            return
        role = guild.get_role(role_id)
        if role is None:
            await interaction.response.send_message(
                "I can't find the @gpu-watchers role from my config. Ask an admin.", ephemeral=True
            )
            return
        # Safety: only ever touch this one role, and never a role that grants anything.
        if role.is_default() or role.managed or role.permissions.value != 0:
            log.error("refusing to manage role %s: it is managed, @everyone, or has permissions", role_id)
            await interaction.response.send_message(
                "The configured watchers role has permissions of its own, so I won't touch it. Ask an admin.",
                ephemeral=True,
            )
            return
        has_role = member.get_role(role_id) is not None
        if on and has_role:
            await interaction.response.send_message("You're already a GPU watcher. 👀", ephemeral=True)
            return
        if not on and not has_role:
            await interaction.response.send_message("You're not a GPU watcher, nothing to do.", ephemeral=True)
            return
        if not interaction.app_permissions.manage_roles:
            await interaction.response.send_message(NO_ROLE_PERMISSION, ephemeral=True)
            return
        target = discord.Object(id=role_id)
        try:
            if on:
                await member.add_roles(target, reason="self-service /watch")
            else:
                await member.remove_roles(target, reason="self-service /unwatch")
        except discord.Forbidden:
            await interaction.response.send_message(NO_ROLE_PERMISSION, ephemeral=True)
            return
        msg = (
            "You'll now be pinged when a GPU frees up."
            if on
            else "Done. You won't be pinged about free GPUs anymore."
        )
        await interaction.response.send_message(msg, ephemeral=True)

    @app_commands.command(name="watch", description="Get pinged (@gpu-watchers) when a GPU is fully free")
    async def watch(interaction: discord.Interaction) -> None:
        await set_watch(interaction, True)

    @app_commands.command(name="unwatch", description="Stop getting pinged when a GPU is fully free")
    async def unwatch(interaction: discord.Interaction) -> None:
        await set_watch(interaction, False)

    @app_commands.command(name="jobalerts", description="Turn your gpu_run.sh job alerts on or off")
    @app_commands.describe(state="on = start/finish/crash alerts for your jobs, off = none")
    async def jobalerts(interaction: discord.Interaction, state: Literal["on", "off"]) -> None:
        link = cfg.user_by_discord(interaction.user.id)
        store.set_job_alerts(interaction.user.id, state == "on", time.time())
        note = "" if link else " (Note: you aren't linked to a Linux user yet, so you have no job alerts anyway.)"
        await interaction.response.send_message(f"Job alerts are now **{state}** for you.{note}", ephemeral=True)

    @app_commands.command(name="help", description="What gpu-dibs can do")
    async def help_cmd(interaction: discord.Interaction) -> None:
        await interaction.response.send_message(views.help_text(cfg), ephemeral=True)

    for command in (status, notify, cancel, mine, jobs, watch, unwatch, jobalerts, help_cmd):
        bot.tree.add_command(command, guild=bot.guild_obj)


# ------------------------------------------------------------------------- run


async def run_bot(cfg: Config, store: Store, reader: GpuReader, clock: Clock, interval_s: float) -> int:
    """Run until SIGTERM/SIGINT. Returns a process exit code (2 = fix your config)."""
    bot = GpuDibsBot(cfg, store, reader, clock, interval_s)
    loop = asyncio.get_running_loop()

    def _stop() -> None:
        log.info("shutting down")
        asyncio.ensure_future(bot.close())

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _stop)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        async with bot:
            await bot.start(cfg.discord.token, reconnect=True)
    except discord.LoginFailure:
        log.error("Discord rejected the bot token. Reset it in the Developer Portal and update GPU_DIBS_DISCORD_TOKEN.")
        return 2
    except (aiohttp.ClientError, OSError) as exc:
        log.error("can't reach Discord (%s); exiting so the service manager retries", exc)
        return 1
    finally:
        reader.close()
    return 0
