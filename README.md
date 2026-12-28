# gpu-dibs

**Call dibs on a free GPU.** A small self-hosted Discord bot for labs that share a
GPU server: it tells the team when a GPU frees up, answers `/status` from your
phone, pings you when the memory you need is available, and reports when your
training jobs start, finish or crash.

Works on campus networks where Telegram is blocked (it only needs `discord.com`),
needs no root, no GPU memory, and well under 100 MB of RAM (about 50 MB before
connecting, measured).

```text
#gpu-alerts   🟢 GPU 1 (A10) is free: 22.1 GB available   @gpu-watchers
              🔴 GPU 1 (A10) is busy again · 3.0 GB free · now used by carol (python)
#gpu-jobs     ▶️ Job bert_eval started on GPU 0 (L4)        @alice
              ❌ Job bert_eval crashed (exit code 1)        @alice
                 RuntimeError: CUDA out of memory ...
#gpu-bot      /status · /notify gb:6 · /mine · /jobs · /watch
```

## Features

* **Free-GPU announcements**: a GPU is *fully free* when it has ≥ 16 GB free
  **and** ≤ 10 % utilisation for 3 minutes (all configurable). One message when it
  frees up, one when it's taken again, with a per-GPU cooldown. No spam from
  jobs that briefly release memory.
* **Personal alerts**: `/notify gb:6` pings you once a GPU has 6 GB free. This is
  memory-only by default, so it also fires on a *partly used* GPU that can still
  fit your eval. Add `max_util` to require low utilisation too. Requests survive
  restarts.
* **Status from your phone**: `/status` shows memory bars, utilisation,
  temperature, and who runs what (container and root processes are labelled, never
  attributed to a person).
* **Live dashboard** (optional): one picture of every GPU in a `#gpu-status`
  channel, refreshed every minute by editing the same message, so it never
  notifies anyone. Each GPU is a card with its memory split between the people
  holding it, how long they've had it, and the last 24 hours along the bottom.
  Below: GPU hours per person this week, everyone's running scripts, `gpu_run.sh`
  jobs waiting for a GPU, and disk space. A short
  summary also appears under the bot's name.
* **Job alerts**: started / finished / crashed (with the last log lines) for jobs
  launched through [`scripts/gpu_run.sh`](scripts/gpu_run.sh), sent through a
  webhook so they work even when the bot is down.
* **Your jobs**: `/mine` privately shows your GPU processes and the tail of your
  logs; `/jobs` lists the team's queued and running jobs.
* **Backends**: Discord (interactive), plus Slack incoming webhooks and
  [ntfy](https://ntfy.sh) phone push for alerts.
* **Fake mode**: replay scripted GPU states on a laptop with no GPU.

## How it works

```text
 NVML / nvidia-smi ──poll 30 s──▶ gpu-dibs bot ──▶ Discord #gpu-alerts, /status, /notify
                                      ▲   │
 gpu_run.sh ── gpu-dibs job ──▶ /tmp/gpu-dibs/*.json   └──▶ Slack / ntfy (optional)
       │                         (status files)
       └──────────── webhook ───────────────────────────▶ Discord #gpu-jobs
```

* The bot polls the GPUs through NVML (which never creates a CUDA context), and
  falls back to `nvidia-smi`.
* `gpu_run.sh` calls `gpu-dibs job …` when a job waits, starts and ends. That
  writes a small status file, which `/jobs` reads, and posts the alert through the
  webhook directly.
* If the webhook isn't configured or fails, the bot relays the event from the
  status file instead.
* Status files hold only job name, user, state, GPU, pid, times and exit code.
  They never contain command lines or paths. The bot trusts a status file only if
  its Unix owner matches the user written inside it.

## Quickstart (about 15 minutes)

Requirements: Linux with an NVIDIA driver (`nvidia-smi` works), Python ≥ 3.10,
outbound HTTPS to `discord.com` and `gateway.discord.gg`. No root needed.

**1. Discord (~10 min).** Follow [docs/discord-setup.md](docs/discord-setup.md):
create the bot, three channels, the `@gpu-watchers` role and a webhook, then copy
the IDs.

**2. Install** in its own environment (conda shown; `python -m venv` works too):

```bash
conda create -y -n gpudibs python=3.12
conda activate gpudibs
pip install git+https://github.com/BabarZargar/gpu-dibs
mkdir -p ~/.local/bin && ln -sf "$CONDA_PREFIX/bin/gpu-dibs" ~/.local/bin/gpu-dibs
```

The symlink lets `gpu_run.sh` and systemd find `gpu-dibs` without activating
the env. For pinned versions, clone the repo and run
`pip install -r requirements.txt && pip install --no-deps .`.

**3. Configure:**

```bash
gpu-dibs init        # writes ~/.config/gpu-dibs/config.toml and .env (mode 600)
nano ~/.config/gpu-dibs/.env          # bot token, jobs webhook URL
nano ~/.config/gpu-dibs/config.toml   # IDs from step 1, thresholds, [[users]]
gpu-dibs check       # validates everything and reads the GPUs once
```

**4. Try it.** `gpu-dibs simulate` replays a busy → free → busy script offline.
`gpu-dibs run --fake …` does the same against your real Discord server (see
[Testing](#testing)). Then run it for real:

```bash
gpu-dibs run         # Ctrl+C to stop
```

**5. Keep it running.** Install the systemd user service
(see [Running as a service](#running-as-a-service)).

## Configuration

Settings live in `~/.config/gpu-dibs/config.toml`; see the commented
[config.example.toml](config.example.toml). `gpu-dibs check` warns about typos.
Secrets live in `~/.config/gpu-dibs/.env` (see [.env.example](.env.example)):

| Variable | What |
|---|---|
| `GPU_DIBS_DISCORD_TOKEN` | bot token |
| `GPU_DIBS_DISCORD_JOBS_WEBHOOK` | `#gpu-jobs` webhook URL |
| `GPU_DIBS_SLACK_WEBHOOK` | Slack incoming webhook (if `[slack] enabled`) |
| `GPU_DIBS_NTFY_TOPIC`, `GPU_DIBS_NTFY_TOKEN` | ntfy topic (random, generated by `init`) and optional token |
| `GPU_DIBS_CONFIG` | use a different config file |

**Users.** Map each person's Discord ID to their Linux account. Only mapped users
can use `/mine`, appear in `/jobs` and get job alerts. `log_dir` is the only folder
the bot will read that person's logs from:

```toml
[[users]]
discord_id = 100000000000000010
linux_user = "alice"
log_dir = "/data/alice/experiments/gpu_jobs"   # optional; default: [jobs] log_dir_template
```

**Live dashboard:** create a read-only `#gpu-status` channel, let the bot's role
**View Channel**, **Send Messages** and **Attach Files** there, then set:

```toml
[dashboard]
channel_id = 100000000000000006
disks = ["/data"]        # optional: show disk space
```

Preview the picture without Discord: `gpu-dibs status --image dashboard.png`.
"Idle" means memory has been held at ≤ 5 % utilisation for `idle_minutes`
(default 10). It's a hint: a job loading data can look idle too.

The bot records who holds each GPU only while the dashboard is on, and keeps 7
days in its private `state.db`. People sharing a GPU split its hours by memory.
Tell your team, and set `show_hours = false` if they'd rather not see the totals.

The bot runs as one Linux user and can only read logs that user can read. If it
can't read a log, `/mine` says *log not readable by the bot* instead of failing.

## Commands

| Command | What it does | Visible to |
|---|---|---|
| `/status` | memory bar, utilisation, temperature and users for every GPU | channel |
| `/notify gb:<n> [gpu] [max_util] [dm]` | ping me once a GPU has that much free memory for the debounce window, then forget the request | ack only you |
| `/cancel` | remove my pending `/notify` requests | only you |
| `/mine` | my GPU processes + last 15 lines of my recent job logs | only you |
| `/jobs` | waiting / running / recently ended `gpu_run.sh` jobs of mapped users | channel |
| `/watch`, `/unwatch` | add/remove the `@gpu-watchers` role (pinged on *fully free*) | only you |
| `/jobalerts on\|off` | turn my job alerts on or off | only you |
| `/help` | this list | only you |

Commands work only in the configured server and command channel(s).

## Job alerts with gpu_run.sh

[`scripts/gpu_run.sh`](scripts/gpu_run.sh) waits in a detached `screen` until a
GPU has enough free memory, then runs your command on it and logs to
`~/gpu_jobs/NAME.log`:

```bash
bash scripts/gpu_run.sh -n bert_eval -g 6 -e myenv -- python -u evaluate.py
```

**Adding the hooks to your own runner script.** It's these lines:

```bash
# once, near the top of the part that runs the job:
GPU_DIBS_BIN=${GPU_DIBS_BIN:-$(command -v gpu-dibs 2>/dev/null || echo "$HOME/.local/bin/gpu-dibs")}
dibs () { [ -x "$GPU_DIBS_BIN" ] && timeout 60 "$GPU_DIBS_BIN" job "$@" --name "$NAME" --pid $$ --log "$LOG" >/dev/null; return 0; }

dibs waiting                                   # before waiting for a GPU
dibs started --gpu "$GPU"                      # right before running the command
dibs finished --gpu "$GPU" --exit-code "$rc"   # after it ends (non-zero = crashed)
```

* **If gpu-dibs isn't installed,** `dibs` does nothing and the script behaves
  exactly as before.
* **Mentions:** the job owner is mentioned if they are mapped in `[[users]]`. To
  mention someone else, run `export GPU_DIBS_MENTION=<discord user id>` before
  starting the job.
* **Labmates without their own install** get status files and bot-relayed alerts
  if they point `GPU_DIBS_BIN` at a `gpu-dibs` they can execute.
* **Log tails:** crash alerts include the last 10 log lines, minus `gpu_run.sh`'s
  own `command:` and log-path lines.

## Running as a service

**systemd user service (recommended).** No root is needed. `Restart=always`
brings the bot back within 10 s if it crashes or is killed.

```bash
mkdir -p ~/.config/systemd/user
cp deploy/gpu-dibs.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now gpu-dibs
```

Manage it with:

```bash
systemctl --user status gpu-dibs     # is it running?
systemctl --user restart gpu-dibs    # after editing config.toml
systemctl --user stop gpu-dibs
journalctl --user -u gpu-dibs -f     # live logs (also in ~/.local/state/gpu-dibs/gpu-dibs.log)
```

Normally your user services stop when you log out and start only when you log
in. **Lingering** keeps them running and starts them at boot:

```bash
loginctl enable-linger "$USER"
```

```bash
loginctl show-user "$USER" -p Linger   # should say Linger=yes
```

Many distros let you enable lingering for yourself. If yours refuses, ask an
admin to run `sudo loginctl enable-linger <you>`, or use the fallback.

**Fallback: screen + cron.** [`deploy/run-in-screen.sh`](deploy/run-in-screen.sh)
keeps the bot in a `screen` session with a restart loop. Cron starts it after a
reboot and checks every 5 minutes that it's still there:

```bash
crontab -e
# add:
@reboot      bash $HOME/gpu-dibs/deploy/run-in-screen.sh
*/5 * * * *  bash $HOME/gpu-dibs/deploy/run-in-screen.sh
```

## Testing

```bash
pip install -e ".[dev]"
pytest                                   # unit + acceptance tests, no GPU or network needed
gpu-dibs simulate -v --notify 16 --notify 6   # offline replay of the bundled script
```

`simulate` uses the bundled script
[`busy_free_busy.json`](src/gpu_dibs/examples/busy_free_busy.json):

* **GPU 1:** busy, a 1.5-minute free blip (too short, ignored), busy, really free
  with a one-poll utilisation spike (ignored), then taken again.
* **GPU 0:** stays partly used the whole time.
* **Driver failure:** a simulated one near the end.

Expected output: exactly one *free*, one *busy again* and one warning, plus each
`/notify` firing exactly once.

Fake mode against real Discord (one simulated 30 s poll every 2 real seconds):

```bash
gpu-dibs run --fake src/gpu_dibs/examples/busy_free_busy.json --fake-interval 2
```

Fake mode keeps its own state file (`state-fake.db`), so it never touches real
`/notify` requests. Write your own scripts in the same JSON format. The format is documented in
`FakeReader` in [gpu.py](src/gpu_dibs/gpu.py). Steps can also be `{"error": "..."}`
to simulate driver failures.

## Security

* **Secrets:** they live only in `.env` (mode 600) and never in code, logs or
  `repr()`.
* **Permissions:** guild-scoped slash commands only, with the non-privileged
  `guilds` intent. The bot answers only in the configured server and channels, and
  posts only to channels named in the config.
* **Mentions:** they are locked down per message. Log text can never ping
  @everyone or @here, and webhook posts allow only the job owner's mention.
* **No shell:** subprocesses are fixed argument lists (`nvidia-smi` only), with no
  `shell=True` and no user input passed to a shell.
* **Path checks:**
  * Log names are validated (`[A-Za-z0-9._-]`), and the resolved path, symlinks
    included, must stay inside that user's `log_dir`.
  * Status files are size-limited, never opened through symlinks, and must be
    owned by the user named inside them.
* **Command lines:** to show what is running, the bot reads each GPU job's command
  line but keeps only the script name (`train.py`). Folders and options, which can
  hold private paths or tokens, are dropped at once: never stored, logged or posted.
  Set `show_script_names = false` under `[server]` and it doesn't read them at all.
* **Roles:** `/watch` only touches the single configured role ID, and refuses if
  that role has any permissions.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `config error: … GPU_DIBS_DISCORD_TOKEN is not set` | put the token in `~/.config/gpu-dibs/.env`; `gpu-dibs check` |
| service stops with exit code 2 | config problem; `journalctl --user -u gpu-dibs -n 50`, fix, `systemctl --user restart gpu-dibs` |
| slash commands don't appear | check `guild_id`; the bot must be invited with the `applications.commands` scope; restart the bot (commands sync at start) |
| "Please use me in #gpu-bot" | `commands_channel_ids` doesn't contain that channel |
| `/watch` says ask an admin | give the bot's role **Manage Roles** and drag it above `@gpu-watchers` |
| dashboard missing; log says `can't update the dashboard` | in `#gpu-status`, give the bot's role View Channel, Send Messages and Attach Files |
| dashboard's "updated" time keeps growing | the bot is down or can't read the GPUs; `systemctl --user status gpu-dibs` |
| free posts don't ping anyone | set `watchers_role_id`; give the bot "Mention All Roles" in `#gpu-alerts` |
| `/mine`: log not readable by the bot | the bot's Linux user can't read that file; `chmod`/group, or accept it |
| no job alerts | `gpu-dibs test-alert`; is `gpu-dibs` on PATH or `~/.local/bin/gpu-dibs`? is the user mapped? `/jobalerts on` |
| `Can't read GPU state` warning | NVML/driver hiccup; the bot retries, falls back to `nvidia-smi` and posts "recovered" |
| service dies when you log out | `loginctl enable-linger "$USER"` (or the screen + cron fallback) |
| GPU numbers differ between nvidia-smi and PyTorch | set `CUDA_DEVICE_ORDER=PCI_BUS_ID` (the bundled `gpu_run.sh` does) |

## Similar tools

gpu-dibs is not the first tool in this space, and it borrows ideas from others:

* [knockknock](https://github.com/huggingface/knockknock) (Hugging Face) sends
  "training finished" notifications to many chat apps.
* [gpustat](https://github.com/wookayin/gpustat) and
  [nvitop](https://github.com/XuehaiPan/nvitop) are excellent interactive GPU
  monitors.
* Many small nvidia-smi → Telegram/Slack notifier scripts exist.

gpu-dibs focuses on the *shared* server case:
* team-wide "a GPU is free" alerts with debouncing
* personal memory-based `/notify` requests
* job alerts, all from one self-hosted bot that needs no root and works where
  Telegram is blocked

## License

MIT © 2026 Babar Zargar. See [LICENSE](LICENSE).
