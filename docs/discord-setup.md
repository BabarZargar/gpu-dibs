# Discord setup (about 10 minutes)

You need a Discord server where you have **Manage Server** (or that you own).
Never paste the bot token or webhook URL into a chat or a commit: they go in
`~/.config/gpu-dibs/.env` only.

## 1. Channels and role

1. Create a category, e.g. `GPU`, with these text channels:
   * `#gpu-alerts`: "GPU is free / busy again" posts (quiet, read-only)
   * `#gpu-jobs`: job started / finished / crashed (read-only)
   * `#gpu-bot`: where people type slash commands
   * optional `#gpu-status`: the live dashboard (read-only)
2. Make `#gpu-alerts`, `#gpu-jobs` and `#gpu-status` read-only: **Edit Channel → Permissions →
   Advanced → @everyone → Send Messages ✗**. (Webhook posts still work.)
3. **Server Settings → Roles → Create Role** `gpu-watchers`. Leave **all** of its
   permissions off and leave "Allow anyone to @mention this role" off.
   The bot refuses to manage this role if it ever gets a permission.

## 2. Application and bot

1. <https://discord.com/developers/applications> → **New Application** → name it
   (e.g. `gpu-dibs`).
2. **General Information**: copy the **Application ID** (not secret).
3. **Installation**: untick **User Install** (keep **Guild Install**) and set
   **Install Link** to **None**. (Discord won't let you make a bot private while
   a default install link exists.)
4. **Bot**:
   * **Public Bot: off** (only you can add it to servers)
   * **Requires OAuth2 Code Grant: off**
   * **Privileged Gateway Intents: leave all three off.** gpu-dibs uses only
     slash commands and the non-privileged `guilds` intent; it never reads
     messages, member lists or presence.
   * **Reset Token** → copy it into `.env` as `GPU_DIBS_DISCORD_TOKEN=`. It is
     shown once; if it ever leaks, reset it again.

## 3. Invite with minimal permissions

| Permission | Why |
|---|---|
| View Channels | see the configured channels |
| Send Messages | free/busy posts, `/notify` mentions |
| Embed Links | the `/status` card |
| Attach Files | the live dashboard picture |
| Manage Roles | `/watch` and `/unwatch` add/remove **only** `@gpu-watchers` |

Use OAuth2 → **URL Generator** (scopes `bot` + `applications.commands`, the five
permissions above), or this URL with your Application ID (268487680 = those five):

```text
https://discord.com/oauth2/authorize?client_id=YOUR_APPLICATION_ID&scope=bot+applications.commands&permissions=268487680
```

Open it, pick your server, **Authorize**. Discord creates a role named after the
bot. Then:

1. **Server Settings → Roles → drag the bot's role above `@gpu-watchers`.**
   Discord only lets a bot manage roles *below* its own; keep it directly above
   `@gpu-watchers` and below everything else, so the only role it could ever
   hand out is `@gpu-watchers`. (The code also only ever touches the one role ID
   in `config.toml`.) Without this step `/watch` replies "ask an admin", and an
   admin can still add the role by hand.
2. `#gpu-alerts` → Edit Channel → Permissions → **+** → the bot's role →
   **Send Messages ✓**, **Embed Links ✓**, **Mention @everyone, @here, and All
   Roles ✓** (so it can ping `@gpu-watchers` in this one channel; the code never
   pings @everyone or @here).
3. If you use the dashboard: `#gpu-status` → Edit Channel → Permissions → **+** →
   the bot's role → **View Channel ✓**, **Send Messages ✓**, **Attach Files ✓**.
4. Optional but tidy: Server Settings → **Integrations** → your bot →
   **Channels**: replace "All Channels" with `#gpu-bot`. The bot also enforces
   this itself.

If you skip the jobs webhook below, also add the bot's role to `#gpu-jobs` with
**Send Messages ✓** so it can post job alerts there.

## 4. Jobs webhook

`#gpu-jobs` → Edit Channel → **Integrations → Webhooks → New Webhook** → name it
→ **Copy Webhook URL** → put it in `.env` as `GPU_DIBS_DISCORD_JOBS_WEBHOOK=`.
Job alerts go through this webhook directly from `gpu_run.sh`, so they arrive
even if the bot is down. Anyone holding the URL can post to that channel: keep it
secret, delete and recreate it if it leaks.

## 5. IDs for config.toml

User Settings → **Advanced → Developer Mode: on**. Then right-click (long-press
on phones) → **Copy … ID**:

| config.toml key | right-click on |
|---|---|
| `guild_id` | the server icon |
| `alerts_channel_id` | `#gpu-alerts` |
| `commands_channel_ids` | `#gpu-bot` |
| `jobs_channel_id` | `#gpu-jobs` |
| `[dashboard] channel_id` | `#gpu-status` |
| `watchers_role_id` | Server Settings → Roles → `gpu-watchers` → ⋯ |
| `[[users]] discord_id` | each person in the member list |

The bot shows as offline until you start it.
