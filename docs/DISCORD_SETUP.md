# Discord Bot Setup

The `senik_discord/` package is a single-instance `discord.py` bot that connects directly to the Unified Gateway (`http://127.0.0.1:18080`).

## 1. Install Discord Dependencies

```bash
pip install ".[discord]"
```

## 2. Create a Discord Bot Application

1. Open the [Discord Developer Portal](https://discord.com/developers/applications) and create an application.
2. Under **Bot**, create a bot user and copy its **Token**.
3. Enable **Message Content Intent**.
4. Invite the bot to your server using OAuth2 URL Generator (`bot`, `applications.commands` scopes).

## 3. Configure Environment Variables

Create a local `.env` file (never commit it):

```dotenv
DISCORD_TOKEN=your_discord_bot_token_here
SENIK_GATEWAY_URL=http://127.0.0.1:18080
SENIK_CREATOR_IDS=your_numeric_discord_user_id
```

## 4. Run the Bot

```bash
python senik_discord/run_discord.py
```

The bot enforces an OS file lock (`morph_harness/state/senik_discord.lock`) so duplicate processes cannot accidentally double-reply.

## 5. Available Commands

**Slash commands:** `/maximum`, `/normal`, `/mode` (plus guild-synced commands).

**Creator-only `!` commands:**
```text
!watchdog                      # Check 2-node cluster health
!config                        # View active config summary
!toggle <section.key> on|off   # Toggle a live config key
!preset <name>                 # Switch preset
!local on|off                  # Toggle Sovereign Local mode
!edge                          # View KV-prefix cache & latency telemetry
!agency [tick]                 # Check or run proactive agency sweep
!session new <workspace>       # Create a persistent session
!session list                  # List sessions
!session use <id>              # Switch active session
!tree [session_id]             # View workspace file tree
!revert [session_id]           # Roll back last turn's edits
!approve <id> / !deny <id>     # Approve or reject pending action
!cancel <run_id>               # Cancel an active run
```
