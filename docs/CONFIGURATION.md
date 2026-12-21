# Configuration Guide

Senik persists live settings in `morph_harness/state/system_config.json` (excluded from Git via `.gitignore`). All updates made via the Web UI **Config** tab, CLI, Discord, or `PATCH /config` survive gateway restarts.

---

## Built-In Presets

Apply a preset via CLI (`senik config preset <name>`), Web UI (**Config** tab), Discord (`!preset <name>`), or `POST /config/preset`:

| Preset | Behavior |
|---|---|
| `sovereign_local_ide` | Forces local-only inference, disables external web access, optimizes coding/IDE tools |
| `companion_vision` | Enables companion chat, vision capture, and voice-friendly defaults |
| `max_safety_lockdown` | Enables Privacy Shutter, disables web access, tightens approval requirements |
| `full_autonomous` | Enables full autonomous multi-step execution and standard web/tool access |

---

## CLI Configuration Commands

```bash
senik config show
senik config set engine.max_steps 12
senik config set web.enabled false
senik config preset sovereign_local_ide
senik config reset
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/config` | Read active configuration |
| `PATCH` | `/config` | Patch nested keys (persisted to disk) |
| `POST` | `/config/preset` | Apply a named preset (`{"preset": "..."}`) |
| `POST` | `/config/reset` | Restore default configuration |
| `GET` | `/system/profile` | Read saved hardware profile (if created) |
| `POST` | `/system/diagnose` | Run opt-in hardware scan (requires `{"consent": true}`) |

---

## Key Safety Toggles

- **Sovereign Local:** Strips external web tools and keeps all execution local.
- **Privacy Shutter (`security.privacy_shutter`):** Blocks `/api/eyes/*` vision capture routes with `HTTP 403`.
- **Approval Gate:** High-impact or destructive actions pause until approved via CLI (`[y/N]`), Web UI, or Discord (`!approve <id>`).
