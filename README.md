<div align="center">

# Senik v1.0

**Local-First, Multi-Surface Autonomous AI Workspace**

Chat · Autonomous Coding · Web UI Control Plane · CLI REPL · Discord Bot · Vision & Neural Voice

[![Version](https://img.shields.io/badge/version-1.0.0-00e5ff?style=for-the-badge)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](docs/INSTALL.md)
[![Local-First](https://img.shields.io/badge/architecture-local--first-22c55e?style=for-the-badge)](docs/ARCHITECTURE.md)
[![License](https://img.shields.io/badge/license-proprietary-f59e0b?style=for-the-badge)](LICENSE)

</div>

---

Senik coordinates local LLM inference, autonomous multi-step tool execution, cross-surface persistent sessions, transactional file rollback, live configuration control, vision, neural TTS, and Discord behind **one unified OpenAI-compatible gateway** (`http://127.0.0.1:18080`).

---

## Highlights

- **Unified Multi-Surface Workspace** — Same sessions, memory, approvals, and config across **Web UI (`/ui`)**, **CLI (`senik repl` / `senik do`)**, and **Discord**.
- **Autonomous Agent Engine** — Plain-English task routing with live task plans, `@file` mentions, safe git tools, targeted `pytest` verification, and automatic retry/escalation.
- **Transactional Rollback (`AgentTransaction`)** — Every multi-step edit snapshots original files so you can **Revert** any turn cleanly with one click or command.
- **Live Web UI Control Plane (`Config` Tab)** — Toggle Sovereign Local mode, Privacy Shutter, agency sweeps, step budgets, and 4 built-in presets (`sovereign_local_ide`, `companion_vision`, `max_safety_lockdown`, `full_autonomous`) with disk persistence.
- **Opt-In Hardware Calibration (`senik init`)** — Explicit `[y/N]` consent gate before inspecting OS, CPU, RAM, GPU, and runtimes; tailors recommended defaults to your hardware automatically.
- **2-Node Watchdog & Edge Telemetry** — Tracks cluster health, KV-prefix cache warm-vs-cold speedup, and proactive repo/test alerts.
- **Local-First & Zero Telemetry** — Runs on your hardware by default; no secrets, databases, or local profiles are ever committed.

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI (/ui)\nChat · IDE · Config"] --> GW
    CLI["CLI (senik)\nREPL · do · doctor"] --> GW
    DISC["Discord Bot\nSlash & !commands"] --> GW

    GW["Unified Gateway\n127.0.0.1:18080"]
    GW --> CORE["Companion & Vision Node\n(e.g. Jetson :8082)"]
    GW --> ARCH["Code & Architecture Node\n(e.g. Workstation :18091)"]
    GW --> EMB["Local Embeddings\n(:18094)"]
    GW --> TTS["Neural TTS (Kokoro)\n(:8788)"]
    GW --> STORE[("Sessions & Config\nmorph_harness/state/")]
```

| Surface / Node | Default Endpoint | Role |
|---|---|---|
| **Unified Gateway & Web UI** | `http://127.0.0.1:18080` (`/ui`) | Central router, SSE streaming, IDE workspace, config control plane |
| **Companion / Vision Node** | `http://192.168.55.1:8082` | Chat, vision, and multi-party companion inference |
| **Code & Architecture Node** | `http://127.0.0.1:18091` | Code generation, repo mapping, and multi-file editing |
| **Embeddings Service** | `http://127.0.0.1:18094` | Local CPU embeddings for semantic routing & RAG |
| **Neural TTS** | `http://127.0.0.1:8788` | Local Kokoro neural voice synthesis |
| **Discord Bridge** | `senik_discord/` | Single-instance `discord.py` bot wired to the Gateway |

---

## Quickstart (3 Steps)

### 1. Install
```bash
git clone https://github.com/JesusAura999/Senik-v1.git
cd Senik-v1
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install .
```
Optional extras:
```bash
pip install ".[vision]"     # Pillow, OpenCV, NumPy
pip install ".[discord]"    # discord.py >= 2.4
pip install ".[dev]"        # pytest, ruff
pip install ".[all]"        # everything above
```

### 2. Calibrate for Your Hardware (Opt-In)
```bash
senik init
```
Senik asks for explicit **`[y/N]`** consent before inspecting your system (OS, CPU, RAM, GPU, disk, and installed runtimes). Use `--yes` to accept non-interactively or `--no` to decline.

### 3. Start & Open the Web UI
```bash
senik start
```
Open **`http://127.0.0.1:18080/ui`** in your browser.

---

## CLI Cheat Sheet

```bash
senik init [--yes|--no]                 # Opt-in hardware calibration
senik doctor                            # Read-only health check
senik start [--port 18080]              # Start the Unified Gateway
senik do "<task prompt>"                # Run a single autonomous task
senik repl                              # Launch the interactive REPL
senik config show                       # Print active config
senik config set engine.max_steps 12    # Update a dotted config key
senik config preset sovereign_local_ide # Apply a built-in preset
senik config reset                      # Reset config to defaults
```

Console scripts installed automatically: `senik`, `senik-gateway`, `senik-init`, `senik-do`.

---

## Documentation Guides

| Guide | What It Covers |
|---|---|
| **[Install Guide](docs/INSTALL.md)** | Windows/Linux/macOS setup, venvs, extras, local inference backends |
| **[Quickstart Guide](docs/QUICKSTART.md)** | First 5 minutes across Web UI, CLI REPL, and sample prompts |
| **[Configuration Guide](docs/CONFIGURATION.md)** | Presets, Sovereign Local, Privacy Shutter, all `system_config.json` keys |
| **[Discord Bot Setup](docs/DISCORD_SETUP.md)** | Creating your bot token, creator auth, slash & `!` commands |
| **[Architecture Guide](docs/ARCHITECTURE.md)** | Gateway pipeline, sessions, rollback transactions, watchdog, agency |

---

## Security & Privacy

- **Explicit Consent:** Hardware diagnostics (`senik init` / `/system/diagnose`) never run unless `consent=true`.
- **Sovereign Local Mode:** One toggle strips external web access and forces local-only inference.
- **Privacy Shutter:** One toggle blocks vision capture endpoints (`HTTP 403`) until re-enabled.
- **Approval Gates:** High-blast-radius or destructive actions pause for explicit user confirmation (`[y/N]` / `!approve`).
- **Clean Public Tree:** Zero `.env` files, API keys, tokens, databases, or private local logs are included.

---

## License

Proprietary software by **Senik AI Technologies LLC**. All rights reserved. See [LICENSE](LICENSE).  
Third-party dependencies and models remain subject to their respective licenses.
