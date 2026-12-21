# Architecture Guide

Senik v1.0 is organized around a single FastAPI gateway (`morph_harness/senik_gateway.py`) that unifies inference routing, autonomous execution, session persistence, safety controls, and multi-surface clients.

## Core Modules (`morph_harness/`)

| Module | Responsibility |
|---|---|
| `senik_gateway.py` | OpenAI-compatible HTTP/SSE server (`:18080`), Web UI (`/ui`), control-plane routes |
| `autonomous_engine.py` | Plain-English task routing, step planning, execution loop, escalation, approval pause/resume |
| `tool_registry.py` | Self-describing workspace, code, shell, git, and search tools with blast-radius metadata |
| `agent_tx.py` | `AgentTransaction` — snapshots original file bytes for atomic rollback & staged side effects |
| `session_store.py` | Cross-surface SQLite session store shared across Web UI, CLI, and Discord |
| `system_config.py` | Persistent live configuration, 4 presets, and safety/privacy toggles |
| `system_diagnostics.py` | Opt-in (`consent=true`) hardware profiler & auto-tailor recommendations |
| `watchdog.py` | 2-node health monitoring (`Jetson :8082` + `KNOX :18091`) |
| `edge_optimizer.py` | KV-prefix cache telemetry and warm/cold latency tracking |
| `agency_daemon.py` | Lightweight proactive workspace/test sweep daemon |
| `behavioral_sentinel.py` | Inline tool-result anomaly checks & interrupt scoring |
| `identity_graph.py` | Scope-filtered entity facts to prevent cross-channel context bleed |
| `inner_state.py` | Shared cognitive load / mood state bus for UI and face animations |
| `cli_entry.py` | Console entrypoints (`senik`, `senik-gateway`, `senik-init`, `senik-do`) |

## Key API Routes

- **Core:** `GET /health`, `GET /watchdog/status`, `GET /inner-state`, `GET /edge/telemetry`, `GET /agency/status`, `POST /agency/tick`
- **Config:** `GET /config`, `PATCH /config`, `POST /config/preset`, `POST /config/reset`, `POST /system/diagnose`, `GET /system/profile`
- **Runs:** `POST /run`, `POST /run/async`, `GET /run/{id}/status`, `GET /run/{id}/stream`, `POST /run/{id}/cancel`, `POST /run/approve`
- **Sessions:** `GET /sessions`, `POST /sessions`, `GET /sessions/{id}`, `POST /sessions/{id}/run`, `POST /sessions/{id}/revert`
- **Web UI:** `GET /ui`, `GET /ui/api/health-summary`, `GET /ui/api/tree`, `GET /ui/api/file`
- **Vision (Privacy Shutter gated):** `GET /api/eyes/status`, `POST /api/eyes/capture`, `GET /api/presence`

## Verification

Run the included hygiene scanner and unit tests locally:
```bash
python scripts/audit_release_hygiene.py
pytest -q
```
