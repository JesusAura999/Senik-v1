# Quickstart Guide (First 5 Minutes)

Once Senik is installed, start the gateway:

```bash
senik start
```

Open **`http://127.0.0.1:18080/ui`** in your browser.

---

## 1. Web UI (`/ui`)

The Web UI has 6 main tabs:
- **Chat** — Live SSE conversation, streaming steps, citations, and optional Kokoro voice playback.
- **IDE** — Workspace file explorer, `@file` picker, live task plan, unified diff preview, cancel button, session switcher, and one-click **Revert**.
- **Memory** — View and filter stored episodic notes.
- **Pulse** — Live cluster status and health summary.
- **Docs** — Quick reference view.
- **Learning** — Inspect harvested compaction/training data.
- **Config** — Live toggles, 4 presets, Privacy Shutter, Sovereign Local mode, Agency sweep, and opt-in Hardware Diagnostic.

### Try These Prompts First
1. **Chat:** `Give me a quick overview of what my cluster has online right now.`
2. **Code (`IDE` tab):** `Create hello_senik.py with an add(a, b) function and test_hello_senik.py, then run pytest.`
3. **File Reference (`IDE` tab):** `@README.md Summarize this project in 4 bullet points.`
4. **Rollback:** Click **Revert** on the edit turn to restore the workspace automatically.

---

## 2. CLI REPL (`senik repl`)

Start an interactive terminal session:
```bash
senik repl
```

Useful REPL commands:
```text
/status                  # Gateway & cluster status
/watchdog                # Live node watchdog health
/config                  # Show active persisted settings
/preset sovereign_local_ide
/toggle web.enabled on
/sessions                # List persistent sessions
/use <session_id>        # Resume a Web UI or Discord session
/revert                  # Roll back the last turn's file edits
/files                   # List workspace files in session
/plan                    # Inspect active task plan
/edge                    # KV-prefix cache & latency telemetry
/agency tick             # Run a proactive workspace/cluster check
/diagnose                # Run opt-in hardware diagnostic
/exit                    # Quit REPL
```

One-shot mode:
```bash
senik do "Summarize @README.md in 3 concise lines"
```

### CLI Power-User Cheat Sheet

- **Zero-friction launch:** Run bare `senik` in any repo folder to open the interactive REPL bound to your current working directory. Pass `--auto-start` if the Gateway isn't running yet.
- **Unix stdin piping:** Pipe diffs, logs, or code into one-shot mode (up to 32 KB):
  ```bash
  git diff | senik do "review this diff for bugs"
  pytest -q | senik do "explain the failing test" --mode code --json
  ```
- **Tab autocomplete & history:** Press `Tab` for `/` commands, `@relative/file` paths (auto-ignoring `.git`, `venv`, `__pycache__`, `node_modules`), `/preset` names, `/mode` values, and `/toggle` dot-keys. History persists at `~/.senik/repl_history`. Use trailing `\` or `Esc+Enter` for multi-line prompts.
- **Instant local shell (`!`):** Run commands inside your active workspace without leaving Senik:
  ```text
  !pytest -q
  !git status
  /attach                  # Attach last shell output to your next prompt
  @last_cmd why did this fail?
  ```
- **Workspace navigation & edits:**
  ```text
  /cd <path>               # Switch active workspace
  /tree [depth]            # Rich file tree (ASCII fallback on non-UTF8)
  /view <path> [start:end] # Syntax-highlighted code viewer with line numbers
  /diff                    # Last turn unified diff (or live git diff)
  /new [title]             # Create a new persistent session in active workspace
  /revert                  # Roll back the last transactional edit turn
  ```
- **Mode & hardware control plane:**
  ```text
  /mode <casual|standard|deep|code|research|maximum>
  /local [on|off]          # View or toggle sovereign local-only mode
  /escalate [on|off]       # View or toggle stall escalation
  /vision on|off|shutter|unshutter|status
  /voice on|off            # Toggle TTS playback
  /face on|off             # Toggle face bridge
  /config [section]        # Inspect full or filtered config
  /agency [tick|watch <dir>]
  /diagnose [--apply|--yes]
  ```

---

## 3. Cross-Surface Continuity

Web UI, CLI, and Discord share the same persistent SQLite session store (`morph_harness/state/senik_sessions.db`):
1. Start a session in **Web UI** (`IDE` tab) or **Discord** (`!session new <workspace>`).
2. Run `/use <session_id>` inside **`senik repl`**.
3. Keep talking or editing files seamlessly across surfaces.
