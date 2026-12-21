# Installation Guide

This guide walks you through installing **Senik v1.0** on Windows, macOS, or Linux.

## Requirements

- **Python 3.10+** (3.11 or 3.12 recommended)
- **Git**
- Optional: a local OpenAI-compatible inference server (`llama-server` from `llama.cpp`, or `ollama`) for local LLM execution.

## 1. Clone the Repository

```bash
git clone https://github.com/JesusAura999/Senik-v1.git
cd Senik-v1
```

## 2. Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Senik

Standard install:
```bash
pip install .
```

With optional features:
```bash
pip install ".[vision]"     # Image processing (Pillow, OpenCV, NumPy)
pip install ".[discord]"    # Discord bot (discord.py >= 2.4)
pip install ".[dev]"        # Testing & linting (pytest, ruff)
pip install ".[all]"        # All extras
```

Verify the installed CLI entrypoints:
```bash
senik --help
senik doctor
```

Installed commands: `senik`, `senik-gateway`, `senik-init`, and `senik-do`.

## 4. Connect Local Inference Backends

Senik connects to standard OpenAI-compatible HTTP endpoints. Configure them via environment variables or the Web UI **Config** tab:

| Env Var | Default | Purpose |
|---|---|---|
| `SENIK_GATEWAY_PORT` | `18080` | Gateway HTTP port |
| `SENIK_JETSON_URL` | `http://192.168.55.1:8082` | Companion / vision model endpoint |
| `SENIK_KNOX_LLM_URL` | `http://127.0.0.1:18091` | Code / architect model endpoint |
| `SENIK_EMBEDDING_URL` | `http://127.0.0.1:18094` | Embeddings server (`--embeddings --pooling mean`) |
| `SENIK_KOKORO_URL` | `http://127.0.0.1:8788` | Local Kokoro neural TTS server |

> **Tip:** You can start the Gateway even if only one backend is running â€” Senik automatically degrades gracefully and tracks online/offline nodes in `/watchdog/status`.

## 5. Run Opt-In Hardware Calibration

```bash
senik init
```
Accepting (`y`) lets Senik read your local OS, CPU, RAM, GPU, disk, and installed runtimes (`python`, `git`, `llama-server`, `ollama`), save `morph_harness/state/hardware_profile.json`, and tune recommended limits (context budget, step cap, quantization, concurrency).

## Troubleshooting

- **`senik` command not found:** Make sure your virtual environment is activated (`.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`).
- **Gateway returns offline nodes:** Run `senik doctor` to see which backend port is unreachable.
- **No GPU detected:** Senik still runs cleanly on CPU-only setups with `llama.cpp` or `ollama`.

## 6. Auto-Download Public Senik Models (Hugging Face)

Download all recommended public GGUF models in one command:
```bash
senik init --download-models
```
Or pick a subset (core, rchitect, embed) or preview first:
```bash
senik init --yes --models-dry-run
senik init --yes --download-models --models-set core,architect
```

| Model Repo | Key Files | Role |
|---|---|---|
| [Lysandra999/Senik-Core-4B-GGUF](https://huggingface.co/Lysandra999/Senik-Core-4B-GGUF) | senik-core-4b-v6-q4_k_m.gguf, senik-core-4b-mmproj-q8_0.gguf | Companion & Vision (:8082) |
| [Lysandra999/Senik-Architect-3B-GGUF](https://huggingface.co/Lysandra999/Senik-Architect-3B-GGUF) | senik-architect-3b-v2-q4_k_m.gguf, senik-architect-3b-v3-q4_k_m-vocabfixed.gguf | Code & Tools (:18091) |
| [Lysandra999/Senik-Embed-300M-GGUF](https://huggingface.co/Lysandra999/Senik-Embed-300M-GGUF) | embeddinggemma-2.gguf | Local Embeddings (:18094) |
| [Lysandra999/Senik-Voice-82M](https://huggingface.co/Lysandra999/Senik-Voice-82M) | kokoro-v1_0.pth, oices/am_fenrir.pt | Neural TTS (:8788) |
