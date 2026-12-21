#!/usr/bin/env python3
"""Optional CPU llama-server --embeddings --pooling mean launcher on :18094 for EmbeddingGemma."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

DEFAULT_MODEL_CANDIDATES = [
    Path(r"C:\SenikTempData\models\embeddinggemma\embeddinggemma-300m-q8_0.gguf"),
    Path(r"C:\SenikTempData\models\embeddinggemma-300m-Q8_0.gguf"),
    Path(r"C:\SenikTempData\models\embeddinggemma-300m-f16.gguf"),
]
DEFAULT_SERVER_CANDIDATES = [
    Path(r"C:\SenikTempData\bin\llama_b12969_cuda124\llama-server.exe"),
    Path(r"C:\SenikTempData\bin\llama.cpp\llama-server.exe"),
]


def find_embedding_assets(model_override: Optional[str] = None) -> tuple[Optional[Path], Optional[Path]]:
    model: Optional[Path] = Path(model_override) if model_override else None
    if model and not model.is_file():
        model = None
    if model is None:
        for cand in DEFAULT_MODEL_CANDIDATES:
            if cand.is_file():
                model = cand
                break
        if model is None and Path(r"C:\SenikTempData\models").is_dir():
            for hit in Path(r"C:\SenikTempData\models").rglob("*embeddinggemma*.gguf"):
                model = hit
                break
    srv: Optional[Path] = None
    for cand in DEFAULT_SERVER_CANDIDATES:
        if cand.is_file():
            srv = cand
            break
    return model, srv


def build_embedding_cmd(model: Path, server: Path, *, host: str = "127.0.0.1", port: int = 18094) -> list[str]:
    return [
        str(server),
        "-m", str(model),
        "--host", host,
        "--port", str(port),
        "-ngl", "0",
        "--embeddings",
        "--pooling", "mean",
        "-c", "2048",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Start local CPU EmbeddingGemma server on :18094")
    ap.add_argument("--model", default=os.environ.get("SENIK_EMBEDDING_GGUF", ""))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model, srv = find_embedding_assets(args.model or None)
    if model is None or srv is None:
        print(f"[EmbeddingGemma] Missing asset (model={model}, server={srv}). MicroSenikCouncil will use deterministic fallback.")
        return 1
    cmd = build_embedding_cmd(model, srv, host=args.host, port=args.port)
    print(f"[EmbeddingGemma] Launching: {' '.join(cmd)}")
    if args.dry_run:
        return 0
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
