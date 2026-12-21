#!/usr/bin/env python3
"""Full-Tree Release Hygiene Audit for MultiAgenticSenik.

Scans ALL tracked/active non-ignored files under MultiAgenticSenik/
(skipping only itself, .git, __pycache__, binary files, and backup/archive artifacts)
for BOTH:
  1. Zero-Tell forbidden token hashes (reused from scripts/audit_zero_tell_repo.py).
  2. Proprietary legacy markers (macro[-_ ]senik / micro[-_ ]senik / :8092).

Reports exact offending file:line matches and exits 0 iff BOTH hit counts are 0.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

MULTI_DIR = Path(__file__).resolve().parents[1]
SELF_REL = "scripts/audit_release_hygiene.py"

if str(MULTI_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(MULTI_DIR / "scripts"))

import audit_zero_tell_repo as _zt_mod  # noqa: E402

_FORBIDDEN_HASHES: Set[str] = set(_zt_mod._FORBIDDEN_HASHES)
_TOKEN_RE = _zt_mod._TOKEN_RE

PROPRIETARY_RE = re.compile(r"(?:macro[-_ ]senik|micro[-_ ]senik|:8092)", re.IGNORECASE)

_SKIP_DIRS: Set[str] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "target",
    "_archive",
    "backup",
    "backups",
    "eval_runs",
    ".swarm",
    "venv",
}

_BINARY_EXTS: Set[str] = {
    ".bak", ".orig", ".zip", ".tar", ".gz", ".7z", ".gguf", ".bin", ".pt", ".pth",
    ".safetensors", ".onnx", ".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".svgz",
    ".wav", ".mp3", ".ogg", ".opus", ".m4a", ".flac", ".mp4", ".mov", ".webm", ".mkv",
    ".pdf", ".pyc", ".pyo", ".pyd", ".dll", ".exe", ".so", ".dylib", ".whl", ".ttf", ".otf",
    ".woff", ".woff2", ".npz", ".npy", ".pkl", ".pickle", ".lockb",
}


def _should_skip_rel(rel_posix: str) -> bool:
    if rel_posix == SELF_REL:
        return True
    parts = rel_posix.split("/")
    for part in parts[:-1]:
        if part in _SKIP_DIRS or part.startswith(".venv"):
            return True
    name_low = parts[-1].lower()
    if name_low.endswith((".bak", ".orig", ".backup")):
        return True
    ext = Path(name_low).suffix
    if ext in _BINARY_EXTS:
        return True
    return False


def _is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except Exception:
        return True


def collect_active_files(root: Path = MULTI_DIR) -> List[Path]:
    """Return all git-tracked and untracked non-ignored files under root."""
    rel_paths: Set[str] = set()
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "."],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                rel = line.strip().replace("\\", "/")
                if rel and not _should_skip_rel(rel):
                    rel_paths.add(rel)
    except Exception:
        rel_paths.clear()

    if not rel_paths:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".venv")]
            for fn in filenames:
                p = Path(dirpath) / fn
                rel = p.relative_to(root).as_posix()
                if not _should_skip_rel(rel):
                    rel_paths.add(rel)

    files: List[Path] = []
    for rel in sorted(rel_paths):
        p = root / rel
        if p.is_file() and not _is_binary(p):
            files.append(p)
    return files


def scan_full_tree(root: Path = MULTI_DIR) -> Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]]]:
    zt_matches: List[Dict[str, Any]] = []
    prop_matches: List[Dict[str, Any]] = []
    files = collect_active_files(root)

    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            low = line.lower()

            # 1. Zero-Tell SHA-256 fingerprint match
            zt_found: Set[str] = set()
            for tok in _TOKEN_RE.findall(low):
                for cand in (tok, tok.lstrip(".")):
                    if not cand:
                        continue
                    h = hashlib.sha256(cand.encode("utf-8")).hexdigest()[:16]
                    if h in _FORBIDDEN_HASHES:
                        zt_found.add(h)
            if zt_found:
                zt_matches.append({
                    "loc": f"{rel}:{lineno}",
                    "hashes": sorted(zt_found),
                })

            # 2. Proprietary legacy marker match
            m_list = sorted({m.group(0) for m in PROPRIETARY_RE.finditer(line)})
            if m_list:
                prop_matches.append({
                    "loc": f"{rel}:{lineno}",
                    "markers": m_list,
                })

    return len(files), zt_matches, prop_matches


def main() -> int:
    files_scanned, zt_matches, prop_matches = scan_full_tree(MULTI_DIR)
    zt_count = len(zt_matches)
    prop_count = len(prop_matches)
    report: Dict[str, Any] = {
        "files_scanned": files_scanned,
        "zero_tell_hits_count": zt_count,
        "zero_tell_hits": [f"{m['loc']} ({','.join(m['hashes'])})" for m in zt_matches],
        "proprietary_hits_count": prop_count,
        "proprietary_hits": [f"{m['loc']} ({','.join(m['markers'])})" for m in prop_matches],
        "pass": (zt_count == 0) and (prop_count == 0),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
