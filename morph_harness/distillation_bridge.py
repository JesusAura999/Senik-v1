#!/usr/bin/env python3
"""Bridge DistillationHarvester queue into verified, scrubbed DPO training rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.distillation_harvester import (
    DEFAULT_QUEUE_PATH,
    scrub_text,
)

PENDING_SENTINEL = "[PENDING_MAXIMUM_RESCUE]"


def prompt_sha16(prompt: str) -> str:
    """Normalized SHA-256 16-char hash key for prompt deduplication and rescue lookup."""
    norm = " ".join(str(prompt or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".senik_dbridge_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def resolve_pending_rescue(
    queue_path: Optional[Path],
    prompt_hash: str,
    chosen_maximum: str,
    *,
    extra_forbidden: Iterable[str] = (),
) -> Dict[str, Any]:
    """Upgrade matching PENDING_MAXIMUM_RESCUE row(s) into training-ready DPO pairs."""
    qp = Path(queue_path) if queue_path is not None else DEFAULT_QUEUE_PATH
    if not qp.exists():
        return {"ok": True, "updated": 0, "reason": "queue_missing"}
    chosen_clean, _ = scrub_text(chosen_maximum, extra_forbidden=extra_forbidden)
    chosen_clean = chosen_clean.strip()
    if not chosen_clean or chosen_clean == PENDING_SENTINEL:
        return {"ok": False, "updated": 0, "reason": "empty_or_placeholder_chosen"}

    target_hash = str(prompt_hash or "").strip().lower()
    updated = 0
    rows: List[Dict[str, Any]] = []
    with qp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                str(rec.get("chosen_maximum") or "").strip() == PENDING_SENTINEL
                and prompt_sha16(str(rec.get("prompt") or "")) == target_hash
            ):
                rec["chosen_maximum"] = chosen_clean
                rec["resolved"] = True
                updated += 1
            rows.append(rec)

    if updated > 0:
        _atomic_write_jsonl(qp, rows)
    return {"ok": True, "updated": updated, "prompt_hash": target_hash}


def export_dpo_pairs(
    queue_path: Optional[Path] = None,
    *,
    promote_to: Optional[Path] = None,
    dry_run: bool = False,
    extra_forbidden: Iterable[str] = (),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read, validate, scrub, and deduplicate DPO rows from distillation_queue.jsonl."""
    qp = Path(queue_path) if queue_path is not None else DEFAULT_QUEUE_PATH
    stats: Dict[str, Any] = {
        "queue_path": str(qp),
        "total_read": 0,
        "pending_skipped": 0,
        "duplicates_dropped": 0,
        "scrub_rejected": 0,
        "ready_for_dpo": 0,
        "dry_run": bool(dry_run),
    }
    if not qp.exists():
        return [], stats

    seen: set[str] = set()
    ready: List[Dict[str, Any]] = []
    with qp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total_read"] += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats["scrub_rejected"] += 1
                continue

            raw_prompt = str(rec.get("prompt") or "").strip()
            raw_chosen = str(rec.get("chosen_maximum") or "").strip()
            raw_rejected = str(rec.get("rejected_local") or "").strip()

            if not raw_chosen or raw_chosen == PENDING_SENTINEL:
                stats["pending_skipped"] += 1
                continue
            if not raw_prompt or not raw_rejected or raw_chosen == raw_rejected:
                stats["scrub_rejected"] += 1
                continue

            p_clean, r1 = scrub_text(raw_prompt, extra_forbidden=extra_forbidden)
            c_clean, r2 = scrub_text(raw_chosen, extra_forbidden=extra_forbidden)
            j_clean, r3 = scrub_text(raw_rejected, extra_forbidden=extra_forbidden)
            if (r1 + r2 + r3) > 0:
                stats["scrub_rejected"] += 1
                continue

            ph = prompt_sha16(p_clean)
            if ph in seen:
                stats["duplicates_dropped"] += 1
                continue
            seen.add(ph)

            ready.append({
                "prompt": p_clean.strip(),
                "chosen": c_clean.strip(),
                "rejected": j_clean.strip(),
                "domain": "distillation_harvest",
                "bundle": "distillation_bridge_dpo",
                "source": "distillation_queue",
                "prompt_hash": ph,
                "tx_state": str(rec.get("tx_state") or "NONE"),
                "verified": True,
                "thinking_mode": "off",
            })

    stats["ready_for_dpo"] = len(ready)
    if promote_to is not None and not dry_run and ready:
        _atomic_write_jsonl(Path(promote_to), ready)
        stats["promoted_to"] = str(promote_to)
    return ready, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Export scrubbed DPO rows from distillation_queue.jsonl")
    ap.add_argument("--queue", default=str(DEFAULT_QUEUE_PATH))
    ap.add_argument("--promote-to", default="", help="Optional target JSONL output path")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    _, stats = export_dpo_pairs(
        Path(args.queue),
        promote_to=(Path(args.promote_to) if args.promote_to else None),
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
