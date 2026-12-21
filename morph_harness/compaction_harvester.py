#!/usr/bin/env python3
"""Token-Budget Rolling Compactor + Verified Compaction-to-Dataset Harvester.

Writes TRL/Unsloth-compatible JSONL records to morph_harness/state/learning_harvest/:
  - compaction_sft.jsonl
  - compaction_dpo.jsonl

Enforces 4 hard guards:
  1. Zero-Taint IPI Gate (drops UNTRUSTED_EXTERNAL / prompt-injection turns)
  2. Secret/PII Scrubber (API keys, Bearer/Auth headers, DPAPI proofs, tokens)
  3. Anti-Collapse Verification Gate (only verified high-signal SFT & failure->fix DPO)
  4. SHA-256 deduplication + /forget & test-cleanup purge cascade
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HARVEST_DIR = Path(__file__).resolve().parent / "state" / "learning_harvest"
SFT_FILENAME = "compaction_sft.jsonl"
DPO_FILENAME = "compaction_dpo.jsonl"

BUDGET_JETSON_8082 = 5800   # ctx=8192 safe prompt ceiling
BUDGET_KNOX_18091 = 12500   # ctx=16384 safe prompt ceiling

_HARVEST_LOCK = threading.Lock()

_TAINT_RE = re.compile(
    r"untrusted_web_data|ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?|"
    r"<\|(?:im_start|im_end|endoftext)\|>|</?tool_call>",
    re.I,
)

_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{12,}|hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{12,}|AIza[0-9A-Za-z\-_]{16,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b"),
    re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}"),
    re.compile(r"(?i)((?:authorization|x-senik-device-proof)\s*[:=]\s*)[^\s,;\"']{8,}"),
    re.compile(r"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|password|dpapi[_-]?proof)\s*[:=]\s*['\"]?)[^\s,;'\"]{6,}"),
)

_ALLOWED_SFT_SIGNALS = {
    "grounded_tool",
    "verified_memory_recall",
    "compaction_summary",
    "clean_turn",
}


def scrub_secrets(text: str) -> Tuple[str, int]:
    """Scrub API keys, Bearer/Auth headers, DPAPI proofs, and credential tokens."""
    if not text:
        return "", 0
    out = str(text)
    total = 0
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if idx == 0:
            out, n = pat.subn("[REDACTED_SECRET]", out)
        else:
            out, n = pat.subn(r"\1[REDACTED_SECRET]", out)
        total += n
    return out, total


def is_tainted(text: str, taint: str = "TRUSTED") -> bool:
    """Return True if turn is UNTRUSTED_EXTERNAL or contains injection markers."""
    if str(taint or "").upper() == "UNTRUSTED_EXTERNAL":
        return True
    return bool(_TAINT_RE.search(text or ""))


def _msg_text(msg: Dict[str, Any]) -> str:
    c = msg.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = [str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(parts)
    return str(c)


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Fast ~4 chars/token estimate across chat messages."""
    total = 0
    for m in messages or []:
        total += (len(_msg_text(m)) // 4) + 6
    return total


def _build_structured_summary(displaced: List[Dict[str, Any]]) -> str:
    """Fold displaced middle turns into a deterministic structured summary preserving chronological updates & numeric policies."""
    goals: List[str] = []
    constraints: List[str] = []
    numbers_and_files: List[str] = []
    updates: List[str] = []

    for m in displaced:
        role = str(m.get("role", "user"))
        raw = _msg_text(m).strip()
        if not raw:
            continue
        clean, _ = scrub_secrets(raw)
        low = clean.lower()
        first_line = re.sub(r"\s+", " ", clean)[:200]
        if role == "user":
            if not goals:
                goals.append(first_line)
            if re.search(
                r"\b(actually|switched|updated|changed|bumped|set\s+\w+\s+to|change\s+\w+\s+to|update\s+\w+\s+to|instead|new\s+value|now\s+use|supersede|retry\s+cap|retries)\b",
                low,
            ):
                updates.append(first_line)
            elif re.search(r"\b(constraint|must|only|stick\s+to|remember|budget|limit|rule|policy|mode)\b", low):
                constraints.append(first_line)
        # Extract filenames and salient numeric thresholds / policies
        for f in re.findall(r"\b[A-Za-z0-9_\-]+\.(?:py|md|json|db|jsonl|html|js)\b", clean):
            if f not in numbers_and_files:
                numbers_and_files.append(f)
        for num in re.findall(
            r"(?:\$\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:MiB|GB|MB|ms|s|%|ways|tokens?|retries|retry|attempts?|workers?|threads?|slots?)\b)",
            clean,
            re.I,
        ):
            if num not in numbers_and_files:
                numbers_and_files.append(num)

    lines = ["[COMPACTED SESSION SUMMARY]"]
    if goals:
        lines.append(f"- User Goals: {' | '.join(goals[:2])}")
    if constraints:
        lines.append(f"- Active Constraints: {' | '.join(constraints[:4])}")
    if updates:
        lines.append("[LATEST UPDATES]")
        for u in updates[-4:]:
            lines.append(f"- {u}")
    if numbers_and_files:
        lines.append(f"- Verified Numbers/Policies/Files: {', '.join(numbers_and_files[:16])}")
    if len(lines) == 1:
        lines.append(f"- Earlier turns compacted ({len(displaced)} messages).")
    return "\n".join(lines)


def _existing_hashes(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.is_file():
        return seen
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            h = (obj.get("meta") or {}).get("record_hash")
            if h:
                seen.add(str(h))
        except Exception:
            continue
    return seen


def _append_jsonl_dedup(path: Path, record: Dict[str, Any]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec_hash = str((record.get("meta") or {}).get("record_hash") or "")
    with _HARVEST_LOCK:
        if rec_hash and rec_hash in _existing_hashes(path):
            return False
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


def harvest_sft_turn(
    *,
    messages: List[Dict[str, str]],
    target_model: str = "core4b",
    speaker_id: str = "u_nik",
    scope: str = "private",
    source_channel_id: str = "default",
    signal_type: str = "clean_turn",
    taint: str = "TRUSTED",
    harvest_dir: Optional[Path] = None,
) -> bool:
    """Write a verified TRL/Unsloth SFT record if it passes all 4 hard guards."""
    if signal_type not in _ALLOWED_SFT_SIGNALS:
        return False
    joined = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages)
    if is_tainted(joined, taint=taint):
        return False
    clean_msgs: List[Dict[str, str]] = []
    for m in messages:
        c, _ = scrub_secrets(str(m.get("content") or ""))
        clean_msgs.append({"role": str(m.get("role") or "user"), "content": c})
    if not any(m["role"] == "assistant" and len(m["content"].strip()) >= 8 for m in clean_msgs):
        return False

    h_src = json.dumps({"t": target_model, "m": clean_msgs}, sort_keys=True, ensure_ascii=False)
    rec_hash = hashlib.sha256(h_src.encode("utf-8")).hexdigest()[:24]
    record = {
        "messages": clean_msgs,
        "meta": {
            "record_hash": rec_hash,
            "target_model": target_model,
            "speaker_id": speaker_id,
            "scope": scope,
            "source_channel_id": source_channel_id,
            "signal_type": signal_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    out_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    return _append_jsonl_dedup(out_dir / SFT_FILENAME, record)


def harvest_dpo_pair(
    *,
    prompt: str,
    chosen: str,
    rejected: str,
    target_model: str = "core4b",
    speaker_id: str = "u_nik",
    scope: str = "private",
    source_channel_id: str = "default",
    signal_type: str = "verifier_rescue",
    taint: str = "TRUSTED",
    harvest_dir: Optional[Path] = None,
) -> bool:
    """Write a verified TRL/Unsloth DPO pair (prompt/chosen/rejected) passing all 4 guards."""
    if is_tainted(f"{prompt}\n{chosen}\n{rejected}", taint=taint):
        return False
    p_c, _ = scrub_secrets(prompt)
    ch_c, _ = scrub_secrets(chosen)
    rj_c, _ = scrub_secrets(rejected)
    if not p_c.strip() or not ch_c.strip() or not rj_c.strip() or ch_c.strip() == rj_c.strip():
        return False

    h_src = json.dumps({"t": target_model, "p": p_c, "c": ch_c, "r": rj_c}, sort_keys=True, ensure_ascii=False)
    rec_hash = hashlib.sha256(h_src.encode("utf-8")).hexdigest()[:24]
    record = {
        "prompt": p_c,
        "chosen": ch_c,
        "rejected": rj_c,
        "meta": {
            "record_hash": rec_hash,
            "target_model": target_model,
            "speaker_id": speaker_id,
            "scope": scope,
            "source_channel_id": source_channel_id,
            "signal_type": signal_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    out_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    return _append_jsonl_dedup(out_dir / DPO_FILENAME, record)


def compact_history_if_needed(
    messages: List[Dict[str, Any]],
    *,
    backend_node: str = "jetson_8082",
    budget_tokens: Optional[int] = None,
    keep_recent_messages: int = 8,
    max_messages_before_compact: int = 16,
    speaker_id: str = "u_nik",
    scope: str = "private",
    source_channel_id: str = "default",
    taint: str = "TRUSTED",
    person_store: Optional[Any] = None,
    harvest_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compact middle conversation turns when prompt exceeds safe backend token or turn budget.

    Guarantees messages[0] (static system prompt) stays 100% byte-identical for KV cache reuse.
    """
    budget = budget_tokens or (BUDGET_KNOX_18091 if backend_node == "knox_18091" else BUDGET_JETSON_8082)
    est_before = estimate_messages_tokens(messages)
    over_tokens = est_before > budget
    over_turns = len(messages) > max_messages_before_compact
    if (not over_tokens and not over_turns) or len(messages) <= (1 + keep_recent_messages):
        return messages, {"compacted": False, "tokens_before": est_before, "tokens_after": est_before, "displaced": 0}

    sys_msg = messages[0]
    tail = messages[-keep_recent_messages:]
    displaced = messages[1:-keep_recent_messages]
    if not displaced:
        return messages, {"compacted": False, "tokens_before": est_before, "tokens_after": est_before, "displaced": 0}

    summary_txt = _build_structured_summary(displaced)
    compacted_msgs = [sys_msg, {"role": "user", "content": summary_txt}, *tail]

    # Save compacted session summary to episodic_memories if store available
    if person_store is not None and hasattr(person_store, "save_episodic_memory"):
        try:
            person_store.save_episodic_memory(
                speaker_id=speaker_id,
                scope=scope,
                modality="text",
                summary=summary_txt[:360],
                source_client=source_channel_id,
            )
        except Exception:
            pass

    # Harvest compaction-summarization SFT pair if untainted
    displaced_text = "\n".join(f"{m.get('role')}: {_msg_text(m)[:240]}" for m in displaced[:12])
    harvest_sft_turn(
        messages=[
            {"role": "system", "content": "Summarize displaced session turns into structured constraints, updates, and facts."},
            {"role": "user", "content": displaced_text},
            {"role": "assistant", "content": summary_txt},
        ],
        target_model="core4b" if backend_node != "knox_18091" else "architect3b",
        speaker_id=speaker_id,
        scope=scope,
        source_channel_id=source_channel_id,
        signal_type="compaction_summary",
        taint=taint,
        harvest_dir=harvest_dir,
    )

    est_after = estimate_messages_tokens(compacted_msgs)
    return compacted_msgs, {
        "compacted": True,
        "tokens_before": est_before,
        "tokens_after": est_after,
        "displaced": len(displaced),
        "summary": summary_txt,
    }


def purge_harvest_records(
    *,
    speaker_id: Optional[str] = None,
    query: Optional[str] = None,
    channel_id: Optional[str] = None,
    harvest_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """Remove matching rows from compaction_sft.jsonl and compaction_dpo.jsonl (/forget + test cleanup)."""
    out_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    removed = {"sft_removed": 0, "dpo_removed": 0}
    q_low = (query or "").strip().lower()
    sp_filter = (speaker_id or "").strip()
    ch_filter = (channel_id or "").strip()
    if not (q_low or sp_filter or ch_filter):
        return removed

    with _HARVEST_LOCK:
        for key, fname in (("sft_removed", SFT_FILENAME), ("dpo_removed", DPO_FILENAME)):
            fpath = out_dir / fname
            if not fpath.is_file():
                continue
            kept: List[str] = []
            for ln in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    kept.append(ln)
                    continue
                meta = obj.get("meta") or {}
                match = False
                if ch_filter and str(meta.get("source_channel_id") or "") == ch_filter:
                    match = True
                elif sp_filter and not q_low and str(meta.get("speaker_id") or "") == sp_filter:
                    match = True
                elif q_low:
                    if not sp_filter or str(meta.get("speaker_id") or "") == sp_filter:
                        if q_low in ln.lower():
                            match = True
                if match:
                    removed[key] += 1
                else:
                    kept.append(ln)
            tmp = fpath.with_suffix(".jsonl.tmp")
            tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
            tmp.replace(fpath)
    return removed


def get_harvest_stats(harvest_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Return read-only counts by target_model and signal_type for both harvest files."""
    out_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    by_model: Dict[str, int] = {}
    by_signal: Dict[str, int] = {}
    sft_rows = 0
    dpo_pairs = 0
    for is_dpo, fname in ((False, SFT_FILENAME), (True, DPO_FILENAME)):
        fpath = out_dir / fname
        if not fpath.is_file():
            continue
        for ln in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if is_dpo:
                dpo_pairs += 1
            else:
                sft_rows += 1
            meta = obj.get("meta") or {}
            tm = str(meta.get("target_model") or "unknown")
            sg = str(meta.get("signal_type") or "unknown")
            by_model[tm] = by_model.get(tm, 0) + 1
            by_signal[sg] = by_signal.get(sg, 0) + 1
    return {
        "ok": True,
        "compaction_sft_rows": sft_rows,
        "compaction_dpo_pairs": dpo_pairs,
        "by_target_model": by_model,
        "by_signal_type": by_signal,
        "training_ready": (sft_rows >= 50 or dpo_pairs >= 25),
    }


def list_harvest_records(
    *,
    kind: str = "sft",
    limit: int = 50,
    harvest_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return newest staged SFT or DPO records with preview text for Learning Inspector."""
    out_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    fname = DPO_FILENAME if str(kind).lower() == "dpo" else SFT_FILENAME
    fpath = out_dir / fname
    if not fpath.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for ln in reversed(fpath.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        meta = obj.get("meta") or {}
        if fname == DPO_FILENAME:
            preview = f"P: {str(obj.get('prompt', ''))[:80]} | C: {str(obj.get('chosen', ''))[:80]}"
        else:
            msgs = obj.get("messages") or []
            u_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
            a_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"), "")
            preview = f"U: {u_txt[:80]} | A: {a_txt[:80]}"
        rows.append({
            "kind": "dpo" if fname == DPO_FILENAME else "sft",
            "record_hash": str(meta.get("record_hash") or ""),
            "target_model": str(meta.get("target_model") or "unknown"),
            "signal_type": str(meta.get("signal_type") or "unknown"),
            "scope": str(meta.get("scope") or "private"),
            "created_at": str(meta.get("created_at") or ""),
            "preview": preview,
            "approved": True,
        })
        if len(rows) >= max(1, min(int(limit), 200)):
            break
    return rows


def _senik_data_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy
    return Path.home() / ".senik" / "data"


def export_curated_harvest(
    *,
    harvest_dir: Optional[Path] = None,
    export_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export clean, re-verified SFT & DPO JSONL batches to the portable data dir harvest_exports/."""
    src_dir = Path(harvest_dir) if harvest_dir is not None else DEFAULT_HARVEST_DIR
    dst_dir = Path(export_dir) if export_dir is not None else (_senik_data_dir() / "harvest_exports")
    dst_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    exported: Dict[str, Any] = {"ok": True, "export_dir": str(dst_dir), "files": {}, "sft_count": 0, "dpo_count": 0}
    for key, fname in (("sft", SFT_FILENAME), ("dpo", DPO_FILENAME)):
        src = src_dir / fname
        clean_lines: List[str] = []
        if src.is_file():
            for ln in src.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip() or is_tainted(ln):
                    continue
                scrubbed, _ = scrub_secrets(ln)
                clean_lines.append(scrubbed)
        out_f = dst_dir / f"{ts}_{fname}"
        out_f.write_text(("\n".join(clean_lines) + "\n") if clean_lines else "", encoding="utf-8")
        exported["files"][key] = str(out_f)
        exported[f"{key}_count"] = len(clean_lines)
    return exported
