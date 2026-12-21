"""Inline Behavioral Sentinel & Epistemic Interrupt scorer for Senik tool loops."""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple


class BehavioralSentinel:
    """Detects silent empty outputs, hallucinated paths, truncated JSON, and failing tool loops."""

    def __init__(self, *, max_history: int = 16, loop_threshold: int = 2) -> None:
        self._recent_failures: Deque[Tuple[str, str, str]] = deque(maxlen=max(4, int(max_history)))
        self.loop_threshold = max(2, int(loop_threshold))

    def inspect_tool_result(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]],
        result: Any,
        workspace_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Return a structured verdict: {ok, anomaly_kind, severity, corrective_hint}."""
        name = str(tool_name or "").strip()
        a = dict(args or {})

        # 1) Silent empty / null tool outputs
        if result is None or result == "" or result == {} or result == []:
            return {
                "ok": False,
                "anomaly_kind": "silent_empty_output",
                "severity": "medium",
                "corrective_hint": f"{name} returned empty output; verify arguments and inspect the target directly.",
            }

        # 2) Truncated or malformed JSON string payloads
        if isinstance(result, str):
            stripped = result.strip()
            if (stripped.startswith("{") and not stripped.endswith("}")) or (
                stripped.startswith("[") and not stripped.endswith("]")
            ):
                return {
                    "ok": False,
                    "anomaly_kind": "truncated_json",
                    "severity": "medium",
                    "corrective_hint": f"{name} output appears truncated; request a smaller line slice or targeted query.",
                }
            if stripped.startswith(("{", "[")):
                try:
                    json.loads(stripped)
                except json.JSONDecodeError:
                    return {
                        "ok": False,
                        "anomaly_kind": "malformed_json",
                        "severity": "medium",
                        "corrective_hint": f"{name} emitted malformed JSON; retry with stricter formatting.",
                    }

        # 3) Path hallucination check when workspace_root is supplied
        raw_path = str(a.get("path") or a.get("test_path") or a.get("file_path") or "").strip()
        if raw_path and workspace_root is not None and name in ("read_file", "edit_file", "list_dir", "run_pytest_targeted"):
            root = Path(workspace_root).resolve()
            candidate = Path(raw_path)
            resolved = (candidate if candidate.is_absolute() else (root / candidate)).resolve()
            try:
                resolved.relative_to(root)
                inside = True
            except ValueError:
                inside = False
            if not inside or not resolved.exists():
                return {
                    "ok": False,
                    "anomaly_kind": "hallucinated_path",
                    "severity": "high",
                    "corrective_hint": (
                        f"Path '{raw_path}' does not exist inside workspace {root.name}; "
                        "call list_dir or search_workspace_readonly first."
                    ),
                }

        # 4) Loop detection for repeated identical failing tool calls
        is_failed = False
        err_sig = ""
        if isinstance(result, dict):
            if result.get("ok") is False or result.get("error"):
                is_failed = True
                err_sig = str(result.get("error") or result.get("stderr") or "failed")[:80]
        if is_failed:
            arg_sig = json.dumps(a, sort_keys=True, default=str)[:120]
            sig = (name, arg_sig, err_sig)
            prior = sum(1 for item in self._recent_failures if item == sig)
            self._recent_failures.append(sig)
            if prior + 1 >= self.loop_threshold:
                return {
                    "ok": False,
                    "anomaly_kind": "repeated_failure_loop",
                    "severity": "high",
                    "corrective_hint": (
                        f"{name} failed identically {prior + 1}x ({err_sig}); "
                        "change strategy immediately (e.g., read full file or use write_file)."
                    ),
                }
            return {
                "ok": False,
                "anomaly_kind": "tool_error",
                "severity": "low",
                "corrective_hint": f"Inspect error from {name}: {err_sig}",
            }

        return {"ok": True, "anomaly_kind": "", "severity": "none", "corrective_hint": ""}


def inspect_tool_result(
    tool_name: str,
    args: Optional[Dict[str, Any]],
    result: Any,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stateless convenience wrapper around BehavioralSentinel.inspect_tool_result."""
    return BehavioralSentinel().inspect_tool_result(tool_name, args, result, workspace_root=workspace_root)


def score_interrupt_need(
    action_kind: str,
    reversible: bool,
    confidence: float,
    blast_radius: float,
) -> str:
    """Decide 'silent_execute' vs 'interrupt_human' to prevent approval fatigue."""
    conf = max(0.0, min(1.0, float(confidence)))
    blast = max(0.0, min(1.0, float(blast_radius)))
    if not bool(reversible):
        return "interrupt_human"
    if blast >= 0.7 and conf < 0.85:
        return "interrupt_human"
    return "silent_execute"
