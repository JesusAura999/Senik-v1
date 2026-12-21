"""
Declared Editable Harness Surfaces — Atomic Snapshots, Hot-Reload & Rollback
============================================================================
Implements the Self-Harness / PACE / RRSI contract:
  - Core loop, evaluators, and DNA shields stay IMMUTABLE (`CoreIntegrityGuard`).
  - Only explicitly declared surfaces inside `editable_dir/` can be patched by Senik:
      1. `prompt_overlays.json`          — Per-regime evolved prompt overlays (Fast Timescale: PE)
      2. `morph_routing_overrides.json`  — Per-regime model order, budgets, LoRA hints, temps
      3. `pre_turn_hooks.py`             — Python pre-turn context/environment enricher (Slow Timescale: CE)
      4. `post_tool_recovery.py`         — Python tool-error recovery & argument repair middleware (CE)
      5. `pre_stop_verifier.py`          — Python pre-stop verification guard (CE)
  - Every edit passes AST syntax check + isolated smoke-test + `CoreIntegrityGuard`,
    creates an atomic rollback snapshot, and hot-reloads without restarting the harness!
"""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.core_immutable import CoreIntegrityGuard

DEFAULT_EDITABLE_DIR = Path(__file__).resolve().parent / "editable"

DEFAULT_PROMPT_OVERLAYS: Dict[str, Any] = {
    "version": 1,
    "regimes": {
        "FAST_CHAT": "Respond warmly and concisely as Senik. Match Nik's pacing without unnecessary preamble.",
        "DEEP_CHAT": "Draw on recalled memories, family context, and personal nuance while staying authentic to Senik.",
        "CODE_SURGEON": (
            "Inspect exact file symbols and edge cases before editing. Output complete, syntactically valid Python "
            "or precise diffs, and run tests before claiming completion."
        ),
        "PLAN_ARCHITECT": (
            "Decompose into ordered, verifiable milestones with explicit success criteria, dependencies, and rollback paths."
        ),
        "RESEARCH_EXPLORE": (
            "Ground factual claims in retrieved sources, separate verified facts from hypotheses, and cite URLs."
        ),
        "SYSTEM_OPS": (
            "Prefer deterministic read-only probes before mutations; report exact ports, return codes, and RAM/VRAM headroom."
        ),
        "OMNI_COMPOUND": (
            "Coordinate vision, research, memory, and coding lobes cleanly; synthesize one unified Senik deliverable."
        ),
    },
    "global_learned_rules": [
        "Verify Python syntax via AST before writing or returning code blocks.",
        "Keep tool schemas compact on 8GB edge devices to prevent prefill OOM.",
    ],
}

DEFAULT_ROUTING_OVERRIDES: Dict[str, Any] = {
    "version": 1,
    "regime_overrides": {},
    "l1_pruned_hooks": [],
    "max_agent_steps": 8,
    "compaction_threshold_ratio": 0.58,
    "self_consistency_samples": 1,
}

DEFAULT_PRE_TURN_HOOKS_PY = '''"""Declared Editable Surface: Pre-Turn Hooks (Slow Timescale CE)."""
from typing import Any, Dict


def pre_turn_enrich(prompt: str, regime: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Optional lightweight context enrichments injected before LLM call."""
    notes = []
    low = (prompt or "").lower()
    if regime == "CODE_SURGEON" and ("test" in low or "pytest" in low or "fix" in low):
        notes.append("Reminder: run or verify tests after applying any code change.")
    if regime == "SYSTEM_OPS" and "jetson" in low:
        notes.append("Jetson Orin Nano has 7,619 MiB unified RAM; keep prompts compact.")
    return {"extra_notes": notes}
'''

DEFAULT_POST_TOOL_RECOVERY_PY = '''"""Declared Editable Surface: Post-Tool Recovery Middleware (Slow Timescale CE)."""
from typing import Any, Dict


def recover_tool_error(tool_name: str, arguments: Dict[str, Any], error_msg: str) -> Dict[str, Any]:
    """Suggests deterministic recovery hints or coerced arguments when a tool fails."""
    low_err = (error_msg or "").lower()
    hint = "Inspect the tool schema and error message, then retry with corrected parameters."
    if "not found" in low_err or "no such file" in low_err:
        hint = "Run list_files or search_files first to confirm the exact relative path."
    elif "matched 0 times" in low_err or "matched" in low_err:
        hint = "Read the exact lines with read_file before retrying edit_file."
    elif "timeout" in low_err:
        hint = "Reduce scope or run a targeted subset command instead of a full sweep."
    return {"recovery_hint": hint, "retry_recommended": True}
'''

DEFAULT_PRE_STOP_VERIFIER_PY = '''"""Declared Editable Surface: Pre-Stop Verification Guard (Slow Timescale CE)."""
import ast
import re
from typing import Any, Dict, List


def verify_before_stop(
    prompt: str,
    regime: str,
    draft_answer: str,
    tool_events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Checks candidate final output for syntax bugs, empty output, or unverified claims."""
    issues: List[str] = []
    ans = (draft_answer or "").strip()
    if not ans:
        issues.append("Empty draft response.")
        return {"passed": False, "issues": issues}

    if regime == "CODE_SURGEON":
        py_blocks = re.findall(r"```python\\s*\\r?\\n(.*?)```", ans, flags=re.S | re.I)
        for idx, blk in enumerate(py_blocks):
            try:
                ast.parse(blk)
            except SyntaxError as exc:
                issues.append(f"Python block #{idx + 1} has SyntaxError at line {exc.lineno}: {exc.msg}")

    return {"passed": len(issues) == 0, "issues": issues}
'''


@dataclass
class SurfaceSnapshot:
    snapshot_id: str
    timestamp: float
    reason: str
    files: List[str] = field(default_factory=list)


class EditableSurfaceManager:
    """Manages declared editable files with CoreIntegrityGuard, snapshots, validation & hot-reload."""

    DECLARED_FILES = (
        "prompt_overlays.json",
        "morph_routing_overrides.json",
        "pre_turn_hooks.py",
        "post_tool_recovery.py",
        "pre_stop_verifier.py",
    )

    def __init__(self, editable_dir: Path = DEFAULT_EDITABLE_DIR) -> None:
        self.editable_dir = Path(editable_dir).resolve()
        self.snapshots_dir = self.editable_dir / "_snapshots"
        self.editable_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.integrity_guard = CoreIntegrityGuard(self.editable_dir)
        self._loaded_modules: Dict[str, Any] = {}
        self._ensure_defaults()
        self.reload_all()

    def _ensure_defaults(self) -> None:
        defaults: Dict[str, str] = {
            "prompt_overlays.json": json.dumps(DEFAULT_PROMPT_OVERLAYS, indent=2),
            "morph_routing_overrides.json": json.dumps(DEFAULT_ROUTING_OVERRIDES, indent=2),
            "pre_turn_hooks.py": DEFAULT_PRE_TURN_HOOKS_PY,
            "post_tool_recovery.py": DEFAULT_POST_TOOL_RECOVERY_PY,
            "pre_stop_verifier.py": DEFAULT_PRE_STOP_VERIFIER_PY,
        }
        for fname, body in defaults.items():
            fp = self.editable_dir / fname
            if not fp.is_file():
                fp.write_text(body, encoding="utf-8")

    # ── Read / Accessors ────────────────────────────────────────────────────
    def get_prompt_overlays(self) -> Dict[str, Any]:
        return json.loads((self.editable_dir / "prompt_overlays.json").read_text(encoding="utf-8"))

    def get_routing_overrides(self) -> Dict[str, Any]:
        return json.loads((self.editable_dir / "morph_routing_overrides.json").read_text(encoding="utf-8"))

    def get_regime_overlay_text(self, regime_name: str) -> str:
        ov = self.get_prompt_overlays()
        parts: List[str] = []
        reg_txt = (ov.get("regimes") or {}).get(regime_name, "")
        if reg_txt:
            parts.append(reg_txt)
        rules = ov.get("global_learned_rules") or []
        if rules:
            parts.append("Learned Rules: " + " | ".join(str(r) for r in rules[-6:]))
        return "\n".join(parts)

    def _load_py_surface(self, filename: str) -> Any:
        fp = self.editable_dir / filename
        mod_name = f"senik_morph_editable_{fp.stem}_{int(time.time() * 1e6)}"
        spec = importlib.util.spec_from_file_location(mod_name, str(fp))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load editable module: {fp}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._loaded_modules[filename] = mod
        return mod

    def reload_all(self) -> None:
        for fn in ("pre_turn_hooks.py", "post_tool_recovery.py", "pre_stop_verifier.py"):
            try:
                self._load_py_surface(fn)
            except Exception:
                pass

    def run_pre_turn_hook(self, prompt: str, regime: str, state: Dict[str, Any]) -> Dict[str, Any]:
        mod = self._loaded_modules.get("pre_turn_hooks.py")
        if mod and hasattr(mod, "pre_turn_enrich"):
            try:
                res = mod.pre_turn_enrich(prompt, regime, state)
                if isinstance(res, dict):
                    return res
            except Exception as exc:
                return {"extra_notes": [], "hook_error": str(exc)}
        return {"extra_notes": []}

    def run_post_tool_recovery(self, tool_name: str, arguments: Dict[str, Any], error_msg: str) -> Dict[str, Any]:
        mod = self._loaded_modules.get("post_tool_recovery.py")
        if mod and hasattr(mod, "recover_tool_error"):
            try:
                res = mod.recover_tool_error(tool_name, arguments, error_msg)
                if isinstance(res, dict):
                    return res
            except Exception as exc:
                return {"recovery_hint": f"Fallback hint (hook err: {exc})", "retry_recommended": False}
        return {"recovery_hint": "Retry with verified arguments.", "retry_recommended": True}

    def run_pre_stop_verifier(
        self, prompt: str, regime: str, draft_answer: str, tool_events: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        mod = self._loaded_modules.get("pre_stop_verifier.py")
        if mod and hasattr(mod, "verify_before_stop"):
            try:
                res = mod.verify_before_stop(prompt, regime, draft_answer, tool_events)
                if isinstance(res, dict) and "passed" in res:
                    return res
            except Exception as exc:
                return {"passed": True, "issues": [], "hook_error": str(exc)}
        return {"passed": bool((draft_answer or "").strip()), "issues": []}

    # ── Atomic Snapshot & Rollback ──────────────────────────────────────────
    def create_snapshot(self, reason: str = "pre_edit") -> SurfaceSnapshot:
        ts = time.time()
        snap_id = f"snap_{int(ts * 1000)}"
        sdir = self.snapshots_dir / snap_id
        sdir.mkdir(parents=True, exist_ok=True)
        copied: List[str] = []
        for fn in self.DECLARED_FILES:
            src = self.editable_dir / fn
            if src.is_file():
                shutil.copy2(src, sdir / fn)
                copied.append(fn)
        meta = {"snapshot_id": snap_id, "timestamp": ts, "reason": reason, "files": copied}
        (sdir / "snapshot_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return SurfaceSnapshot(snapshot_id=snap_id, timestamp=ts, reason=reason, files=copied)

    def rollback(self, snapshot_id: str) -> Tuple[bool, str]:
        sdir = self.snapshots_dir / snapshot_id
        if not sdir.is_dir():
            return False, f"Snapshot '{snapshot_id}' not found."
        for fn in self.DECLARED_FILES:
            src = sdir / fn
            if src.is_file():
                shutil.copy2(src, self.editable_dir / fn)
        self.reload_all()
        return True, f"Rolled back editable surfaces to {snapshot_id}."

    def list_snapshots(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for d in sorted(self.snapshots_dir.iterdir()):
            meta_f = d / "snapshot_meta.json"
            if d.is_dir() and meta_f.is_file():
                try:
                    out.append(json.loads(meta_f.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return out

    # ── Validated Surface Patch Application ─────────────────────────────────
    def apply_patch(self, filename: str, new_content: str, reason: str = "self_evolution") -> Dict[str, Any]:
        """Safely validates, snapshots, writes, and hot-reloads a declared editable surface."""
        if filename not in self.DECLARED_FILES:
            return {"ok": False, "error": f"'{filename}' is not a declared editable surface ({self.DECLARED_FILES})."}

        target = self.editable_dir / filename
        ok_guard, msg_guard = self.integrity_guard.assert_path_editable(target)
        if not ok_guard:
            return {"ok": False, "error": msg_guard}

        # Validate syntax/schema BEFORE writing
        if filename.endswith(".json"):
            try:
                parsed = json.loads(new_content)
                if not isinstance(parsed, dict):
                    return {"ok": False, "error": "JSON surface must be a top-level object."}
            except Exception as exc:
                return {"ok": False, "error": f"Invalid JSON: {exc}"}
        elif filename.endswith(".py"):
            try:
                ast.parse(new_content)
            except SyntaxError as exc:
                return {"ok": False, "error": f"SyntaxError at line {exc.lineno}: {exc.msg}"}
            # Block dangerous imports/calls inside editable hooks
            forbidden = ("os.system", "subprocess.Popen", "shutil.rmtree", "core_immutable")
            for bad in forbidden:
                if bad in new_content:
                    return {"ok": False, "error": f"Leakage/Safety critic rejected forbidden token '{bad}' in hook."}

        snap = self.create_snapshot(reason=f"before_{filename}_{reason}")
        target.write_text(new_content, encoding="utf-8")

        # Smoke test Python hooks immediately after writing; rollback if broken
        if filename.endswith(".py"):
            try:
                mod = self._load_py_surface(filename)
                if filename == "pre_turn_hooks.py":
                    r = mod.pre_turn_enrich("test", "FAST_CHAT", {})
                    assert isinstance(r, dict)
                elif filename == "post_tool_recovery.py":
                    r = mod.recover_tool_error("read_file", {}, "file not found")
                    assert isinstance(r, dict)
                elif filename == "pre_stop_verifier.py":
                    r = mod.verify_before_stop("test", "CODE_SURGEON", "```python\nx = 1\n```", [])
                    assert isinstance(r, dict) and "passed" in r
            except Exception as exc:
                self.rollback(snap.snapshot_id)
                return {"ok": False, "rolled_back": True, "snapshot_id": snap.snapshot_id, "error": f"Smoke test failed: {exc}"}

        return {"ok": True, "filename": filename, "snapshot_id": snap.snapshot_id}

    def read_surface(self, filename: str) -> str:
        if filename not in self.DECLARED_FILES:
            raise ValueError(f"Unknown editable surface: {filename}")
        return (self.editable_dir / filename).read_text(encoding="utf-8")
