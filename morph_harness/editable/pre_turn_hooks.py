"""Declared Editable Surface: Pre-Turn Hooks (Slow Timescale CE)."""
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
