"""Declared Editable Surface: Post-Tool Recovery Middleware (Slow Timescale CE)."""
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
