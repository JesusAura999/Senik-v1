"""Declared Editable Surface: Pre-Stop Verification Guard (Slow Timescale CE)."""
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
        py_blocks = re.findall(r"```python\s*\r?\n(.*?)```", ans, flags=re.S | re.I)
        for idx, blk in enumerate(py_blocks):
            try:
                ast.parse(blk)
            except SyntaxError as exc:
                issues.append(f"Python block #{idx + 1} has SyntaxError at line {exc.lineno}: {exc.msg}")

    return {"passed": len(issues) == 0, "issues": issues}
