"""Thin compatibility shim forwarding to `morph_harness.cli_repl.main()`."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from morph_harness.cli_repl import main as _repl_main


def main(argv: Optional[List[str]] = None) -> int:
    return int(_repl_main(argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
