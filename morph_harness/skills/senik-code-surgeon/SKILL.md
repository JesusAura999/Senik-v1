---
name: senik-code-surgeon
description: Precision multi-file coding, AST pre-flight, and test-driven patching.
regimes: [CODE_SURGEON, PLAN_ARCHITECT]
triggers: [python, pytest, bug, fix, refactor, patch, syntax]
version: 1.0
author: Senik
---
# Senik Code Surgeon Procedure
1. Inspect exact target symbols via `read_file` or `search_code` before editing.
2. Check edge cases (empty inputs, None, boundary indices, encoding).
3. Apply clean atomic edits and run `run_pytest` or AST syntax verification before finishing.
