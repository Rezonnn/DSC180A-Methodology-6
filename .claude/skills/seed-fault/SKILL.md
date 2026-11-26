---
name: seed-fault
description: Inject a named methodology fault, capture real test and hook failures, then restore the source and verify it is green. Use for repeated fault-injection experiments.
allowed-tools: Read, Edit, Bash(python -m pytest*), Bash(make*)
---

# Seed and restore: $ARGUMENTS

1. Read the current relevant source, tests, and `.claude/hooks/check_leakage.sh`. Report exactly what will change.
2. Save the original implementation. Never change `data/raw/`.
3. Introduce only the fault named in `$ARGUMENTS` through the Edit tool.
4. Capture *verbatim* failing pytest output and actual PostToolUse hook stderr. Do not claim a hook fired if it did not.
5. Append the exact edit and genuine outputs to `docs/SEEDED_FAULTS.md`.
6. Restore the original code. Run `make test`, and paste the real passing output.
7. Count actual agent turns used for the repair; if unknown, say unknown.
8. Stop with a concise explanation of what the failure proves and what it cannot prove.
