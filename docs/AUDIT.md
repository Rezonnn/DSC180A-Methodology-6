# Methodology audit

## Teammate audit — requires a real teammate's repository

**Status: not completed.** The project upload did not contain a teammate's URL or a Claude Code leakage-auditor transcript. Do not represent this as a completed audit.

To finish: clone a teammate's repository, invoke the starter's `leakage-auditor` subagent against it, paste its **verbatim** output here, and write your own paragraph stating which findings would actually change a reported score and why.

- Teammate GitHub URL: [REQUIRED]
- Verbatim `/leakage-auditor` output: [REQUIRED]
- Your independent verdict: [REQUIRED]

## Self-audit

**Status: pending live SDK execution.** Run `python agent/audit.py . --out reports/audit.jsonl` on your Mac with Ollama and `bikeshare-coder` available. A locally generated substitute must not be presented as actual Agent SDK output.

Static checks already implemented: forbidden-column and calendar lag assertions; failure on unknown weather labels; row-loss bound; explicit raw-header classification; two chronological baselines. These do not replace the required SDK audit.
