# Methodology audit

## Teammate audit

No teammate repository, auditor transcript, or independent student verdict is recorded for this submission.

## Own-repository Agent SDK audit

The auditor implementation and deterministic helper checks were verified. A completed live Agent SDK result is unavailable; the verification environment did not provide the configured `bikeshare-coder` endpoint.

The auditor reads CSV or Parquet, checks explicitly selected model predictors, loads the project settings and validates the required report fields. It creates the output directory and exits unsuccessfully on a failed or malformed audit. Helper checks cover correct input, direct and arithmetic target leakage, parsing, output paths and failed-run behavior.

The documented live command remains:

```bash
python agent/audit.py . --out reports/audit.jsonl
```

## Code review and resolution

The final review found a broken experiment entry point and a comparison mixing dependency versions. Module entry points now work from the repository root, and both feature sets and the target transformation were recomputed with the versions pinned in requirements.txt. The report is generated from those results.

The original forbidden-name gate did not detect a generated alias of today's target. An independent test now changes today's count and each constituent in memory, requiring all selected same-day predictors to stay unchanged. A deliberately introduced target alias causes this check to fail.

The three specified source faults produced failing tests and direct hook stderr, then were restored. A Bash copy in a disposable project also demonstrated the fourth fault: the Edit/Write matcher excluded it, while make data rejected the changed raw-file hash. The supplied Claude Code excerpt separately records live detection of the forbidden `casual` feature; repair turns are unrecorded. Exact procedures and outputs appear in SEEDED_FAULTS.md.

## Development history

The Git history begins with an import of the supplied working tree and records subsequent verification work. The original starter-first and test-first development sequence is not recorded in that history.

## Reproducibility verification

A fresh local Git clone was evaluated with Python 3.12.14 and every version
in requirements.txt: NumPy 2.5.3, pandas 3.0.5, PyArrow 26.0.1,
scikit-learn 1.9.1, pytest 9.1.1 and Claude Agent SDK 0.2.172. SciPy was
1.18.1. With no PYTHONPATH override, the command was:

```bash
make all test comparison transform report
```

The complete command succeeded. The final test output was `21 passed in
1.09s`. Regenerated metrics.json, baseline_metrics.json, transformation.json,
REPORT.md and DECISIONS.md matched the committed files byte-for-byte;
`git diff --exit-code` returned zero. The raw CSV retained SHA-256
`a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc`.
These are deterministic pipeline checks, not a substitute for either
required model-auditor interaction.
