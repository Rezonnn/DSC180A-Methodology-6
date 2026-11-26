# Methodology audit

## Teammate audit

No teammate repository URL or verbatim leakage-auditor response was present in the supplied material. A teammate audit and an independent student verdict are therefore not documented. The self-review below does not replace this requirement.

## Own-repository Agent SDK audit

No completed model-auditor result is available, and no successful `reports/audit.jsonl` has been fabricated. The configured model endpoint is the student's local Ollama service. The code and deterministic helper checks can run in the verification environment, but that environment has no running `bikeshare-coder` service.

The auditor now reads CSV or Parquet, checks explicitly selected model predictors instead of every numeric storage column, loads the project settings and validates the required report fields. It creates the output directory and exits unsuccessfully on a failed or malformed audit. Helper checks cover correct input, direct and arithmetic target leakage, parsing, output paths and failed-run behavior; they do not establish a live Agent SDK review.

The documented live command remains:

```bash
python agent/audit.py . --out reports/audit.jsonl
```

## Code review and resolution

The final review found a broken experiment entry point and a comparison mixing dependency versions. Module entry points now work from the repository root, and both feature sets and the target transformation were recomputed with the versions pinned in requirements.txt. The report is generated from those results.

The original forbidden-name gate did not detect a generated alias of today's target. An independent test now changes today's count and each constituent in memory, requiring all selected same-day predictors to stay unchanged. A deliberately introduced target alias causes this check to fail.

The three specified source faults were reproduced with failing tests and direct hook stderr, then restored. The supplied Claude Code transcript separately establishes live detection of the forbidden `casual` feature. It does not establish its repair, complete raw hook stderr or a repair-turn count. The complete evidence and limitations are recorded in SEEDED_FAULTS.md.

## Development history

The supplied project ZIP contained no Git metadata. The verification checkout records an import of that working tree and the subsequent work performed here. It is not the original starter-first development history and does not establish that the feature test was originally written before its implementation.
