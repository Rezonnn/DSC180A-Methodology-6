#!/usr/bin/env bash
# Run once on the student's Mac, from the repository root, with .venv active.
set -euo pipefail
cd "$(dirname "$0")"
make all
make test
python scripts/target_transform_experiment.py
python scripts/finish_report.py
printf '\n--- Final files ---\n'
ls -l REPORT.md reports/metrics.json reports/transformation.json
printf '\n--- Original dataset hash ---\n'
shasum -a 256 data/raw/bike_daily.csv
printf '\n--- CLAUDE.md lines ---\n'
wc -l CLAUDE.md
printf '\nRequired live Agent SDK audit (run separately with Ollama):\n'
printf 'python agent/audit.py . --out reports/audit.jsonl\n'
