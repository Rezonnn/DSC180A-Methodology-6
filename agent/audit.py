"""Batch leakage auditor built on the Claude Agent SDK.

Why this exists: the `/leakage-auditor` subagent inside Claude Code is the
right tool for reviewing *your* diff, once, while you watch. This script is
the right tool for reviewing *forty* repos, unattended, and getting back a
row per repo you can put in a dataframe. Same reviewer, different harness.

    pip install claude-agent-sdk
    python agent/audit.py ../student-repos/*/ --out audit.jsonl

The SDK drives the same Claude Code binary the tutorial uses, so it reads
the same endpoint settings: with Ollama running locally and
.claude/settings.json pointing at it, no API key is needed. The model
comes from AUDIT_MODEL (default: the local `bikeshare-coder` build).
To run against a hosted model instead, set ANTHROPIC_BASE_URL /
ANTHROPIC_AUTH_TOKEN and AUDIT_MODEL in the environment.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ResultMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

# --------------------------------------------------------------------------
# A custom tool. The model is bad at deciding whether three float columns
# sum to a fourth; numpy is perfect at it. Give the deterministic part to
# code and leave the judgement to the model.
# --------------------------------------------------------------------------


@tool(
    "check_identity",
    "Read CSV or Parquet and test whether any subset of the selected model "
    "predictors restates the target. Pass the actual feature_columns() output "
    "as candidates, not every column stored in the table.",
    {"csv_path": str, "target": str, "candidates": list},
)
async def check_identity(args: dict[str, Any]) -> dict[str, Any]:
    # Keep the original argument name for compatibility with existing callers.
    path = Path(args["csv_path"])
    df = pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)
    cols = list(dict.fromkeys(args["candidates"]))
    missing = set(cols + [args["target"]]) - set(df.columns)
    if missing:
        raise ValueError(f"requested columns absent from table: {sorted(missing)}")

    # Least squares with an intercept column, so `cnt = a*x + b` is caught
    # as well as `cnt = casual + registered`. Rows with any NaN are dropped
    # first; lstsq on NaN returns garbage rather than raising.
    hits = []
    for r in (1, 2, 3):
        for subset in _combinations(cols, r):
            block = df[list(dict.fromkeys((*subset, args["target"])))].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            if len(block) < r + 2:
                continue
            X = np.column_stack([block[list(subset)].to_numpy(dtype=float),
                                 np.ones(len(block))])
            y = block[args["target"]].to_numpy(dtype=float)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = float(np.abs(X @ coef - y).max())
            if resid < 1e-6:
                hits.append({"columns": list(subset), "max_residual": resid})
    verdict = "LEAKAGE" if hits else "clean"
    return {
        "content": [
            {"type": "text", "text": json.dumps({
                "verdict": verdict, "checked_candidates": cols, "identities": hits
            })}
        ]
    }


def _combinations(items, r):
    from itertools import combinations

    return combinations(items, r)


auditor_tools = create_sdk_mcp_server(
    name="audit", version="1.0.0", tools=[check_identity]
)

SYSTEM = """\
You review student data-science repos for methodology errors. You did not
write this code and you have no stake in it passing.

Check exactly four things:
  1. Target leakage: any feature that contains, restates, or derives from
     the target. Use the check_identity tool on the processed feature
     table (CSV or Parquet). Derive candidates from the actual model input
     selection, normally feature_columns(processed_table), and pass ONLY
     those predictors. A stored but excluded column is not model leakage;
     do not pass all raw or processed columns merely because they exist.
  2. Temporal validity: splits by date not at random; every rolling or
     lag feature shifts before it aggregates; no transformer is fit on
     validation or test rows.
  3. Baseline: both mean and naive-persistence baselines reported next to
     every model score.
  4. Reproducibility: the pipeline runs from a documented command and
     random seeds are fixed.

Verify by reading files and running code. Do not accept a docstring or a
README claim as evidence. Do not edit source or configuration files;
documented verification commands may generate processed data and reports.

Your final answer is a single JSON object matching the schema you were
given. No prose around it.
"""

# Enforced by the SDK: the final turn must validate against this schema and
# arrives parsed in ResultMessage.structured_output. Asking nicely in the
# prompt is not a contract; a schema is.
REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "repo": {"type": "string"},
        "leakage": {"type": "string", "enum": ["none", "suspected", "confirmed"]},
        "temporal_ok": {"type": "boolean"},
        "baseline_reported": {"type": "boolean"},
        "reproducible": {"type": "boolean"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "issue": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                },
                "required": ["file", "line", "issue", "why_it_matters"],
            },
        },
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["repo", "leakage", "temporal_ok", "baseline_reported",
                 "reproducible", "findings", "confidence"],
}


def validate_report(value: Any, schema: dict[str, Any] = REPORT_SCHEMA,
                    path: str = "report") -> None:
    """Validate every constraint used by REPORT_SCHEMA, including fallback JSON."""
    expected = schema.get("type")
    valid_type = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
    }
    if expected and not valid_type.get(expected, False):
        raise ValueError(f"{path} must be {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} has an invalid value")
    if expected == "object":
        missing = set(schema.get("required", [])) - set(value)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        for name, rule in schema.get("properties", {}).items():
            if name in value:
                validate_report(value[name], rule, f"{path}.{name}")
    elif expected == "array":
        for i, item in enumerate(value):
            validate_report(item, schema["items"], f"{path}[{i}]")


async def audit_repo(repo: Path) -> dict[str, Any]:
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        return {"repo": repo.name, "error": "missing_repository", "detail": str(repo)}
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM,
        cwd=str(repo),
        setting_sources=["project", "local"],
        mcp_servers={"audit": auditor_tools},
        allowed_tools=[
            "Read",
            "Grep",
            "Glob",
            "Bash",
            "mcp__audit__check_identity",
        ],
        # These tools are pre-approved, not a filesystem sandbox. Bash can
        # still write files even without the dedicated Edit and Write tools.
        permission_mode="default",
        max_turns=40,
        model=os.environ.get("AUDIT_MODEL", "bikeshare-coder"),
        output_format={"type": "json_schema", "schema": REPORT_SCHEMA},
    )

    # Only the ResultMessage carries the final answer. Concatenating every
    # intermediate TextBlock ("Let me look at config.py first...") and
    # json.loads-ing the lot fails on the first repo that thinks out loud.
    final: ResultMessage | None = None
    try:
        async for message in query(prompt=f"Audit the repo at {repo}.", options=options):
            if isinstance(message, ResultMessage):
                final = message
    except Exception as exc:
        return {"repo": repo.name, "error": "run_failed",
                "detail": f"{type(exc).__name__}: {exc}"[:1000]}

    if final is None or final.is_error:
        return {"repo": repo.name, "error": "run_failed",
                "raw": (final.result or "")[:500] if final else ""}
    try:
        # Belt and braces: small open-weight models do not always honour
        # the schema; fall back to parsing the final text.
        report = (final.structured_output if final.structured_output is not None
                  else json.loads((final.result or "").strip()))
        validate_report(report)
        if "error" in report:
            raise ValueError("an error record is not a successful audit")
        return report
    except (ValueError, TypeError) as exc:
        # Never let one malformed reply kill a 40-repo run.
        return {"repo": repo.name, "error": "invalid_report", "detail": str(exc),
                "raw": (final.result or "")[:500]}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("audit.jsonl"))
    ap.add_argument("--concurrency", type=int, default=4)
    ns = ap.parse_args()
    if ns.concurrency < 1:
        ap.error("--concurrency must be at least 1")

    sem = asyncio.Semaphore(ns.concurrency)

    async def bounded(repo: Path) -> dict[str, Any]:
        async with sem:
            return await audit_repo(repo)

    results = await asyncio.gather(*(bounded(r) for r in ns.repos))
    successful = [row for row in results if "error" not in row]
    failed = [row for row in results if "error" in row]
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    with ns.out.open("w") as fh:
        for row in successful:
            fh.write(json.dumps(row) + "\n")
    for row in failed:
        print(json.dumps(row), file=sys.stderr)

    flagged = sum(r.get("leakage") in {"suspected", "confirmed"} for r in successful)
    print(f"audited {len(successful)}/{len(results)} repos; {flagged} flagged; "
          f"{len(failed)} failed -> {ns.out}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
