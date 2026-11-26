"""Reproduce the original 14-feature comparison in the current environment.

Run after make features: python -m scripts.baseline_metrics
"""
import json
from pathlib import Path

import pandas as pd

from src.config import PROCESSED
from src.features import feature_columns
from src.train import score_frame


def main():
    df = pd.read_parquet(PROCESSED)
    cols = [c for c in feature_columns(df) if c != "cnt_lag_2"]
    if len(cols) != 14 or "cnt_lag_2" not in df:
        raise ValueError("The comparison expects 14 original features plus cnt_lag_2")
    # A two-day lag cannot extend the existing seven-day warm-up. Both
    # configurations therefore use exactly the same rows and split dates.
    result = score_frame(df, cols)
    out = Path(__file__).resolve().parents[1] / "docs" / "baseline_metrics.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
