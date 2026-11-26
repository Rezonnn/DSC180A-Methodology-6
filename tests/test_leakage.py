"""The tests that make the agent honest.

test_no_forbidden_features is the single most valuable test in this repo:
casual + registered == cnt exactly, so any model handed those columns
scores R^2 = 1.0 and looks brilliant while having learned nothing.
"""
import pandas as pd
import pytest

from src.config import FORBIDDEN, TARGET
from src.features import build_features, feature_columns, encode_weather
from src.ingest import load_raw


@pytest.fixture(scope="module")
def feats():
    return build_features(load_raw())


def test_leakage_identity_holds(feats):
    """Documents *why* casual and registered are forbidden."""
    assert (feats.casual + feats.registered == feats[TARGET]).all()


def test_no_forbidden_features(feats):
    """Guards the gate, not the data: feature_columns() excludes FORBIDDEN by
    construction, so this cannot discover a *new* leaky column. What it
    catches is someone editing feature_columns() or FORBIDDEN -- which is
    exactly the fault the Step 7 hook demonstrates."""
    cols = set(feature_columns(feats))
    assert not (cols & FORBIDDEN), f"forbidden columns in feature set: {cols & FORBIDDEN}"


def test_lags_are_true_calendar_lags(feats):
    """cnt_lag_1 for date d must equal cnt on d-1, in calendar days."""
    by_date = feats.set_index("dteday")[TARGET]
    checked = 0
    for date, lag in feats.set_index("dteday").cnt_lag_1.items():
        prev = date - pd.Timedelta(days=1)
        if prev in by_date.index:
            assert lag == pytest.approx(by_date[prev]), f"bad lag at {date.date()}"
            checked += 1
    assert checked > 600, "too few rows actually verified"


def test_lag_is_not_the_target(feats):
    assert not (feats.cnt_lag_1 == feats[TARGET]).all()


def test_rolling_mean_excludes_today(feats):
    """cnt_roll_7 must be the mean of the 7 calendar days *before* today."""
    by_date = feats.set_index("dteday")[TARGET]
    date = feats.dteday.iloc[200]
    window = [date - pd.Timedelta(days=k) for k in range(1, 8)]
    if all(d in by_date.index for d in window):
        expected = sum(by_date[d] for d in window) / 7
        assert feats.set_index("dteday").cnt_roll_7[date] == pytest.approx(expected)


def test_no_missing_values(feats):
    assert feats[feature_columns(feats)].isna().sum().sum() == 0


def test_dates_are_sorted_and_unique(feats):
    assert feats.dteday.is_monotonic_increasing
    assert feats.dteday.is_unique


def test_cnt_lag_2_is_two_calendar_days_before():
    """Check the engineered predictor against original CSV counts, not itself."""
    raw = load_raw()
    feats = build_features(raw).set_index("dteday")
    original = raw.set_index("dteday")[TARGET]
    for day in (pd.Timestamp("2011-06-15"), pd.Timestamp("2012-06-15")):
        assert "cnt_lag_2" in feats.columns
        assert feats.loc[day, "cnt_lag_2"] == pytest.approx(
            original.loc[day - pd.Timedelta(days=2)]
        )


def test_weather_encoder_rejects_unknown_labels():
    with pytest.raises(ValueError, match="unmapped weather labels"):
        encode_weather(pd.Series(["GOOD", "UNRECOGNIZED"]))


@pytest.mark.parametrize("component", ["casual", "registered"])
def test_predictors_ignore_same_day_target_components(component):
    """Today's unknown counts cannot change any predictor for today."""
    raw = load_raw()
    day = pd.Timestamp("2012-06-15")
    today = raw.dteday.eq(day)
    assert today.sum() == 1

    changed = raw.copy(deep=True)
    changed.loc[today, [TARGET, component]] += 1000
    assert (changed.casual + changed.registered == changed[TARGET]).all()

    original_features = build_features(raw)
    changed_features = build_features(changed)
    columns = feature_columns(original_features)
    assert feature_columns(changed_features) == columns

    original_today = original_features.set_index("dteday").loc[day, columns]
    changed_today = changed_features.set_index("dteday").loc[day, columns]
    pd.testing.assert_series_equal(original_today, changed_today, check_exact=True)
