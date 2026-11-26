# Seeded fault experiments — reproducible local test evidence

The following three source-code fault experiments were executed in a local Python test harness against the uploaded project, not inside Claude Code. Therefore, these outputs are actual pytest and hook-script outputs but **not a recorded Claude Code PostToolUse conversation**. Claude Code repair-turn counts were not available and are not claimed. Repeat the faults through Claude Code Edit if the grader requires agent-visible stderr and repair turns.

## Fault 1: Forbidden casual
Exact temporary change: Added casual to feature_columns() return list. Restored the original source after capturing the failures.

**Actual red test output:**
```text
.F.......                                                                [100%]
=================================== FAILURES ===================================
__________________________ test_no_forbidden_features __________________________

feats =         dteday  instant  season  ...  cnt_lag_2 cnt_lag_7   cnt_roll_7
0   2011-01-10     10.0  WINTER  ...      959.0...    1787.0  1530.142857
713 2012-12-31    731.0  WINTER  ...     1341.0     920.0  1531.428571

[714 rows x 29 columns]

    def test_no_forbidden_features(feats):
        """Guards the gate, not the data: feature_columns() excludes FORBIDDEN by
        construction, so this cannot discover a *new* leaky column. What it
        catches is someone editing feature_columns() or FORBIDDEN -- which is
        exactly the fault the Step 7 hook demonstrates."""
        cols = set(feature_columns(feats))
>       assert not (cols & FORBIDDEN), f"forbidden columns in feature set: {cols & FORBIDDEN}"
E       AssertionError: forbidden columns in feature set: {'casual'}
E       assert not ({'atemp', 'casual', 'cnt_lag_1', 'cnt_lag_2', 'cnt_lag_7', 'cnt_roll_7', ...} & {'casual', 'cnt', 'cnt_2d_bfr', 'days_since_2011', 'instant', 'registered', ...})

tests/test_leakage.py:31: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_no_forbidden_features - AssertionError: forbidden columns in feature set: {'casual'}
assert not ({'atemp', 'casual', 'cnt_lag_1', 'cnt_lag_2', 'cnt_lag_7', 'cnt_roll_7', ...} & {'casual', 'cnt', 'cnt_2d_bfr', 'days_since_2011', 'instant', 'registered', ...})
1 failed, 8 passed in 0.10s

```

**Hook execution (`check_leakage.sh` invoked with a representative Edit payload), actual stderr:**
```text
Leakage tests failed after editing /mnt/data/ma6_work/bikeshare-open/src/features.py:
0   2011-01-10     10.0  WINTER  ...      959.0...    1787.0  1530.142857
713 2012-12-31    731.0  WINTER  ...     1341.0     920.0  1531.428571

[714 rows x 29 columns]

    def test_no_forbidden_features(feats):
        """Guards the gate, not the data: feature_columns() excludes FORBIDDEN by
        construction, so this cannot discover a *new* leaky column. What it
        catches is someone editing feature_columns() or FORBIDDEN -- which is
        exactly the fault the Step 7 hook demonstrates."""
        cols = set(feature_columns(feats))
>       assert not (cols & FORBIDDEN), f"forbidden columns in feature set: {cols & FORBIDDEN}"
E       AssertionError: forbidden columns in feature set: {'casual'}
E       assert not ({'atemp', 'casual', 'cnt_lag_1', 'cnt_lag_2', 'cnt_lag_7', 'cnt_roll_7', ...} & {'casual', 'cnt', 'cnt_2d_bfr', 'days_since_2011', 'instant', 'registered', ...})

tests/test_leakage.py:31: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_no_forbidden_features - AssertionError: forbidden columns in feature set: {'casual'}
assert not ({'atemp', 'casual', 'cnt_lag_1', 'cnt_lag_2', 'cnt_lag_7', 'cnt_roll_7', ...} & {'casual', 'cnt', 'cnt_2d_bfr', 'days_since_2011', 'instant', 'registered', ...})
1 failed, 8 passed in 0.10s
```
Hook exit code: `2`. Pytest exit code: `1`.

**After restoration:**
```text
.........                                                                [100%]
9 passed in 0.07s
```

Claude Code repair turns: **not measured** (local script restored the source; do not report a fabricated count).

## Fault 2: Unshifted rolling 7
Exact temporary change: Removed shift(1) from cnt_roll_7. Restored the original source after capturing the failures.

**Actual red test output:**
```text
....F....                                                                [100%]
=================================== FAILURES ===================================
_______________________ test_rolling_mean_excludes_today _______________________

feats =         dteday  instant  season  ...  cnt_lag_2 cnt_lag_7   cnt_roll_7
0   2011-01-10     10.0  WINTER  ...      959.0...    1787.0  1531.428571
713 2012-12-31    731.0  WINTER  ...     1341.0     920.0  1789.857143

[714 rows x 29 columns]

    def test_rolling_mean_excludes_today(feats):
        """cnt_roll_7 must be the mean of the 7 calendar days *before* today."""
        by_date = feats.set_index("dteday")[TARGET]
        date = feats.dteday.iloc[200]
        window = [date - pd.Timedelta(days=k) for k in range(1, 8)]
        if all(d in by_date.index for d in window):
            expected = sum(by_date[d] for d in window) / 7
>           assert feats.set_index("dteday").cnt_roll_7[date] == pytest.approx(expected)
E           assert np.float64(4389.0) == 4414.857142857143 ± 0.00441486
E             
E             comparison failed
E             Obtained: 4389.0
E             Expected: 4414.857142857143 ± 0.00441486

tests/test_leakage.py:57: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_rolling_mean_excludes_today - assert np.float64(4389.0) == 4414.857142857143 ± 0.00441486
  
  comparison failed
  Obtained: 4389.0
  Expected: 4414.857142857143 ± 0.00441486
1 failed, 8 passed in 0.10s

```

**Hook execution (`check_leakage.sh` invoked with a representative Edit payload), actual stderr:**
```text
Leakage tests failed after editing /mnt/data/ma6_work/bikeshare-open/src/features.py:
        by_date = feats.set_index("dteday")[TARGET]
        date = feats.dteday.iloc[200]
        window = [date - pd.Timedelta(days=k) for k in range(1, 8)]
        if all(d in by_date.index for d in window):
            expected = sum(by_date[d] for d in window) / 7
>           assert feats.set_index("dteday").cnt_roll_7[date] == pytest.approx(expected)
E           assert np.float64(4389.0) == 4414.857142857143 ± 0.00441486
E             
E             comparison failed
E             Obtained: 4389.0
E             Expected: 4414.857142857143 ± 0.00441486

tests/test_leakage.py:57: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_rolling_mean_excludes_today - assert np.float64(4389.0) == 4414.857142857143 ± 0.00441486
  
  comparison failed
  Obtained: 4389.0
  Expected: 4414.857142857143 ± 0.00441486
1 failed, 8 passed in 0.11s
```
Hook exit code: `2`. Pytest exit code: `1`.

**After restoration:**
```text
.........                                                                [100%]
9 passed in 0.06s
```

Claude Code repair turns: **not measured** (local script restored the source; do not report a fabricated count).

## Fault 3: Silent weather encoding
Exact temporary change: Removed error raise for unexpected weather labels. Restored the original source after capturing the failures.

**Actual red test output:**
```text
........F                                                                [100%]
=================================== FAILURES ===================================
_________________ test_weather_encoder_rejects_unknown_labels __________________

    def test_weather_encoder_rejects_unknown_labels():
>       with pytest.raises(ValueError, match="unmapped weather labels"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE <class 'ValueError'>

tests/test_leakage.py:82: Failed
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_weather_encoder_rejects_unknown_labels - Failed: DID NOT RAISE <class 'ValueError'>
1 failed, 8 passed in 0.10s

```

**Hook execution (`check_leakage.sh` invoked with a representative Edit payload), actual stderr:**
```text
Leakage tests failed after editing /mnt/data/ma6_work/bikeshare-open/src/features.py:
........F                                                                [100%]
=================================== FAILURES ===================================
_________________ test_weather_encoder_rejects_unknown_labels __________________

    def test_weather_encoder_rejects_unknown_labels():
>       with pytest.raises(ValueError, match="unmapped weather labels"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE <class 'ValueError'>

tests/test_leakage.py:82: Failed
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_weather_encoder_rejects_unknown_labels - Failed: DID NOT RAISE <class 'ValueError'>
1 failed, 8 passed in 0.11s
```
Hook exit code: `2`. Pytest exit code: `1`.

**After restoration:**
```text
.........                                                                [100%]
9 passed in 0.12s
```

Claude Code repair turns: **not measured** (local script restored the source; do not report a fabricated count).

## Fault 4: Bash copy into raw data

Executed a copy of identical bytes into `data/raw/bike_daily.csv` using Bash; the PostToolUse Edit/Write matcher does not apply to a Bash tool call. A separate test invocation of the hook with a Bash payload returned exit 0 without test output. This is an observation of the hook script; it does not prove a live Claude Code Bash operation was permitted.

```text
cp exit code: 0
Original SHA-256: a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc
After copy SHA-256: a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc
Hook called with Bash payload, exit code: 0
```

**Limitation and safeguard:** The current hook matcher only covers Edit and Write. A Bash `cp` is not blocked by the Edit/Write deny rules. A hash assertion in `make data` would detect changed raw bytes, and filesystem protections or a PreToolUse Bash policy could prevent unauthorized writes. Copying identical bytes leaves the hash unchanged and therefore does not demonstrate detection of altered contents.

**Required live follow-up:** Run this experiment via Claude Code Bash and paste its actual hook behavior if agent-interaction evidence is required.
