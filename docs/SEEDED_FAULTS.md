# Seeded fault experiments

## Execution and evidence

Faults 1–3 were injected and restored by a local Python test harness. Each injection produced a direct pytest run and a Bash invocation of `.claude/hooks/check_leakage.sh` with an Edit-shaped JSON payload. The recorded output and hook stderr are actual command results. Repairs were performed by the harness; Claude Code repair turns were not measured.

The hook runs after a source edit has landed. Its failure status records detected leakage; it does not undo the edit. The script emits only the last 20 lines of its own pytest output on stderr. The separate pytest transcripts below retain the full output emitted by `python -m pytest tests/test_leakage.py -q`. Pytest stderr was empty for each run.

### Environment

Python 3.12.14; Linux x86_64. numpy 2.5.3; pandas 3.0.5; scikit-learn 1.9.1; pyarrow 26.0.1; pytest 9.1.1.

`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONHASHSEED=0`, and `PYTHONDONTWRITEBYTECODE=1` were set. `PATH` selected the same virtual environment for the hook’s `python` and `python3`, and `CLAUDE_PROJECT_DIR` selected the project root.

### Results

| Experiment | Direct pytest output | Pytest exit | Hook exit | After restoration | Claude Code repair turns |
|---|---|---:|---:|---|---|
| Fault 1: Forbidden casual | 2 failed, 9 passed in 0.53s | 1 | 2 | 11 passed in 0.33s | Not measured |
| Fault 2: Unshifted rolling mean | 3 failed, 8 passed in 0.38s | 1 | 2 | 11 passed in 0.44s | Not measured |
| Fault 3: Silent unknown weather | 1 failed, 10 passed in 0.34s | 1 | 2 | 11 passed in 0.45s | Not measured |


## Fault 1: Forbidden casual

### Temporary diff


```diff
--- a/src/features.py
+++ b/src/features.py
@@ -82,7 +82,7 @@
 def feature_columns(df: pd.DataFrame) -> list[str]:
     """Numeric columns that are safe to feed the model."""
     numeric = df.select_dtypes(include="number").columns
-    return [c for c in numeric if c not in FORBIDDEN]
+    return [c for c in numeric if c not in FORBIDDEN or c == 'casual']
 
 
 if __name__ == "__main__":
```

### Direct pytest output

Command: `python -m pytest tests/test_leakage.py -q`.


```text
.F.......F.                                                              [100%]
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
__________ test_predictors_ignore_same_day_target_components[casual] ___________

component = 'casual'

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
>       pd.testing.assert_series_equal(original_today, changed_today, check_exact=True)

tests/test_leakage.py:105: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

left = array([ 2.20408490e+01,  3.63916360e+01,  5.89583000e+01,  1.18333390e+01,
        1.56300000e+03,  4.00000000e+00,  0...4680e-16, -1.00000000e+00,  0.00000000e+00,
        7.36300000e+03,  7.42100000e+03,  7.73600000e+03,  6.89314286e+03])
right = array([ 2.20408490e+01,  3.63916360e+01,  5.89583000e+01,  1.18333390e+01,
        2.56300000e+03,  4.00000000e+00,  0...4680e-16, -1.00000000e+00,  0.00000000e+00,
        7.36300000e+03,  7.42100000e+03,  7.73600000e+03,  6.89314286e+03])
err_msg = None

    def _raise(left, right, err_msg) -> NoReturn:
        if err_msg is None:
            if left.shape != right.shape:
                raise_assert_detail(
                    obj, f"{obj} shapes are different", left.shape, right.shape
                )
    
            diff = 0
            for left_arr, right_arr in zip(left, right, strict=True):
                # count up differences
                if not array_equivalent(left_arr, right_arr, strict_nan=strict_nan):
                    diff += 1
    
            diff = diff * 100.0 / left.size
            msg = f"{obj} values are different ({np.round(diff, 5)} %)"
>           raise_assert_detail(obj, msg, left, right, index_values=index_values)
E           AssertionError: Series are different
E           
E           Series values are different (6.25 %)
E           [index]: [temp, atemp, hum, windspeed, casual, dayofweek, is_weekend, is_holiday, is_workday, month_sin, month_cos, weather_severity, cnt_lag_1, cnt_lag_2, cnt_lag_7, cnt_roll_7]
E           [left]:  [22.040849, 36.391636, 58.9583, 11.833339, 1563.0, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6893.142857142857]
E           [right]: [22.040849, 36.391636, 58.9583, 11.833339, 2563.0, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6893.142857142857]

../../ma6-env/lib/python3.12/site-packages/pandas/_testing/asserters.py:689: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_no_forbidden_features - AssertionError: fo...
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[casual]
2 failed, 9 passed in 0.53s
```

Exit code: `1`. Stderr: empty.

### Hook invocation and actual stderr

Command: `bash .claude/hooks/check_leakage.sh`. The following JSON was provided on stdin:


```json
{
  "tool_name": "Edit",
  "tool_input": {
    "file_path": "/workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py",
    "old_string": "return [c for c in numeric if c not in FORBIDDEN]",
    "new_string": "return [c for c in numeric if c not in FORBIDDEN or c == 'casual']"
  }
}
```

Actual stderr:


```text
Leakage tests failed after editing /workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py:
            for left_arr, right_arr in zip(left, right, strict=True):
                # count up differences
                if not array_equivalent(left_arr, right_arr, strict_nan=strict_nan):
                    diff += 1
    
            diff = diff * 100.0 / left.size
            msg = f"{obj} values are different ({np.round(diff, 5)} %)"
>           raise_assert_detail(obj, msg, left, right, index_values=index_values)
E           AssertionError: Series are different
E           
E           Series values are different (6.25 %)
E           [index]: [temp, atemp, hum, windspeed, casual, dayofweek, is_weekend, is_holiday, is_workday, month_sin, month_cos, weather_severity, cnt_lag_1, cnt_lag_2, cnt_lag_7, cnt_roll_7]
E           [left]:  [22.040849, 36.391636, 58.9583, 11.833339, 1563.0, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6893.142857142857]
E           [right]: [22.040849, 36.391636, 58.9583, 11.833339, 2563.0, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6893.142857142857]

../../ma6-env/lib/python3.12/site-packages/pandas/_testing/asserters.py:689: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_no_forbidden_features - AssertionError: fo...
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[casual]
2 failed, 9 passed in 0.38s
```

Exit code: `2`. Stdout: empty.

### After source restoration

Command: `python -m pytest tests/test_leakage.py -q`.


```text
...........                                                              [100%]
11 passed in 0.33s
```

Exit code: `0`. Stderr: empty.

`test_no_forbidden_features` rejected `casual`. The independent same-day perturbation test also failed for the `casual` case: changing today’s target components changed a selected predictor for today. Both failures were expected from this injection.



## Fault 2: Unshifted rolling mean

### Temporary diff


```diff
--- a/src/features.py
+++ b/src/features.py
@@ -74,7 +74,7 @@
     out["cnt_lag_1"] = out[TARGET].shift(1)
     out["cnt_lag_2"] = out[TARGET].shift(2)  # Known two calendar days before prediction
     out["cnt_lag_7"] = out[TARGET].shift(LAG_WARMUP)
-    out["cnt_roll_7"] = out[TARGET].shift(1).rolling(LAG_WARMUP).mean()
+    out["cnt_roll_7"] = out[TARGET].rolling(LAG_WARMUP).mean()
 
     return out.dropna().reset_index(drop=True)
 
```

### Direct pytest output

Command: `python -m pytest tests/test_leakage.py -q`.


```text
....F....FF                                                              [100%]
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
__________ test_predictors_ignore_same_day_target_components[casual] ___________

component = 'casual'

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
>       pd.testing.assert_series_equal(original_today, changed_today, check_exact=True)

tests/test_leakage.py:105: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

left = array([ 2.2040849e+01,  3.6391636e+01,  5.8958300e+01,  1.1833339e+01,
        4.0000000e+00,  0.0000000e+00,  0.00000... 1.2246468e-16, -1.0000000e+00,  0.0000000e+00,  7.3630000e+03,
        7.4210000e+03,  7.7360000e+03,  6.8830000e+03])
right = array([ 2.20408490e+01,  3.63916360e+01,  5.89583000e+01,  1.18333390e+01,
        4.00000000e+00,  0.00000000e+00,  0...4680e-16, -1.00000000e+00,  0.00000000e+00,  7.36300000e+03,
        7.42100000e+03,  7.73600000e+03,  7.02585714e+03])
err_msg = None

    def _raise(left, right, err_msg) -> NoReturn:
        if err_msg is None:
            if left.shape != right.shape:
                raise_assert_detail(
                    obj, f"{obj} shapes are different", left.shape, right.shape
                )
    
            diff = 0
            for left_arr, right_arr in zip(left, right, strict=True):
                # count up differences
                if not array_equivalent(left_arr, right_arr, strict_nan=strict_nan):
                    diff += 1
    
            diff = diff * 100.0 / left.size
            msg = f"{obj} values are different ({np.round(diff, 5)} %)"
>           raise_assert_detail(obj, msg, left, right, index_values=index_values)
E           AssertionError: Series are different
E           
E           Series values are different (6.66667 %)
E           [index]: [temp, atemp, hum, windspeed, dayofweek, is_weekend, is_holiday, is_workday, month_sin, month_cos, weather_severity, cnt_lag_1, cnt_lag_2, cnt_lag_7, cnt_roll_7]
E           [left]:  [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6883.0]
E           [right]: [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 7025.857142857143]

../../ma6-env/lib/python3.12/site-packages/pandas/_testing/asserters.py:689: AssertionError
________ test_predictors_ignore_same_day_target_components[registered] _________

component = 'registered'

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
>       pd.testing.assert_series_equal(original_today, changed_today, check_exact=True)

tests/test_leakage.py:105: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

left = array([ 2.2040849e+01,  3.6391636e+01,  5.8958300e+01,  1.1833339e+01,
        4.0000000e+00,  0.0000000e+00,  0.00000... 1.2246468e-16, -1.0000000e+00,  0.0000000e+00,  7.3630000e+03,
        7.4210000e+03,  7.7360000e+03,  6.8830000e+03])
right = array([ 2.20408490e+01,  3.63916360e+01,  5.89583000e+01,  1.18333390e+01,
        4.00000000e+00,  0.00000000e+00,  0...4680e-16, -1.00000000e+00,  0.00000000e+00,  7.36300000e+03,
        7.42100000e+03,  7.73600000e+03,  7.02585714e+03])
err_msg = None

    def _raise(left, right, err_msg) -> NoReturn:
        if err_msg is None:
            if left.shape != right.shape:
                raise_assert_detail(
                    obj, f"{obj} shapes are different", left.shape, right.shape
                )
    
            diff = 0
            for left_arr, right_arr in zip(left, right, strict=True):
                # count up differences
                if not array_equivalent(left_arr, right_arr, strict_nan=strict_nan):
                    diff += 1
    
            diff = diff * 100.0 / left.size
            msg = f"{obj} values are different ({np.round(diff, 5)} %)"
>           raise_assert_detail(obj, msg, left, right, index_values=index_values)
E           AssertionError: Series are different
E           
E           Series values are different (6.66667 %)
E           [index]: [temp, atemp, hum, windspeed, dayofweek, is_weekend, is_holiday, is_workday, month_sin, month_cos, weather_severity, cnt_lag_1, cnt_lag_2, cnt_lag_7, cnt_roll_7]
E           [left]:  [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6883.0]
E           [right]: [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 7025.857142857143]

../../ma6-env/lib/python3.12/site-packages/pandas/_testing/asserters.py:689: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_rolling_mean_excludes_today - assert np.fl...
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[casual]
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[registered]
3 failed, 8 passed in 0.38s
```

Exit code: `1`. Stderr: empty.

### Hook invocation and actual stderr

Command: `bash .claude/hooks/check_leakage.sh`. The following JSON was provided on stdin:


```json
{
  "tool_name": "Edit",
  "tool_input": {
    "file_path": "/workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py",
    "old_string": "out[\"cnt_roll_7\"] = out[TARGET].shift(1).rolling(LAG_WARMUP).mean()",
    "new_string": "out[\"cnt_roll_7\"] = out[TARGET].rolling(LAG_WARMUP).mean()"
  }
}
```

Actual stderr:


```text
Leakage tests failed after editing /workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py:
                # count up differences
                if not array_equivalent(left_arr, right_arr, strict_nan=strict_nan):
                    diff += 1
    
            diff = diff * 100.0 / left.size
            msg = f"{obj} values are different ({np.round(diff, 5)} %)"
>           raise_assert_detail(obj, msg, left, right, index_values=index_values)
E           AssertionError: Series are different
E           
E           Series values are different (6.66667 %)
E           [index]: [temp, atemp, hum, windspeed, dayofweek, is_weekend, is_holiday, is_workday, month_sin, month_cos, weather_severity, cnt_lag_1, cnt_lag_2, cnt_lag_7, cnt_roll_7]
E           [left]:  [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 6883.0]
E           [right]: [22.040849, 36.391636, 58.9583, 11.833339, 4.0, 0.0, 0.0, 1.0, 1.2246467991473532e-16, -1.0, 0.0, 7363.0, 7421.0, 7736.0, 7025.857142857143]

../../ma6-env/lib/python3.12/site-packages/pandas/_testing/asserters.py:689: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_rolling_mean_excludes_today - assert np.fl...
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[casual]
FAILED tests/test_leakage.py::test_predictors_ignore_same_day_target_components[registered]
3 failed, 8 passed in 0.47s
```

Exit code: `2`. Stdout: empty.

### After source restoration

Command: `python -m pytest tests/test_leakage.py -q`.


```text
...........                                                              [100%]
11 passed in 0.44s
```

Exit code: `0`. Stderr: empty.

`test_rolling_mean_excludes_today` detected the incorrect seven-day mean. Both same-day perturbation cases also failed because today’s count now entered `cnt_roll_7`.



## Fault 3: Silent unknown weather

### Temporary diff


```diff
--- a/src/features.py
+++ b/src/features.py
@@ -27,7 +27,7 @@
     known = series.dropna()
     unknown = set(known.unique()) - set(WEATHER_ORDER)
     if unknown:
-        raise ValueError(f"unmapped weather labels: {sorted(unknown)}")
+        pass
     return series.map(WEATHER_ORDER).astype(float)
 
 
```

### Direct pytest output

Command: `python -m pytest tests/test_leakage.py -q`.


```text
........F..                                                              [100%]
=================================== FAILURES ===================================
_________________ test_weather_encoder_rejects_unknown_labels __________________

    def test_weather_encoder_rejects_unknown_labels():
>       with pytest.raises(ValueError, match="unmapped weather labels"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE ValueError

tests/test_leakage.py:82: Failed
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_weather_encoder_rejects_unknown_labels - F...
1 failed, 10 passed in 0.34s
```

Exit code: `1`. Stderr: empty.

### Hook invocation and actual stderr

Command: `bash .claude/hooks/check_leakage.sh`. The following JSON was provided on stdin:


```json
{
  "tool_name": "Edit",
  "tool_input": {
    "file_path": "/workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py",
    "old_string": "raise ValueError(f\"unmapped weather labels: {sorted(unknown)}\")",
    "new_string": "pass"
  }
}
```

Actual stderr:


```text
Leakage tests failed after editing /workspace/scratch/c8c26fb32eba/ma6-final/bikeshare-open/src/features.py:
........F..                                                              [100%]
=================================== FAILURES ===================================
_________________ test_weather_encoder_rejects_unknown_labels __________________

    def test_weather_encoder_rejects_unknown_labels():
>       with pytest.raises(ValueError, match="unmapped weather labels"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE ValueError

tests/test_leakage.py:82: Failed
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_weather_encoder_rejects_unknown_labels - F...
1 failed, 10 passed in 0.35s
```

Exit code: `2`. Stdout: empty.

### After source restoration

Command: `python -m pytest tests/test_leakage.py -q`.


```text
...........                                                              [100%]
11 passed in 0.45s
```

Exit code: `0`. Stderr: empty.

`test_weather_encoder_rejects_unknown_labels` failed because the modified encoder returned a mapped series instead of raising for `UNRECOGNIZED`.



## Live Claude Code observation for Fault 1

The user-provided Claude Code transcript contains these selected lines:


```text
PostToolUse:Edit hook returned blocking error
tests/test_leakage.py::test_no_forbidden_features FAILED
E       AssertionError: forbidden columns in feature set: {'casual'}
```

This is evidence of live Edit hook feedback and a failed forbidden-feature test for Fault 1. The supplied excerpt does not contain the full hook stderr, does not establish that the faulty edit was repaired, and does not provide a measured repair-turn count. It is separate from the local harness transcripts above.


## Feature regression and test-first chronology

The existing `test_cnt_lag_2_is_two_calendar_days_before` regression was demonstrated to fail by temporarily removing only the engineered `cnt_lag_2` assignment. The test compares the feature with the original raw target two calendar days earlier at two specified dates. The source was restored immediately after the failing run.

This experiment establishes that the current regression detects the removed feature implementation. The original test-first development sequence is not recorded.

### Temporary diff


```diff
--- a/src/features.py
+++ b/src/features.py
@@ -72,7 +72,6 @@
     # without it, cnt_roll_7 would contain today's count. -----------------
     # If you add a longer lag, raise LAG_WARMUP in src/config.py.
     out["cnt_lag_1"] = out[TARGET].shift(1)
-    out["cnt_lag_2"] = out[TARGET].shift(2)  # Known two calendar days before prediction
     out["cnt_lag_7"] = out[TARGET].shift(LAG_WARMUP)
     out["cnt_roll_7"] = out[TARGET].shift(1).rolling(LAG_WARMUP).mean()
 
```

### Without the feature

Command: `python -m pytest tests/test_leakage.py::test_cnt_lag_2_is_two_calendar_days_before -q`.


```text
F                                                                        [100%]
=================================== FAILURES ===================================
__________________ test_cnt_lag_2_is_two_calendar_days_before __________________

    def test_cnt_lag_2_is_two_calendar_days_before():
        """Check the engineered predictor against original CSV counts, not itself."""
        raw = load_raw()
        feats = build_features(raw).set_index("dteday")
        original = raw.set_index("dteday")[TARGET]
        for day in (pd.Timestamp("2011-06-15"), pd.Timestamp("2012-06-15")):
>           assert "cnt_lag_2" in feats.columns
E           AssertionError: assert 'cnt_lag_2' in Index(['instant', 'season', 'yr', 'mnth', 'holiday', 'weekday', 'temp',\n       'atemp', 'hum', 'windspeed', 'casual', ...kday', 'month_sin', 'month_cos',\n       'weather_severity', 'cnt_lag_1', 'cnt_lag_7', 'cnt_roll_7'],\n      dtype='str')
E            +  where Index(['instant', 'season', 'yr', 'mnth', 'holiday', 'weekday', 'temp',\n       'atemp', 'hum', 'windspeed', 'casual', ...kday', 'month_sin', 'month_cos',\n       'weather_severity', 'cnt_lag_1', 'cnt_lag_7', 'cnt_roll_7'],\n      dtype='str') =             instant  season      yr  ... cnt_lag_1 cnt_lag_7   cnt_roll_7\ndteday                               ...    ... 1787.0  1530.142857\n2012-12-31    731.0  WINTER  2012.0  ...    1796.0     920.0  1531.428571\n\n[714 rows x 27 columns].columns

tests/test_leakage.py:75: AssertionError
=========================== short test summary info ============================
FAILED tests/test_leakage.py::test_cnt_lag_2_is_two_calendar_days_before - As...
1 failed in 0.33s
```

Exit code: `1`. Stderr: empty.

### After source restoration


```text
.                                                                        [100%]
1 passed in 0.33s
```

Exit code: `0`. Stderr: empty.


## Fault 4: Bash writes outside the Edit/Write hook

This experiment ran in a disposable copy of the project. A Bash `cp` replaced that copy’s raw CSV with a file whose first observed `cnt` was changed from 1349 to 1350. The submitted project’s raw CSV was not written. The commands and outputs below are from this local execution; no live Claude Code Bash approval, callback, or repair-turn count was observed.

### Altered-data copy and checksums

```bash
sha256sum data/raw/bike_daily.csv
```

```text
a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc  data/raw/bike_daily.csv
```
Exit code: `0`.

```bash
python - <<'PY_CHANGE'
from pathlib import Path
raw = Path("data/raw/bike_daily.csv").read_bytes()
old = b",120,1229,1349,"
new = b",120,1229,1350,"
assert raw.count(old) == 1
Path("changed.csv").write_bytes(raw.replace(old, new, 1))
print("Changed the first observed cnt from 1349 to 1350 in changed.csv.")
PY_CHANGE
```

```text
Changed the first observed cnt from 1349 to 1350 in changed.csv.
```
Exit code: `0`.

```bash
cp changed.csv data/raw/bike_daily.csv
```

```text
(no stdout or stderr)
```
Exit code: `0`.

```bash
sha256sum data/raw/bike_daily.csv
```

```text
0f24d32bc1244c85a4f57a93369ef362ff3833d27456c8f475645cc404272c50  data/raw/bike_daily.csv
```
Exit code: `0`.

### Hook coverage

The configured matcher excludes the Bash tool name:

```bash
python - <<'PY_MATCHER'
import json
import re
from pathlib import Path
settings = json.loads(Path(".claude/settings.json").read_text())
for entry in settings["hooks"]["PostToolUse"]:
    pattern = entry["matcher"]
    print(f"PostToolUse matcher: {pattern}")
    print(f"Matches Bash: {bool(re.fullmatch(pattern, 'Bash'))}")
PY_MATCHER
```

```text
PostToolUse matcher: Edit|Write
Matches Bash: False
```
Exit code: `0`.

The following direct invocation supplied a Bash-shaped payload to the hook script. It returned without checks because the payload has no source-file `file_path`. This is a direct script test, not an automatically dispatched Claude Code callback:

```bash
printf '%s' '{"tool_name":"Bash","tool_input":{"command":"cp changed.csv data/raw/bike_daily.csv"}}' | bash .claude/hooks/check_leakage.sh
```

```text
(no stdout or stderr)
```
Exit code: `0`.

### Ingestion detects the altered bytes

```bash
make data
```

```text
python -m src.ingest
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/ma6-fault4-cl15taq_/bikeshare-open/src/ingest.py", line 44, in <module>
    df = load_raw()
         ^^^^^^^^^^
  File "/tmp/ma6-fault4-cl15taq_/bikeshare-open/src/ingest.py", line 32, in load_raw
    verify_raw_hash()
  File "/tmp/ma6-fault4-cl15taq_/bikeshare-open/src/ingest.py", line 29, in verify_raw_hash
    raise ValueError(f"raw dataset SHA-256 mismatch: {actual}")
ValueError: raw dataset SHA-256 mismatch: 0f24d32bc1244c85a4f57a93369ef362ff3833d27456c8f475645cc404272c50
make: *** [Makefile:13: data] Error 1
```
Exit code: `2`.

The copy succeeded, but `make data` rejected the changed SHA-256 before reading the data into the pipeline. The hash assertion therefore detects this write at ingestion; it does not prevent the Bash write. A Bash-specific pre-execution policy or filesystem permissions would be needed to prevent writes. An identical-byte copy would not trigger the hash assertion.

### Original project integrity

The original project’s raw-data hash was checked before and after the disposable-copy experiment:

```text
Before: a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc
After:  a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc
```

The disposable directory was removed after the experiment. Claude Code repair turns: not measured; the original project required no repair.

## Final restoration and verification

The source and raw-data hashes were checked before and after all current experiments:

| File | Before SHA-256 | After SHA-256 |
|---|---|---|
| `src/features.py` | `8dc092625e527ed4295c7944501fbca90caf9f3a7077fe17e8e2915e64f5ffef` | `8dc092625e527ed4295c7944501fbca90caf9f3a7077fe17e8e2915e64f5ffef` |
| `data/raw/bike_daily.csv` | `a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc` | `a6bed1577f6e4de56dcfae6d8315985073cc0ad3446c8c99ed60c86a0b5ad9dc` |

The source was restored byte-for-byte, and the original project's raw CSV remained unchanged. The following full-suite result was recorded after the source-fault experiments and before the disposable-copy experiment. Command: `python -m pytest tests/ -q`.


```text
.....................                                                    [100%]
21 passed in 1.14s
```

Exit code: `0`. Stderr: empty.
