# Results

We forecast daily Capital Bikeshare demand (`cnt`) using daily calendar, weather, and historical demand measurements from 2011–2012. The processed data contain 728 observed days, with March 10, 2011 missing. Calendar reindexing occurs before the lag calculations to avoid treating the preceding row as the preceding calendar day. Models train on 2011, validate on January–June 2012, and are finally evaluated on July–December 2012. Same-day `casual` and `registered` counts are excluded because they sum to the target. Mean and yesterday-again persistence baselines are evaluated on the same partitions.

The added predictor, `cnt_lag_2`, equals the total count from exactly two days earlier and is separately checked against source data on named dates. Its inputs are known before the prediction day, and it does not change the seven-day warm-up period. Below, **MAE is in rides**, and all scores are computed on the original count scale.

| Feature set | Method | Validation R² | Validation MAE | Test R² | Test MAE |
|---|---|---:|---:|---:|---:|
| Before | Mean baseline | -0.9318 | 2002.2 | -2.1441 | 2847.7 |
| Before | Persistence baseline | 0.4507 | 900.6 | 0.5099 | 840.1 |
| Before | Ridge | 0.6475 | 832.9 | 0.5833 | 947.1 |
| Before | Gradient boosting | 0.2185 | 1296.6 | -0.4975 | 1972.6 |
| After | Mean baseline | -0.9318 | 2002.2 | -2.1441 | 2847.7 |
| After | Persistence baseline | 0.4507 | 900.6 | 0.5099 | 840.1 |
| After | Ridge | 0.6453 | 833.4 | 0.5830 | 945.5 |
| After | Gradient boosting | 0.2868 | 1226.0 | -0.4128 | 1912.7 |

Adding the two-day lag changes validation R² by -0.0022 for ridge and +0.0683 for gradient boosting. The ridge change is negligible, whereas the gradient-boosting improvement exceeds the assignment's 0.01 practical threshold. The feature is retained for that validation benefit, not because it uniformly improves all methods. We also tried `cnt_roll_3`, computed from the preceding three days, but rejected it after observing validation decreases of 0.0036 (ridge) and 0.0202 (gradient boosting).

# Headline finding

A model that uses same-day `casual` and `registered` can obtain R² around 1.0 by reconstructing `cnt = casual + registered`; this is arithmetic leakage, not a usable forecast. With a chronological split, the mean baseline reaches test R² = -2.1441, confirming substantial change in demand levels over time. Persistence reaches test R² = 0.5099 and MAE = 840.1, while ridge reaches R² = 0.5830 and MAE = 945.5. Gradient boosting has R² = -0.4128; a tree ensemble cannot extrapolate its predictions beyond the observed training target range in the way a linear model can. Ridge's R² advantage over persistence is modest and comes with worse MAE. The added two-day lag improves boosting's validation R² by +0.0683, but does not overturn this central finding.

# Exercise 4: target transformation

To test whether predicting a growing level is a particular problem for trees, I trained gradient boosting to predict the **daily change** `cnt_t - cnt_lag_1` rather than the total count. Predictions were converted back to counts by adding yesterday's actual ridership: `predicted_cnt = cnt_lag_1 + predicted_change`. The model and hyperparameters were fixed before evaluation; the original train/validation/test dates were retained.

On validation, the transformed model reaches R² = 0.6166, MAE = 823.1, compared with untransformed boosting R² = 0.2868, MAE = 1226.0. It also compares favorably with the validation persistence baseline (R² = 0.4507, MAE = 900.6). In the final test evaluation, the transformed model reaches R² = 0.5687, MAE = 881.5. These results support the explanation that learning changes can mitigate some level-extrapolation difficulties; they do not establish that gradient boosting is invariably preferable.

The transformation is defensible for a next-day forecast made after yesterday's actual total is available: it uses no same-day target information. It would not be defensible unchanged for a multi-day-ahead forecast where intervening actual counts are unavailable. It is also closely related to a learned correction of persistence, so its incremental value must be assessed against that baseline, not only against the untransformed tree. The submitted `reports/metrics.json` still contains the untransformed results.

# Exercise 5: ridge vs persistence

For a forecast intended to minimize typical daily absolute errors, I would deploy persistence instead of ridge. Ridge's test R² of 0.5830 exceeds persistence's 0.5099 by +0.0731, but ridge has MAE = 945.5 versus 840.1 rides for persistence. Predicting yesterday's ridership is easier to explain, requires no model fitting, and performs better on the chosen absolute-error measure. Ridge might still be preferable if unusually large squared errors are particularly costly; that would require a different operational objective rather than choosing a model based on R² alone.

# Attribution

**Models used for AI-assisted development:** `qwen3.5:9b` via the local Ollama-backed Claude Code configuration (`bikeshare-coder`, 65,536-token context), followed by ChatGPT assistance with implementation, tests, experiments, and documentation. Model changes occurred during development; no additional Claude Code model size comparison is claimed. The forecasting estimators themselves are the scikit-learn models in `src/train.py`.

**AI-assisted work:** the two-day lag and verification test, independent raw-column contract tests, raw-file integrity check, fault-reproduction tests and documentation, the `seed-fault` skill, the target-change experiment, and preparation of the report. The starter already contained the time split, baseline estimators, original model definitions, existing lag construction, leakage tests, and Claude Code hook.

**Methodological decisions:** exclude same-day arithmetic leakage and unverified shipped features; retain chronological train/validation/test periods; report both simple baselines; test the known-at-prediction-time two-day lag and retain it based on the boosting validation gain; reject the unhelpful three-day rolling mean; use an explicit raw-schema contract; investigate a next-day change target without reselecting parameters on the held-out test set; and prefer persistence for an MAE-focused deployment. These choices and their reasons are recorded in `docs/DECISIONS.md`.
