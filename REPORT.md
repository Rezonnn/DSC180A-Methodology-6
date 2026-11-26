# Results

This project predicts daily Capital Bikeshare demand (`cnt`) using calendar, weather and historical demand measurements. The raw mirror contains 728 observed days from January 3, 2011 through December 31, 2012; March 10, 2011 is absent. Reindexing to a complete daily calendar before computing lags prevents a previous observation from being mistaken for the previous calendar day. After the seven-day history requirement and the missing date's downstream effects, 714 usable rows remain: 348 for training in 2011, 182 for validation in January–June 2012, and 184 for testing in July–December 2012. Split dates, estimators and hyperparameters remain fixed.

The final added predictor, `cnt_lag_2`, is the count from exactly two calendar days earlier. It is built after calendar reindexing and verified against raw counts on June 15 in both years. Its information is available after the preceding day's counts have been recorded, and it does not extend `LAG_WARMUP = 7`. It is distinct from the excluded, externally supplied `cnt_2d_bfr` field.

The following comparison uses the same pinned dependency environment and identical rows for both feature sets. The before configuration removes only `cnt_lag_2`. MAE is in rides; all scores use the original count scale. Sources are `docs/baseline_metrics.json` and `reports/metrics.json`.

| Feature set | Method | Validation R² | Validation MAE | Test R² | Test MAE |
|---|---|---:|---:|---:|---:|
| Before: 14 features | Mean baseline | -0.9318 | 2002.2 | -2.1441 | 2847.7 |
| Before: 14 features | Persistence baseline | 0.4507 | 900.6 | 0.5099 | 840.1 |
| Before: 14 features | Ridge | 0.6475 | 832.9 | 0.5833 | 947.1 |
| Before: 14 features | Gradient boosting | 0.2185 | 1296.6 | -0.4975 | 1972.6 |
| After: 15 features | Mean baseline | -0.9318 | 2002.2 | -2.1441 | 2847.7 |
| After: 15 features | Persistence baseline | 0.4507 | 900.6 | 0.5099 | 840.1 |
| After: 15 features | Ridge | 0.6453 | 833.4 | 0.5830 | 945.5 |
| After: 15 features | Gradient boosting | 0.2481 | 1269.8 | -0.4737 | 1947.9 |

Adding `cnt_lag_2` changes validation R² by -0.0022 for ridge and +0.0296 for boosting. The boosting gain exceeds the assignment's 0.01 practical threshold, so the feature is retained. This threshold is a decision rule, not a statistical significance test. The small ridge decrease means the feature does not uniformly improve both models. The earlier local Claude Code experiment with `cnt_roll_3`, computed with `shift(1).rolling(3)`, produced reported validation decreases of 0.0036 for ridge and 0.0202 for boosting; that feature was rejected. Those earlier observations are separate from the reproduced table above.

Verification includes the raw-column classification contract, the immutable raw-file hash, explicit calendar-lag checks and a same-day perturbation test. The last test changes today's target and each constituent count in memory and requires every selected predictor for today to remain unchanged. It therefore detects a current-target alias without depending on the alias's name. Same-day observed weather remains a limitation: these scores describe a retrospective evaluation conditional on supplied weather. A deployed next-day system would need available weather forecasts and a new evaluation using those forecasts.

# Headline finding

The exact identity `cnt = casual + registered` explains the misleading near-perfect score obtained when those same-day components enter the model: the model can reconstruct its target. Excluding them, using calendar-correct lags and keeping a chronological split changes the question to prediction with historical information.

On the final test period, untransformed boosting has R² = -0.4737. This negative score still **beats the training-mean baseline**, whose test R² is -2.1441; the reference in the R² formula is the test target's mean, which is different from predicting the 2011 training mean. The poor score is consistent with a growing demand level and the limited trend extrapolation supplied by fixed tree partitions. It is not a reason to hide the model or change the split, and does not imply a universal bound on boosted predictions at the training target maximum.

Ridge **only narrowly beats persistence on R²**: 0.5830 versus 0.5099, a difference of 0.0731. Persistence has the better MAE: 840.1 versus ridge's 945.5 rides. Much of the useful predictive information is already in yesterday's demand. Both baselines are therefore essential to interpreting the fitted models.

# Exercise 4: target transformation

The alternative boosting target is daily change, `cnt_t - cnt_lag_1`, with the same predictors, split dates, `random_state=0` and `max_iter=300`. To recover a count prediction, add yesterday's actual count to the predicted change. This treats boosting as a learned correction to persistence rather than asking it to forecast the full growing level.

The fixed experiment computes validation before test and does not search over transformations or tune parameters. It has also been rerun for reproducibility. Earlier interactive work exposed test scores, so this submission does not claim that the test set was viewed exactly once across the entire development history. The final comparison and recommendation must be read with that limitation.

The transformed model obtains validation R² = 0.6057 and MAE = 843.7. Untransformed boosting obtains 0.2481 and 1269.8; persistence obtains 0.4507 and 900.6; ridge obtains 0.6453 and 833.4, respectively. On test, transformed boosting obtains R² = 0.5663 and MAE = 895.9. It improves substantially on the untransformed tree, but remains below ridge's test R² of 0.5830 and above persistence's test MAE of 840.1. The result supports investigating a change target without establishing that it is the best deployed method.

The transformation is defensible for a one-day forecast issued after yesterday's actual count is available. It uses no same-day target. For a forecast several days ahead, intervening actual counts would be unavailable, so this evaluation would not directly apply. The weather-availability limitation also remains. `reports/transformation.json` stores this separate experiment; `reports/metrics.json` continues to contain the required untransformed pipeline.

# Exercise 5: ridge vs persistence

For an application whose operational objective is smaller typical absolute errors, the recommendation is persistence. Ridge has test R² = 0.5830, compared with persistence's 0.5099, but its MAE is 945.5 rather than 840.1 rides. Persistence therefore reduces MAE by 105.4 rides, requires no fitting and is straightforward to explain and maintain.

If unusually large errors carry a disproportionate cost, ridge's better squared-error performance may justify considering it. That choice should follow a specified operational loss and prospective evaluation, rather than selecting whichever metric makes a model look strongest. Neither result guarantees performance after another shift in travel patterns.

# Attribution

**Development models:** local `qwen3.5:9b` through Ollama and Claude Code, named `bikeshare-coder` with a 65,536-token context; followed by ChatGPT GPT-6 Astra Pro for completion, verification and report preparation after local timeouts. The ChatGPT context size was not measured. No controlled comparison of agent sizes was performed.

**Agent-written or agent-modified work:**

- `src/features.py`: engineered `cnt_lag_2`; `src/config.py`: explicit raw-column classifications; `src/ingest.py`: immutable-input hash verification.
- `tests/test_leakage.py` and `tests/test_contract.py`: lag verification, unexpected-weather rejection, independent raw-schema checks, hash validation and same-day target perturbations.
- `src/train.py`: shared scoring function for a consistent comparison; the starter model definitions and temporal split were retained. `scripts/`: before-feature comparison, fixed target-change experiment and report generation.
- `agent/audit.py`: CSV/Parquet support, explicit predictor selection, settings loading and unsuccessful-audit handling. These helper changes were tested without claiming a live model audit.
- The `seed-fault` skill, reproducible local fault records, execution fixes, result tables and explanatory documentation. The starter supplied the original pipeline, exclusions, baselines, hook and reviewer definitions.

**Student directions and methodological decisions:**

- The student selected `cnt_roll_3`, explicitly required shifting before rolling on the calendar, and requested consistency with the seven-day features and `LAG_WARMUP = 7`.
- The student required `cnt_lag_2` to remain distinct from unverified raw fields and requested actual command results. The retained two-day-lag implementation was present in the supplied project; its retention rationale was checked against the reproduced validation comparison.
- The student requested the independent raw-column contract and temporary-data testing instead of modifying the raw CSV, then requested ChatGPT completion after prolonged local timeouts.
- The final transformation analysis and MAE-based deployment recommendation are agent-assisted arguments recorded in `docs/DECISIONS.md`; they are not presented as independently recorded student judgments.

The available live transcript establishes detection of Fault 1. Local tests establish the other recorded fault sensitivities, but do not establish Claude Code repair-turn counts. A teammate audit, a completed Agent SDK audit result and the original ordered development history were not present in the supplied materials. Their status is recorded in `docs/AUDIT.md` and `docs/SEEDED_FAULTS.md`; no missing transcript or history has been invented.
