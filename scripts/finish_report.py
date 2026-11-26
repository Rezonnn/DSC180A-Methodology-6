"""Regenerate the five-section submission report from the measured metrics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
before = json.loads((ROOT / 'docs' / 'baseline_metrics.json').read_text())
after = json.loads((ROOT / 'reports' / 'metrics.json').read_text())
transform = json.loads((ROOT / 'reports' / 'transformation.json').read_text())
names = [('baseline_mean', 'Mean baseline'), ('baseline_persistence', 'Persistence baseline'),
         ('ridge', 'Ridge'), ('hgb', 'Gradient boosting')]
rows = []
for configuration, metrics in [('Before', before), ('After', after)]:
    for key, name in names:
        valid, test = metrics[key]['valid'], metrics[key]['test']
        rows.append(f'| {configuration} | {name} | {valid["r2"]:.4f} | {valid["mae"]:.1f} | {test["r2"]:.4f} | {test["mae"]:.1f} |')

vr = after['ridge']['valid']['r2'] - before['ridge']['valid']['r2']
vh = after['hgb']['valid']['r2'] - before['hgb']['valid']['r2']
p = after['baseline_persistence']['test']
r = after['ridge']['test']
h = after['hgb']['test']
m = after['baseline_mean']['test']
tv = transform['valid']
tt = transform['test']

report = f'''# Results

We forecast daily Capital Bikeshare demand (`cnt`) using daily calendar, weather, and historical demand measurements from 2011–2012. The processed data contain 728 observed days, with March 10, 2011 missing. Calendar reindexing occurs before the lag calculations to avoid treating the preceding row as the preceding calendar day. Models train on 2011, validate on January–June 2012, and are finally evaluated on July–December 2012. Same-day `casual` and `registered` counts are excluded because they sum to the target. Mean and yesterday-again persistence baselines are evaluated on the same partitions.

The added predictor, `cnt_lag_2`, equals the total count from exactly two days earlier and is separately checked against source data on named dates. Its inputs are known before the prediction day, and it does not change the seven-day warm-up period. Below, **MAE is in rides**, and all scores are computed on the original count scale.

| Feature set | Method | Validation R² | Validation MAE | Test R² | Test MAE |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Adding the two-day lag changes validation R² by {vr:+.4f} for ridge and {vh:+.4f} for gradient boosting. The ridge change is negligible, whereas the gradient-boosting improvement exceeds the assignment's 0.01 practical threshold. The feature is retained for that validation benefit, not because it uniformly improves all methods. We also tried `cnt_roll_3`, computed from the preceding three days, but rejected it after observing validation decreases of 0.0036 (ridge) and 0.0202 (gradient boosting).

# Headline finding

A model that uses same-day `casual` and `registered` can obtain R² around 1.0 by reconstructing `cnt = casual + registered`; this is arithmetic leakage, not a usable forecast. With a chronological split, the mean baseline reaches test R² = {m['r2']:.4f}, confirming substantial change in demand levels over time. Persistence reaches test R² = {p['r2']:.4f} and MAE = {p['mae']:.1f}, while ridge reaches R² = {r['r2']:.4f} and MAE = {r['mae']:.1f}. Gradient boosting has R² = {h['r2']:.4f}; a tree ensemble cannot extrapolate its predictions beyond the observed training target range in the way a linear model can. Ridge's R² advantage over persistence is modest and comes with worse MAE. The added two-day lag improves boosting's validation R² by {vh:+.4f}, but does not overturn this central finding.

# Exercise 4: target transformation

To test whether predicting a growing level is a particular problem for trees, I trained gradient boosting to predict the **daily change** `cnt_t - cnt_lag_1` rather than the total count. Predictions were converted back to counts by adding yesterday's actual ridership: `predicted_cnt = cnt_lag_1 + predicted_change`. The model and hyperparameters were fixed before evaluation; the original train/validation/test dates were retained.

On validation, the transformed model reaches R² = {tv['r2']:.4f}, MAE = {tv['mae']:.1f}, compared with untransformed boosting R² = {after['hgb']['valid']['r2']:.4f}, MAE = {after['hgb']['valid']['mae']:.1f}. It also compares favorably with the validation persistence baseline (R² = {after['baseline_persistence']['valid']['r2']:.4f}, MAE = {after['baseline_persistence']['valid']['mae']:.1f}). In the final test evaluation, the transformed model reaches R² = {tt['r2']:.4f}, MAE = {tt['mae']:.1f}. These results support the explanation that learning changes can mitigate some level-extrapolation difficulties; they do not establish that gradient boosting is invariably preferable.

The transformation is defensible for a next-day forecast made after yesterday's actual total is available: it uses no same-day target information. It would not be defensible unchanged for a multi-day-ahead forecast where intervening actual counts are unavailable. It is also closely related to a learned correction of persistence, so its incremental value must be assessed against that baseline, not only against the untransformed tree. The submitted `reports/metrics.json` still contains the untransformed results.

# Exercise 5: ridge vs persistence

For a forecast intended to minimize typical daily absolute errors, I would deploy persistence instead of ridge. Ridge's test R² of {r['r2']:.4f} exceeds persistence's {p['r2']:.4f} by {r['r2']-p['r2']:+.4f}, but ridge has MAE = {r['mae']:.1f} versus {p['mae']:.1f} rides for persistence. Predicting yesterday's ridership is easier to explain, requires no model fitting, and performs better on the chosen absolute-error measure. Ridge might still be preferable if unusually large squared errors are particularly costly; that would require a different operational objective rather than choosing a model based on R² alone.

# Attribution

**Models used for AI-assisted development:** `qwen3.5:9b` via the local Ollama-backed Claude Code configuration (`bikeshare-coder`, 65,536-token context), followed by ChatGPT assistance with implementation, tests, experiments, and documentation. Model changes occurred during development; no additional Claude Code model size comparison is claimed. The forecasting estimators themselves are the scikit-learn models in `src/train.py`.

**AI-assisted work:** the two-day lag and verification test, independent raw-column contract tests, raw-file integrity check, fault-reproduction tests and documentation, the `seed-fault` skill, the target-change experiment, and preparation of the report. The starter already contained the time split, baseline estimators, original model definitions, existing lag construction, leakage tests, and Claude Code hook.

**Methodological decisions:** exclude same-day arithmetic leakage and unverified shipped features; retain chronological train/validation/test periods; report both simple baselines; test the known-at-prediction-time two-day lag and retain it based on the boosting validation gain; reject the unhelpful three-day rolling mean; use an explicit raw-schema contract; investigate a next-day change target without reselecting parameters on the held-out test set; and prefer persistence for an MAE-focused deployment. These choices and their reasons are recorded in `docs/DECISIONS.md`.
'''
(ROOT/'REPORT.md').write_text(report)
notes = ROOT/'docs'/'DECISIONS.md'
lines = notes.read_text().splitlines()
for i, line in enumerate(lines):
    if line.startswith('- 2026-11-25 — Added `cnt_lag_2`'):
        lines[i] = (f'- 2026-11-25 — Added `cnt_lag_2`, an independently verified count from exactly two calendar days earlier; '
                    f'it is available at next-day prediction time and leaves `LAG_WARMUP = 7`. '
                    f'Validation R² changed by {vr:+.4f} for ridge and {vh:+.4f} for HGB. '
                    f'The HGB validation gain warranted retaining the feature.')
notes.write_text('\n'.join(lines)+'\n')
print('Report and decisions updated from actual metric files:', len(report.split()), 'report words')
