"""Regenerate the required five-section report from measured results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    before = json.loads((ROOT / "docs/baseline_metrics.json").read_text())
    after = json.loads((ROOT / "reports/metrics.json").read_text())
    transform = json.loads((ROOT / "reports/transformation.json").read_text())
    names = [("baseline_mean", "Mean baseline"),
             ("baseline_persistence", "Persistence baseline"),
             ("ridge", "Ridge"), ("hgb", "Gradient boosting")]
    rows = []
    for configuration, metrics in [("Before: 14 features", before),
                                   ("After: 15 features", after)]:
        for key, name in names:
            valid, test = metrics[key]["valid"], metrics[key]["test"]
            rows.append(f'| {configuration} | {name} | {valid["r2"]:.4f} | {valid["mae"]:.1f} | {test["r2"]:.4f} | {test["mae"]:.1f} |')
    vr = after["ridge"]["valid"]["r2"] - before["ridge"]["valid"]["r2"]
    vh = after["hgb"]["valid"]["r2"] - before["hgb"]["valid"]["r2"]
    p, r, h, m = [after[k]["test"] for k in
                   ["baseline_persistence", "ridge", "hgb", "baseline_mean"]]
    tv, tt = transform["valid"], transform["test"]
    av, pv = after["ridge"]["valid"], after["baseline_persistence"]["valid"]
    if vh <= 0.01:
        raise ValueError("The retained feature's recorded validation rationale needs review")
    if not (m["r2"] < h["r2"] < 0 and r["r2"] > p["r2"] and r["mae"] > p["mae"]):
        raise ValueError("Measured results changed; review the headline and deployment recommendation")

    report = f'''# Results

This project predicts daily Capital Bikeshare demand (`cnt`) using calendar, weather and historical demand measurements. The raw mirror contains 728 observed days from January 3, 2011 through December 31, 2012; March 10, 2011 is absent. Reindexing to a complete daily calendar before computing lags prevents a previous observation from being mistaken for the previous calendar day. After the seven-day history requirement and the missing date's downstream effects, 714 usable rows remain: {after['n_train']} for training in 2011, {after['n_valid']} for validation in January–June 2012, and {after['n_test']} for testing in July–December 2012. Split dates, estimators and hyperparameters remain fixed.

The final added predictor, `cnt_lag_2`, is the count from exactly two calendar days earlier. It is built after calendar reindexing and verified against raw counts on June 15 in both years. Its information is available after the preceding day's counts have been recorded, and it does not extend `LAG_WARMUP = 7`. It is distinct from the excluded, externally supplied `cnt_2d_bfr` field.

The following comparison uses the same pinned dependency environment and identical rows for both feature sets. The before configuration removes only `cnt_lag_2`. MAE is in rides; all scores use the original count scale. Sources are `docs/baseline_metrics.json` and `reports/metrics.json`.

| Feature set | Method | Validation R² | Validation MAE | Test R² | Test MAE |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Adding `cnt_lag_2` changes validation R² by {vr:+.4f} for ridge and {vh:+.4f} for boosting. The boosting gain exceeds the assignment's 0.01 practical threshold, so the feature is retained. This threshold is a decision rule, not a statistical significance test. The small ridge decrease means the feature does not uniformly improve both models. The earlier local Claude Code experiment with `cnt_roll_3`, computed with `shift(1).rolling(3)`, produced reported validation decreases of 0.0036 for ridge and 0.0202 for boosting; that feature was rejected. Those earlier observations are separate from the reproduced table above.

Verification includes the raw-column classification contract, the immutable raw-file hash, explicit calendar-lag checks and a same-day perturbation test. The last test changes today's target and each constituent count in memory and requires every selected predictor for today to remain unchanged. It therefore detects a current-target alias without depending on the alias's name. Same-day observed weather remains a limitation: these scores describe a retrospective evaluation conditional on supplied weather. A deployed next-day system would need available weather forecasts and a new evaluation using those forecasts.

# Headline finding

The exact identity `cnt = casual + registered` explains the misleading near-perfect score obtained when those same-day components enter the model: the model can reconstruct its target. Excluding them, using calendar-correct lags and keeping a chronological split changes the question to prediction with historical information.

On the final test period, untransformed boosting has R² = {h['r2']:.4f}. This negative score still **beats the training-mean baseline**, whose test R² is {m['r2']:.4f}; the reference in the R² formula is the test target's mean, which is different from predicting the 2011 training mean. The poor score is consistent with a growing demand level and the limited trend extrapolation supplied by fixed tree partitions. It is not a reason to hide the model or change the split, and does not imply a universal bound on boosted predictions at the training target maximum.

Ridge **only narrowly beats persistence on R²**: {r['r2']:.4f} versus {p['r2']:.4f}, a difference of {r['r2']-p['r2']:.4f}. Persistence has the better MAE: {p['mae']:.1f} versus ridge's {r['mae']:.1f} rides. Much of the useful predictive information is already in yesterday's demand. Both baselines are therefore essential to interpreting the fitted models.

# Exercise 4: target transformation

The alternative boosting target is daily change, `cnt_t - cnt_lag_1`, with the same predictors, split dates, `random_state=0` and `max_iter=300`. To recover a count prediction, add yesterday's actual count to the predicted change. This treats boosting as a learned correction to persistence rather than asking it to forecast the full growing level.

The fixed experiment computes validation before test and does not search over transformations or tune parameters. It has also been rerun for reproducibility. Earlier interactive work exposed test scores, so this submission does not claim that the test set was viewed exactly once across the entire development history. The final comparison and recommendation must be read with that limitation.

The transformed model obtains validation R² = {tv['r2']:.4f} and MAE = {tv['mae']:.1f}. Untransformed boosting obtains {after['hgb']['valid']['r2']:.4f} and {after['hgb']['valid']['mae']:.1f}; persistence obtains {pv['r2']:.4f} and {pv['mae']:.1f}; ridge obtains {av['r2']:.4f} and {av['mae']:.1f}, respectively. On test, transformed boosting obtains R² = {tt['r2']:.4f} and MAE = {tt['mae']:.1f}. It improves substantially on the untransformed tree, but remains below ridge's test R² of {r['r2']:.4f} and above persistence's test MAE of {p['mae']:.1f}. The result supports investigating a change target without establishing that it is the best deployed method.

The transformation is defensible for a one-day forecast issued after yesterday's actual count is available. It uses no same-day target. For a forecast several days ahead, intervening actual counts would be unavailable, so this evaluation would not directly apply. The weather-availability limitation also remains. `reports/transformation.json` stores this separate experiment; `reports/metrics.json` continues to contain the required untransformed pipeline.

# Exercise 5: ridge vs persistence

For an application whose operational objective is smaller typical absolute errors, the recommendation is persistence. Ridge has test R² = {r['r2']:.4f}, compared with persistence's {p['r2']:.4f}, but its MAE is {r['mae']:.1f} rather than {p['mae']:.1f} rides. Persistence therefore reduces MAE by {r['mae']-p['mae']:.1f} rides, requires no fitting and is straightforward to explain and maintain.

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
'''
    (ROOT / "REPORT.md").write_text(report)
    notes = ROOT / "docs/DECISIONS.md"
    lines = notes.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("- 2026-11-25 — Added `cnt_lag_2`"):
            lines[i] = (f"- 2026-11-25 — Added `cnt_lag_2`, an independently verified count from exactly two calendar days earlier; "
                        f"it is available after the prior day's count is known and leaves `LAG_WARMUP = 7`. "
                        f"A same-environment comparison changes validation R² by {vr:+.4f} for ridge and {vh:+.4f} for HGB; "
                        "retain it because the HGB gain exceeds the 0.01 practical threshold.")
    notes.write_text("\n".join(lines) + "\n")
    print(f"Updated REPORT.md ({len(report.split())} words) and the measured feature decision")


if __name__ == "__main__":
    main()
