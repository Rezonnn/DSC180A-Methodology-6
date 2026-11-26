# Decisions

The first five entries preserve the starter decisions. Dated entries record subsequent choices, reasons, and observed experimental procedure.

- Exclude `casual`, `registered`: they sum to `cnt` exactly. Leaky model R^2 1.000 -> honest ridge 0.583.
- Exclude `cnt_2d_bfr`: a shipped 2-day lag we cannot test the alignment of. Build our own lags instead.
- Exclude `instant`, `yr`, `days_since_2011`: time indexes let a tree predict a flat constant past 2011 and a linear model extrapolate a trend we have no grounds for.
- Split 2011 / H1 2012 / H2 2012 by date. Test set touched once, after all feature work.
- Report mean and persistence baselines with every score. Persistence (test R^2 0.510, MAE 840) is within 0.07 R^2 of ridge and beats it on MAE; that caveat goes in the report.
- 2026-11-25 — Tested `cnt_roll_3`, using only the preceding three days; validation R² fell by 0.0036 for ridge and 0.0202 for HGB in the earlier local Claude Code run, so the feature was not retained.
- 2026-11-25 — Added `cnt_lag_2`, an independently verified count from exactly two calendar days earlier; it is available after the prior day's count is known and leaves `LAG_WARMUP = 7`. A same-environment comparison changes validation R² by -0.0022 for ridge and +0.0296 for HGB; retain it because the HGB gain exceeds the 0.01 practical threshold.
- 2026-11-25 — Added an explicit raw-column classification set and test, because the forbidden-column denylist alone does not reject newly added raw numeric fields; tested temporary data as requested instead of changing the source CSV.
- 2026-11-25 — Retained the starter Edit/Write PostToolUse hook, added a test of weather-label validation, and added a raw CSV hash check because Bash-based writes can bypass Edit/Write rules.
- 2026-11-25 — Added `/seed-fault` for repeatable fault experiments; preserved evidence from local hook and pytest reproductions without claiming unobserved Claude Code repair-turn counts.
- 2026-11-25 — Evaluated `cnt_t - cnt_lag_1` as an alternative HGB target with a fixed specification and no parameter search in the final script; it is defensible only when yesterday's actual demand is available. Earlier interactive work already exposed test scores, so the final runs are reproductions and do not establish a test-viewed-once history.
- 2026-11-25 — Preferred persistence for next-day deployment where MAE is the priority, because its test MAE is lower and implementation is simpler than ridge, despite a lower R².
- 2026-11-25 — Recomputed the before/after feature comparison and target transformation under the same versions in requirements.txt; the earlier mixed-version boosting delta is superseded by the measured values above.
- 2026-11-25 — Added an independent same-day perturbation check of every selected predictor, including innocuously named aliases; perturb each target constituent in memory while preserving the accounting identity.
- 2026-11-25 — Run the pipeline and experiments with one BLAS/OpenMP thread to avoid excessive parallel overhead on this small dataset; use module entry points so a clean checkout can import src.
- 2026-11-25 — Updated CLAUDE.md's tree-model explanation to describe fixed partitions rather than a universal prediction-range claim; retained its existing seed-fault workflow and distinct two-day-lag guidance.
- 2026-11-25 — Record direct hook-script experiments separately from the observed live Claude Code Fault 1 event, so the evidence identifies the procedure that actually produced it.
- 2026-11-25 — Treat observed same-day weather as a retrospective evaluation condition; deployment would require available forecast weather and a fresh evaluation.
- 2026-11-25 — Switch from local qwen3.5:9b assistance to ChatGPT after repeated local timeouts, as requested; retain attribution for agent-generated implementation and analysis.
- 2026-11-25 — Demonstrate the Bash-copy fault on a disposable project copy: the copy succeeds outside the Edit/Write matcher, while make data rejects its changed hash; preserve the submitted raw CSV.
