# Decisions

One line per methodological decision: what you chose, why, and what it changed.
Agents append here via the `/new-feature` skill; you append here by hand.

- Exclude `casual`, `registered`: they sum to `cnt` exactly. Leaky model R^2 1.000 -> honest ridge 0.583.
- Exclude `cnt_2d_bfr`: a shipped 2-day lag we cannot test the alignment of. Build our own lags instead.
- Exclude `instant`, `yr`, `days_since_2011`: time indexes let a tree predict a flat constant past 2011 and a linear model extrapolate a trend we have no grounds for.
- Split 2011 / H1 2012 / H2 2012 by date. Test set touched once, after all feature work.
- Report mean and persistence baselines with every score. Persistence (test R^2 0.510, MAE 840) is within 0.07 R^2 of ridge and beats it on MAE; that caveat goes in the report.
- 2026-11-25 — Tested `cnt_roll_3`, using only the preceding three days; validation R² fell by 0.0036 for ridge and 0.0202 for HGB in the earlier local Claude Code run, so the feature was not retained.
- 2026-11-25 — Added `cnt_lag_2`, an independently verified count from exactly two calendar days earlier; it is available at next-day prediction time and leaves `LAG_WARMUP = 7`. Validation R² changed by -0.0022 for ridge and +0.0683 for HGB. The HGB validation gain warranted retaining the feature.
- 2026-11-25 — Added an explicit raw-column classification set and test, because the forbidden-column denylist alone does not reject newly added raw numeric fields.
- 2026-11-25 — Retained the starter Edit/Write PostToolUse hook, added a test of weather-label validation, and added a raw CSV hash check because Bash-based writes can bypass Edit/Write rules.
- 2026-11-25 — Added `/seed-fault` for repeatable fault experiments; preserved evidence from local hook and pytest reproductions without claiming unobserved Claude Code repair-turn counts.
- 2026-11-25 — Evaluated `cnt_t - cnt_lag_1` as an alternative HGB target, using a fixed specification selected without consulting held-out test results; it is defensible only when yesterday's actual demand is available.
- 2026-11-25 — Preferred persistence for next-day deployment where MAE is the priority, because its test MAE is lower and implementation is simpler than ridge, despite a lower R².
