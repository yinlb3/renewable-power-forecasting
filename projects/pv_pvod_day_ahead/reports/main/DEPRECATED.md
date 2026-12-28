# DEPRECATED after the lead correction

This `main` folder is the earlier 0-day-embargo run (87 folds, 104,500
daytime rows). It uses `persist = t-24 h power` features that were not
observed at the documented PVOD issue time, and its training cutoff has
no lead buffer. Do not cite these numbers as a primary result.

The lead-safe primary table is in `../embargo3/` with valid NWP-only
models in `../lead_analysis/valid_overall_embargo3.csv`. See
`projects/pv_pvod_day_ahead/report_cn.md` section 4 for the correction.
