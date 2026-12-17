# Appendix analysis

Scripts, derived data, tables and figures supporting the supplementary
appendix (A-N).

- `scripts/` — one script per appendix item, using the shared helpers in
  `app_common.py`. Run from the repository root, e.g.
  `python3 analysis/appendix/scripts/app_E1_learning_trajectories.py`.
- `data/` — appendix-specific derived CSVs and collected prompt texts.
- `tables/` — generated CSV/LaTeX tables.
- `figures/` — generated PDF/PNG/SVG figures.

`scripts/app_check_data.py` verifies that all upstream CSV inputs are present
with the expected row counts. All appendix inputs are derived from
`results/fairness_audit/` and `data/rebuttal_tables/`; raw interaction logs are
only needed by `app_R_traces.py` (two excerpt files are bundled under
`data/raw_logs/`).
