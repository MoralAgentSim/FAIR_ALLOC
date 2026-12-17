# Reproducibility guide

## Environment

- Python >= 3.10 (the submission package was tested on Python 3.10/3.12).
- Install dependencies: `pip install -r requirements.txt`.
- No API keys are needed to reproduce figures/tables.

## Reproduction from bundled normalized data

Run from the repository root:

```bash
bash scripts/reproduce_main.sh
bash scripts/reproduce_appendix.sh
bash scripts/reproduce_camera_ready.sh
```

`scripts/reproduce_all.sh` runs all three and the data readiness check
(`analysis/appendix/scripts/app_check_data.py`).

Expected main outputs (under `results/fairness_audit/05_figures/` and
`06_tables/`):

- `fig_learning_trajectories_profiles.{pdf,png,svg}`
- `fig_negotiation_transition_heatmap.{pdf,png,svg}`
- `figS_v3_combined.{pdf,png,svg}`
- `figureP_revision_pathways.{pdf,png,svg}`
- `table_human_ratings.tex`, `table_acceptance_norm_regression.tex`

Camera-ready outputs are written to `analysis/camera_ready/figures/` together with
`verification_3_4.json`, `verification_5_6.json`,
`verification_fig5_v3.json`. The Figure 5/6 verification recomputes all 72
independent Learning run-level hidden-redistribution rates and all 72 profile
checks from the bundled frozen normalized JSONL; it verifies the two derived
CSV hashes recorded in `data/rebuttal_final/profile_followup/manifest.json`.
If the optional full frozen `input_snapshot/` is placed under
`data/rebuttal_final/input_snapshot/` it also verifies all 809 raw input file
hashes.

Appendix outputs are written to `analysis/appendix/figures/` and `analysis/appendix/tables/`.

## Tests

```bash
pytest -q
```

136 tests pass; 8 tests are skipped (4 legacy raw-log ingestion tests and
4 simulator tests that require a config not bundled here).

## Static checks (optional)

The reproduction path does not require linting, but the source tree is kept
clean under a lightweight rule set:

```bash
python3 -m compileall -q src analysis scripts tests
ruff check src analysis/main analysis/camera_ready analysis/appendix/scripts scripts tests
```

The ruff configuration is in `pyproject.toml` (`E9`, `F401`, `F841`, `F821`,
`F811`); `analysis/legacy/` is excluded from strict checks.

## Running experiments

Runners live at the repository root (`scripts/run_*.py`) and dispatch to
`src/fair_alloc/harnesses/`. They use `configs/` and the engine in `src/fair_alloc/`, and read API keys
from `.env` (copy `.env.example`). Example dry-runs:

```bash
python3 scripts/run_stateless_discuss.py --run-id example-discuss --dry-run
python3 scripts/run_stateless_history.py --run-id example-history --dry-run
python3 scripts/run_matrix.py --help
```

Generated raw output requires a writable `data/raw_logs/` or the runner's
configured output path; see `src/fair_alloc/harnesses/cli.py` for options.

## Reproducing normalized data from raw logs

The ingestion pipeline (`src/fair_alloc/audit/run.py`, `src/fair_alloc/analysis_utils/`) expects
the full raw-log tree and legacy archives that are not bundled here. Place
them under `data/raw_logs/` and adjust paths if needed; the legacy ingestion
tests are skipped by default for this reason.


## Paper artifact mapping

| Paper output | Source script(s) | Output file(s) |
|---|---|---|
| Figure 1 (three audit questions) | manuscript asset | `docs/assets/figure1_motivation.png` |
| Figure 2 (framework and architecture) | manuscript asset | `docs/assets/figure2_framework.png`, `docs/assets/figure2_framework.pdf` |
| Figure 3 (Learning trajectories, primary, Panel A) | `analysis/camera_ready/plot_camera_ready_figures_3_4.py` | `analysis/camera_ready/figures/figure3_learning_primary_A_only.*` |
| Figure 4 (Negotiation transition heatmap) | `analysis/camera_ready/plot_camera_ready_figures_3_4.py` | `analysis/camera_ready/figures/figure4_negotiation_truetype.*` |
| Figure 5 (Two-stage revision pathways, compact) | `analysis/camera_ready/plot_camera_ready_figure5_compact_v3.py` | `analysis/camera_ready/figures/figure5_pathways_compact_v3.*` |
| Figure 6 (System dependence and profile checks) | `analysis/camera_ready/plot_camera_ready_figures_5_6_v2.py` | `analysis/camera_ready/figures/figure6_system_camera_ready.*` |
| Figures S / P (intermediate exports) | `analysis/main/figS_v2.py`, `analysis/main/figP_revision_pathways.py` | `results/fairness_audit/05_figures/` |
| Appendix A-N figures and tables | `analysis/appendix/scripts/app_*.py` | `analysis/appendix/figures/`, `analysis/appendix/tables/` |
