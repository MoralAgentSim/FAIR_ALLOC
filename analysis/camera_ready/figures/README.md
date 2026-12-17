# Camera-ready Figure 5/6 outputs

Run `python3 analysis/camera_ready/plot_camera_ready_figures_5_6_v2.py` from
the repository root. The compact camera-ready Figure 5 is produced by
`analysis/camera_ready/plot_camera_ready_figure5_compact_v3.py`.

The earlier wide Figure 5 layout is written to `intermediate/`; the compact
version is the camera-ready Figure 5.

Frozen normalized records under `data/rebuttal_final/` were used to recompute
all 72 run-level hidden-redistribution rates and all 72 potential profile
checks; derived input hashes are verified in `verification_5_6.json`. The full
70 MB frozen `input_snapshot/` (809 raw input files) is archived separately; if
placed under `data/rebuttal_final/input_snapshot/`, all 809 raw-file hashes are
also verified. Four late-incomplete checks are listed separately. Figure 6B
uses the >5 pp gate at both stages with profile order Selfish, Kin, Reciprocal,
Universal.
