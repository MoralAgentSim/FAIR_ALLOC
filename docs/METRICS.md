# Metrics and estimands

The canonical metric definitions and computation notes are in
[`results/fairness_audit/metrics_computation_reference.md`](../results/fairness_audit/metrics_computation_reference.md).

Key estimands:

- **Transfer** `T` — total HP or budget share transferred to receivers.
- **Equality alignment** `E_N` / `E_L` / conditional receiver equality `E_R`.
- **Contribution alignment** `C_N`.
- **Acceptance** — stakeholder average score / approval probability.
- **Revision decomposition** — ΔT (transfer change) and redistribution
  magnitude `R` separating amount from recipient composition.
- **Profile-selective signature** `Q_m = q_m(m) - mean_{p != m} q_m(p)`,
  normalized by its theoretical range; initial enactment uses `Q_m > 5%`,
  conditional retention requires positive late `Q_m` over Cycles 8-10.

Metric implementations and tests live in `src/fair_alloc/analysis_utils/metrics.py`,
`src/fair_alloc/analysis_utils/stats.py` and `src/fair_alloc/audit/`.
