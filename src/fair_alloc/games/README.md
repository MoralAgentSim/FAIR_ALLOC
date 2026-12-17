# Mini-games

Game rules and driver scripts for the two paired FAIR-ALLOC protocols:

- `moral_allocation_multi/moral_allocation_discuss.py` — Stakeholder-Feedback
  Negotiation (within-episode revision: preallocate, score, reflect, allocate).
- `moral_allocation_multi/moral_allocation_history.py` — Fairness Learning
  (cross-cycle adaptation: allocate, score, reflect, next cycle).
- `moral_allocation_multi/preallocate.py`, `score.py`, `reflect.py` — shared
  stage helpers.

The experiment runners in `scripts/run_*.py` (backed by `fair_alloc.harnesses`)
drive these games through the simulation engine in `src/fair_alloc/`. See
`docs/REPRODUCIBILITY.md` for setup.
