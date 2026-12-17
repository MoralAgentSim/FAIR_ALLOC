# Legacy analysis utilities

This package contains shared metric/statistics/I-O helpers (`metrics.py`,
`stats.py`, `io_utils.py`) used by `fair_alloc.audit`, together with the
original raw-log ingestion and rebuttal-table scripts from the internal
analysis workflow.

Only the shared helpers are needed for the public reproduction pipeline
(`scripts/reproduce_all.sh`). The remaining modules document how normalized
tables were derived from raw experiment logs; they require the full raw-log
archive, which is not bundled here (only two trace-excerpt files are included
under `data/raw_logs/`). They are retained for transparency and are not part
of the bundled-data reproduction path.

Run the related tests from the repository root:

```bash
pytest tests/analysis_utils -q
```
