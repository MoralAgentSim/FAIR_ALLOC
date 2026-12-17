# Data layout

| Path | Contents | Size |
|---|---|---|
| `human/` | Anonymized 101-participant fairness survey (`human_ratings_survey.xlsx`, with a CSV copy for convenience), questionnaire items and design notes | ~40 KB |
| `rebuttal_tables/` | Derived tables R1-R8 / Z1b / Z4a / Z4b from the experiment matrix | ~52 KB |
| `llm_experiments/` | Per-experiment processed metric tables (7 experiments) | 2.6 MB |
| `rebuttal_final/` | Frozen follow-up normalization (`learning_normalized.jsonl`, `negotiation_normalized.jsonl`), profile-check CSVs (`profile_followup/`), `tables/profile_run_classifications.csv`, and the frozen snapshot hash manifest | ~8 MB |
| `raw_logs/` | Only the two raw JSONL files used for the appendix trace excerpt (`app_R_traces.py`) | 152 KB |

`results/fairness_audit/01_normalized/` is the canonical normalized dataset
used by all figure and table scripts. The full raw LLM interaction logs
(8.4 GB, 803 JSONL files) and the 70 MB frozen `input_snapshot/` are not stored
in Git; see `docs/DATA_CARD.md` for what is required to re-derive normalized
data from raw logs.


Notes:
- `data/human/human_ratings_survey.csv` is a convenience copy of the xlsx file.
- `data/rebuttal_final/manifest.json` is the hash manifest of the original
  frozen snapshot (809 raw input files); those raw copies are not bundled, but
  the derived follow-up inputs needed by the camera-ready scripts are.
- Only two raw JSONL files required by `app_R_traces.py` are bundled under
  `data/raw_logs/`.
