# Data card

## Sources

The benchmark contains synthetic LLM-driven multi-agent interaction traces from
two games executed by the simulator in this repository:

1. **Stakeholder-Feedback Negotiation** — five scenarios (`low`, `equal_share`,
   `high`, `single_specialist`, `hitchhike`) x four moral profiles x five
   backbones x system conditions.
2. **Fairness Learning** — ten macro-cycles x four profiles x five backbones x
   system conditions.

Backbones: GPT-4o, Qwen (`qwen-plus`), DeepSeek (`deepseek-chat` /
`deepseek-reasoner`), GLM (`glm-4.7-flash`), Gemma 4 (local quantized weights).
Harnesses: LLM-flat, ReAct, Reflexion, MoRE (profile-conditioned). Additional
conditions: label-blind / neutral prompts, reflection-memory ablations, penalty
ablations, and independent repeats reported in the final analysis.

## Bundled data

| Path | Description |
|---|---|
| `results/fairness_audit/01_normalized/` | Canonical normalized decisions, allocations, scores, reasoning records, intervals and human ratings |
| `results/fairness_audit/02_validation/`, `02_audit/` | Validation summaries and audit metadata |
| `results/fairness_audit/03_metrics/` | Per-episode / per-decision metrics |
| `results/fairness_audit/04_statistics/` | Statistical estimates |
| `results/fairness_audit/04_figure_data/` | Figure-ready aggregate tables |
| `results/fairness_audit/06_summary_tables/`, `06_tables/` | Summary tables |
| `data/rebuttal_tables/` | Rebuttal/explanatory tables R1-R8, Z1b, Z4a, Z4b |
| `data/llm_experiments/` | Processed per-experiment metric tables for seven prompt/penalty/reflection conditions |
| `data/rebuttal_final/` | Frozen final follow-up: normalized JSONL for the independent repeats, profile-check and hidden-redistribution CSVs, and profile run classifications |
| `data/human/` | Anonymized 101-participant x 39-item fairness survey, questionnaire items, design notes |
| `data/raw_logs/` | Two raw JSONL files used for `analysis/appendix/scripts/app_R_traces.py` |

## Data not in Git

- Full raw LLM logs: 803 JSONL files, 8.4 GB (not bundled). The frozen snapshot in `data/rebuttal_final/`
  contains the normalized records sufficient to recompute the camera-ready
  profile/follow-up numbers; the 70 MB `input_snapshot/` with raw file copies
  and full hash list is archived separately and available on request.
- The human survey recruitment/compensation/consent documentation is not in
  the analysis package. The release includes only anonymized rating columns
  and consent column (blank in the source export).

## Anonymization applied

- Removed from human survey: submission timestamp, completion duration,
  channel/source detail, IP address, and item-31 free-text responses.
- `序号` renumbered 1..101.
- Open-ended text in the survey may contain personal remarks and is not
  included; free-text rationale analysis is not part of the released files.

## Known data boundaries

- Learning trajectories are single-run descriptive trajectories; no sampling
  interval is implied unless explicitly reported for the independent repeats.
- Several runs have incomplete late cycles; those checks are listed explicitly
  in `analysis/camera_ready/figures/figure6B_excluded_checks.csv`.
- Requested model identifiers do not verify resolved server versions or
  identical decoding parameters across dates. See `docs/MODELS.md`.
