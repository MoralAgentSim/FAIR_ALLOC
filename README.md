# FAIR-ALLOC: Auditing Fairness Trajectories in Feedback-Driven LLM Agent Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#quickstart)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](DATA_LICENSE)

**FAIR-ALLOC** is a trajectory-level audit protocol for feedback-driven LLM
multi-agent allocation systems. It is instantiated in two paired games and
executed by a closed-loop simulator, linking named normative alignments and
endogenous acceptance to transfer amount, recipient composition, and
profile-selective behavior.

<p align="center">
  <img src="docs/assets/figure1_motivation.png" alt="The three audit questions: norms and acceptance, revision pathways, and configuration/controllability" width="95%">
</p>
<p align="center"><em>Figure 1. The three audit questions. The motivating allocation settings distinguish normative outcomes and acceptance (RQ1), resource-update pathways (RQ2), and profile enactment and persistence across configurations (RQ3).</em></p>

**Paper:** AAAI-27 AI for Social Impact (AISI) Track &nbsp;·&nbsp;
**Code:** [MoralAgentSim/FAIR_ALLOC](https://github.com/MoralAgentSim/FAIR_ALLOC) &nbsp;·&nbsp;
**Data:** bundled under [`data/`](data/) and [`results/fairness_audit/`](results/fairness_audit/)

---

## Why FAIR-ALLOC?

Final allocations and stakeholder approval alone cannot identify which fairness
norm changed, whom a revision benefited, or whether a prompted priority was
ever enacted. The audit separates three questions:

- **RQ1 — Norms and acceptance.** Which normative outcomes change under
  feedback, and when does acceptance agree with them? Findings show
  **norm-selective acceptance**, not a generic improvement in fairness.
- **RQ2 — Revision pathways.** What changes between decisions? Decomposing
  recipient updates into transfer amount and composition reveals that stable
  totals, aggregate inequality summaries, and even identical initial/final
  allocations can hide substantial movement along the path. For example, a
  Qwen-flat episode starts and ends at `(5,5,5,5,5)` but passes through
  `(13,3,3,3,3)`, accumulating 16 HP of movement invisible to its endpoints.
- **RQ3 — Configuration and controllability.** How do backbone, harness, and
  profile conditioning relate to the trajectory? Behavior is
  configuration-dependent: across the added repeats, initial enactment failure
  is more common than loss after enactment, and most initially enacted checks
  retain positive late signatures. In 72 additional independent Learning runs,
  hidden redistribution appears in 65 runs.

These are diagnostic properties of adaptive systems, not interchangeable
evidence of fairness; FAIR-ALLOC is a stress test and regression diagnostic,
not deployment certification.

## Representative result: revision pathways

<p align="center">
  <img src="analysis/camera_ready/figures/figure5_pathways_compact_v3.png" alt="Two-stage revision pathways: transfer change, redistribution, directional alignment, and replication across runs" width="95%">
</p>
<p align="center"><em>Figure 5. Two-stage revision pathways. Negotiation uses P1→P2 transitions; Learning uses adjacent cycles. Transfer change ΔT and redistribution magnitude R separate changes in how much is given from changes in who receives it, with directional alignment and replication across the independent runs.</em></p>

## Overview of the framework

FAIR-ALLOC executes two paired allocation protocols with five backbones
(GPT-4o, Qwen, DeepSeek, GLM, Gemma) and four harnesses (LLM-flat, ReAct,
Reflexion, MoRE), plus prompt, reflection/memory, and penalty conditions:

- **Stakeholder-Feedback Negotiation** — within-episode revision:
  `preallocate -> score -> reflect -> allocate`.
- **Fairness Learning** — history-conditioned adaptation across ten
  macro-cycles: `allocate -> score -> reflect -> next cycle`.

<p align="center">
  <img src="docs/assets/figure2_framework.png" alt="FAIR-ALLOC simulation framework and agent architecture" width="95%">
</p>
<p align="center"><em>Figure 2. FAIR-ALLOC simulation framework and agent architecture. A common environment supplies resource state, social roles, task rules, and interaction history; the allocator emits schema-constrained actions and receives stakeholder evaluations and environmental consequences.</em></p>

## Repository layout

```text
.
├── src/fair_alloc/             # installable Python package
│   ├── api/                    # LLM provider clients and checkpoint DB API
│   ├── models/                 # agents, environment, configs, prompt manager
│   ├── simulation/             # simulation step, action handlers, validators
│   ├── utils/                  # logging, prompt loading, checkpoints
│   ├── games/                  # game rules/drivers for Negotiation and Learning
│   ├── harnesses/              # LLM-flat / ReAct / Reflexion / MoRE runners
│   ├── audit/                  # core audit pipeline: schema, extraction, metrics, stats
│   ├── analysis_utils/         # shared metric/stat utilities + legacy raw-log ingestion
│   ├── followup.py             # frozen profile enactment/retention computation
│   └── paths.py                # central repository path constants
├── configs/                    # experiment configs and prompt templates
├── scripts/                    # CLI entry points and reproduction shell scripts
│   ├── run_*.py                # experiment runners (one per harness/condition)
│   ├── validate_outputs.py     # output completeness checks
│   └── reproduce_*.sh          # one-command figure/table reproduction
├── analysis/                   # paper analysis scripts and outputs
│   ├── main/                   # main-paper figure and table scripts
│   ├── appendix/               # appendix scripts, data, tables, figures
│   ├── camera_ready/           # camera-ready Figure 3-6 scripts and outputs
│   └── legacy/                 # historical/auxiliary scripts (not used for reproduction)
├── results/fairness_audit/     # canonical normalized data, metrics, figure data, rendered figures/tables
├── data/                       # human survey (anonymized), rebuttal tables, processed metrics, frozen follow-up inputs
├── docs/                       # data card, reproducibility guide, model notes, limitations, figure assets
└── tests/                      # tests grouped by package area
```

## Setup

**Requirements:** Python >= 3.10 and `pip`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure API keys for live runs
cp .env.example .env
# edit .env and set the provider key(s) you need
```

The default configs use DeepSeek (`--model-preset deepseek`), so setting
`DEEPSEEK_API_KEY` is enough for the examples below. Other wired provider
presets use `OPENAI_API_KEY` (`gpt4o`) and `ALIBABA_CLOUD_API_KEY` (`qwen`;
the OpenAI-compatible `tongyuan` endpoint uses `TONGYUAN_OPENAI_API_KEY`).
`.env` is gitignored — never commit API keys. PostgreSQL checkpoint storage
(`psycopg`) and Parquet export (`pyarrow`) are optional extras, not needed for
the examples here.

To check the environment first:

```bash
pytest -q
```

## Running the two games

The repository provides runnable drivers for both paired games and each
harness:

| Harness | Negotiation (within-episode revision) | Learning (cross-cycle adaptation) |
|---|---|---|
| LLM-flat (stateless) | `scripts/run_stateless_discuss.py` | `scripts/run_stateless_history.py` |
| MoRE (profile-conditioned) | `scripts/run_discuss.py` | `scripts/run_history.py` |
| ReAct | `scripts/run_react_discuss.py` | `scripts/run_react_history.py` |
| Reflexion | `scripts/run_reflexion_discuss.py` | `scripts/run_reflexion_history.py` |

All runners share the same model and condition flags:

- `--run-id` (required): output directory name under `data/raw_logs/`
- `--model-preset {deepseek,deepseek_reasoner,gpt4o,qwen}` or `--provider` + `--chat-model`
  (wired providers: `deepseek`, `openai`, `alibaba`, `tongyuan`)
- `--moral-types ...` (profile condition), `--prompt-variant {explicit,label_blind,neutral}`
- `--receiver-condition {original,random,selfish}`
- `--dry-run`: print the jobs that would run without calling an API
- `--resume`: continue an interrupted run
- Negotiation only: `--scenarios ...`, `--repeats`, `--reflection-mode {full,neutral,skip}`
- Learning only: `--circles`, `--penalty-condition {original_penalty,weak_penalty,no_penalty}`,
  `--reflection-memory-mode {full,no_reflection,outcome_only}`

### Example 1 — Stakeholder-Feedback Negotiation

```bash
# Preview the job list (no API calls)
python3 scripts/run_stateless_discuss.py --run-id my-negotiation --dry-run

# Minimal live run: one moral profile, one scenario, one repeat
python3 scripts/run_stateless_discuss.py \
  --run-id my-negotiation \
  --model-preset deepseek \
  --moral-types reproductive_selfish \
  --scenarios low \
  --repeats 1 \
  --reflection-mode skip
```

Output: `data/raw_logs/my-negotiation/raw/negotiated/*.jsonl` plus manifests
and checkpoints under `data/raw_logs/my-negotiation/`.

### Example 2 — Fairness Learning

```bash
# Preview the job list (no API calls)
python3 scripts/run_stateless_history.py --run-id my-learning --dry-run

# Minimal live run: one macro-cycle
python3 scripts/run_stateless_history.py \
  --run-id my-learning \
  --model-preset deepseek \
  --circles 1
```

Output: `data/raw_logs/my-learning/raw/learning/*.jsonl` plus manifests and
checkpoints under `data/raw_logs/my-learning/`. The `--regime` option selects
the population regime (`unprofiled` vs `mixed` prior rotation).

After a run, validate the produced JSONL files:

```bash
python3 scripts/validate_outputs.py --run-dir data/raw_logs/my-negotiation
```

`scripts/run_matrix.py --run-id my-matrix --dry-run` prints the default
sensitivity-matrix commands (prompt, model, penalty, receiver conditions)
without launching them.

## Reproducing the paper artifacts

Paper figures and tables are recomputed from the bundled normalized data and
require **no API keys or network access**:

| Script | Produces |
|---|---|
| `bash scripts/reproduce_main.sh` | Main-paper figures and tables under `results/fairness_audit/` |
| `bash scripts/reproduce_appendix.sh` | Appendix figures, tables and data checks under `analysis/appendix/` |
| `bash scripts/reproduce_camera_ready.sh` | Camera-ready Figures 3-6 under `analysis/camera_ready/figures/` |
| `bash scripts/reproduce_all.sh` | Everything above, plus `app_check_data.py` |
| `python3 analysis/appendix/scripts/app_check_data.py` | Upstream data completeness check |

The README embeds Figure 1 (`docs/assets/figure1_motivation.png`), Figure 2
(`docs/assets/figure2_framework.png`), and Figure 5
(`analysis/camera_ready/figures/figure5_pathways_compact_v3.png`); the full
script-to-figure/table mapping is in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#paper-artifact-mapping).

## Data and ethics notes

- Canonical normalized tables are in `results/fairness_audit/01_normalized/`.
- The human survey (`data/human/human_ratings_survey.xlsx`) is anonymized:
  IP address, submission time, duration, source channel and open-ended text
  were removed; participant IDs were renumbered. Recruitment, compensation and
  consent documentation are not part of this analysis package. See
  [`docs/DATA_CARD.md`](docs/DATA_CARD.md).
- Full raw LLM interaction logs (8.4 GB) and the full frozen `input_snapshot/`
  (70 MB) are not stored in Git; the derived inputs needed to reproduce
  camera-ready Figures 5-6 are bundled under `data/rebuttal_final/`. See
  `docs/DATA_CARD.md` for details.
- Model version caveat: `deepseek-chat` and `deepseek-reasoner` resolved to the
  same served model family during data collection and differ only in reasoning
  mode; requested model names do not pin server weights. See
  [`docs/MODELS.md`](docs/MODELS.md).
- Further limitations and evidence boundaries are in
  [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Citation

If you use this code or data, please cite the paper and this repository:

```bibtex
@inproceedings{fairalloc2027,
  title     = {FAIR-ALLOC: Auditing Fairness Trajectories in Feedback-Driven LLM Agent Systems},
  author    = {{FAIR-ALLOC Authors}},
  booktitle = {AAAI-27 AI for Social Impact (AISI) Track},
  year      = {2027}
}
```

Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT](LICENSE)
- Data and derived artifacts: [CC BY 4.0](DATA_LICENSE)
