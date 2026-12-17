# Model and harness configuration

The full model configuration table is in
`analysis/appendix/tables/app_B2_model_configs.csv` (extracted from run manifests and
logs). Summary:

| Backbone | Requested model / alias | Provider |
|---|---|---|
| GPT-4o | `gpt-4o` | OpenAI / `tongyuan` endpoint for some runs |
| Qwen | `qwen-plus` | Alibaba |
| DeepSeek | `deepseek-chat`, `deepseek-reasoner` | DeepSeek |
| GLM | `glm-4.7-flash` / `glm-4.7-flashX` | Zhipu |
| Gemma | `batiai/gemma4-26b:iq4` | local weights |

Harnesses: LLM-flat, ReAct, Reflexion, MoRE (with explicit moral profiles).
Prompt variants: explicit, label-blind, neutral. Use `src/fair_alloc/harnesses/constants.py`
`MODEL_PRESETS` for the runner mapping.

## Important caveats

- `deepseek-chat` and `deepseek-reasoner` both resolved to the same served
  DeepSeek model family during data collection; the difference is the
  reasoning-mode parameter. The paper's matrix records the alias per harness
  (flat/MoRE used `deepseek-reasoner`; ReAct/Reflexion used `deepseek-chat`).
- Requested model names do not pin server versions or decoding parameters over
  time. Raw records store the filename alias rather than a server
  `system_fingerprint`. Treat reruns with a live API as a replication rather
  than an exact reproduction of historical weights.
- Gemma is local quantized weights and is the most version-stable backbone.
