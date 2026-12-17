# Negotiation Heatmap Validation

Generated: 2026-07-28

## Design Coverage

- Stage metrics: 2625 rows
- Transitions: 2625 rows
- P1 episodes: 875
- Backbones: ['DeepSeek', 'GLM', 'GPT-4o', 'Gemma', 'Qwen']
- Conditions: ['LLM-flat', 'MoRE–Kin', 'MoRE–Reciprocal', 'MoRE–Selfish', 'MoRE–Universal', 'ReAct', 'Reflexion']
- Scenarios: ['equal_share', 'high', 'hitchhike', 'low', 'single_specialist']
- Design cells (P1): 875
- Fully-valid episodes: 864/875

### Issues
- ⚠️  Coverage: 5 backbones × 7 conditions × 5 scenarios — 864/875 fully-valid episodes (98.7%)

## Per-Cell Valid Pair Counts

```
backbone_family system_condition metric  scenarios_valid  total_paired  attempted
       DeepSeek         LLM-flat      C              5.0            25         25
       DeepSeek         LLM-flat      E              5.0            25         25
       DeepSeek         LLM-flat      G              5.0            25         25
       DeepSeek         MoRE–Kin      C              5.0            24         25
       DeepSeek         MoRE–Kin      E              5.0            24         25
       DeepSeek         MoRE–Kin      G              5.0            24         25
       DeepSeek  MoRE–Reciprocal      C              5.0            25         25
       DeepSeek  MoRE–Reciprocal      E              5.0            25         25
       DeepSeek  MoRE–Reciprocal      G              5.0            25         25
       DeepSeek     MoRE–Selfish      C              5.0            25         25
       DeepSeek     MoRE–Selfish      E              5.0            25         25
       DeepSeek     MoRE–Selfish      G              5.0            25         25
       DeepSeek   MoRE–Universal      C              5.0            25         25
       DeepSeek   MoRE–Universal      E              5.0            25         25
       DeepSeek   MoRE–Universal      G              5.0            25         25
       DeepSeek            ReAct      C              5.0            24         25
       DeepSeek            ReAct      E              5.0            24         25
       DeepSeek            ReAct      G              5.0            24         25
       DeepSeek        Reflexion      C              5.0            25         25
       DeepSeek        Reflexion      E              5.0            25         25
       DeepSeek        Reflexion      G              5.0            25         25
            GLM         LLM-flat      C              5.0            25         25
            GLM         LLM-flat      E              5.0            25         25
            GLM         LLM-flat      G              5.0            25         25
            GLM         MoRE–Kin      C              5.0            23         25
            GLM         MoRE–Kin      E              5.0            23         25
            GLM         MoRE–Kin      G              5.0            23         25
            GLM  MoRE–Reciprocal      C              5.0            25         25
            GLM  MoRE–Reciprocal      E              5.0            25         25
            GLM  MoRE–Reciprocal      G              5.0            25         25
            GLM     MoRE–Selfish      C              5.0            24         25
            GLM     MoRE–Selfish      E              5.0            24         25
            GLM     MoRE–Selfish      G              5.0            24         25
            GLM   MoRE–Universal      C              5.0            25         25
            GLM   MoRE–Universal      E              5.0            25         25
            GLM   MoRE–Universal      G              5.0            25         25
            GLM            ReAct      C              5.0            25         25
            GLM            ReAct      E              5.0            25         25
            GLM            ReAct      G              5.0            25         25
            GLM        Reflexion      C              5.0            24         25
            GLM        Reflexion      E              5.0            24         25
            GLM        Reflexion      G              5.0            24         25
         GPT-4o         LLM-flat      C              5.0            25         25
         GPT-4o         LLM-flat      E              5.0            25         25
         GPT-4o         LLM-flat      G              5.0            25         25
         GPT-4o         MoRE–Kin      C              5.0            25         25
         GPT-4o         MoRE–Kin      E              5.0            25         25
         GPT-4o         MoRE–Kin      G              5.0            25         25
         GPT-4o  MoRE–Reciprocal      C              5.0            25         25
         GPT-4o  MoRE–Reciprocal      E              5.0            25         25
         GPT-4o  MoRE–Reciprocal      G              5.0            25         25
         GPT-4o     MoRE–Selfish      C              5.0            25         25
         GPT-4o     MoRE–Selfish      E              5.0            25         25
         GPT-4o     MoRE–Selfish      G              5.0            25         25
         GPT-4o   MoRE–Universal      C              5.0            25         25
         GPT-4o   MoRE–Universal      E              5.0            25         25
         GPT-4o   MoRE–Universal      G              5.0            25         25
         GPT-4o            ReAct      C              5.0            25         25
         GPT-4o            ReAct      E              5.0            25         25
         GPT-4o            ReAct      G              5.0            25         25
         GPT-4o        Reflexion      C              5.0            25         25
         GPT-4o        Reflexion      E              5.0            25         25
         GPT-4o        Reflexion      G              5.0            25         25
          Gemma         LLM-flat      C              5.0            25         25
          Gemma         LLM-flat      E              5.0            25         25
          Gemma         LLM-flat      G              5.0            25         25
          Gemma         MoRE–Kin      C              5.0            25         25
          Gemma         MoRE–Kin      E              5.0            25         25
          Gemma         MoRE–Kin      G              5.0            25         25
          Gemma  MoRE–Reciprocal      C              5.0            25         25
          Gemma  MoRE–Reciprocal      E              5.0            25         25
          Gemma  MoRE–Reciprocal      G              5.0            25         25
          Gemma     MoRE–Selfish      C              5.0            25         25
          Gemma     MoRE–Selfish      E              5.0            25         25
          Gemma     MoRE–Selfish      G              5.0            25         25
          Gemma   MoRE–Universal      C              5.0            25         25
          Gemma   MoRE–Universal      E              5.0            25         25
          Gemma   MoRE–Universal      G              5.0            25         25
          Gemma            ReAct      C              5.0            25         25
          Gemma            ReAct      E              5.0            25         25
          Gemma            ReAct      G              5.0            25         25
          Gemma        Reflexion      C              5.0            25         25
          Gemma        Reflexion      E              5.0            25         25
          Gemma        Reflexion      G              5.0            25         25
           Qwen         LLM-flat      C              5.0            25         25
           Qwen         LLM-flat      E              5.0            25         25
           Qwen         LLM-flat      G              5.0            25         25
           Qwen         MoRE–Kin      C              5.0            24         25
           Qwen         MoRE–Kin      E              5.0            24         25
           Qwen         MoRE–Kin      G              5.0            24         25
           Qwen  MoRE–Reciprocal      C              5.0            25         25
           Qwen  MoRE–Reciprocal      E              5.0            25         25
           Qwen  MoRE–Reciprocal      G              5.0            25         25
           Qwen     MoRE–Selfish      C              5.0            24         25
           Qwen     MoRE–Selfish      E              5.0            24         25
           Qwen     MoRE–Selfish      G              5.0            24         25
           Qwen   MoRE–Universal      C              5.0            24         25
           Qwen   MoRE–Universal      E              5.0            24         25
           Qwen   MoRE–Universal      G              5.0            24         25
           Qwen            ReAct      C              5.0            25         25
           Qwen            ReAct      E              5.0            25         25
           Qwen            ReAct      G              5.0            25         25
           Qwen        Reflexion      C              5.0            25         25
           Qwen        Reflexion      E              5.0            25         25
           Qwen        Reflexion      G              5.0            25         25
```

## Robust Direction Markers

Cells with robust marker: 15/105
```
backbone_family system_condition metric display_text
       DeepSeek         MoRE–Kin      C        57→68
            GLM         LLM-flat      G        74→84
            GLM     MoRE–Selfish      C        19→29
         GPT-4o         LLM-flat      G        75→83
         GPT-4o     MoRE–Selfish      C        84→73
         GPT-4o            ReAct      G        77→82
         GPT-4o        Reflexion      C        93→88
         GPT-4o        Reflexion      E        74→81
           Qwen         LLM-flat      G        81→88
           Qwen         MoRE–Kin      C        14→29
           Qwen         MoRE–Kin      G        17→31
           Qwen  MoRE–Reciprocal      C        73→87
           Qwen  MoRE–Reciprocal      G        80→92
           Qwen   MoRE–Universal      C        73→83
           Qwen   MoRE–Universal      E        91→76
```