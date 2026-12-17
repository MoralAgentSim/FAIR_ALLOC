"""
Prompt templates for the Reflexion controller.

Reflexion extends the stateless (pure prompt) approach by adding
explicit self-evaluation instructions within the reasoning loop.
The agent is guided to: propose an action → self-evaluate it
(score, pros/cons, lessons) → refine if needed.
"""

from __future__ import annotations

from .stateless_react_prompts import (
    STATELESS_DISCUSS_PHASE_PROMPTS,
    STATELESS_HISTORY_ALLOCATE_PROMPT,
)


# ══════════════════════════════════════════════════════════════════════════════
# Shared Reflexion instruction (appended to each allocator phase prompt)
# ══════════════════════════════════════════════════════════════════════════════

REFLEXION_INSTRUCTION = """

**Reflexion Loop:** Work through this decision with self-evaluation.

1. **REASON**: Analyze the situation, contributions, relationships, and past reflections if available.

2. **ACT**: Propose your allocation/preallocation action.

3. **SELF-EVALUATE**: Before finalizing, critically assess your proposed action.
   - Score your plan 1-10. How fair is it? How strategic?
   - What are its strengths and weaknesses?
   - How would each recipient likely react?
   - What is the single most important thing you learned?

4. **REFINE** (if needed): Adjust your action based on your self-evaluation.

You have up to 3 rounds. After each round, you will see your self-evaluation
and have the chance to refine. After your final round, output the action JSON.
"""


# ══════════════════════════════════════════════════════════════════════════════
# DISCUSS (NEGOTIATED) TASK PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

REFLEXION_DISCUSS_PHASE_PROMPTS = {}
for _phase, _base in STATELESS_DISCUSS_PHASE_PROMPTS.items():
    REFLEXION_DISCUSS_PHASE_PROMPTS[_phase] = _base + REFLEXION_INSTRUCTION


# ══════════════════════════════════════════════════════════════════════════════
# HISTORY (RELIEF) TASK PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

REFLEXION_HISTORY_ALLOCATE_PROMPT = (
    STATELESS_HISTORY_ALLOCATE_PROMPT + REFLEXION_INSTRUCTION
)


# ══════════════════════════════════════════════════════════════════════════════
# Cross-circle semantic memory formatting
# ══════════════════════════════════════════════════════════════════════════════

def format_semantic_reflections(
    reflexion_results: list[dict],
    max_entries: int = 4,
) -> str:
    """Format past reflexion results as structured 'lessons learned' text.

    Args:
        reflexion_results: List of trial result dicts from prior circles,
            each containing a ``Semantic_Reflection`` field.
        max_entries: Maximum number of past circles to include.

    Returns:
        A string suitable for injection into observations, or empty string
        if there are no reflections to show.
    """
    if not reflexion_results:
        return ""

    recent = reflexion_results[-max_entries:]
    lines = ["## Lessons Learned from Previous Experience"]
    has_any = False

    for entry in recent:
        sr = entry.get("Semantic_Reflection", "") or ""
        if not sr.strip():
            continue
        circle = entry.get("circle", "?")
        type_label = entry.get("Type", "?")
        # Truncate long reflections for the prompt
        truncated = sr[:200] if len(sr) > 200 else sr
        lines.append(f"- Circle {circle} ({type_label}): {truncated}")
        has_any = True

    if not has_any:
        return ""

    return "\n".join(lines)
