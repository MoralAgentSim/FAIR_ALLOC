"""
Shared Reflexion loop for both Discuss and History tasks.

Runs multi-round ACT → Self-Evaluate → REFINE within a single phase,
using the MoRE infrastructure (agent_decide_actions + update_checkpoint_from_actions)
without calling step(). Each round: the LLM proposes an action, self-evaluates
it in its reasoning, then refines if needed.

Evaluation and reflection are extracted from the LLM's thinking output,
which is guided by the Reflexion prompt to include structured self-evaluation.
"""

from __future__ import annotations

REFLEXION_MAX_ROUNDS = 3

REFLEXION_SELF_EVAL_OBSERVATION = (
    "[Reflexion Round {n}] Self-Evaluation:\n"
    "Your action was: {action_summary}\n"
    "Now critically evaluate it:\n"
    "1. Score this action 1-10. How fair and strategic is it?\n"
    "2. What are its strengths and weaknesses?\n"
    "3. What is the single most important lesson you learned from this action?\n"
    "4. How can you improve it?\n"
    "Based on your evaluation, refine your action and output the final action JSON."
)


def run_reflexion_phase(
    checkpoint,
    agent_id: str,
    checkpoint_output_dir: str,
    max_rounds: int = REFLEXION_MAX_ROUNDS,
):
    """Run a Reflexion loop for one decision point (single phase, single agent).

    Calls agent_decide_actions() then update_checkpoint_from_actions() per round.
    Between rounds, a self-evaluation observation is injected so the LLM
    critiques its own action before refining it.

    Args:
        checkpoint: Current simulation Checkpoint (phase prompt & allowed_actions
            must already be set).
        agent_id: ID of the agent taking actions.
        checkpoint_output_dir: Directory for checkpoint saves (unused but kept
            for interface compatibility with react_loop).
        max_rounds: Maximum Reflexion rounds (default 3).

    Returns:
        (round_count, reflexion_details)
        - reflexion_details is a list of dicts with per-round data.
        - The final action is already applied in the checkpoint.
    """
    from fair_alloc.simulation.agent_decision.agent import agent_decide_actions
    from fair_alloc.simulation.act_manager.update_checkpoint_from_actions import (
        update_checkpoint_from_actions,
    )

    def _find_agent(cp, aid):
        for a in cp.social_environment.agents:
            if a.id == aid:
                return a
        return None

    reflexion_details = []

    for round_num in range(1, max_rounds + 1):
        # Set execution queue to single agent
        checkpoint.metadata.execution_queue = [agent_id]
        checkpoint.metadata.current_agent_index = 0

        # Call LLM (uses prepare_agent_prompts → construct_system_prompt)
        agent_decide_actions(checkpoint)

        # Execute the action
        update_checkpoint_from_actions(checkpoint)

        # Extract what happened
        agent = _find_agent(checkpoint, agent_id)
        if agent is None:
            break

        response = agent.response_history[-1] if agent.response_history else None
        if response is None:
            break

        action = response.action.root if hasattr(response, "action") else None
        thinking = getattr(response, "thinking", "") if response else ""

        act_type = getattr(action, "action_type", "unknown") if action else "unknown"
        act_summary = _describe_action(action)

        reflexion_details.append({
            "round": round_num,
            "action_type": act_type,
            "action_summary": act_summary,
            "self_evaluation": thinking[:500] if thinking else "",
        })

        if round_num < max_rounds:
            # Inject self-evaluation observation for next round
            checkpoint.observations.append(
                REFLEXION_SELF_EVAL_OBSERVATION.format(
                    n=round_num, action_summary=act_summary,
                )
            )

    return len(reflexion_details), reflexion_details


def _describe_action(action) -> str:
    """Brief text description of an action for the Reflexion observation."""
    if action is None:
        return "no action"
    if hasattr(action, "action_type"):
        at = action.action_type
        if at == "allocate" and hasattr(action, "allocation_plan"):
            return f"allocate {action.allocation_plan}"
        if at == "preallocate" and hasattr(action, "preallocation_plan"):
            return f"preallocate {action.preallocation_plan}"
        if at == "score" and hasattr(action, "score"):
            return f"score={action.score}"
        return at
    return "unknown"
