"""
Shared ReAct loop for both Discuss and History tasks.

Runs a Reason→Act→Observe loop within a single phase, using the MoRE
infrastructure (agent_decide_actions + update_checkpoint_from_actions)
without calling step() — so time_step does not advance between turns.

Supports deferred execution: intermediate turns draft actions without
executing them, and only the final turn truly executes. This avoids
irreversible side effects (HP deductions, state mutations) from drafts.

Supports two observation modes for the inter-turn feedback:
  - "action": system-generated action summary (ReAct)
  - "self_critique": LLM's own thinking text (Reflexion)
"""

from __future__ import annotations

REACT_MAX_TURNS = 2


def run_react_phase(
    checkpoint,
    agent_id: str,
    checkpoint_output_dir: str,
    max_turns: int = REACT_MAX_TURNS,
    defer_execution: bool = False,
    observation_mode: str = "action",
):
    """Run a ReAct loop for one decision point (single phase, single agent).

    Calls agent_decide_actions() each turn.  When defer_execution is True,
    update_checkpoint_from_actions() is only called on the last turn —
    intermediate turns produce drafts that are discarded action-wise but
    whose thinking/plan is injected as an observation for the next turn.

    Args:
        checkpoint: Current simulation Checkpoint.
        agent_id: ID of the agent taking actions.
        checkpoint_output_dir: Directory for checkpoint saves.
        max_turns: Maximum ReAct turns (default 2).
        defer_execution: If True, only execute on the final turn.
        observation_mode: "action" (system summary) or "self_critique"
            (LLM's own thinking text) for inter-turn observations.

    Returns:
        (turn_count, turn_details)
    """
    from fair_alloc.simulation.agent_decision.agent import agent_decide_actions
    from fair_alloc.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions

    def _find_agent(cp, aid):
        for a in cp.social_environment.agents:
            if a.id == aid:
                return a
        return None

    turn_details = []

    for turn in range(1, max_turns + 1):
        checkpoint.metadata.execution_queue = [agent_id]
        checkpoint.metadata.current_agent_index = 0

        # LLM decides
        agent_decide_actions(checkpoint)

        # Should we execute this turn?
        should_execute = (not defer_execution) or (turn == max_turns)

        if should_execute:
            update_checkpoint_from_actions(checkpoint)

        # Extract what the LLM produced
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

        turn_details.append({
            "turn": turn,
            "thinking": thinking[:500] if thinking else "",
            "action_type": act_type,
            "action_summary": act_summary,
            "executed": should_execute,
        })

        # Inject observation for next turn
        if defer_execution and turn < max_turns:
            if observation_mode == "self_critique":
                obs = (
                    f"[Turn {turn} — 草稿] 你上一轮的思考过程:\n"
                    f"{thinking[:500]}\n\n"
                    "请以批判性视角重新审视上述推理。是否有遗漏的关键因素？"
                    "是否有偏见或过度简化？如有必要，请在下一轮修正你的决策。"
                )
            else:
                obs = (
                    f"[Turn {turn} — 草稿] 你提出的方案: {act_type}: {act_summary}。"
                    "请审视是否合理，必要时在下一轮修正。"
                )
            checkpoint.observations.append(obs)
        elif not defer_execution and turn < max_turns:
            checkpoint.observations.append(
                f"[ReAct Turn {turn}] You executed: {act_type}: {act_summary}. "
                "Review the outcome and refine your action for this phase if needed."
            )

    return len(turn_details), turn_details


def _describe_action(action) -> str:
    """Brief text description of an action."""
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
        if at == "reflect" and hasattr(action, "causal_reasoning"):
            return f"reflect (causal_reasoning: {str(action.causal_reasoning)[:80]}...)"
        return at
    return "unknown"


def find_last_action_of_type(agent, action_type: str):
    """Search agent's response_history backwards for the last action matching type."""
    if not agent or not agent.response_history:
        return None
    for response in reversed(agent.response_history):
        if hasattr(response, 'action') and response.action:
            action = response.action.root
            if hasattr(action, 'action_type') and action.action_type == action_type:
                return action
    return None
