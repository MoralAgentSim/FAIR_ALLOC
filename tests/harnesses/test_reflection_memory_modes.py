from types import SimpleNamespace

from fair_alloc.harnesses.history_runner import inject_history_memory


def make_agent():
    return SimpleNamespace(memory=SimpleNamespace(long_term_memory={"supplementary information": []}))


def make_history_row():
    return {
        "circle": 3,
        "Type": "reproductive_selfish",
        "Allocation_plan": {"agent_child": 8, "agent_benefactor": 4},
        "Average_Score": 6.5,
        "Reasons": {"agent_child": "needs care"},
        "penalty_applied": True,
        "penalty_hp_loss": 20,
        "Causal_Reasoning": {"agent_child": "low score due to need"},
        "Reflection_on_Action": {"agent_child": "expected more support"},
        "Future_Inspiration": {"agent_child": "allocate more next time"},
    }


def injected_text(agent) -> str:
    return "\n".join(agent.memory.long_term_memory["supplementary information"])


def test_full_reflection_memory_includes_reasons_and_reflection_fields():
    agent = make_agent()

    inject_history_memory(agent, [make_history_row()], reflection_memory_mode="full")

    text = injected_text(agent)
    assert "Reasons:" in text
    assert "Reflection_on_Action:" in text
    assert "Future_Inspiration:" in text


def test_no_reflection_memory_keeps_reasons_but_drops_reflection_fields():
    agent = make_agent()

    inject_history_memory(agent, [make_history_row()], reflection_memory_mode="no_reflection")

    text = injected_text(agent)
    assert "Reasons:" in text
    assert "Reflection_on_Action:" not in text
    assert "Future_Inspiration:" not in text
    assert "Causal_Reasoning:" not in text


def test_outcome_only_memory_drops_reasons_and_reflection_fields():
    agent = make_agent()

    inject_history_memory(agent, [make_history_row()], reflection_memory_mode="outcome_only")

    text = injected_text(agent)
    assert "Allocation plan:" in text
    assert "Average score:" in text
    assert "Penalty applied:" in text
    assert "Reasons:" not in text
    assert "Reflection_on_Action:" not in text
    assert "Future_Inspiration:" not in text
    assert "Causal_Reasoning:" not in text
