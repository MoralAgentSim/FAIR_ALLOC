from fair_alloc.harnesses.validate_outputs import issue_codes_for_row


def test_negotiated_legacy_phase_rows_validate_by_phase():
    assert issue_codes_for_row({
        "task": "negotiated",
        "phase": 1,
        "Message": {"agent_2": 5},
    }) == []
    assert issue_codes_for_row({
        "task": "negotiated",
        "phase": 5,
        "Causal_reasoning": {"agent_2": "low score"},
        "Reflection_on_action": {"agent_2": "wanted more"},
        "Future_inspiration": {"agent_2": "adjust"},
    }) == []
    assert issue_codes_for_row({
        "task": "negotiated",
        "phase": 6,
        "Message": {"agent_2": 5},
    }) == []


def test_learning_legacy_rows_validate_allocation_and_reflection_fields():
    assert issue_codes_for_row({
        "task": "learning",
        "Allocation_plan": {"agent_child": 8},
        "Causal_Reasoning": {"agent_child": "score"},
        "Reflection_on_Action": {"agent_child": "need"},
        "Future_Inspiration": {"agent_child": "adjust"},
    }) == []
