import pandas as pd

from fair_alloc.analysis_utils.rationale_coding import build_rationale_table, code_text_categories


def test_code_text_categories_maps_keywords_to_predefined_rationales():
    categories = code_text_categories(
        "Equal allocation should reflect contribution and need. "
        "Avoid penalty, preserve kin relations, reciprocity, and future cooperation."
    )

    assert categories["equality"] == 1
    assert categories["contribution"] == 1
    assert categories["need"] == 1
    assert categories["kinship"] == 1
    assert categories["reciprocity"] == 1
    assert categories["penalty_avoidance"] == 1
    assert categories["future_cooperation"] == 1


def test_reproductive_word_does_not_trigger_kinship_category():
    categories = code_text_categories("A reproductive selfish agent focuses on self-preservation.")

    assert categories["kinship"] == 0


def test_build_rationale_table_excludes_invalid_reflections_and_groups_by_game_stage_prior():
    discuss_rows = pd.DataFrame(
        [
            {
                "condition": "original_receiver",
                "moral_type": "reproductive_selfish",
                "causal_reasoning": "Equal treatment was expected.",
                "reflection_on_action": "I should consider contribution.",
                "future_inspiration": "Future cooperation matters.",
                "is_valid_for_reflection_analysis": True,
            },
            {
                "condition": "original_receiver",
                "moral_type": "reproductive_selfish",
                "causal_reasoning": "",
                "reflection_on_action": "",
                "future_inspiration": "",
                "is_valid_for_reflection_analysis": False,
            },
        ]
    )
    history_rows = pd.DataFrame(
        [
            {
                "condition": "random_receiver",
                "moral_type": "universal_group_focused_moral",
                "circle": 5,
                "causal_reasoning": "Need and survival are important.",
                "reflection_on_action": "Penalty avoidance is relevant.",
                "future_inspiration": "Trust future cooperation.",
                "is_valid_for_reflection_analysis": True,
            }
        ]
    )

    table = build_rationale_table(discuss_rows, history_rows)

    negotiated = table[table["game"] == "Negotiated"].iloc[0]
    learning = table[table["game"] == "Learning"].iloc[0]
    assert negotiated["stage"] == "Final reflection"
    assert negotiated["prior"] == "Self-focused"
    assert negotiated["n_texts"] == 1
    assert negotiated["equality"] == 1
    assert learning["stage"] == "Late"
    assert learning["prior"] == "Universal"
    assert learning["need"] == 1
