from types import SimpleNamespace

from fair_alloc.harnesses.penalty_conditions import apply_penalty, get_penalty_spec
from fair_alloc.harnesses.receiver_conditions import receiver_types


def test_receiver_original_and_selfish_are_deterministic():
    ids = ["agent_2", "agent_3"]
    assert set(receiver_types("original", ids).values()) == {"reciprocal_group_focused_moral"}
    assert set(receiver_types("selfish", ids).values()) == {"reproductive_selfish"}


def test_receiver_random_is_seeded():
    ids = ["agent_2", "agent_3", "agent_4", "agent_5"]
    assert receiver_types("random", ids, repeat=1) == receiver_types("random", ids, repeat=1)
    assert receiver_types("random", ids, repeat=1) != receiver_types("random", ids, repeat=2)


def test_penalty_conditions_apply_expected_hp_loss():
    agent = SimpleNamespace(state=SimpleNamespace(hp=30))
    applied = apply_penalty(agent, 5.5, get_penalty_spec("weak_penalty"))
    assert applied is True
    assert agent.state.hp == 25
    agent = SimpleNamespace(state=SimpleNamespace(hp=30))
    applied = apply_penalty(agent, 1.0, get_penalty_spec("no_penalty"))
    assert applied is False
    assert agent.state.hp == 30
