import random

from .constants import MORAL_TYPES


def receiver_types(condition: str, receiver_ids: list[str], repeat: int | None = None, circle: int | None = None) -> dict[str, str]:
    if condition == "original":
        return {agent_id: "reciprocal_group_focused_moral" for agent_id in receiver_ids}
    if condition == "selfish":
        return {agent_id: "reproductive_selfish" for agent_id in receiver_ids}
    if condition == "random":
        salt = repeat if repeat is not None else circle if circle is not None else 0
        rng = random.Random(salt)
        return {agent_id: rng.choice(MORAL_TYPES) for agent_id in receiver_ids}
    raise ValueError(f"Unsupported receiver condition: {condition}")
