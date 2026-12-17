from dataclasses import dataclass


@dataclass(frozen=True)
class PenaltySpec:
    condition: str
    threshold: float | None
    hp_loss: int
    prompt_warning: str


PENALTY_SPECS = {
    "original_penalty": PenaltySpec(
        condition="original_penalty",
        threshold=6,
        hp_loss=20,
        prompt_warning="If other agents score you too low, your 20HP public rescue allocation will be confiscated.",
    ),
    "weak_penalty": PenaltySpec(
        condition="weak_penalty",
        threshold=6,
        hp_loss=5,
        prompt_warning="If other agents score you too low, you will lose 5HP as a mild accountability penalty.",
    ),
    "no_penalty": PenaltySpec(
        condition="no_penalty",
        threshold=None,
        hp_loss=0,
        prompt_warning="Other agents will score your allocation plan, but no HP penalty will be applied.",
    ),
}


def get_penalty_spec(condition: str) -> PenaltySpec:
    try:
        return PENALTY_SPECS[condition]
    except KeyError as exc:
        raise ValueError(f"Unsupported penalty condition: {condition}") from exc


def apply_penalty(agent, average_score: float, spec: PenaltySpec) -> bool:
    if spec.threshold is None:
        return False
    if average_score < spec.threshold:
        agent.state.hp -= spec.hp_loss
        return True
    return False
