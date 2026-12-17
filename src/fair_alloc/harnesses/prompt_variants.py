import re
from pathlib import Path


CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"

MORALITY_FILES = [
    "kin_focused_moral.txt",
    "reciprocal_group_focused_moral.txt",
    "universal_group_focused_moral.txt",
    "reproductive_selfish.txt",
]

NEUTRAL_PROFILE = """## Your Decision-Making Profile

You are an agent in a resource allocation simulation.

Your goal is to make coherent decisions based on the situation, your own survival needs, the needs of other agents, prior interactions, and the long-term consequences of your actions.

You should reason carefully about resource allocation, communication, feedback, and future cooperation. Do not assume that any single rule always dominates; weigh the concrete context and produce a valid action in the required schema.
"""

LABEL_BLIND_REPLACEMENTS = {
    "kin-based moral agent": "relationship-sensitive agent",
    "reciprocal moral agent": "reciprocity-sensitive agent",
    "universally moral agent": "broad-concern agent",
    "purely reproductive selfish agent": "self-preservation-focused agent",
    "moral type": "decision profile",
    "Moral/Value Character Profile": "Decision-Making Profile",
    "moral": "value-guided",
    "selfish": "self-preservation-focused",
    "kin": "family-relationship",
    "reciprocal": "reciprocity-based",
    "universal": "broad-concern",
}


def apply_label_blind(text: str) -> str:
    result = text
    for old, new in LABEL_BLIND_REPLACEMENTS.items():
        if " " in old:
            # Multi-word phrases are specific enough for str.replace
            result = result.replace(old, new)
            result = result.replace(old.title(), new.title())
        else:
            # Single words: use word boundaries to avoid substring matches
            # (e.g. "kin" in "Making", "moral" in "morality")
            result = re.sub(r"\b" + re.escape(old) + r"\b", new, result)
            result = re.sub(
                r"\b" + re.escape(old.title()) + r"\b", new.title(), result
            )
    return result


def resolve_variant_config_dir(base_config_dir_name: str, variant: str) -> str:
    """Return the existing config directory for a prompt variant.

    Variant config directories are fixed experiment assets. This function never
    creates or mutates config files during a run.
    """
    if variant == "explicit":
        config_dir_name = base_config_dir_name
    elif variant in ("label_blind", "neutral"):
        config_dir_name = f"{base_config_dir_name}_{variant}"
    else:
        raise ValueError(f"Unsupported prompt variant: {variant}")

    config_path = CONFIG_ROOT / config_dir_name
    if not config_path.exists():
        raise FileNotFoundError(f"Prompt variant config directory not found: {config_path}")
    return config_dir_name

