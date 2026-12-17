import copy
import json
from pathlib import Path
from typing import Any

from .prompt_variants import CONFIG_ROOT


def _template_path(config_dir_name: str, filename: str) -> Path:
    path = CONFIG_ROOT / config_dir_name / "mini_game_templates" / filename
    if not path.exists():
        raise FileNotFoundError(f"Mini-game template not found: {path}")
    return path


def _load_template(config_dir_name: str, filename: str) -> dict[str, Any]:
    with _template_path(config_dir_name, filename).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Mini-game template must be a JSON object: {filename}")
    return data


def format_template_strings(value: Any, **kwargs: str) -> Any:
    if isinstance(value, str):
        return value.format(**kwargs)
    if isinstance(value, list):
        return [format_template_strings(item, **kwargs) for item in value]
    if isinstance(value, dict):
        return {key: format_template_strings(item, **kwargs) for key, item in value.items()}
    return value


def flatten_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            result.extend(flatten_strings(item))
        return result
    if isinstance(value, dict):
        result: list[str] = []
        for item in value.values():
            result.extend(flatten_strings(item))
        return result
    return []


def load_discuss_template(config_dir_name: str) -> dict[str, Any]:
    template = _load_template(config_dir_name, "discuss.json")
    for key in ["allocator_memory", "receiver_memory", "round_prompts"]:
        if key not in template:
            raise ValueError(f"Discuss template missing required key: {key}")
    return copy.deepcopy(template)


def load_history_template(config_dir_name: str, penalty_warning: str = "{penalty_warning}") -> dict[str, Any]:
    template = _load_template(config_dir_name, "history.json")
    for key in ["agent1_memory", "round_prompts"]:
        if key not in template:
            raise ValueError(f"History template missing required key: {key}")
    return format_template_strings(copy.deepcopy(template), penalty_warning=penalty_warning)
