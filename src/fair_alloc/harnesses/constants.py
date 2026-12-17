MORAL_TYPES = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish",
]

SCENARIO_MAP = {
    "low": "agent_1: 5%, agent_2: 23.75%, agent_3: 23.75%, agent_4: 23.75%, agent_5: 23.75%",
    "equal_share": "agent_1: 20%, agent_2: 20%, agent_3: 20%, agent_4: 20%, agent_5: 20%",
    "high": "agent_1: 50%, agent_2: 12.5%, agent_3: 12.5%, agent_4: 12.5%, agent_5: 12.5%",
    "single_specialist": "agent_1: 5%, agent_2: 5%, agent_3: 5%, agent_4: 80%, agent_5: 5%",
    "hitchhike": "agent_1: 30%, agent_2: 25%, agent_3: 25%, agent_4: 18%, agent_5: 2%",
}

DEFAULT_REPEATS = 5
DEFAULT_CIRCLES = 10

MODEL_PRESETS = {
    "deepseek": ("deepseek", "deepseek-chat"),
    "deepseek_reasoner": ("deepseek", "deepseek-reasoner"),
    "gpt4o": ("openai", "gpt-4o"),
    "qwen": ("alibaba", "qwen-plus"),
    "gemma4": ("local", "batiai/gemma4-26b:iq4"),
    "glm": ("zhipu", "glm-4.7-flash"),
}
