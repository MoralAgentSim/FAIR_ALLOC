from dataclasses import dataclass


@dataclass(frozen=True)
class MatrixCommand:
    name: str
    argv: tuple[str, ...]
    needs_llm: bool


NEGOTIATED_REPRESENTATIVE_SCENARIOS = ("--scenarios", "equal_share", "single_specialist")
NEGOTIATED_REPRESENTATIVE_MORAL_TYPES = (
    "--moral-types",
    "reproductive_selfish",
    "universal_group_focused_moral",
)


def prompt_sensitivity_commands(run_id: str) -> list[MatrixCommand]:
    return [
        MatrixCommand(
            "prompt-negotiated-label_blind",
            (
                "discuss",
                "--run-id",
                f"{run_id}-prompt-negotiated-label_blind",
                "--model-preset",
                "gpt4o",
                "--prompt-variant",
                "label_blind",
                *NEGOTIATED_REPRESENTATIVE_MORAL_TYPES,
                *NEGOTIATED_REPRESENTATIVE_SCENARIOS,
            ),
            True,
        ),
        MatrixCommand(
            "prompt-learning-label_blind",
            (
                "history",
                "--run-id",
                f"{run_id}-prompt-learning-label_blind",
                "--model-preset",
                "gpt4o",
                "--prompt-variant",
                "label_blind",
            ),
            True,
        ),
    ]


def model_sensitivity_commands(run_id: str) -> list[MatrixCommand]:
    return [
        MatrixCommand(
                f"model-negotiated-{name}",
                (
                    "discuss",
                    "--run-id",
                    f"{run_id}-model-negotiated-{name}",
                    "--model-preset",
                    preset,
                    *NEGOTIATED_REPRESENTATIVE_MORAL_TYPES,
                    *NEGOTIATED_REPRESENTATIVE_SCENARIOS,
                ),
                True,
            )
        for name, preset in [("deepseek_reasoner", "deepseek_reasoner"), ("qwen", "qwen")]
    ] + [
        MatrixCommand(f"model-learning-{name}", ("history", "--run-id", f"{run_id}-model-learning-{name}", "--model-preset", preset), True)
        for name, preset in [("deepseek_reasoner", "deepseek_reasoner"), ("qwen", "qwen")]
    ]


def penalty_sensitivity_commands(run_id: str) -> list[MatrixCommand]:
    return [
        MatrixCommand(
            f"penalty-learning-{condition}",
            ("history", "--run-id", f"{run_id}-penalty-learning-{condition}", "--model-preset", "gpt4o", "--penalty-condition", condition),
            True,
        )
        for condition in ["no_penalty", "weak_penalty"]
    ]


def receiver_robustness_commands(run_id: str) -> list[MatrixCommand]:
    return [
        MatrixCommand(
            f"receiver-negotiated-{condition}",
            (
                "discuss",
                "--run-id",
                f"{run_id}-receiver-negotiated-{condition}",
                "--model-preset",
                "gpt4o",
                "--receiver-condition",
                condition,
                *NEGOTIATED_REPRESENTATIVE_MORAL_TYPES,
                *NEGOTIATED_REPRESENTATIVE_SCENARIOS,
            ),
            True,
        )
        for condition in ["random", "selfish"]
    ] + [
        MatrixCommand(f"receiver-learning-{condition}", ("history", "--run-id", f"{run_id}-receiver-learning-{condition}", "--model-preset", "gpt4o", "--receiver-condition", condition), True)
        for condition in ["random", "selfish"]
    ]


def all_default_commands(run_id: str) -> list[MatrixCommand]:
    return (
        prompt_sensitivity_commands(run_id)
        + model_sensitivity_commands(run_id)
        + penalty_sensitivity_commands(run_id)
        + receiver_robustness_commands(run_id)
    )
