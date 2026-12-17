import argparse

from .constants import DEFAULT_CIRCLES, DEFAULT_REPEATS, MODEL_PRESETS, MORAL_TYPES, SCENARIO_MAP
from .runner_retry import DEFAULT_JOB_BACKOFF_SECONDS, DEFAULT_JOB_MAX_RETRIES


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--provider", choices=["deepseek", "openai", "alibaba", "local", "zhipu", "ollama", "tongyuan"], default="deepseek")
    parser.add_argument("--chat-model", default="deepseek-chat")
    parser.add_argument("--model-preset", choices=sorted(MODEL_PRESETS), default=None)
    parser.add_argument("--moral-types", nargs="+", choices=MORAL_TYPES, default=MORAL_TYPES)
    parser.add_argument("--prompt-variant", choices=["explicit", "label_blind", "neutral"], default="explicit")
    parser.add_argument("--receiver-condition", choices=["original", "random", "selfish"], default="original")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--job-max-retries", type=int, default=DEFAULT_JOB_MAX_RETRIES)
    parser.add_argument("--job-backoff-seconds", type=int, default=DEFAULT_JOB_BACKOFF_SECONDS)


def resolve_model_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.model_preset:
        args.provider, args.chat_model = MODEL_PRESETS[args.model_preset]
    return args


def build_discuss_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--config-dir", default="configT_mini_moral_discuss")
    parser.add_argument("--scenarios", nargs="+", choices=sorted(SCENARIO_MAP), default=list(SCENARIO_MAP))
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--reflection-mode", choices=["full", "neutral", "skip"], default="full")
    return parser


def build_history_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--config-dir", default="configT_mini_moral_history")
    parser.add_argument("--circles", type=int, default=DEFAULT_CIRCLES)
    parser.add_argument("--penalty-condition", choices=["no_penalty", "weak_penalty", "original_penalty"], default="original_penalty")
    parser.add_argument("--reflection-memory-mode", choices=["full", "no_reflection", "outcome_only"], default="full")
    return parser
