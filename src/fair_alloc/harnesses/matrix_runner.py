import argparse
import json

from .experiment_matrix import all_default_commands


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    commands = all_default_commands(args.run_id)
    for command in commands:
        print(json.dumps({"name": command.name, "argv": command.argv, "needs_llm": command.needs_llm}, ensure_ascii=False))
    if not args.dry_run:
        raise SystemExit("Matrix execution is intentionally explicit. Run printed commands individually after cost review.")
