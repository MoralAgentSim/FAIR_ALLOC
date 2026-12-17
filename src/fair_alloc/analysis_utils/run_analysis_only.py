from __future__ import annotations

import argparse
from pathlib import Path

from fair_alloc.analysis_utils import io_utils
from fair_alloc.analysis_utils.analyze_existing import write_analysis_outputs
from fair_alloc.analysis_utils.human_eval_report import write_human_outputs
from fair_alloc.analysis_utils.rebuttal_tables import write_rebuttal_table_outputs
from fair_alloc.analysis_utils.validate_data import write_validation_outputs


OUTPUT_ROOT = io_utils.OUTPUT_ROOT


def run_all(run_id: str | None = None) -> Path:
    run_dir = io_utils.make_run_output_dir(run_id)
    write_validation_outputs(run_dir)
    write_analysis_outputs(run_dir)
    write_human_outputs(run_dir)
    write_rebuttal_table_outputs(run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = run_all(args.run_id)
    print(run_dir)


if __name__ == "__main__":
    main()
