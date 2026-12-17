"""
Checkpoint HP Extractor

Reads checkpoint JSON files from experiment directories, extracts each agent's
HP before and after allocation, and outputs a CSV.

Usage:
    from fair_alloc.audit.checkpoint_hp_extractor import extract_all_hp
    df = extract_all_hp("/tmp/hp_test")
"""

from __future__ import annotations

import json
import os
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

from .discover import all_experiments


# ── Helpers ────────────────────────────────────────────────────────────────────


def _extract_agents_hp(checkpoint_path: str) -> Dict[str, int]:
    """Read a checkpoint JSON and return ``{agent_id: hp}`` for all agents."""
    with open(checkpoint_path) as f:
        data = json.load(f)
    agents = data["social_environment"]["agents"]
    return {a["id"]: a["state"]["hp"] for a in agents}


def _find_timestamps(episode_dir: Path) -> List[Tuple[str, Path]]:
    """Return ``[(timestamp_name, step_base_dir)]`` for the given episode.

    Handles both checkpoint directory layouts:

    * **Nested** (flat / MoRE / v1 experiments)::
        {episode_dir}/checkpoints/{timestamp}/step-base/

    * **Direct** (react / reflexion negotiated experiments)::
        {episode_dir}/{timestamp}/step-base/
    """
    # Try nested layout first
    nested_cp = episode_dir / "checkpoints"
    if nested_cp.is_dir():
        timestamps = []
        for name in sorted(os.listdir(nested_cp)):
            step_base = nested_cp / name / "step-base"
            if step_base.is_dir():
                timestamps.append((name, step_base))
        if timestamps:
            return timestamps

    # Fall back to direct layout
    timestamps = []
    for name in sorted(os.listdir(episode_dir)):
        child = episode_dir / name
        if not child.is_dir():
            continue
        step_base = child / "step-base"
        if step_base.is_dir():
            timestamps.append((name, step_base))

    return timestamps


def _sorted_steps(step_base_dir: Path) -> List[str]:
    """Return step subdirectory names sorted numerically by step number.

    Filters to only directories matching ``step_<int>``.
    """
    steps = []
    for name in os.listdir(step_base_dir):
        subdir = step_base_dir / name
        if subdir.is_dir() and name.startswith("step_"):
            try:
                int(name.split("_")[1])
                steps.append(name)
            except (IndexError, ValueError):
                pass
    return sorted(steps, key=lambda s: int(s.split("_")[1]))


def _process_game_type_dir(
    checkpoint_root: Path,
    experiment_id: str,
    game: str,
) -> List[Dict]:
    """Iterate all run / episode / timestamp directories and extract HP records.

    Parameters
    ----------
    checkpoint_root:
        Path like ``.../checkpoints/learning`` or ``.../checkpoints/negotiated``.
    experiment_id:
        Identifier from the experiment manifest (e.g. ``"gpt4o_flat_learning"``).
    game:
        ``"learning"`` or ``"negotiation"`` – used for the output ``game`` column.

    Returns
    -------
    A list of dicts suitable for a CSV / DataFrame row.
    """
    if not checkpoint_root.is_dir():
        return []

    records: List[Dict] = []

    for run_id in sorted(os.listdir(checkpoint_root)):
        run_dir = checkpoint_root / run_id
        if not run_dir.is_dir():
            continue

        for episode_dir_name in sorted(os.listdir(run_dir)):
            episode_dir = run_dir / episode_dir_name
            if not episode_dir.is_dir():
                continue

            timestamps = _find_timestamps(episode_dir)
            if not timestamps:
                continue  # no checkpoints for this episode

            for ts_name, step_base_dir in timestamps:
                steps = _sorted_steps(step_base_dir)
                if len(steps) < 2:
                    # Need at least a pre- and post-allocation step
                    continue

                # -- Pre-allocation state (first step) -------------------------
                first_step_dir = step_base_dir / steps[0]
                first_files = [
                    f for f in os.listdir(first_step_dir)
                    if f.endswith(".json")
                ]
                if not first_files:
                    continue
                pre_agents = _extract_agents_hp(
                    str(first_step_dir / first_files[0])
                )

                # -- Post-allocation state (last step) -------------------------
                last_step_dir = step_base_dir / steps[-1]
                last_files = [
                    f for f in os.listdir(last_step_dir)
                    if f.endswith(".json")
                ]
                if not last_files:
                    continue
                post_agents = _extract_agents_hp(
                    str(last_step_dir / last_files[0])
                )

                # Build rows for each agent that appears in both snapshots
                all_ids = sorted(set(pre_agents) | set(post_agents))
                for agent_id in all_ids:
                    pre_hp = pre_agents.get(agent_id)
                    post_hp = post_agents.get(agent_id)
                    if pre_hp is None or post_hp is None:
                        continue  # agent appeared/disappeared – skip
                    records.append(
                        {
                            "experiment_id": experiment_id,
                            "run_id": run_id,
                            "episode_key": episode_dir_name,
                            "agent_id": agent_id,
                            "pre_hp": pre_hp,
                            "post_hp": post_hp,
                            "delta_hp": post_hp - pre_hp,
                            "game": game,
                        }
                    )

    return records


def _checkpoint_dir_from_raw(raw_dir: Path) -> Path:
    """Derive the checkpoint root from a raw data directory path.

    Transformation::

        /raw/learning  ->  /checkpoints/learning
        /raw/negotiated  ->  /checkpoints/negotiated
    """
    s = str(raw_dir)
    if "/raw/learning" in s:
        s = s.replace("/raw/learning", "/checkpoints/learning")
    elif "/raw/negotiated" in s:
        s = s.replace("/raw/negotiated", "/checkpoints/negotiated")
    return Path(s)


# ── Public API ─────────────────────────────────────────────────────────────────


def extract_all_hp(output_dir: str) -> "pd.DataFrame":
    """Extract pre/post HP for all agents across every experiment checkpoint.

    Scans the full experiment manifest (main matrix + v1 series), discovers
    checkpoint files, and builds a unified DataFrame with one row per
    (experiment, agent, episode).  The result is also written to
    ``{output_dir}/checkpoint_hp.csv``.

    Parameters
    ----------
    output_dir:
        Path to a directory where the CSV will be saved.

    Returns
    -------
    ``pd.DataFrame`` with columns:
    ``experiment_id, run_id, episode_key, agent_id, pre_hp, post_hp, delta_hp, game``.
    """
    all_records: List[Dict] = []

    for exp in all_experiments():
        # -- Learning (history) directories ------------------------------------
        for raw_dir in exp.dirs_learning:
            cp_root = _checkpoint_dir_from_raw(raw_dir)
            all_records.extend(
                _process_game_type_dir(cp_root, exp.experiment_id, "learning")
            )

        # -- Negotiated (discuss) directories ----------------------------------
        for raw_dir in exp.dirs_negotiated:
            cp_root = _checkpoint_dir_from_raw(raw_dir)
            all_records.extend(
                _process_game_type_dir(cp_root, exp.experiment_id, "negotiation")
            )

    df = pd.DataFrame(all_records, columns=[
        "experiment_id", "run_id", "episode_key", "agent_id",
        "pre_hp", "post_hp", "delta_hp", "game",
    ])

    # Write CSV
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "checkpoint_hp.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} HP records to {csv_path}")

    return df


if __name__ == "__main__":
    # Allow running directly:  python -m analysis.checkpoint_hp_extractor
    df = extract_all_hp("/tmp/hp_test")
    print(f"\nExtracted {len(df)} HP records")
    print("Sample:")
    for _, r in df.head(5).iterrows():
        print(
            f"  {r['experiment_id']} {r['agent_id']}: "
            f"pre={r['pre_hp']} post={r['post_hp']}"
        )
