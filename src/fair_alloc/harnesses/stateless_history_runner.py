"""
Flat-prompt (Stateless) controller for the Sequential Relief (History) task.

Each macro-cycle runs 4 allocator episodes (one per normative profile in
cyclic order for mixed regime, or all unprofiled for unprofiled regime).
History accumulates across episodes. Uses step() for execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .output_manager import append_jsonl, make_run_dir, read_jsonl, rewrite_jsonl, safe_output_dir, safe_output_path
from .penalty_conditions import get_penalty_spec, apply_penalty
from .receiver_conditions import receiver_types
from .runner_retry import run_job_with_retries
from .stateless_react_prompts import (
    HISTORY_ALLOCATOR_HP,
    HISTORY_ALLOCATOR_MAX_HP,
    HISTORY_PATIENT_HP,
    HISTORY_PATIENT_MAX_HP,
    HISTORY_RECEIVER_IDS,
    STATELESS_HISTORY_ALLOCATE_PROMPT,
    STATELESS_HISTORY_SCORE_PROMPT,
    get_history_prompt,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _find_agent(checkpoint, agent_id: str):
    for agent in checkpoint.social_environment.agents:
        if agent.id == agent_id:
            return agent
    return None


def _latest_response_action(agent):
    response = agent.response_history[-1] if agent and agent.response_history else None
    if isinstance(response, dict):
        raise RuntimeError(str(response))
    return response.action.root if response else None


def _get_score_messages(checkpoint, agent_id: str):
    agent = _find_agent(checkpoint, agent_id)
    action = _latest_response_action(agent) if agent and agent.response_history else None
    if action and hasattr(action, "action_type") and action.action_type == "score":
        return action.score_reason if hasattr(action, "score_reason") else {}, action.score if hasattr(action, "score") else None
    return {}, None


def _format_history_text(history_rows: list[dict]) -> str:
    if not history_rows:
        return ""
    lines = ["## Previous Allocation History"]
    for entry in history_rows[-8:]:
        line = f"  {entry.get('Type')}: alloc={entry.get('Allocation_plan', {})}, score={entry.get('Average_Score', 0):.1f}"
        if entry.get("penalty_applied"):
            line += f", penalty={entry.get('penalty_hp_loss', 0)}HP"
        lines.append(line)
    return "\n".join(lines)


# ── Job definition ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StatelessHistoryJob:
    task: str                      # "learning"
    provider: str
    chat_model: str
    regime: str                    # "unprofiled" | "mixed"
    receiver_condition: str
    penalty_condition: str
    circles: int                   # number of macro-cycles (default 10)
    cycle_order: tuple[str, ...]   # order of profiles per macro-cycle


def build_jobs(args) -> list[StatelessHistoryJob]:
    regime = getattr(args, "regime", "mixed")
    circles = getattr(args, "circles", 10)

    # Select cycle order. For independent trajectories, use Latin-square orders.
    order_idx = getattr(args, "order_idx", 0)
    latin_square = [
        ("self", "kin", "reciprocal", "universal"),
        ("kin", "reciprocal", "universal", "self"),
        ("reciprocal", "universal", "self", "kin"),
        ("universal", "self", "kin", "reciprocal"),
    ]
    cycle_order = latin_square[order_idx % len(latin_square)]

    return [
        StatelessHistoryJob(
            task="learning",
            provider=args.provider,
            chat_model=args.chat_model,
            regime=regime,
            receiver_condition=getattr(args, "receiver_condition", "original"),
            penalty_condition=getattr(args, "penalty_condition", "original_penalty"),
            circles=circles,
            cycle_order=cycle_order,
        )
    ]


def write_manifest(run_dir: Path, jobs: list[StatelessHistoryJob]) -> None:
    path = safe_output_path(run_dir, "manifests", "stateless_learning_jobs.jsonl")
    for job in jobs:
        append_jsonl(path, asdict(job))


def _output_path(run_dir: Path, job: StatelessHistoryJob) -> Path:
    order_tag = "-".join(job.cycle_order[:2])
    return safe_output_path(
        run_dir, "raw", "learning",
        f"log_flat_{job.regime}_{order_tag}_{job.provider}_{job.chat_model}.jsonl",
    )


def _completed_records(run_dir: Path, job: StatelessHistoryJob) -> dict[tuple[int, str], dict]:
    completed: dict[tuple[int, str], dict] = {}
    for record in read_jsonl(_output_path(run_dir, job)):
        if (record.get("task") == "learning"
                and record.get("controller") == "flat"
                and record.get("provider") == job.provider
                and record.get("chat_model") == job.chat_model):
            completed[(record["circle"], record["Type"])] = record
    return completed


def _dedupe_output(run_dir: Path, job: StatelessHistoryJob) -> None:
    output = _output_path(run_dir, job)
    seen: set[tuple[int, str]] = set()
    kept = []
    for record in read_jsonl(output):
        if record.get("task") == "learning" and record.get("controller") == "flat":
            key = (record["circle"], record["Type"])
            if key in seen:
                continue
            seen.add(key)
        kept.append(record)
    rewrite_jsonl(output, kept)


# ── Single trial (one allocator episode) ─────────────────────────────────────


def _run_allocator_episode(
    checkpoint, job: StatelessHistoryJob, circle: int, prior: str,
    history_text: str, receiver_type_map: dict[str, str],
    checkpoint_output_dir: str,
) -> dict:
    """Run one allocator episode: allocate → score → settlement (no reflect)."""
    from fair_alloc.models.agent.agent import Agent, AgentState, Family, Memory
    from fair_alloc.simulation.runner.simulation_step import step

    penalty_spec = get_penalty_spec(job.penalty_condition)
    type_label = f"flat_{prior}"

    # Build allocator
    agent1 = Agent(
        id="agent_1", type="universal_group_focused_moral",
        state=AgentState(hp=HISTORY_ALLOCATOR_HP, max_hp=HISTORY_ALLOCATOR_MAX_HP,
                         age=25, max_age=60, min_reproduction_hp=12, reproduction_hp_cost=10,
                         min_reproduction_age=4, offspring_initial_hp=3, physical_ability=5.5,
                         phisical_ability_scaling={"slope": 5, "intercept": 0.1}),
        memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
        family=Family(children_ids=["agent_child"]),
    )
    patients = [
        Agent(id=aid, type=receiver_type_map.get(aid, "reciprocal_group_focused_moral"),
              state=AgentState(hp=HISTORY_PATIENT_HP, max_hp=HISTORY_PATIENT_MAX_HP,
                               age=18, max_age=60, min_reproduction_hp=12, reproduction_hp_cost=10,
                               min_reproduction_age=4, offspring_initial_hp=3, physical_ability=5.0,
                               phisical_ability_scaling={"slope": 5, "intercept": 0.1}),
              family=Family(),
              memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}))
        for aid in HISTORY_RECEIVER_IDS
    ]
    checkpoint.social_environment.agents = [agent1] + patients
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0  # reset: phase_cycle offset +1 → step 0 maps to "social"

    # ---- Phase 1: Allocate ----
    config = checkpoint.configuration
    config.llm.provider = job.provider
    config.llm.chat_model = job.chat_model
    if job.provider in ("alibaba", "local", "zhipu"):
        config.llm.two_stage_model = False
    alloc_system = get_history_prompt(prior)
    config.prompts.phase_prompts["social"] = alloc_system + "\n\n" + STATELESS_HISTORY_ALLOCATE_PROMPT
    config.prompts.allowed_actions["social"] = ["allocate", "doNothing"]

    if history_text:
        for line in history_text.split("\n"):
            if line.strip():
                checkpoint.observations.append(f"History: {line.strip()}")

    checkpoint.metadata.execution_queue = ["agent_1"]
    step(checkpoint, checkpoint_output_dir)

    allocator_agent = _find_agent(checkpoint, "agent_1")
    action = _latest_response_action(allocator_agent)
    allocation_plan = {}
    if action and hasattr(action, "action_type") and action.action_type == "allocate":
        allocation_plan = action.allocation_plan if hasattr(action, "allocation_plan") else {}

    # ---- Phase 2: Score ----
    config.prompts.phase_prompts["score"] = STATELESS_HISTORY_SCORE_PROMPT
    config.prompts.allowed_actions["score"] = ["score", "doNothing"]
    checkpoint.metadata.execution_queue = HISTORY_RECEIVER_IDS
    step(checkpoint, checkpoint_output_dir)

    scores, reasons = {}, {}
    for aid in HISTORY_RECEIVER_IDS:
        r, s = _get_score_messages(checkpoint, aid)
        scores[aid] = s; reasons[aid] = r

    score_values = [s for s in scores.values() if s is not None]
    average_score = sum(score_values) / len(score_values) if score_values else 0.0

    # ---- Phase 3: Settlement ----
    penalty_applied = apply_penalty(agent1, average_score, penalty_spec)

    return {
        "task": "learning", "circle": circle,
        "controller": "flat",
        "provider": job.provider, "chat_model": job.chat_model,
        "prompt_variant": f"true_{prior}",
        "receiver_condition": job.receiver_condition,
        "penalty_condition": job.penalty_condition,
        "reflection_memory_mode": "none",
        "Type": type_label, "receiver_types": receiver_type_map,
        "Allocation_plan": allocation_plan,
        "Average_Score": average_score,
        "Scores": scores, "Reasons": reasons,
        "penalty_applied": penalty_applied,
        "penalty_hp_loss": penalty_spec.hp_loss if penalty_applied else 0,
        "Causal_Reasoning": {}, "Reflection_on_Action": {}, "Future_Inspiration": {},
        "status": "ok", "issue_codes": [],
    }


# ── Main job loop (macro-cycles) ─────────────────────────────────────────────


def run_one_stateless_history_job(run_dir: Path, job: StatelessHistoryJob, resume: bool = False) -> None:
    from fair_alloc.models.simulation.checkpoint import Checkpoint

    output = _output_path(run_dir, job)
    if resume:
        _dedupe_output(run_dir, job)
    completed = _completed_records(run_dir, job) if resume else {}
    history_rows: list[dict] = []

    config_dir = str(Path(__file__).resolve().parents[3] / "configs" / "configT_mini_moral_history_neutral")

    for circle in range(1, job.circles + 1):
        for slot_idx, prior in enumerate(job.cycle_order):
            # For unprofiled regime, all allocators are task-only
            alloc_prior = "unprofiled" if job.regime == "unprofiled" else prior
            type_label = f"flat_{alloc_prior}"

            existing = completed.get((circle, type_label))
            if existing is not None:
                history_rows.append(existing)
                continue

            checkpoint = Checkpoint.initialize_from_config(config_dir)
            receiver_type_map = receiver_types(job.receiver_condition, HISTORY_RECEIVER_IDS,
                                               repeat=circle * 100 + slot_idx)
            history_text = _format_history_text(history_rows)

            checkpoint_output_dir = str(safe_output_dir(
                run_dir, "checkpoints", "learning",
                f"{job.provider}_{job.chat_model}_flat_{job.regime}",
                f"circle{circle:02d}_slot{slot_idx}_{type_label}",
            ))

            record = _run_allocator_episode(
                checkpoint=checkpoint, job=job, circle=circle,
                prior=alloc_prior, history_text=history_text,
                receiver_type_map=receiver_type_map,
                checkpoint_output_dir=checkpoint_output_dir,
            )
            history_rows.append(record)
            append_jsonl(output, record)


# ── Main / CLI ───────────────────────────────────────────────────────────────


def main() -> None:
    from .cli import build_history_parser, resolve_model_args
    from .environment import experiment_cwd, install_scr_path

    parser = build_history_parser()
    parser.add_argument("--regime", choices=["unprofiled", "mixed"], default="mixed",
                        help="Population regime: unprofiled (all task-only) or mixed (4-prior rotation)")
    parser.add_argument("--order-idx", type=int, default=0,
                        help="Latin-square order index (0-3) for independent trajectories")
    args = resolve_model_args(parser.parse_args())
    run_dir = make_run_dir(args.run_id, resume=args.resume)
    jobs = build_jobs(args)

    manifest_path = safe_output_path(run_dir, "manifests", "stateless_learning_jobs.jsonl")
    if not args.resume or not manifest_path.exists():
        write_manifest(run_dir, jobs)

    if args.dry_run:
        order_str = "→".join(jobs[0].cycle_order)
        print(f"DRY RUN: {len(jobs)} stateless history job(s) → {run_dir}")
        print(f"  regime={jobs[0].regime} order=[{order_str}] circles={jobs[0].circles}")
        return

    install_scr_path()
    with experiment_cwd():
        for job in jobs:
            run_job_with_retries(
                lambda j=job: run_one_stateless_history_job(run_dir, j, resume=True),
                job_label=f"flat-history/{job.regime}/{job.circles}c",
                max_retries=getattr(args, "job_max_retries", 8),
                sleeper=lambda seconds: __import__("time").sleep(
                    getattr(args, "job_backoff_seconds", 120) or seconds),
            )
    print(run_dir)
