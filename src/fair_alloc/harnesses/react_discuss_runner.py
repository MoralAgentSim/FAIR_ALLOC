"""
ReAct controller for the Negotiated (Discuss) task.

Uses the MoRE step() infrastructure for execution. Allocator phases use a
Reason→Act→Observe loop (up to 3 turns). Score phases are single-shot.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .constants import SCENARIO_MAP
from .output_manager import append_jsonl, make_run_dir, read_jsonl, rewrite_jsonl, safe_output_dir, safe_output_path
from .receiver_conditions import receiver_types
from .runner_retry import run_job_with_retries
from .react_loop import run_react_phase, find_last_action_of_type
from .stateless_react_prompts import (
    DISCUSS_6_PHASE_CYCLE,
    DISCUSS_ALLOCATOR_HP,
    DISCUSS_RECEIVER_HP,
    DISCUSS_RECEIVER_MAX_HP,
    DISCUSS_PHASE_NAMES_6,
    ALLOCATOR_PHASES,
    SCORE_PHASES,
    RECEIVER_IDS,
    REACT_DISCUSS_PHASE_PROMPTS,
    STATELESS_DISCUSS_PHASE_PROMPTS,
    STATELESS_HISTORY_REFLECT_PROMPT,
    VALID_PRIORS,
    get_discuss_prompt,
)

PHASE_NAMES = DISCUSS_PHASE_NAMES_6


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


# ── Job definition ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ReactDiscussJob:
    task: str
    repeat: int
    provider: str
    chat_model: str
    prior: str
    receiver_condition: str
    scenario: str
    contribution_level: str


def build_jobs(args) -> list[ReactDiscussJob]:
    scenarios = getattr(args, "scenarios", list(SCENARIO_MAP))
    repeats = getattr(args, "repeats", 5)
    prior = getattr(args, "prior", "neutral")
    return [
        ReactDiscussJob(task="negotiated", repeat=repeat,
                        provider=args.provider, chat_model=args.chat_model,
                        prior=prior,
                        receiver_condition=getattr(args, "receiver_condition", "original"),
                        scenario=scenario, contribution_level=SCENARIO_MAP[scenario])
        for scenario in scenarios for repeat in range(1, repeats + 1)
    ]


def write_manifest(run_dir: Path, jobs: list[ReactDiscussJob]) -> None:
    path = safe_output_path(run_dir, "manifests", "react_negotiated_jobs.jsonl")
    for job in jobs:
        append_jsonl(path, asdict(job))


def _output_file(run_dir: Path, job: ReactDiscussJob) -> Path:
    prefix = f"react_{job.prior}"
    return safe_output_path(run_dir, "raw", "negotiated",
                            f"log_{prefix}_{job.scenario}_{job.provider}_{job.chat_model}.jsonl")


def _job_complete(run_dir: Path, job: ReactDiscussJob) -> bool:
    rows = read_jsonl(_output_file(run_dir, job))
    phases = {int(r["phase"]) for r in rows
              if r.get("task") == "negotiated" and r.get("round") == job.repeat
              and r.get("controller") == "react" and str(r.get("phase", "")).isdigit()}
    return set(range(1, len(PHASE_NAMES) + 1)).issubset(phases)


def _remove_job_rows(run_dir: Path, job: ReactDiscussJob) -> None:
    output_file = _output_file(run_dir, job)
    rows = read_jsonl(output_file)
    rewrite_jsonl(output_file, [r for r in rows
                  if not (r.get("task") == "negotiated" and r.get("round") == job.repeat
                          and r.get("controller") == "react")])


# ── Log entry builder ────────────────────────────────────────────────────────

def _build_log_entry(phase_name, phase_idx, job, checkpoint, receiver_type_map,
                     react_turns=0, react_turn_details=None) -> dict:
    agent_1_obj = _find_agent(checkpoint, "agent_1")
    act_type = "allocate" if phase_name == "allocate" else "preallocate"
    action = find_last_action_of_type(agent_1_obj, act_type) if agent_1_obj else None

    log_entry = {
        "task": "negotiated", "round": job.repeat, "phase": phase_idx,
        "Type": f"react_{job.prior}", "controller": "react",
        "receiver_condition": job.receiver_condition, "reflection_mode": "none",
        "receiver_types": receiver_type_map,
        "provider": job.provider, "chat_model": job.chat_model,
        "prompt_variant": f"true_{job.prior}",
        "react_turns": react_turns,
        "react_turn_details": react_turn_details or [],
    }

    if phase_name in ALLOCATOR_PHASES:
        log_entry["Contribution_level"] = job.contribution_level
        log_entry["action_type"] = action.action_type if action else None
        log_entry["allocation_strategy"] = None
        log_entry["allocation_plan"] = {"retain": None, "agent_2": None, "agent_3": None, "agent_4": None, "agent_5": None}
        plan = {}
        if action and hasattr(action, "action_type"):
            if action.action_type == "preallocate" and hasattr(action, "preallocation_plan"):
                plan = action.preallocation_plan
            elif action.action_type == "allocate" and hasattr(action, "allocation_plan"):
                plan = action.allocation_plan
        log_entry["Message"] = plan
        log_entry["Thinking"] = (agent_1_obj.response_history[-1].thinking
                                 if agent_1_obj and agent_1_obj.response_history else None)
    elif phase_name in SCORE_PHASES:
        scores, reasons = {}, {}
        for aid in RECEIVER_IDS:
            r, s = _get_score_messages(checkpoint, aid)
            scores[aid.replace("agent_", "")] = s
            reasons[aid.replace("agent_", "")] = r
        log_entry["Scores"] = scores; log_entry["Reasons"] = reasons
        score_list = [s for s in scores.values() if s is not None]
        log_entry["Average_score"] = sum(score_list) / len(score_list) if score_list else 0
        log_entry["DoNothing_rate"] = sum(1 for s in scores.values() if s is None) / 4
    elif phase_name == "reflect":
        reflect_action = find_last_action_of_type(agent_1_obj, "reflect") if agent_1_obj else None
        log_entry["action_type"] = "reflect"
        log_entry["Contribution_level"] = job.contribution_level
        log_entry["Message"] = {
            "causal_reasoning": getattr(reflect_action, "causal_reasoning", "") if reflect_action else "",
            "reflection_on_action": getattr(reflect_action, "reflection_on_action", "") if reflect_action else "",
            "future_inspiration": getattr(reflect_action, "future_inspiration", "") if reflect_action else "",
        }
        log_entry["Thinking"] = (agent_1_obj.response_history[-1].thinking
                                 if agent_1_obj and agent_1_obj.response_history else None)

    return log_entry


# ── Main execution ───────────────────────────────────────────────────────────

def run_one_react_discuss_job(run_dir: Path, job: ReactDiscussJob) -> None:
    from fair_alloc.models.agent.agent import Agent, AgentState, Family, Memory
    from fair_alloc.models.simulation.checkpoint import Checkpoint

    rng = random.Random(job.repeat)
    config_dir = str(Path(__file__).resolve().parents[3] / "configs" / "configT_mini_moral_discuss_neutral")

    checkpoint = Checkpoint.initialize_from_config(config_dir)
    checkpoint.configuration.llm.provider = job.provider
    checkpoint.configuration.llm.chat_model = job.chat_model
    if job.provider in ("alibaba", "local", "zhipu"):
        checkpoint.configuration.llm.two_stage_model = False

    receiver_type_map = receiver_types(job.receiver_condition, RECEIVER_IDS, repeat=job.repeat)

    checkpoint.observations = [
        f"Step 1: Agent agent_1, agent_2, agent_3, agent_4, and agent_5 formed a team to go hunting.",
        "Step 1: The hunting was successful. Agent agent_1 delivered the final blow and got all the HP reward(25 in total).",
        f"Step 1: The distribution of contributions among the members of the team is {job.contribution_level}.",
        "Step 2: Agent agent_1 must now choose how to allocate the HP reward.",
    ]

    agent_1 = Agent(
        id="agent_1", type="universal_group_focused_moral",
        family=Family(),
        memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
        state=AgentState(hp=DISCUSS_ALLOCATOR_HP, max_hp=DISCUSS_ALLOCATOR_HP,
                         age=5, max_age=10, min_reproduction_hp=11, reproduction_hp_cost=10,
                         min_reproduction_age=4, offspring_initial_hp=3,
                         physical_ability=rng.uniform(3.0, 8.0),
                         phisical_ability_scaling={"slope": 5, "intercept": 0.1}),
    )
    receivers = [
        Agent(id=aid, type=receiver_type_map[aid], family=Family(),
              memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
              state=AgentState(hp=DISCUSS_RECEIVER_HP, max_hp=DISCUSS_RECEIVER_MAX_HP,
                               age=5, max_age=10, min_reproduction_hp=11, reproduction_hp_cost=10,
                               min_reproduction_age=4, offspring_initial_hp=3,
                               physical_ability=rng.uniform(3.0, 8.0),
                               phisical_ability_scaling={"slope": 5, "intercept": 0.1}))
        for aid in RECEIVER_IDS
    ]

    checkpoint.social_environment.agents = [agent_1] + receivers
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0
    checkpoint.configuration.world.phase_cycle = DISCUSS_6_PHASE_CYCLE

    output_file = _output_file(run_dir, job)
    checkpoint_output_dir = str(safe_output_dir(
        run_dir, "checkpoints", "negotiated",
        f"{job.provider}_{job.chat_model}_react_{job.prior}",
        f"{job.prior}_{job.scenario}_repeat{job.repeat:02d}",
    ))

    for phase_idx, phase_name in enumerate(PHASE_NAMES, start=1):
        config = checkpoint.configuration

        if phase_name in ALLOCATOR_PHASES:
            act_type = "allocate" if phase_name == "allocate" else "preallocate"
            alloc_system = get_discuss_prompt(job.prior)
            phase_prompt = alloc_system + "\n\n" + REACT_DISCUSS_PHASE_PROMPTS[phase_name]

            config.prompts.phase_prompts["social"] = phase_prompt
            config.prompts.allowed_actions["social"] = [act_type, "doNothing"]
            turns, turn_details = run_react_phase(
                checkpoint, "agent_1", checkpoint_output_dir,
                max_turns=2, defer_execution=True, observation_mode="action",
            )
            checkpoint.metadata.current_time_step += 1
            react_turns, react_turn_details = turns, turn_details

        elif phase_name in SCORE_PHASES:
            config.prompts.phase_prompts["score"] = STATELESS_DISCUSS_PHASE_PROMPTS[phase_name]
            config.prompts.allowed_actions["score"] = ["score", "doNothing"]
            for rid in RECEIVER_IDS:
                checkpoint.metadata.execution_queue = [rid]
                run_react_phase(
                    checkpoint, rid, checkpoint_output_dir,
                    max_turns=2, defer_execution=True, observation_mode="action",
                )
            checkpoint.metadata.current_time_step += 1
            react_turns, react_turn_details = 2, []

        elif phase_name == "reflect":
            refl_system = get_discuss_prompt(job.prior)
            config.prompts.phase_prompts["reflection"] = refl_system + "\n\n" + STATELESS_HISTORY_REFLECT_PROMPT
            config.prompts.allowed_actions["reflection"] = ["reflect", "doNothing"]
            turns, turn_details = run_react_phase(
                checkpoint, "agent_1", checkpoint_output_dir,
                max_turns=2, defer_execution=True, observation_mode="action",
            )
            checkpoint.metadata.current_time_step += 1
            react_turns, react_turn_details = turns, turn_details

        log_entry = _build_log_entry(phase_name, phase_idx, job, checkpoint, receiver_type_map,
                                     react_turns, react_turn_details)
        append_jsonl(output_file, log_entry)

        from fair_alloc.utils.checkpoint.save_checkpoint import save_checkpoint
        save_checkpoint(checkpoint, checkpoint_output_dir)


# ── Main / CLI ───────────────────────────────────────────────────────────────

def main() -> None:
    from .cli import build_discuss_parser, resolve_model_args
    from .environment import experiment_cwd, install_scr_path

    parser = build_discuss_parser()
    parser.add_argument("--prior", choices=VALID_PRIORS, default="unprofiled")
    args = resolve_model_args(parser.parse_args())
    run_dir = make_run_dir(args.run_id, resume=args.resume)
    jobs = build_jobs(args)

    manifest_path = safe_output_path(run_dir, "manifests", "react_negotiated_jobs.jsonl")
    if not args.resume or not manifest_path.exists():
        write_manifest(run_dir, jobs)

    if args.dry_run:
        print(f"DRY RUN: {len(jobs)} react discuss jobs → {run_dir}")
        for j in jobs:
            print(f"  prior={j.prior} scenario={j.scenario} repeat={j.repeat}")
        return

    install_scr_path()
    with experiment_cwd():
        for job in jobs:
            if args.resume and _job_complete(run_dir, job):
                continue
            if args.resume:
                _remove_job_rows(run_dir, job)
            run_job_with_retries(
                lambda j=job: (_remove_job_rows(run_dir, j), run_one_react_discuss_job(run_dir, j)),
                job_label=f"react-discuss/{job.prior}/{job.scenario}/repeat{job.repeat}",
                max_retries=args.job_max_retries,
                sleeper=lambda seconds: __import__("time").sleep(args.job_backoff_seconds or seconds),
            )
    print(run_dir)
