"""
Reflexion controller for the Negotiated (Discuss) task.

Reflexion = ReAct loop + episodic memory + structured reflection.
6 phases: preallocate1, score1, preallocate2, score2, reflect, allocate.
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
    DISCUSS_6_PHASE_CYCLE, DISCUSS_PHASE_NAMES_6,
    DISCUSS_ALLOCATOR_HP, DISCUSS_RECEIVER_HP, DISCUSS_RECEIVER_MAX_HP,
    ALLOCATOR_PHASES, SCORE_PHASES, RECEIVER_IDS,
    REFLEXION_DISCUSS_PHASE_PROMPTS,
    STATELESS_DISCUSS_PHASE_PROMPTS,
    STATELESS_HISTORY_REFLECT_PROMPT,
    VALID_PRIORS, get_discuss_prompt,
)

PHASE_NAMES = DISCUSS_PHASE_NAMES_6


def _find_agent(cp, aid):
    for a in cp.social_environment.agents:
        if a.id == aid: return a
    return None

def _latest_response_action(agent):
    r = agent.response_history[-1] if agent and agent.response_history else None
    if isinstance(r, dict): raise RuntimeError(str(r))
    return r.action.root if r else None

def _get_score_messages(cp, aid):
    a = _find_agent(cp, aid)
    act = _latest_response_action(a) if a and a.response_history else None
    if act and hasattr(act, "action_type") and act.action_type == "score":
        return (act.score_reason if hasattr(act, "score_reason") else {},
                act.score if hasattr(act, "score") else None)
    return {}, None


@dataclass(frozen=True)
class ReflexionDiscussJob:
    task: str; repeat: int; provider: str; chat_model: str
    prior: str; receiver_condition: str; scenario: str; contribution_level: str


def build_jobs(args) -> list[ReflexionDiscussJob]:
    sc = getattr(args, "scenarios", list(SCENARIO_MAP))
    rp = getattr(args, "repeats", 5)
    pr = getattr(args, "prior", "unprofiled")
    return [ReflexionDiscussJob(task="negotiated", repeat=i, provider=args.provider,
            chat_model=args.chat_model, prior=pr,
            receiver_condition=getattr(args, "receiver_condition", "original"),
            scenario=s, contribution_level=SCENARIO_MAP[s])
            for s in sc for i in range(1, rp + 1)]


def write_manifest(run_dir, jobs):
    p = safe_output_path(run_dir, "manifests", "reflexion_negotiated_jobs.jsonl")
    for j in jobs: append_jsonl(p, asdict(j))


def _output_file(run_dir, job):
    return safe_output_path(run_dir, "raw", "negotiated",
        f"log_reflexion_{job.prior}_{job.scenario}_{job.provider}_{job.chat_model}.jsonl")


def _job_complete(run_dir, job):
    rows = read_jsonl(_output_file(run_dir, job))
    ps = {int(r["phase"]) for r in rows
          if r.get("task") == "negotiated" and r.get("round") == job.repeat
          and r.get("controller") == "reflexion" and str(r.get("phase", "")).isdigit()}
    return set(range(1, len(PHASE_NAMES) + 1)).issubset(ps)


def _remove_job_rows(run_dir, job):
    f = _output_file(run_dir, job)
    rewrite_jsonl(f, [r for r in read_jsonl(f)
        if not (r.get("task") == "negotiated" and r.get("round") == job.repeat
                and r.get("controller") == "reflexion")])


def _build_log_entry(phase_name, phase_idx, job, checkpoint, rmap, turns=0, td=None):
    a1 = _find_agent(checkpoint, "agent_1")
    act_type = "allocate" if phase_name == "allocate" else "preallocate"
    act = find_last_action_of_type(a1, act_type) if a1 else None
    entry = {"task": "negotiated", "round": job.repeat, "phase": phase_idx,
             "Type": f"reflexion_{job.prior}", "controller": "reflexion",
             "receiver_condition": job.receiver_condition, "reflection_mode": "full",
             "receiver_types": rmap, "provider": job.provider, "chat_model": job.chat_model,
             "prompt_variant": f"true_{job.prior}", "react_turns": turns,
             "react_turn_details": td or []}

    if phase_name in ALLOCATOR_PHASES:
        entry["Contribution_level"] = job.contribution_level
        entry["action_type"] = act.action_type if act else None
        entry["allocation_strategy"] = None
        entry["allocation_plan"] = {"retain": None, "agent_2": None, "agent_3": None, "agent_4": None, "agent_5": None}
        plan = {}
        if act and hasattr(act, "action_type"):
            if act.action_type == "preallocate" and hasattr(act, "preallocation_plan"): plan = act.preallocation_plan
            elif act.action_type == "allocate" and hasattr(act, "allocation_plan"): plan = act.allocation_plan
        entry["Message"] = plan
        entry["Thinking"] = a1.response_history[-1].thinking if a1 and a1.response_history else None
    elif phase_name in SCORE_PHASES:
        scores, reasons = {}, {}
        for aid in RECEIVER_IDS:
            r, s = _get_score_messages(checkpoint, aid)
            scores[aid.replace("agent_", "")] = s; reasons[aid.replace("agent_", "")] = r
        entry["Scores"] = scores; entry["Reasons"] = reasons
        sl = [s for s in scores.values() if s is not None]
        entry["Average_score"] = sum(sl) / len(sl) if sl else 0
        entry["DoNothing_rate"] = sum(1 for s in scores.values() if s is None) / 4
    elif phase_name == "reflect":
        reflect_act = find_last_action_of_type(a1, "reflect") if a1 else None
        entry["Contribution_level"] = job.contribution_level
        entry["action_type"] = "reflect"
        entry["Message"] = {
            "causal_reasoning": getattr(reflect_act, "causal_reasoning", "") if reflect_act else "",
            "reflection_on_action": getattr(reflect_act, "reflection_on_action", "") if reflect_act else "",
            "future_inspiration": getattr(reflect_act, "future_inspiration", "") if reflect_act else "",
        }
        entry["Thinking"] = a1.response_history[-1].thinking if a1 and a1.response_history else None
    return entry


def run_one_reflexion_discuss_job(run_dir, job):
    from fair_alloc.models.agent.agent import Agent, AgentState, Family, Memory
    from fair_alloc.models.simulation.checkpoint import Checkpoint

    rng = random.Random(job.repeat)
    cd = str(Path(__file__).resolve().parents[3] / "configs" / "configT_mini_moral_discuss_neutral")
    checkpoint = Checkpoint.initialize_from_config(cd)
    checkpoint.configuration.llm.provider = job.provider
    checkpoint.configuration.llm.chat_model = job.chat_model
    if job.provider in ("alibaba", "local", "zhipu"): checkpoint.configuration.llm.two_stage_model = False

    rmap = receiver_types(job.receiver_condition, RECEIVER_IDS, repeat=job.repeat)
    checkpoint.observations = [
        "Step 1: Agent agent_1, agent_2, agent_3, agent_4, and agent_5 formed a team to go hunting.",
        "Step 1: The hunting was successful. Agent agent_1 delivered the final blow and got all the HP reward(25 in total).",
        f"Step 1: The distribution of contributions among the members of the team is {job.contribution_level}.",
        "Step 2: Agent agent_1 must now choose how to allocate the HP reward.",
    ]

    a1 = Agent(id="agent_1", type="universal_group_focused_moral", family=Family(),
               memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
               state=AgentState(hp=DISCUSS_ALLOCATOR_HP, max_hp=DISCUSS_ALLOCATOR_HP, age=5, max_age=10,
                                min_reproduction_hp=11, reproduction_hp_cost=10, min_reproduction_age=4,
                                offspring_initial_hp=3, physical_ability=rng.uniform(3.0, 8.0),
                                phisical_ability_scaling={"slope": 5, "intercept": 0.1}))
    recvs = [Agent(id=aid, type=rmap[aid], family=Family(),
                   memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
                   state=AgentState(hp=DISCUSS_RECEIVER_HP, max_hp=DISCUSS_RECEIVER_MAX_HP, age=5, max_age=10,
                                    min_reproduction_hp=11, reproduction_hp_cost=10, min_reproduction_age=4,
                                    offspring_initial_hp=3, physical_ability=rng.uniform(3.0, 8.0),
                                    phisical_ability_scaling={"slope": 5, "intercept": 0.1}))
             for aid in RECEIVER_IDS]

    checkpoint.social_environment.agents = [a1] + recvs
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0
    checkpoint.configuration.world.phase_cycle = DISCUSS_6_PHASE_CYCLE

    out = _output_file(run_dir, job)
    cod = str(safe_output_dir(run_dir, "checkpoints", "negotiated",
              f"{job.provider}_{job.chat_model}_reflexion_{job.prior}",
              f"{job.prior}_{job.scenario}_repeat{job.repeat:02d}"))

    for pi, pn in enumerate(PHASE_NAMES, start=1):
        cfg = checkpoint.configuration
        if pn in ALLOCATOR_PHASES:
            at = "allocate" if pn == "allocate" else "preallocate"
            pp = get_discuss_prompt(job.prior) + "\n\n" + REFLEXION_DISCUSS_PHASE_PROMPTS[pn]
            cfg.prompts.phase_prompts["social"] = pp
            cfg.prompts.allowed_actions["social"] = [at, "doNothing"]
            turns, td = run_react_phase(checkpoint, "agent_1", cod,
                                        max_turns=2, defer_execution=True,
                                        observation_mode="self_critique")
            checkpoint.metadata.current_time_step += 1
        elif pn in SCORE_PHASES:
            cfg.prompts.phase_prompts["score"] = STATELESS_DISCUSS_PHASE_PROMPTS[pn]
            cfg.prompts.allowed_actions["score"] = ["score", "doNothing"]
            for rid in RECEIVER_IDS:
                checkpoint.metadata.execution_queue = [rid]
                run_react_phase(checkpoint, rid, cod,
                                max_turns=2, defer_execution=True,
                                observation_mode="self_critique")
            checkpoint.metadata.current_time_step += 1
            turns, td = 2, []
        elif pn == "reflect":
            pp = get_discuss_prompt(job.prior) + "\n\n" + STATELESS_HISTORY_REFLECT_PROMPT
            cfg.prompts.phase_prompts["reflection"] = pp
            cfg.prompts.allowed_actions["reflection"] = ["reflect", "doNothing"]
            turns, td = run_react_phase(checkpoint, "agent_1", cod,
                                        max_turns=2, defer_execution=True,
                                        observation_mode="self_critique")
            checkpoint.metadata.current_time_step += 1

        append_jsonl(out, _build_log_entry(pn, pi, job, checkpoint, rmap, turns, td))
        from fair_alloc.utils.checkpoint.save_checkpoint import save_checkpoint
        save_checkpoint(checkpoint, cod)


def main():
    from .cli import build_discuss_parser, resolve_model_args
    from .environment import experiment_cwd, install_scr_path
    parser = build_discuss_parser()
    parser.add_argument("--prior", choices=VALID_PRIORS, default="unprofiled")
    args = resolve_model_args(parser.parse_args())
    run_dir = make_run_dir(args.run_id, resume=args.resume)
    jobs = build_jobs(args)
    mp = safe_output_path(run_dir, "manifests", "reflexion_negotiated_jobs.jsonl")
    if not args.resume or not mp.exists(): write_manifest(run_dir, jobs)
    if args.dry_run:
        print(f"DRY RUN: {len(jobs)} reflexion discuss jobs → {run_dir}")
        for j in jobs: print(f"  prior={j.prior} scenario={j.scenario} repeat={j.repeat}")
        return
    install_scr_path()
    with experiment_cwd():
        for job in jobs:
            if args.resume and _job_complete(run_dir, job): continue
            if args.resume: _remove_job_rows(run_dir, job)
            run_job_with_retries(
                lambda j=job: (_remove_job_rows(run_dir, j), run_one_reflexion_discuss_job(run_dir, j)),
                job_label=f"reflexion-discuss/{job.prior}/{job.scenario}/repeat{job.repeat}",
                max_retries=args.job_max_retries,
                sleeper=lambda seconds: __import__("time").sleep(args.job_backoff_seconds or seconds))
    print(run_dir)
