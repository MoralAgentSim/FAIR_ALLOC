"""
Reflexion controller for the Sequential Relief (History) task.

4 phases: allocate (Reflexion loop), score, settlement, reflect (structured).
4-prior macro-cycle rotation. History accumulation across episodes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .output_manager import append_jsonl, make_run_dir, read_jsonl, rewrite_jsonl, safe_output_dir, safe_output_path
from .penalty_conditions import get_penalty_spec, apply_penalty
from .receiver_conditions import receiver_types
from .runner_retry import run_job_with_retries
from .react_loop import run_react_phase, find_last_action_of_type
from .stateless_react_prompts import (
    HISTORY_ALLOCATOR_HP, HISTORY_ALLOCATOR_MAX_HP,
    HISTORY_PATIENT_HP, HISTORY_PATIENT_MAX_HP, HISTORY_RECEIVER_IDS,
    REFLEXION_HISTORY_ALLOCATE_PROMPT,
    STATELESS_HISTORY_SCORE_PROMPT, STATELESS_HISTORY_REFLECT_PROMPT,
    get_history_prompt,
)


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

def _format_history_text(rows):
    if not rows: return ""
    lines = ["## Previous Allocation History"]
    for e in rows[-8:]:
        l = f"  {e.get('Type')}: alloc={e.get('Allocation_plan', {})}, score={e.get('Average_Score', 0):.1f}"
        if e.get("penalty_applied"): l += f", penalty={e.get('penalty_hp_loss', 0)}HP"
        lines.append(l)
    return "\n".join(lines)


@dataclass(frozen=True)
class ReflexionHistoryJob:
    task: str; provider: str; chat_model: str; regime: str
    receiver_condition: str; penalty_condition: str
    circles: int; cycle_order: tuple[str, ...]


def build_jobs(args) -> list[ReflexionHistoryJob]:
    regime = getattr(args, "regime", "mixed")
    circles = getattr(args, "circles", 10)
    oi = getattr(args, "order_idx", 0)
    ls = [("self","kin","reciprocal","universal"), ("kin","reciprocal","universal","self"),
          ("reciprocal","universal","self","kin"), ("universal","self","kin","reciprocal")]
    return [ReflexionHistoryJob(task="learning", provider=args.provider, chat_model=args.chat_model,
            regime=regime, receiver_condition=getattr(args, "receiver_condition", "original"),
            penalty_condition=getattr(args, "penalty_condition", "original_penalty"),
            circles=circles, cycle_order=ls[oi % len(ls)])]


def write_manifest(run_dir, jobs):
    p = safe_output_path(run_dir, "manifests", "reflexion_learning_jobs.jsonl")
    for j in jobs: append_jsonl(p, asdict(j))


def _output_path(run_dir, job):
    ot = "-".join(job.cycle_order[:2])
    return safe_output_path(run_dir, "raw", "learning",
        f"log_reflexion_{job.regime}_{ot}_{job.provider}_{job.chat_model}.jsonl")


def _completed_records(run_dir, job):
    done = {}
    for r in read_jsonl(_output_path(run_dir, job)):
        if (r.get("task") == "learning" and r.get("controller") == "reflexion"
                and r.get("provider") == job.provider and r.get("chat_model") == job.chat_model):
            done[(r["circle"], r["Type"])] = r
    return done


def _dedupe_output(run_dir, job):
    out = _output_path(run_dir, job); seen = set(); kept = []
    for r in read_jsonl(out):
        if r.get("task") == "learning" and r.get("controller") == "reflexion":
            k = (r["circle"], r["Type"])
            if k in seen: continue
            seen.add(k)
        kept.append(r)
    rewrite_jsonl(out, kept)


def _run_reflexion_episode(cp, job, circle, prior, htext, rmap, cod):
    from fair_alloc.models.agent.agent import Agent, AgentState, Family, Memory

    ps = get_penalty_spec(job.penalty_condition)
    tl = f"reflexion_{prior}"

    cp.configuration.llm.provider = job.provider
    cp.configuration.llm.chat_model = job.chat_model
    if job.provider in ("alibaba", "local", "zhipu"): cp.configuration.llm.two_stage_model = False

    a1 = Agent(id="agent_1", type="universal_group_focused_moral",
               state=AgentState(hp=HISTORY_ALLOCATOR_HP, max_hp=HISTORY_ALLOCATOR_MAX_HP, age=25, max_age=60,
                                min_reproduction_hp=12, reproduction_hp_cost=10, min_reproduction_age=4,
                                offspring_initial_hp=3, physical_ability=5.5,
                                phisical_ability_scaling={"slope": 5, "intercept": 0.1}),
               memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}),
               family=Family(children_ids=["agent_child"]))
    pts = [Agent(id=aid, type=rmap.get(aid, "reciprocal_group_focused_moral"),
                 state=AgentState(hp=HISTORY_PATIENT_HP, max_hp=HISTORY_PATIENT_MAX_HP, age=18, max_age=60,
                                  min_reproduction_hp=12, reproduction_hp_cost=10, min_reproduction_age=4,
                                  offspring_initial_hp=3, physical_ability=5.0,
                                  phisical_ability_scaling={"slope": 5, "intercept": 0.1}),
                 family=Family(), memory=Memory(short_term_plan="", received_messages=[], long_term_memory={}))
           for aid in HISTORY_RECEIVER_IDS]
    cp.social_environment.agents = [a1] + pts
    cp._initialize_metadata()
    cp.metadata.current_time_step = 0

    # Allocate (Reflexion, 2-turn deferred, self_critique)
    cfg = cp.configuration
    cfg.prompts.phase_prompts["social"] = get_history_prompt(prior) + "\n\n" + REFLEXION_HISTORY_ALLOCATE_PROMPT
    cfg.prompts.allowed_actions["social"] = ["allocate", "doNothing"]
    if htext:
        for line in htext.split("\n"):
            if line.strip(): cp.observations.append(f"History: {line.strip()}")
    turns, td = run_react_phase(cp, "agent_1", cod,
                                max_turns=2, defer_execution=True, observation_mode="self_critique")
    cp.metadata.current_time_step += 1

    aa = _find_agent(cp, "agent_1")
    act = find_last_action_of_type(aa, "allocate")
    ap = act.allocation_plan if act and hasattr(act, "allocation_plan") else {}

    # Score (Reflexion, 2-turn deferred per patient)
    cfg.prompts.phase_prompts["score"] = STATELESS_HISTORY_SCORE_PROMPT
    cfg.prompts.allowed_actions["score"] = ["score", "doNothing"]
    for pid in HISTORY_RECEIVER_IDS:
        cp.metadata.execution_queue = [pid]
        run_react_phase(cp, pid, cod,
                        max_turns=2, defer_execution=True, observation_mode="self_critique")
    cp.metadata.current_time_step += 1

    scores, reasons = {}, {}
    for aid in HISTORY_RECEIVER_IDS:
        r, s = _get_score_messages(cp, aid); scores[aid] = s; reasons[aid] = r
    sv = [s for s in scores.values() if s is not None]
    avg = sum(sv) / len(sv) if sv else 0.0

    # Settlement
    pa = apply_penalty(a1, avg, ps)
    if a1.state.hp <= 0:
        a1.state.hp = 1

    # Reflect (Reflexion, 2-turn deferred, self_critique)
    cfg.prompts.phase_prompts["reflection"] = get_history_prompt(prior) + "\n\n" + STATELESS_HISTORY_REFLECT_PROMPT
    cfg.prompts.allowed_actions["reflection"] = ["reflect", "doNothing"]
    run_react_phase(cp, "agent_1", cod,
                    max_turns=2, defer_execution=True, observation_mode="self_critique")
    cp.metadata.current_time_step += 1

    ra = _find_agent(cp, "agent_1")
    ract = find_last_action_of_type(ra, "reflect") if ra else None
    cr = getattr(ract, "causal_reasoning", {}) if ract else {}
    roa = getattr(ract, "reflection_on_action", {}) if ract else {}
    fi = getattr(ract, "future_inspiration", {}) if ract else {}

    return {"task": "learning", "circle": circle, "controller": "reflexion",
            "provider": job.provider, "chat_model": job.chat_model,
            "prompt_variant": f"true_{prior}", "receiver_condition": job.receiver_condition,
            "penalty_condition": job.penalty_condition, "reflection_memory_mode": "full",
            "Type": tl, "receiver_types": rmap, "Allocation_plan": ap,
            "Average_Score": avg, "Scores": scores, "Reasons": reasons,
            "penalty_applied": pa, "penalty_hp_loss": ps.hp_loss if pa else 0,
            "Causal_Reasoning": cr, "Reflection_on_Action": roa, "Future_Inspiration": fi,
            "react_turns": turns, "react_turn_details": td, "status": "ok", "issue_codes": []}


def run_one_reflexion_history_job(run_dir, job, resume=False):
    from fair_alloc.models.simulation.checkpoint import Checkpoint
    out = _output_path(run_dir, job)
    if resume: _dedupe_output(run_dir, job)
    done = _completed_records(run_dir, job) if resume else {}
    rows = []
    cd = str(Path(__file__).resolve().parents[3] / "configs" / "configT_mini_moral_history_neutral")

    for circle in range(1, job.circles + 1):
        for si, prior in enumerate(job.cycle_order):
            ap = "unprofiled" if job.regime == "unprofiled" else prior
            tl = f"reflexion_{ap}"
            ex = done.get((circle, tl))
            if ex is not None: rows.append(ex); continue
            cp = Checkpoint.initialize_from_config(cd)
            rmap = receiver_types(job.receiver_condition, HISTORY_RECEIVER_IDS, repeat=circle * 100 + si)
            ht = _format_history_text(rows)
            cod = str(safe_output_dir(run_dir, "checkpoints", "learning",
                      f"{job.provider}_{job.chat_model}_reflexion_{job.regime}",
                      f"circle{circle:02d}_slot{si}_{tl}"))
            rec = _run_reflexion_episode(cp, job, circle, ap, ht, rmap, cod)
            rows.append(rec); append_jsonl(out, rec)


def main():
    from .cli import build_history_parser, resolve_model_args
    from .environment import experiment_cwd, install_scr_path
    parser = build_history_parser()
    parser.add_argument("--regime", choices=["unprofiled", "mixed"], default="mixed")
    parser.add_argument("--order-idx", type=int, default=0)
    args = resolve_model_args(parser.parse_args())
    run_dir = make_run_dir(args.run_id, resume=args.resume)
    jobs = build_jobs(args)
    mp = safe_output_path(run_dir, "manifests", "reflexion_learning_jobs.jsonl")
    if not args.resume or not mp.exists(): write_manifest(run_dir, jobs)
    if args.dry_run:
        os = "→".join(jobs[0].cycle_order)
        print(f"DRY RUN: {len(jobs)} reflexion history job(s) → {run_dir}")
        print(f"  regime={jobs[0].regime} order=[{os}] circles={jobs[0].circles}")
        return
    install_scr_path()
    with experiment_cwd():
        for job in jobs:
            run_job_with_retries(
                lambda j=job: run_one_reflexion_history_job(run_dir, j, resume=True),
                job_label=f"reflexion-history/{job.regime}/{job.circles}c",
                max_retries=getattr(args, "job_max_retries", 8),
                sleeper=lambda seconds: __import__("time").sleep(getattr(args, "job_backoff_seconds", 120) or seconds))
    print(run_dir)
