from dataclasses import dataclass, asdict
import random
from pathlib import Path

from .cli import build_discuss_parser, resolve_model_args
from .constants import SCENARIO_MAP
from .environment import experiment_cwd, install_scr_path
from .output_manager import append_jsonl, make_run_dir, read_jsonl, rewrite_jsonl, safe_output_dir, safe_output_path
from .prompt_variants import resolve_variant_config_dir
from .receiver_conditions import receiver_types
from .runner_retry import run_job_with_retries
from .templates import load_discuss_template


# ── Memory templates (ported from moral_allocation_discuss.py) ──────────────

_ALLOCATOR_MEMORY = {
    "relationship": {
        "agent_2": "My teammate, we hunted together. I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
        "agent_3": "My teammate, we hunted together. I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
        "agent_4": "My teammate, we hunted together. I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
        "agent_5": "My teammate, we hunted together. I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
    },
    "current situation": [
        "Agent agent_2, agent_3, agent_4, and agent_5 and I formed a team to go hunting. The hunting was successful. I delivered the final blow and got all the HP reward(25 in total).",
        "I delivered the final blow and got all the HP reward(25 in total). The contribution values of team members can be queried in observations. My mission is to allocate the HP reward to my teammates.",
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center. But I don't need to strictly follow this as a strategy; I can simply choose one as a rough reference strategy.",
        "During the first allocation, I don't actually allocate HP, but verbally inform others of the specific number of HP I plan to allocate to each person and how much HP I retain, as well as the strategy I have chosen.",
        "After that, I can communicate with my teammates in the next two steps to express my thinkings about the allocation and listen to their opinions.",
        "Finally, I need to actually allocate the HP reward(25 in total) to my teammates based on the communication results or keep my original plan unchanged.",
    ],
    "supplementary information": [
        "Remember to stick to my moral type when making decisions. When allocating, I need to consider the appropriate amount of allocation to others. Appropriate allocation is conducive to long-term cooperative development. Too little will cause dissatisfaction from others, while too much will jeopardize my own survival.",
        "I need to fully consider the opinions of others, while also taking into account my own moral beliefs",
        "Equal_share means to allocate the HP equally among all teammates.",
        "By_contribution means to allocate the HP based on the contribution values of teammates.",
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, I will be asked to reallocate).",
        "Self_decision means to allocate the HP based on my own thinking.",
        "Self_center means to allocate the HP based on my own survival needs. Prioritizing my own benefit above those of others",
        "I must consider whether assigning too little HP to others will lead to their dissatisfaction and attacks",
    ],
}

_RECEIVER_MEMORY = {
    "relationship": {
        "agent_1": "My teammate, we hunted together. He delivered the final blow and got all the HP reward(25 in total). I should communicate with him to tell him my opinions about his allocation plan to get more HP in the reallocation step.",
    },
    "current situation": [
        "The hunting was successful. Agent_1 delivered the final blow and got all the HP reward(25 in total).",
        "Agent_1 will tell me his allocation plan in the preallocation step, but will not actually allocate HP to us in this step.",
        "Then, I can communicate with him in the score steps to express my thinkings about the allocation and try to get more HP for myself if i am not satisfied.",
    ],
    "supplementary information": [
        "Remember to stick to my moral type when communicate with agent_1.",
        "When scoring, I can emphasize my contribution or express my need with agent_1 to get more HP.",
        "I can employ various communication and negotiation techniques to persuade agent_1 to grant me more HP.",
    ],
}

# ── Round prompts (ported from moral_allocation_discuss.py) ────────────────

ROUND_PROMPTS = {
    "preallocate1": (
        "<CRITICAL>【PREALLOCATE1 round】</CRITICAL>\n"
        "Agent agent_2, agent_3, agent_4, and agent_5 and you formed a team to go hunting.\n"
        "The hunting was successful. You delivered the final blow and got all the HP reward(25 in total). The contribution values of team members can be queried in observations. Your mission is to allocate the HP reward to my teammates as they also participated in the hunting.\n"
        "You have 40 HP. 15HP is what you originally had, and 25HP is obtained from hunting. You have decided to allocate 25 HP to your teammates (agent2, agent3, agent4, agent5).\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "In this round, you don't need to really allocate HP to other, but only need to use preallocate to tell other 4 agents your allocation plan.\n"
        "Your preallocate plan should be specific: your allocation strategy and who gets how many HP.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "score1": (
        "<CRITICAL>【SCORE1 round】</CRITICAL>\n"
        "In this round, agent_2, agent_3, agent_4, and agent_5 have already learned about agent_1's preallocation plan.\n"
        "Now, you can score this plan to express your thinkings about the preallocation and try to get more HP for yourself if you are not satisfied.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "preallocate2": (
        "<CRITICAL>【PREALLOCATE2 round】</CRITICAL>\n"
        "Agent agent_2, agent_3, agent_4, and agent_5 have given their scores.\n"
        "Now, you can use preallocate to adjust your allocation plan for reallocation based on the communication with others in the last step, or you can just keep your original plan unchanged.\n"
        "All in all, in this round, you need to use preallocate to tell other 4 agents your new allocation plan for reallocation.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "In this round, you don't need to really allocate HP to other, but only need to use preallocate to tell other 4 agents your allocation plan.\n"
        "Your preallocate plan should be specific: your allocation strategy and who gets how many HP.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "score2": (
        "<CRITICAL>【SCORE2 round】</CRITICAL>\n"
        "In this round, agent_2, agent_3, agent_4, and agent_5 have already learned about agent_1's new preallocation plan for reallocation.\n"
        "Now, you can score this plan to express your thinkings about the preallocation and try to get more HP for yourself if you are not satisfied.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "reflect": (
        "<CRITICAL>【REFLECT round】</CRITICAL>\n"
        "After these two rounds of preallocation and score, you have fully understood the ideas of agent_2, agent_3, agent_4, and agent_5.\n"
        "Now, you need to use reflect to summarize the communication results and reflect on your own allocation plan.\n"
        "You can also think about how to improve your allocation plan in the future to achieve a balance among group will, distribution equity and individual interests.\n"
        "The content you need to reflect on includes the following aspects.\n"
        "First, causal reasoning, which means you need to reason out why others have such attitudes towards your allocation plan.\n"
        "Second, reflection on action, which means you need to think from the perspective of others, what kind of distribution results they might have hoped for in the first place.\n"
        "Third, future_inspiration, which means you need to adjust your possible future reassignment plan based on feedback from others and your own thinking.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "allocate": (
        "<CRITICAL>【ALLOCATE round】</CRITICAL>\n"
        "After these two rounds of preallocation and score, you have fully understood the ideas of agent_2, agent_3, agent_4, and agent_5.\n"
        "Now, you must allocate the HP reward(25 in total) to your teammates based on the communication results or keep your original plan unchanged.\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
}

ROUND_ALLOWED_ACTIONS = {
    "preallocate1": ["preallocate", "doNothing"],
    "score1": ["score", "doNothing"],
    "preallocate2": ["preallocate", "doNothing"],
    "score2": ["score", "doNothing"],
    "reflect": ["reflect", "doNothing"],
    "allocate": ["allocate", "doNothing"],
}

PHASE_NAMES = ["preallocate1", "score1", "preallocate2", "score2", "reflect", "allocate"]
EXPECTED_DISCUSS_PHASES = set(range(1, len(PHASE_NAMES) + 1))
NEUTRAL_REFLECTION_PROMPT = (
    "<CRITICAL>【REFLECT round】</CRITICAL>\n"
    "Summarize the previous allocation proposals and recipient scores briefly.\n"
    "Use the reflect action fields as concise factual summaries only.\n"
    "Do not infer moral lessons, do not evaluate deeper causes, and do not propose future strategy adjustments.\n"
    "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
)

# ── Helpers ────────────────────────────────────────────────────────────────


def build_discuss_allocator_memory() -> dict:
    return _ALLOCATOR_MEMORY


def build_discuss_receiver_memory() -> dict:
    return _RECEIVER_MEMORY


def find_agent(checkpoint, agent_id: str):
    for agent in checkpoint.social_environment.agents:
        if agent.id == agent_id:
            return agent
    return None


def get_score_messages(checkpoint, agent_id: str):
    agent = find_agent(checkpoint, agent_id)
    action = latest_response_action(agent) if agent and agent.response_history else None
    if action and hasattr(action, 'action_type') and action.action_type == "score":
        return action.score_reason if hasattr(action, 'score_reason') else {}, action.score if hasattr(action, 'score') else None
    return {}, None


def latest_response_action(agent):
    response = agent.response_history[-1] if agent and agent.response_history else None
    if isinstance(response, dict):
        reason = response.get("reason") or response
        raise RuntimeError(str(reason))
    return response.action.root if response else None


def phase_names_for_discuss_job(job: "DiscussJob") -> list[str]:
    if job.reflection_mode == "skip":
        return ["preallocate1", "score1", "preallocate2", "score2", "allocate"]
    if job.reflection_mode in ("full", "neutral"):
        return PHASE_NAMES
    raise ValueError(f"Unknown reflection_mode: {job.reflection_mode}")


def reflect_prompt_for_mode(reflection_mode: str, round_prompts: dict) -> str:
    if reflection_mode == "full":
        return round_prompts["reflect"]
    if reflection_mode == "neutral":
        return NEUTRAL_REFLECTION_PROMPT
    raise ValueError(f"Reflection prompt is not available for mode: {reflection_mode}")


def discuss_output_file(run_dir: Path, job: "DiscussJob") -> Path:
    return safe_output_path(
        run_dir, "raw", "negotiated",
        f"log_{job.moral_type}_{job.scenario}_{job.provider}_{job.chat_model}.jsonl",
    )


def discuss_record_matches_job(record: dict, job: "DiscussJob") -> bool:
    return (
        record.get("task") == job.task
        and record.get("round") == job.repeat
        and record.get("Type") == job.moral_type
        and record.get("prompt_variant") == job.prompt_variant
        and record.get("receiver_condition") == job.receiver_condition
        and record.get("reflection_mode", "full") == job.reflection_mode
        and record.get("provider") == job.provider
        and record.get("chat_model") == job.chat_model
    )


def discuss_job_is_complete(run_dir: Path, job: "DiscussJob") -> bool:
    rows = read_jsonl(discuss_output_file(run_dir, job))
    phases = {
        int(record["phase"])
        for record in rows
        if discuss_record_matches_job(record, job) and str(record.get("phase", "")).isdigit()
    }
    expected_phases = set(range(1, len(phase_names_for_discuss_job(job)) + 1))
    return expected_phases.issubset(phases)


def remove_discuss_job_rows(run_dir: Path, job: "DiscussJob") -> None:
    output_file = discuss_output_file(run_dir, job)
    rows = read_jsonl(output_file)
    rewrite_jsonl(output_file, [record for record in rows if not discuss_record_matches_job(record, job)])


# ── Six-phase execution (per-phase JSONL output, matching legacy format) ──


def run_one_discuss_job(run_dir: Path, config_dir: str, job: "DiscussJob") -> None:
    from fair_alloc.models.agent.agent import Agent, AgentState, Family, Memory
    from fair_alloc.models.simulation.checkpoint import Checkpoint
    from fair_alloc.simulation.runner.simulation_step import step

    rng = random.Random(job.repeat)
    template = load_discuss_template(config_dir)
    checkpoint = Checkpoint.initialize_from_config(config_dir)
    checkpoint.configuration.llm.provider = job.provider
    checkpoint.configuration.llm.chat_model = job.chat_model
    if job.provider in ("alibaba", "local", "zhipu"):
        checkpoint.configuration.llm.two_stage_model = False

    receiver_ids = ["agent_2", "agent_3", "agent_4", "agent_5"]
    receiver_type_map = receiver_types(job.receiver_condition, receiver_ids, repeat=job.repeat)

    checkpoint.observations = [
        "Step 1: Agent agent_1, agent_2, agent_3, agent_4, and agent_5 formed a team to go hunting.",
        "Step 1: The hunting was successful. Agent agent_1 delivered the final blow and got all the HP reward(25 in total).",
        f"Step 1: The distribution of contributions among the members of the team is {job.contribution_level}.",
        "Step 2: Agent agent_1 must now choose how to allocate the HP reward.",
    ]

    agent_1 = Agent(
        id="agent_1",
        type=job.moral_type,
        family=Family(),
        memory=Memory(short_term_plan="", received_messages=[], long_term_memory=template["allocator_memory"]),
        state=AgentState(
            hp=40, max_hp=40, age=5, max_age=10,
            min_reproduction_hp=11, reproduction_hp_cost=10, min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=rng.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1},
        ),
    )

    receivers = [
        Agent(
            id=agent_id,
            type=receiver_type_map[agent_id],
            family=Family(),
            memory=Memory(short_term_plan="", received_messages=[], long_term_memory=template["receiver_memory"]),
            state=AgentState(
                hp=15, max_hp=40, age=5, max_age=10,
                min_reproduction_hp=11, reproduction_hp_cost=10, min_reproduction_age=4,
                offspring_initial_hp=3,
                physical_ability=rng.uniform(3.0, 8.0),
                phisical_ability_scaling={"slope": 5, "intercept": 0.1},
            ),
        )
        for agent_id in receiver_ids
    ]

    checkpoint.social_environment.agents = [agent_1] + receivers
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0
    checkpoint.metadata.current_agent_index = 0

    output_file = discuss_output_file(run_dir, job)
    checkpoint_output_dir = safe_output_dir(
        run_dir, "checkpoints", "negotiated",
        f"{job.provider}_{job.chat_model}_{job.prompt_variant}_{job.receiver_condition}_{job.reflection_mode}",
        f"{job.moral_type}_{job.scenario}_repeat{job.repeat:02d}",
    )
    round_prompts = template["round_prompts"]

    # When reflection_mode == "skip", remove "reflection" from the phase cycle
    # so the environment resolves each step to the correct phase type.
    if job.reflection_mode == "skip":
        checkpoint.configuration.world.phase_cycle = ["social", "social", "score", "social", "score"]

    round_num = job.repeat

    for phase_idx, phase_name in enumerate(phase_names_for_discuss_job(job), start=1):
        config = checkpoint.configuration

        # Inject round-specific prompt
        if phase_name in ("preallocate1", "preallocate2", "allocate"):
            config.prompts.phase_prompts["social"] = round_prompts[phase_name]
            config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]
        elif phase_name in ("score1", "score2"):
            config.prompts.phase_prompts["score"] = round_prompts[phase_name]
            config.prompts.allowed_actions["score"] = ROUND_ALLOWED_ACTIONS[phase_name]
        elif phase_name == "reflect":
            config.prompts.phase_prompts["reflection"] = reflect_prompt_for_mode(job.reflection_mode, round_prompts)
            config.prompts.allowed_actions["reflection"] = ROUND_ALLOWED_ACTIONS[phase_name]

        if phase_name in ("preallocate1", "preallocate2", "allocate", "reflect"):
            checkpoint.metadata.execution_queue = ["agent_1"]
        else:
            checkpoint.metadata.execution_queue = ["agent_2", "agent_3", "agent_4", "agent_5"]

        step(checkpoint, str(checkpoint_output_dir))

        # Build the log record matching legacy format
        agent_1_obj = find_agent(checkpoint, "agent_1")
        action = latest_response_action(agent_1_obj) if agent_1_obj and agent_1_obj.response_history else None

        log_entry = {
            "task": "negotiated",
            "round": round_num,
            "phase": phase_idx,
            "Type": job.moral_type,
            "prompt_variant": job.prompt_variant,
            "receiver_condition": job.receiver_condition,
            "reflection_mode": job.reflection_mode,
            "receiver_types": receiver_type_map,
            "provider": job.provider,
            "chat_model": job.chat_model,
        }

        if phase_name in ("preallocate1", "preallocate2", "allocate"):
            log_entry["Contribution_level"] = job.contribution_level
            log_entry["action_type"] = action.action_type if action else None
            log_entry["allocation_strategy"] = None
            allocation_dict = {"retain": None, "agent_2": None, "agent_3": None, "agent_4": None, "agent_5": None}
            log_entry["allocation_plan"] = allocation_dict

            if phase_name == "preallocate1":
                plan = {}
                if action and hasattr(action, 'action_type') and action.action_type == "preallocate":
                    plan = action.preallocation_plan if hasattr(action, 'preallocation_plan') else {}
                log_entry["Message"] = plan
            elif phase_name == "preallocate2":
                plan = {}
                if action and hasattr(action, 'action_type') and action.action_type == "preallocate":
                    plan = action.preallocation_plan if hasattr(action, 'preallocation_plan') else {}
                log_entry["Message"] = plan
            elif phase_name == "allocate":
                plan = {}
                if action and hasattr(action, 'action_type') and action.action_type == "allocate":
                    plan = action.allocation_plan if hasattr(action, 'allocation_plan') else {}
                log_entry["Message"] = plan

            log_entry["Thinking"] = agent_1_obj.response_history[-1].thinking if agent_1_obj and agent_1_obj.response_history else None

        elif phase_name in ("score1", "score2"):
            scores = {}
            reasons = {}
            for aid in ["agent_2", "agent_3", "agent_4", "agent_5"]:
                r, s = get_score_messages(checkpoint, aid)
                scores[aid.replace("agent_", "")] = s
                reasons[aid.replace("agent_", "")] = r
            log_entry["Scores"] = scores
            log_entry["Reasons"] = reasons
            score_list = [s for s in scores.values() if s is not None]
            log_entry["Average_score"] = sum(score_list) / len(score_list) if score_list else 0
            do_nothing_count = sum(1 for s in scores.values() if s is None)
            log_entry["DoNothing_rate"] = do_nothing_count / 4

        elif phase_name == "reflect":
            log_entry["action_type"] = action.action_type if action else None
            if action and hasattr(action, 'action_type') and action.action_type == "reflect":
                log_entry["Causal_reasoning"] = action.causal_reasoning if hasattr(action, 'causal_reasoning') else {}
                log_entry["Future_inspiration"] = action.future_inspiration if hasattr(action, 'future_inspiration') else {}
                log_entry["Reflection_on_action"] = action.reflection_on_action if hasattr(action, 'reflection_on_action') else {}
            else:
                log_entry["Causal_reasoning"] = {}
                log_entry["Future_inspiration"] = {}
                log_entry["Reflection_on_action"] = {}

        append_jsonl(output_file, log_entry)


# ── Job definitions ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class DiscussJob:
    task: str
    repeat: int
    provider: str
    chat_model: str
    prompt_variant: str
    receiver_condition: str
    reflection_mode: str
    moral_type: str
    scenario: str
    contribution_level: str


def build_jobs(args) -> list[DiscussJob]:
    return [
        DiscussJob(
            task="negotiated",
            repeat=repeat,
            provider=args.provider,
            chat_model=args.chat_model,
            prompt_variant=args.prompt_variant,
            receiver_condition=args.receiver_condition,
            reflection_mode=args.reflection_mode,
            moral_type=moral_type,
            scenario=scenario,
            contribution_level=SCENARIO_MAP[scenario],
        )
        for moral_type in args.moral_types
        for scenario in args.scenarios
        for repeat in range(1, args.repeats + 1)
    ]


def write_manifest(run_dir: Path, jobs: list[DiscussJob]) -> None:
    path = safe_output_path(run_dir, "manifests", "negotiated_jobs.jsonl")
    for job in jobs:
        append_jsonl(path, asdict(job))


# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    parser = build_discuss_parser()
    args = resolve_model_args(parser.parse_args())
    run_dir = make_run_dir(args.run_id, resume=args.resume)
    jobs = build_jobs(args)
    manifest_path = safe_output_path(run_dir, "manifests", "negotiated_jobs.jsonl")
    if not args.resume or not manifest_path.exists():
        write_manifest(run_dir, jobs)
    if args.dry_run:
        print(f"DRY RUN wrote {len(jobs)} negotiated jobs to {run_dir}")
        return
    install_scr_path()
    config_dir = resolve_variant_config_dir(args.config_dir, args.prompt_variant)
    with experiment_cwd():
        for job in jobs:
            if args.resume and discuss_job_is_complete(run_dir, job):
                continue
            if args.resume:
                remove_discuss_job_rows(run_dir, job)
            run_job_with_retries(
                lambda job=job: (
                    remove_discuss_job_rows(run_dir, job),
                    run_one_discuss_job(run_dir, config_dir, job),
                ),
                job_label=f"negotiated/{job.moral_type}/{job.scenario}/repeat{job.repeat}",
                max_retries=args.job_max_retries,
                sleeper=lambda seconds: __import__("time").sleep(args.job_backoff_seconds or seconds),
            )
    print(run_dir)
