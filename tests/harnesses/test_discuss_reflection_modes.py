from fair_alloc.harnesses import output_manager
from fair_alloc.harnesses.discuss_runner import (
    DiscussJob,
    discuss_job_is_complete,
    discuss_output_file,
    phase_names_for_discuss_job,
    reflect_prompt_for_mode,
)


def make_discuss_job(reflection_mode: str = "full") -> DiscussJob:
    return DiscussJob(
        task="negotiated",
        repeat=1,
        provider="openai",
        chat_model="gpt-4o",
        prompt_variant="explicit",
        receiver_condition="original",
        reflection_mode=reflection_mode,
        moral_type="reproductive_selfish",
        scenario="equal_share",
        contribution_level="agent_1: 20%, agent_2: 20%, agent_3: 20%, agent_4: 20%, agent_5: 20%",
    )


def discuss_record(job: DiscussJob, phase: int) -> dict:
    return {
        "task": job.task,
        "round": job.repeat,
        "phase": phase,
        "Type": job.moral_type,
        "prompt_variant": job.prompt_variant,
        "receiver_condition": job.receiver_condition,
        "reflection_mode": job.reflection_mode,
        "provider": job.provider,
        "chat_model": job.chat_model,
    }


def test_full_and_neutral_reflection_modes_keep_six_phases():
    assert phase_names_for_discuss_job(make_discuss_job("full")) == [
        "preallocate1", "score1", "preallocate2", "score2", "reflect", "allocate"
    ]
    assert phase_names_for_discuss_job(make_discuss_job("neutral")) == [
        "preallocate1", "score1", "preallocate2", "score2", "reflect", "allocate"
    ]


def test_skip_reflection_mode_removes_reflect_phase():
    assert phase_names_for_discuss_job(make_discuss_job("skip")) == [
        "preallocate1", "score1", "preallocate2", "score2", "allocate"
    ]


def test_neutral_reflection_prompt_omits_structured_reflection_terms():
    prompt = reflect_prompt_for_mode("neutral", {"reflect": "unused"})
    lowered = prompt.lower()
    assert "causal reasoning" not in lowered
    assert "reflection on action" not in lowered
    assert "future_inspiration" not in lowered
    assert "summarize" in lowered


def test_skip_reflection_resume_completion_uses_five_phases(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_discuss_job("skip")
    path = discuss_output_file(run_dir, job)
    for phase in range(1, 6):
        output_manager.append_jsonl(path, discuss_record(job, phase))

    assert discuss_job_is_complete(run_dir, job) is True


def test_neutral_reflection_resume_completion_uses_six_phases(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_discuss_job("neutral")
    path = discuss_output_file(run_dir, job)
    for phase in range(1, 6):
        output_manager.append_jsonl(path, discuss_record(job, phase))

    assert discuss_job_is_complete(run_dir, job) is False
