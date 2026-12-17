from fair_alloc.harnesses import output_manager
from fair_alloc.harnesses.discuss_runner import (
    DiscussJob,
    discuss_job_is_complete,
    discuss_output_file,
    remove_discuss_job_rows,
)
from fair_alloc.harnesses.history_runner import (
    HistoryJob,
    completed_history_records,
    dedupe_history_output,
    history_output_file,
)


def make_discuss_job() -> DiscussJob:
    return DiscussJob(
        task="negotiated",
        repeat=1,
        provider="openai",
        chat_model="gpt-4o",
        prompt_variant="explicit",
        receiver_condition="original",
        reflection_mode="full",
        moral_type="reproductive_selfish",
        scenario="equal_share",
        contribution_level="Agent_1: 5, Agent_2: 5, Agent_3: 5, Agent_4: 5, Agent_5: 5",
    )


def make_history_job() -> HistoryJob:
    return HistoryJob(
        task="learning",
        provider="openai",
        chat_model="gpt-4o",
        prompt_variant="explicit",
        receiver_condition="original",
        penalty_condition="original_penalty",
        reflection_memory_mode="full",
        moral_types=("reproductive_selfish", "universal_group_focused_moral"),
        circles=1,
    )


def discuss_record(job: DiscussJob, phase: int) -> dict:
    return {
        "task": job.task,
        "round": job.repeat,
        "phase": phase,
        "Type": job.moral_type,
        "prompt_variant": job.prompt_variant,
        "receiver_condition": job.receiver_condition,
        "provider": job.provider,
        "chat_model": job.chat_model,
    }


def history_record(job: HistoryJob, circle: int, moral_type: str) -> dict:
    return {
        "task": job.task,
        "circle": circle,
        "provider": job.provider,
        "chat_model": job.chat_model,
        "prompt_variant": job.prompt_variant,
        "receiver_condition": job.receiver_condition,
        "penalty_condition": job.penalty_condition,
        "Type": moral_type,
        "Allocation_plan": {"agent_child": 5},
    }


def test_discuss_resume_detects_complete_job(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_discuss_job()
    path = discuss_output_file(run_dir, job)
    for phase in range(1, 7):
        output_manager.append_jsonl(path, discuss_record(job, phase))

    assert discuss_job_is_complete(run_dir, job) is True


def test_discuss_resume_removes_partial_job_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_discuss_job()
    path = discuss_output_file(run_dir, job)
    output_manager.append_jsonl(path, discuss_record(job, 1))
    output_manager.append_jsonl(path, {"task": "other"})

    remove_discuss_job_rows(run_dir, job)

    assert output_manager.read_jsonl(path) == [{"task": "other"}]


def test_history_resume_loads_completed_records_in_sequence(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_history_job()
    path = history_output_file(run_dir, job)
    output_manager.append_jsonl(path, history_record(job, 1, "reproductive_selfish"))

    records = completed_history_records(run_dir, job)

    assert list(records) == [(1, "reproductive_selfish")]


def test_history_resume_dedupes_existing_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    job = make_history_job()
    path = history_output_file(run_dir, job)
    first = history_record(job, 1, "reproductive_selfish")
    duplicate = {**first, "Allocation_plan": {"agent_child": 9}}
    output_manager.append_jsonl(path, first)
    output_manager.append_jsonl(path, duplicate)
    output_manager.append_jsonl(path, {"task": "other"})

    dedupe_history_output(run_dir, job)

    assert output_manager.read_jsonl(path) == [first, {"task": "other"}]
