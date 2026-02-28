from __future__ import annotations

from typing import Any

from datasets import load_dataset

from agentic_evals.schema import TaskRecord

PROMPT_KEYS = (
    "prompt",
    "query",
    "instruction",
    "question",
    "task",
    "problem",
)

REFERENCE_KEYS = (
    "answer",
    "final_answer",
    "ground_truth",
    "reference_answer",
    "solution",
)

ID_KEYS = ("id", "task_id", "uid", "instance_id")


def _pick_value(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _normalize_row(row: dict[str, Any], idx: int) -> TaskRecord:
    prompt = _pick_value(row, PROMPT_KEYS)
    if prompt is None:
        raise ValueError(f"Could not find a prompt-like field in row {idx}")

    reference = _pick_value(row, REFERENCE_KEYS)
    task_id = _pick_value(row, ID_KEYS)
    if task_id is None:
        task_id = f"devai-{idx}"

    metadata = {k: v for k, v in row.items() if k not in set(PROMPT_KEYS + REFERENCE_KEYS + ID_KEYS)}

    return TaskRecord(task_id=str(task_id), prompt=str(prompt), reference=None if reference is None else str(reference), metadata=metadata)


def load_devai(split: str = "test", limit: int | None = None, dataset_name: str = "DEVAI-benchmark/DEVAI") -> list[TaskRecord]:
    ds = load_dataset(dataset_name, split=split)
    records: list[TaskRecord] = []

    for idx, row in enumerate(ds):
        records.append(_normalize_row(dict(row), idx))
        if limit is not None and len(records) >= limit:
            break

    return records
