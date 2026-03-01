from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
        # Fall back to the "name" field which DEVAI uses as a task title
        prompt = row.get("name") or f"Task {idx}"

    reference = _pick_value(row, REFERENCE_KEYS)
    task_id = _pick_value(row, ID_KEYS)
    if task_id is None:
        task_id = f"devai-{idx}"

    metadata = {k: v for k, v in row.items() if k not in set(PROMPT_KEYS + REFERENCE_KEYS + ID_KEYS)}

    return TaskRecord(
        task_id=str(task_id),
        prompt=str(prompt),
        reference=None if reference is None else str(reference),
        metadata=metadata,
    )


def load_devai(
    split: str = "test",
    limit: int | None = None,
    dataset_name: str = "DEVAI-benchmark/DEVAI",
) -> list[TaskRecord]:
    """Load DEVAI tasks by downloading the raw JSON files via huggingface_hub.

    Uses snapshot_download to bypass the datasets schema validator, which
    rejects the DEVAI dataset's null-typed 'satisfied' fields.
    """
    from huggingface_hub import snapshot_download

    cache_dir = Path(snapshot_download(repo_id=dataset_name, repo_type="dataset"))

    # DEVAI stores tasks as individual JSON files under instances/
    instances_dir = cache_dir / "instances"
    if not instances_dir.exists():
        # Fallback: look for any .json files in the root
        json_files = sorted(cache_dir.glob("*.json"))
    else:
        json_files = sorted(instances_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No JSON task files found in {cache_dir}")

    records: list[TaskRecord] = []
    for idx, path in enumerate(json_files):
        row = json.loads(path.read_text(encoding="utf-8"))
        records.append(_normalize_row(row, idx))
        if limit is not None and len(records) >= limit:
            break

    return records
