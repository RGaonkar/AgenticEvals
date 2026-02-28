from __future__ import annotations

from agentic_evals.datasets.browsecomp import load_browsecomp
from agentic_evals.datasets.devai import load_devai
from agentic_evals.schema import TaskRecord


def load_tasks(
    dataset: str,
    split: str,
    limit: int,
    dataset_name: str | None = None,
    decrypt_browsecomp: bool = False,
) -> list[TaskRecord]:
    normalized = dataset.strip().lower()
    if normalized == "devai":
        name = dataset_name or "DEVAI-benchmark/DEVAI"
        return load_devai(split=split, limit=limit, dataset_name=name)
    if normalized == "browsecomp":
        name = dataset_name or "openai/BrowseCompLongContext"
        return load_browsecomp(
            split=split,
            limit=limit,
            dataset_name=name,
            decrypt_obfuscated=decrypt_browsecomp,
        )
    raise ValueError("Unknown dataset. Use one of: devai, browsecomp")
