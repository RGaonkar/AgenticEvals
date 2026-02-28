from __future__ import annotations

import base64
import hashlib
from typing import Any

from agentic_evals.schema import TaskRecord

PROMPT_KEYS = ("prompt", "problem", "question", "query", "instruction", "task")
REFERENCE_KEYS = ("answer", "final_answer", "ground_truth", "solution")
ID_KEYS = ("id", "task_id", "uid", "instance_id")


def _pick_value(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _derive_key(canary: str) -> bytes:
    return hashlib.sha256(canary.encode("utf-8")).digest()


def _xor_bytes(data: bytes, key: bytes) -> bytes:
    return bytes(byte ^ key[idx % len(key)] for idx, byte in enumerate(data))


def decrypt_with_canary(obfuscated_b64: str, canary: str) -> str:
    encrypted_bytes = base64.b64decode(obfuscated_b64)
    decrypted = _xor_bytes(encrypted_bytes, _derive_key(canary))
    return decrypted.decode("utf-8")


def maybe_decrypt_text(text: Any, canary: str | None, decrypt_obfuscated: bool) -> Any:
    if not decrypt_obfuscated or not isinstance(text, str) or not canary:
        return text

    try:
        return decrypt_with_canary(text, canary)
    except Exception:
        return text


def _normalize_row(row: dict[str, Any], idx: int, decrypt_obfuscated: bool) -> TaskRecord:
    canary = row.get("canary") or row.get("canary_string") or row.get("canary_guid")
    prompt = _pick_value(row, PROMPT_KEYS)
    reference = _pick_value(row, REFERENCE_KEYS)

    prompt = maybe_decrypt_text(prompt, canary, decrypt_obfuscated)
    reference = maybe_decrypt_text(reference, canary, decrypt_obfuscated)

    if prompt is None:
        raise ValueError(f"Could not find a prompt-like field in row {idx}")

    task_id = _pick_value(row, ID_KEYS) or f"browsecomp-{idx}"
    metadata = {k: v for k, v in row.items() if k not in set(PROMPT_KEYS + REFERENCE_KEYS + ID_KEYS)}
    return TaskRecord(
        task_id=str(task_id),
        prompt=str(prompt),
        reference=None if reference is None else str(reference),
        metadata=metadata,
    )


def load_browsecomp(
    split: str = "test",
    limit: int | None = None,
    dataset_name: str = "openai/BrowseCompLongContext",
    decrypt_obfuscated: bool = False,
) -> list[TaskRecord]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    records: list[TaskRecord] = []
    for idx, row in enumerate(ds):
        records.append(_normalize_row(dict(row), idx, decrypt_obfuscated=decrypt_obfuscated))
        if limit is not None and len(records) >= limit:
            break
    return records
