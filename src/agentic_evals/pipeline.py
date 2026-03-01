from __future__ import annotations

import json
import hashlib
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

logger = logging.getLogger(__name__)

from agentic_evals.schema import TraceStep


@dataclass
class RunConfig:
    dataset: str = "devai"
    dataset_name: str | None = None
    split: str = "test"
    limit: int = 20
    decrypt_browsecomp: bool = False
    redact_dataset_text: bool = False
    redact_trajectory: bool = False
    agent_mode: str = "openai"
    agent_model: str = "gpt-4o-mini"
    agent_max_turns: int = 6
    agent_confidence_threshold: float = 0.8
    judge_model: str = "gpt-4o-mini"
    judge_type: str = "default"   # default | custom | pairwise
    outdir: str = "runs"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _final_answer(trajectory: list[TraceStep]) -> str:
    for step in reversed(trajectory):
        if step.role == "assistant":
            return step.message_text()
    return ""


def _exact_match(a: str, b: str | None) -> float:
    if b is None:
        return 0.0
    def normalize(x: str) -> str:
        return " ".join(x.lower().strip().split())
    return 1.0 if normalize(a) == normalize(b) else 0.0


def _redact_text(text: str | None) -> str | None:
    if text is None:
        return None
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"<redacted len={len(text)} sha256={digest}>"


def _redact_trajectory_steps(trajectory: list[TraceStep]) -> list[dict[str, Any]]:
    redacted = []
    for step in trajectory:
        item = step.model_dump()
        item["content"] = _redact_text(item.get("content"))
        item["text"] = _redact_text(item.get("text"))
        redacted.append(item)
    return redacted


def _build_judges(config: RunConfig):
    from agentic_evals.judges.trajectory import (
        CustomPromptJudge,
        FactualityJudge,
        TrajectoryJudge,
    )

    factuality_judge = FactualityJudge(model=config.judge_model)

    if config.judge_type == "custom":
        primary_judge = CustomPromptJudge(model=config.judge_model)
    elif config.judge_type in ("default", "trajectory"):
        primary_judge = TrajectoryJudge(model=config.judge_model)
    elif config.judge_type == "pairwise":
        raise ValueError(
            "judge_type='pairwise' is only available via the Python API (PairwiseJudge.compare). "
            "Use 'default' or 'custom' for CLI runs."
        )
    else:
        raise ValueError(
            f"Unknown judge_type {config.judge_type!r}. Use one of: default, custom, pairwise"
        )

    return primary_judge, factuality_judge


def run_experiment(config: RunConfig) -> Path:
    import pandas as pd

    from agentic_evals.agents.runner import build_runner
    from agentic_evals.datasets.loader import load_tasks

    tasks = load_tasks(
        dataset=config.dataset,
        split=config.split,
        limit=config.limit,
        dataset_name=config.dataset_name,
        decrypt_browsecomp=config.decrypt_browsecomp,
    )
    from agentic_evals.agents.runner import ToolEnabledRunner

    runner = build_runner(config.agent_mode, config.agent_model)
    if isinstance(runner, ToolEnabledRunner):
        runner.max_turns = config.agent_max_turns
        runner.confidence_threshold = config.agent_confidence_threshold
    primary_judge, factuality_judge = _build_judges(config)

    auto_redact = config.dataset.lower().strip() == "browsecomp"
    redact_dataset_text = config.redact_dataset_text or auto_redact
    redact_trajectory = config.redact_trajectory or auto_redact

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config.outdir) / f"{config.dataset}_{config.agent_mode}_{stamp}"

    rows: list[dict[str, Any]] = []
    for task in tasks:
        try:
            trajectory = runner.run(task)
            trj = primary_judge.evaluate(trajectory=trajectory, reference=task.reference)
            factuality = factuality_judge.evaluate(trajectory=trajectory, reference=task.reference)
            final = _final_answer(trajectory)

            row = {
                "task_id": task.task_id,
                "agent": runner.name,
                "prompt": _redact_text(task.prompt) if redact_dataset_text else task.prompt,
                "reference": _redact_text(task.reference) if redact_dataset_text else task.reference,
                "prediction": final,
                "judge_key": trj.get("key", ""),
                "trajectory_score": float(trj.get("score", 0.0)),
                "trajectory_comment": trj.get("comment", ""),
                "factuality_score": float(factuality.get("score", 0.0)),
                "factuality_comment": factuality.get("comment", ""),
                "factuality_verdict": factuality.get("verdict", ""),
                "exact_match": _exact_match(final, task.reference),
                "tool_calls": sum(len(s.tool_calls) for s in trajectory),
                "trajectory_steps": len(trajectory),
                "trajectory": (
                    _redact_trajectory_steps(trajectory)
                    if redact_trajectory
                    else [step.model_dump() for step in trajectory]
                ),
            }
            rows.append(row)
        except Exception as exc:
            logger.error("Task %s failed, skipping: %s", task.task_id, exc)

    _ensure_dir(run_dir)

    jsonl_path = run_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = {
        "count": len(rows),
        "avg_trajectory_score": mean(r["trajectory_score"] for r in rows) if rows else 0.0,
        "avg_factuality_score": mean(r["factuality_score"] for r in rows) if rows else 0.0,
        "avg_exact_match": mean(r["exact_match"] for r in rows) if rows else 0.0,
        "avg_tool_calls": mean(r["tool_calls"] for r in rows) if rows else 0.0,
        "avg_trajectory_steps": mean(r["trajectory_steps"] for r in rows) if rows else 0.0,
        "config": asdict(config),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    df = pd.DataFrame(rows)
    df.drop(columns=["trajectory"], errors="ignore").to_csv(run_dir / "results.csv", index=False)
    return run_dir


def build_report(run_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(run_dir / "results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, col, title in [
        (axes[0], "trajectory_score", "Trajectory Score"),
        (axes[1], "factuality_score", "Factuality Score"),
        (axes[2], "exact_match", "Exact Match"),
    ]:
        if col in df.columns:
            ax.hist(df[col], bins=10, edgecolor="black", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("score")
        ax.set_ylabel("count")

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        fig.suptitle(
            f"n={summary['count']} | "
            f"traj={summary['avg_trajectory_score']:.2f} | "
            f"fact={summary['avg_factuality_score']:.2f} | "
            f"em={summary['avg_exact_match']:.2f}",
            fontsize=10,
        )

    plt.tight_layout()
    out = run_dir / "report.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
