from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import print

from agentic_evals.pipeline import RunConfig, build_report, run_experiment

app = typer.Typer(help="Agentic evaluator — trajectory-aware LLM evaluation framework")


@app.command()
def run(
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to a YAML config file (configs/experiment.*.yaml). CLI flags override file values.",
        exists=False,
    ),
    dataset: str = typer.Option("devai", help="Benchmark name: devai | browsecomp"),
    dataset_name: Optional[str] = typer.Option(
        None, help="HuggingFace dataset identifier. Uses dataset-specific default if omitted."
    ),
    split: str = typer.Option("test", help="Dataset split."),
    limit: int = typer.Option(20, help="Number of tasks to evaluate."),
    decrypt_browsecomp: bool = typer.Option(
        False, help="Attempt canary-based decryption for obfuscated BrowseComp fields."
    ),
    redact_dataset_text: bool = typer.Option(
        False, help="Replace prompt/reference with redacted placeholder in output files."
    ),
    redact_trajectory: bool = typer.Option(
        False, help="Replace trajectory message text with redacted placeholder in output files."
    ),
    agent_mode: str = typer.Option(
        "openai",
        help="Agent runner: echo | oracle | openai | anthropic | tool",
    ),
    agent_model: str = typer.Option(
        "gpt-4o-mini",
        help=(
            "Model for the agent runner. "
            "OpenAI examples: gpt-4o, gpt-4o-mini. "
            "Anthropic examples: claude-sonnet-4-6, claude-opus-4-6."
        ),
    ),
    judge_model: str = typer.Option("gpt-4o-mini", help="OpenAI model used by the judges."),
    judge_type: str = typer.Option(
        "default",
        help="Judge variant: default (AgentEvals + factuality) | custom (configurable prompt) | pairwise",
    ),
    outdir: str = typer.Option("runs", help="Output root directory."),
) -> None:
    """Run an evaluation experiment and save results to OUTDIR."""
    # Load YAML base config if supplied
    base: dict = {}
    if config_file is not None:
        import yaml  # type: ignore[import-untyped]

        base = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}

    config = RunConfig(
        dataset=base.get("dataset", dataset),
        dataset_name=base.get("dataset_name", dataset_name),
        split=base.get("split", split),
        limit=base.get("limit", limit),
        decrypt_browsecomp=base.get("decrypt_browsecomp", decrypt_browsecomp),
        redact_dataset_text=base.get("redact_dataset_text", redact_dataset_text),
        redact_trajectory=base.get("redact_trajectory", redact_trajectory),
        agent_mode=base.get("agent_mode", agent_mode),
        agent_model=base.get("agent_model", agent_model),
        judge_model=base.get("judge_model", judge_model),
        judge_type=base.get("judge_type", judge_type),
        outdir=base.get("outdir", outdir),
    )
    run_dir = run_experiment(config)
    print(f"[green]Run complete:[/green] {run_dir}")


@app.command()
def report(run_dir: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Generate a histogram report PNG from a completed run directory."""
    image = build_report(run_dir)
    print(f"[green]Report image:[/green] {image}")


@app.command()
def summary(run_dir: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Print aggregate metrics for a completed run."""
    data = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    app()
