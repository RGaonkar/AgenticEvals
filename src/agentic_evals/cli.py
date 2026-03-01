from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich import print

from agentic_evals.pipeline import RunConfig, build_report, run_experiment

app = typer.Typer(help="Agentic evaluator — trajectory-aware LLM evaluation framework")


@app.command()
def run(
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to a YAML config file (configs/experiment.*.yaml). CLI flags override file values.",
        exists=True,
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
    # Load YAML base config if supplied.
    # Precedence: explicit CLI flag > YAML value > built-in default.
    # A CLI flag is considered "explicit" when it differs from its Typer default.
    base: dict = {}
    if config_file is not None:
        import yaml  # type: ignore[import-untyped]

        raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise typer.BadParameter(f"YAML config must be a mapping, got {type(raw).__name__}")
        base = raw

    def _resolve(cli_val: Any, key: str, default: Any) -> Any:
        """Return cli_val when explicitly set, otherwise fall back to YAML then default."""
        if cli_val != default:
            return cli_val
        return base.get(key, default)

    config = RunConfig(
        dataset=_resolve(dataset, "dataset", "devai"),
        dataset_name=_resolve(dataset_name, "dataset_name", None),
        split=_resolve(split, "split", "test"),
        limit=_resolve(limit, "limit", 20),
        decrypt_browsecomp=_resolve(decrypt_browsecomp, "decrypt_browsecomp", False),
        redact_dataset_text=_resolve(redact_dataset_text, "redact_dataset_text", False),
        redact_trajectory=_resolve(redact_trajectory, "redact_trajectory", False),
        agent_mode=_resolve(agent_mode, "agent_mode", "openai"),
        agent_model=_resolve(agent_model, "agent_model", "gpt-4o-mini"),
        judge_model=_resolve(judge_model, "judge_model", "gpt-4o-mini"),
        judge_type=_resolve(judge_type, "judge_type", "default"),
        outdir=_resolve(outdir, "outdir", "runs"),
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
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise typer.BadParameter(f"summary.json not found in {run_dir}. Has the run completed?")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    app()
