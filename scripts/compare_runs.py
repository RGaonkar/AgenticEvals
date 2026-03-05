"""Cross-run comparison: bar chart + consolidated CSV + per-task scores CSV.

Usage:
    python scripts/compare_runs.py

Reads all runs matching runs/devai_*/summary.json, builds:
  - runs/comparison_summary.csv   — one row per run, key aggregate metrics
  - runs/comparison_scores.csv    — one row per (run, task), all score columns
  - runs/comparison_chart.png     — grouped bar chart comparing agents
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RUNS_DIR = Path("runs")

# Canonical order and display names for known agent variants
AGENT_ORDER = [
    "echo-baseline",
    "oracle-reference",
    "openai-gpt-4o-mini",
    "openai-gpt-4o",
    "tool-gpt-4o-mini",
]

LABEL_MAP = {
    "echo-baseline": "Echo\n(baseline)",
    "oracle-reference": "Oracle\n(reference)",
    "openai-gpt-4o-mini": "GPT-4o-mini\n(single-shot)",
    "openai-gpt-4o": "GPT-4o\n(single-shot)",
    "tool-gpt-4o-mini": "GPT-4o-mini\n(tool-enabled)",
}

METRIC_COLS = [
    "avg_trajectory_score",
    "avg_factuality_score",
    "avg_exact_match",
    "avg_tool_calls",
    "avg_trajectory_steps",
]


def _load_summaries() -> pd.DataFrame:
    rows = []
    for summary_path in sorted(RUNS_DIR.glob("devai_*/summary.json")):
        s = json.loads(summary_path.read_text())
        cfg = s.get("config", {})
        agent_mode = cfg.get("agent_mode", "")
        agent_model = cfg.get("agent_model", "")
        judge_type = cfg.get("judge_type", "default")

        # Derive agent label
        if agent_mode == "echo":
            agent = "echo-baseline"
        elif agent_mode == "oracle":
            agent = "oracle-reference"
        elif agent_mode == "openai":
            agent = f"openai-{agent_model}"
        elif agent_mode == "tool":
            agent = f"tool-{agent_model}"
        elif agent_mode == "anthropic":
            agent = f"anthropic-{agent_model}"
        else:
            agent = agent_mode

        row = {
            "run_dir": summary_path.parent.name,
            "agent": agent,
            "judge_type": judge_type,
            "n": s["count"],
        }
        for col in METRIC_COLS:
            row[col] = s.get(col, 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _load_all_task_scores() -> pd.DataFrame:
    frames = []
    for results_path in sorted(RUNS_DIR.glob("devai_*/results.jsonl")):
        run_dir = results_path.parent.name
        summary_path = results_path.parent / "summary.json"
        cfg = json.loads(summary_path.read_text()).get("config", {})
        agent_mode = cfg.get("agent_mode", "")
        agent_model = cfg.get("agent_model", "")
        if agent_mode == "echo":
            agent = "echo-baseline"
        elif agent_mode == "oracle":
            agent = "oracle-reference"
        elif agent_mode == "openai":
            agent = f"openai-{agent_model}"
        elif agent_mode == "tool":
            agent = f"tool-{agent_model}"
        else:
            agent = agent_mode

        task_rows = []
        with results_path.open() as f:
            for line in f:
                d = json.loads(line)
                task_rows.append({
                    "run_dir": run_dir,
                    "agent": agent,
                    "task_id": d["task_id"],
                    "trajectory_score": d.get("trajectory_score", 0.0),
                    "factuality_score": d.get("factuality_score", 0.0),
                    "exact_match": d.get("exact_match", 0.0),
                    "tool_calls": d.get("tool_calls", 0),
                    "trajectory_steps": d.get("trajectory_steps", 0),
                    "judge_key": d.get("judge_key", ""),
                })
        frames.append(pd.DataFrame(task_rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _keep_latest_per_agent(df: pd.DataFrame) -> pd.DataFrame:
    """When multiple runs exist for the same agent, keep only the most recent."""
    return (
        df.sort_values("run_dir", ascending=False)
        .drop_duplicates(subset=["agent"])
        .sort_values(
            "agent",
            key=lambda s: s.map(
                lambda a: AGENT_ORDER.index(a) if a in AGENT_ORDER else 99
            ),
        )
        .reset_index(drop=True)
    )


def _build_comparison_chart(df: pd.DataFrame, out: Path) -> None:
    metrics = [
        ("avg_trajectory_score", "Trajectory Score\n(AgentEvals judge)", "#4e79a7"),
        ("avg_factuality_score", "Factuality Score\n(vs reference)", "#f28e2b"),
        ("avg_exact_match", "Exact Match\n(normalized text)", "#59a14f"),
    ]

    n_agents = len(df)
    n_metrics = len(metrics)
    group_width = 0.75
    bar_w = group_width / n_metrics
    x = np.arange(n_agents)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(
        "DEVAI Benchmark — Agent Comparison (n=55 tasks)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    # Left panel: score bar chart
    ax = axes[0]
    for i, (col, label, color) in enumerate(metrics):
        vals = df[col].tolist()
        offsets = (i - n_metrics / 2 + 0.5) * bar_w
        bars = ax.bar(x + offsets, vals, width=bar_w * 0.9, label=label, color=color, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            if v > 0.02:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )

    labels = [LABEL_MAP.get(a, a) for a in df["agent"]]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (0–1)", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.set_title("Score Metrics", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--", alpha=0.5)

    # Right panel: tool calls and trajectory steps
    ax2 = axes[1]
    w = 0.35
    b1 = ax2.bar(x - w / 2, df["avg_tool_calls"], width=w, label="Avg tool calls", color="#76b7b2", alpha=0.85, edgecolor="white")
    b2 = ax2.bar(x + w / 2, df["avg_trajectory_steps"], width=w, label="Avg trajectory steps", color="#edc948", alpha=0.85, edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.05,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.set_title("Tool Use & Trajectory Length", fontsize=11)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison chart saved: {out}")


def _build_trajectory_score_distribution(task_df: pd.DataFrame, out: Path) -> None:
    """Box plot of per-task trajectory scores across agents."""
    agents_present = [a for a in AGENT_ORDER if a in task_df["agent"].unique()]
    data = [task_df[task_df["agent"] == a]["trajectory_score"].tolist() for a in agents_present]
    labels = [LABEL_MAP.get(a, a) for a in agents_present]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False, vert=True)
    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Trajectory Score", fontsize=11)
    ax.set_title("Per-task Trajectory Score Distribution (DEVAI, n=55)", fontsize=12, fontweight="bold")
    ax.set_ylim(-0.05, 1.1)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Distribution chart saved: {out}")


def main() -> None:
    df_all = _load_summaries()
    df = _keep_latest_per_agent(df_all)

    # Save consolidated summary CSV
    summary_csv = RUNS_DIR / "comparison_summary.csv"
    df.to_csv(summary_csv, index=False)
    print(f"Summary CSV: {summary_csv}")

    # Save per-task scores CSV
    task_df = _load_all_task_scores()
    # Keep only latest run per agent
    latest_runs = df.set_index("agent")["run_dir"].to_dict()
    task_df = task_df[task_df.apply(lambda r: latest_runs.get(r["agent"]) == r["run_dir"], axis=1)]
    scores_csv = RUNS_DIR / "comparison_scores.csv"
    task_df.to_csv(scores_csv, index=False)
    print(f"Per-task scores CSV: {scores_csv}")

    # Print table
    print("\n=== DEVAI Benchmark Results (n=55 tasks) ===")
    print(f"{'Agent':<25} {'n':>4}  {'traj':>6}  {'fact':>6}  {'em':>6}  {'tool_calls':>10}  {'steps':>6}")
    print("-" * 78)
    for _, row in df.iterrows():
        print(
            f"{row['agent']:<25} {int(row['n']):>4}  {row['avg_trajectory_score']:>6.3f}  "
            f"{row['avg_factuality_score']:>6.3f}  {row['avg_exact_match']:>6.3f}  "
            f"{row['avg_tool_calls']:>10.2f}  {row['avg_trajectory_steps']:>6.1f}"
        )

    # For charts use only the 5 canonical agents (skip stale/failed preliminary runs)
    df_chart = df[df["agent"].isin(AGENT_ORDER) & (df["n"] > 0)].copy()
    df_chart = df_chart.sort_values(
        "agent",
        key=lambda s: s.map(lambda a: AGENT_ORDER.index(a) if a in AGENT_ORDER else 99),
    ).reset_index(drop=True)

    # Charts
    _build_comparison_chart(df_chart, RUNS_DIR / "comparison_chart.png")
    if not task_df.empty:
        task_df_chart = task_df[task_df["agent"].isin(AGENT_ORDER)]
        _build_trajectory_score_distribution(task_df_chart, RUNS_DIR / "comparison_distribution.png")


if __name__ == "__main__":
    main()
