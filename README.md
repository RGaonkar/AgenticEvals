# agentic-evals

[![CI](https://github.com/RGaonkar/AgenticEvals/actions/workflows/ci.yml/badge.svg)](https://github.com/RGaonkar/AgenticEvals/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Trajectory-aware agentic evaluation for LLM-based workflows.**

Most evaluation frameworks score only the final answer.  Agents don't just
produce answers — they produce *trajectories*: sequences of reasoning steps,
tool calls, and intermediate conclusions.  This repo gives you an end-to-end
evaluator that judges both *process* and *outcome*, runnable against two hard
public benchmarks out of the box.

---

## What it does

```
DATASET          AGENT RUNNER          TRAJECTORY              JUDGES
─────────────    ──────────────────    ─────────────────────   ──────────────────────
DEVAI        ──► openai-single-shot ──► [user]                ──► TrajectoryJudge
BrowseComp   ──► anthropic-*        ──► [assistant]           ──► FactualityJudge
             ──► openai-tool-enabled──► [tool: web_search]    ──► CustomPromptJudge
             ──► echo-baseline      ──► [assistant]           ──► (pairwise A/B)
             ──► oracle-reference   ──► [assistant]
                                         ▼
                                    results.jsonl
                                    results.csv
                                    summary.json
                                    report.png
```

---

## Supported datasets

| Dataset | HuggingFace ID | Description |
|---------|---------------|-------------|
| `devai` | `DEVAI-benchmark/DEVAI` | Requirement-rich coding tasks with process-level scoring |
| `browsecomp` | `openai/BrowseCompLongContext` | Hard long-context web-browsing questions |

---

## Supported runners

| Mode | Flag | Notes |
|------|------|-------|
| OpenAI single-shot | `--agent-mode openai` | Any `gpt-*` model |
| Anthropic single-shot | `--agent-mode anthropic` | `claude-sonnet-4-6`, `claude-opus-4-6`, `claude-haiku-4-5-20251001` |
| Tool-enabled (multi-turn) | `--agent-mode tool` | Function-calling agent with `web_search`, `read_page`, `extract_facts` |
| Echo baseline | `--agent-mode echo` | Always declines; weak lower bound |
| Oracle | `--agent-mode oracle` | Returns reference answer; perfect upper bound for sanity checks |

---

## Supported judges

| Type | Flag | Notes |
|------|------|-------|
| Default (AgentEvals) | `--judge-type default` | Uses `agentevals` trajectory LLM judge; falls back to exact-match |
| Custom prompt | `--judge-type custom` | Fully configurable system + user prompt templates |
| Pairwise A/B | Python API | `PairwiseJudge.compare(traj_a, traj_b)` — no CLI flag needed |

---

## Quickstart

```bash
git clone https://github.com/RGaonkar/AgenticEvals.git
cd agenticEvals
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # add your API keys
```

### Run on DEVAI (OpenAI)

```bash
agentic-evals run \
  --dataset devai \
  --limit 20 \
  --agent-mode openai \
  --agent-model gpt-4o-mini \
  --judge-model gpt-4o-mini
```

### Run on DEVAI (Claude)

```bash
agentic-evals run \
  --dataset devai \
  --limit 20 \
  --agent-mode anthropic \
  --agent-model claude-sonnet-4-6 \
  --judge-model gpt-4o-mini
```

### Run with tool-enabled agent

```bash
agentic-evals run \
  --dataset devai \
  --limit 20 \
  --agent-mode tool \
  --agent-model gpt-4o \
  --judge-type custom
```

### Run on BrowseComp

```bash
agentic-evals run \
  --dataset browsecomp \
  --dataset-name openai/BrowseCompLongContext \
  --limit 20 \
  --agent-mode openai \
  --agent-model gpt-4o-mini
```

> BrowseComp runs auto-redact prompt, reference, and trajectory text in all
> output artifacts to protect benchmark integrity.

### Load from YAML config

```bash
agentic-evals run --config configs/experiment.browsecomp.yaml
```

### Generate report and view summary

```bash
agentic-evals report  runs/<run_dir>
agentic-evals summary runs/<run_dir>
```

---

## Output artifacts

Each run creates a timestamped directory `runs/{dataset}_{agent}_{timestamp}/`:

| File | Contents |
|------|----------|
| `results.jsonl` | One JSON record per task: prompt, reference, prediction, trajectory, all scores |
| `results.csv` | Tabular view (same columns, no trajectory blob) |
| `summary.json` | Aggregate metrics: avg trajectory score, factuality score, exact match, tool calls |
| `report.png` | Histogram of trajectory score, factuality score, and exact match |

### Example summary

```json
{
  "count": 20,
  "avg_trajectory_score": 0.72,
  "avg_factuality_score": 0.81,
  "avg_exact_match": 0.45,
  "avg_tool_calls": 2.4,
  "avg_trajectory_steps": 5.1,
  "config": { "agent_mode": "tool", "agent_model": "gpt-4o", ... }
}
```

---

## Using judges programmatically

```python
from agentic_evals.judges.trajectory import (
    CustomPromptJudge,
    FactualityJudge,
    PairwiseJudge,
    TrajectoryJudge,
)
from agentic_evals.judges.prompts import TRAJECTORY_ACCURACY_SYSTEM, TRAJECTORY_ACCURACY_USER

# Default trajectory judge (AgentEvals-backed)
judge = TrajectoryJudge(model="gpt-4o-mini")
result = judge.evaluate(trajectory=steps, reference="Paris")
# {"key": "trajectory_accuracy", "score": 0.9, "comment": "..."}

# Custom prompt judge — swap in your own rubric
custom = CustomPromptJudge(
    model="gpt-4o",
    system_prompt=TRAJECTORY_ACCURACY_SYSTEM,
    user_prompt=TRAJECTORY_ACCURACY_USER,
)
result = custom.evaluate(trajectory=steps, reference="Paris")

# Pairwise judge — no reference needed, compare agent versions head-to-head
pairwise = PairwiseJudge(model="gpt-4o-mini")
comparison = pairwise.compare(trajectory_a=steps_v1, trajectory_b=steps_v2)
# {"winner": "B", "score_a": 0.6, "score_b": 0.85, "comment": "..."}
```

---

## CLI reference

```
agentic-evals run [OPTIONS]

  --config PATH            YAML config file (overridable by individual flags)
  --dataset TEXT           devai | browsecomp
  --dataset-name TEXT      HuggingFace dataset ID
  --split TEXT             Dataset split [default: test]
  --limit INT              Tasks to evaluate [default: 20]
  --agent-mode TEXT        echo | oracle | openai | anthropic | tool
  --agent-model TEXT       Model name for the runner
  --judge-model TEXT       OpenAI model for judges
  --judge-type TEXT        default | custom
  --decrypt-browsecomp     Enable canary-based decryption
  --redact-dataset-text    Replace prompt/reference with hash placeholder
  --redact-trajectory      Replace trajectory messages with hash placeholder
  --outdir TEXT            Output root directory [default: runs]

agentic-evals report RUN_DIR
agentic-evals summary RUN_DIR
```

---

## Project structure

```
src/agentic_evals/
├── __init__.py
├── cli.py                  Typer CLI — run, report, summary commands
├── pipeline.py             Core orchestration: load → run → judge → export
├── schema.py               Pydantic models: TraceStep, TaskRecord, EvalResult
├── agents/
│   ├── __init__.py
│   └── runner.py           BaseRunner + Echo, Oracle, OpenAI, Anthropic, ToolEnabled
├── judges/
│   ├── __init__.py
│   ├── prompts.py          Configurable prompt templates for all judge types
│   └── trajectory.py       TrajectoryJudge, FactualityJudge, CustomPromptJudge, PairwiseJudge
└── datasets/
    ├── __init__.py
    ├── loader.py            Dataset dispatcher
    ├── devai.py             DEVAI-benchmark/DEVAI loader
    └── browsecomp.py        openai/BrowseCompLongContext loader with canary decryption
```

---

## Notes on judge behaviour

- **TrajectoryJudge** first attempts `agentevals.trajectory.llm.create_trajectory_llm_as_judge`.
  If the library is unavailable or the call fails, it degrades gracefully to exact-match.
- **FactualityJudge** uses an OpenAI model with structured rubric scoring (1.0 / 0.75 / 0.5 / 0.25 / 0.0).
- **CustomPromptJudge** uses the templates in `judges/prompts.py` by default. Override
  `system_prompt` and `user_prompt` to inject your own evaluation criteria.
- **PairwiseJudge** is Python-API only — it's designed for offline A/B experiments
  comparing two agent checkpoints on the same task set.

---

## Suggested extensions

1. Plug in real tool implementations in `runner.py` (`_stub_tool_result` → real search/browser API).
2. Add a `StreamlitApp` or W&B integration to push `summary.json` to a live dashboard.
3. Add DAG-level requirement scoring from DEVAI annotations.
4. Add an Anthropic-backed judge (Claude as judge) via `CustomPromptJudge` + Anthropic client.
5. Add batch parallelism (`asyncio` or `ThreadPoolExecutor`) for high-volume runs.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
