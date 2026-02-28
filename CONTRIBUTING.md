# Contributing

Contributions are welcome. This document covers the practical steps.

## Setup

```bash
git clone https://github.com/RGaonkar/AgenticEvals.git
cd agenticEvals
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in your API keys
```

## Running tests

```bash
pytest
```

All tests must pass before opening a pull request. Tests that require live API
calls should be skipped by default (use `pytest.mark.skipif` guarded by env
var presence).

## Adding a new runner

1. Subclass `BaseRunner` in `src/agentic_evals/agents/runner.py`.
2. Implement `run(self, task: TaskRecord) -> list[TraceStep]`.
3. Register the new mode string in `build_runner`.
4. Add a unit test in `tests/`.

## Adding a new dataset

1. Create `src/agentic_evals/datasets/<name>.py` with a `load_<name>` function
   returning `list[TaskRecord]`.
2. Register the dataset key in `src/agentic_evals/datasets/loader.py`.
3. Add a YAML config in `configs/experiment.<name>.yaml`.

## Adding a new judge

1. Create a class in `src/agentic_evals/judges/trajectory.py` with an
   `evaluate(trajectory, reference) -> dict` method returning at minimum
   `{score: float, comment: str}`.
2. Wire it up in `pipeline._build_judges` behind a new `judge_type` string.

## Code style

- Python 3.10+, type-annotated, no `Any` unless necessary.
- `from __future__ import annotations` at the top of every module.
- Keep functions short; prefer composition over inheritance.
- No external formatting tools are enforced — just be consistent with the
  surrounding code.

## Pull request checklist

- [ ] `pytest` passes locally
- [ ] New behaviour is covered by at least one test
- [ ] Public functions have a one-line docstring
- [ ] `CHANGELOG.md` entry added (create the file if it does not exist)
