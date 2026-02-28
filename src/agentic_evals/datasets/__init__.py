"""Dataset adapters."""

__all__ = ["load_tasks"]


def load_tasks(*args, **kwargs):
    from agentic_evals.datasets.loader import load_tasks as _load_tasks

    return _load_tasks(*args, **kwargs)
