from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from agentic_evals.schema import TraceStep

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _safe_format(template: str, **kwargs: str) -> str:
    """Substitute {key} placeholders using direct string replacement.

    Unlike str.format(), this is safe when values contain literal braces
    (e.g. JSON snippets, code, math) because it never invokes Python's
    format engine on the substituted values.
    """
    result = template
    for key, value in kwargs.items():
        result = result.replace(f"{{{key}}}", str(value))
    return result


def _format_trajectory(trajectory: list[TraceStep]) -> str:
    """Render a trajectory as a human-readable string for use in judge prompts."""
    lines: list[str] = []
    for step in trajectory:
        role = step.role.upper()
        text = step.message_text()
        if step.tool_calls:
            calls = ", ".join(
                f"{tc.function}({json.dumps(tc.args)})" for tc in step.tool_calls
            )
            lines.append(f"[{role}] {text}\n  tool_calls: {calls}")
        else:
            lines.append(f"[{role}] {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# AgentEvals-backed trajectory judge (primary, with graceful fallback)
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryJudge:
    """Wraps AgentEvals' trajectory LLM judge; falls back to exact-match if unavailable."""

    model: str = "gpt-4o-mini"

    def __post_init__(self) -> None:
        self._judge = self._try_build_agentevals_judge()

    def _try_build_agentevals_judge(self) -> Any:
        try:
            from agentevals.trajectory.llm import (
                TRAJECTORY_ACCURACY_PROMPT,
                create_trajectory_llm_as_judge,
            )

            return create_trajectory_llm_as_judge(
                prompt=TRAJECTORY_ACCURACY_PROMPT,
                model=f"openai:{self.model}",
            )
        except Exception as exc:
            logger.warning("AgentEvals trajectory judge unavailable, falling back to exact-match: %s", exc)
            return None

    def _last_assistant_text(self, trajectory: list[TraceStep]) -> str:
        for step in reversed(trajectory):
            if step.role == "assistant":
                return step.message_text()
        return ""

    def _fallback_judge(
        self, trajectory: list[TraceStep], reference: str | None
    ) -> dict[str, Any]:
        pred = self._last_assistant_text(trajectory)
        exact = bool(reference and _normalize_text(pred) == _normalize_text(reference))
        return {
            "key": "fallback_exact_match",
            "score": float(exact),
            "comment": "Fallback judge used exact text match on final assistant message.",
        }

    def _coerce_bool_score(self, score: Any) -> float:
        if isinstance(score, bool):
            return 1.0 if score else 0.0
        if isinstance(score, (int, float)):
            return float(score)
        try:
            return float(score)
        except (TypeError, ValueError):
            return 0.0

    def evaluate(
        self, trajectory: list[TraceStep], reference: str | None
    ) -> dict[str, Any]:
        if self._judge is None:
            return self._fallback_judge(trajectory, reference)

        # agentevals judge only needs role + content; our ToolCall.model_dump()
        # format is incompatible with the OpenAI tool_calls schema it expects,
        # so we strip tool_calls and encode them as a content annotation instead.
        payload = [
            {
                "role": step.role,
                "content": (
                    step.message_text()
                    + (
                        "\n[tool_calls: "
                        + ", ".join(tc.function for tc in step.tool_calls)
                        + "]"
                        if step.tool_calls
                        else ""
                    )
                ),
            }
            for step in trajectory
        ]

        call_patterns = [
            {"outputs": payload, "reference_outputs": reference},
            {"outputs": payload, "reference": reference},
            {"trajectory": payload, "reference": reference},
            {"trajectory": payload},
        ]

        last_exc: Exception | None = None
        for kwargs in call_patterns:
            try:
                res = self._judge(**kwargs)
                if isinstance(res, dict):
                    key = res.get("key", "trajectory_accuracy")
                    score = res.get("score", 0.0)
                    comment = res.get("comment", "")
                else:
                    key = getattr(res, "key", "trajectory_accuracy")
                    score = getattr(res, "score", 0.0)
                    comment = getattr(res, "comment", "")
                return {
                    "key": str(key),
                    "score": self._coerce_bool_score(score),
                    "comment": str(comment),
                }
            except Exception as exc:
                last_exc = exc
                continue

        logger.warning("All AgentEvals call patterns failed, using exact-match fallback. Last error: %s", last_exc)
        return self._fallback_judge(trajectory, reference)


# ---------------------------------------------------------------------------
# Factuality judge — LLM scoring against reference with structured rubric
# ---------------------------------------------------------------------------


class FactualityJudge:
    """LLM-based factuality check of the final agent answer against a reference."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.client = None

    def evaluate(
        self, trajectory: list[TraceStep], reference: str | None
    ) -> dict[str, Any]:
        if not reference:
            return {"score": 0.0, "comment": "No reference answer available.", "verdict": "no_reference"}

        pred = ""
        for step in reversed(trajectory):
            if step.role == "assistant":
                pred = step.message_text()
                break

        from agentic_evals.judges.prompts import FACTUALITY_SYSTEM, FACTUALITY_USER

        user_msg = _safe_format(FACTUALITY_USER, reference=reference, prediction=pred)

        try:
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI()
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": FACTUALITY_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            return {
                "score": float(data.get("score", 0.0)),
                "comment": str(data.get("comment", "")),
                "verdict": str(data.get("verdict", "incorrect")),
            }
        except Exception as exc:
            return {"score": 0.0, "comment": f"Factuality judge failed: {exc}", "verdict": "incorrect"}


# ---------------------------------------------------------------------------
# Custom prompt judge — fully configurable system + user template
# ---------------------------------------------------------------------------


class CustomPromptJudge:
    """LLM-as-a-judge with user-supplied prompt templates.

    The ``system_prompt`` and ``user_prompt`` are Python format strings.
    ``user_prompt`` receives: ``reference``, ``trajectory``, and any extra
    kwargs passed to ``evaluate``.

    Example::

        judge = CustomPromptJudge(
            model="gpt-4o",
            system_prompt=TRAJECTORY_ACCURACY_SYSTEM,
            user_prompt=TRAJECTORY_ACCURACY_USER,
        )
        result = judge.evaluate(trajectory, reference="Paris")
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.client = None

        from agentic_evals.judges.prompts import (
            TRAJECTORY_ACCURACY_SYSTEM,
            TRAJECTORY_ACCURACY_USER,
        )

        self._system = system_prompt or TRAJECTORY_ACCURACY_SYSTEM
        self._user_tpl = user_prompt or TRAJECTORY_ACCURACY_USER

    def evaluate(
        self,
        trajectory: list[TraceStep],
        reference: str | None,
        **extra: Any,
    ) -> dict[str, Any]:
        if not reference:
            return {
                "key": "custom_judge",
                "score": 0.0,
                "comment": "No reference answer available.",
                "verdict": "no_reference",
            }

        formatted_traj = _format_trajectory(trajectory)
        user_msg = _safe_format(
            self._user_tpl,
            reference=reference,
            trajectory=formatted_traj,
            **{k: str(v) for k, v in extra.items()},
        )

        try:
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI()
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": self._system},
                    {"role": "user", "content": user_msg},
                ],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            return {
                "key": "custom_judge",
                "score": float(data.get("score", 0.0)),
                "comment": str(data.get("comment", "")),
                "reasoning_quality": str(data.get("reasoning_quality", "")),
            }
        except Exception as exc:
            return {
                "key": "custom_judge",
                "score": 0.0,
                "comment": f"Custom judge failed: {exc}",
            }


# ---------------------------------------------------------------------------
# Pairwise judge — A/B trajectory comparison
# ---------------------------------------------------------------------------


class PairwiseJudge:
    """Compare two agent trajectories on the same task and declare a winner.

    Useful for measuring relative improvement between agent versions without
    needing a reference answer.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.client = None

    def compare(
        self,
        trajectory_a: list[TraceStep],
        trajectory_b: list[TraceStep],
        reference: str | None = None,
    ) -> dict[str, Any]:
        from agentic_evals.judges.prompts import PAIRWISE_SYSTEM, PAIRWISE_USER

        user_msg = _safe_format(
            PAIRWISE_USER,
            reference=reference or "(no reference provided)",
            trajectory_a=_format_trajectory(trajectory_a),
            trajectory_b=_format_trajectory(trajectory_b),
        )

        try:
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI()
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": PAIRWISE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            return {
                "winner": str(data.get("winner", "tie")),
                "score_a": float(data.get("score_a", 0.0)),
                "score_b": float(data.get("score_b", 0.0)),
                "comment": str(data.get("comment", "")),
            }
        except Exception as exc:
            return {
                "winner": "tie",
                "score_a": 0.0,
                "score_b": 0.0,
                "comment": f"Pairwise judge failed: {exc}",
            }
