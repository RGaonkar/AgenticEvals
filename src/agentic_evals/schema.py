from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    function: str
    args: dict[str, Any] = Field(default_factory=dict)


class TraceStep(BaseModel):
    role: Literal["user", "assistant", "tool", "system"]
    content: str | None = None
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)

    def message_text(self) -> str:
        return self.content or self.text or ""


class TaskRecord(BaseModel):
    task_id: str
    prompt: str
    reference: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    task_id: str
    agent_name: str
    trajectory: list[TraceStep]
    scores: dict[str, Any]
    summary: str
