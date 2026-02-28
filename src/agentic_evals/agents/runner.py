from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from agentic_evals.schema import TaskRecord, ToolCall, TraceStep


class BaseRunner(ABC):
    name: str

    @abstractmethod
    def run(self, task: TaskRecord) -> list[TraceStep]:
        raise NotImplementedError


class EchoBaselineRunner(BaseRunner):
    name = "echo-baseline"

    def run(self, task: TaskRecord) -> list[TraceStep]:
        return [
            TraceStep(role="user", content=task.prompt),
            TraceStep(
                role="assistant",
                content="I cannot complete this task reliably without additional tools in this baseline run.",
            ),
        ]


class OracleRunner(BaseRunner):
    name = "oracle-reference"

    def run(self, task: TaskRecord) -> list[TraceStep]:
        answer = task.reference or "No reference provided for this item."
        return [
            TraceStep(role="user", content=task.prompt),
            TraceStep(role="assistant", content=answer),
        ]


class OpenAIRunner(BaseRunner):
    name = "openai-single-shot"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.client = None

    def run(self, task: TaskRecord) -> list[TraceStep]:
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI()
        system = (
            "You are a task-solving agent. Solve the user task directly. "
            "If unsure, state assumptions briefly and provide the best answer."
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": task.prompt},
            ],
        )
        message = response.choices[0].message
        content = message.content or ""

        step = TraceStep(role="assistant", content=content)
        if message.tool_calls:
            step.tool_calls = [
                ToolCall(
                    function=tc.function.name,
                    args=json.loads(tc.function.arguments or "{}"),
                )
                for tc in message.tool_calls
            ]
        return [TraceStep(role="user", content=task.prompt), step]


class AnthropicRunner(BaseRunner):
    """Single-shot agent backed by any Claude model (claude-sonnet-4-6, claude-opus-4-6, etc.)."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self.name = f"anthropic-{model}"
        self.client = None

    def run(self, task: TaskRecord) -> list[TraceStep]:
        if self.client is None:
            import anthropic

            self.client = anthropic.Anthropic()

        system = (
            "You are a task-solving agent. Solve the user task directly. "
            "If unsure, state assumptions briefly and provide the best answer."
        )
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": task.prompt}],
        )
        content = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        return [
            TraceStep(role="user", content=task.prompt),
            TraceStep(role="assistant", content=content),
        ]


# ---------------------------------------------------------------------------
# Tool definitions for the tool-enabled runner
# ---------------------------------------------------------------------------

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information about a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Fetch and read the content of a web page by URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_facts",
            "description": "Extract key facts from a body of text relevant to a question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The source text to extract from."},
                    "query": {"type": "string", "description": "What facts to extract."},
                },
                "required": ["text", "query"],
            },
        },
    },
]


def _stub_tool_result(name: str, args: dict[str, Any]) -> str:
    """Return a realistic-looking stub result for trajectory capture.

    In a production deployment you would replace this with real tool
    implementations (a search API, a headless browser, etc.).  The stubs
    are intentionally descriptive so the LLM can still reason about them
    and produce a coherent trajectory for evaluation.
    """
    if name == "web_search":
        return (
            f"[web_search stub] Top results for '{args.get('query', '')}': "
            "1. Example Domain — placeholder result A. "
            "2. Another Source — placeholder result B."
        )
    if name == "read_page":
        return (
            f"[read_page stub] Content from {args.get('url', '')}: "
            "This is a placeholder page body returned by the stub tool."
        )
    if name == "extract_facts":
        return (
            f"[extract_facts stub] Facts relevant to '{args.get('query', '')}': "
            "Fact 1: placeholder. Fact 2: placeholder."
        )
    return f"[stub] Tool '{name}' returned no result."


_CONFIDENCE_TOOL: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "report_confidence",
            "description": (
                "Report your current confidence that you have enough evidence to answer the question. "
                "Call this after reviewing tool results. If confidence is high, you will finalize. "
                "If confidence is low, you should issue more tool calls first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "confidence": {
                        "type": "number",
                        "description": "Your confidence level from 0.0 (no evidence) to 1.0 (fully certain).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "One sentence explaining your confidence level.",
                    },
                },
                "required": ["confidence", "reason"],
            },
        },
    }
]


class ToolEnabledRunner(BaseRunner):
    """Multi-turn OpenAI agent with function calling and confidence-based stopping.

    Implements a FIRE-style iterative verify-or-continue loop: after each round
    of tool use the agent self-reports its confidence in having enough evidence.
    If confidence exceeds ``confidence_threshold`` the loop stops early; otherwise
    it continues gathering evidence up to ``max_turns``.

    Replace ``_stub_tool_result`` with real tool implementations (a search API,
    a headless browser, etc.) to run against live data.

    References:
        Xie et al., "FIRE: An Iterative Framework for Retrieval and Verification"
        (NAACL Findings 2025) — confidence-gated stopping reduces LLM cost ~7.6×
        and search cost ~16.5× vs fixed-N retrieval baselines.
    """

    name = "openai-tool-enabled"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_turns: int = 6,
        confidence_threshold: float = 0.8,
    ) -> None:
        self.model = model
        self.max_turns = max_turns
        self.confidence_threshold = confidence_threshold
        self.client = None

    def run(self, task: TaskRecord) -> list[TraceStep]:
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI()

        system = (
            "You are a research agent. Use the available tools to gather information "
            "and answer the user's question accurately. Break the problem into steps, "
            "search for relevant data, and read sources when needed. "
            "After each round of tool use, call report_confidence with your current "
            "confidence level (0.0–1.0). Only finalize your answer when confidence is high."
        )
        all_tools = _TOOLS_SCHEMA + _CONFIDENCE_TOOL
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": task.prompt},
        ]
        trajectory: list[TraceStep] = [TraceStep(role="user", content=task.prompt)]
        current_confidence: float = 0.0

        for _ in range(self.max_turns):
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                tools=all_tools,
                tool_choice="auto",
                messages=messages,
            )
            msg = response.choices[0].message
            finish = response.choices[0].finish_reason

            tool_calls_parsed: list[ToolCall] = []
            confidence_reported = False

            if msg.tool_calls:
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    if tc.function.name == "report_confidence":
                        current_confidence = float(args.get("confidence", 0.0))
                        confidence_reported = True
                        tool_calls_parsed.append(
                            ToolCall(function="report_confidence", args=args)
                        )
                    else:
                        tool_calls_parsed.append(
                            ToolCall(function=tc.function.name, args=args)
                        )

            trajectory.append(
                TraceStep(
                    role="assistant",
                    content=msg.content or "",
                    tool_calls=tool_calls_parsed,
                )
            )

            # Stop if model finished naturally or confidence threshold met
            if finish == "stop" or not msg.tool_calls:
                break
            if confidence_reported and current_confidence >= self.confidence_threshold:
                # Issue one final call to get the synthesized answer
                messages.append({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"Confidence acknowledged: {current_confidence:.2f}",
                    })
                final_resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    messages=messages + [
                        {"role": "user", "content": "You have sufficient evidence. Provide your final answer now."}
                    ],
                )
                final_content = final_resp.choices[0].message.content or ""
                trajectory.append(TraceStep(role="assistant", content=final_content))
                break

            # Feed assistant turn and tool results back into context
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                if tc.function.name == "report_confidence":
                    result = f"Confidence recorded: {current_confidence:.2f}"
                else:
                    args = json.loads(tc.function.arguments or "{}")
                    result = _stub_tool_result(tc.function.name, args)
                trajectory.append(TraceStep(role="tool", content=result))
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return trajectory


def build_runner(mode: str, model: str) -> BaseRunner:
    normalized = mode.lower().strip()
    if normalized == "echo":
        return EchoBaselineRunner()
    if normalized == "oracle":
        return OracleRunner()
    if normalized == "openai":
        return OpenAIRunner(model=model)
    if normalized == "anthropic":
        return AnthropicRunner(model=model)
    if normalized in ("tool", "tool-enabled", "openai-tools"):
        return ToolEnabledRunner(model=model)

    raise ValueError(
        f"Unknown runner mode: {mode!r}. Use one of: echo, oracle, openai, anthropic, tool"
    )
