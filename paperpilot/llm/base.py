"""Provider-neutral message types and the LLM interface the harness depends on.

The harness never imports a vendor SDK. Anything that implements `LLM.chat` can be
plugged in: a mock for tests, Ollama, vLLM, or a hosted API."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # tool name for role=tool

    def to_openai(self) -> dict:
        d: dict = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                for c in self.tool_calls
            ]
        if self.role == "tool":
            d["tool_call_id"] = self.tool_call_id
            if self.name:
                d["name"] = self.name
        return d


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def __add__(self, o: Usage) -> Usage:
        return Usage(self.input_tokens + o.input_tokens,
                     self.output_tokens + o.output_tokens,
                     self.cached_tokens + o.cached_tokens)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost(self, prices: tuple[float, float, float]) -> float:
        p_in, p_cached, p_out = prices
        fresh = self.input_tokens - self.cached_tokens
        return (fresh * p_in + self.cached_tokens * p_cached + self.output_tokens * p_out) / 1e6


@dataclass
class LLMResponse:
    message: Message
    usage: Usage
    latency_s: float
    model: str
    finish_reason: str = "stop"


class LLM(Protocol):
    name: str

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 1024) -> LLMResponse: ...


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token for English). Good enough for budgets;
    swap in the model's real tokenizer when you need exact numbers."""
    return max(1, len(text) // 4)


def messages_tokens(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens(m.content) + 4
        for c in m.tool_calls:
            total += estimate_tokens(json.dumps(c.args)) + 8
    return total
