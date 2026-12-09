"""Backend for any OpenAI-compatible /v1/chat/completions server:
Ollama (http://localhost:11434/v1), vLLM (http://localhost:8000/v1), llama.cpp server,
or a hosted provider. Handles retries with exponential backoff and parses usage,
including cached prompt tokens when the server reports them."""
from __future__ import annotations

import json
import random
import time
import uuid
from collections.abc import Iterator

import httpx

from .base import LLMResponse, Message, ToolCall, Usage

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "not-needed",
                 timeout_s: float = 120.0, max_retries: int = 4,
                 extra_body: dict | None = None):
        self.name = model
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        self.client = httpx.Client(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )

    def _body(self, messages, tools, temperature, max_tokens, stream=False) -> dict:
        body = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **self.extra_body,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def _post(self, body: dict) -> dict:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code in RETRYABLE and attempt < self.max_retries:
                    retry_after = float(r.headers.get("retry-after", delay))
                    time.sleep(retry_after + random.uniform(0, 0.5))
                    delay *= 2
                    continue
                r.raise_for_status()
                return r.json()
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt >= self.max_retries:
                    raise LLMError(f"LLM request failed after retries: {e}") from e
                time.sleep(delay + random.uniform(0, 0.5))
                delay *= 2
        raise LLMError("unreachable")

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        data = self._post(self._body(messages, tools, temperature, max_tokens))
        latency = time.perf_counter() - t0
        choice = data["choices"][0]
        msg = choice["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            raw = c["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {"__invalid_json__": raw}  # the tool layer reports this back to the model
            calls.append(ToolCall(id=c.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                  name=c["function"]["name"], args=args))
        u = data.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), cached)
        return LLMResponse(
            message=Message(role="assistant", content=msg.get("content") or "", tool_calls=calls),
            usage=usage, latency_s=latency, model=data.get("model", self.model),
            finish_reason=choice.get("finish_reason") or "stop",
        )

    def stream_text(self, messages: list[Message], temperature: float = 0.0,
                    max_tokens: int = 256) -> Iterator[tuple[float, str, dict | None]]:
        """Yields (seconds_since_start, text_delta, usage_or_None). Used by the latency
        benchmark to measure time-to-first-token and decode speed."""
        body = self._body(messages, None, temperature, max_tokens, stream=True)
        t0 = time.perf_counter()
        with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                delta = ""
                if chunk.get("choices"):
                    delta = chunk["choices"][0].get("delta", {}).get("content") or ""
                yield time.perf_counter() - t0, delta, chunk.get("usage")
