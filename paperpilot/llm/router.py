"""Model routing: send cheap steps to a small model and hard ones to a large one.

The default rule is deliberately simple and measurable: use the small model to pick
tools, and the large model once the context is big or the agent is writing its final
answer. Whatever rule you use, compare it against 'always large' in the eval suite."""
from __future__ import annotations

from .base import LLM, LLMResponse, Message, messages_tokens


class RoutedLLM:
    def __init__(self, small: LLM, large: LLM, large_above_tokens: int = 6000):
        self.small, self.large = small, large
        self.large_above_tokens = large_above_tokens
        self.name = f"router({small.name}|{large.name})"

    def pick(self, messages: list[Message]) -> LLM:
        last = messages[-1]
        synthesising = last.role == "tool" and last.name == "read_section"
        if synthesising or messages_tokens(messages) > self.large_above_tokens:
            return self.large
        return self.small

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=1024) -> LLMResponse:
        return self.pick(messages).chat(messages, tools, temperature, max_tokens)


def build_llm(settings) -> LLM:
    if settings.llm_backend == "mock":
        from .mock import MockLLM
        return MockLLM()
    if settings.llm_backend == "openai":
        from .openai_compat import OpenAICompatLLM
        mk = lambda m: OpenAICompatLLM(settings.llm_base_url, m, settings.llm_api_key,
                                       settings.request_timeout_s)
        if settings.model_small and settings.model_small != settings.model_large:
            return RoutedLLM(mk(settings.model_small), mk(settings.model_large))
        return mk(settings.model_large)
    raise ValueError(f"unknown PP_LLM_BACKEND={settings.llm_backend!r}")
