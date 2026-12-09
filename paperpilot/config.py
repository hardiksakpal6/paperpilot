"""Central settings. Everything is read from environment variables (12-factor style),
so the same image runs locally, in CI and in production with different env files."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _f(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


def _i(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


# USD per 1M tokens: (input, cached input, output). Local models cost 0 in money,
# but you still track tokens because they cost GPU time.
DEFAULT_PRICES: dict[str, tuple[float, float, float]] = {
    "mock": (0.0, 0.0, 0.0),
    "local": (0.0, 0.0, 0.0),
    "default-hosted": (3.0, 0.3, 15.0),
}


@dataclass(frozen=True)
class Settings:
    # inference
    llm_backend: str = field(default_factory=lambda: _env("PP_LLM_BACKEND", "mock"))  # mock | openai
    llm_base_url: str = field(default_factory=lambda: _env("PP_LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_api_key: str = field(default_factory=lambda: _env("PP_LLM_API_KEY", "not-needed"))
    model_large: str = field(default_factory=lambda: _env("PP_MODEL_LARGE", "qwen2.5:14b-instruct"))
    model_small: str = field(default_factory=lambda: _env("PP_MODEL_SMALL", "qwen2.5:3b-instruct"))
    price_key: str = field(default_factory=lambda: _env("PP_PRICE_KEY", "local"))
    temperature: float = field(default_factory=lambda: _f("PP_TEMPERATURE", 0.0))
    request_timeout_s: float = field(default_factory=lambda: _f("PP_REQUEST_TIMEOUT_S", 120.0))

    # harness budgets
    max_steps: int = field(default_factory=lambda: _i("PP_MAX_STEPS", 10))
    max_total_tokens: int = field(default_factory=lambda: _i("PP_MAX_TOTAL_TOKENS", 200_000))
    max_cost_usd: float = field(default_factory=lambda: _f("PP_MAX_COST_USD", 0.50))
    max_wall_s: float = field(default_factory=lambda: _f("PP_MAX_WALL_S", 180.0))
    context_window: int = field(default_factory=lambda: _i("PP_CONTEXT_WINDOW", 32_000))

    # storage
    data_dir: Path = field(default_factory=lambda: Path(_env("PP_DATA_DIR", "data")))
    corpus_dir: Path = field(default_factory=lambda: Path(_env("PP_CORPUS_DIR", "data/papers")))
    state_dir: Path = field(default_factory=lambda: Path(_env("PP_STATE_DIR", ".state")))

    @property
    def prices(self) -> tuple[float, float, float]:
        return DEFAULT_PRICES.get(self.price_key, DEFAULT_PRICES["default-hosted"])


def load_settings(**overrides) -> Settings:
    s = Settings()
    if overrides:
        s = Settings(**{**s.__dict__, **overrides})
    s.state_dir.mkdir(parents=True, exist_ok=True)
    return s
