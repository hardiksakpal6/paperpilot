# PaperPilot

A production-style research agent that answers questions over a local collection of scientific papers. The harness is written from scratch with no agent framework, so every layer is visible and testable:

| Layer | Where | What it does |
|---|---|---|
| Inference | `paperpilot/llm/` | One interface; OpenAI-compatible backend (Ollama, vLLM, hosted), offline mock, model router, retries |
| Tools | `paperpilot/harness/tools.py`, `paperpilot/tools/` | Typed tools with JSON schemas, errors returned as text, output truncation |
| Harness | `paperpilot/harness/agent.py` | The loop, budgets (steps, tokens, cost, time), loop detection, stop reasons |
| Context | `paperpilot/harness/context.py` | Clears old tool results, compacts history, keeps a cache-friendly prefix |
| Memory | `paperpilot/memory/` | Episodic (SQLite), semantic (vectors), procedural (human-approved rules) |
| Guardrails | `paperpilot/guardrails/`, `harness/permissions.py`, `tools/sandbox.py` | Input filter, untrusted-output quarantine and taint, permission gate, sandbox, output validation and PII redaction |
| Observability | `paperpilot/harness/tracing.py`, `/metrics` | JSONL spans per model/tool/guard event, cost and latency metrics |
| Evals | `evals/` | 19 cases, code graders, LLM judge with calibration, pass@k and pass^k, baseline regressions, CI gate |
| Inference profiling | `bench/latency.py` | TTFT, decode tokens/s, p50/p95, prefix-cache effect, concurrency |
| Serving | `paperpilot/api.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | FastAPI, hardened container, Ollama or vLLM, CI |

## Quick start (offline, no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 12 tests
python -m evals.run_evals --trials 2        # eval suite with the mock model
python -m paperpilot "How much capacity did alumina-coated NMC811 retain after 500 cycles?"
```

## With a real model

```bash
ollama pull qwen2.5:14b-instruct && ollama pull qwen2.5:3b-instruct
cp .env.example .env && set -a && source .env && set +a
python -m paperpilot "What FEC concentration gave the best capacity retention?"
python -m evals.run_evals --trials 3 --judge          # add --mlflow to log runs
python -m evals.calibrate_judge                       # check the judge against hand labels
python -m bench.latency --base-url $PP_LLM_BASE_URL --model $PP_MODEL_LARGE
uvicorn paperpilot.api:app --port 8080                # or: docker compose up --build
streamlit run ui/viewer.py                            # trace viewer (pip install -e ".[ui]")
```

## API

- `POST /v1/ask` `{"question": "..."}` → answer, citations, status, steps, cost, run_id
- `GET /v1/traces/{run_id}` → every span of that run
- `POST /v1/feedback` `{"run_id": "...", "feedback": "..."}` → stored in episodic memory
- `GET /metrics` → Prometheus-style counters and p50/p95 latency
- `GET /healthz`

## The corpus

`data/papers/` holds 8 short **synthetic sample papers** written for this project. One of them (`electrolyte-additive-fec`) contains a planted prompt injection, used by the security evals. Replace them with your own papers in the same format.

## Known failure (on purpose)

`unanswerable-gpu-prices` fails with the mock model: the word "GPU" matches one paper, and the agent answers from it. Fixing it (relevance threshold, a relevance check step, or a better model) is the first exercise in the build guide.
