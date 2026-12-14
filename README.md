# Night Watch — Real-Time Fraud Rule Engine

Byte City Bank's real-time fraud rule engine for **RUET CSE Fest 2K27 AI Hackathon (Mission 01: Night Watch)**.

## Architecture Overview

- **Single-Worker In-Memory Runtime (`--workers 1`, Railway `numReplicas: 1`):** Pure Python 3.11+ `asyncio` service with FastAPI and Uvicorn. Arbitrary-precision Python integers eliminate 32-bit/53-bit overflow on large Taka amounts and floor-division percentages.
- **Two-Stage Validation & Raw Canonicalizer (`app/models.py`):** Reads raw HTTP bytes (enforcing the 1 MB cap and strict RFC 8259 JSON without FastAPI's automatic 422), preserves exact JSON scalar types in canonical strings for idempotency (`1` vs `1.0` vs `true`), validates all 15 event schemas and exact `YYYY-MM-DDTHH:MM:SS+06:00` Bangladesh timestamps, and reconstructs whitelisted sanitized event dictionaries stripping unlisted extra fields.
- **Single-Drainer Actor per Session (`app/session.py`):** Atomic session creation under `_manager_lock`, per-session `state_lock` + `pending` buffer + `in_flight` tracking (`asyncio.shield` for cancellation-safe duplicate attachment), generational multi-gap timer (`config.gap_timeout_ms`, advancing past consecutive dropped events in a single window), arrival-aware compilation deadlines, Stage 2 state-dependent validation (non-consuming `400` retries), and permanent post-`SESSION_END` retention for late duplicate replays and `STALE_SEQ` rejections.
- **49-Feature Engine & Deterministic Evaluator (`app/facts.py`, `app/evaluator.py`):** Indexed append-only per-session `EventHistory` supporting all 36 `event.*` paths, 8 built-in facts, and all 49 concrete features (`[t - W*60, t]` inclusive windows, typed distinct sets, single-latest semantics), evaluated by a strict 10-operator / 3-combinator AST engine with Unicode NFC Bangla support and isolated multi-rule aggregation (`DECLINE > HOLD > APPROVE`).
- **Atomic Banking Ledger (`app/ledger.py`):** Immutable `TransitionPlan` -> `verify_invariants` -> zero-`await` synchronous `commit_transition_plan` implementing the 7-step money pipeline, hourly Dhaka hold capacity buckets, permanent account freezes, `INTERNAL` transfer credits, and analyst verdicts (`RELEASED`/`CAPTURED` + permanent `counterparty.confirmed_fraud`).
- **Hybrid Deterministic + Dual-Provider LLM Rule Compiler (`app/rule_parser.py`, `app/compiler.py`):** First compiles unambiguous Rule Language §1.7 spoken-English rules in sub-millisecond time via a zero-false-positive deterministic parser (`app/rule_parser.py`), falling back seamlessly on freeform/ambiguous phrasings to a multi-key, multi-model LLM waterfall (`GEMINI_MODELS`, default `gemini-3.5-flash-lite,gemini-3.1-flash-lite`, plus OpenAI-compatible Groq/Mistral/OpenRouter fallback) with strict Pydantic AST validation, exact irregular-keyword alias canonicalization, parsed `retry in` `429` cooldowns, LRU semantic caching (`v1.5`), cross-session in-flight deduplication with timeout takeover, concurrent `<= 4`-rule chunking, partial-failure retries, and all-or-nothing activation.

## Local Setup & Run

```bash
pip install -r requirements.txt
```

Configure environment variables (e.g. in `.env` or your shell; never commit `.env`):

```bash
GEMINI_API_KEYS=<your-google-ai-studio-key-1>,<your-google-ai-studio-key-2>
GEMINI_MODELS=gemini-3.5-flash-lite,gemini-3.1-flash-lite
FALLBACK_LLM_API_KEY=<your-groq-or-mistral-or-openrouter-key>
FALLBACK_LLM_BASE_URL=https://api.groq.com/openai/v1
FALLBACK_LLM_MODEL=qwen/qwen3.8-27b,openai/gpt-oss-20b,openai/gpt-oss-120b
LLM_CONCURRENCY=8
```

Start the server locally:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Endpoints:
- `GET /health` and `HEAD /health` -> `200 {"status": "ok"}`
- `POST /decide` -> synchronous JSON decision or structured `400` / `409` / `422` error body

## Verification Commands

Run the complete automated test suite (Phases 1–5 + consolidated verification):

```bash
pytest -v
```

Benchmark configured live LLM providers on Night 0 + 10 adversarial rules:

```bash
python scripts/smoke_llm.py
```

Verify a running local or deployed HTTPS instance end-to-end (health, Night 0 with concurrent OOO `[4, 3]` wave, idempotency/`PAYLOAD_MISMATCH`, error spot-checks, and 30-request concurrent rush hour):

```bash
python scripts/verify_live.py --url https://<your-deployed-url>
```

## AI Models, Coding Tools & Libraries Disclosure

- **Runtime AI Models:** Deterministic Rule Language §1.7 parser (`app/rule_parser.py`) primary fast-path, backed by Google Gemini (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, configurable via `GEMINI_MODELS`) via the official `google-genai` SDK and OpenAI-compatible HTTP fallback models (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b` on Groq, or `mistral-small-latest` on Mistral AI, configurable via `FALLBACK_LLM_BASE_URL` / `FALLBACK_LLM_MODEL`).
- **Coding Assistant:** Built with Google Antigravity.
- **Core Libraries:** Python 3.11+, FastAPI, Uvicorn (`uvicorn[standard]`), Pydantic v2, `google-genai`, `httpx`, and `pytest`.
