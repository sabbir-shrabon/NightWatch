# Night Watch — Real-Time Fraud Rule Engine

Byte City Bank's real-time fraud rule engine for **RUET CSE Fest 2K27 AI Hackathon (Mission 01: Night Watch)**.

## Architecture Overview

- **Single-Worker In-Memory Runtime (`--workers 1`, Railway `numReplicas: 1`):** Pure Python 3.11+ `asyncio` service with FastAPI and Uvicorn. Arbitrary-precision Python integers eliminate 32-bit/53-bit overflow on large Taka amounts and floor-division percentages.
- **Two-Stage Validation & Raw Canonicalizer (`app/models.py`):** Reads raw HTTP bytes (enforcing the 1 MB cap and strict RFC 8259 JSON without FastAPI's automatic 422), preserves exact JSON scalar types in canonical strings for idempotency (`1` vs `1.0` vs `true`), validates all 15 event schemas and exact `YYYY-MM-DDTHH:MM:SS+06:00` Bangladesh timestamps, and reconstructs whitelisted sanitized event dictionaries stripping unlisted extra fields.
- **Single-Drainer Actor per Session (`app/session.py`):** Atomic session creation under `_manager_lock`, per-session `state_lock` + `pending` buffer + `in_flight` tracking (`asyncio.shield` for cancellation-safe duplicate attachment), generational gap timer (`config.gap_timeout_ms`), Stage 2 state-dependent validation (non-consuming `400` retries), and permanent post-`SESSION_END` retention for late duplicate replays and `STALE_SEQ` rejections.
- **49-Feature Engine & Deterministic Evaluator (`app/facts.py`, `app/evaluator.py`):** Indexed append-only per-session `EventHistory` supporting all 36 `event.*` paths, 8 built-in facts, and all 49 concrete features (`[t - W*60, t]` inclusive windows, typed distinct sets, single-latest semantics), evaluated by a strict 10-operator / 3-combinator AST engine with Unicode NFC Bangla support and isolated multi-rule aggregation (`DECLINE > HOLD > APPROVE`).
- **Atomic Banking Ledger (`app/ledger.py`):** Immutable `TransitionPlan` -> `verify_invariants` -> zero-`await` synchronous `commit_transition_plan` implementing the 7-step money pipeline, hourly Dhaka hold capacity buckets, permanent account freezes, `INTERNAL` transfer credits, and analyst verdicts (`RELEASED`/`CAPTURED` + permanent `counterparty.confirmed_fraud`).
- **Dual-Provider LLM Rule Compiler Waterfall (`app/compiler.py`):** Translates spoken English rules into strict Pydantic-validated ASTs across an environment-driven waterfall (`GEMINI_MODELS`, verified default `gemini-3.5-flash-lite` with `thinking_level="MINIMAL"`, plus optional OpenAI-compatible fallback `mistral-small-latest`) with per-model `429`/permanent-error cooldown, multi-pass `503` retry, LRU semantic caching (`v1.4`), cross-session in-flight deduplication, concurrent `<= 5`-rule chunking, partial-failure retries of only failed indices, and all-or-nothing activation under one absolute monotonic deadline.

## Local Setup & Run

```bash
pip install -r requirements.txt
```

Configure environment variables (e.g. in `.env` or your shell; never commit `.env`):

```bash
GEMINI_API_KEY=<your-google-ai-studio-key>
GEMINI_MODELS=gemini-3.5-flash-lite
MISTRAL_API_KEY=<your-mistral-api-key>
FALLBACK_LLM_BASE_URL=https://api.mistral.ai/v1
FALLBACK_LLM_MODEL=mistral-small-latest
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

- **Runtime AI Models:** Google Gemini (`gemini-3.5-flash-lite` primary, configurable via `GEMINI_MODELS`) via the official `google-genai` SDK, with Mistral AI (`mistral-small-latest`, configurable via `FALLBACK_LLM_BASE_URL` / `FALLBACK_LLM_MODEL`) as the OpenAI-compatible HTTP fallback provider.
- **Coding Assistant:** Built with Google Antigravity.
- **Core Libraries:** Python 3.11+, FastAPI, Uvicorn (`uvicorn[standard]`), Pydantic v2, `google-genai`, `httpx`, and `pytest`.
