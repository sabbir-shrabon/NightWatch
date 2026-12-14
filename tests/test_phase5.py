"""Phase 5 deterministic verification suite for app/compiler.py and main.py integration."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx
import pytest

from app.compiler import (
    CHUNK_SIZE,
    SYSTEM_PROMPT,
    BackendCallError,
    BackendRateLimitError,
    GeminiBackend,
    LLMRuleCompiler,
    MistralBackend,
    _compute_rate_limit_cooldown,
    validate_and_normalize_ast,
)
from app.rule_parser import try_parse_rule_deterministically
from app.evaluator import CompiledRuleset, RuleOutcome, evaluate_condition
from app.facts import BUILTIN_FACTS, EVENT_FIELD_PATHS, FEATURE_REGISTRY, EvalContext, EventHistory
from app.main import create_app
from app.session import CompilationError


class FakeBackend:
    """Scriptable async CompilerBackend for deterministic unit testing."""

    def __init__(
        self,
        name: str,
        handler,
    ) -> None:
        self.name = name
        self.cooldown_until: float = 0.0
        self._handler = handler
        self.calls: list[list[dict[str, Any]]] = []
        self.warmed_up = False
        self.closed = False

    async def warmup(self) -> None:
        self.warmed_up = True

    async def close(self) -> None:
        self.closed = True

    async def generate_json(
        self, system_prompt: str, user_prompt: str, timeout_sec: float
    ) -> str:
        items = json.loads(user_prompt)
        self.calls.append(items)
        return await self._handler(items, timeout_sec)


def _ok_rule_item(idx: int, *, amount: int = 50000, decision: str = "HOLD") -> dict[str, Any]:
    return {
        "idx": idx,
        "when": {"fact": "event.amount", "op": "gte", "value": amount},
        "then": {"decision": decision, "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    }


def _rules_payload(texts: list[tuple[str, bool, str]], version: str = "R-1") -> dict[str, Any]:
    return {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": rid, "priority": (i + 1) * 10, "enabled": enabled, "text": text}
            for i, (rid, enabled, text) in enumerate(texts)
        ],
    }


# ---------------------------------------------------------------------------
# 1. System Prompt Completeness & Env Configuration
# ---------------------------------------------------------------------------


def test_system_prompt_contains_all_36_event_paths_8_builtins_and_49_features() -> None:
    for path in EVENT_FIELD_PATHS:
        assert path in SYSTEM_PROMPT, f"Missing event path in SYSTEM_PROMPT: {path}"
    for builtin in BUILTIN_FACTS:
        assert builtin in SYSTEM_PROMPT, f"Missing built-in fact in SYSTEM_PROMPT: {builtin}"
    for feat in FEATURE_REGISTRY:
        assert feat in SYSTEM_PROMPT, f"Missing feature in SYSTEM_PROMPT: {feat}"


def test_from_env_waterfall_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.delenv("FALLBACK_LLM_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite, gemini-3.8-flash , gemini-3.6-flash")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mis-key")
    monkeypatch.setenv("FALLBACK_LLM_BASE_URL", "https://api.mistral.ai/v1")
    monkeypatch.setenv("FALLBACK_LLM_MODEL", "mistral-small-latest")
    monkeypatch.setenv("LLM_CONCURRENCY", "6")

    compiler = LLMRuleCompiler.from_env()
    assert [b.name for b in compiler.backends] == [
        "gemini:gemini-3.5-flash-lite",
        "gemini:gemini-3.8-flash",
        "gemini:gemini-3.6-flash",
        "mistral:mistral-small-latest",
    ]
    assert compiler.concurrency == 6


def test_from_env_multi_key_gemini_rotation_and_groq_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEYS", "key-one, key-two , key-three, key-one")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-3.5-flash")
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "groq-secret")
    monkeypatch.setenv("FALLBACK_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("FALLBACK_LLM_MODEL", "llama-3.3-70b-versatile")

    compiler = LLMRuleCompiler.from_env()
    assert [b.name for b in compiler.backends] == [
        "gemini:gemini-3.5-flash-lite#k1",
        "gemini:gemini-3.5-flash-lite#k2",
        "gemini:gemini-3.5-flash-lite#k3",
        "gemini:gemini-3.5-flash#k1",
        "gemini:gemini-3.5-flash#k2",
        "gemini:gemini-3.5-flash#k3",
        "groq:llama-3.3-70b-versatile",
    ]
    # Distinct keys must have distinct client holders; same key shares client holder across models
    assert compiler.backends[0]._client_holder is not compiler.backends[1]._client_holder
    assert compiler.backends[1]._client_holder is not compiler.backends[2]._client_holder
    assert compiler.backends[0]._client_holder is compiler.backends[3]._client_holder
    assert compiler.backends[1]._client_holder is compiler.backends[4]._client_holder
    assert compiler.backends[2]._client_holder is compiler.backends[5]._client_holder
    assert compiler.backends[6].base_url == "https://api.groq.com/openai/v1"


# ---------------------------------------------------------------------------
# 2. Strict Pydantic & Deterministic AST Validator
# ---------------------------------------------------------------------------


def test_ast_validator_accepts_night0_and_normalizes_not_freeze_and_is_missing() -> None:
    raw_item = {
        "idx": 0,
        "when": {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"not": {"fact": "event.memo", "op": "is_missing", "value": "ignored"}},
                {"fact": "counterparty.is_new", "op": "eq", "value": 1},  # strict type trap preserved!
                {"fact": "event.amount", "op": "eq", "value": "7000"},  # strict str preserved!
            ]
        },
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": True},  # normalized to False!
        "stop": True,
    }
    idx, when_dict, outcome, stop = validate_and_normalize_ast(raw_item)
    assert idx == 0
    assert stop is True
    assert outcome == RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False)
    # "not" key preserved (not "not_"), is_missing normalized to None, type traps NOT coerced
    children = when_dict["all"]
    assert children[1] == {"not": {"fact": "event.memo", "op": "is_missing", "value": None}}
    assert children[2]["value"] == 1 and type(children[2]["value"]) is int
    assert children[3]["value"] == "7000" and type(children[3]["value"]) is str


@pytest.mark.parametrize(
    "bad_item",
    [
        # Extra key rejected (extra="forbid")
        {
            "idx": 0,
            "when": {"fact": "event.amount", "op": "gte", "value": 100, "extra": 1},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # Bool value on gte rejected
        {
            "idx": 0,
            "when": {"fact": "event.amount", "op": "gte", "value": True},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # String value on lt rejected
        {
            "idx": 0,
            "when": {"fact": "event.amount", "op": "lt", "value": "500"},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # Non-str element in contains_any rejected
        {
            "idx": 0,
            "when": {"fact": "event.memo", "op": "contains_any", "value": ["ok", 123]},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # List length > 200 rejected
        {
            "idx": 0,
            "when": {"fact": "event.geo", "op": "in", "value": [f"G-{i}" for i in range(201)]},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # Depth 6 (> 5) rejected: 6 combinators wrapping leaf
        {
            "idx": 0,
            "when": {
                "all": [{"any": [{"not": {"all": [{"any": [{"all": [
                    {"fact": "event.amount", "op": "gt", "value": 1}
                ]}]}]}}]}]
            },
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
        # System reason code ACCOUNT_FROZEN forbidden in rules
        {
            "idx": 0,
            "when": {"fact": "event.amount", "op": "gt", "value": 1},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_FROZEN", "freeze": False},
            "stop": True,
        },
        # > 128 AST nodes rejected
        {
            "idx": 0,
            "when": {"all": [{"fact": "event.amount", "op": "gt", "value": i} for i in range(129)]},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
            "stop": False,
        },
    ],
)
def test_ast_validator_rejects_invalid_asts(bad_item: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_and_normalize_ast(bad_item)


# ---------------------------------------------------------------------------
# 3. Disabled Rules, Semantic Cache & Cross-Session In-Flight Deduplication
# ---------------------------------------------------------------------------


def test_disabled_rules_skipped_semantic_cache_and_cross_session_dedup() -> None:
    async def run() -> None:
        gate = asyncio.Event()
        started = asyncio.Event()

        async def slow_handler(items: list[dict[str, Any]], _t: float) -> str:
            started.set()
            await gate.wait()
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

        backend = FakeBackend("mock:primary", slow_handler)
        compiler = LLMRuleCompiler([backend])

        # 1) All disabled -> 0 backend calls
        rs_disabled = await compiler.compile_ruleset(
            _rules_payload([("R-DIS", False, "anything")]),
            deadline_sec=3.0,
        )
        assert rs_disabled.rules == []
        assert len(backend.calls) == 0

        # 2) Two concurrent sessions with identical rule text -> ONLY ONE backend call!
        p1 = _rules_payload([("R-A", True, "shared rule text"), ("R-OFF", False, "disabled text")], "V1")
        p2 = _rules_payload([("R-B", True, "shared rule text")], "V2")

        t1 = asyncio.create_task(compiler.compile_ruleset(p1, deadline_sec=3.0))
        await started.wait()
        t2 = asyncio.create_task(compiler.compile_ruleset(p2, deadline_sec=3.0))
        await asyncio.sleep(0.02)
        gate.set()

        res1, res2 = await asyncio.gather(t1, t2)
        assert len(backend.calls) == 1
        assert [r.id for r in res1.rules] == ["R-A"]
        assert [r.id for r in res2.rules] == ["R-B"]

        # 3) Third call with same text hits semantic cache -> still ONLY ONE backend call!
        res3 = await compiler.compile_ruleset(
            _rules_payload([("R-C", True, "shared rule text")], "V3"),
            deadline_sec=3.0,
        )
        assert len(backend.calls) == 1
        assert [r.id for r in res3.rules] == ["R-C"]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. Concurrent Chunking (>10 Rules)
# ---------------------------------------------------------------------------


def test_chunking_over_10_rules_executes_chunks_concurrently() -> None:
    async def run() -> None:
        active = 0
        max_active = 0

        async def chunk_handler(items: list[dict[str, Any]], _t: float) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.08)
            active -= 1
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

        backend = FakeBackend("mock:chunk", chunk_handler)
        compiler = LLMRuleCompiler([backend], concurrency=8, chunk_size=10)

        payload = _rules_payload([(f"R-{i}", True, f"unique rule {i}") for i in range(23)])
        t0 = time.monotonic()
        rs = await compiler.compile_ruleset(payload, deadline_sec=3.0)
        elapsed = time.monotonic() - t0

        assert len(rs.rules) == 23
        assert len(backend.calls) == 3  # chunks of 10, 10, 3
        assert sorted(len(c) for c in backend.calls) == [3, 10, 10]
        assert max_active == 3  # all 3 chunks ran concurrently!
        assert elapsed < 0.22  # sequential would be >= 0.24s

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. Waterfall Failover: 429 Cooldown & Partial AST Retry of ONLY Failed idx
# ---------------------------------------------------------------------------


def test_waterfall_429_cooldown_skips_cooled_backend() -> None:
    async def run() -> None:
        async def handler_429(_items: list[dict[str, Any]], _t: float) -> str:
            raise BackendRateLimitError("HTTP 429 RESOURCE_EXHAUSTED")

        async def handler_ok(items: list[dict[str, Any]], _t: float) -> str:
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

        primary = FakeBackend("gemini:primary", handler_429)
        secondary = FakeBackend("gemini:secondary", handler_ok)
        compiler = LLMRuleCompiler([primary, secondary], cooldown_sec=15.0)

        # Call 1: primary hits 429 -> cooldown set -> secondary succeeds
        rs1 = await compiler.compile_ruleset(_rules_payload([("R-1", True, "rule one")]), deadline_sec=3.0)
        assert len(rs1.rules) == 1
        assert len(primary.calls) == 1
        assert len(secondary.calls) == 1
        assert primary.cooldown_until > time.monotonic()

        # Call 2 immediately after: primary MUST be skipped completely (cooldown active)!
        rs2 = await compiler.compile_ruleset(_rules_payload([("R-2", True, "rule two")]), deadline_sec=3.0)
        assert len(rs2.rules) == 1
        assert len(primary.calls) == 1  # NOT called again!
        assert len(secondary.calls) == 2

    asyncio.run(run())


def test_waterfall_partial_ast_failure_retries_only_failed_indices() -> None:
    async def run() -> None:
        async def primary_partial(items: list[dict[str, Any]], _t: float) -> str:
            # idx 0 valid, idx 1 invalid (bool on gte), idx 2 invalid (depth > 5)
            return json.dumps({
                "compiled_rules": [
                    _ok_rule_item(0, amount=1000),
                    {
                        "idx": 1,
                        "when": {"fact": "event.amount", "op": "gte", "value": True},
                        "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
                        "stop": False,
                    },
                    {
                        "idx": 2,
                        "when": {
                            "all": [{"any": [{"not": {"all": [{"any": [{"all": [
                                {"fact": "event.amount", "op": "gt", "value": 1}
                            ]}]}]}}]}]
                        },
                        "then": {"decision": "HOLD", "reason": "NONE", "freeze": False},
                        "stop": False,
                    },
                ]
            })

        async def secondary_fix(items: list[dict[str, Any]], _t: float) -> str:
            # Must receive ONLY the 2 failed rules (re-indexed 0 and 1)!
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"], amount=2000) for it in items]})

        primary = FakeBackend("gemini:primary", primary_partial)
        secondary = FakeBackend("mistral:fallback", secondary_fix)
        compiler = LLMRuleCompiler([primary, secondary])

        payload = _rules_payload([
            ("R-0", True, "rule zero"),
            ("R-1", True, "rule one"),
            ("R-2", True, "rule two"),
        ])
        rs = await compiler.compile_ruleset(payload, deadline_sec=4.0)
        assert [r.id for r in rs.rules] == ["R-0", "R-1", "R-2"]
        # Primary saw all 3 rules; secondary ONLY saw the 2 failed rules!
        assert len(primary.calls[0]) == 3
        assert len(secondary.calls[0]) == 2
        assert [it["text"] for it in secondary.calls[0]] == ["rule one", "rule two"]
        assert rs.rules[0].when["value"] == 1000
        assert rs.rules[1].when["value"] == 2000
        assert rs.rules[2].when["value"] == 2000

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 6. MistralBackend MockTransport & End-to-End 422 Mapping via app/main.py
# ---------------------------------------------------------------------------


def test_mistral_backend_mock_http_200_429_and_500() -> None:
    async def run() -> None:
        responses = [
            httpx.Response(200, json={"choices": [{"message": {"content": '{"compiled_rules": []}'}}]}),
            httpx.Response(429, text="rate limited"),
            httpx.Response(500, text="server error"),
        ]
        idx = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal idx
            assert request.url == httpx.URL("https://api.mistral.ai/v1/chat/completions")
            assert request.headers["authorization"] == "Bearer secret-key"
            body = json.loads(request.content.decode("utf-8"))
            assert body["temperature"] == 0.0
            assert body["response_format"] == {"type": "json_object"}
            resp = responses[idx]
            idx += 1
            return resp

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = MistralBackend(api_key="secret-key", http_client=client)
        try:
            out = await backend.generate_json("sys", "[]", timeout_sec=2.0)
            assert out == '{"compiled_rules": []}'

            with pytest.raises(BackendRateLimitError):
                await backend.generate_json("sys", "[]", timeout_sec=2.0)

            with pytest.raises(BackendCallError):
                await backend.generate_json("sys", "[]", timeout_sec=2.0)
        finally:
            await client.aclose()

    asyncio.run(run())


def test_all_backends_fail_or_deadline_expires_returns_422_through_fastapi() -> None:
    async def run() -> None:
        async def slow_fail(_items: list[dict[str, Any]], _t: float) -> str:
            await asyncio.sleep(0.05)
            raise BackendCallError("boom")

        compiler = LLMRuleCompiler([FakeBackend("mock:fail", slow_fail)])
        app = create_app(compiler=compiler)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                start_event = {
                    "session_id": "S-422-P5",
                    "seq": 1,
                    "type": "SESSION_START",
                    "ts": "2026-12-10T22:30:00+06:00",
                    "received_at": "2026-12-10T22:30:00+06:00",
                    "config": {
                        "night_start": "2026-12-10T22:30:00+06:00",
                        "night_end": "2026-12-11T04:00:00+06:00",
                        "hold_capacity_per_hour": 5,
                        "gap_timeout_ms": 1500,
                        "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                        "rules": _rules_payload([("R-1", True, "fail me")]),
                    },
                }
                resp = await client.post("/decide", content=json.dumps(start_event).encode("utf-8"))
                assert resp.status_code == 422
                assert resp.json() == {"error": "COMPILATION_FAILED"}

        # Also verify deadline expiration raises CompilationError directly
        async def hang(_items: list[dict[str, Any]], timeout_sec: float) -> str:
            await asyncio.sleep(timeout_sec + 1.0)
            return "{}"

        c_timeout = LLMRuleCompiler([FakeBackend("mock:hang", hang)])
        with pytest.raises(CompilationError):
            await c_timeout.compile_ruleset(
                _rules_payload([("R-1", True, "slow rule")]),
                deadline_sec=0.2,
            )

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 7. Hardening: Round-Robin GEMINI_API_KEYS, Per-Key 429/503 Cooldown, Deadlines & Logging
# ---------------------------------------------------------------------------


def test_gemini_api_keys_round_robin_and_per_key_429_503_failover(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEYS", "k1,k2")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "or-secret-xyz")
    monkeypatch.setenv("FALLBACK_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("FALLBACK_LLM_MODEL", "openai/gpt-oss-20b")

    compiler = LLMRuleCompiler.from_env()
    assert compiler.chunk_size == 4
    assert CHUNK_SIZE == 4
    assert [b.name for b in compiler.backends] == [
        "gemini:gemini-3.5-flash-lite#k1",
        "gemini:gemini-3.5-flash-lite#k2",
        "openrouter:openai/gpt-oss-20b",
    ]

    called_order: list[str] = []
    fail_mode_by_name: dict[str, str] = {}

    async def fake_gemini_generate(
        self: GeminiBackend, _system: str, user_prompt: str, _timeout: float
    ) -> str:
        called_order.append(self.name)
        mode = fail_mode_by_name.get(self.name)
        if mode == "429":
            raise BackendRateLimitError(
                f"{self.name} HTTP 429 RESOURCE_EXHAUSTED key={self.api_key}"
            )
        if mode == "503":
            raise BackendCallError(
                f"{self.name} HTTP 503 UNAVAILABLE key={self.api_key}"
            )
        items = json.loads(user_prompt)
        return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

    async def fake_fallback_generate(
        self: MistralBackend, _system: str, user_prompt: str, _timeout: float
    ) -> str:
        called_order.append(self.name)
        items = json.loads(user_prompt)
        return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

    monkeypatch.setattr(GeminiBackend, "generate_json", fake_gemini_generate)
    monkeypatch.setattr(MistralBackend, "generate_json", fake_fallback_generate)

    async def run() -> None:
        with caplog.at_level(logging.WARNING):
            # 1) Round-robin distribution across 4 independent calls: k1, k2, k1, k2 (fallback untouched)
            for i in range(4):
                rs = await compiler.compile_ruleset(
                    _rules_payload([(f"R-RR-{i}", True, f"rr rule {i}")]),
                    deadline_sec=3.0,
                )
                assert len(rs.rules) == 1

            assert called_order == [
                "gemini:gemini-3.5-flash-lite#k1",
                "gemini:gemini-3.5-flash-lite#k2",
                "gemini:gemini-3.5-flash-lite#k1",
                "gemini:gemini-3.5-flash-lite#k2",
            ]

            # 2) k1 hits 429 -> ONLY k1 cools down, k2 immediately takes over
            called_order.clear()
            fail_mode_by_name["gemini:gemini-3.5-flash-lite#k1"] = "429"
            rs_failover = await compiler.compile_ruleset(
                _rules_payload([("R-429-A", True, "rule hitting k1 429")]),
                deadline_sec=3.0,
            )
            assert len(rs_failover.rules) == 1
            assert called_order == [
                "gemini:gemini-3.5-flash-lite#k1",
                "gemini:gemini-3.5-flash-lite#k2",
            ]
            now = time.monotonic()
            assert compiler.backends[0].cooldown_until > now
            assert compiler.backends[1].cooldown_until == 0.0

            # Subsequent call while k1 is cooled down skips k1 completely
            called_order.clear()
            rs_next = await compiler.compile_ruleset(
                _rules_payload([("R-429-B", True, "rule while k1 cooled")]),
                deadline_sec=3.0,
            )
            assert len(rs_next.rules) == 1
            assert called_order == ["gemini:gemini-3.5-flash-lite#k2"]

            # 3) k2 hits 503 -> ONLY k2 cools down, fallback immediately takes over
            called_order.clear()
            fail_mode_by_name["gemini:gemini-3.5-flash-lite#k2"] = "503"
            rs_503 = await compiler.compile_ruleset(
                _rules_payload([("R-503", True, "rule hitting k2 503")]),
                deadline_sec=3.0,
            )
            assert len(rs_503.rules) == 1
            assert called_order == [
                "gemini:gemini-3.5-flash-lite#k2",
                "openrouter:openai/gpt-oss-20b",
            ]
            assert compiler.backends[1].cooldown_until > time.monotonic()

    asyncio.run(run())

    warn_text = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "status=429" in warn_text
    assert "status=503" in warn_text
    # API keys must never be logged
    assert "key=k1" not in warn_text
    assert "key=k2" not in warn_text
    assert "or-secret-xyz" not in warn_text


def test_session_compile_deadlines_and_production_warning_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorded_deadlines: list[tuple[str, float]] = []

    class RecordingCompiler:
        async def compile_ruleset(
            self, rules_payload: dict[str, Any], deadline_sec: float
        ) -> CompiledRuleset:
            version = rules_payload["version"]
            recorded_deadlines.append((version, deadline_sec))
            if version == "R-FAIL":
                raise CompilationError("forced fail")
            return CompiledRuleset(
                version=version,
                default=RuleOutcome("APPROVE", "NONE"),
                rules=[],
            )

        async def warmup(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def run() -> None:
        app = create_app(compiler=RecordingCompiler())
        with caplog.at_level(logging.WARNING):
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    start_evt = {
                        "session_id": "S-DL",
                        "seq": 1,
                        "type": "SESSION_START",
                        "ts": "2026-12-10T22:30:00+06:00",
                        "received_at": "2026-12-10T22:30:00+06:00",
                        "config": {
                            "night_start": "2026-12-10T22:30:00+06:00",
                            "night_end": "2026-12-11T04:00:00+06:00",
                            "hold_capacity_per_hour": 5,
                            "gap_timeout_ms": 1500,
                            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                            "rules": _rules_payload([], version="R-START"),
                        },
                    }
                    r1 = await client.post("/decide", content=json.dumps(start_evt).encode("utf-8"))
                    assert r1.status_code == 200

                    upd_ok = {
                        "session_id": "S-DL",
                        "seq": 2,
                        "type": "RULES_UPDATE",
                        "ts": "2026-12-10T22:30:10+06:00",
                        "received_at": "2026-12-10T22:30:10+06:00",
                        "rules": _rules_payload([], version="R-UPD"),
                    }
                    r2 = await client.post("/decide", content=json.dumps(upd_ok).encode("utf-8"))
                    assert r2.status_code == 200

                    upd_fail = {
                        "session_id": "S-DL",
                        "seq": 3,
                        "type": "RULES_UPDATE",
                        "ts": "2026-12-10T22:30:20+06:00",
                        "received_at": "2026-12-10T22:30:20+06:00",
                        "rules": _rules_payload([], version="R-FAIL"),
                    }
                    r3 = await client.post("/decide", content=json.dumps(upd_fail).encode("utf-8"))
                    assert r3.status_code == 422

    asyncio.run(run())

    assert [v for v, _ in recorded_deadlines] == ["R-START", "R-UPD", "R-FAIL"]
    assert 6.5 <= recorded_deadlines[0][1] <= 6.8
    assert 6.2 <= recorded_deadlines[1][1] <= 6.5
    assert 6.2 <= recorded_deadlines[2][1] <= 6.5
    warn_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("status=422" in line and "session=S-DL" in line for line in warn_lines)


# ---------------------------------------------------------------------------
# 8. Post-Evaluation Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_429_cooldown_parses_retry_in_instead_of_300s_poison_pill() -> None:
    # Transient Gemini per-minute 429 with "Please retry in 8.4s" MUST NOT trigger 300s blackout
    assert _compute_rate_limit_cooldown("HTTP 429 RESOURCE_EXHAUSTED. Please retry in 8.4s.", 15.0) == 8.4
    # Clamped upper bound for transient RPM retry
    assert _compute_rate_limit_cooldown("Rate limit reached, try again in 45s", 15.0) == 25.0
    # True daily quota exhaustion gets 300s
    assert _compute_rate_limit_cooldown("GenerateRequestsPerDayPerProjectPerModel exceeded", 15.0) == 300.0
    # Generic 429 without delay falls back to default cooldown
    assert _compute_rate_limit_cooldown("HTTP 429 RESOURCE_EXHAUSTED", 15.0) == 15.0


def test_from_env_wires_both_fallback_and_mistral_simultaneously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g1")
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.5-flash-lite")
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "groq-key")
    monkeypatch.setenv("FALLBACK_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("FALLBACK_LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-key")

    compiler = LLMRuleCompiler.from_env()
    assert [b.name for b in compiler.backends] == [
        "gemini:gemini-3.5-flash-lite",
        "groq:openai/gpt-oss-120b",
        "mistral:mistral-small-latest",
    ]


def test_ast_validator_canonicalizes_exact_irregular_aliases_without_touching_unknown_windows() -> None:
    _, when1, _, _ = validate_and_normalize_ast({
        "idx": 0,
        "when": {
            "all": [
                {"fact": "f.out_count_60m", "op": "gte", "value": 3},
                {"fact": "f.failed_logins_25m", "op": "gte", "value": 2},
                {"fact": "f.card_count_30m", "op": "gte", "value": 4},
                {"fact": "f.failed_logins_15m", "op": "gte", "value": 3},  # genuinely unsupported!
            ]
        },
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    })
    facts = [c["fact"] for c in when1["all"]]
    assert facts == [
        "f.out_cnt_60m",
        "f.failed_25m",
        "f.card_30m",
        "f.failed_logins_15m",
    ]


def test_deterministic_parser_fast_path_bypasses_llm_and_falls_back_on_ambiguity() -> None:
    async def run() -> None:
        calls = 0

        async def llm_handler(items: list[dict[str, Any]], _t: float) -> str:
            nonlocal calls
            calls += 1
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

        compiler = LLMRuleCompiler([FakeBackend("mock:llm", llm_handler)])

        # Exact §1.7 rule -> parsed deterministically with ZERO LLM calls!
        rs = await compiler.compile_ruleset(
            _rules_payload([
                (
                    "R-DET",
                    True,
                    "If the customer has failed to log in 2 or more times in the 45 minutes before this event, "
                    "and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, "
                    "and keep checking the rest.",
                )
            ]),
            deadline_sec=3.0,
        )
        assert calls == 0
        assert rs.rules[0].when == {
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        }
        assert rs.rules[0].then == RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", False)
        assert rs.rules[0].stop is False

        # Ambiguous/freeform text MUST return None from deterministic parser and fall back to LLM
        assert try_parse_rule_deterministically("If something weird happens, maybe decline it.") is None
        # Unstated [INC]/[EXCL] on 60m payee senders (payers_60m vs senders_to_cp_60m) MUST defer to LLM
        assert (
            try_parse_rule_deterministically(
                "If the number of different accounts that transferred to this payee in the 60 minutes "
                "before this event is 3 or more, hold it for the analysts as mule activity, and keep checking the rest."
            )
            is None
        )
        # Outer ", and" after "either A or B" MUST group as (A or B) and C, NEVER A or (B and C)
        parsed_outer = try_parse_rule_deterministically(
            "If either the amount is 50000 Taka or more or the transfer rail is RTGS, "
            "and the bank's analysts have confirmed this payee as a fraudster, "
            "decline it as mule activity, freeze the account, and don't check any further rules."
        )
        assert parsed_outer is not None
        assert parsed_outer[0] == {
            "all": [
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    ]
                },
                {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            ]
        }

        rs_fb = await compiler.compile_ruleset(
            _rules_payload([("R-FB", True, "If something weird happens, maybe decline it.")]),
            deadline_sec=3.0,
        )
        assert calls == 1
        assert len(rs_fb.rules) == 1

    asyncio.run(run())


def test_shared_in_flight_failure_takeover_succeeds_for_longer_deadline_caller() -> None:
    async def run() -> None:
        attempt = 0

        async def flaky_handler(items: list[dict[str, Any]], timeout_sec: float) -> str:
            nonlocal attempt
            attempt += 1
            if attempt == 1:
                await asyncio.sleep(0.35)
                raise BackendCallError("first caller timed out")
            return json.dumps({"compiled_rules": [_ok_rule_item(it["idx"]) for it in items]})

        compiler = LLMRuleCompiler([FakeBackend("mock:flaky", flaky_handler)])
        p1 = _rules_payload([("R-1", True, "shared takeover text")], "V1")
        p2 = _rules_payload([("R-2", True, "shared takeover text")], "V2")

        # Caller 1 has short deadline (0.25s) and fails; Caller 2 (3.0s) takes over and succeeds!
        t1 = asyncio.create_task(compiler.compile_ruleset(p1, deadline_sec=0.25))
        await asyncio.sleep(0.02)
        t2 = asyncio.create_task(compiler.compile_ruleset(p2, deadline_sec=3.0))

        with pytest.raises(CompilationError):
            await t1
        rs2 = await t2
        assert len(rs2.rules) == 1
        assert rs2.rules[0].id == "R-2"

    asyncio.run(run())


def test_multi_gap_fast_skip_resolves_in_single_timeout_window() -> None:
    async def run() -> None:
        class EmptyCompiler:
            async def compile_ruleset(self, rules_payload: dict[str, Any], deadline_sec: float) -> CompiledRuleset:
                return CompiledRuleset(
                    version=rules_payload["version"],
                    default=RuleOutcome("APPROVE", "NONE"),
                    rules=[],
                )

            async def warmup(self) -> None:
                return None

            async def close(self) -> None:
                return None

        app = create_app(compiler=EmptyCompiler())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                start = {
                    "session_id": "S-MGAP",
                    "seq": 1,
                    "type": "SESSION_START",
                    "ts": "2026-12-10T22:30:00+06:00",
                    "received_at": "2026-12-10T22:30:00+06:00",
                    "config": {
                        "night_start": "2026-12-10T22:30:00+06:00",
                        "night_end": "2026-12-11T04:00:00+06:00",
                        "hold_capacity_per_hour": 5,
                        "gap_timeout_ms": 150,
                        "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                        "rules": _rules_payload([], version="R-1"),
                    },
                }
                r1 = await client.post("/decide", content=json.dumps(start).encode("utf-8"))
                assert r1.status_code == 200

                # Drop seq 2, 3, 4 simultaneously; send seq 5 -> must resolve in ~150ms, NOT ~450ms!
                t0 = time.monotonic()
                seq5 = {
                    "session_id": "S-MGAP",
                    "seq": 5,
                    "type": "SESSION_END",
                    "ts": "2026-12-10T22:35:00+06:00",
                    "received_at": "2026-12-10T22:35:00+06:00",
                }
                r5 = await client.post("/decide", content=json.dumps(seq5).encode("utf-8"))
                elapsed = time.monotonic() - t0
                assert r5.status_code == 200
                assert elapsed < 0.35

                # All 3 dropped seqs (2, 3, 4) must now return 409 STALE_SEQ
                for dropped in (2, 3, 4):
                    rd = await client.post(
                        "/decide",
                        content=json.dumps({
                            "session_id": "S-MGAP",
                            "seq": dropped,
                            "type": "SESSION_END",
                            "ts": f"2026-12-10T22:3{dropped}:00+06:00",
                            "received_at": f"2026-12-10T22:3{dropped}:00+06:00",
                        }).encode("utf-8"),
                    )
                    assert rd.status_code == 409 and rd.json() == {"error": "STALE_SEQ"}

    asyncio.run(run())
