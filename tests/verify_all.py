"""Consolidated 11-group verification suite for Night Watch."""

from __future__ import annotations

import asyncio
import json
import unicodedata
from pathlib import Path
from typing import Any

import httpx

from app.compiler import (
    BackendRateLimitError,
    LLMRuleCompiler,
    validate_and_normalize_ast,
)
from app.evaluator import CompiledRule, CompiledRuleset, RuleOutcome, evaluate_condition
from app.facts import (
    BUILTIN_FACTS,
    EVENT_FIELD_PATHS,
    FEATURE_REGISTRY,
    EvalContext,
    EventHistory,
    build_response_facts,
)
from app.ledger import LedgerState, build_transition_plan, commit_transition_plan, verify_invariants
from app.main import create_app
from app.models import ValidationError400, raw_parse_and_envelope, validate_and_sanitize_event

REPO_ROOT = Path(__file__).resolve().parent.parent


class _Night0EndToEndBackend:
    """Deterministic backend translating Night 0 R-1 & R-2 for full-stack create_app() replay."""

    def __init__(self) -> None:
        self.name = "mock:e2e"
        self.cooldown_until = 0.0
        self.calls = 0

    async def warmup(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def generate_json(
        self, system_prompt: str, user_prompt: str, timeout_sec: float
    ) -> str:
        self.calls += 1
        items = json.loads(user_prompt)
        out = []
        for it in items:
            text = it["text"]
            if "50000" in text:
                out.append({
                    "idx": it["idx"],
                    "when": {
                        "all": [
                            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                            {"fact": "counterparty.is_new", "op": "eq", "value": True},
                            {
                                "any": [
                                    {"fact": "event.amount", "op": "gte", "value": 50000},
                                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                                ]
                            },
                        ]
                    },
                    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                    "stop": True,
                })
            else:
                out.append({
                    "idx": it["idx"],
                    "when": {
                        "all": [
                            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                        ]
                    },
                    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                    "stop": False,
                })
        return json.dumps({"compiled_rules": out})


def _load_night0() -> dict[str, Any]:
    for cand in (
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ):
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError("Night_Watch_Night_0.json not found")


# Group 1: Full-stack GET/HEAD /health + Night 0 end-to-end through create_app(LLMRuleCompiler)
def test_group01_fullstack_health_and_night0_via_llm_compiler() -> None:
    async def run() -> None:
        backend = _Night0EndToEndBackend()
        compiler = LLMRuleCompiler([backend])
        app = create_app(compiler=compiler)
        night0 = _load_night0()
        by_seq = {d["event"]["seq"]: d for d in night0["deliveries"]}

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                assert (await client.get("/health")).json() == {"status": "ok"}
                assert (await client.head("/health")).status_code == 200

                async def send(seq: int) -> httpx.Response:
                    return await client.post(
                        "/decide",
                        content=json.dumps(by_seq[seq]["event"], ensure_ascii=False).encode("utf-8"),
                    )

                assert (await send(1)).json() == by_seq[1]["body"]
                assert (await send(2)).json() == by_seq[2]["body"]

                t4 = asyncio.create_task(send(4))
                await asyncio.sleep(0.03)
                t3 = asyncio.create_task(send(3))
                r3, r4 = await asyncio.gather(t3, t4)
                assert r3.json() == by_seq[3]["body"]
                assert r4.json() == by_seq[4]["body"]

                assert (await send(5)).json() == by_seq[5]["body"]

                r6 = await send(6)
                b6 = r6.json()
                exp6 = by_seq[6]["body"]
                assert r6.status_code == 200
                assert b6["decision"] == exp6["decision"]
                assert b6["reason_codes"] == exp6["reason_codes"]
                assert b6["matched_rules"] == exp6["matched_rules"]
                assert b6["actions"] == exp6["actions"]
                assert b6["balance_after"] == exp6["balance_after"]
                assert b6["facts"] == exp6["facts"]

                assert (await send(7)).json() == by_seq[7]["body"]

                # Post-end duplicate replay + PAYLOAD_MISMATCH + STALE_SEQ
                assert (await send(6)).json() == b6
                bad6 = {**by_seq[6]["event"], "amount": 99999}
                r_mis = await client.post("/decide", content=json.dumps(bad6).encode("utf-8"))
                assert r_mis.status_code == 409 and r_mis.json() == {"error": "PAYLOAD_MISMATCH"}

                e8 = {**by_seq[7]["event"], "seq": 8, "ts": "2026-12-10T23:35:00+06:00"}
                r_stale = await client.post("/decide", content=json.dumps(e8).encode("utf-8"))
                assert r_stale.status_code == 409 and r_stale.json() == {"error": "STALE_SEQ"}

    asyncio.run(run())


# Group 2: All 10 operators + 3 combinators + depth-5 + Bangla NFC
def test_group02_operators_combinators_depth5_and_bangla_nfc() -> None:
    bangla_nfd = unicodedata.normalize("NFD", "বিকাশ")
    bangla_nfc = unicodedata.normalize("NFC", "বিকাশ")
    evt = {
        "session_id": "S-G2",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T23:00:00+06:00",
        "received_at": "2026-12-10T23:00:00+06:00",
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 1000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": 500,
        "rail": "RTGS",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        "memo": f"send {bangla_nfd}",
    }
    ctx = EvalContext(evt, EventHistory(), account_balance=5000)
    cond = {
        "all": [
            {"fact": "event.rail", "op": "eq", "value": "RTGS"},
            {"fact": "event.rail", "op": "neq", "value": "NPSB"},
            {"fact": "event.amount", "op": "gt", "value": 499},
            {"fact": "event.amount", "op": "gte", "value": 500},
            {"fact": "event.amount", "op": "lt", "value": 501},
            {"fact": "event.amount", "op": "lte", "value": 500},
            {"fact": "event.rail", "op": "in", "value": ["RTGS"]},
            {"fact": "event.rail", "op": "not_in", "value": ["NPSB"]},
            {"fact": "event.memo", "op": "contains_any", "value": [bangla_nfc]},
            {"fact": "event.counterparty.first_seen", "op": "is_missing", "value": None},
            {"not": {"any": []}},
        ]
    }
    assert evaluate_condition(cond, ctx) is True


# Group 3 & 4: Strict typing, missing facts, unknown keywords, response facts contract
def test_group03_04_strict_typing_unknown_and_response_facts() -> None:
    evt = {
        "session_id": "S-G3",
        "seq": 2,
        "type": "CARD_TXN",
        "ts": "2026-12-10T23:00:00+06:00",
        "received_at": "2026-12-10T23:00:00+06:00",
        "customer": {
            "id": "C-1",
            "segment": "GENERAL",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 1000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": 500,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    }
    ctx = EvalContext(evt, EventHistory(), account_balance=5000)
    assert evaluate_condition({"fact": "unknown.score", "op": "neq", "value": 0}, ctx) is False
    assert evaluate_condition({"not": {"fact": "unknown.score", "op": "neq", "value": 0}}, ctx) is True
    assert evaluate_condition({"fact": "event.amount", "op": "eq", "value": "500"}, ctx) is False
    facts = build_response_facts(ctx, ["event.amount", "unknown.score", "txn.geo_is_home", "f.card_30m"])
    assert facts == {"txn.geo_is_home": None, "f.card_30m": 0}


# Group 5: Authoritative Keyword Table Sizes
def test_group05_registry_completeness() -> None:
    assert len(EVENT_FIELD_PATHS) == 36
    assert len(BUILTIN_FACTS) == 8
    assert len(FEATURE_REGISTRY) == 49


# Group 6 & 7: Universal history + Hold/Freeze/ConfirmedFraud/Capacity state machines
def test_group06_07_universal_history_and_state_machines() -> None:
    state = LedgerState()
    start = {
        "session_id": "S-G6",
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 0,
            "gap_timeout_ms": 1500,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 20000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
            ],
            "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        },
    }
    rs = CompiledRuleset(
        "R-1",
        RuleOutcome("APPROVE", "NONE"),
        [
            CompiledRule(
                "R-H",
                10,
                True,
                {"fact": "event.amount", "op": "gte", "value": 1000},
                RuleOutcome("HOLD", "MULE_ACTIVITY"),
                False,
            )
        ],
    )
    p1 = build_transition_plan(state, start, compiled_ruleset=rs)
    verify_invariants(state, p1)
    commit_transition_plan(state, p1)

    state.accounts["A-2"].frozen = True
    tr = {
        "session_id": "S-G6",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 1000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": 5000,
        "rail": "INTERNAL",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "A-2", "bank": "Byte City Bank", "name": "B", "first_seen": None},
        "memo": None,
    }
    # hold_capacity_per_hour=0 -> Step-5 overflow APPROVE ["HOLD_CAPACITY_EXCEEDED"], credits frozen A-2!
    p2 = build_transition_plan(state, tr)
    commit_transition_plan(state, p2)
    assert p2.response_body["decision"] == "APPROVE"
    assert p2.response_body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert p2.response_body["matched_rules"] == ["R-H"]
    assert state.accounts["A-1"].balance == 15000
    assert state.accounts["A-2"].balance == 10000


# Group 8, 9, 10: Compiler waterfall failover + AST validation + FastAPI 422
def test_group08_09_10_compiler_failover_and_ast_guard() -> None:
    async def run() -> None:
        class _Fail429:
            name = "gemini:429"
            cooldown_until = 0.0

            async def warmup(self) -> None:
                return None

            async def close(self) -> None:
                return None

            async def generate_json(self, _s: str, _u: str, _t: float) -> str:
                raise BackendRateLimitError("429")

        compiler = LLMRuleCompiler([_Fail429(), _Night0EndToEndBackend()])
        rs = await compiler.compile_ruleset(
            {
                "version": "V1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 50000 Taka or more, decline it as an account takeover, freeze the account, and don't check any further rules.",
                    }
                ],
            },
            deadline_sec=3.0,
        )
        assert len(rs.rules) == 1 and rs.rules[0].then.freeze is True

        # Strict AST validator rejects float/bool coercion on gte
        idx, when_d, out, stop = validate_and_normalize_ast({
            "idx": 0,
            "when": {"fact": "counterparty.is_new", "op": "eq", "value": 1},
            "then": {"decision": "HOLD", "reason": "NONE", "freeze": True},
            "stop": False,
        })
        assert idx == 0 and type(when_d["value"]) is int and out.freeze is False and stop is False

    asyncio.run(run())


# Group 11: Raw Validation & Whitelisted Sanitization
def test_group11_raw_validation_and_sanitization() -> None:
    raw = json.dumps({
        "session_id": "S-11",
        "seq": 2,
        "type": "LOGIN",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 10,
            "last_active_days": 1,
            "avg_monthly_out": 0,
            "home_geo": "Dhaka",
            "extra_nested": True,
        },
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": False,
        "amount": 999999,
    }).encode("utf-8")
    parsed, sid, seq, canonical = raw_parse_and_envelope(raw)
    assert sid == "S-11" and seq == 2 and '"amount":999999' in canonical
    clean = validate_and_sanitize_event(parsed)
    assert "amount" not in clean and "extra_nested" not in clean["customer"]

    try:
        raw_parse_and_envelope(b"x" * 1_048_577)
        raise AssertionError("Expected ValidationError400")
    except ValidationError400 as exc:
        assert exc.code == "INVALID_FIELD"
