"""Phase 3 comprehensive verification suite for app/evaluator.py and app/ledger.py."""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.evaluator import (
    CompiledRule,
    CompiledRuleset,
    RuleOutcome,
    aggregate_rule_outcomes,
    evaluate_condition,
    evaluate_ruleset,
    extract_referenced_facts,
)
from app.facts import EvalContext, EventHistory
from app.ledger import (
    InvariantViolationError,
    LedgerState,
    TransitionPlan,
    build_transition_plan,
    commit_transition_plan,
    verify_invariants,
)
from app.models import BD_TZ, validate_and_sanitize_event

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_T = datetime(2026, 12, 10, 23, 0, 0, tzinfo=BD_TZ)


def _ts(offset_sec: int) -> str:
    return (BASE_T + timedelta(seconds=offset_sec)).strftime("%Y-%m-%dT%H:%M:%S+06:00")


def _cust(cid: str = "C-1", *, home_geo: str = "Dhaka", avg_monthly_out: int = 30000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def _env(seq: int, evt_type: str, offset_sec: int) -> dict[str, Any]:
    t = _ts(offset_sec)
    return {
        "session_id": "S-p3",
        "seq": seq,
        "type": evt_type,
        "ts": t,
        "received_at": t,
    }


def _session_start(
    *,
    accounts: list[dict[str, Any]] | None = None,
    hold_capacity: int = 2,
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
    offset_sec: int = 0,
) -> dict[str, Any]:
    return {
        **_env(1, "SESSION_START", offset_sec),
        "config": {
            "night_start": _ts(0),
            "night_end": _ts(21600),
            "hold_capacity_per_hour": hold_capacity,
            "gap_timeout_ms": 1500,
            "accounts": accounts
            or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 50000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": [],
            },
        },
    }


def _transfer(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 10000,
    rail: str = "NPSB",
    cp_acct: str = "X-900",
    first_seen: str | None = None,
    memo: str | None = "test",
    geo: str = "Dhaka",
) -> dict[str, Any]:
    return {
        **_env(seq, "TRANSFER", offset_sec),
        "customer": _cust(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": geo,
        "counterparty": {
            "account_id": cp_acct,
            "bank": "Byte City Bank" if rail == "INTERNAL" else "Eastern Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
        "memo": memo,
    }


def _apply(
    state: LedgerState,
    event: dict[str, Any],
    *,
    compiled_ruleset: CompiledRuleset | None = None,
    compile_failed: bool = False,
) -> TransitionPlan:
    plan = build_transition_plan(
        state, event, compiled_ruleset=compiled_ruleset, compile_failed=compile_failed
    )
    verify_invariants(state, plan)
    commit_transition_plan(state, plan)
    return plan


# ---------------------------------------------------------------------------
# 1. All 10 Operators, 3 Combinators, Depth-5 Nesting & Bangla NFC
# ---------------------------------------------------------------------------


def test_all_10_operators_3_combinators_depth5_and_bangla_nfc() -> None:
    hist = EventHistory()
    # Decomposed Bangla string (NFD) vs composed (NFC) in rule needle
    bangla_nfc = unicodedata.normalize("NFC", "বিকাশ ক্যাশআউট")
    bangla_nfd = unicodedata.normalize("NFD", "বিকাশ ক্যাশআউট")
    tr = _transfer(2, 60, amount=(1 << 60) + 5, memo=f"Urgent {bangla_nfd} Cash", first_seen=None)
    ctx = EvalContext(tr, hist, account_balance=1 << 62)

    # eq / neq (case-sensitive, no trimming)
    assert evaluate_condition({"fact": "event.rail", "op": "eq", "value": "NPSB"}, ctx) is True
    assert evaluate_condition({"fact": "event.rail", "op": "eq", "value": "npsb"}, ctx) is False
    assert evaluate_condition({"fact": "event.rail", "op": "eq", "value": "NPSB "}, ctx) is False
    assert evaluate_condition({"fact": "event.rail", "op": "neq", "value": "RTGS"}, ctx) is True
    assert evaluate_condition({"fact": "event.rail", "op": "neq", "value": "NPSB"}, ctx) is False

    # gt / gte / lt / lte with arbitrary-precision >53-bit ints
    big = 1 << 60
    assert evaluate_condition({"fact": "event.amount", "op": "gt", "value": big + 4}, ctx) is True
    assert evaluate_condition({"fact": "event.amount", "op": "gt", "value": big + 5}, ctx) is False
    assert evaluate_condition({"fact": "event.amount", "op": "gte", "value": big + 5}, ctx) is True
    assert evaluate_condition({"fact": "event.amount", "op": "lt", "value": big + 6}, ctx) is True
    assert evaluate_condition({"fact": "event.amount", "op": "lt", "value": big + 5}, ctx) is False
    assert evaluate_condition({"fact": "event.amount", "op": "lte", "value": big + 5}, ctx) is True

    # in / not_in (including empty lists)
    assert evaluate_condition({"fact": "event.rail", "op": "in", "value": ["RTGS", "NPSB"]}, ctx) is True
    assert evaluate_condition({"fact": "event.rail", "op": "in", "value": []}, ctx) is False
    assert evaluate_condition({"fact": "event.rail", "op": "not_in", "value": ["RTGS", "BEFTN"]}, ctx) is True
    assert evaluate_condition({"fact": "event.rail", "op": "not_in", "value": []}, ctx) is True

    # contains_any (case-insensitive, Bangla NFC normalization, empty list, empty string needle)
    assert evaluate_condition({"fact": "event.memo", "op": "contains_any", "value": [bangla_nfc]}, ctx) is True
    assert evaluate_condition({"fact": "event.memo", "op": "contains_any", "value": ["URGENT"]}, ctx) is True
    assert evaluate_condition({"fact": "event.memo", "op": "contains_any", "value": ["nope"]}, ctx) is False
    assert evaluate_condition({"fact": "event.memo", "op": "contains_any", "value": []}, ctx) is False
    assert evaluate_condition({"fact": "event.memo", "op": "contains_any", "value": [""]}, ctx) is True

    # is_missing (ignores value)
    assert evaluate_condition({"fact": "event.counterparty.first_seen", "op": "is_missing", "value": None}, ctx) is True
    assert evaluate_condition({"fact": "event.memo", "op": "is_missing", "value": "ignored"}, ctx) is False

    # Empty all -> True, empty any -> False
    assert evaluate_condition({"all": []}, ctx) is True
    assert evaluate_condition({"any": []}, ctx) is False

    # Depth-5 nested combinators: all -> any -> not -> all -> any -> leaf
    depth5 = {
        "all": [
            {
                "any": [
                    {
                        "not": {
                            "all": [
                                {
                                    "any": [
                                        {"fact": "event.rail", "op": "eq", "value": "RTGS"}
                                    ]
                                }
                            ]
                        }
                    }
                ]
            }
        ]
    }
    assert evaluate_condition(depth5, ctx) is True


def test_missing_facts_and_strict_typing_edge_cases() -> None:
    hist = EventHistory()
    tr = _transfer(2, 60, amount=7000, first_seen=None, memo=None)
    ctx = EvalContext(tr, hist, account_balance=50000)

    # Missing fact -> False on ALL 9 non-is_missing ops, INCLUDING neq and not_in
    for op, val in [
        ("eq", "hello"),
        ("neq", "hello"),
        ("gt", 0),
        ("gte", 0),
        ("lt", 100),
        ("lte", 100),
        ("in", ["a"]),
        ("not_in", ["a"]),
        ("not_in", []),
        ("contains_any", ["a"]),
    ]:
        assert evaluate_condition({"fact": "event.memo", "op": op, "value": val}, ctx) is False
        assert evaluate_condition({"fact": "unknown.risk_score", "op": op, "value": val}, ctx) is False

    # Wrapping `not` flips False -> True on missing neq / not_in
    assert evaluate_condition({"not": {"fact": "event.memo", "op": "neq", "value": "hello"}}, ctx) is True
    assert evaluate_condition({"not": {"fact": "event.memo", "op": "not_in", "value": ["a"]}}, ctx) is True

    # Strict typing: bool != int, str != int
    # counterparty.is_new is True (bool)
    assert evaluate_condition({"fact": "counterparty.is_new", "op": "eq", "value": 1}, ctx) is False
    assert evaluate_condition({"fact": "counterparty.is_new", "op": "neq", "value": 1}, ctx) is False
    assert evaluate_condition({"fact": "counterparty.is_new", "op": "gt", "value": 0}, ctx) is False
    assert evaluate_condition({"fact": "counterparty.is_new", "op": "in", "value": [1, "true"]}, ctx) is False
    assert evaluate_condition({"fact": "counterparty.is_new", "op": "not_in", "value": [1, "true"]}, ctx) is True

    # event.amount is 7000 (int)
    assert evaluate_condition({"fact": "event.amount", "op": "eq", "value": "7000"}, ctx) is False
    assert evaluate_condition({"fact": "event.amount", "op": "neq", "value": "7000"}, ctx) is False
    assert evaluate_condition({"fact": "event.amount", "op": "contains_any", "value": ["7"]}, ctx) is False

    # event.customer.last_active_days is 1 (int): 1 in [True] -> False, 1 not_in [True] -> True
    assert evaluate_condition({"fact": "event.customer.last_active_days", "op": "in", "value": [True]}, ctx) is False
    assert evaluate_condition({"fact": "event.customer.last_active_days", "op": "not_in", "value": [True]}, ctx) is True


# ---------------------------------------------------------------------------
# 2. Priority, Code-Point Ties, Stop Short-Circuit & Aggregation
# ---------------------------------------------------------------------------


def test_priority_codepoint_ties_stop_and_facts_of_all_enabled_rules() -> None:
    state = LedgerState()
    rules = CompiledRuleset(
        version="R-TIE",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[
            # Same priority 10: Unicode code-point order is "R-10" < "R-2" < "R-A" < "R-a"
            CompiledRule(
                id="R-a",
                priority=10,
                enabled=True,
                when={"fact": "f.out_count_10m", "op": "gte", "value": 0},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=False),
                stop=False,
            ),
            CompiledRule(
                id="R-2",
                priority=10,
                enabled=True,
                when={"fact": "f.failed_logins_45m", "op": "gte", "value": 0},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
                stop=True,  # stops BEFORE R-A and R-a!
            ),
            CompiledRule(
                id="R-10",
                priority=10,
                enabled=True,
                when={"fact": "counterparty.is_new", "op": "eq", "value": True},
                then=RuleOutcome("APPROVE", "NONE", freeze=False),
                stop=False,
            ),
            CompiledRule(
                id="R-A",
                priority=10,
                enabled=True,
                when={"fact": "f.mins_since_sim_swap", "op": "is_missing", "value": None},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=False,
            ),
            # Disabled rule: MUST be skipped AND its fact f.card_30m MUST NOT appear in response facts
            CompiledRule(
                id="R-DISABLED",
                priority=1,
                enabled=False,
                when={"fact": "f.card_30m", "op": "gte", "value": 0},
                then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=True),
                stop=True,
            ),
        ],
    )

    _apply(state, _session_start(), compiled_ruleset=rules)

    # Verify extracted referenced facts include R-A and R-a (enabled) but exclude R-DISABLED!
    ref = extract_referenced_facts(rules)
    assert ref == [
        "counterparty.is_new",
        "f.failed_logins_45m",
        "f.mins_since_sim_swap",
        "f.out_count_10m",
    ]
    assert "f.card_30m" not in ref

    plan = _apply(state, _transfer(2, 60))
    body = plan.response_body
    # Evaluation order: R-10 (match, stop=False), R-2 (match, stop=True -> halts!)
    assert body["matched_rules"] == ["R-10", "R-2"]
    assert body["decision"] == "HOLD"  # HOLD > APPROVE; R-A/R-a did not run
    assert body["reason_codes"] == ["ACCOUNT_TAKEOVER"]  # "NONE" from R-10 dropped
    # Even though R-2 stopped before R-A and R-a, `facts` STILL carries ALL enabled rules' facts!
    assert body["facts"] == {
        "counterparty.is_new": True,
        "f.failed_logins_45m": 0,
        "f.mins_since_sim_swap": None,
        "f.out_count_10m": 0,
    }


def test_multi_rule_aggregation_precedence_dedup_and_non_matching_stop() -> None:
    rules = CompiledRuleset(
        version="R-AGG",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[
            # Non-matching stop=True has NO effect
            CompiledRule(
                id="R-01",
                priority=1,
                enabled=True,
                when={"fact": "event.amount", "op": "gt", "value": 999999},
                then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-02",
                priority=2,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 100},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=True),  # HOLD freeze ignored
                stop=False,
            ),
            CompiledRule(
                id="R-03",
                priority=3,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 100},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=False),  # duplicate reason
                stop=False,
            ),
            CompiledRule(
                id="R-04",
                priority=4,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 100},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY", freeze=False),
                stop=False,
            ),
        ],
    )
    ctx = EvalContext(_transfer(2, 60, amount=500), EventHistory(), account_balance=10000)
    matched = evaluate_ruleset(rules, ctx)
    decision, reasons, matched_ids, should_freeze = aggregate_rule_outcomes(matched, rules.default)
    assert matched_ids == ["R-02", "R-03", "R-04"]
    assert decision == "DECLINE"
    assert reasons == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]  # deduplicated in order
    assert should_freeze is False  # only R-02 (HOLD) had freeze=True, not R-03 (DECLINE)


# ---------------------------------------------------------------------------
# 3. Full 7-Step Pipeline, Capacity Overflow, Cross-Midnight Hours & Freeze
# ---------------------------------------------------------------------------


def test_seven_step_pipeline_freeze_insufficient_capacity_and_internal_credit() -> None:
    state = LedgerState()
    # Rule 1: amount >= 50000 -> DECLINE + FREEZE
    # Rule 2: amount >= 10000 -> HOLD
    ruleset = CompiledRuleset(
        version="R-PIPE",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[
            CompiledRule(
                id="R-FREEZE",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 50000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD",
                priority=20,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 10000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY", freeze=False),
                stop=False,
            ),
        ],
    )
    _apply(state, _session_start(hold_capacity=1), compiled_ruleset=ruleset)

    # 1) Freeze A-2 first by triggering R-FREEZE on A-2 (50000 >= 50000, balance == 50000)
    p_freeze = _apply(state, _transfer(2, 10, cid="C-2", account_id="A-2", amount=50000))
    assert p_freeze.response_body["decision"] == "DECLINE"
    assert p_freeze.response_body["actions"] == [{"type": "FREEZE", "account_id": "A-2"}]
    assert p_freeze.response_body["balance_after"] == 50000
    assert state.accounts["A-2"].frozen is True

    # 2) Step 2: Money-out from frozen A-2 -> DECLINE ACCOUNT_FROZEN (no facts!)
    p_frozen_out = _apply(state, _transfer(3, 20, cid="C-2", account_id="A-2", amount=100))
    assert p_frozen_out.response_body["decision"] == "DECLINE"
    assert p_frozen_out.response_body["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert p_frozen_out.response_body["matched_rules"] == []
    assert p_frozen_out.response_body["actions"] == []
    assert "facts" not in p_frozen_out.response_body
    assert p_frozen_out.response_body["balance_after"] == 50000

    # 3) Step 1: Money-in into frozen A-2 STILL succeeds (no facts!)
    sal = {
        **_env(4, "SALARY_CREDIT", 30),
        "customer": _cust("C-2"),
        "account_id": "A-2",
        "amount": 5000,
        "source": "Employer",
    }
    p_sal = _apply(state, sal)
    assert p_sal.response_body["decision"] == "APPROVE"
    assert p_sal.response_body["reason_codes"] == ["NONE"]
    assert p_sal.response_body["balance_after"] == 55000
    assert "facts" not in p_sal.response_body

    # 4) Step 3: Insufficient funds on A-1 (balance 100000 < 200000) -> DECLINE INSUFFICIENT_FUNDS
    p_insuff = _apply(state, _transfer(5, 40, cid="C-1", account_id="A-1", amount=200000))
    assert p_insuff.response_body["decision"] == "DECLINE"
    assert p_insuff.response_body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert p_insuff.response_body["matched_rules"] == []
    assert "facts" not in p_insuff.response_body
    assert p_insuff.response_body["balance_after"] == 100000

    # 5) Universal history: Step-3 declined transfer at seq 5 IS recorded in history!
    ctx_check = EvalContext(_transfer(6, 50, cid="C-1", account_id="A-1", amount=100), state.history)
    assert ctx_check.get_fact("f.out_count_10m") == 1

    # 6) First HOLD in hour 2026-12-10T23 uses the single slot (capacity=1); INTERNAL receiver NOT credited yet
    p_hold1 = _apply(
        state,
        _transfer(6, 60, cid="C-1", account_id="A-1", amount=10000, rail="INTERNAL", cp_acct="A-2"),
    )
    assert p_hold1.response_body["decision"] == "HOLD"
    assert p_hold1.response_body["matched_rules"] == ["R-HOLD"]
    assert p_hold1.response_body["balance_after"] == 90000
    assert state.accounts["A-2"].balance == 55000  # NOT credited yet
    assert state.holds_per_hour["2026-12-10T23"] == 1

    # 7) Second HOLD in same hour overflows -> Step 5 APPROVE ["HOLD_CAPACITY_EXCEEDED"],
    #    KEEPS matched_rules=["R-HOLD"], immediately credits frozen INTERNAL receiver A-2,
    #    and does NOT consume additional hold capacity!
    p_overflow = _apply(
        state,
        _transfer(7, 120, cid="C-1", account_id="A-1", amount=12000, rail="INTERNAL", cp_acct="A-2"),
    )
    assert p_overflow.response_body["decision"] == "APPROVE"
    assert p_overflow.response_body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert p_overflow.response_body["matched_rules"] == ["R-HOLD"]
    assert p_overflow.response_body["balance_after"] == 78000
    assert state.accounts["A-2"].balance == 67000  # 55000 + 12000 immediately credited to frozen A-2!
    assert state.holds_per_hour["2026-12-10T23"] == 1  # unchanged!
    assert 7 not in state.holds

    # 8) Crossing midnight to 2026-12-11T00:05:00+06:00 (offset +3900s) opens a fresh hourly capacity bucket!
    p_hold_next_hr = _apply(
        state,
        _transfer(8, 3900, cid="C-1", account_id="A-1", amount=10000, rail="NPSB", cp_acct="X-1"),
    )
    assert p_hold_next_hr.response_body["decision"] == "HOLD"
    assert state.holds_per_hour["2026-12-11T00"] == 1


# ---------------------------------------------------------------------------
# 4. Analyst Verdicts: Hold Release/Capture, Capacity Non-Refund & Confirmed Fraud
# ---------------------------------------------------------------------------


def test_analyst_verdicts_release_capture_idempotency_and_confirmed_fraud() -> None:
    state = LedgerState()
    ruleset = CompiledRuleset(
        version="R-V",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[
            CompiledRule(
                id="R-HOLD",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 10000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY", freeze=False),
                stop=False,
            ),
            CompiledRule(
                id="R-CF",
                priority=20,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "SOCIAL_ENGINEERING_SCAM", freeze=False),
                stop=False,
            ),
        ],
    )
    _apply(state, _session_start(hold_capacity=2), compiled_ruleset=ruleset)

    # Freeze A-2 so we also verify LEGIT capture credits a frozen INTERNAL receiver
    state.accounts["A-2"].frozen = True

    # seq 2: OPEN HOLD on NPSB transfer to X-BAD (10000) -> balance 90000
    _apply(state, _transfer(2, 10, account_id="A-1", amount=10000, rail="NPSB", cp_acct="X-BAD"))
    # seq 3: OPEN HOLD on INTERNAL transfer to A-2 (15000) -> balance 75000
    _apply(state, _transfer(3, 20, account_id="A-1", amount=15000, rail="INTERNAL", cp_acct="A-2"))
    # seq 4: APPROVED transfer to X-APPR (5000) -> balance 70000
    _apply(state, _transfer(4, 30, account_id="A-1", amount=5000, rail="NPSB", cp_acct="X-APPR"))
    assert state.holds_per_hour["2026-12-10T23"] == 2

    # FRAUD on seq 2 -> releases hold (balance +10000 -> 80000), marks X-BAD confirmed fraud,
    # and NEVER refunds hold capacity!
    p_v1 = _apply(state, {**_env(5, "ANALYST_VERDICT", 40), "ref_seq": 2, "verdict": "FRAUD"})
    assert p_v1.response_body == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
    assert state.accounts["A-1"].balance == 80000
    assert state.holds[2].status == "RELEASED"
    assert state.holds_per_hour["2026-12-10T23"] == 2  # NEVER refunded
    assert "X-BAD" in state.confirmed_fraud_payees

    # Repeated / contradictory LEGIT on already-RELEASED seq 2 -> NO money effect!
    _apply(state, {**_env(6, "ANALYST_VERDICT", 50), "ref_seq": 2, "verdict": "LEGIT"})
    assert state.accounts["A-1"].balance == 80000
    assert state.holds[2].status == "RELEASED"

    # LEGIT on seq 3 (OPEN INTERNAL hold) -> CAPTURED, credits frozen A-2 (+15000 -> 65000)
    _apply(state, {**_env(7, "ANALYST_VERDICT", 60), "ref_seq": 3, "verdict": "LEGIT"})
    assert state.holds[3].status == "CAPTURED"
    assert state.accounts["A-1"].balance == 80000
    assert state.accounts["A-2"].balance == 65000

    # Contradictory FRAUD on already-CAPTURED seq 3 -> NO money effect, BUT STILL marks A-2 confirmed fraud!
    _apply(state, {**_env(8, "ANALYST_VERDICT", 70), "ref_seq": 3, "verdict": "FRAUD"})
    assert state.accounts["A-1"].balance == 80000
    assert state.accounts["A-2"].balance == 65000
    assert state.holds[3].status == "CAPTURED"
    assert "A-2" in state.confirmed_fraud_payees

    # FRAUD on APPROVED seq 4 (X-APPR) -> NO money effect, STILL sets counterparty.confirmed_fraud = True!
    _apply(state, {**_env(9, "ANALYST_VERDICT", 80), "ref_seq": 4, "verdict": "FRAUD"})
    assert state.accounts["A-1"].balance == 80000
    assert "X-APPR" in state.confirmed_fraud_payees

    # Unknown / future ref_seq -> NO money effect
    _apply(state, {**_env(10, "ANALYST_VERDICT", 90), "ref_seq": 999, "verdict": "FRAUD"})
    assert state.accounts["A-1"].balance == 80000

    # Subsequent transfer to X-APPR now triggers R-CF via counterparty.confirmed_fraud == True!
    p_cf = _apply(state, _transfer(11, 100, account_id="A-1", amount=1000, rail="NPSB", cp_acct="X-APPR"))
    assert p_cf.response_body["decision"] == "DECLINE"
    assert p_cf.response_body["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
    assert p_cf.response_body["facts"]["counterparty.confirmed_fraud"] is True


# ---------------------------------------------------------------------------
# 5. 422 Compile Failure Semantics, Plan Immutability & Invariant Verification
# ---------------------------------------------------------------------------


def test_compile_failure_422_semantics_and_plan_immutability() -> None:
    # 1) SESSION_START compile_failed=True -> 422, accounts initialized, empty ruleset using default
    state = LedgerState()
    start_evt = _session_start(default_decision="HOLD", default_reason="MULE_ACTIVITY", hold_capacity=5)
    plan_422 = build_transition_plan(state, start_evt, compile_failed=True)
    # State MUST NOT be mutated before commit!
    assert state.accounts == {}
    assert state.active_ruleset is None
    assert plan_422.http_status == 422
    assert plan_422.response_body == {"error": "COMPILATION_FAILED"}

    commit_transition_plan(state, plan_422)
    assert "A-1" in state.accounts
    assert state.active_ruleset is not None
    assert state.active_ruleset.rules == []
    assert state.active_ruleset.default == RuleOutcome("HOLD", "MULE_ACTIVITY")

    # Money-out event reaches rule engine and gets ruleset's default (HOLD / MULE_ACTIVITY)
    p_def = _apply(state, _transfer(2, 60, amount=1000))
    assert p_def.response_body["decision"] == "HOLD"
    assert p_def.response_body["reason_codes"] == ["MULE_ACTIVITY"]

    # 2) Activate a valid ruleset via RULES_UPDATE, then fail a second RULES_UPDATE -> previous kept!
    r_good = CompiledRuleset(
        version="R-GOOD",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[
            CompiledRule(
                id="R-1",
                priority=1,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 5000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=False),
                stop=True,
            )
        ],
    )
    upd1 = {
        **_env(3, "RULES_UPDATE", 120),
        "rules": {"version": "R-GOOD", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
    }
    _apply(state, upd1, compiled_ruleset=r_good)
    assert state.active_ruleset == r_good

    upd2 = {
        **_env(4, "RULES_UPDATE", 180),
        "rules": {"version": "R-BAD", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
    }
    p_bad = _apply(state, upd2, compile_failed=True)
    assert p_bad.http_status == 422
    assert p_bad.response_body == {"error": "COMPILATION_FAILED"}
    assert state.active_ruleset == r_good  # unchanged!

    # 3) verify_invariants rejects negative resulting balance
    bad_plan = TransitionPlan(
        event=_transfer(5, 240, amount=100),
        http_status=200,
        response_body={
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": 0,
            "explanation": "ok",
        },
        balance_deltas={"A-1": -999999999},
    )
    with pytest.raises(InvariantViolationError):
        verify_invariants(state, bad_plan)


# ---------------------------------------------------------------------------
# 6. Night 0 End-to-End Golden Replay (Seq 1..7)
# ---------------------------------------------------------------------------


def test_night_0_end_to_end_golden_replay() -> None:
    candidates = [
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ]
    night0_path = next((p for p in candidates if p.exists()), None)
    assert night0_path is not None, "Night_Watch_Night_0.json not found"

    night0 = json.loads(night0_path.read_text(encoding="utf-8"))
    by_seq = {d["event"]["seq"]: d for d in night0["deliveries"]}

    # Official compiled R-1 and R-2 from Night_Watch_Rule_Language.pdf §1.7 (page 8)
    r_ato_02 = CompiledRule(
        id="R-ATO-02",
        priority=10,
        enabled=True,
        when={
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
        then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
        stop=True,
    )
    r_ato_03 = CompiledRule(
        id="R-ATO-03",
        priority=20,
        enabled=True,
        when={
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        },
        then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
        stop=False,
    )

    compiled_r1 = CompiledRuleset(
        version="R-1",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[r_ato_02],
    )
    compiled_r2 = CompiledRuleset(
        version="R-2",
        default=RuleOutcome("APPROVE", "NONE"),
        rules=[r_ato_02, r_ato_03],
    )

    state = LedgerState()
    for seq in range(1, 8):
        delivery = by_seq[seq]
        event = validate_and_sanitize_event(delivery["event"])
        rs = None
        if event["type"] == "SESSION_START":
            rs = compiled_r1
        elif event["type"] == "RULES_UPDATE":
            rs = compiled_r2

        plan = _apply(state, event, compiled_ruleset=rs)
        assert plan.http_status == delivery["status"]

        expected = delivery["body"]
        actual = plan.response_body

        assert actual["decision"] == expected["decision"]
        assert actual["reason_codes"] == expected["reason_codes"]
        assert actual["matched_rules"] == expected["matched_rules"]
        assert actual["actions"] == expected["actions"]

        if "balance_after" in expected:
            assert actual["balance_after"] == expected["balance_after"]
        if "facts" in expected:
            assert actual["facts"] == expected["facts"]
        if "explanation" in expected:
            assert isinstance(actual["explanation"], str) and len(actual["explanation"]) > 0
