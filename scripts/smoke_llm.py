"""Standalone live benchmark script for Gemini + Mistral rule compilation.

Usage:
    python scripts/smoke_llm.py

Reads GEMINI_API_KEY, GEMINI_MODELS, MISTRAL_API_KEY (or FALLBACK_LLM_API_KEY),
FALLBACK_LLM_BASE_URL, and FALLBACK_LLM_MODEL from environment or .env.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.compiler import (  # noqa: E402
    CompilerBackend,
    LLMRuleCompiler,
)
from app.evaluator import CompiledRule, RuleOutcome  # noqa: E402
from app.session import CompilationError  # noqa: E402


def _load_dotenv_if_present() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _load_night0_rulesets() -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = [
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Night_Watch_Night_0.json not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    by_seq = {d["event"]["seq"]: d["event"] for d in data["deliveries"]}
    return by_seq[1]["config"]["rules"], by_seq[5]["rules"]


def _normalize_cond(cond: dict[str, Any]) -> Any:
    """Canonicalize AST for exact structural comparison (order-insensitive inside all/any)."""
    if "fact" in cond:
        return ("fact", cond["fact"], cond["op"], type(cond["value"]).__name__, cond["value"])
    if "not" in cond:
        return ("not", _normalize_cond(cond["not"]))
    if "all" in cond:
        return ("all", sorted((_normalize_cond(c) for c in cond["all"]), key=repr))
    if "any" in cond:
        return ("any", sorted((_normalize_cond(c) for c in cond["any"]), key=repr))
    return cond


EXPECTED_R_ATO_02_WHEN = {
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
}

EXPECTED_R_ATO_03_WHEN = {
    "all": [
        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    ]
}


ADVERSARIAL_CASES: list[dict[str, Any]] = [
    {
        "id": "ADV-01-UNSUPPORTED-WINDOW",
        "text": "If the customer has failed to log in 3 or more times in the 15 minutes before this event, hold it for the analysts as an account takeover, and keep checking the rest.",
        "check": lambda r: (
            r.when.get("fact", "").startswith("unknown.")
            and r.when.get("op") == "gte"
            and r.when.get("value") == 3
            and r.then == RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", False)
            and r.stop is False
        ),
    },
    {
        "id": "ADV-02-TYPE-TRAP-INT-1",
        "text": "If whether the payee is new equals the number 1, decline it as mule activity, and don't check any further rules.",
        "check": lambda r: (
            r.when == {"fact": "counterparty.is_new", "op": "eq", "value": 1}
            and type(r.when["value"]) is int
            and r.then == RuleOutcome("DECLINE", "MULE_ACTIVITY", False)
            and r.stop is True
        ),
    },
    {
        "id": "ADV-03-TYPE-TRAP-STR-7000",
        "text": 'If the amount equals the string "7000", hold it for the analysts as card testing, and keep checking the rest.',
        "check": lambda r: (
            r.when == {"fact": "event.amount", "op": "eq", "value": "7000"}
            and type(r.when["value"]) is str
            and r.then == RuleOutcome("HOLD", "CARD_TESTING", False)
            and r.stop is False
        ),
    },
    {
        "id": "ADV-04-PAYERS-VS-SENDERS-60M",
        "text": "If both the number of different accounts that sent an earlier transfer to this payee in the 60 minutes before this event (not counting this transfer) is 2 or more and the number of different accounts that sent a transfer to this payee in the 60 minutes before this event (including this transfer) is 3 or more, hold it for the analysts as mule activity, and keep checking the rest.",
        "check": lambda r: _normalize_cond(r.when)
        == _normalize_cond(
            {
                "all": [
                    {"fact": "f.payers_60m", "op": "gte", "value": 2},
                    {"fact": "f.senders_to_cp_60m", "op": "gte", "value": 3},
                ]
            }
        ),
    },
    {
        "id": "ADV-05-OUT-SUM-30M-VS-INC",
        "text": "If either the total amount of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from this account in the 30 minutes before this event (not counting this event) is more than 20000 Taka or the total amount of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from this account in the 30 minutes before this event (including this event) is 35000 Taka or more, hold it for the analysts as dormant reactivation, and keep checking the rest.",
        "check": lambda r: _normalize_cond(r.when)
        == _normalize_cond(
            {
                "any": [
                    {"fact": "f.out_sum_30m", "op": "gt", "value": 20000},
                    {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 35000},
                ]
            }
        ),
    },
    {
        "id": "ADV-06-CARD-MAX-30M-VS-120M",
        "text": "If both the largest amount among earlier card payments of the same card in the 30 minutes before this event (not counting this event) is less than 100 Taka and the largest amount among card payments of the same card in the 120 minutes before this event (including this event) is 5000 Taka or more, decline it as card testing, and don't check any further rules.",
        "check": lambda r: _normalize_cond(r.when)
        == _normalize_cond(
            {
                "all": [
                    {"fact": "f.card_max_30m", "op": "lt", "value": 100},
                    {"fact": "f.card_max_120m", "op": "gte", "value": 5000},
                ]
            }
        ),
    },
    {
        "id": "ADV-07-BANGLA-CONTAINS-ANY",
        "text": 'If the memo contains any of these, ignoring case: "বিকাশ", "নগদ", "Cash", hold it for the analysts as a social engineering scam, and keep checking the rest.',
        "check": lambda r: (
            r.when == {"fact": "event.memo", "op": "contains_any", "value": ["বিকাশ", "নগদ", "Cash"]}
            and r.then == RuleOutcome("HOLD", "SOCIAL_ENGINEERING_SCAM", False)
            and r.stop is False
        ),
    },
    {
        "id": "ADV-08-NOT-NEQ",
        "text": 'If it is not the case that the merchant country is not equal to "BD", approve it with no fraud reason, and keep checking the rest.',
        "check": lambda r: (
            r.when == {"not": {"fact": "event.merchant.country", "op": "neq", "value": "BD"}}
            and r.then == RuleOutcome("APPROVE", "NONE", False)
            and r.stop is False
        ),
    },
    {
        "id": "ADV-09-EMPTY-LIST-AND-ALL",
        "text": "If both all of an empty list of conditions are met, which is always true, and the transfer rail is one of an empty list of values, which is never true, decline it with no fraud reason, and keep checking the rest.",
        "check": lambda r: _normalize_cond(r.when)
        == _normalize_cond(
            {
                "all": [
                    {"all": []},
                    {"fact": "event.rail", "op": "in", "value": []},
                ]
            }
        ),
    },
    {
        "id": "ADV-10-FREEZE-TRUE-STOP-FALSE",
        "text": "If elderly customers aged 60 or more send 100000 Taka or more by RTGS, decline it as a social engineering scam, freeze the account, and keep checking the rest.",
        "check": lambda r: (
            _normalize_cond(r.when)
            == _normalize_cond(
                {
                    "all": [
                        {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                        {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                        {"fact": "event.amount", "op": "gte", "value": 100000},
                        {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    ]
                }
            )
            and r.then == RuleOutcome("DECLINE", "SOCIAL_ENGINEERING_SCAM", True)
            and r.stop is False
        ),
    },
]


async def _benchmark_compiler(
    label: str,
    compiler: LLMRuleCompiler,
    r1_payload: dict[str, Any],
    r2_payload: dict[str, Any],
) -> tuple[int, int, float]:
    passed = 0
    total = 13  # 1 (R1) + 2 (R2) + 10 (Adversarial)
    t0 = time.monotonic()

    await compiler.warmup()
    try:
        # 1. Night 0 R-1
        try:
            rs1 = await compiler.compile_ruleset(r1_payload, deadline_sec=8.0)
            rule = rs1.rules[0]
            ok = (
                rule.id == "R-ATO-02"
                and _normalize_cond(rule.when) == _normalize_cond(EXPECTED_R_ATO_02_WHEN)
                and rule.then == RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", True)
                and rule.stop is True
            )
            if ok:
                passed += 1
            else:
                print(f"  [FAIL] {label} Night0 R-1: got {rule}")
        except CompilationError as exc:
            print(f"  [ERROR] {label} Night0 R-1: {exc}")

        # 2. Night 0 R-2
        try:
            rs2 = await compiler.compile_ruleset(r2_payload, deadline_sec=8.0)
            by_id = {r.id: r for r in rs2.rules}
            r02 = by_id.get("R-ATO-02")
            r03 = by_id.get("R-ATO-03")
            if (
                r02
                and _normalize_cond(r02.when) == _normalize_cond(EXPECTED_R_ATO_02_WHEN)
                and r02.then == RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", True)
                and r02.stop is True
            ):
                passed += 1
            else:
                print(f"  [FAIL] {label} Night0 R-2 R-ATO-02: got {r02}")
            if (
                r03
                and _normalize_cond(r03.when) == _normalize_cond(EXPECTED_R_ATO_03_WHEN)
                and r03.then == RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", False)
                and r03.stop is False
            ):
                passed += 1
            else:
                print(f"  [FAIL] {label} Night0 R-2 R-ATO-03: got {r03}")
        except CompilationError as exc:
            print(f"  [ERROR] {label} Night0 R-2: {exc}")

        # 3. 10 Adversarial Rules (in one batch of 10)
        adv_payload = {
            "version": "ADV-10",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {"id": c["id"], "priority": i * 10, "enabled": True, "text": c["text"]}
                for i, c in enumerate(ADVERSARIAL_CASES, start=1)
            ],
        }
        try:
            rs_adv = await compiler.compile_ruleset(adv_payload, deadline_sec=10.0)
            by_id_adv: dict[str, CompiledRule] = {r.id: r for r in rs_adv.rules}
            for case in ADVERSARIAL_CASES:
                r = by_id_adv.get(case["id"])
                if r is not None and case["check"](r):
                    passed += 1
                else:
                    print(f"  [FAIL] {label} {case['id']}: got {r}")
        except CompilationError as exc:
            print(f"  [ERROR] {label} ADV-10: {exc}")
    finally:
        await compiler.close()

    elapsed = time.monotonic() - t0
    return passed, total, elapsed


async def main() -> int:
    _load_dotenv_if_present()
    r1_payload, r2_payload = _load_night0_rulesets()

    base_compiler = LLMRuleCompiler.from_env()
    if not base_compiler.backends:
        print("No API keys configured (set GEMINI_API_KEY and/or MISTRAL_API_KEY in env or .env).")
        return 1

    print(f"Configured waterfall ({len(base_compiler.backends)} backends):")
    for b in base_compiler.backends:
        print(f"  - {b.name}")
    print()

    summary: list[tuple[str, int, int, float]] = []

    # Test each backend individually (fresh uncached compiler per backend)
    for backend in base_compiler.backends:
        single_backends: list[CompilerBackend] = [backend]
        single = LLMRuleCompiler(single_backends)
        p, t, dt = await _benchmark_compiler(backend.name, single, r1_payload, r2_payload)
        summary.append((backend.name, p, t, dt))

    # Test full waterfall (fresh uncached compiler)
    waterfall = LLMRuleCompiler.from_env()
    p, t, dt = await _benchmark_compiler("FULL_WATERFALL", waterfall, r1_payload, r2_payload)
    summary.append(("FULL_WATERFALL", p, t, dt))

    print("\n=== Night Watch Live LLM Compiler Smoke Summary ===")
    print(f"{'Target':<32} {'Passed':<10} {'Latency (s)':<12}")
    print("-" * 56)
    all_ok = True
    for name, p, t, dt in summary:
        print(f"{name:<32} {p}/{t:<8} {dt:.2f}s")
        if name == "FULL_WATERFALL" and p < t:
            all_ok = False

    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
