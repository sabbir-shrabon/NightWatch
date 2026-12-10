"""Deterministic AST evaluator (10 operators, 3 combinators) and isolated rule aggregation."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

from app.facts import EvalContext

DEDUPLICATE_REASONS = True

_DECISION_RANK: dict[str, int] = {
    "APPROVE": 0,
    "HOLD": 1,
    "DECLINE": 2,
}


@dataclass(slots=True, frozen=True)
class RuleOutcome:
    """Outcome of a rule or ruleset default."""

    decision: str
    reason: str
    freeze: bool = False


@dataclass(slots=True, frozen=True)
class CompiledRule:
    """One compiled rule ready for deterministic AST evaluation."""

    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    then: RuleOutcome
    stop: bool


@dataclass(slots=True, frozen=True)
class CompiledRuleset:
    """Complete compiled ruleset active for a session."""

    version: str
    default: RuleOutcome
    rules: list[CompiledRule]


def _is_strict_int(value: Any) -> bool:
    """Return True iff value is an int and NOT a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _strict_eq(a: Any, b: Any) -> bool:
    """Strict JSON-typed equality: 1 != True, 0 != False, '7000' != 7000."""
    return type(a) is type(b) and a == b


def _sorted_enabled_rules(ruleset: CompiledRuleset) -> list[CompiledRule]:
    """Return enabled rules ordered by ascending priority, tie-broken by Unicode code-point id."""
    return sorted(
        (r for r in ruleset.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )


def _collect_facts_from_condition(
    cond: dict[str, Any], seen: set[str], out: list[str]
) -> None:
    if not isinstance(cond, dict):
        return
    if "fact" in cond:
        fact_name = cond["fact"]
        if isinstance(fact_name, str) and fact_name not in seen:
            seen.add(fact_name)
            out.append(fact_name)
        return
    if "all" in cond:
        children = cond["all"]
        if isinstance(children, list):
            for child in children:
                _collect_facts_from_condition(child, seen, out)
        return
    if "any" in cond:
        children = cond["any"]
        if isinstance(children, list):
            for child in children:
                _collect_facts_from_condition(child, seen, out)
        return
    if "not" in cond:
        _collect_facts_from_condition(cond["not"], seen, out)


def extract_referenced_facts(ruleset: CompiledRuleset) -> list[str]:
    """Collect all fact keywords referenced by enabled rules in deterministic evaluation order."""
    seen: set[str] = set()
    out: list[str] = []
    for rule in _sorted_enabled_rules(ruleset):
        _collect_facts_from_condition(rule.when, seen, out)
    return out


def evaluate_condition(cond: dict[str, Any], ctx: EvalContext) -> bool:
    """Evaluate a compiled AST condition against EvalContext. Never raises on missing/mismatched types."""
    if not isinstance(cond, dict):
        return False

    if "all" in cond:
        children = cond["all"]
        if not isinstance(children, list):
            return False
        return all(evaluate_condition(child, ctx) for child in children)

    if "any" in cond:
        children = cond["any"]
        if not isinstance(children, list):
            return False
        return any(evaluate_condition(child, ctx) for child in children)

    if "not" in cond:
        return not evaluate_condition(cond["not"], ctx)

    if "fact" not in cond or "op" not in cond:
        return False

    fact_name = cond["fact"]
    op = cond["op"]
    val = cond.get("value")

    if not isinstance(fact_name, str) or not isinstance(op, str):
        return False

    fact_val = ctx.get_fact(fact_name)

    if op == "is_missing":
        return fact_val is None

    # Rule Language §1.4: For every operator except is_missing, a missing/null fact is False
    # (including neq and not_in).
    if fact_val is None:
        return False

    if op == "eq":
        if val is None or type(fact_val) is not type(val):
            return False
        return fact_val == val

    if op == "neq":
        if val is None or type(fact_val) is not type(val):
            return False
        return fact_val != val

    if op == "gt":
        if not (_is_strict_int(fact_val) and _is_strict_int(val)):
            return False
        return fact_val > val

    if op == "gte":
        if not (_is_strict_int(fact_val) and _is_strict_int(val)):
            return False
        return fact_val >= val

    if op == "lt":
        if not (_is_strict_int(fact_val) and _is_strict_int(val)):
            return False
        return fact_val < val

    if op == "lte":
        if not (_is_strict_int(fact_val) and _is_strict_int(val)):
            return False
        return fact_val <= val

    if op == "in":
        if not isinstance(val, list):
            return False
        return any(_strict_eq(fact_val, item) for item in val)

    if op == "not_in":
        if not isinstance(val, list):
            return False
        return not any(_strict_eq(fact_val, item) for item in val)

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(val, list):
            return False
        if not val:
            return False
        if not all(isinstance(needle, str) for needle in val):
            return False
        haystack = unicodedata.normalize("NFC", fact_val).lower()
        return any(
            unicodedata.normalize("NFC", needle).lower() in haystack
            for needle in val
        )

    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset, ctx: EvalContext
) -> list[CompiledRule]:
    """Evaluate enabled rules in (priority ASC, id ASC code-point) order with stop short-circuit."""
    matched: list[CompiledRule] = []
    for rule in _sorted_enabled_rules(ruleset):
        if evaluate_condition(rule.when, ctx):
            matched.append(rule)
            if rule.stop:
                break
    return matched


# [ASSUMPTION] Isolated multi-rule aggregation policy:
# Precedence DECLINE > HOLD > APPROVE; matched_rules in evaluation order;
# deduplicated reasons (when DEDUPLICATE_REASONS=True), dropping "NONE" if any fraud reason exists.
def aggregate_rule_outcomes(
    matched: list[CompiledRule], default: RuleOutcome
) -> tuple[str, list[str], list[str], bool]:
    """Aggregate matched rule outcomes into (decision, reason_codes, matched_ids, should_freeze)."""
    if not matched:
        return (default.decision, [default.reason], [], False)

    decision = max(
        (rule.then.decision for rule in matched),
        key=lambda d: _DECISION_RANK[d],
    )
    matched_ids = [rule.id for rule in matched]

    raw_reasons = [rule.then.reason for rule in matched]
    if DEDUPLICATE_REASONS:
        ordered_reasons = list(dict.fromkeys(raw_reasons))
    else:
        ordered_reasons = raw_reasons

    fraud_reasons = [rc for rc in ordered_reasons if rc != "NONE"]
    reason_codes = fraud_reasons if fraud_reasons else ["NONE"]

    should_freeze = (decision == "DECLINE") and any(
        rule.then.decision == "DECLINE" and rule.then.freeze
        for rule in matched
    )

    return (decision, reason_codes, matched_ids, should_freeze)
