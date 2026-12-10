"""Banking state machines, 7-step money decision pipeline, and atomic TransitionPlan commit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.evaluator import (
    CompiledRuleset,
    RuleOutcome,
    aggregate_rule_outcomes,
    evaluate_ruleset,
    extract_referenced_facts,
)
from app.facts import EvalContext, EventHistory, build_response_facts
from app.models import (
    MONEY_IN_TYPES,
    MONEY_TYPES,
    is_strict_int,
    parse_bd_timestamp,
)


class InvariantViolationError(RuntimeError):
    """Raised when a TransitionPlan violates a ledger or response schema invariant."""


@dataclass(slots=True)
class AccountState:
    """Mutable per-account balance and permanent-for-night freeze flag."""

    account_id: str
    customer_id: str
    balance: int
    frozen: bool = False


@dataclass(slots=True)
class HoldRecord:
    """Reserved HOLD record tracked by ref_seq until resolved by an analyst verdict."""

    ref_seq: int
    account_id: str
    amount: int
    is_internal: bool
    receiver_account_id: str | None
    status: str = "OPEN"  # OPEN | RELEASED | CAPTURED


@dataclass(slots=True)
class LedgerState:
    """Complete in-memory banking state for a single Night Watch session."""

    accounts: dict[str, AccountState] = field(default_factory=dict)
    holds: dict[int, HoldRecord] = field(default_factory=dict)
    holds_per_hour: dict[str, int] = field(default_factory=dict)
    hold_capacity_per_hour: int = 0
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    processed_transfers: dict[int, str] = field(default_factory=dict)
    history: EventHistory = field(default_factory=EventHistory)
    active_ruleset: CompiledRuleset | None = None


@dataclass(slots=True, frozen=True)
class TransitionPlan:
    """Immutable mutation plan computed without modifying LedgerState."""

    event: dict[str, Any]
    http_status: int
    response_body: dict[str, Any]
    record_in_history: bool = True
    balance_deltas: dict[str, int] = field(default_factory=dict)
    freeze_account_id: str | None = None
    new_hold: HoldRecord | None = None
    hold_hour_bucket: str | None = None
    resolve_hold: tuple[int, str] | None = None
    add_confirmed_fraud_payee: str | None = None
    new_ruleset: CompiledRuleset | None = None
    record_transfer_payee: tuple[int, str] | None = None
    init_accounts: dict[str, AccountState] | None = None
    init_hold_capacity_per_hour: int | None = None


def _plain_ack() -> dict[str, Any]:
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def _empty_ruleset_from_raw(raw_rules: dict[str, Any]) -> CompiledRuleset:
    default_raw = raw_rules["default"]
    return CompiledRuleset(
        version=raw_rules["version"],
        default=RuleOutcome(
            decision=default_raw["decision"],
            reason=default_raw["reason"],
            freeze=False,
        ),
        rules=[],
    )


def _format_fact_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _format_rule_explanation(
    decision: str,
    matched_ids: list[str],
    reason_codes: list[str],
    response_facts: dict[str, Any],
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_ids:
        head = f"{decision} by {', '.join(matched_ids)} ({reasons_str})"
    else:
        head = f"{decision} by default ({reasons_str})"
    if response_facts:
        facts_str = ", ".join(
            f"{k}={_format_fact_value(v)}" for k, v in response_facts.items()
        )
        return f"{head}; facts: {facts_str}."
    return f"{head}."


def build_transition_plan(
    state: LedgerState,
    event: dict[str, Any],
    compiled_ruleset: CompiledRuleset | None = None,
    compile_failed: bool = False,
) -> TransitionPlan:
    """Compute an immutable TransitionPlan for a validated event without mutating state."""
    event_type = event["type"]

    # 1. SESSION_START
    if event_type == "SESSION_START":
        config = event["config"]
        init_accounts = {
            acc["account_id"]: AccountState(
                account_id=acc["account_id"],
                customer_id=acc["customer_id"],
                balance=acc["balance"],
                frozen=False,
            )
            for acc in config["accounts"]
        }
        init_capacity = config["hold_capacity_per_hour"]

        if compile_failed:
            return TransitionPlan(
                event=event,
                http_status=422,
                response_body={"error": "COMPILATION_FAILED"},
                record_in_history=True,
                new_ruleset=_empty_ruleset_from_raw(config["rules"]),
                init_accounts=init_accounts,
                init_hold_capacity_per_hour=init_capacity,
            )

        ruleset_to_activate = (
            compiled_ruleset
            if compiled_ruleset is not None
            else _empty_ruleset_from_raw(config["rules"])
        )
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body=_plain_ack(),
            record_in_history=True,
            new_ruleset=ruleset_to_activate,
            init_accounts=init_accounts,
            init_hold_capacity_per_hour=init_capacity,
        )

    # 2. RULES_UPDATE
    if event_type == "RULES_UPDATE":
        if compile_failed:
            return TransitionPlan(
                event=event,
                http_status=422,
                response_body={"error": "COMPILATION_FAILED"},
                record_in_history=True,
                new_ruleset=None,  # keep previous active_ruleset unchanged
            )

        ruleset_to_activate = (
            compiled_ruleset
            if compiled_ruleset is not None
            else _empty_ruleset_from_raw(event["rules"])
        )
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body=_plain_ack(),
            record_in_history=True,
            new_ruleset=ruleset_to_activate,
        )

    # 3. ANALYST_VERDICT
    if event_type == "ANALYST_VERDICT":
        ref_seq: int = event["ref_seq"]
        verdict: str = event["verdict"]
        balance_deltas: dict[str, int] = {}
        resolve_hold: tuple[int, str] | None = None
        add_confirmed_fraud_payee: str | None = None

        # Confirmed fraud applies to ANY earlier processed TRANSFER regardless of original decision
        if verdict == "FRAUD" and ref_seq in state.processed_transfers:
            add_confirmed_fraud_payee = state.processed_transfers[ref_seq]

        # Money effect applies ONLY to an OPEN hold
        hold = state.holds.get(ref_seq)
        if hold is not None and hold.status == "OPEN":
            if verdict == "FRAUD":
                resolve_hold = (ref_seq, "RELEASED")
                balance_deltas[hold.account_id] = (
                    balance_deltas.get(hold.account_id, 0) + hold.amount
                )
            elif verdict == "LEGIT":
                resolve_hold = (ref_seq, "CAPTURED")
                if hold.is_internal and hold.receiver_account_id is not None:
                    balance_deltas[hold.receiver_account_id] = (
                        balance_deltas.get(hold.receiver_account_id, 0) + hold.amount
                    )

        return TransitionPlan(
            event=event,
            http_status=200,
            response_body=_plain_ack(),
            record_in_history=True,
            balance_deltas=balance_deltas,
            resolve_hold=resolve_hold,
            add_confirmed_fraud_payee=add_confirmed_fraud_payee,
        )

    # 4. Other non-money events (SESSION_END, LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET, BENEFICIARY_ADD)
    if event_type not in MONEY_TYPES:
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body=_plain_ack(),
            record_in_history=True,
        )

    # 5. Money events — 7-step decision pipeline (Problem Statement §10.2)
    account_id: str = event["account_id"]
    amount: int = event["amount"]
    acct = state.accounts[account_id]

    record_transfer_payee: tuple[int, str] | None = None
    if event_type == "TRANSFER":
        record_transfer_payee = (event["seq"], event["counterparty"]["account_id"])

    # Step 1: Money coming in (always credited, even into a frozen account; no rules)
    if event_type in MONEY_IN_TYPES:
        balance_after = acct.balance + amount
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body={
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_after,
                "explanation": (
                    f"APPROVE {event_type} of {amount} Taka to {account_id} "
                    f"(money coming in; balance_after={balance_after})."
                ),
            },
            record_in_history=True,
            balance_deltas={account_id: amount},
        )

    # Step 2: Frozen account (money-out)
    if acct.frozen:
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body={
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acct.balance,
                "explanation": (
                    f"DECLINE {event_type} of {amount} Taka from {account_id}: "
                    f"account is frozen (ACCOUNT_FROZEN)."
                ),
            },
            record_in_history=True,
            record_transfer_payee=record_transfer_payee,
        )

    # Step 3: Insufficient funds (money-out)
    if acct.balance < amount:
        return TransitionPlan(
            event=event,
            http_status=200,
            response_body={
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acct.balance,
                "explanation": (
                    f"DECLINE {event_type} of {amount} Taka from {account_id}: "
                    f"available balance {acct.balance} Taka is insufficient "
                    f"(INSUFFICIENT_FUNDS)."
                ),
            },
            record_in_history=True,
            record_transfer_payee=record_transfer_payee,
        )

    # Step 4: Rule engine
    ts_dt = parse_bd_timestamp(event["ts"])
    ctx = EvalContext(
        event=event,
        history=state.history,
        account_balance=acct.balance,
        confirmed_fraud_payees=state.confirmed_fraud_payees,
        ts_dt=ts_dt,
    )

    ruleset = state.active_ruleset
    if ruleset is None:
        decision = "APPROVE"
        reason_codes = ["NONE"]
        matched_ids: list[str] = []
        should_freeze = False
        response_facts: dict[str, Any] = {}
    else:
        referenced = extract_referenced_facts(ruleset)
        matched = evaluate_ruleset(ruleset, ctx)
        decision, reason_codes, matched_ids, should_freeze = aggregate_rule_outcomes(
            matched, ruleset.default
        )
        response_facts = build_response_facts(ctx, referenced)

    # Step 5: Hold capacity (by Dhaka clock hour; cross-midnight safe bucket)
    dhaka_hour_bucket = ts_dt.strftime("%Y-%m-%dT%H")
    hold_hour_bucket: str | None = None
    if decision == "HOLD":
        used_capacity = state.holds_per_hour.get(dhaka_hour_bucket, 0)
        if used_capacity >= state.hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            # matched_ids stays unchanged per Problem Statement §10.2 step 5
            should_freeze = False

    # Step 6: Freeze
    actions: list[dict[str, Any]] = []
    freeze_account_id: str | None = None
    if decision == "DECLINE" and should_freeze:
        actions = [{"type": "FREEZE", "account_id": account_id}]
        freeze_account_id = account_id

    # Step 7: Money deltas & response
    balance_deltas = {}
    new_hold: HoldRecord | None = None
    is_internal = event_type == "TRANSFER" and event.get("rail") == "INTERNAL"
    receiver_account_id = (
        event["counterparty"]["account_id"] if is_internal else None
    )

    if decision == "APPROVE":
        balance_deltas[account_id] = balance_deltas.get(account_id, 0) - amount
        if is_internal and receiver_account_id is not None:
            balance_deltas[receiver_account_id] = (
                balance_deltas.get(receiver_account_id, 0) + amount
            )
    elif decision == "HOLD":
        balance_deltas[account_id] = balance_deltas.get(account_id, 0) - amount
        hold_hour_bucket = dhaka_hour_bucket
        new_hold = HoldRecord(
            ref_seq=event["seq"],
            account_id=account_id,
            amount=amount,
            is_internal=is_internal,
            receiver_account_id=receiver_account_id,
            status="OPEN",
        )
    # DECLINE: no balance delta

    balance_after = acct.balance + balance_deltas.get(account_id, 0)
    explanation = _format_rule_explanation(
        decision=decision,
        matched_ids=matched_ids,
        reason_codes=reason_codes,
        response_facts=response_facts,
    )

    return TransitionPlan(
        event=event,
        http_status=200,
        response_body={
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_ids,
            "actions": actions,
            "balance_after": balance_after,
            "facts": response_facts,
            "explanation": explanation,
        },
        record_in_history=True,
        balance_deltas=balance_deltas,
        freeze_account_id=freeze_account_id,
        new_hold=new_hold,
        hold_hour_bucket=hold_hour_bucket,
        record_transfer_payee=record_transfer_payee,
    )


def verify_invariants(state: LedgerState, plan: TransitionPlan) -> None:
    """Verify ledger balance non-negativity and response schema invariants before commit."""
    if plan.http_status not in (200, 422):
        raise InvariantViolationError(f"Unexpected plan http_status: {plan.http_status}")

    body = plan.response_body
    if not isinstance(body, dict):
        raise InvariantViolationError("response_body must be a dict")

    if plan.http_status == 422:
        if body != {"error": "COMPILATION_FAILED"}:
            raise InvariantViolationError(f"Invalid 422 body: {body!r}")
    else:
        for required_key in ("decision", "reason_codes", "matched_rules", "actions"):
            if required_key not in body:
                raise InvariantViolationError(f"Missing response key: {required_key}")

        if plan.event.get("type") in MONEY_TYPES:
            if "balance_after" not in body or not is_strict_int(body["balance_after"]):
                raise InvariantViolationError("Money response missing valid int balance_after")
            if body["balance_after"] < 0:
                raise InvariantViolationError(
                    f"Negative balance_after: {body['balance_after']}"
                )
            explanation = body.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                raise InvariantViolationError("Money response missing non-empty explanation")
            if "facts" in body and not isinstance(body["facts"], dict):
                raise InvariantViolationError("response facts must be a dict when present")

    effective_accounts = (
        plan.init_accounts if plan.init_accounts is not None else state.accounts
    )

    if plan.init_accounts is not None:
        for acct_id, acct in plan.init_accounts.items():
            if not is_strict_int(acct.balance) or acct.balance < 0:
                raise InvariantViolationError(
                    f"Negative initial balance for {acct_id}: {acct.balance}"
                )

    for acct_id, delta in plan.balance_deltas.items():
        if acct_id not in effective_accounts:
            raise InvariantViolationError(f"Unknown account in balance_deltas: {acct_id}")
        resulting = effective_accounts[acct_id].balance + delta
        if resulting < 0:
            raise InvariantViolationError(
                f"Account {acct_id} balance would become negative: {resulting}"
            )

    if plan.freeze_account_id is not None and plan.freeze_account_id not in effective_accounts:
        raise InvariantViolationError(
            f"Unknown freeze_account_id: {plan.freeze_account_id}"
        )

    if plan.resolve_hold is not None:
        ref_seq, new_status = plan.resolve_hold
        if ref_seq not in state.holds:
            raise InvariantViolationError(f"Cannot resolve missing hold ref_seq={ref_seq}")
        if new_status not in ("RELEASED", "CAPTURED"):
            raise InvariantViolationError(f"Invalid hold resolution status: {new_status}")


def commit_transition_plan(state: LedgerState, plan: TransitionPlan) -> None:
    """Synchronously and atomically apply all TransitionPlan mutations (zero await)."""
    verify_invariants(state, plan)

    if plan.init_accounts is not None:
        state.accounts = {
            acct_id: AccountState(
                account_id=acct.account_id,
                customer_id=acct.customer_id,
                balance=acct.balance,
                frozen=acct.frozen,
            )
            for acct_id, acct in plan.init_accounts.items()
        }

    if plan.init_hold_capacity_per_hour is not None:
        state.hold_capacity_per_hour = plan.init_hold_capacity_per_hour

    if plan.new_ruleset is not None:
        state.active_ruleset = plan.new_ruleset

    for acct_id, delta in plan.balance_deltas.items():
        state.accounts[acct_id].balance += delta

    if plan.freeze_account_id is not None:
        state.accounts[plan.freeze_account_id].frozen = True

    if plan.new_hold is not None:
        state.holds[plan.new_hold.ref_seq] = HoldRecord(
            ref_seq=plan.new_hold.ref_seq,
            account_id=plan.new_hold.account_id,
            amount=plan.new_hold.amount,
            is_internal=plan.new_hold.is_internal,
            receiver_account_id=plan.new_hold.receiver_account_id,
            status=plan.new_hold.status,
        )

    if plan.hold_hour_bucket is not None:
        state.holds_per_hour[plan.hold_hour_bucket] = (
            state.holds_per_hour.get(plan.hold_hour_bucket, 0) + 1
        )

    if plan.resolve_hold is not None:
        ref_seq, new_status = plan.resolve_hold
        state.holds[ref_seq].status = new_status

    if plan.add_confirmed_fraud_payee is not None:
        state.confirmed_fraud_payees.add(plan.add_confirmed_fraud_payee)

    if plan.record_transfer_payee is not None:
        seq, payee_id = plan.record_transfer_payee
        state.processed_transfers[seq] = payee_id

    if plan.record_in_history:
        state.history.record_event(plan.event)
