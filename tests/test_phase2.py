"""Phase 2 comprehensive verification suite for app/facts.py."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.facts import (
    BUILTIN_FACTS,
    EVENT_FIELD_PATHS,
    FEATURE_REGISTRY,
    EvalContext,
    EventHistory,
    build_response_facts,
)
from app.models import BD_TZ, validate_and_sanitize_event

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_T = datetime(2026, 12, 10, 23, 0, 0, tzinfo=BD_TZ)


def _ts(offset_sec: int) -> str:
    return (BASE_T + timedelta(seconds=offset_sec)).strftime("%Y-%m-%dT%H:%M:%S+06:00")


def _cust(
    cid: str = "C-1",
    *,
    home_geo: str = "Dhaka",
    avg_monthly_out: int = 30000,
) -> dict[str, Any]:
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
        "session_id": "S-p2",
        "seq": seq,
        "type": evt_type,
        "ts": t,
        "received_at": t,
    }


def _login(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    device_id: str = "D-1",
    geo: str = "Dhaka",
    success: bool = False,
) -> dict[str, Any]:
    return {
        **_env(seq, "LOGIN", offset_sec),
        "customer": _cust(cid),
        "device_id": device_id,
        "geo": geo,
        "success": success,
    }


def _sim_swap(seq: int, offset_sec: int, *, cid: str = "C-1") -> dict[str, Any]:
    return {
        **_env(seq, "SIM_SWAP", offset_sec),
        "customer": _cust(cid),
    }


def _device_change(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    old_device_id: str = "D-old",
    new_device_id: str = "D-new",
) -> dict[str, Any]:
    return {
        **_env(seq, "DEVICE_CHANGE", offset_sec),
        "customer": _cust(cid),
        "old_device_id": old_device_id,
        "new_device_id": new_device_id,
    }


def _password_reset(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    device_id: str = "D-1",
    method: str = "SMS_OTP",
) -> dict[str, Any]:
    return {
        **_env(seq, "PASSWORD_RESET", offset_sec),
        "customer": _cust(cid),
        "device_id": device_id,
        "method": method,
    }


def _beneficiary_add(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    ben_acct: str = "X-900",
    bank: str = "Eastern Bank",
    name: str = "Payee",
) -> dict[str, Any]:
    return {
        **_env(seq, "BENEFICIARY_ADD", offset_sec),
        "customer": _cust(cid),
        "beneficiary": {"account_id": ben_acct, "bank": bank, "name": name},
    }


def _transfer(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 15000,
    rail: str = "NPSB",
    device_id: str = "D-1",
    geo: str = "Dhaka",
    cp_acct: str = "X-900",
    first_seen: str | None = None,
    memo: str | None = "note",
    home_geo: str = "Dhaka",
    avg_monthly_out: int = 30000,
) -> dict[str, Any]:
    return {
        **_env(seq, "TRANSFER", offset_sec),
        "customer": _cust(cid, home_geo=home_geo, avg_monthly_out=avg_monthly_out),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_acct,
            "bank": "Eastern Bank",
            "name": "Rakib Traders",
            "first_seen": first_seen,
        },
        "memo": memo,
    }


def _mfs(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 5000,
    agent_id: str = "AG-1",
    geo: str = "Dhaka",
    memo: str | None = None,
    home_geo: str = "Dhaka",
) -> dict[str, Any]:
    return {
        **_env(seq, "MFS_CASHOUT", offset_sec),
        "customer": _cust(cid, home_geo=home_geo),
        "account_id": account_id,
        "amount": amount,
        "agent_id": agent_id,
        "geo": geo,
        "memo": memo,
    }


def _card(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 250,
    card_id: str = "CARD-1",
    entry_mode: str = "ONLINE",
) -> dict[str, Any]:
    return {
        **_env(seq, "CARD_TXN", offset_sec),
        "customer": _cust(cid),
        "account_id": account_id,
        "amount": amount,
        "card_id": card_id,
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": entry_mode,
    }


def _bill(
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 1200,
    biller_category: str = "ELECTRICITY",
) -> dict[str, Any]:
    return {
        **_env(seq, "BILL_PAY", offset_sec),
        "customer": _cust(cid),
        "account_id": account_id,
        "amount": amount,
        "biller_category": biller_category,
    }


# ---------------------------------------------------------------------------
# 1. Exact Registry Sizes & Whitelist Contracts
# ---------------------------------------------------------------------------


def test_exact_registry_sizes() -> None:
    assert len(EVENT_FIELD_PATHS) == 36
    assert len(BUILTIN_FACTS) == 8
    assert len(FEATURE_REGISTRY) == 49


def test_event_field_paths_present_absent_empty_and_unlisted() -> None:
    hist = EventHistory()

    # TRANSFER tests most paths + empty string memo + None first_seen
    tr = _transfer(1, 0, first_seen=None, memo="")
    ctx = EvalContext(tr, hist, account_balance=50000)
    assert ctx.get_fact("event.type") == "TRANSFER"
    assert ctx.get_fact("event.amount") == 15000
    assert ctx.get_fact("event.account_id") == "A-1"
    assert ctx.get_fact("event.customer.id") == "C-1"
    assert ctx.get_fact("event.customer.segment") == "SALARIED"
    assert ctx.get_fact("event.customer.age_band") == "26-35"
    assert ctx.get_fact("event.customer.account_age_days") == 500
    assert ctx.get_fact("event.customer.last_active_days") == 1
    assert ctx.get_fact("event.customer.avg_monthly_out") == 30000
    assert ctx.get_fact("event.customer.home_geo") == "Dhaka"
    assert ctx.get_fact("event.geo") == "Dhaka"
    assert ctx.get_fact("event.device_id") == "D-1"
    assert ctx.get_fact("event.rail") == "NPSB"
    assert ctx.get_fact("event.memo") == ""  # empty string is present
    assert ctx.get_fact("event.counterparty.account_id") == "X-900"
    assert ctx.get_fact("event.counterparty.bank") == "Eastern Bank"
    assert ctx.get_fact("event.counterparty.name") == "Rakib Traders"
    assert ctx.get_fact("event.counterparty.first_seen") is None
    # Fields belonging to other event types -> None
    assert ctx.get_fact("event.card_id") is None
    assert ctx.get_fact("event.merchant.category") is None
    # Envelope fields NOT in the 36 permitted paths -> None
    assert ctx.get_fact("event.session_id") is None
    assert ctx.get_fact("event.seq") is None
    assert ctx.get_fact("event.ts") is None
    assert ctx.get_fact("event.received_at") is None
    assert ctx.get_fact("unknown.risk_score") is None

    # Check remaining event.* paths on their respective event types
    assert EvalContext(_mfs(2, 10), hist).get_fact("event.agent_id") == "AG-1"
    card_ctx = EvalContext(_card(3, 20), hist)
    assert card_ctx.get_fact("event.card_id") == "CARD-1"
    assert card_ctx.get_fact("event.merchant.id") == "M-1"
    assert card_ctx.get_fact("event.merchant.category") == "GROCERY"
    assert card_ctx.get_fact("event.merchant.country") == "BD"
    assert card_ctx.get_fact("event.entry_mode") == "ONLINE"
    assert EvalContext(_bill(4, 30), hist).get_fact("event.biller_category") == "ELECTRICITY"
    assert EvalContext(
        {**_env(5, "SALARY_CREDIT", 40), "customer": _cust(), "account_id": "A-1", "amount": 1000, "source": "Corp"},
        hist,
    ).get_fact("event.source") == "Corp"
    assert EvalContext(
        {**_env(6, "REMITTANCE_IN", 50), "customer": _cust(), "account_id": "A-1", "amount": 1000, "source_country": "AE"},
        hist,
    ).get_fact("event.source_country") == "AE"
    assert EvalContext(_login(7, 60, success=False), hist).get_fact("event.success") is False
    dc_ctx = EvalContext(_device_change(8, 70), hist)
    assert dc_ctx.get_fact("event.old_device_id") == "D-old"
    assert dc_ctx.get_fact("event.new_device_id") == "D-new"
    assert EvalContext(_password_reset(9, 80, method="CALL_CENTER"), hist).get_fact("event.method") == "CALL_CENTER"
    ben_ctx = EvalContext(_beneficiary_add(10, 90), hist)
    assert ben_ctx.get_fact("event.beneficiary.account_id") == "X-900"
    assert ben_ctx.get_fact("event.beneficiary.bank") == "Eastern Bank"
    assert ben_ctx.get_fact("event.beneficiary.name") == "Payee"
    av_ctx = EvalContext({**_env(11, "ANALYST_VERDICT", 100), "ref_seq": 3, "verdict": "FRAUD"}, hist)
    assert av_ctx.get_fact("event.ref_seq") == 3
    assert av_ctx.get_fact("event.verdict") == "FRAUD"


# ---------------------------------------------------------------------------
# 2. All 8 Built-in Facts & Edge Cases
# ---------------------------------------------------------------------------


def test_builtin_facts_money_out_vs_other_types_and_precision() -> None:
    hist = EventHistory()
    # Add beneficiary at t=0, then re-add at t=600 (10m) to verify latest is used
    hist.record_event(_beneficiary_add(1, 0, cid="C-1", ben_acct="X-900"))
    hist.record_event(_beneficiary_add(2, 600, cid="C-1", ben_acct="X-900"))
    # Different customer adding same payee must not interfere
    hist.record_event(_beneficiary_add(3, 900, cid="C-2", ben_acct="X-900"))

    # TRANSFER at 2026-12-11T00:30:00+06:00 (offset +5400s from 23:00:00)
    # In UTC this is 2026-12-10T18:30:00Z, but in Dhaka it is Dec 11!
    # So first_seen="2026-12-10" MUST yield 1 day on Dhaka calendar!
    tr = _transfer(
        4,
        5400,
        cid="C-1",
        amount=15000,
        geo="Chattogram",
        home_geo="Dhaka",
        cp_acct="X-900",
        first_seen="2026-12-10",
        avg_monthly_out=30000,
    )
    ctx = EvalContext(tr, hist, account_balance=80000, confirmed_fraud_payees={"X-900"})
    assert ctx.get_fact("account.balance") == 80000
    assert ctx.get_fact("txn.hour") == 0  # 00:30 in Dhaka
    assert ctx.get_fact("txn.geo_is_home") is False
    assert ctx.get_fact("txn.amount_pct_of_monthly_avg") == 50
    assert ctx.get_fact("counterparty.is_new") is False
    assert ctx.get_fact("counterparty.first_seen_days") == 1
    assert ctx.get_fact("counterparty.confirmed_fraud") is True
    # (5400 - 600) // 60 == 80 minutes (uses latest C-1 add at 600, NOT C-2 at 900)
    assert ctx.get_fact("counterparty.mins_since_beneficiary_add") == 80

    # Pure integer floor division for >53-bit integers & avg_monthly_out == 0
    big_amount = (1 << 60) + 7  # > 2^53 where float division loses precision!
    tr_big = _transfer(5, 5459, amount=big_amount, avg_monthly_out=100, first_seen=None, cp_acct="X-NEW")
    ctx_big = EvalContext(tr_big, hist, account_balance=big_amount * 2)
    assert ctx_big.get_fact("txn.amount_pct_of_monthly_avg") == big_amount
    # Verify float division would have been wrong:
    assert int((big_amount * 100) / 100) != big_amount
    assert ctx_big.get_fact("counterparty.is_new") is True
    assert ctx_big.get_fact("counterparty.first_seen_days") is None
    assert ctx_big.get_fact("counterparty.confirmed_fraud") is False
    assert ctx_big.get_fact("counterparty.mins_since_beneficiary_add") is None

    # avg_monthly_out == 0 uses max(1, 0) == 1
    tr_zero_avg = _transfer(6, 5500, amount=1234, avg_monthly_out=0)
    assert EvalContext(tr_zero_avg, hist, account_balance=5000).get_fact("txn.amount_pct_of_monthly_avg") == 123400

    # CARD_TXN & BILL_PAY: txn.geo_is_home is None, counterparty.* are None
    card_ctx = EvalContext(_card(7, 5600, amount=333), hist, account_balance=5000)
    assert card_ctx.get_fact("account.balance") == 5000
    assert card_ctx.get_fact("txn.hour") == 0
    assert card_ctx.get_fact("txn.geo_is_home") is None
    assert card_ctx.get_fact("txn.amount_pct_of_monthly_avg") == 1  # (333*100)//30000 == 1
    assert card_ctx.get_fact("counterparty.is_new") is None
    assert card_ctx.get_fact("counterparty.first_seen_days") is None
    assert card_ctx.get_fact("counterparty.confirmed_fraud") is None
    assert card_ctx.get_fact("counterparty.mins_since_beneficiary_add") is None

    # MFS_CASHOUT carries geo -> txn.geo_is_home is bool
    mfs_ctx = EvalContext(_mfs(8, 5700, geo="Dhaka", home_geo="Dhaka"), hist, account_balance=5000)
    assert mfs_ctx.get_fact("txn.geo_is_home") is True

    # Non-money & money-in events -> ALL 8 built-in facts are None
    sal = {**_env(9, "SALARY_CREDIT", 5800), "customer": _cust(), "account_id": "A-1", "amount": 1000, "source": "Corp"}
    sal_ctx = EvalContext(sal, hist, account_balance=5000)
    for b in BUILTIN_FACTS:
        assert sal_ctx.get_fact(b) is None


# ---------------------------------------------------------------------------
# 3. Exhaustive Coverage of All 49 Concrete Features (Positive, Negative, Boundary)
# ---------------------------------------------------------------------------


def test_all_49_features_positive_negative_and_exact_boundaries() -> None:
    covered: set[str] = set()

    def mark(name: str) -> str:
        covered.add(name)
        return name

    # --- A. Windowed count features with exact boundary [t - W*60, t] vs t - W*60 - 1 ---

    # 1) f.bills_20m
    h = EventHistory()
    h.record_event(_bill(1, -1201, account_id="A-1"))  # outside (20m + 1s)
    h.record_event(_bill(2, -1200, account_id="A-1"))  # exact boundary INCLUDED
    h.record_event(_bill(3, -60, account_id="A-2"))  # wrong account
    h.record_event(_transfer(4, -30, account_id="A-1"))  # wrong type
    ctx = EvalContext(_bill(5, 0, account_id="A-1"), h)
    assert ctx.get_fact(mark("f.bills_20m")) == 1

    # 2) Card counts: f.card_cnt_5m, f.card_count_10m, f.card_txn_15m, f.card_30m, f.small_card_10m
    for fname, mins in [
        ("f.card_cnt_5m", 5),
        ("f.card_count_10m", 10),
        ("f.card_txn_15m", 15),
        ("f.card_30m", 30),
    ]:
        h = EventHistory()
        w = mins * 60
        h.record_event(_card(1, -w - 1, card_id="CARD-1"))  # outside
        h.record_event(_card(2, -w, card_id="CARD-1"))  # exact boundary
        h.record_event(_card(3, -10, card_id="CARD-2"))  # wrong card
        ctx = EvalContext(_card(4, 0, card_id="CARD-1"), h)
        assert ctx.get_fact(mark(fname)) == 1

    h = EventHistory()
    h.record_event(_card(1, -601, card_id="CARD-1", amount=50))  # outside
    h.record_event(_card(2, -600, card_id="CARD-1", amount=100))  # boundary + amount <= 100 INCLUDED
    h.record_event(_card(3, -30, card_id="CARD-1", amount=101))  # amount > 100 EXCLUDED
    ctx = EvalContext(_card(4, 0, card_id="CARD-1", amount=50), h)
    assert ctx.get_fact(mark("f.small_card_10m")) == 1

    # 3) Card maxes: f.card_max_30m (INC=False) & f.card_max_120m (INC=True)
    h = EventHistory()
    h.record_event(_card(1, -7201, card_id="CARD-1", amount=9999))  # outside 120m
    h.record_event(_card(2, -7200, card_id="CARD-1", amount=4000))  # exact 120m boundary
    h.record_event(_card(3, -1801, card_id="CARD-1", amount=3000))  # outside 30m
    h.record_event(_card(4, -1800, card_id="CARD-1", amount=1200))  # exact 30m boundary
    ctx = EvalContext(_card(5, 0, card_id="CARD-1", amount=5000), h)
    assert ctx.get_fact(mark("f.card_max_30m")) == 1200  # INC=False
    assert ctx.get_fact(mark("f.card_max_120m")) == 5000  # INC=True includes current 5000
    # When current amount is smaller than history, max still picks 4000 from boundary
    ctx2 = EvalContext(_card(6, 0, card_id="CARD-1", amount=500), h)
    assert ctx2.get_fact("f.card_max_120m") == 4000
    # Empty history: INC=False -> None, INC=True -> current amount
    empty_ctx = EvalContext(_card(1, 0, card_id="CARD-NEW", amount=777), EventHistory())
    assert empty_ctx.get_fact("f.card_max_30m") is None
    assert empty_ctx.get_fact("f.card_max_120m") == 777

    # 4) MFS features: f.cash_count_60m, f.cash_max_45m, f.cashouts_10m, f.agents_90m (INC=True)
    h = EventHistory()
    h.record_event(_mfs(1, -3601, cid="C-1", account_id="A-1", amount=900))  # outside 60m
    h.record_event(_mfs(2, -3600, cid="C-1", account_id="A-1", amount=1100))  # exact 60m boundary
    h.record_event(_mfs(3, -100, cid="C-2", account_id="A-2", amount=2000))  # wrong customer
    ctx = EvalContext(_mfs(4, 0, cid="C-1", account_id="A-1", amount=500), h)
    assert ctx.get_fact(mark("f.cash_count_60m")) == 1

    h = EventHistory()
    h.record_event(_mfs(1, -2701, account_id="A-1", amount=9000))  # outside 45m
    h.record_event(_mfs(2, -2700, account_id="A-1", amount=3300))  # exact 45m boundary
    h.record_event(_mfs(3, -601, account_id="A-1", amount=1500))  # outside 10m, inside 45m
    h.record_event(_mfs(4, -600, account_id="A-1", amount=2200))  # exact 10m boundary
    ctx = EvalContext(_mfs(5, 0, account_id="A-1", amount=8000), h)
    assert ctx.get_fact(mark("f.cash_max_45m")) == 3300  # INC=False
    assert ctx.get_fact(mark("f.cashouts_10m")) == 1

    h = EventHistory()
    h.record_event(_mfs(1, -5401, account_id="A-1", agent_id="AG-OLD"))  # outside 90m
    h.record_event(_mfs(2, -5400, account_id="A-1", agent_id="AG-1"))  # exact 90m boundary
    h.record_event(_mfs(3, -60, account_id="A-1", agent_id="AG-1"))  # duplicate agent
    ctx_new_agent = EvalContext(_mfs(4, 0, account_id="A-1", agent_id="AG-2"), h)
    assert ctx_new_agent.get_fact(mark("f.agents_90m")) == 2  # AG-1 + current AG-2
    ctx_transfer = EvalContext(_transfer(5, 0, account_id="A-1"), h)
    assert ctx_transfer.get_fact("f.agents_90m") == 1  # current TRANSFER does not qualify

    # 5) Counterparty distinct senders: f.cp_senders_30m (INC=True), f.payers_60m (INC=False),
    #    f.senders_15m (INC=True), f.senders_to_cp_60m (INC=True)
    h = EventHistory()
    h.record_event(_transfer(1, -3601, account_id="A-0", cp_acct="X-1"))  # outside 60m
    h.record_event(_transfer(2, -3600, account_id="A-1", cp_acct="X-1"))  # exact 60m boundary
    h.record_event(_transfer(3, -1801, account_id="A-2", cp_acct="X-1"))  # outside 30m, inside 60m
    h.record_event(_transfer(4, -1800, account_id="A-3", cp_acct="X-1"))  # exact 30m boundary
    h.record_event(_transfer(5, -901, account_id="A-4", cp_acct="X-1"))  # outside 15m, inside 30m
    h.record_event(_transfer(6, -900, account_id="A-5", cp_acct="X-1"))  # exact 15m boundary
    ctx = EvalContext(_transfer(7, 0, account_id="A-6", cp_acct="X-1"), h)
    assert ctx.get_fact(mark("f.payers_60m")) == 5  # A-1..A-5 (INC=False)
    assert ctx.get_fact(mark("f.senders_to_cp_60m")) == 6  # A-1..A-5 + A-6 (INC=True)
    assert ctx.get_fact(mark("f.cp_senders_30m")) == 4  # A-3, A-4, A-5 + A-6 (INC=True)
    assert ctx.get_fact(mark("f.senders_15m")) == 2  # A-5 + A-6 (INC=True)

    # 6) f.cust_amt_60m (sum amount over TRANSFER, LOGIN; LOGIN skipped)
    h = EventHistory()
    h.record_event(_transfer(1, -3601, cid="C-1", amount=9000))  # outside
    h.record_event(_transfer(2, -3600, cid="C-1", amount=4000))  # exact 60m boundary
    h.record_event(_login(3, -120, cid="C-1", success=True))  # LOGIN has no amount -> skipped
    h.record_event(_transfer(4, -60, cid="C-1", amount=2500))
    ctx = EvalContext(_transfer(5, 0, cid="C-1", amount=10000), h)
    assert ctx.get_fact(mark("f.cust_amt_60m")) == 6500

    # 7) Device features: f.dev_big_60m, f.dev_fail_30m, f.dev_people_60m, f.devices_60m
    h = EventHistory()
    h.record_event(_transfer(1, -3601, device_id="D-1", amount=20000))  # outside
    h.record_event(_transfer(2, -3600, device_id="D-1", amount=10000))  # exact boundary & amount == 10000
    h.record_event(_transfer(3, -60, device_id="D-1", amount=9999))  # amount < 10000 excluded
    h.record_event(_mfs(4, -30, amount=50000))  # MFS_CASHOUT has no device_id
    ctx = EvalContext(_transfer(5, 0, device_id="D-1", amount=20000), h)
    assert ctx.get_fact(mark("f.dev_big_60m")) == 1

    h = EventHistory()
    h.record_event(_login(1, -1801, device_id="D-1", success=False))  # outside
    h.record_event(_login(2, -1800, device_id="D-1", success=False))  # exact 30m boundary
    h.record_event(_login(3, -60, device_id="D-1", success=True))  # success=True excluded
    ctx = EvalContext(_transfer(4, 0, device_id="D-1"), h)
    assert ctx.get_fact(mark("f.dev_fail_30m")) == 1

    h = EventHistory()
    h.record_event(_login(1, -3601, cid="C-0", device_id="D-1", success=True))  # outside
    h.record_event(_login(2, -3600, cid="C-1", device_id="D-1", success=True))  # boundary
    h.record_event(_transfer(3, -120, cid="C-2", device_id="D-1"))  # second distinct customer
    h.record_event(_transfer(4, -60, cid="C-1", device_id="D-1"))  # duplicate customer
    ctx = EvalContext(_transfer(5, 0, cid="C-3", device_id="D-1"), h)
    assert ctx.get_fact(mark("f.dev_people_60m")) == 2  # INC=False (C-1, C-2)

    h = EventHistory()
    h.record_event(_login(1, -3601, cid="C-1", device_id="D-0"))  # outside
    h.record_event(_login(2, -3600, cid="C-1", device_id="D-1"))  # boundary
    h.record_event(_login(3, -60, cid="C-1", device_id="D-2"))
    h.record_event(_transfer(4, -30, cid="C-1", device_id="D-3"))  # TRANSFER ignored (LOGIN only)
    ctx = EvalContext(_transfer(5, 0, cid="C-1", device_id="D-4"), h)
    assert ctx.get_fact(mark("f.devices_60m")) == 2  # D-1, D-2

    # 8) Failed logins: f.failed_logins_{20,30,45,60}m & f.failed_25m
    for fname, mins in [
        ("f.failed_logins_20m", 20),
        ("f.failed_25m", 25),
        ("f.failed_logins_30m", 30),
        ("f.failed_logins_45m", 45),
        ("f.failed_logins_60m", 60),
    ]:
        h = EventHistory()
        w = mins * 60
        h.record_event(_login(1, -w - 1, cid="C-1", success=False))  # outside
        h.record_event(_login(2, -w, cid="C-1", success=False))  # exact boundary
        h.record_event(_login(3, -10, cid="C-1", success=True))  # success=True excluded
        ctx = EvalContext(_transfer(4, 0, cid="C-1"), h)
        assert ctx.get_fact(mark(fname)) == 1

    # 9) Latest field features: f.last_memo, f.last_out_memo, f.last_reset_method, f.new_device
    h = EventHistory()
    h.record_event(_transfer(1, -300, account_id="A-1", memo="first-tr"))
    h.record_event(_mfs(2, -200, account_id="A-1", memo="mfs-memo"))
    h.record_event(_password_reset(3, -150, cid="C-1", method="SMS_OTP"))
    h.record_event(_password_reset(4, -100, cid="C-1", method="CALL_CENTER"))
    h.record_event(_device_change(5, -90, cid="C-1", old_device_id="D-1", new_device_id="D-2"))
    h.record_event(_device_change(6, -50, cid="C-1", old_device_id="D-2", new_device_id="D-3"))
    ctx = EvalContext(_transfer(7, 0, cid="C-1", account_id="A-1", memo="current"), h)
    assert ctx.get_fact(mark("f.last_memo")) == "first-tr"
    assert ctx.get_fact(mark("f.last_out_memo")) == "mfs-memo"
    assert ctx.get_fact(mark("f.last_reset_method")) == "CALL_CENTER"
    assert ctx.get_fact(mark("f.new_device")) == "D-3"

    # 10) mins_since_* features (exact floor-minute boundaries: 119s -> 1, 120s -> 2)
    h = EventHistory()
    h.record_event(_device_change(1, -359, cid="C-1"))  # 5m 59s -> 5
    h.record_event(_login(2, -300, cid="C-1", success=False))  # 5m 00s -> 5
    h.record_event(_login(3, -241, cid="C-1", success=True))  # 4m 01s -> 4
    h.record_event(_bill(4, -180, account_id="A-1"))  # 3m 00s -> 3
    h.record_event(_password_reset(5, -119, cid="C-1"))  # 1m 59s -> 1
    h.record_event(_sim_swap(6, -59, cid="C-1"))  # 0m 59s -> 0
    ctx = EvalContext(_transfer(7, 0, cid="C-1", account_id="A-1"), h)
    assert ctx.get_fact(mark("f.mins_since_device_change")) == 5
    assert ctx.get_fact(mark("f.mins_since_fail")) == 5
    assert ctx.get_fact(mark("f.mins_since_login")) == 4
    assert ctx.get_fact(mark("f.mins_since_out")) == 3
    assert ctx.get_fact(mark("f.mins_since_reset")) == 1
    assert ctx.get_fact(mark("f.mins_since_sim_swap")) == 0
    # Empty history -> all mins_since_* return None
    empty = EvalContext(_transfer(1, 0, cid="C-NONE", account_id="A-NONE"), EventHistory())
    for ms_name in (
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.mins_since_sim_swap",
    ):
        assert empty.get_fact(ms_name) is None

    # 11) Outgoing counts: f.out_count_{10,15,20,25,30}m & f.out_cnt_60m
    for fname, mins in [
        ("f.out_count_10m", 10),
        ("f.out_count_15m", 15),
        ("f.out_count_20m", 20),
        ("f.out_count_25m", 25),
        ("f.out_count_30m", 30),
        ("f.out_cnt_60m", 60),
    ]:
        h = EventHistory()
        w = mins * 60
        h.record_event(_transfer(1, -w - 1, account_id="A-1"))  # outside
        h.record_event(_transfer(2, -w, account_id="A-1"))  # boundary
        h.record_event(_mfs(3, -120, account_id="A-1"))
        h.record_event(_card(4, -60, account_id="A-1"))
        h.record_event(_bill(5, -30, account_id="A-1"))
        # SALARY_CREDIT must NOT count as outgoing
        h.record_event({**_env(6, "SALARY_CREDIT", -10), "customer": _cust(), "account_id": "A-1", "amount": 5000, "source": "X"})
        ctx = EvalContext(_transfer(7, 0, account_id="A-1"), h)
        assert ctx.get_fact(mark(fname)) == 4

    # 12) Outgoing sums: f.out_sum_{15,30,60,90}m, f.out_sum_30m_inc, f.out_new_sum_90m
    for fname, mins in [
        ("f.out_sum_15m", 15),
        ("f.out_sum_30m", 30),
        ("f.out_sum_60m", 60),
        ("f.out_sum_90m", 90),
    ]:
        h = EventHistory()
        w = mins * 60
        h.record_event(_transfer(1, -w - 1, account_id="A-1", amount=9999))  # outside
        h.record_event(_bill(2, -w, account_id="A-1", amount=1000))  # boundary
        h.record_event(_mfs(3, -60, account_id="A-1", amount=2500))
        ctx = EvalContext(_transfer(4, 0, account_id="A-1", amount=4000), h)
        assert ctx.get_fact(mark(fname)) == 3500
        if mins == 30:
            assert ctx.get_fact(mark("f.out_sum_30m_inc")) == 7500  # 3500 + current 4000

    h = EventHistory()
    h.record_event(_transfer(1, -5401, account_id="A-1", amount=9000, first_seen=None))  # outside
    h.record_event(_transfer(2, -5400, account_id="A-1", amount=3000, first_seen=None))  # boundary + new payee
    h.record_event(_transfer(3, -60, account_id="A-1", amount=5000, first_seen="2025-01-01"))  # known payee excluded
    ctx = EvalContext(_transfer(4, 0, account_id="A-1", amount=8000, first_seen=None), h)
    assert ctx.get_fact(mark("f.out_new_sum_90m")) == 3000

    # 13) f.tr_max_60m
    h = EventHistory()
    h.record_event(_transfer(1, -3601, account_id="A-1", amount=90000))  # outside
    h.record_event(_transfer(2, -3600, account_id="A-1", amount=12000))  # exact boundary
    h.record_event(_mfs(3, -60, account_id="A-1", amount=80000))  # MFS ignored (TRANSFER only)
    h.record_event(_transfer(4, -30, account_id="A-1", amount=7000))
    ctx = EvalContext(_transfer(5, 0, account_id="A-1", amount=50000), h)
    assert ctx.get_fact(mark("f.tr_max_60m")) == 12000

    # Confirm 100% of all 49 features were explicitly verified!
    assert covered == set(FEATURE_REGISTRY.keys())


# ---------------------------------------------------------------------------
# 4. Critical Edge Cases: Missing Group Key, Typed Distinct Sets, Latest Null/Empty
# ---------------------------------------------------------------------------


def test_missing_current_event_key_returns_none_not_zero() -> None:
    h = EventHistory()
    h.record_event(_card(1, -60, card_id="CARD-1", amount=500))
    h.record_event(_transfer(2, -50, device_id="D-1", amount=20000, cp_acct="X-1"))
    h.record_event(_mfs(3, -40, account_id="A-1", agent_id="AG-1", amount=25000))

    # TRANSFER has no card_id -> f.card_30m is None (NOT 0)
    tr_ctx = EvalContext(_transfer(4, 0, account_id="A-1", device_id="D-1"), h)
    assert tr_ctx.get_fact("f.card_30m") is None
    assert tr_ctx.get_fact("f.card_max_120m") is None

    # MFS_CASHOUT has no device_id -> f.dev_big_60m, f.dev_fail_30m, f.dev_people_60m are None (NOT 0)
    mfs_ctx = EvalContext(_mfs(5, 0, account_id="A-1"), h)
    assert mfs_ctx.get_fact("f.dev_big_60m") is None
    assert mfs_ctx.get_fact("f.dev_fail_30m") is None
    assert mfs_ctx.get_fact("f.dev_people_60m") is None
    assert mfs_ctx.get_fact("f.payers_60m") is None  # no counterparty.account_id

    # LOGIN has no account_id -> f.agents_90m and f.out_count_10m are None
    login_ctx = EvalContext(_login(6, 0, cid="C-1"), h)
    assert login_ctx.get_fact("f.agents_90m") is None
    assert login_ctx.get_fact("f.out_count_10m") is None


def test_typed_distinct_sets_distinguish_int_one_and_bool_true() -> None:
    h = EventHistory()
    # Synthetic raw events testing JSON type distinctness (1 vs True)
    h.record_event(_transfer(1, -120, account_id=1, cp_acct="X-MIX"))  # type: ignore[arg-type]
    h.record_event(_transfer(2, -60, account_id=True, cp_acct="X-MIX"))  # type: ignore[arg-type]

    ctx = EvalContext(_transfer(3, 0, account_id="A-STR", cp_acct="X-MIX"), h)
    # 1 and True MUST be counted as 2 distinct values!
    assert ctx.get_fact("f.payers_60m") == 2
    # INC=True adds "A-STR" -> 3 distinct values
    assert ctx.get_fact("f.senders_to_cp_60m") == 3

    # Also verify secondary index keys don't collide between 1 and True
    h2 = EventHistory()
    h2.record_event(_mfs(1, -60, account_id=1, agent_id=1))  # type: ignore[arg-type]
    h2.record_event(_mfs(2, -30, account_id=1, agent_id=True))  # type: ignore[arg-type]
    h2.record_event(_mfs(3, -20, account_id=True, agent_id="AG-BOOL"))  # type: ignore[arg-type]
    ctx_int = EvalContext(_mfs(4, 0, account_id=1, agent_id="1"), h2)  # type: ignore[arg-type]
    # 1, True, and "1" are 3 distinct types for account_id=1; account_id=True is isolated!
    assert ctx_int.get_fact("f.agents_90m") == 3


def test_last_memo_and_last_out_memo_null_latest_and_empty_string() -> None:
    h = EventHistory()
    h.record_event(_transfer(1, -300, account_id="A-1", memo="older-transfer-memo"))
    # Latest MFS_CASHOUT has memo=None -> f.last_out_memo MUST return None (no fallback!)
    # while f.last_memo still sees the latest TRANSFER ("older-transfer-memo")
    h.record_event(_mfs(2, -200, account_id="A-1", memo=None))
    ctx1 = EvalContext(_transfer(3, -100, account_id="A-1", memo="x"), h)
    assert ctx1.get_fact("f.last_out_memo") is None
    assert ctx1.get_fact("f.last_memo") == "older-transfer-memo"

    # Now record a TRANSFER with memo=None -> both f.last_memo and f.last_out_memo return None
    h.record_event(_transfer(4, -80, account_id="A-1", memo=None))
    ctx2 = EvalContext(_transfer(5, -50, account_id="A-1", memo="y"), h)
    assert ctx2.get_fact("f.last_memo") is None
    assert ctx2.get_fact("f.last_out_memo") is None

    # Empty string "" is present and MUST be returned as "" (not None)
    h.record_event(_transfer(6, -20, account_id="A-1", memo=""))
    ctx3 = EvalContext(_transfer(7, 0, account_id="A-1", memo="z"), h)
    assert ctx3.get_fact("f.last_memo") == ""
    assert ctx3.get_fact("f.last_out_memo") == ""


def test_build_response_facts_preserves_none_and_excludes_event_and_unknown() -> None:
    h = EventHistory()
    ctx = EvalContext(_card(1, 0, account_id="A-1", card_id="CARD-1"), h, account_balance=45000)

    referenced = [
        "event.amount",  # excluded (event.*)
        "event.card_id",  # excluded (event.*)
        "unknown.risk_score",  # excluded (unknown)
        "f.nonexistent_99m",  # excluded (unknown)
        "account.balance",  # included -> 45000
        "txn.geo_is_home",  # included -> None (CARD_TXN has no geo)
        "counterparty.is_new",  # included -> None (CARD_TXN is not TRANSFER)
        "f.card_30m",  # included -> 0
        "f.card_max_30m",  # included -> None (empty history)
        "f.mins_since_sim_swap",  # included -> None
    ]
    facts = build_response_facts(ctx, referenced)
    assert facts == {
        "account.balance": 45000,
        "txn.geo_is_home": None,
        "counterparty.is_new": None,
        "f.card_30m": 0,
        "f.card_max_30m": None,
        "f.mins_since_sim_swap": None,
    }


def test_event_history_copy_is_isolated() -> None:
    h = EventHistory()
    h.record_event(_login(1, -120, cid="C-1", success=False))
    snap = h.copy()
    h.record_event(_login(2, -60, cid="C-1", success=False))

    assert EvalContext(_transfer(3, 0, cid="C-1"), snap).get_fact("f.failed_logins_45m") == 1
    assert EvalContext(_transfer(3, 0, cid="C-1"), h).get_fact("f.failed_logins_45m") == 2


# ---------------------------------------------------------------------------
# 5. Night 0 Official Practice File Fact Replay (Seq 1-6)
# ---------------------------------------------------------------------------


def test_night_0_replay_seq_6_exact_expected_facts() -> None:
    candidates = [
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ]
    night0_path = next((p for p in candidates if p.exists()), None)
    assert night0_path is not None, "Night_Watch_Night_0.json not found"

    night0 = json.loads(night0_path.read_text(encoding="utf-8"))
    # Sort deliveries by seq (simulating sequencer ordering 1..6)
    by_seq = {d["event"]["seq"]: d for d in night0["deliveries"]}

    history = EventHistory()
    for seq in range(1, 6):
        sanitized = validate_and_sanitize_event(by_seq[seq]["event"])
        history.record_event(sanitized)

    seq6_delivery = by_seq[6]
    seq6_event = validate_and_sanitize_event(seq6_delivery["event"])
    expected_facts = seq6_delivery["body"]["facts"]

    # Rules in R-2 reference:
    # R-ATO-02: f.mins_since_sim_swap, counterparty.is_new, event.amount, f.out_count_10m
    # R-ATO-03: f.failed_logins_45m, f.mins_since_sim_swap
    r2_referenced = [
        "f.mins_since_sim_swap",
        "counterparty.is_new",
        "event.amount",
        "f.out_count_10m",
        "f.failed_logins_45m",
    ]
    ctx = EvalContext(seq6_event, history, account_balance=80000)
    actual_facts = build_response_facts(ctx, r2_referenced)

    assert actual_facts == {
        "f.mins_since_sim_swap": 15,
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
        "f.failed_logins_45m": 2,
    }
    assert actual_facts == expected_facts
