"""Phase 1 comprehensive verification suite for app/models.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from app.models import (
    EVENT_TYPES,
    MAX_BODY_BYTES,
    MAX_RULES_PER_RULESET,
    MAX_RULE_TEXT_LEN,
    ValidationError400,
    is_strict_bool,
    is_strict_int,
    parse_bd_timestamp,
    parse_iso_date,
    raw_parse_and_envelope,
    validate_and_sanitize_event,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_customer() -> dict[str, Any]:
    return {
        "id": "C-101",
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 2,
        "avg_monthly_out": 25000,
        "home_geo": "Dhaka",
    }


def _base_ruleset() -> dict[str, Any]:
    return {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-01",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 50000 Taka or more, hold it for the analysts as an account takeover, and keep checking the rest.",
            }
        ],
    }


def _valid_events_by_type() -> dict[str, dict[str, Any]]:
    env = {
        "session_id": "S-test",
        "seq": 2,
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:02+06:00",
    }
    return {
        "SESSION_START": {
            **env,
            "seq": 1,
            "type": "SESSION_START",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T06:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [
                    {"account_id": "A-101", "customer_id": "C-101", "balance": 100000}
                ],
                "rules": _base_ruleset(),
            },
        },
        "SESSION_END": {
            **env,
            "type": "SESSION_END",
        },
        "RULES_UPDATE": {
            **env,
            "type": "RULES_UPDATE",
            "rules": _base_ruleset(),
        },
        "ANALYST_VERDICT": {
            **env,
            "type": "ANALYST_VERDICT",
            "ref_seq": 2,
            "verdict": "FRAUD",
        },
        "LOGIN": {
            **env,
            "type": "LOGIN",
            "customer": _base_customer(),
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": True,
        },
        "SIM_SWAP": {
            **env,
            "type": "SIM_SWAP",
            "customer": _base_customer(),
        },
        "DEVICE_CHANGE": {
            **env,
            "type": "DEVICE_CHANGE",
            "customer": _base_customer(),
            "old_device_id": "D-old",
            "new_device_id": "D-new",
        },
        "PASSWORD_RESET": {
            **env,
            "type": "PASSWORD_RESET",
            "customer": _base_customer(),
            "device_id": "D-1",
            "method": "SMS_OTP",
        },
        "BENEFICIARY_ADD": {
            **env,
            "type": "BENEFICIARY_ADD",
            "customer": _base_customer(),
            "beneficiary": {
                "account_id": "X-900",
                "bank": "Pubali Bank",
                "name": "Rahim Store",
            },
        },
        "SALARY_CREDIT": {
            **env,
            "type": "SALARY_CREDIT",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 55000,
            "source": "ByteCorp Ltd",
        },
        "REMITTANCE_IN": {
            **env,
            "type": "REMITTANCE_IN",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 120000,
            "source_country": "MY",
        },
        "TRANSFER": {
            **env,
            "type": "TRANSFER",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 15000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-900",
                "bank": "Pubali Bank",
                "name": "Rahim Store",
                "first_seen": "2025-05-20",
            },
            "memo": "জরুরি পেমেন্ট",
        },
        "MFS_CASHOUT": {
            **env,
            "type": "MFS_CASHOUT",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 5000,
            "agent_id": "AG-77",
            "geo": "Rajshahi",
            "memo": "cash out",
        },
        "CARD_TXN": {
            **env,
            "type": "CARD_TXN",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 2500,
            "card_id": "CARD-9",
            "merchant": {
                "id": "M-55",
                "category": "GROCERY",
                "country": "BD",
            },
            "entry_mode": "POS",
        },
        "BILL_PAY": {
            **env,
            "type": "BILL_PAY",
            "customer": _base_customer(),
            "account_id": "A-101",
            "amount": 1800,
            "biller_category": "ELECTRICITY",
        },
    }


def _expect_400(code: str, fn, *args, **kwargs) -> None:
    with pytest.raises(ValidationError400) as exc_info:
        fn(*args, **kwargs)
    assert exc_info.value.code == code


# ---------------------------------------------------------------------------
# 1. Raw Parse, Body Size Limit, Canonicalization & Minimal Envelope
# ---------------------------------------------------------------------------


def test_raw_parse_oversized_payload_rejected_as_invalid_field() -> None:
    # Exactly 1 MB (1,048,576 bytes) passes raw_parse_and_envelope
    prefix = b'{"session_id":"S-1","seq":1,"pad":"'
    suffix = b'"}'
    pad_len = MAX_BODY_BYTES - len(prefix) - len(suffix)
    exact_1mb = prefix + (b"a" * pad_len) + suffix
    assert len(exact_1mb) == MAX_BODY_BYTES

    data, sid, seq, canonical = raw_parse_and_envelope(exact_1mb)
    assert sid == "S-1"
    assert seq == 1
    assert isinstance(canonical, str)

    # 1,048,577 bytes (> 1 MB) rejected with INVALID_FIELD (even if invalid JSON)
    over_1mb = exact_1mb[:-2] + b'a"}'
    assert len(over_1mb) == MAX_BODY_BYTES + 1
    _expect_400("INVALID_FIELD", raw_parse_and_envelope, over_1mb)


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"{not json}",
        b'{"session_id": "S-1", "seq": 1',
        b"[]",
        b"[1, 2, 3]",
        b"123",
        b'"hello"',
        b"true",
        b"null",
        b"\xff\xfe\x00\x00",  # invalid UTF-8
        b'{"session_id":"S-1","seq":1,"x":NaN}',
        b'{"session_id":"S-1","seq":1,"x":Infinity}',
        b'{"session_id":"S-1","seq":1,"x":-Infinity}',
    ],
)
def test_raw_parse_malformed_or_non_dict_json(raw_bytes: bytes) -> None:
    _expect_400("MALFORMED_JSON", raw_parse_and_envelope, raw_bytes)


def test_canonical_preserves_distinct_json_types_and_unicode() -> None:
    _, _, _, c_int = raw_parse_and_envelope(
        '{"seq":1,"session_id":"S-1","v":1,"bn":"বাংলা"}'.encode("utf-8")
    )
    _, _, _, c_float = raw_parse_and_envelope(
        '{"bn":"বাংলা","v":1.0,"session_id":"S-1","seq":1}'.encode("utf-8")
    )
    _, _, _, c_bool = raw_parse_and_envelope(
        '{"v":true,"seq":1,"bn":"বাংলা","session_id":"S-1"}'.encode("utf-8")
    )
    _, _, _, c_int_reordered = raw_parse_and_envelope(
        '{"bn": "বাংলা", "v": 1, "seq": 1, "session_id": "S-1"}'.encode("utf-8")
    )

    assert c_int == c_int_reordered
    assert "বাংলা" in c_int  # ensure_ascii=False preserved raw Unicode
    assert len({c_int, c_float, c_bool}) == 3


@pytest.mark.parametrize(
    "payload,expected_code",
    [
        ({"seq": 1}, "MISSING_FIELD"),
        ({"session_id": None, "seq": 1}, "MISSING_FIELD"),
        ({"session_id": "", "seq": 1}, "INVALID_FIELD"),
        ({"session_id": "   \t\n ", "seq": 1}, "INVALID_FIELD"),
        ({"session_id": 123, "seq": 1}, "INVALID_FIELD"),
        ({"session_id": True, "seq": 1}, "INVALID_FIELD"),
        ({"session_id": "S-1"}, "MISSING_FIELD"),
        ({"session_id": "S-1", "seq": None}, "MISSING_FIELD"),
        ({"session_id": "S-1", "seq": 0}, "INVALID_FIELD"),
        ({"session_id": "S-1", "seq": -5}, "INVALID_FIELD"),
        ({"session_id": "S-1", "seq": True}, "INVALID_FIELD"),
        ({"session_id": "S-1", "seq": False}, "INVALID_FIELD"),
        ({"session_id": "S-1", "seq": 1.0}, "INVALID_FIELD"),
        ({"session_id": "S-1", "seq": "1"}, "INVALID_FIELD"),
    ],
)
def test_envelope_session_id_and_seq_validation(
    payload: dict[str, Any], expected_code: str
) -> None:
    raw = json.dumps(payload).encode("utf-8")
    _expect_400(expected_code, raw_parse_and_envelope, raw)


# ---------------------------------------------------------------------------
# 2. Strict Type & Bangladesh Timestamp / Date Helpers
# ---------------------------------------------------------------------------


def test_strict_int_and_bool_helpers() -> None:
    assert is_strict_int(0) is True
    assert is_strict_int(2**80) is True
    assert is_strict_int(True) is False
    assert is_strict_int(False) is False
    assert is_strict_int(1.0) is False
    assert is_strict_int("1") is False

    assert is_strict_bool(True) is True
    assert is_strict_bool(False) is True
    assert is_strict_bool(1) is False
    assert is_strict_bool(0) is False


@pytest.mark.parametrize(
    "valid_ts",
    [
        "2026-12-10T22:30:00+06:00",
        "2026-12-11T00:00:00+06:00",
        "2024-02-29T23:59:59+06:00",  # leap year
    ],
)
def test_valid_bd_timestamps(valid_ts: str) -> None:
    dt = parse_bd_timestamp(valid_ts)
    assert dt.utcoffset().total_seconds() == 6 * 3600


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-12-10T22:30:00.000+06:00",  # fractional seconds
        "2026-12-10T22:30:00.1+06:00",
        "2026-12-10T22:30:00Z",  # UTC Z
        "2026-12-10T22:30:00+00:00",  # wrong offset
        "2026-12-10T22:30:00+05:30",
        "2026-12-10T22:30:00-06:00",
        "2026-12-10T22:30:00+0600",  # missing colon in offset
        "2026-12-10 22:30:00+06:00",  # space instead of T
        "2026-12-10t22:30:00+06:00",  # lowercase t
        "2026-02-30T10:00:00+06:00",  # Feb 30
        "2025-02-29T10:00:00+06:00",  # non-leap year Feb 29
        "2026-13-01T10:00:00+06:00",  # month 13
        "2026-00-10T10:00:00+06:00",  # month 00
        "2026-12-10T24:00:00+06:00",  # hour 24
        "2026-12-10T22:60:00+06:00",  # minute 60
        "2026-12-10T22:30:60+06:00",  # second 60
        "2026-12-10T22:30:00+06:00\n",  # trailing newline
        "২০২৬-১২-১০T২২:৩০:০০+06:00",  # non-ASCII digits
        1700000000,
    ],
)
def test_invalid_bd_timestamps_rejected(bad_ts: Any) -> None:
    _expect_400("INVALID_FIELD", parse_bd_timestamp, bad_ts)


@pytest.mark.parametrize(
    "bad_date",
    [
        "2026-02-30",
        "2025-02-29",
        "2026-13-01",
        "2026/12/10",
        "10-12-2026",
        "2026-12-10T00:00:00+06:00",
        "2026-12-10\n",
        "২০২৬-১২-১০",
        20261210,
        "",
    ],
)
def test_invalid_iso_dates_rejected(bad_date: Any) -> None:
    _expect_400("INVALID_FIELD", parse_iso_date, bad_date)


# ---------------------------------------------------------------------------
# 3. All 15 Event Types, Error Codes, Edge Cases & Whitelisted Sanitization
# ---------------------------------------------------------------------------


def test_all_15_valid_event_schemas_pass() -> None:
    samples = _valid_events_by_type()
    assert set(samples.keys()) == EVENT_TYPES
    assert len(samples) == 15

    for event_type, sample in samples.items():
        raw = json.dumps(sample, ensure_ascii=False).encode("utf-8")
        parsed, sid, seq, canonical = raw_parse_and_envelope(raw)
        sanitized = validate_and_sanitize_event(parsed)
        assert sanitized["type"] == event_type
        assert sanitized["session_id"] == sid
        assert sanitized["seq"] == seq
        assert isinstance(canonical, str)


def test_type_field_errors() -> None:
    base = copy.deepcopy(_valid_events_by_type()["SESSION_END"])

    missing_type = copy.deepcopy(base)
    del missing_type["type"]
    _expect_400("MISSING_FIELD", validate_and_sanitize_event, missing_type)

    null_type = copy.deepcopy(base)
    null_type["type"] = None
    _expect_400("MISSING_FIELD", validate_and_sanitize_event, null_type)

    int_type = copy.deepcopy(base)
    int_type["type"] = 42
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, int_type)

    unknown_type = copy.deepcopy(base)
    unknown_type["type"] = "WIRE_TRANSFER"
    _expect_400("UNKNOWN_TYPE", validate_and_sanitize_event, unknown_type)


def test_missing_vs_null_required_fields_on_events_and_nested_blocks() -> None:
    transfer = _valid_events_by_type()["TRANSFER"]

    # Top-level required field omitted vs null
    for field in ("customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty", "ts", "received_at"):
        omitted = copy.deepcopy(transfer)
        del omitted[field]
        _expect_400("MISSING_FIELD", validate_and_sanitize_event, omitted)

        nulled = copy.deepcopy(transfer)
        nulled[field] = None
        _expect_400("MISSING_FIELD", validate_and_sanitize_event, nulled)

    # Nested customer required field omitted vs null
    for c_field in ("id", "segment", "age_band", "account_age_days", "last_active_days", "avg_monthly_out", "home_geo"):
        omitted = copy.deepcopy(transfer)
        del omitted["customer"][c_field]
        _expect_400("MISSING_FIELD", validate_and_sanitize_event, omitted)

        nulled = copy.deepcopy(transfer)
        nulled["customer"][c_field] = None
        _expect_400("MISSING_FIELD", validate_and_sanitize_event, nulled)


def test_counterparty_first_seen_null_allowed_but_missing_key_rejected() -> None:
    transfer = copy.deepcopy(_valid_events_by_type()["TRANSFER"])
    transfer["counterparty"]["first_seen"] = None
    sanitized = validate_and_sanitize_event(transfer)
    assert sanitized["counterparty"]["first_seen"] is None

    missing_key = copy.deepcopy(transfer)
    del missing_key["counterparty"]["first_seen"]
    _expect_400("MISSING_FIELD", validate_and_sanitize_event, missing_key)

    invalid_date = copy.deepcopy(transfer)
    invalid_date["counterparty"]["first_seen"] = "2026-02-30"
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, invalid_date)


@pytest.mark.parametrize("event_type", ["TRANSFER", "MFS_CASHOUT"])
def test_optional_memo_omitted_null_string_and_invalid_type(event_type: str) -> None:
    base = _valid_events_by_type()[event_type]

    # Omitted -> normalized to None
    omitted = copy.deepcopy(base)
    del omitted["memo"]
    res_omitted = validate_and_sanitize_event(omitted)
    assert "memo" in res_omitted and res_omitted["memo"] is None

    # Explicit null -> normalized to None
    nulled = copy.deepcopy(base)
    nulled["memo"] = None
    res_nulled = validate_and_sanitize_event(nulled)
    assert "memo" in res_nulled and res_nulled["memo"] is None

    # Empty string -> preserved as ""
    empty_str = copy.deepcopy(base)
    empty_str["memo"] = ""
    res_empty = validate_and_sanitize_event(empty_str)
    assert res_empty["memo"] == ""

    # Non-empty Bangla/English string -> preserved
    with_text = copy.deepcopy(base)
    with_text["memo"] = "Eid gift ১০০০"
    res_text = validate_and_sanitize_event(with_text)
    assert res_text["memo"] == "Eid gift ১০০০"

    # Non-string memo -> INVALID_FIELD
    bad_memo = copy.deepcopy(base)
    bad_memo["memo"] = 12345
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, bad_memo)


def test_session_start_constraints() -> None:
    start = _valid_events_by_type()["SESSION_START"]

    # seq != 1 -> INVALID_FIELD
    bad_seq = copy.deepcopy(start)
    bad_seq["seq"] = 2
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, bad_seq)

    # Empty accounts list -> INVALID_FIELD
    empty_accounts = copy.deepcopy(start)
    empty_accounts["config"]["accounts"] = []
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, empty_accounts)

    # Duplicate account_ids -> INVALID_FIELD
    dup_accounts = copy.deepcopy(start)
    dup_accounts["config"]["accounts"].append(
        {"account_id": "A-101", "customer_id": "C-102", "balance": 500}
    )
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, dup_accounts)

    # Negative opening balance -> INVALID_FIELD
    neg_balance = copy.deepcopy(start)
    neg_balance["config"]["accounts"][0]["balance"] = -1
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, neg_balance)

    # Duplicate rule.ids -> INVALID_FIELD
    dup_rules = copy.deepcopy(start)
    dup_rules["config"]["rules"]["rules"].append(
        copy.deepcopy(dup_rules["config"]["rules"]["rules"][0])
    )
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, dup_rules)

    # > MAX_RULES_PER_RULESET rules -> INVALID_FIELD
    too_many_rules = copy.deepcopy(start)
    too_many_rules["config"]["rules"]["rules"] = [
        {"id": f"R-{i}", "priority": i, "enabled": True, "text": "approve it with no fraud reason, and keep checking the rest."}
        for i in range(MAX_RULES_PER_RULESET + 1)
    ]
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, too_many_rules)

    # Empty rule text ("") and > MAX_RULE_TEXT_LEN chars rule text -> INVALID_FIELD
    empty_text = copy.deepcopy(start)
    empty_text["config"]["rules"]["rules"][0]["text"] = ""
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, empty_text)

    long_text = copy.deepcopy(start)
    long_text["config"]["rules"]["rules"][0]["text"] = "x" * (MAX_RULE_TEXT_LEN + 1)
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, long_text)

    # Pipeline system reason in default.reason -> INVALID_FIELD
    sys_reason = copy.deepcopy(start)
    sys_reason["config"]["rules"]["default"]["reason"] = "ACCOUNT_FROZEN"
    _expect_400("INVALID_FIELD", validate_and_sanitize_event, sys_reason)


def test_bool_and_float_rejected_where_int_expected_and_int_rejected_where_bool_expected() -> None:
    transfer = _valid_events_by_type()["TRANSFER"]

    for bad_amount in (True, False, 100.0, 100.5, "100", 0, -50):
        evt = copy.deepcopy(transfer)
        evt["amount"] = bad_amount
        _expect_400("INVALID_FIELD", validate_and_sanitize_event, evt)

    for bad_age in (True, False, 10.0, -1):
        evt = copy.deepcopy(transfer)
        evt["customer"]["account_age_days"] = bad_age
        _expect_400("INVALID_FIELD", validate_and_sanitize_event, evt)

    login = _valid_events_by_type()["LOGIN"]
    for bad_success in (1, 0, "true", "false"):
        evt = copy.deepcopy(login)
        evt["success"] = bad_success
        _expect_400("INVALID_FIELD", validate_and_sanitize_event, evt)

    verdict = _valid_events_by_type()["ANALYST_VERDICT"]
    for bad_ref in (True, False, 1.0, 0, -1):
        evt = copy.deepcopy(verdict)
        evt["ref_seq"] = bad_ref
        _expect_400("INVALID_FIELD", validate_and_sanitize_event, evt)


def test_large_arbitrary_precision_integers_above_53_bits_supported() -> None:
    big_amount = (1 << 62) + 987654321  # > 53-bit IEEE-754 float precision & > 32-bit int
    transfer = copy.deepcopy(_valid_events_by_type()["TRANSFER"])
    transfer["amount"] = big_amount
    transfer["customer"]["avg_monthly_out"] = big_amount * 2

    raw = json.dumps(transfer).encode("utf-8")
    parsed, _, _, canonical = raw_parse_and_envelope(raw)
    sanitized = validate_and_sanitize_event(parsed)

    assert sanitized["amount"] == big_amount
    assert sanitized["customer"]["avg_monthly_out"] == big_amount * 2
    assert str(big_amount) in canonical


def test_whitelisted_sanitization_strips_all_top_level_and_nested_extra_keys() -> None:
    # LOGIN with extra "amount": 99999 (must NOT leak into f.cust_amt_60m!) and nested extra keys
    login = copy.deepcopy(_valid_events_by_type()["LOGIN"])
    login["amount"] = 99999
    login["account_id"] = "A-101"
    login["unexpected_top"] = {"nested": True}
    login["customer"]["vip_tier"] = "GOLD"

    raw = json.dumps(login).encode("utf-8")
    parsed, _, _, canonical = raw_parse_and_envelope(raw)
    assert '"amount":99999' in canonical
    assert '"vip_tier":"GOLD"' in canonical

    sanitized_login = validate_and_sanitize_event(parsed)
    assert "amount" not in sanitized_login
    assert "account_id" not in sanitized_login
    assert "unexpected_top" not in sanitized_login
    assert "vip_tier" not in sanitized_login["customer"]
    assert set(sanitized_login.keys()) == {
        "session_id",
        "seq",
        "type",
        "ts",
        "received_at",
        "customer",
        "device_id",
        "geo",
        "success",
    }

    # MFS_CASHOUT with extra "device_id" (must NOT leak into f.dev_big_60m!)
    cashout = copy.deepcopy(_valid_events_by_type()["MFS_CASHOUT"])
    cashout["device_id"] = "D-injected"
    sanitized_cashout = validate_and_sanitize_event(cashout)
    assert "device_id" not in sanitized_cashout

    # SESSION_START with nested extra keys in config, accounts, rules, default, rule item
    start = copy.deepcopy(_valid_events_by_type()["SESSION_START"])
    start["extra_env"] = 1
    start["config"]["extra_cfg"] = 2
    start["config"]["accounts"][0]["extra_acc"] = 3
    start["config"]["rules"]["extra_rs"] = 4
    start["config"]["rules"]["default"]["extra_def"] = 5
    start["config"]["rules"]["rules"][0]["extra_rule"] = 6

    sanitized_start = validate_and_sanitize_event(start)
    assert "extra_env" not in sanitized_start
    assert "extra_cfg" not in sanitized_start["config"]
    assert "extra_acc" not in sanitized_start["config"]["accounts"][0]
    assert "extra_rs" not in sanitized_start["config"]["rules"]
    assert "extra_def" not in sanitized_start["config"]["rules"]["default"]
    assert "extra_rule" not in sanitized_start["config"]["rules"]["rules"][0]


# ---------------------------------------------------------------------------
# 4. Night 0 Official Practice File Verification
# ---------------------------------------------------------------------------


def test_parse_all_events_in_night_0_without_error() -> None:
    candidates = [
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ]
    night0_path = next((p for p in candidates if p.exists()), None)
    assert night0_path is not None, "Night_Watch_Night_0.json not found in workspace"

    night0 = json.loads(night0_path.read_text(encoding="utf-8"))
    deliveries = night0["deliveries"]
    assert len(deliveries) == 7

    for delivery in deliveries:
        raw_bytes = json.dumps(delivery["event"], ensure_ascii=False).encode("utf-8")
        parsed, session_id, seq, canonical = raw_parse_and_envelope(raw_bytes)
        sanitized = validate_and_sanitize_event(parsed)

        assert session_id == "S-014"
        assert seq == delivery["event"]["seq"]
        assert sanitized["type"] == delivery["event"]["type"]
        assert isinstance(canonical, str) and len(canonical) > 0
