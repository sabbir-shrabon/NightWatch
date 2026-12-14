"""Stage 1 stateless validation, canonical JSON parsing, and whitelisted event schemas."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, TypeGuard

MAX_BODY_BYTES = 1_048_576
MAX_RULES_PER_RULESET = 500
MIN_RULE_TEXT_LEN = 1
MAX_RULE_TEXT_LEN = 16_000

BD_TZ = timezone(timedelta(hours=6))

_BD_TIMESTAMP_RE = re.compile(
    r"\A([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})\+06:00\Z"
)
_ISO_DATE_RE = re.compile(r"\A([0-9]{4})-([0-9]{2})-([0-9]{2})\Z")

STAGE1_400_CODES = frozenset({
    "MALFORMED_JSON",
    "MISSING_FIELD",
    "INVALID_FIELD",
    "UNKNOWN_TYPE",
})

ALL_400_CODES = STAGE1_400_CODES | frozenset({
    "UNKNOWN_SESSION",
    "UNKNOWN_ACCOUNT",
})

MONEY_IN_TYPES = frozenset({
    "SALARY_CREDIT",
    "REMITTANCE_IN",
})

MONEY_OUT_TYPES = frozenset({
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
})

MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

NON_MONEY_TYPES = frozenset({
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "ANALYST_VERDICT",
    "LOGIN",
    "SIM_SWAP",
    "DEVICE_CHANGE",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
})

EVENT_TYPES = MONEY_TYPES | NON_MONEY_TYPES

RULE_DECISIONS = frozenset({
    "APPROVE",
    "HOLD",
    "DECLINE",
})

RULE_REASONS = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})

SYSTEM_REASONS = frozenset({
    "ACCOUNT_FROZEN",
    "INSUFFICIENT_FUNDS",
    "HOLD_CAPACITY_EXCEEDED",
})

VERDICT_VALUES = frozenset({
    "FRAUD",
    "LEGIT",
})

RAIL_VALUES = frozenset({
    "NPSB",
    "BEFTN",
    "RTGS",
    "INTERNAL",
})

ENTRY_MODE_VALUES = frozenset({
    "ONLINE",
    "POS",
})

CUSTOMER_SEGMENTS = frozenset({
    "STUDENT",
    "SALARIED",
    "BUSINESS",
    "ELDERLY",
    "EXPAT_FAMILY",
    "GENERAL",
})

CUSTOMER_AGE_BANDS = frozenset({
    "18-25",
    "26-35",
    "36-45",
    "46-59",
    "60+",
})


class ValidationError400(Exception):
    """HTTP 400 validation error carrying an official Night Watch error code."""

    def __init__(self, code: str) -> None:
        if code not in ALL_400_CODES:
            raise ValueError(f"Unsupported 400 error code: {code!r}")
        super().__init__(code)
        self.code = code


def is_strict_int(value: Any) -> TypeGuard[int]:
    """Return True iff value is an int and NOT a bool (since bool subclasses int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_bool(value: Any) -> TypeGuard[bool]:
    """Return True iff value is strictly a bool."""
    return isinstance(value, bool)


def parse_bd_timestamp(value: Any) -> datetime:
    """Validate an exact YYYY-MM-DDTHH:MM:SS+06:00 whole-second Bangladesh timestamp."""
    if not isinstance(value, str):
        raise ValidationError400("INVALID_FIELD")
    match = _BD_TIMESTAMP_RE.match(value)
    if match is None:
        raise ValidationError400("INVALID_FIELD")
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=BD_TZ)
    except ValueError as exc:
        raise ValidationError400("INVALID_FIELD") from exc


def validate_bd_timestamp(value: Any) -> str:
    """Validate Bangladesh timestamp format/calendar validity and return the string."""
    parse_bd_timestamp(value)
    return value


def parse_iso_date(value: Any) -> date:
    """Validate an exact YYYY-MM-DD calendar date and return a date instance."""
    if not isinstance(value, str):
        raise ValidationError400("INVALID_FIELD")
    match = _ISO_DATE_RE.match(value)
    if match is None:
        raise ValidationError400("INVALID_FIELD")
    year, month, day = (int(part) for part in match.groups())
    try:
        return date(year, month, day)
    except ValueError as exc:
        raise ValidationError400("INVALID_FIELD") from exc


def validate_iso_date(value: Any) -> str:
    """Validate YYYY-MM-DD calendar date and return the string."""
    parse_iso_date(value)
    return value


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def raw_parse_and_envelope(raw_bytes: bytes) -> tuple[dict[str, Any], str, int, str]:
    """Parse raw request bytes, compute canonical JSON, and validate minimal envelope.

    Precedence:
      1. Body size > 1_048_576 bytes -> INVALID_FIELD
      2. Invalid UTF-8, invalid JSON, non-standard JSON constants, or non-dict -> MALFORMED_JSON
      3. Canonical JSON string preserving exact JSON types (1 vs 1.0 vs true)
      4. session_id (absent/None -> MISSING_FIELD; non-str or blank -> INVALID_FIELD)
      5. seq (absent/None -> MISSING_FIELD; non-strict-int or < 1 -> INVALID_FIELD)
    """
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise ValidationError400("MALFORMED_JSON")

    if len(raw_bytes) > MAX_BODY_BYTES:
        raise ValidationError400("INVALID_FIELD")

    try:
        raw_text = bytes(raw_bytes).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError400("MALFORMED_JSON") from exc

    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValidationError400("MALFORMED_JSON") from exc

    if not isinstance(data, dict):
        raise ValidationError400("MALFORMED_JSON")

    canonical = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    session_id = _req_non_blank_str(data, "session_id")
    seq = _req_int(data, "seq", min_val=1)
    return data, session_id, seq, canonical


def _req_present(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError400("MISSING_FIELD")
    return obj[key]


def _req_str(
    obj: dict[str, Any],
    key: str,
    *,
    min_len: int | None = None,
    max_len: int | None = None,
) -> str:
    val = _req_present(obj, key)
    if not isinstance(val, str):
        raise ValidationError400("INVALID_FIELD")
    if min_len is not None and len(val) < min_len:
        raise ValidationError400("INVALID_FIELD")
    if max_len is not None and len(val) > max_len:
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_non_blank_str(obj: dict[str, Any], key: str) -> str:
    val = _req_str(obj, key)
    if not val.strip():
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _req_str(obj, key)
    if val not in allowed:
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_int(
    obj: dict[str, Any],
    key: str,
    *,
    min_val: int | None = None,
) -> int:
    val = _req_present(obj, key)
    if not is_strict_int(val):
        raise ValidationError400("INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_bool(obj: dict[str, Any], key: str) -> bool:
    val = _req_present(obj, key)
    if not is_strict_bool(val):
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _req_present(obj, key)
    if not isinstance(val, dict):
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_list(
    obj: dict[str, Any],
    key: str,
    *,
    min_len: int | None = None,
    max_len: int | None = None,
) -> list[Any]:
    val = _req_present(obj, key)
    if not isinstance(val, list):
        raise ValidationError400("INVALID_FIELD")
    if min_len is not None and len(val) < min_len:
        raise ValidationError400("INVALID_FIELD")
    if max_len is not None and len(val) > max_len:
        raise ValidationError400("INVALID_FIELD")
    return val


def _req_bd_timestamp(obj: dict[str, Any], key: str) -> str:
    val = _req_present(obj, key)
    return validate_bd_timestamp(val)


def _opt_memo(obj: dict[str, Any]) -> str | None:
    if "memo" not in obj or obj["memo"] is None:
        return None
    val = obj["memo"]
    if not isinstance(val, str):
        raise ValidationError400("INVALID_FIELD")
    return val


def _sanitize_customer(raw_parent: dict[str, Any]) -> dict[str, Any]:
    cust = _req_dict(raw_parent, "customer")
    return {
        "id": _req_str(cust, "id"),
        "segment": _req_enum(cust, "segment", CUSTOMER_SEGMENTS),
        "age_band": _req_enum(cust, "age_band", CUSTOMER_AGE_BANDS),
        "account_age_days": _req_int(cust, "account_age_days", min_val=0),
        "last_active_days": _req_int(cust, "last_active_days", min_val=0),
        "avg_monthly_out": _req_int(cust, "avg_monthly_out", min_val=0),
        "home_geo": _req_str(cust, "home_geo"),
    }


def _sanitize_ruleset(raw_parent: dict[str, Any], key: str = "rules") -> dict[str, Any]:
    ruleset = _req_dict(raw_parent, key)
    version = _req_str(ruleset, "version")

    default_raw = _req_dict(ruleset, "default")
    default_clean = {
        "decision": _req_enum(default_raw, "decision", RULE_DECISIONS),
        "reason": _req_enum(default_raw, "reason", RULE_REASONS),
    }

    rules_raw = _req_list(ruleset, "rules", max_len=MAX_RULES_PER_RULESET)
    seen_ids: set[str] = set()
    rules_clean: list[dict[str, Any]] = []

    for item in rules_raw:
        if not isinstance(item, dict):
            raise ValidationError400("INVALID_FIELD")
        rule_id = _req_str(item, "id")
        if rule_id in seen_ids:
            raise ValidationError400("INVALID_FIELD")
        seen_ids.add(rule_id)

        priority = _req_int(item, "priority")
        enabled = _req_bool(item, "enabled")
        text = _req_str(
            item,
            "text",
            min_len=MIN_RULE_TEXT_LEN,
            max_len=MAX_RULE_TEXT_LEN,
        )
        rules_clean.append({
            "id": rule_id,
            "priority": priority,
            "enabled": enabled,
            "text": text,
        })

    return {
        "version": version,
        "default": default_clean,
        "rules": rules_clean,
    }


def _sanitize_config(raw_parent: dict[str, Any]) -> dict[str, Any]:
    cfg = _req_dict(raw_parent, "config")
    night_start = _req_bd_timestamp(cfg, "night_start")
    night_end = _req_bd_timestamp(cfg, "night_end")
    hold_capacity_per_hour = _req_int(cfg, "hold_capacity_per_hour", min_val=0)
    gap_timeout_ms = _req_int(cfg, "gap_timeout_ms", min_val=0)

    accounts_raw = _req_list(cfg, "accounts", min_len=1)
    seen_accounts: set[str] = set()
    accounts_clean: list[dict[str, Any]] = []

    for item in accounts_raw:
        if not isinstance(item, dict):
            raise ValidationError400("INVALID_FIELD")
        account_id = _req_str(item, "account_id")
        if account_id in seen_accounts:
            raise ValidationError400("INVALID_FIELD")
        seen_accounts.add(account_id)

        customer_id = _req_str(item, "customer_id")
        balance = _req_int(item, "balance", min_val=0)
        accounts_clean.append({
            "account_id": account_id,
            "customer_id": customer_id,
            "balance": balance,
        })

    rules_clean = _sanitize_ruleset(cfg, "rules")

    return {
        "night_start": night_start,
        "night_end": night_end,
        "hold_capacity_per_hour": hold_capacity_per_hour,
        "gap_timeout_ms": gap_timeout_ms,
        "accounts": accounts_clean,
        "rules": rules_clean,
    }


def _sanitize_beneficiary(raw_parent: dict[str, Any]) -> dict[str, Any]:
    ben = _req_dict(raw_parent, "beneficiary")
    return {
        "account_id": _req_str(ben, "account_id"),
        "bank": _req_str(ben, "bank"),
        "name": _req_str(ben, "name"),
    }


def _sanitize_counterparty(raw_parent: dict[str, Any]) -> dict[str, Any]:
    cp = _req_dict(raw_parent, "counterparty")
    account_id = _req_str(cp, "account_id")
    bank = _req_str(cp, "bank")
    name = _req_str(cp, "name")

    if "first_seen" not in cp:
        raise ValidationError400("MISSING_FIELD")
    fs_raw = cp["first_seen"]
    first_seen = None if fs_raw is None else validate_iso_date(fs_raw)

    return {
        "account_id": account_id,
        "bank": bank,
        "name": name,
        "first_seen": first_seen,
    }


def _sanitize_merchant(raw_parent: dict[str, Any]) -> dict[str, Any]:
    merch = _req_dict(raw_parent, "merchant")
    return {
        "id": _req_str(merch, "id"),
        "category": _req_str(merch, "category"),
        "country": _req_str(merch, "country"),
    }


def validate_and_sanitize_event(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Validate all Stage 1 stateless event constraints and return a whitelisted dict.

    All unlisted extra fields at both top-level and nested levels are stripped.
    """
    if not isinstance(raw_data, dict):
        raise ValidationError400("MALFORMED_JSON")

    session_id = _req_non_blank_str(raw_data, "session_id")
    seq = _req_int(raw_data, "seq", min_val=1)

    if "type" not in raw_data or raw_data["type"] is None:
        raise ValidationError400("MISSING_FIELD")
    event_type = raw_data["type"]
    if not isinstance(event_type, str):
        raise ValidationError400("INVALID_FIELD")
    if event_type not in EVENT_TYPES:
        raise ValidationError400("UNKNOWN_TYPE")

    ts = _req_bd_timestamp(raw_data, "ts")
    received_at = _req_bd_timestamp(raw_data, "received_at")

    clean: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": received_at,
    }

    if event_type == "SESSION_START":
        if seq != 1:
            raise ValidationError400("INVALID_FIELD")
        clean["config"] = _sanitize_config(raw_data)

    elif event_type == "SESSION_END":
        pass

    elif event_type == "RULES_UPDATE":
        clean["rules"] = _sanitize_ruleset(raw_data, "rules")

    elif event_type == "ANALYST_VERDICT":
        clean["ref_seq"] = _req_int(raw_data, "ref_seq", min_val=1)
        clean["verdict"] = _req_enum(raw_data, "verdict", VERDICT_VALUES)

    elif event_type == "LOGIN":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["device_id"] = _req_str(raw_data, "device_id")
        clean["geo"] = _req_str(raw_data, "geo")
        clean["success"] = _req_bool(raw_data, "success")

    elif event_type == "SIM_SWAP":
        clean["customer"] = _sanitize_customer(raw_data)

    elif event_type == "DEVICE_CHANGE":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["old_device_id"] = _req_str(raw_data, "old_device_id")
        clean["new_device_id"] = _req_str(raw_data, "new_device_id")

    elif event_type == "PASSWORD_RESET":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["device_id"] = _req_str(raw_data, "device_id")
        clean["method"] = _req_str(raw_data, "method")

    elif event_type == "BENEFICIARY_ADD":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["beneficiary"] = _sanitize_beneficiary(raw_data)

    elif event_type == "SALARY_CREDIT":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["source"] = _req_str(raw_data, "source")

    elif event_type == "REMITTANCE_IN":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["source_country"] = _req_str(raw_data, "source_country")

    elif event_type == "TRANSFER":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["rail"] = _req_enum(raw_data, "rail", RAIL_VALUES)
        clean["device_id"] = _req_str(raw_data, "device_id")
        clean["geo"] = _req_str(raw_data, "geo")
        clean["counterparty"] = _sanitize_counterparty(raw_data)
        clean["memo"] = _opt_memo(raw_data)

    elif event_type == "MFS_CASHOUT":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["agent_id"] = _req_str(raw_data, "agent_id")
        clean["geo"] = _req_str(raw_data, "geo")
        clean["memo"] = _opt_memo(raw_data)

    elif event_type == "CARD_TXN":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["card_id"] = _req_str(raw_data, "card_id")
        clean["merchant"] = _sanitize_merchant(raw_data)
        clean["entry_mode"] = _req_enum(raw_data, "entry_mode", ENTRY_MODE_VALUES)

    elif event_type == "BILL_PAY":
        clean["customer"] = _sanitize_customer(raw_data)
        clean["account_id"] = _req_str(raw_data, "account_id")
        clean["amount"] = _req_int(raw_data, "amount", min_val=1)
        clean["biller_category"] = _req_str(raw_data, "biller_category")

    return clean
