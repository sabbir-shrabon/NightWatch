"""High-precision, zero-false-positive deterministic parser for Night Watch Rule Language §1.7.

Compiles unambiguous spoken-English rules in sub-millisecond time with zero external API calls.
Returns None on ANY ambiguous, nested-uncertain, or unrecognized wording so the caller can
seamlessly fall back to the LLM waterfall compiler.
"""

from __future__ import annotations

import re
from typing import Any

from app.evaluator import RuleOutcome

# ---------------------------------------------------------------------------
# 1. Exact Outcome & Stop Extractors (Rule Language §1.7 & §2)
# ---------------------------------------------------------------------------

_REASON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bas\s+(?:an?\s+)?account\s+takeover\b", re.I), "ACCOUNT_TAKEOVER"),
    (re.compile(r"\bas\s+(?:a\s+)?mule\s+activity\b", re.I), "MULE_ACTIVITY"),
    (re.compile(r"\bas\s+(?:a\s+)?social\s+engineering\s+scam\b", re.I), "SOCIAL_ENGINEERING_SCAM"),
    (re.compile(r"\bas\s+(?:a\s+)?card\s+testing\b", re.I), "CARD_TESTING"),
    (re.compile(r"\bas\s+(?:a\s+)?dormant\s+reactivation\b", re.I), "DORMANT_REACTIVATION"),
    (re.compile(r"\bwith\s+no\s+fraud\s+reason\b", re.I), "NONE"),
]

_DECISION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdecline\s+it\b", re.I), "DECLINE"),
    (re.compile(r"\bhold\s+it(?:\s+for\s+the\s+analysts)?\b", re.I), "HOLD"),
    (re.compile(r"\bapprove\s+it\b", re.I), "APPROVE"),
]

_STOP_TRUE_RE = re.compile(
    r"(?:(?:,\s*)?(?:and\s+)?|(?:once\s+(?:that|it)\s+matches,\s*))?"
    r"(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\.?\s*$",
    re.I,
)
_STOP_FALSE_RE = re.compile(
    r"(?:(?:,\s*)?(?:and\s+)?|(?:once\s+(?:that|it)\s+matches,\s*))?"
    r"(?:keep|continue)\s+checking\s+the\s+rest(?:\s+of\s+the\s+rules)?\.?\s*$",
    re.I,
)
_FREEZE_RE = re.compile(r"\bfreeze\s+the\s+account\b", re.I)

# Exact published enum mappings (Rule Language §1.7 & §2)
_SEGMENT_MAP: dict[str, str] = {
    "student": "STUDENT",
    "students": "STUDENT",
    "student customer": "STUDENT",
    "student customers": "STUDENT",
    "salaried": "SALARIED",
    "salaried customer": "SALARIED",
    "salaried customers": "SALARIED",
    "business": "BUSINESS",
    "business customer": "BUSINESS",
    "business customers": "BUSINESS",
    "elderly": "ELDERLY",
    "elderly customer": "ELDERLY",
    "elderly customers": "ELDERLY",
    "expat family": "EXPAT_FAMILY",
    "expat_family": "EXPAT_FAMILY",
    "expat family customer": "EXPAT_FAMILY",
    "expat family customers": "EXPAT_FAMILY",
    "general": "GENERAL",
    "general customer": "GENERAL",
    "general customers": "GENERAL",
}

_AGE_BAND_MAP: dict[str, str] = {
    "18-25": "18-25",
    "aged 18-25": "18-25",
    "26-35": "26-35",
    "aged 26-35": "26-35",
    "36-45": "36-45",
    "aged 36-45": "36-45",
    "46-59": "46-59",
    "aged 46-59": "46-59",
    "60+": "60+",
    "aged 60 or more": "60+",
    "60 or more": "60+",
}

_RAIL_MAP: dict[str, str] = {
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
}

_ENTRY_MODE_MAP: dict[str, str] = {
    "online": "ONLINE",
    "pos": "POS",
    "point of sale": "POS",
}

_EVENT_TYPE_MAP: dict[str, str] = {
    "login": "LOGIN",
    "device change": "DEVICE_CHANGE",
    "sim swap": "SIM_SWAP",
    "password reset": "PASSWORD_RESET",
    "beneficiary add": "BENEFICIARY_ADD",
    "transfer": "TRANSFER",
    "mfs cash-out": "MFS_CASHOUT",
    "mfs cashout": "MFS_CASHOUT",
    "card payment": "CARD_TXN",
    "bill payment": "BILL_PAY",
    "salary credit": "SALARY_CREDIT",
    "incoming remittance": "REMITTANCE_IN",
    "analyst verdict": "ANALYST_VERDICT",
}

# ---------------------------------------------------------------------------
# 2. Quoted-String & Parenthetical Masking Helpers
# ---------------------------------------------------------------------------


def _mask_spans(text: str) -> tuple[str, list[str]]:
    """Replace double-quoted strings with placeholders __Q0__, __Q1__, ... preserving exact content."""
    quotes: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        idx = len(quotes)
        quotes.append(match.group(1))
        return f"__Q{idx}__"

    masked = re.sub(r'"([^"]*)"', _repl, text)
    return masked, quotes


def _unmask_quotes(text: str, quotes: list[str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return f'"{quotes[idx]}"'

    return re.sub(r"__Q(\d+)__", _repl, text)


def _split_top_level(text: str, sep_pattern: re.Pattern[str]) -> list[str]:
    """Split text by sep_pattern ONLY outside parentheses."""
    parts: list[str] = []
    depth = 0
    last = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            m = sep_pattern.match(text, i)
            if m is not None:
                parts.append(text[last:i].strip())
                last = m.end()
                i = last
                continue
        i += 1
    parts.append(text[last:].strip())
    return [p for p in parts if p]


def _has_top_level_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and pattern.match(text, i) is not None:
            return True
        i += 1
    return False


# ---------------------------------------------------------------------------
# 3. Outcome + Condition Splitter
# ---------------------------------------------------------------------------


def _parse_outcome_fragment(outcome_str: str) -> RuleOutcome | None:
    """Parse decision, reason, freeze strictly; ensure no unaccounted extra clauses remain."""
    s = outcome_str.strip().rstrip(".,;").strip()
    if not s:
        return None

    decision: str | None = None
    for pat, val in _DECISION_PATTERNS:
        if pat.search(s):
            if decision is not None:
                return None  # ambiguous multiple decisions
            decision = val
            s = pat.sub(" ", s, count=1)

    if decision is None:
        return None

    reason: str | None = None
    for pat, val in _REASON_PATTERNS:
        if pat.search(s):
            if reason is not None:
                return None  # ambiguous multiple reasons
            reason = val
            s = pat.sub(" ", s, count=1)

    if reason is None:
        return None

    freeze = False
    if _FREEZE_RE.search(s):
        if decision != "DECLINE":
            return None
        freeze = True
        s = _FREEZE_RE.sub(" ", s, count=1)

    # Residual must be ONLY connectors/punctuation ("then", "and", ",")
    residual = re.sub(r"\b(?:then|and)\b", " ", s, flags=re.I)
    residual = re.sub(r"[\s,;:.]+", "", residual)
    if residual:
        return None

    return RuleOutcome(decision=decision, reason=reason, freeze=freeze)


def _split_rule_parts(masked_text: str) -> tuple[str, RuleOutcome, bool] | None:
    """Extract (condition_text, RuleOutcome, stop_flag) from a masked §1.7 rule sentence."""
    text = masked_text.strip()
    if not text:
        return None

    # 1. Extract mandatory stop flag from the end
    stop: bool | None = None
    m_true = _STOP_TRUE_RE.search(text)
    m_false = _STOP_FALSE_RE.search(text)
    if m_true and not m_false:
        stop = True
        body = text[: m_true.start()].strip().rstrip(".,;").strip()
    elif m_false and not m_true:
        stop = False
        body = text[: m_false.start()].strip().rstrip(".,;").strip()
    else:
        return None

    # 2. Try Condition-first: "If <cond>, [then] <outcome>"
    if re.match(r"^if\s+", body, re.I):
        rest = re.sub(r"^if\s+", "", body, count=1, flags=re.I)
        # Find the outcome anchor at top-level comma boundary: ", then approve/hold/decline it" or ", approve/hold/decline it"
        m_out = re.search(
            r",\s+(?:then\s+)?(?=(?:approve|hold|decline)\s+it\b)",
            rest,
            re.I,
        )
        if m_out is not None:
            cond_part = rest[: m_out.start()].strip()
            out_part = rest[m_out.end() :].strip()
            # Guard against multiple outcome keywords inside cond_part
            if re.search(r"\b(?:approve|hold|decline)\s+it\b", cond_part, re.I):
                return None
            outcome = _parse_outcome_fragment(out_part)
            if outcome is not None and cond_part:
                return (cond_part, outcome, stop)

    # 3. Try Outcome-first: "<outcome> (when|if) <cond>"
    m_of = re.match(
        r"^((?:approve|hold|decline)\s+it\b.+?)\s+(?:when|if)\s+(.+)$",
        body,
        re.I,
    )
    if m_of is not None:
        out_part = m_of.group(1).strip()
        cond_part = m_of.group(2).strip()
        outcome = _parse_outcome_fragment(out_part)
        if outcome is not None and cond_part:
            return (cond_part, outcome, stop)

    return None


# ---------------------------------------------------------------------------
# 4. Scalar & List Value Parsers (Exact §1.7 Type Preservation)
# ---------------------------------------------------------------------------


def _parse_scalar_value(
    raw: str,
    quotes: list[str],
    *,
    fact_name: str | None = None,
) -> tuple[bool, Any]:
    """Parse a single scalar value preserving explicit type traps. Returns (ok, value)."""
    s = raw.strip().rstrip(".").strip()
    if not s:
        return (False, None)

    # Explicit type traps: "the number 1", 'the string "7000"', "the boolean true"
    m_num = re.fullmatch(r"the\s+number\s+(-?\d+)", s, re.I)
    if m_num:
        return (True, int(m_num.group(1)))

    m_str = re.fullmatch(r"the\s+string\s+__Q(\d+)__", s, re.I)
    if m_str:
        return (True, quotes[int(m_str.group(1))])

    m_bool = re.fullmatch(r"the\s+boolean\s+(true|false)", s, re.I)
    if m_bool:
        return (True, m_bool.group(1).lower() == "true")

    # Quoted string literal
    m_q = re.fullmatch(r"__Q(\d+)__", s)
    if m_q:
        return (True, quotes[int(m_q.group(1))])

    # Plain integer (optionally followed by "Taka" or "minutes" or "%")
    m_int = re.fullmatch(r"(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?", s, re.I)
    if m_int:
        return (True, int(m_int.group(1)))

    # Plain boolean
    low = s.lower()
    if low == "true":
        return (True, True)
    if low == "false":
        return (True, False)
    if low == "null":
        return (True, None)

    # Published enum values (ONLY when matching the exact fact's enum table)
    if fact_name == "event.rail" and low in _RAIL_MAP:
        return (True, _RAIL_MAP[low])
    if fact_name == "event.customer.segment" and low in _SEGMENT_MAP:
        return (True, _SEGMENT_MAP[low])
    if fact_name == "event.customer.age_band" and low in _AGE_BAND_MAP:
        return (True, _AGE_BAND_MAP[low])
    if fact_name == "event.entry_mode" and low in _ENTRY_MODE_MAP:
        return (True, _ENTRY_MODE_MAP[low])
    if fact_name == "event.type" and low in _EVENT_TYPE_MAP:
        return (True, _EVENT_TYPE_MAP[low])
    if fact_name == "event.verdict" and low in ("fraud", "legit"):
        return (True, low.upper())

    return (False, None)


def _parse_value_list(
    raw: str,
    quotes: list[str],
    *,
    fact_name: str | None = None,
    strings_only: bool = False,
) -> list[Any] | None:
    """Parse a comma/or/and-separated list of scalar values, or an empty list phrase."""
    s = raw.strip().rstrip(".").strip()
    if re.fullmatch(
        r"(?:an\s+)?empty\s+list\s+of\s+values(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?",
        s,
        re.I,
    ):
        return []

    # Split items on commas (with optional trailing "or"/"and")
    raw_items = [p.strip() for p in re.split(r",\s*(?:(?:or|and)\s+)?", s) if p.strip()]
    if not raw_items:
        return None

    # Handle "A or B" without comma if single chunk
    if len(raw_items) == 1 and re.search(r"\s+(?:or|and)\s+", raw_items[0], re.I):
        # Only split if every sub-part parses as a clean scalar (avoids splitting quoted phrases since quotes are masked)
        cand = [p.strip() for p in re.split(r"\s+(?:or|and)\s+", raw_items[0], flags=re.I) if p.strip()]
        if len(cand) >= 2:
            raw_items = cand

    out: list[Any] = []
    for item in raw_items:
        ok, val = _parse_scalar_value(item, quotes, fact_name=fact_name)
        if not ok:
            return None
        if strings_only and not isinstance(val, str):
            return None
        out.append(val)
    return out


# ---------------------------------------------------------------------------
# 5. Exact Subject -> Keyword Mapping (36 event.*, 8 built-in, 49 features)
# ---------------------------------------------------------------------------

# Exact lookup tables for windowed features by (family, window_minutes)
_FAILED_LOGINS_CUSTOMER: dict[int, str] = {
    20: "f.failed_logins_20m",
    25: "f.failed_25m",
    30: "f.failed_logins_30m",
    45: "f.failed_logins_45m",
    60: "f.failed_logins_60m",
}

_OUT_COUNT_ACCOUNT: dict[int, str] = {
    10: "f.out_count_10m",
    15: "f.out_count_15m",
    20: "f.out_count_20m",
    25: "f.out_count_25m",
    30: "f.out_count_30m",
    60: "f.out_cnt_60m",
}

_OUT_SUM_ACCOUNT_EXCL: dict[int, str] = {
    15: "f.out_sum_15m",
    30: "f.out_sum_30m",
    60: "f.out_sum_60m",
    90: "f.out_sum_90m",
}

_OUT_SUM_ACCOUNT_INC: dict[int, str] = {
    30: "f.out_sum_30m_inc",
}

_CARD_COUNT: dict[int, str] = {
    5: "f.card_cnt_5m",
    10: "f.card_count_10m",
    15: "f.card_txn_15m",
    30: "f.card_30m",
}

_CP_SENDERS_INC: dict[int, str] = {
    15: "f.senders_15m",
    30: "f.cp_senders_30m",
    60: "f.senders_to_cp_60m",
}

_CP_SENDERS_EXCL: dict[int, str] = {
    60: "f.payers_60m",
}

# Exact direct noun-phrase -> event.* or built-in fact keyword
_SIMPLE_SUBJECT_MAP: dict[str, str] = {
    # Event fields
    "the event type": "event.type",
    "event type": "event.type",
    "the amount": "event.amount",
    "amount": "event.amount",
    "the transaction amount": "event.amount",
    "the payment amount": "event.amount",
    "the transfer amount": "event.amount",
    "the account": "event.account_id",
    "the account id": "event.account_id",
    "the customer's account": "event.account_id",
    "the customer's segment": "event.customer.segment",
    "customer segment": "event.customer.segment",
    "the customer segment": "event.customer.segment",
    "the customer's age band": "event.customer.age_band",
    "customer age band": "event.customer.age_band",
    "the customer's account age in days": "event.customer.account_age_days",
    "the customer's account age": "event.customer.account_age_days",
    "account age in days": "event.customer.account_age_days",
    "days since the account was opened": "event.customer.account_age_days",
    "the number of days since the account was opened": "event.customer.account_age_days",
    "days since the customer was last active before tonight": "event.customer.last_active_days",
    "the number of days since the customer was last active before tonight": "event.customer.last_active_days",
    "days since the customer's last activity before tonight": "event.customer.last_active_days",
    "the customer's average monthly outgoing amount": "event.customer.avg_monthly_out",
    "the customer's home city": "event.customer.home_geo",
    "the customer's usual city or district": "event.customer.home_geo",
    "the geo": "event.geo",
    "the location": "event.geo",
    "the city or district where the event was made": "event.geo",
    "the device": "event.device_id",
    "the device used": "event.device_id",
    "the device id": "event.device_id",
    "the rail": "event.rail",
    "the transfer rail": "event.rail",
    "the memo": "event.memo",
    "memo": "event.memo",
    "the payee's account": "event.counterparty.account_id",
    "the payee account": "event.counterparty.account_id",
    "the payee's bank": "event.counterparty.bank",
    "the payee bank": "event.counterparty.bank",
    "the payee's name": "event.counterparty.name",
    "the payee name": "event.counterparty.name",
    "the date the customer first paid this payee": "event.counterparty.first_seen",
    "the date this customer first paid this payee": "event.counterparty.first_seen",
    "the mfs agent": "event.agent_id",
    "the agent": "event.agent_id",
    "the agent id": "event.agent_id",
    "the card": "event.card_id",
    "the card id": "event.card_id",
    "the merchant": "event.merchant.id",
    "the merchant id": "event.merchant.id",
    "the merchant category": "event.merchant.category",
    "the merchant's category": "event.merchant.category",
    "the merchant country": "event.merchant.country",
    "the merchant's country": "event.merchant.country",
    "the entry mode": "event.entry_mode",
    "how the card was used": "event.entry_mode",
    "the biller category": "event.biller_category",
    "the bill category": "event.biller_category",
    "the salary source": "event.source",
    "the remittance source country": "event.source_country",
    "the reset method": "event.method",
    # Built-in facts
    "the available balance": "account.balance",
    "the account's available balance": "account.balance",
    "the available balance before this event": "account.balance",
    "the hour in dhaka": "txn.hour",
    "the dhaka hour": "txn.hour",
    "the hour of the transaction in dhaka": "txn.hour",
    "whether the geo matches the customer's home geo": "txn.geo_is_home",
    "whether the event's location is the customer's home location": "txn.geo_is_home",
    "the amount as a percentage of the customer's average monthly outgoing": "txn.amount_pct_of_monthly_avg",
    "whether the payee is new": "counterparty.is_new",
    "whether this is a transfer to a new payee": "counterparty.is_new",
    "days since the customer first paid this payee": "counterparty.first_seen_days",
    "how many days ago the customer first paid this payee": "counterparty.first_seen_days",
    "whether the payee is a confirmed fraudster": "counterparty.confirmed_fraud",
    "whether the bank's analysts have confirmed this payee as a fraudster": "counterparty.confirmed_fraud",
    "minutes since this customer last added this payee as a beneficiary": "counterparty.mins_since_beneficiary_add",
    # Non-windowed features
    "the customer's latest password reset method": "f.last_reset_method",
    "the latest password reset method": "f.last_reset_method",
    "the memo of the latest earlier transfer from this account": "f.last_memo",
    "the memo of the latest earlier transfer or mfs cash-out from this account": "f.last_out_memo",
    "the new device from the customer's latest device change": "f.new_device",
}


def _resolve_inclusion(text: str) -> bool | None:
    """Detect explicit [INC] vs [EXCL] markers. Returns True (INC), False (EXCL), or None."""
    low = text.lower()
    has_excl = bool(
        re.search(
            r"\b(?:not\s+counting\s+this|excluding\s+this|current\s+event\s+does\s+not\s+count)\b",
            low,
        )
    )
    has_inc = bool(
        re.search(
            r"\b(?:including\s+this|(?<!not\s)counting\s+this|current\s+event\s+also\s+counts)\b",
            low,
        )
    )
    if has_inc and has_excl:
        return None
    if has_inc:
        return True
    if has_excl:
        return False
    return None


def _resolve_subject(subject: str) -> str | None:
    """Resolve a spoken-English fact/feature noun phrase to an exact keyword, or None."""
    s = re.sub(r"\s+", " ", subject.strip().lower())
    if s in _SIMPLE_SUBJECT_MAP:
        return _SIMPLE_SUBJECT_MAP[s]

    # 1. Distinct accounts sending transfers to same payee in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+different\s+accounts\s+that\s+"
        r"(?:sent\s+(?:an?\s+)?(?:earlier\s+)?transfers?|transferred)\s+to\s+this\s+payee\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|transfer)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        inc = _resolve_inclusion(s)
        if inc is True:
            return _CP_SENDERS_INC.get(w, f"unknown.cp_senders_{w}m_inc")
        if inc is False:
            return _CP_SENDERS_EXCL.get(w, f"unknown.cp_senders_{w}m_excl")
        # No explicit inclusion phrase on an [INC]/[EXCL] lookalike family -> defer to LLM
        return None

    # 2. Sum of outgoing payments (4 kinds) from same account in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?(?:total\s+amount|sum(?:\s+of\s+(?:the\s+)?amounts?)?)\s+of\s+"
        r"(?:earlier\s+)?outgoing\s+payments\s*"
        r"\(\s*(?:transfers?,\s*mfs\s+cash-?outs?,\s*card\s+payments?\s+or\s+bill\s+payments?)\s*\)\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+account\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        inc = _resolve_inclusion(s)
        if inc is True:
            return _OUT_SUM_ACCOUNT_INC.get(w, f"unknown.out_sum_{w}m_inc")
        if inc is False:
            return _OUT_SUM_ACCOUNT_EXCL.get(w, f"unknown.out_sum_{w}m")
        # On 30m, both f.out_sum_30m [EXCL] and f.out_sum_30m_inc [INC] exist -> defer if unstated
        if w == 30:
            return None
        return _OUT_SUM_ACCOUNT_EXCL.get(w, f"unknown.out_sum_{w}m")

    # 3. Count of outgoing payments (4 kinds) from same account in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?outgoing\s+payments\s*"
        r"\(\s*(?:transfers?,\s*mfs\s+cash-?outs?,\s*card\s+payments?\s+or\s+bill\s+payments?)\s*\)\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+account\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        inc = _resolve_inclusion(s)
        if inc is True:
            return f"unknown.out_count_{w}m_inc"
        return _OUT_COUNT_ACCOUNT.get(w, f"unknown.out_count_{w}m")

    # 4. Largest amount among card payments of same card in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?largest\s+amount\s+among\s+(?:the\s+)?(?:earlier\s+)?card\s+payments\s+"
        r"of\s+(?:this|the\s+same)\s+card\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        inc = _resolve_inclusion(s)
        if w == 120:
            if inc is True:
                return "f.card_max_120m"
            if inc is False:
                return "unknown.card_max_120m_excl"
            return None
        if w == 30:
            if inc is False or ("earlier" in s and inc is None):
                return "f.card_max_30m"
            if inc is True:
                return "unknown.card_max_30m_inc"
            return None
        return f"unknown.card_max_{w}m"

    # 5. Count of earlier card payments of same card in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?card\s+payments\s+"
        r"of\s+(?:this|the\s+same)\s+card\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        if _resolve_inclusion(s) is True:
            return f"unknown.card_count_{w}m_inc"
        return _CARD_COUNT.get(w, f"unknown.card_count_{w}m")

    # 6. Count of earlier bill payments of same account in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?bill\s+payments\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+account\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        if w == 20 and _resolve_inclusion(s) is not True:
            return "f.bills_20m"
        return f"unknown.bills_{w}m"

    # 7. Count of failed logins of same customer in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?failed\s+logins\s+"
        r"(?:by|of)\s+(?:this|the\s+same)\s+customer\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        if _resolve_inclusion(s) is True:
            return f"unknown.failed_logins_{w}m_inc"
        return _FAILED_LOGINS_CUSTOMER.get(w, f"unknown.failed_logins_{w}m")

    # 8. Count of failed logins of same device in W minutes
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?failed\s+logins\s+"
        r"(?:on|from|of)\s+(?:this|the\s+same)\s+device\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        if w == 30 and _resolve_inclusion(s) is not True:
            return "f.dev_fail_30m"
        return f"unknown.dev_fail_{w}m"

    # 9. Count of earlier MFS cash-outs of same account vs same customer
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+(?:earlier\s+)?mfs\s+cash-?outs\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+(account|customer)\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        who, w = m.group(1), int(m.group(2))
        if _resolve_inclusion(s) is True:
            return f"unknown.cashouts_{who}_{w}m_inc"
        if who == "account" and w == 10:
            return "f.cashouts_10m"
        if who == "customer" and w == 60:
            return "f.cash_count_60m"
        return f"unknown.cashouts_{who}_{w}m"

    # 10. Largest amount among earlier MFS cash-outs / transfers of same account
    m = re.fullmatch(
        r"(?:the\s+)?largest\s+amount\s+among\s+(?:the\s+)?(?:earlier\s+)?(mfs\s+cash-?outs|transfers)\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+account\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        kind, w = m.group(1), int(m.group(2))
        if _resolve_inclusion(s) is True:
            return f"unknown.max_{w}m_inc"
        if "cash" in kind and w == 45:
            return "f.cash_max_45m"
        if kind == "transfers" and w == 60:
            return "f.tr_max_60m"
        return f"unknown.max_{w}m"

    # 11. Distinct MFS agents of same account in W minutes (f.agents_90m [INC])
    m = re.fullmatch(
        r"(?:the\s+)?number\s+of\s+different\s+(?:mfs\s+)?agents\s+"
        r"(?:among|in)\s+(?:the\s+)?(?:earlier\s+)?mfs\s+cash-?outs\s+"
        r"(?:from|of)\s+(?:this|the\s+same)\s+account\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)(?:\s*\([^)]*\))?",
        s,
    )
    if m:
        w = int(m.group(1))
        inc = _resolve_inclusion(s)
        if w == 90:
            if inc is True:
                return "f.agents_90m"
            if inc is False:
                return "unknown.agents_90m_excl"
            return None
        return f"unknown.agents_{w}m"

    return None


# ---------------------------------------------------------------------------
# 6. Atomic Leaf Clause Parser
# ---------------------------------------------------------------------------


def _parse_numeric_bound(phrase: str) -> tuple[str, int] | None:
    """Parse exact §1.7 numeric boundary phrase into (op, strict_int)."""
    s = re.sub(r"\s+", " ", phrase.strip().rstrip(".")).strip()
    # gte: "X or more", "at least X"
    m = re.fullmatch(
        r"(?:is\s+)?(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?\s+or\s+more(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("gte", int(m.group(1)))
    m = re.fullmatch(
        r"(?:is\s+)?at\s+least\s+(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("gte", int(m.group(1)))

    # lte: "X or less", "no more than X", "at most X"
    m = re.fullmatch(
        r"(?:is\s+)?(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?\s+or\s+less(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("lte", int(m.group(1)))
    m = re.fullmatch(
        r"(?:is\s+)?(?:no\s+more\s+than|at\s+most)\s+(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("lte", int(m.group(1)))

    # gt: "more than X"
    m = re.fullmatch(
        r"(?:is\s+)?more\s+than\s+(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("gt", int(m.group(1)))

    # lt: "less than X"
    m = re.fullmatch(
        r"(?:is\s+)?(?:less|fewer)\s+than\s+(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?",
        s,
        re.I,
    )
    if m:
        return ("lt", int(m.group(1)))

    return None


def _parse_atomic_clause(clause: str, quotes: list[str]) -> dict[str, Any] | None:
    """Parse one atomic condition leaf (no top-level all/any). Returns None if uncertain."""
    s = re.sub(r"\s+", " ", clause.strip().rstrip(".,;")).strip()
    if not s:
        return None

    # Empty condition lists (§1.7)
    if re.fullmatch(
        r"all\s+of\s+an\s+empty\s+list\s+of\s+conditions\s+are\s+met(?:\s*,\s*which\s+is\s+always\s+true)?",
        s,
        re.I,
    ):
        return {"all": []}
    if re.fullmatch(
        r"any\s+(?:one\s+)?of\s+an\s+empty\s+list\s+of\s+conditions\s+(?:is|are)\s+met(?:\s*,\s*which\s+is\s+never\s+true)?",
        s,
        re.I,
    ):
        return {"any": []}

    # --- Idiomatic §1.7 Shorthands ---

    # 1. SIM swap recency: "(the customer's|their) (latest )?SIM( card)? was swapped <bound>"
    m = re.fullmatch(
        r"(?:the\s+customer'?s|their)\s+(?:latest\s+)?sim(?:\s+card)?\s+(?:was\s+swapped|swap\s+was)\s+(.+)",
        s,
        re.I,
    )
    if m:
        bound_str = re.sub(r"\bago\b", "", m.group(1), flags=re.I)
        bound = _parse_numeric_bound(bound_str)
        if bound is not None:
            return {"fact": "f.mins_since_sim_swap", "op": bound[0], "value": bound[1]}

    # 2. Device change recency
    m = re.fullmatch(
        r"(?:the\s+customer'?s|their)\s+(?:latest\s+)?device\s+change\s+was\s+(.+)",
        s,
        re.I,
    )
    if m:
        bound_str = re.sub(r"\bago\b", "", m.group(1), flags=re.I)
        bound = _parse_numeric_bound(bound_str)
        if bound is not None:
            return {"fact": "f.mins_since_device_change", "op": bound[0], "value": bound[1]}

    # 3. Password reset recency
    m = re.fullmatch(
        r"(?:the\s+customer'?s|their)\s+(?:latest\s+)?password\s+(?:was\s+reset|reset\s+was)\s+(.+)",
        s,
        re.I,
    )
    if m:
        bound_str = re.sub(r"\bago\b", "", m.group(1), flags=re.I)
        bound = _parse_numeric_bound(bound_str)
        if bound is not None:
            return {"fact": "f.mins_since_reset", "op": bound[0], "value": bound[1]}

    # 4. Transfer to a payee never paid before -> counterparty.is_new == true
    if re.fullmatch(
        r"(?:it(?:'s|\s+is)\s+a\s+transfer\s+to\s+a\s+payee\s+(?:they|this\s+customer|the\s+customer)\s+ha(?:ve|s)\s+never\s+paid\s+before)",
        s,
        re.I,
    ):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    # 5. Customer failed to log in <bound> times in the <W> minutes before this event
    m = re.fullmatch(
        r"(?:the\s+customer|they)\s+ha(?:s|ve)\s+failed\s+to\s+log\s+in\s+(.+?)\s+in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)",
        s,
        re.I,
    )
    if m:
        bound = _parse_numeric_bound(m.group(1))
        w = int(m.group(2))
        if bound is not None:
            fact_kw = _FAILED_LOGINS_CUSTOMER.get(w, f"unknown.failed_logins_{w}m")
            return {"fact": fact_kw, "op": bound[0], "value": bound[1]}

    # 6. Account already sent/made <bound> outgoing payments (4 kinds) in the <W> minutes before this one
    m = re.fullmatch(
        r"(?:the|this)\s+account\s+(?:has\s+)?already\s+(?:sent|made)\s+(.+?)\s+outgoing\s+payments?\s*"
        r"\(\s*(?:a\s+)?transfers?,\s*mfs\s+cash-?outs?,\s*card\s+payments?\s+or\s+bill\s+payments?\s*\)\s+"
        r"in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:event|one)",
        s,
        re.I,
    )
    if m:
        bound = _parse_numeric_bound(m.group(1))
        w = int(m.group(2))
        if bound is not None:
            fact_kw = _OUT_COUNT_ACCOUNT.get(w, f"unknown.out_count_{w}m")
            return {"fact": fact_kw, "op": bound[0], "value": bound[1]}

    # 7. "it is a <event_type>" / "the event is a <event_type>"
    m = re.fullmatch(r"(?:it(?:'s|\s+is)|the\s+event\s+is)\s+an?\s+(.+)", s, re.I)
    if m:
        et = _EVENT_TYPE_MAP.get(m.group(1).strip().lower())
        if et is not None:
            return {"fact": "event.type", "op": "eq", "value": et}

    # 8. "sent by <RAIL>"
    m = re.fullmatch(r"(?:it\s+is\s+)?sent\s+(?:by|over|via)\s+(\w+)", s, re.I)
    if m:
        rail = _RAIL_MAP.get(m.group(1).strip().lower())
        if rail is not None:
            return {"fact": "event.rail", "op": "eq", "value": rail}

    # 9. Confirmed fraudster payee shorthand
    if re.fullmatch(
        r"(?:the\s+bank'?s\s+analysts\s+have\s+confirmed\s+this\s+payee\s+as\s+a\s+fraudster|"
        r"this\s+payee\s+is\s+a\s+confirmed\s+fraudster)",
        s,
        re.I,
    ):
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    # 10. Login succeeded / failed shorthand
    if re.fullmatch(r"(?:the\s+)?login\s+(?:succeeded|worked)", s, re.I):
        return {"fact": "event.success", "op": "eq", "value": True}
    if re.fullmatch(r"(?:the\s+)?login\s+failed", s, re.I):
        return {"fact": "event.success", "op": "eq", "value": False}

    # 11. "the customer is <segment>" / "the customer is aged 60 or more"
    m = re.fullmatch(r"(?:the\s+)?customer\s+is\s+(?:an?\s+)?(.+)", s, re.I)
    if m:
        tail = m.group(1).strip().lower()
        if tail in _SEGMENT_MAP:
            return {"fact": "event.customer.segment", "op": "eq", "value": _SEGMENT_MAP[tail]}
        if tail in _AGE_BAND_MAP:
            return {"fact": "event.customer.age_band", "op": "eq", "value": _AGE_BAND_MAP[tail]}

    # --- General <subject> <operator> <value> Forms ---

    # A. is_missing: "<subject> is missing or null"
    m = re.fullmatch(r"(.+?)\s+is\s+missing\s+or\s+null", s, re.I)
    if m:
        fact = _resolve_subject(m.group(1))
        if fact is not None:
            return {"fact": fact, "op": "is_missing", "value": None}

    # B. contains_any: "<subject> contains any of these, ignoring case: <list>"
    m = re.fullmatch(r"(.+?)\s+contains\s+any\s+of\s+these,\s*ignoring\s+case\s*:\s*(.+)", s, re.I)
    if m:
        fact = _resolve_subject(m.group(1))
        if fact is not None:
            vals = _parse_value_list(m.group(2), quotes, fact_name=fact, strings_only=True)
            if vals is not None:
                return {"fact": fact, "op": "contains_any", "value": vals}

    # C. in / not_in: "<subject> is (one|none) of [these:] <list>"
    m = re.fullmatch(r"(.+?)\s+is\s+(one|none)\s+of(?:\s+these\s*:|\s*:)?\s+(.+)", s, re.I)
    if m:
        fact = _resolve_subject(m.group(1))
        if fact is not None:
            op = "in" if m.group(2).lower() == "one" else "not_in"
            vals = _parse_value_list(m.group(3), quotes, fact_name=fact)
            if vals is not None:
                return {"fact": fact, "op": op, "value": vals}

    # D. neq: "<subject> (is not equal to|is something other than) <val>"
    m = re.fullmatch(r"(.+?)\s+(?:is\s+not\s+equal\s+to|is\s+something\s+other\s+than)\s+(.+)", s, re.I)
    if m:
        fact = _resolve_subject(m.group(1))
        if fact is not None:
            ok, val = _parse_scalar_value(m.group(2), quotes, fact_name=fact)
            if ok:
                return {"fact": fact, "op": "neq", "value": val}

    # E. eq: "<subject> (equals|is equal to) <val>"
    m = re.fullmatch(r"(.+?)\s+(?:equals|is\s+equal\s+to)\s+(.+)", s, re.I)
    if m:
        fact = _resolve_subject(m.group(1))
        if fact is not None:
            ok, val = _parse_scalar_value(m.group(2), quotes, fact_name=fact)
            if ok:
                return {"fact": fact, "op": "eq", "value": val}

    # F. Numeric boundary or exact equality with "is": "<subject> is <bound|val>"
    for pat in (r"(.+?)\s+is\s+(.+)", r"(.+)\s+is\s+(.+)"):
        m = re.fullmatch(pat, s, re.I)
        if m:
            fact = _resolve_subject(m.group(1))
            if fact is not None:
                rhs = m.group(2).strip()
                bound = _parse_numeric_bound(rhs)
                if bound is not None:
                    return {"fact": fact, "op": bound[0], "value": bound[1]}
                ok, val = _parse_scalar_value(rhs, quotes, fact_name=fact)
                if ok:
                    return {"fact": fact, "op": "eq", "value": val}

    return None


# ---------------------------------------------------------------------------
# 7. Recursive Condition Parser (Strict Grouping — Never Guesses Ambiguity)
# ---------------------------------------------------------------------------

_COMMA_OR_AND_SEP = re.compile(r",\s*(?:and\s+(?:on\s+top\s+of\s+(?:both|all)\s+of\s+those\s+)?)?|\s+and\s+", re.I)
_COMMA_OR_OR_SEP = re.compile(r",\s*(?:or\s+)?|\s+or\s+", re.I)
_TOP_AND_RE = re.compile(r"\band\b", re.I)
_TOP_OR_RE = re.compile(r"\bor\b", re.I)
_TOP_BOTH_RE = re.compile(r"\bboth\b", re.I)
_TOP_EITHER_RE = re.compile(r"\beither\b", re.I)


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        closes_at_end = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    closes_at_end = False
                    break
        if closes_at_end and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_colon_list(text: str, *, mode: str) -> list[str] | None:
    """Split a spoken colon-list like 'A, B, and C' or 'A, B, or C' at top level."""
    # Never split commas that are inside 'contains any of these, ignoring case: ...' or 'is one of ...'
    # Wait: if the list contains 'contains any of these' or a nested colon, bail out to LLM for safety!
    if ":" in text:
        return None
    if mode == "all":
        # Split on ", and " or ", " at top level, ensuring no bare "either"/"or" ambiguity
        parts = _split_top_level(text, re.compile(r",\s+and\s+|,\s+", re.I))
    else:
        parts = _split_top_level(text, re.compile(r",\s+or\s+|,\s+", re.I))
    return parts if len(parts) >= 2 else None


def _parse_condition(text: str, quotes: list[str], depth: int = 0) -> dict[str, Any] | None:
    """Recursively parse a condition expression. Returns None on ANY ambiguity."""
    if depth > 5:
        return None

    s = _strip_outer_parens(text.strip().rstrip(".,;").strip())
    if not s:
        return None

    # 1. Explicit "all of these:" / "N things come together:" / "all of the following:"
    m_all_colon = re.match(
        r"^(?:all\s+of\s+(?:these|the\s+following)(?:\s+hold)?|"
        r"(?:two|three|four|five|\d+)\s+things\s+come\s+together|"
        r"(?:two|three|four|five|\d+)\s+things)\s*:\s*(.+)$",
        s,
        re.I,
    )
    if m_all_colon:
        items = _split_top_level_colon_list(m_all_colon.group(1).strip(), mode="all")
        if items is None:
            return None
        children = [_parse_condition(it, quotes, depth + 1) for it in items]
        if any(c is None for c in children):
            return None
        return {"all": children}

    # 2. Explicit "any (one )?of these( holds)?:" / "any of the following:"
    m_any_colon = re.match(
        r"^(?:any\s+(?:one\s+)?of\s+(?:these|the\s+following)(?:\s+holds?)?)\s*:\s*(.+)$",
        s,
        re.I,
    )
    if m_any_colon:
        items = _split_top_level_colon_list(m_any_colon.group(1).strip(), mode="any")
        if items is None:
            return None
        children = [_parse_condition(it, quotes, depth + 1) for it in items]
        if any(c is None for c in children):
            return None
        return {"any": children}

    # 3. Explicit "both <A> and <B>" (only when unambiguous single split without trailing ungrouped OR)
    m_both = re.match(r"^both\s+(.+)$", s, re.I)
    if m_both:
        rest = m_both.group(1).strip()
        parts = _split_top_level(rest, re.compile(r"(?:,\s*|\s+)and\s+", re.I))
        if len(parts) == 2:
            right_str = parts[1].strip()
            has_ungrouped_or = (
                not re.match(r"^(?:either|any\s+(?:one\s+)?of)\b", right_str, re.I)
                and _has_top_level_pattern(
                    right_str,
                    re.compile(r"\bor\b(?!\s+(?:more|less|null)\b)", re.I),
                )
            )
            if not has_ungrouped_or:
                left = _parse_condition(parts[0], quotes, depth + 1)
                right = _parse_condition(right_str, quotes, depth + 1)
                if left is not None and right is not None:
                    return {"all": [left, right]}
                return None
        else:
            return None

    # 4. Explicit "either <A> or <B>" (only when unambiguous single split without trailing ungrouped AND)
    m_either = re.match(r"^either\s+(.+)$", s, re.I)
    if m_either:
        rest = m_either.group(1).strip()
        parts = _split_top_level(
            rest,
            re.compile(r"(?:,\s*|\s+)or\s+(?!more\b|less\b|null\b)", re.I),
        )
        if len(parts) == 2:
            right_str = parts[1].strip()
            has_ungrouped_and = (
                not re.match(r"^(?:both|all\s+of)\b", right_str, re.I)
                and _has_top_level_pattern(right_str, _TOP_AND_RE)
            )
            if not has_ungrouped_and:
                left = _parse_condition(parts[0], quotes, depth + 1)
                right = _parse_condition(right_str, quotes, depth + 1)
                if left is not None and right is not None:
                    return {"any": [left, right]}
                return None
            # Note: if right_str has ", and <C>", fall through so Step 7 can split "(either A or B), and C"!
            if not re.search(r",\s+and\s+", right_str, re.I):
                return None
        else:
            return None

    # 5. Negation: "it is not the case that <inner>"
    m_not = re.match(r"^it\s+is\s+not\s+the\s+case\s+that\s+(.+)$", s, re.I)
    if m_not:
        inner_str = m_not.group(1).strip()
        # Safety: if inner_str has a bare top-level "and"/"or" without explicit grouping, bail out to LLM!
        if (
            not re.match(r"^(?:both|either|all\s+of|any\s+(?:one\s+)?of)\b", inner_str, re.I)
            and (
                _has_top_level_pattern(inner_str, re.compile(r"\band\b", re.I))
                or (
                    _has_top_level_pattern(inner_str, re.compile(r"\bor\b", re.I))
                    and not re.search(r"\b(?:or\s+more|or\s+less|missing\s+or\s+null)\b", inner_str, re.I)
                )
            )
        ):
            return None
        inner = _parse_condition(inner_str, quotes, depth + 1)
        if inner is not None:
            return {"not": inner}
        return None

    # 6. Try atomic clause directly first (handles "X or more", "X or less", "missing or null", "contains any of these: ...")
    atomic = _parse_atomic_clause(s, quotes)
    if atomic is not None:
        return atomic

    # 7. Flat top-level AND chain (e.g., Night 0 R-ATO-02 / R-ATO-03):
    # Split on ", and on top of both of those " or ", and " or " and "
    # ONLY if there is no explicit "both <A> and <B>" nested combinator
    s_no_on_top = re.sub(r"\bon\s+top\s+of\s+(?:both|all)\s+of\s+those\b", "", s, flags=re.I)
    if not _has_top_level_pattern(s_no_on_top, _TOP_BOTH_RE):
        and_parts = _split_top_level(
            s,
            re.compile(
                r",?\s+and\s+(?:on\s+top\s+of\s+(?:both|all)\s+of\s+those\s+)?",
                re.I,
            ),
        )
        if len(and_parts) >= 2:
            children = [_parse_condition(p, quotes, depth + 1) for p in and_parts]
            if all(c is not None for c in children):
                return {"all": children}

    # 8. Flat top-level OR chain (only when no top-level AND/both/either)
    if (
        not _has_top_level_pattern(s, _TOP_AND_RE)
        and not _has_top_level_pattern(s, _TOP_BOTH_RE)
        and not _has_top_level_pattern(s, _TOP_EITHER_RE)
    ):
        or_parts = _split_top_level(
            s,
            re.compile(r"(?:,\s*|\s+)or\s+(?!more\b|less\b|null\b)", re.I),
        )
        if len(or_parts) >= 2:
            children = [_parse_condition(p, quotes, depth + 1) for p in or_parts]
            if all(c is not None for c in children):
                return {"any": children}

    return None


# ---------------------------------------------------------------------------
# 8. Public Entrypoint
# ---------------------------------------------------------------------------


def try_parse_rule_deterministically(
    rule_text: str,
) -> tuple[dict[str, Any], RuleOutcome, bool] | None:
    """Attempt an exact, zero-ambiguity deterministic parse of a §1.7 English rule.

    Returns (when_dict, RuleOutcome, stop) on 100% certain match, or None to fall back to LLM.
    """
    if not isinstance(rule_text, str) or not rule_text.strip():
        return None

    masked, quotes = _mask_spans(rule_text)
    split = _split_rule_parts(masked)
    if split is None:
        return None

    cond_text, outcome, stop = split
    when_dict = _parse_condition(cond_text, quotes, depth=0)
    if when_dict is None:
        return None

    return (when_dict, outcome, stop)
