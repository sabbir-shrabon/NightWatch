"""Multi-model / dual-provider LLM rule compiler with strict AST validation, caching, and waterfall failover."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any, Literal, Protocol, Union

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, ValidationError

from app.evaluator import CompiledRule, CompiledRuleset, RuleOutcome
from app.models import is_strict_int
from app.rule_parser import try_parse_rule_deterministically
from app.session import CompilationError

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "v1.5"
MAX_CACHE_ENTRIES = 5000
MAX_AST_DEPTH = 5
MAX_AST_NODES = 128
MAX_LIST_LEN = 200
CHUNK_SIZE = 4
DEFAULT_GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
DEFAULT_FALLBACK_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_FALLBACK_MODEL = "mistral-small-latest"
DEFAULT_CONCURRENCY = 8
DEFAULT_COOLDOWN_SEC = 15.0
SLOW_COMPILE_WARN_SEC = 3.0

# Safe exact-equivalent aliases for irregular Keyword Table names that LLMs frequently
# misspell despite referring to the exact same metric, event types, key, window & inclusion.
# NEVER maps an unsupported window (e.g. failed_logins_15m) to a different window.
_EXACT_KEYWORD_ALIASES: dict[str, str] = {
    "f.out_count_60m": "f.out_cnt_60m",
    "f.failed_logins_25m": "f.failed_25m",
    "f.card_count_5m": "f.card_cnt_5m",
    "f.card_count_15m": "f.card_txn_15m",
    "f.card_count_30m": "f.card_30m",
    "f.cashout_count_10m": "f.cashouts_10m",
    "f.transfer_max_60m": "f.tr_max_60m",
    "f.mins_since_password_reset": "f.mins_since_reset",
    "f.mins_since_failed_login": "f.mins_since_fail",
    "f.mins_since_successful_login": "f.mins_since_login",
    "f.mins_since_outgoing": "f.mins_since_out",
    "f.new_device_id": "f.new_device",
    "counterparty.is_fraud": "counterparty.confirmed_fraud",
    "event.customer.avg_monthly_outgoing": "event.customer.avg_monthly_out",
}

# ---------------------------------------------------------------------------
# 1. Recursive Pydantic v2 AST Schema (extra="forbid", strict=True)
# ---------------------------------------------------------------------------

Operator = Literal[
    "eq",
    "neq",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "not_in",
    "contains_any",
    "is_missing",
]

Scalar = Union[StrictBool, StrictInt, StrictStr, None]


class FactCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    fact: StrictStr
    op: Operator
    value: Union[Scalar, list[Scalar]] = None


class AllCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    all: list[Condition]


class AnyCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    any: list[Condition]


class NotCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    not_: Condition = Field(alias="not")


Condition = Union[FactCondition, AllCondition, AnyCondition, NotCondition]


class RuleThen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["APPROVE", "HOLD", "DECLINE"]
    reason: Literal[
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    ]
    freeze: StrictBool = False


class CompiledRuleItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    idx: StrictInt
    when: Condition
    then: RuleThen
    stop: StrictBool


class BatchCompiledRuleset(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    compiled_rules: list[CompiledRuleItem]


AllCondition.model_rebuild()
AnyCondition.model_rebuild()
NotCondition.model_rebuild()
CompiledRuleItem.model_rebuild()
BatchCompiledRuleset.model_rebuild()


# ---------------------------------------------------------------------------
# 2. Deterministic AST Validator & Normalizer
# ---------------------------------------------------------------------------


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool)) or is_strict_int(value)


def _validate_and_convert_condition(
    cond: Condition,
    depth: int,
    node_counter: list[int],
) -> dict[str, Any]:
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"AST depth {depth} exceeds max {MAX_AST_DEPTH}")

    node_counter[0] += 1
    if node_counter[0] > MAX_AST_NODES:
        raise ValueError(f"AST node count exceeds max {MAX_AST_NODES}")

    if isinstance(cond, AllCondition):
        return {
            "all": [
                _validate_and_convert_condition(child, depth + 1, node_counter)
                for child in cond.all
            ]
        }

    if isinstance(cond, AnyCondition):
        return {
            "any": [
                _validate_and_convert_condition(child, depth + 1, node_counter)
                for child in cond.any
            ]
        }

    if isinstance(cond, NotCondition):
        return {
            "not": _validate_and_convert_condition(cond.not_, depth + 1, node_counter)
        }

    # FactCondition leaf
    fact_name = cond.fact
    if not fact_name.strip():
        raise ValueError("Empty fact name")
    fact_name = _EXACT_KEYWORD_ALIASES.get(fact_name, fact_name)

    op = cond.op
    val = cond.value

    if op == "is_missing":
        norm_val: Any = None
    elif op in ("eq", "neq"):
        if not _is_scalar(val):
            raise ValueError(f"Operator {op} requires a scalar value, got {type(val).__name__}")
        norm_val = val
    elif op in ("gt", "gte", "lt", "lte"):
        if not is_strict_int(val):
            raise ValueError(f"Operator {op} requires a strict int, got {type(val).__name__}")
        norm_val = val
    elif op in ("in", "not_in"):
        if not isinstance(val, list):
            raise ValueError(f"Operator {op} requires a list, got {type(val).__name__}")
        if len(val) > MAX_LIST_LEN:
            raise ValueError(f"Operator {op} list length {len(val)} exceeds max {MAX_LIST_LEN}")
        for elem in val:
            if not _is_scalar(elem):
                raise ValueError(f"Operator {op} list element must be scalar")
        norm_val = list(val)
    elif op == "contains_any":
        if not isinstance(val, list):
            raise ValueError(f"Operator contains_any requires a list, got {type(val).__name__}")
        if len(val) > MAX_LIST_LEN:
            raise ValueError(f"Operator contains_any list length {len(val)} exceeds max {MAX_LIST_LEN}")
        for elem in val:
            if not isinstance(elem, str):
                raise ValueError(f"Operator contains_any elements must be str, got {type(elem).__name__}")
        norm_val = list(val)
    else:
        raise ValueError(f"Unsupported operator: {op}")

    return {"fact": fact_name, "op": op, "value": norm_val}


def validate_and_normalize_ast(
    item_dict: dict[str, Any],
) -> tuple[int, dict[str, Any], RuleOutcome, bool]:
    """Validate a raw compiled rule dict via strict Pydantic + deterministic AST rules.

    Returns (idx, when_dict, RuleOutcome, stop) or raises ValueError.
    """
    try:
        item = CompiledRuleItem.model_validate(item_dict)
    except ValidationError as exc:
        raise ValueError(f"Pydantic AST validation failed: {exc}") from exc

    node_counter = [0]
    when_dict = _validate_and_convert_condition(item.when, 0, node_counter)

    freeze = item.then.freeze if item.then.decision == "DECLINE" else False
    outcome = RuleOutcome(
        decision=item.then.decision,
        reason=item.then.reason,
        freeze=freeze,
    )
    return (item.idx, when_dict, outcome, item.stop)


# ---------------------------------------------------------------------------
# 3. Authoritative System Prompt (36 event.*, 8 built-ins, 49 features, §1.7, 3 few-shots)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = r"""Night Watch Rule Compiler (Byte City Bank). Translate spoken English fraud rules into exact JSON ASTs.

OUTPUT: Return ONLY compact JSON (no markdown, no extra keys):
{"compiled_rules":[{"idx":0,"when":<Cond>,"then":{"decision":"APPROVE"|"HOLD"|"DECLINE","reason":"ACCOUNT_TAKEOVER"|"MULE_ACTIVITY"|"SOCIAL_ENGINEERING_SCAM"|"CARD_TESTING"|"DORMANT_REACTIVATION"|"NONE","freeze":false},"stop":true}]}
Include every input {"idx":i,"text":"..."} exactly once with the same idx.

CONDITIONS (max depth 5):
- Leaf: {"fact":"<key>","op":"<op>","value":<val>}
- {"all":[...]} (AND; []=true), {"any":[...]} (OR; []=false), {"not":<Cond>}
- Ops: eq,neq (scalar str/int/bool; case-sensitive; NEVER emit eq/neq with null for "is missing or null" — ALWAYS use is_missing); gt,gte,lt,lte (strict int ONLY); in,not_in (scalar list, may be []); contains_any (str list, case-insensitive substring); is_missing (value MUST be null).

CONVENTIONS (§1.7):
- Exact numbers; exact quoted strings (case/spaces/Bangla verbatim).
- Enums: event.type=LOGIN|DEVICE_CHANGE|SIM_SWAP|PASSWORD_RESET|BENEFICIARY_ADD|TRANSFER|MFS_CASHOUT|CARD_TXN|BILL_PAY|SALARY_CREDIT|REMITTANCE_IN|ANALYST_VERDICT; event.rail=NPSB|BEFTN|RTGS|INTERNAL; event.customer.segment=STUDENT|SALARIED|BUSINESS|ELDERLY ("elderly customers")|EXPAT_FAMILY ("expat family")|GENERAL; event.customer.age_band="18-25"|"26-35"|"36-45"|"46-59"|"60+" ("aged 60 or more"); event.entry_mode=ONLINE|POS; event.verdict=FRAUD|LEGIT. If text states both "elderly customers" and "aged 60 or more", emit BOTH segment=="ELDERLY" AND age_band=="60+". Do NOT add an extra event.type condition unless the text explicitly names an event type (e.g. "sent by RTGS" is ONLY event.rail=="RTGS", not event.type=="TRANSFER").
- Bounds: "X or more"/"at least X"->gte; "X or less"/"no more than X"->lte; "more than X"->gt; "less than X"->lt.
- Negation/Missing: "not equal to"/"something other than"->neq; "it is not the case that ..."->{"not":...}; "missing or null"->{"fact":...,"op":"is_missing","value":null}.
- Lists: "is one of"->in; "is none of"->not_in (INCLUDING single-element lists like 'is none of these: "BD"' -> not_in:["BD"], NOT neq!); "contains any of these, ignoring case"->contains_any; empty list of values->[]; "all of an empty list of conditions"->{"all":[]}; "any of an empty list of conditions"->{"any":[]}.
- Outcomes: approve/hold/decline; account takeover->ACCOUNT_TAKEOVER, mule activity->MULE_ACTIVITY, social engineering scam->SOCIAL_ENGINEERING_SCAM, card testing->CARD_TESTING, dormant reactivation->DORMANT_REACTIVATION, no fraud reason->NONE. freeze=true ONLY if "freeze the account" on DECLINE, else false. stop is INDEPENDENT of freeze: "don't check any further rules"->stop:true; "keep checking the rest"->stop:false (even when freeze:true!).

ANTI-TRAPS:
- TYPE TRAP: If text names a literal type (e.g. "equals the number 1" on bool fact, or 'equals the string "7000"' on int fact), emit that EXACT JSON type (1 or "7000"). NEVER coerce!
- UNKNOWN FACT: Any metric/window NOT in the tables below (e.g. failed logins in 15m, risk score) MUST be "unknown.<snake_case>" (e.g. "unknown.failed_logins_15m"). NEVER map to a nearby feature!

EVENT FIELDS (36):
event.type, event.amount (Taka), event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days, event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source, event.source_country, event.success (bool), event.old_device_id, event.new_device_id, event.method (reset method e.g. SMS_OTP/CALL_CENTER), event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict.

BUILT-IN FACTS (8):
account.balance (available balance before event); txn.hour (Dhaka 0..23); txn.geo_is_home (geo==home_geo bool); txn.amount_pct_of_monthly_avg (floor(amount*100/max(1,avg_monthly_out))); counterparty.is_new (payee never paid before/first_seen null, bool); counterparty.first_seen_days (Dhaka days since first paid); counterparty.confirmed_fraud (bool); counterparty.mins_since_beneficiary_add (mins since payee added).

FEATURES (49 — WATCH [INC]=includes current event vs [EXCL]=excludes current event; OUT=TRANSFER|MFS_CASHOUT|CARD_TXN|BILL_PAY):
f.agents_90m: distinct agent_id of MFS_CASHOUT same account_id 90m [INC]
f.bills_20m: count BILL_PAY same account_id 20m [EXCL]
f.card_30m: count CARD_TXN same card_id 30m [EXCL]
f.card_cnt_5m: count CARD_TXN same card_id 5m [EXCL]
f.card_count_10m: count CARD_TXN same card_id 10m [EXCL]
f.card_txn_15m: count CARD_TXN same card_id 15m [EXCL]
f.card_max_120m: max amount CARD_TXN same card_id 120m [INC]
f.card_max_30m: max amount CARD_TXN same card_id 30m [EXCL]
f.cash_count_60m: count MFS_CASHOUT same customer.id 60m [EXCL]
f.cash_max_45m: max amount MFS_CASHOUT same account_id 45m [EXCL]
f.cashouts_10m: count MFS_CASHOUT same account_id 10m [EXCL]
f.cp_senders_30m: distinct account_id TRANSFER same counterparty.account_id 30m [INC]
f.cust_amt_60m: sum amount TRANSFER|LOGIN same customer.id 60m [EXCL]
f.dev_big_60m: count TRANSFER|MFS_CASHOUT same device_id amount>=10000 60m [EXCL]
f.dev_fail_30m: count failed LOGIN same device_id 30m [EXCL]
f.dev_people_60m: distinct customer.id LOGIN|TRANSFER same device_id 60m [EXCL]
f.devices_60m: distinct device_id LOGIN same customer.id 60m [EXCL]
f.failed_25m: count failed LOGIN same customer.id 25m [EXCL]
f.failed_logins_20m: count failed LOGIN same customer.id 20m [EXCL]
f.failed_logins_30m: count failed LOGIN same customer.id 30m [EXCL]
f.failed_logins_45m: count failed LOGIN same customer.id 45m [EXCL]
f.failed_logins_60m: count failed LOGIN same customer.id 60m [EXCL]
f.last_memo: memo of latest earlier TRANSFER same account_id [EXCL]
f.last_out_memo: memo of latest earlier TRANSFER|MFS_CASHOUT same account_id [EXCL]
f.last_reset_method: method of latest earlier PASSWORD_RESET same customer.id [EXCL]
f.mins_since_device_change: mins since latest DEVICE_CHANGE same customer.id [EXCL]
f.mins_since_fail: mins since latest failed LOGIN same customer.id [EXCL]
f.mins_since_login: mins since latest successful LOGIN same customer.id [EXCL]
f.mins_since_out: mins since latest OUT same account_id [EXCL]
f.mins_since_reset: mins since latest PASSWORD_RESET same customer.id [EXCL]
f.mins_since_sim_swap: mins since latest SIM_SWAP same customer.id [EXCL]
f.new_device: new_device_id of latest DEVICE_CHANGE same customer.id [EXCL]
f.out_cnt_60m: count OUT same account_id 60m [EXCL]
f.out_count_10m: count OUT same account_id 10m [EXCL]
f.out_count_15m: count OUT same account_id 15m [EXCL]
f.out_count_20m: count OUT same account_id 20m [EXCL]
f.out_count_25m: count OUT same account_id 25m [EXCL]
f.out_count_30m: count OUT same account_id 30m [EXCL]
f.out_new_sum_90m: sum amount earlier TRANSFER same account_id where counterparty.first_seen is null 90m [EXCL]
f.out_sum_30m_inc: sum amount OUT same account_id 30m [INC]
f.out_sum_15m: sum amount OUT same account_id 15m [EXCL]
f.out_sum_30m: sum amount OUT same account_id 30m [EXCL]
f.out_sum_60m: sum amount OUT same account_id 60m [EXCL]
f.out_sum_90m: sum amount OUT same account_id 90m [EXCL]
f.payers_60m: distinct account_id earlier TRANSFER same counterparty.account_id 60m [EXCL]
f.senders_15m: distinct account_id TRANSFER same counterparty.account_id 15m [INC]
f.senders_to_cp_60m: distinct account_id TRANSFER same counterparty.account_id 60m [INC]
f.small_card_10m: count CARD_TXN same card_id amount<=100 10m [EXCL]
f.tr_max_60m: max amount earlier TRANSFER same account_id 60m [EXCL]

LOOKALIKES & IRREGULAR NAMES (USE EXACT SPELLING):
- [EXCL] vs [INC]: f.payers_60m[EXCL] vs f.senders_to_cp_60m[INC]; f.out_sum_30m[EXCL] vs f.out_sum_30m_inc[INC]; f.card_max_30m[EXCL] vs f.card_max_120m[INC].
- KEY DIFFERENCES: f.dev_fail_30m (same DEVICE) vs f.failed_logins_30m (same CUSTOMER); f.cashouts_10m (same ACCOUNT, 10m) vs f.cash_count_60m (same CUSTOMER, 60m); f.dev_people_60m (distinct customers on same DEVICE, LOGIN|TRANSFER) vs f.devices_60m (distinct devices of same CUSTOMER, LOGIN).
- FILTER/TYPE DIFFERENCES: f.out_new_sum_90m (TRANSFER to new payee first_seen null, 90m) vs f.out_sum_90m (all 4 OUT types, 90m); f.last_memo (TRANSFER only) vs f.last_out_memo (TRANSFER|MFS_CASHOUT).
- IRREGULAR NAMES: f.out_cnt_60m (NOT out_count_60m); f.failed_25m (NOT failed_logins_25m); f.card_cnt_5m / f.card_count_10m / f.card_txn_15m / f.card_30m; f.senders_15m[INC] / f.cp_senders_30m[INC] / f.senders_to_cp_60m[INC] / f.payers_60m[EXCL]; failed logins ONLY 20/25/30/45/60m (15m->unknown.failed_logins_15m).

EXAMPLES:
In: [{"idx":0,"text":"Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."},{"idx":1,"text":"If any one of these holds: the customer has failed to log in 3 or more times in the 15 minutes before this event, whether the payee is new equals the number 1, or the transfer rail is one of an empty list of values, then hold it for the analysts as card testing, and keep checking the rest."},{"idx":2,"text":"If both the number of different accounts that transferred to this payee in the 60 minutes before this event (including this transfer) is 3 or more and it is not the case that the memo is missing or null and the memo contains any of these, ignoring case: \"বিকাশ\", \"Cash\", then decline it as mule activity, and don't check any further rules."}]
Out: {"compiled_rules":[{"idx":0,"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true},{"idx":1,"when":{"any":[{"fact":"unknown.failed_logins_15m","op":"gte","value":3},{"fact":"counterparty.is_new","op":"eq","value":1},{"fact":"event.rail","op":"in","value":[]}]},"then":{"decision":"HOLD","reason":"CARD_TESTING","freeze":false},"stop":false},{"idx":2,"when":{"all":[{"fact":"f.senders_to_cp_60m","op":"gte","value":3},{"not":{"fact":"event.memo","op":"is_missing","value":null}},{"fact":"event.memo","op":"contains_any","value":["বিকাশ","Cash"]}]},"then":{"decision":"DECLINE","reason":"MULE_ACTIVITY","freeze":false},"stop":true}]}
"""


# ---------------------------------------------------------------------------
# 4. Backend Protocol & Concrete Gemini / Mistral Implementations
# ---------------------------------------------------------------------------


class BackendRateLimitError(Exception):
    """Raised when a backend returns HTTP 429 / RESOURCE_EXHAUSTED."""


class BackendCallError(Exception):
    """Raised on non-429 backend errors (timeout, network, 5xx, empty output)."""


class CompilerBackend(Protocol):
    """Protocol for an individual LLM model backend inside the waterfall."""

    name: str
    cooldown_until: float

    async def generate_json(
        self, system_prompt: str, user_prompt: str, timeout_sec: float
    ) -> str: ...

    async def warmup(self) -> None: ...

    async def close(self) -> None: ...


_SECRET_LOG_PATTERNS = (
    re.compile(r"(?i)(key|api_key|apikey|token)=([^&\s\"']+)"),
    re.compile(r"(?i)(Bearer\s+)([^\s\"']+)"),
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    re.compile(r"gsk_[0-9A-Za-z]{10,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{10,}"),
)


def _sanitize_log_text(
    text: str,
    *,
    redact_secrets: tuple[str, ...] = (),
    max_len: int = 160,
) -> str:
    """Return a single-line, secret-redacted summary safe for production logs."""
    cleaned = " ".join(text.split())
    for secret in redact_secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pat in _SECRET_LOG_PATTERNS:
        if pat.groups >= 2:
            cleaned = pat.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pat.sub("[REDACTED]", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _is_rate_limit_exception(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 429 or status_code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE LIMIT" in msg


def _is_service_unavailable_exception(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 503 or status_code == 503:
        return True
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg


def _is_invalid_argument_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 400 or status_code == 400:
        return True
    msg = str(exc).upper()
    return "400" in msg and ("INVALID_ARGUMENT" in msg or "THINKING" in msg)


def _initial_thinking_modes_for_model(model: str) -> list[str]:
    m = model.lower()
    if m.startswith("gemini-2.5"):
        return ["budget:0", "none"]
    if m.startswith(("gemini-3.6", "gemini-3.7", "gemini-3.8", "gemini-4")):
        return ["level:LOW", "budget:0", "none"]
    if m.startswith("gemini-3"):
        return ["level:MINIMAL", "level:LOW", "budget:0", "none"]
    return ["none"]


class GeminiBackend:
    """Async Google GenAI SDK backend for a single Gemini model."""

    def __init__(
        self,
        api_key: str,
        model: str,
        shared_client_holder: dict[str, Any] | None = None,
        key_label: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}#{key_label}" if key_label else f"gemini:{model}"
        self.cooldown_until: float = 0.0
        self._client_holder = (
            shared_client_holder if shared_client_holder is not None else {}
        )
        self._thinking_modes: list[str] = _initial_thinking_modes_for_model(model)
        self._thinking_mode_idx: int = 0

    def _get_client(self) -> Any:
        client = self._client_holder.get("client")
        if client is None:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            self._client_holder["client"] = client
        return client

    async def warmup(self) -> None:
        self._get_client()

    async def close(self) -> None:
        client = self._client_holder.pop("client", None)
        if client is None:
            return
        aio = getattr(client, "aio", None)
        aclose = getattr(aio, "aclose", None) if aio is not None else None
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                logger.debug("Ignoring error while closing Gemini aio client", exc_info=True)
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                logger.debug("Ignoring error while closing Gemini client", exc_info=True)

    async def generate_json(
        self, system_prompt: str, user_prompt: str, timeout_sec: float
    ) -> str:
        from google.genai import types

        client = self._get_client()
        started = time.monotonic()

        def _build_config(mode: str) -> Any:
            kwargs: dict[str, Any] = {
                "temperature": 0.0,
                "response_mime_type": "application/json",
                "system_instruction": system_prompt,
            }
            if hasattr(types, "ThinkingConfig"):
                if mode == "budget:0":
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                elif mode.startswith("level:"):
                    level_val = mode.split(":", 1)[1]
                    kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=level_val, include_thoughts=False
                    )
            return types.GenerateContentConfig(**kwargs)

        resp: Any = None
        while True:
            rem = timeout_sec - (time.monotonic() - started)
            if rem <= 0.15:
                raise BackendCallError(f"{self.name} timed out after {timeout_sec:.2f}s")

            mode = self._thinking_modes[self._thinking_mode_idx]
            try:
                resp = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=self.model,
                        contents=user_prompt,
                        config=_build_config(mode),
                    ),
                    timeout=rem,
                )
                break
            except asyncio.TimeoutError as exc:
                raise BackendCallError(f"{self.name} timed out after {timeout_sec:.2f}s") from exc
            except Exception as exc:
                safe_msg = _sanitize_log_text(
                    str(exc), redact_secrets=(self.api_key,)
                )
                if _is_rate_limit_exception(exc):
                    raise BackendRateLimitError(
                        f"{self.name} HTTP 429: {safe_msg}"
                    ) from exc
                if _is_service_unavailable_exception(exc):
                    raise BackendCallError(
                        f"{self.name} HTTP 503: {safe_msg}"
                    ) from exc
                if (
                    _is_invalid_argument_error(exc)
                    and self._thinking_mode_idx + 1 < len(self._thinking_modes)
                ):
                    self._thinking_mode_idx += 1
                    continue
                raise BackendCallError(f"{self.name} error: {safe_msg}") from exc

        text = getattr(resp, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise BackendCallError(f"{self.name} returned empty text")
        return text


class MistralBackend:
    """Async OpenAI-compatible HTTP backend (Mistral API) using persistent httpx.AsyncClient."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_FALLBACK_MODEL,
        base_url: str = DEFAULT_FALLBACK_BASE_URL,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        lower_url = self.base_url.lower()
        if "mistral" in lower_url:
            provider = "mistral"
        elif "groq" in lower_url:
            provider = "groq"
        elif "openrouter" in lower_url:
            provider = "openrouter"
        else:
            provider = "fallback"
        self.name = f"{provider}:{model}"
        self.cooldown_until: float = 0.0
        self._client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                http2=False,
                timeout=httpx.Timeout(10.0, connect=3.0),
            )
            self._owns_client = True
        return self._client

    async def warmup(self) -> None:
        self._get_client()

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def generate_json(
        self, system_prompt: str, user_prompt: str, timeout_sec: float
    ) -> str:
        client = self._get_client()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = await asyncio.wait_for(
                client.post(url, headers=headers, json=payload),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            raise BackendCallError(f"{self.name} timed out after {timeout_sec:.2f}s") from exc
        except httpx.HTTPError as exc:
            safe_msg = _sanitize_log_text(str(exc), redact_secrets=(self.api_key,))
            raise BackendCallError(f"{self.name} HTTP error: {safe_msg}") from exc

        if resp.status_code == 429:
            safe_body = _sanitize_log_text(resp.text[:200], redact_secrets=(self.api_key,))
            raise BackendRateLimitError(f"{self.name} HTTP 429: {safe_body}")
        if resp.status_code != 200:
            safe_body = _sanitize_log_text(resp.text[:200], redact_secrets=(self.api_key,))
            raise BackendCallError(
                f"{self.name} HTTP {resp.status_code}: {safe_body}"
            )

        try:
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendCallError(f"{self.name} malformed response envelope") from exc

        if not isinstance(content, str) or not content.strip():
            raise BackendCallError(f"{self.name} returned empty content")
        return content


# ---------------------------------------------------------------------------
# 5. LLMRuleCompiler: Waterfall, LRU Cache, Cross-Session Dedup, Chunking
# ---------------------------------------------------------------------------


def _cache_key_for_text(rule_text: str) -> str:
    return hashlib.sha256(
        f"{CACHE_SCHEMA_VERSION}:{rule_text}".encode("utf-8")
    ).hexdigest()


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _parse_chunk_response(
    raw_text: str, expected_indices: set[int]
) -> dict[int, tuple[dict[str, Any], RuleOutcome, bool]]:
    """Parse raw JSON output from a backend and return ONLY the valid items matching expected_indices."""
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return {}

    if not isinstance(parsed, dict):
        return {}
    raw_items = parsed.get("compiled_rules")
    if not isinstance(raw_items, list):
        return {}

    valid_by_idx: dict[int, tuple[dict[str, Any], RuleOutcome, bool]] = {}
    for item_dict in raw_items:
        if not isinstance(item_dict, dict):
            continue
        try:
            idx, when_dict, outcome, stop = validate_and_normalize_ast(item_dict)
        except ValueError:
            continue
        if idx in expected_indices and idx not in valid_by_idx:
            valid_by_idx[idx] = (when_dict, outcome, stop)

    return valid_by_idx


_RETRY_DELAY_RE = re.compile(
    r"(?:retry|try\s+again)\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?)?",
    re.I,
)


def _compute_rate_limit_cooldown(msg: str, default_cooldown: float) -> float:
    """Compute per-backend 429 cooldown without poisoning transient RPM errors to 300s.

    Only true daily quota exhaustion (PerDay / GenerateRequestsPerDay / daily limit) gets 300s.
    Transient per-minute 429s with 'Please retry in Xs' honor the parsed delay (clamped 2..25s).
    """
    low = msg.lower()
    if any(
        tok in low
        for tok in ("perday", "per_day", "per day", "daily limit", "daily quota", "requestsperday")
    ):
        return 300.0
    m = _RETRY_DELAY_RE.search(msg)
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        sec = val / 1000.0 if unit == "ms" else val
        return max(2.0, min(25.0, sec))
    return default_cooldown


class LLMRuleCompiler:
    """Hybrid deterministic + multi-model waterfall compiler with LRU cache and in-flight dedup."""

    def __init__(
        self,
        backends: list[CompilerBackend],
        *,
        concurrency: int = DEFAULT_CONCURRENCY,
        cooldown_sec: float = DEFAULT_COOLDOWN_SEC,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
        chunk_size: int = CHUNK_SIZE,
        enable_deterministic_parser: bool = True,
    ) -> None:
        self.backends: list[CompilerBackend] = list(backends)
        self.concurrency = max(1, concurrency)
        self.cooldown_sec = cooldown_sec
        self.max_cache_entries = max_cache_entries
        self.chunk_size = max(1, chunk_size)
        self.enable_deterministic_parser = enable_deterministic_parser

        self._semaphore = asyncio.Semaphore(self.concurrency)
        self._cache: OrderedDict[str, tuple[dict[str, Any], RuleOutcome, bool]] = OrderedDict()
        self._in_flight: dict[str, asyncio.Future[tuple[dict[str, Any], RuleOutcome, bool]]] = {}
        self._rr_counter: int = 0
        self._secret_values: tuple[str, ...] = tuple(
            secret
            for b in self.backends
            if isinstance((secret := getattr(b, "api_key", None)), str) and secret
        )

    @classmethod
    def from_env(cls) -> LLMRuleCompiler:
        """Build an ordered waterfall compiler from environment variables."""
        backends: list[CompilerBackend] = []

        raw_keys = [
            k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()
        ]
        if not raw_keys:
            raw_keys = [
                k.strip() for k in os.getenv("GEMINI_API_KEY", "").split(",") if k.strip()
            ]
        gemini_keys = list(dict.fromkeys(raw_keys))

        gemini_models_raw = os.getenv("GEMINI_MODELS", DEFAULT_GEMINI_MODELS)
        gemini_models = [m.strip() for m in gemini_models_raw.split(",") if m.strip()]
        if gemini_keys and gemini_models:
            key_holders: list[dict[str, Any]] = [{} for _ in gemini_keys]
            multi_key = len(gemini_keys) > 1
            for model in gemini_models:
                for idx, api_key in enumerate(gemini_keys):
                    backends.append(
                        GeminiBackend(
                            api_key=api_key,
                            model=model,
                            shared_client_holder=key_holders[idx],
                            key_label=f"k{idx + 1}" if multi_key else None,
                        )
                    )

        fallback_api_key = os.getenv("FALLBACK_LLM_API_KEY", "").strip()
        mistral_api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        fallback_base_url = (
            os.getenv("FALLBACK_LLM_BASE_URL", DEFAULT_FALLBACK_BASE_URL).strip()
            or DEFAULT_FALLBACK_BASE_URL
        )
        fallback_models_raw = (
            os.getenv("FALLBACK_LLM_MODEL", DEFAULT_FALLBACK_MODEL).strip()
            or DEFAULT_FALLBACK_MODEL
        )
        fallback_models = [m.strip() for m in fallback_models_raw.split(",") if m.strip()]

        if fallback_api_key and fallback_models:
            for fmodel in fallback_models:
                backends.append(
                    MistralBackend(
                        api_key=fallback_api_key,
                        model=fmodel,
                        base_url=fallback_base_url,
                    )
                )
            # Also wire MISTRAL_API_KEY independently when both Groq/OpenRouter and Mistral are set
            if mistral_api_key and mistral_api_key != fallback_api_key:
                mistral_models_raw = (
                    os.getenv("MISTRAL_MODEL", DEFAULT_FALLBACK_MODEL).strip()
                    or DEFAULT_FALLBACK_MODEL
                )
                for mmodel in [m.strip() for m in mistral_models_raw.split(",") if m.strip()]:
                    backends.append(
                        MistralBackend(
                            api_key=mistral_api_key,
                            model=mmodel,
                            base_url=DEFAULT_FALLBACK_BASE_URL,
                        )
                    )
        elif mistral_api_key and fallback_models:
            for fmodel in fallback_models:
                backends.append(
                    MistralBackend(
                        api_key=mistral_api_key,
                        model=fmodel,
                        base_url=fallback_base_url,
                    )
                )

        try:
            concurrency = int(os.getenv("LLM_CONCURRENCY", str(DEFAULT_CONCURRENCY)))
        except ValueError:
            concurrency = DEFAULT_CONCURRENCY

        return cls(backends=backends, concurrency=max(1, concurrency))

    async def warmup(self) -> None:
        for backend in self.backends:
            await backend.warmup()

    async def close(self) -> None:
        for backend in self.backends:
            await backend.close()

    def _cache_get(
        self, key: str
    ) -> tuple[dict[str, Any], RuleOutcome, bool] | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(
        self, key: str, value: tuple[dict[str, Any], RuleOutcome, bool]
    ) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)

    def _resolve_in_flight_ok(
        self, key: str, value: tuple[dict[str, Any], RuleOutcome, bool]
    ) -> None:
        self._cache_put(key, value)
        fut = self._in_flight.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_result(value)

    def _resolve_in_flight_fail(self, key: str, msg: str) -> None:
        fut = self._in_flight.pop(key, None)
        if fut is not None and not fut.done():
            fut.set_exception(CompilationError(msg))
            # Retrieve exception to avoid "Future exception was never retrieved" when unawaited
            try:
                fut.exception()
            except Exception:
                pass

    def _ordered_backends_for_chunk(self) -> list[CompilerBackend]:
        """Rotate starting index round-robin within each same-model multi-key group."""
        if len(self.backends) <= 1:
            return list(self.backends)

        offset = self._rr_counter
        self._rr_counter += 1

        ordered: list[CompilerBackend] = []
        i = 0
        n = len(self.backends)
        while i < n:
            base = self.backends[i].name.split("#", 1)[0]
            j = i + 1
            while j < n and self.backends[j].name.split("#", 1)[0] == base:
                j += 1
            group_len = j - i
            if group_len > 1:
                start = offset % group_len
                ordered.extend(self.backends[i + start : j])
                ordered.extend(self.backends[i : i + start])
            else:
                ordered.append(self.backends[i])
            i = j
        return ordered

    async def _compile_chunk(
        self,
        chunk: list[tuple[str, str]],
        deadline: float,
    ) -> dict[str, tuple[dict[str, Any], RuleOutcome, bool]]:
        """Compile a chunk of (cache_key, rule_text) across the backend waterfall.

        Partially valid outputs are cached immediately; ONLY failed/missing items retry on the next backend.
        """
        results: dict[str, tuple[dict[str, Any], RuleOutcome, bool]] = {}
        remaining_items: list[tuple[str, str]] = list(chunk)

        if not self.backends:
            return results

        ordered_backends = self._ordered_backends_for_chunk()

        attempt_num = 0
        max_passes = 6
        for pass_idx in range(max_passes):
            if not remaining_items:
                break
            any_attempted_this_pass = False
            for backend in ordered_backends:
                if not remaining_items:
                    break

                now = time.monotonic()
                rem = deadline - now
                if rem < 0.25:
                    break

                if now < backend.cooldown_until:
                    continue

                any_attempted_this_pass = True
                active_count = sum(1 for b in self.backends if now >= b.cooldown_until)
                if attempt_num == 0:
                    attempt_cap = 5.0 if active_count <= 1 else (4.5 if len(remaining_items) > 3 else 4.0)
                else:
                    attempt_cap = 3.5 if active_count <= 1 else (3.0 if len(remaining_items) > 3 else 2.5)
                attempt_timeout = min(attempt_cap, rem)
                if attempt_timeout < 0.25:
                    break
                attempt_num += 1

                idx_to_item = {i: pair for i, pair in enumerate(remaining_items)}
                user_payload = [
                    {"idx": i, "text": text} for i, (_, text) in idx_to_item.items()
                ]
                user_prompt = json.dumps(user_payload, ensure_ascii=False)

                try:
                    async with self._semaphore:
                        rem_after_sem = deadline - time.monotonic()
                        if rem_after_sem < 0.25:
                            break
                        effective_timeout = min(attempt_timeout, rem_after_sem)
                        raw_text = await backend.generate_json(
                            SYSTEM_PROMPT, user_prompt, effective_timeout
                        )
                except BackendRateLimitError as exc:
                    msg = str(exc)
                    cd = _compute_rate_limit_cooldown(msg, self.cooldown_sec)
                    backend.cooldown_until = time.monotonic() + cd
                    logger.warning(
                        "backend_failover backend=%s status=429 cooldown=%.1fs",
                        backend.name,
                        cd,
                    )
                    continue
                except BackendCallError as exc:
                    msg = str(exc)
                    if any(tok in msg for tok in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "404 NOT_FOUND")):
                        backend.cooldown_until = time.monotonic() + 300.0
                        logger.warning(
                            "backend_failover backend=%s status=auth_or_not_found cooldown=300.0s",
                            backend.name,
                        )
                    elif _is_service_unavailable_exception(exc):
                        backend.cooldown_until = time.monotonic() + self.cooldown_sec
                        logger.warning(
                            "backend_failover backend=%s status=503 cooldown=%.1fs",
                            backend.name,
                            self.cooldown_sec,
                        )
                    else:
                        logger.warning(
                            "backend_error backend=%s error=%s",
                            backend.name,
                            _sanitize_log_text(msg, redact_secrets=self._secret_values),
                        )
                    continue
                except Exception as exc:
                    logger.warning(
                        "backend_error backend=%s error=%s",
                        backend.name,
                        _sanitize_log_text(str(exc), redact_secrets=self._secret_values),
                    )
                    continue

                valid_by_idx = _parse_chunk_response(raw_text, set(idx_to_item.keys()))
                next_remaining: list[tuple[str, str]] = []
                for idx, (ckey, rtext) in idx_to_item.items():
                    if idx in valid_by_idx:
                        compiled_tuple = valid_by_idx[idx]
                        results[ckey] = compiled_tuple
                        self._resolve_in_flight_ok(ckey, compiled_tuple)
                    else:
                        next_remaining.append((ckey, rtext))

                remaining_items = next_remaining

            if not remaining_items or not any_attempted_this_pass:
                break
            if pass_idx + 1 < max_passes and (deadline - time.monotonic()) >= 0.4:
                await asyncio.sleep(0.10)
            else:
                break

        return results

    async def compile_ruleset(
        self, rules_payload: dict[str, Any], deadline_sec: float
    ) -> CompiledRuleset:
        """Compile all enabled rules in rules_payload under one absolute monotonic deadline.

        All-or-nothing activation: raises CompilationError unless 100% of enabled rules succeed.
        """
        started = time.monotonic()
        deadline = started + deadline_sec
        version: str = rules_payload["version"]
        default_raw = rules_payload["default"]
        default_outcome = RuleOutcome(
            decision=default_raw["decision"],
            reason=default_raw["reason"],
            freeze=False,
        )

        enabled_raw_rules = [
            r for r in rules_payload["rules"] if r.get("enabled") is True
        ]
        if not enabled_raw_rules:
            return CompiledRuleset(version=version, default=default_outcome, rules=[])

        ok = False
        try:
            resolved_by_key: dict[str, tuple[dict[str, Any], RuleOutcome, bool]] = {}
            awaited_futures: dict[
                str, tuple[str, asyncio.Future[tuple[dict[str, Any], RuleOutcome, bool]]]
            ] = {}
            owned_items: list[tuple[str, str]] = []
            owned_keys: set[str] = set()

            loop = asyncio.get_running_loop()

            for raw_rule in enabled_raw_rules:
                rtext: str = raw_rule["text"]
                ckey = _cache_key_for_text(rtext)

                if ckey in resolved_by_key or ckey in awaited_futures or ckey in owned_keys:
                    continue

                cached = self._cache_get(ckey)
                if cached is not None:
                    resolved_by_key[ckey] = cached
                    continue

                # Sub-millisecond deterministic fast-path before touching any external LLM API
                if self.enable_deterministic_parser:
                    det = try_parse_rule_deterministically(rtext)
                    if det is not None:
                        det_when, det_outcome, det_stop = det
                        try:
                            _, norm_when, norm_outcome, norm_stop = validate_and_normalize_ast({
                                "idx": 0,
                                "when": det_when,
                                "then": {
                                    "decision": det_outcome.decision,
                                    "reason": det_outcome.reason,
                                    "freeze": det_outcome.freeze,
                                },
                                "stop": det_stop,
                            })
                            det_tuple = (norm_when, norm_outcome, norm_stop)
                            self._cache_put(ckey, det_tuple)
                            resolved_by_key[ckey] = det_tuple
                            continue
                        except ValueError:
                            pass

                existing_fut = self._in_flight.get(ckey)
                if existing_fut is not None:
                    awaited_futures[ckey] = (rtext, existing_fut)
                    continue

                # Register ownership of compiling this rule text across all concurrent sessions
                fut: asyncio.Future[tuple[dict[str, Any], RuleOutcome, bool]] = loop.create_future()
                self._in_flight[ckey] = fut
                owned_keys.add(ckey)
                owned_items.append((ckey, rtext))

            async def _run_owned_batch(
                items: list[tuple[str, str]], keys: set[str]
            ) -> None:
                if not items:
                    return
                chunks = [
                    items[i : i + self.chunk_size]
                    for i in range(0, len(items), self.chunk_size)
                ]
                try:
                    chunk_results = await asyncio.gather(
                        *(self._compile_chunk(chunk, deadline) for chunk in chunks),
                        return_exceptions=False,
                    )
                    for partial in chunk_results:
                        resolved_by_key.update(partial)
                finally:
                    for ckey in keys:
                        if ckey not in resolved_by_key:
                            self._resolve_in_flight_fail(
                                ckey, f"Rule compilation failed for key {ckey[:8]}"
                            )

            async def _await_shared(
                ckey: str, fut: asyncio.Future[tuple[dict[str, Any], RuleOutcome, bool]]
            ) -> None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return
                try:
                    val = await asyncio.wait_for(asyncio.shield(fut), timeout=rem)
                    resolved_by_key[ckey] = val
                except (asyncio.TimeoutError, CompilationError, Exception):
                    return

            coros: list[Any] = []
            if owned_items:
                coros.append(_run_owned_batch(owned_items, owned_keys))
            for ckey, (_, fut) in awaited_futures.items():
                coros.append(_await_shared(ckey, fut))

            if coros:
                await asyncio.gather(*coros)

            # Takeover recovery: if another session's shared future failed/timed out early,
            # retry those missing keys ourselves if we still have budget left.
            if awaited_futures and (deadline - time.monotonic()) >= 0.6:
                takeover_items: list[tuple[str, str]] = []
                takeover_keys: set[str] = set()
                for ckey, (rtext, _) in awaited_futures.items():
                    if ckey in resolved_by_key:
                        continue
                    cached = self._cache_get(ckey)
                    if cached is not None:
                        resolved_by_key[ckey] = cached
                        continue
                    if ckey not in self._in_flight:
                        fut_t: asyncio.Future[tuple[dict[str, Any], RuleOutcome, bool]] = (
                            loop.create_future()
                        )
                        self._in_flight[ckey] = fut_t
                        takeover_keys.add(ckey)
                        takeover_items.append((ckey, rtext))
                if takeover_items:
                    await _run_owned_batch(takeover_items, takeover_keys)

            # All-or-nothing activation check
            compiled_rules: list[CompiledRule] = []
            for raw_rule in enabled_raw_rules:
                ckey = _cache_key_for_text(raw_rule["text"])
                compiled = resolved_by_key.get(ckey)
                if compiled is None:
                    raise CompilationError(
                        f"Failed to compile rule {raw_rule['id']!r} within {deadline_sec:.2f}s"
                    )
                when_dict, outcome, stop = compiled
                compiled_rules.append(
                    CompiledRule(
                        id=raw_rule["id"],
                        priority=raw_rule["priority"],
                        enabled=True,
                        when=when_dict,
                        then=outcome,
                        stop=stop,
                    )
                )

            ok = True
            return CompiledRuleset(
                version=version,
                default=default_outcome,
                rules=compiled_rules,
            )
        finally:
            elapsed = time.monotonic() - started
            if elapsed > SLOW_COMPILE_WARN_SEC:
                logger.warning(
                    "slow_compile version=%s rules=%d elapsed=%.2fs deadline=%.2fs status=%s",
                    version,
                    len(enabled_raw_rules),
                    elapsed,
                    deadline_sec,
                    "ok" if ok else "failed",
                )
