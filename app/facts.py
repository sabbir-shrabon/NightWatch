"""Indexed per-session event history, 36 event.* paths, 8 built-in facts, and 49 features."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from app.models import (
    MONEY_OUT_TYPES,
    is_strict_int,
    parse_bd_timestamp,
    parse_iso_date,
)

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_GEO_MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT"})

# ---------------------------------------------------------------------------
# 1. 36 Permitted event.* Paths (Rule Language §2)
# ---------------------------------------------------------------------------

_EVENT_FIELD_PARTS: dict[str, tuple[str, ...]] = {
    "event.type": ("type",),
    "event.amount": ("amount",),
    "event.account_id": ("account_id",),
    "event.customer.id": ("customer", "id"),
    "event.customer.segment": ("customer", "segment"),
    "event.customer.age_band": ("customer", "age_band"),
    "event.customer.account_age_days": ("customer", "account_age_days"),
    "event.customer.last_active_days": ("customer", "last_active_days"),
    "event.customer.avg_monthly_out": ("customer", "avg_monthly_out"),
    "event.customer.home_geo": ("customer", "home_geo"),
    "event.geo": ("geo",),
    "event.device_id": ("device_id",),
    "event.rail": ("rail",),
    "event.memo": ("memo",),
    "event.counterparty.account_id": ("counterparty", "account_id"),
    "event.counterparty.bank": ("counterparty", "bank"),
    "event.counterparty.name": ("counterparty", "name"),
    "event.counterparty.first_seen": ("counterparty", "first_seen"),
    "event.agent_id": ("agent_id",),
    "event.card_id": ("card_id",),
    "event.merchant.id": ("merchant", "id"),
    "event.merchant.category": ("merchant", "category"),
    "event.merchant.country": ("merchant", "country"),
    "event.entry_mode": ("entry_mode",),
    "event.biller_category": ("biller_category",),
    "event.source": ("source",),
    "event.source_country": ("source_country",),
    "event.success": ("success",),
    "event.old_device_id": ("old_device_id",),
    "event.new_device_id": ("new_device_id",),
    "event.method": ("method",),
    "event.beneficiary.account_id": ("beneficiary", "account_id"),
    "event.beneficiary.bank": ("beneficiary", "bank"),
    "event.beneficiary.name": ("beneficiary", "name"),
    "event.ref_seq": ("ref_seq",),
    "event.verdict": ("verdict",),
}

EVENT_FIELD_PATHS: frozenset[str] = frozenset(_EVENT_FIELD_PARTS.keys())

# ---------------------------------------------------------------------------
# 2. 8 Built-in Facts (Rule Language §1.5 & §2)
# ---------------------------------------------------------------------------

BUILTIN_FACTS: frozenset[str] = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})


def _dt_to_epoch_sec(ts_dt: datetime) -> int:
    """Convert aware datetime to exact integer Unix epoch seconds without float rounding."""
    delta = ts_dt - _EPOCH_UTC
    return delta.days * 86400 + delta.seconds


def _typed_key(value: Any) -> tuple[type, Any]:
    """Wrap scalar with its exact Python type so 1 and True never collide."""
    return (type(value), value)


def _extract_parts(event: dict[str, Any], parts: tuple[str, ...]) -> Any:
    """Walk dotted path segments on an event dict; missing or None returns None."""
    cur: Any = event
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def get_event_field(event: dict[str, Any], keyword: str) -> Any:
    """Resolve one of the 36 permitted event.* paths; unlisted or absent -> None."""
    parts = _EVENT_FIELD_PARTS.get(keyword)
    if parts is None:
        return None
    return _extract_parts(event, parts)


# ---------------------------------------------------------------------------
# 3. Indexed Per-Session Event History
# ---------------------------------------------------------------------------

GroupKeyName = Literal[
    "account_id",
    "customer.id",
    "card_id",
    "device_id",
    "counterparty.account_id",
]

_GROUP_KEY_PARTS: dict[GroupKeyName, tuple[str, ...]] = {
    "account_id": ("account_id",),
    "customer.id": ("customer", "id"),
    "card_id": ("card_id",),
    "device_id": ("device_id",),
    "counterparty.account_id": ("counterparty", "account_id"),
}


@dataclass(slots=True, frozen=True)
class HistoryEntry:
    """One committed event stored in session history with pre-parsed timestamp."""

    event: dict[str, Any]
    ts_dt: datetime
    epoch_sec: int


class EventHistory:
    """Append-only indexed history of every valid committed event in a session."""

    def __init__(self) -> None:
        self.events: list[HistoryEntry] = []
        self.by_account: dict[tuple[type, Any], list[HistoryEntry]] = {}
        self.by_customer: dict[tuple[type, Any], list[HistoryEntry]] = {}
        self.by_card: dict[tuple[type, Any], list[HistoryEntry]] = {}
        self.by_device: dict[tuple[type, Any], list[HistoryEntry]] = {}
        self.by_counterparty: dict[tuple[type, Any], list[HistoryEntry]] = {}
        # (typed_customer_id, typed_beneficiary_account_id) -> latest epoch_sec
        self.beneficiary_added_at: dict[
            tuple[tuple[type, Any], tuple[type, Any]], int
        ] = {}

    def record_event(
        self,
        event: dict[str, Any],
        *,
        ts_dt: datetime | None = None,
        epoch_sec: int | None = None,
    ) -> HistoryEntry:
        """Append a committed event to universal history and all secondary indexes."""
        if ts_dt is None:
            ts_dt = parse_bd_timestamp(event["ts"])
        if epoch_sec is None:
            epoch_sec = _dt_to_epoch_sec(ts_dt)

        entry = HistoryEntry(event=event, ts_dt=ts_dt, epoch_sec=epoch_sec)
        self.events.append(entry)

        account_id = _extract_parts(event, ("account_id",))
        if account_id is not None:
            self.by_account.setdefault(_typed_key(account_id), []).append(entry)

        customer_id = _extract_parts(event, ("customer", "id"))
        if customer_id is not None:
            self.by_customer.setdefault(_typed_key(customer_id), []).append(entry)

        card_id = _extract_parts(event, ("card_id",))
        if card_id is not None:
            self.by_card.setdefault(_typed_key(card_id), []).append(entry)

        device_id = _extract_parts(event, ("device_id",))
        if device_id is not None:
            self.by_device.setdefault(_typed_key(device_id), []).append(entry)

        cp_account_id = _extract_parts(event, ("counterparty", "account_id"))
        if cp_account_id is not None:
            self.by_counterparty.setdefault(_typed_key(cp_account_id), []).append(entry)

        if event.get("type") == "BENEFICIARY_ADD":
            ben_account_id = _extract_parts(event, ("beneficiary", "account_id"))
            if customer_id is not None and ben_account_id is not None:
                self.beneficiary_added_at[
                    (_typed_key(customer_id), _typed_key(ben_account_id))
                ] = epoch_sec

        return entry

    def get_indexed(
        self, group_key: GroupKeyName, key_value: Any
    ) -> list[HistoryEntry]:
        """Return the append-only list of earlier events matching (group_key, key_value)."""
        tk = _typed_key(key_value)
        if group_key == "account_id":
            return self.by_account.get(tk, [])
        if group_key == "customer.id":
            return self.by_customer.get(tk, [])
        if group_key == "card_id":
            return self.by_card.get(tk, [])
        if group_key == "device_id":
            return self.by_device.get(tk, [])
        if group_key == "counterparty.account_id":
            return self.by_counterparty.get(tk, [])
        return []

    def get_beneficiary_added_epoch(
        self, customer_id: Any, counterparty_account_id: Any
    ) -> int | None:
        """Return latest BENEFICIARY_ADD epoch_sec for (customer_id, counterparty_account_id)."""
        if customer_id is None or counterparty_account_id is None:
            return None
        return self.beneficiary_added_at.get(
            (_typed_key(customer_id), _typed_key(counterparty_account_id))
        )

    def copy(self) -> EventHistory:
        """Create an isolated shallow snapshot of the history and all secondary indexes."""
        snap = EventHistory()
        snap.events = list(self.events)
        snap.by_account = {k: list(v) for k, v in self.by_account.items()}
        snap.by_customer = {k: list(v) for k, v in self.by_customer.items()}
        snap.by_card = {k: list(v) for k, v in self.by_card.items()}
        snap.by_device = {k: list(v) for k, v in self.by_device.items()}
        snap.by_counterparty = {k: list(v) for k, v in self.by_counterparty.items()}
        snap.beneficiary_added_at = dict(self.beneficiary_added_at)
        return snap


# ---------------------------------------------------------------------------
# 4. All 49 Concrete Feature Specifications (Rule Language §2)
# ---------------------------------------------------------------------------

MetricKind = Literal["count", "sum", "max", "distinct", "latest", "mins_since"]
FilterFn = Callable[[dict[str, Any]], bool]


def _filter_amount_gte_10000(evt: dict[str, Any]) -> bool:
    amt = evt.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _filter_amount_lte_100(evt: dict[str, Any]) -> bool:
    amt = evt.get("amount")
    return is_strict_int(amt) and amt <= 100


def _filter_success_false(evt: dict[str, Any]) -> bool:
    return evt.get("success") is False


def _filter_success_true(evt: dict[str, Any]) -> bool:
    return evt.get("success") is True


def _filter_cp_first_seen_null(evt: dict[str, Any]) -> bool:
    cp = evt.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


@dataclass(slots=True, frozen=True)
class FeatureSpec:
    """Declarative specification for one concrete feature keyword."""

    name: str
    metric: MetricKind
    event_types: frozenset[str]
    group_key: GroupKeyName
    window_minutes: int | None
    include_current: bool
    default: int | None
    target_parts: tuple[str, ...] | None = None
    event_filter: FilterFn | None = None


_OUT_TYPES = MONEY_OUT_TYPES
_TRANSFER_ONLY = frozenset({"TRANSFER"})
_MFS_ONLY = frozenset({"MFS_CASHOUT"})
_CARD_ONLY = frozenset({"CARD_TXN"})
_BILL_ONLY = frozenset({"BILL_PAY"})
_LOGIN_ONLY = frozenset({"LOGIN"})
_SIM_SWAP_ONLY = frozenset({"SIM_SWAP"})
_DEVICE_CHANGE_ONLY = frozenset({"DEVICE_CHANGE"})
_PASSWORD_RESET_ONLY = frozenset({"PASSWORD_RESET"})
_TRANSFER_OR_MFS = frozenset({"TRANSFER", "MFS_CASHOUT"})
_TRANSFER_OR_LOGIN = frozenset({"TRANSFER", "LOGIN"})


def _build_feature_registry() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        # 1. f.agents_90m (INC=True)
        FeatureSpec(
            name="f.agents_90m",
            metric="distinct",
            event_types=_MFS_ONLY,
            group_key="account_id",
            window_minutes=90,
            include_current=True,
            default=0,
            target_parts=("agent_id",),
        ),
        # 2. f.bills_20m
        FeatureSpec(
            name="f.bills_20m",
            metric="count",
            event_types=_BILL_ONLY,
            group_key="account_id",
            window_minutes=20,
            include_current=False,
            default=0,
        ),
        # 3-6. card counts
        FeatureSpec(
            name="f.card_30m",
            metric="count",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=30,
            include_current=False,
            default=0,
        ),
        FeatureSpec(
            name="f.card_cnt_5m",
            metric="count",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=5,
            include_current=False,
            default=0,
        ),
        FeatureSpec(
            name="f.card_count_10m",
            metric="count",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=10,
            include_current=False,
            default=0,
        ),
        FeatureSpec(
            name="f.card_txn_15m",
            metric="count",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=15,
            include_current=False,
            default=0,
        ),
        # 7-8. card maxes
        FeatureSpec(
            name="f.card_max_120m",
            metric="max",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=120,
            include_current=True,
            default=None,
            target_parts=("amount",),
        ),
        FeatureSpec(
            name="f.card_max_30m",
            metric="max",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=30,
            include_current=False,
            default=None,
            target_parts=("amount",),
        ),
        # 9-11. MFS cash-out counts & max
        FeatureSpec(
            name="f.cash_count_60m",
            metric="count",
            event_types=_MFS_ONLY,
            group_key="customer.id",
            window_minutes=60,
            include_current=False,
            default=0,
        ),
        FeatureSpec(
            name="f.cash_max_45m",
            metric="max",
            event_types=_MFS_ONLY,
            group_key="account_id",
            window_minutes=45,
            include_current=False,
            default=None,
            target_parts=("amount",),
        ),
        FeatureSpec(
            name="f.cashouts_10m",
            metric="count",
            event_types=_MFS_ONLY,
            group_key="account_id",
            window_minutes=10,
            include_current=False,
            default=0,
        ),
        # 12. f.cp_senders_30m (INC=True)
        FeatureSpec(
            name="f.cp_senders_30m",
            metric="distinct",
            event_types=_TRANSFER_ONLY,
            group_key="counterparty.account_id",
            window_minutes=30,
            include_current=True,
            default=0,
            target_parts=("account_id",),
        ),
        # 13. f.cust_amt_60m
        FeatureSpec(
            name="f.cust_amt_60m",
            metric="sum",
            event_types=_TRANSFER_OR_LOGIN,
            group_key="customer.id",
            window_minutes=60,
            include_current=False,
            default=0,
            target_parts=("amount",),
        ),
        # 14-17. device features
        FeatureSpec(
            name="f.dev_big_60m",
            metric="count",
            event_types=_TRANSFER_OR_MFS,
            group_key="device_id",
            window_minutes=60,
            include_current=False,
            default=0,
            event_filter=_filter_amount_gte_10000,
        ),
        FeatureSpec(
            name="f.dev_fail_30m",
            metric="count",
            event_types=_LOGIN_ONLY,
            group_key="device_id",
            window_minutes=30,
            include_current=False,
            default=0,
            event_filter=_filter_success_false,
        ),
        FeatureSpec(
            name="f.dev_people_60m",
            metric="distinct",
            event_types=_TRANSFER_OR_LOGIN,
            group_key="device_id",
            window_minutes=60,
            include_current=False,
            default=0,
            target_parts=("customer", "id"),
        ),
        FeatureSpec(
            name="f.devices_60m",
            metric="distinct",
            event_types=_LOGIN_ONLY,
            group_key="customer.id",
            window_minutes=60,
            include_current=False,
            default=0,
            target_parts=("device_id",),
        ),
        # 18-22. failed login counts
        FeatureSpec(
            name="f.failed_25m",
            metric="count",
            event_types=_LOGIN_ONLY,
            group_key="customer.id",
            window_minutes=25,
            include_current=False,
            default=0,
            event_filter=_filter_success_false,
        ),
        *[
            FeatureSpec(
                name=f"f.failed_logins_{w}m",
                metric="count",
                event_types=_LOGIN_ONLY,
                group_key="customer.id",
                window_minutes=w,
                include_current=False,
                default=0,
                event_filter=_filter_success_false,
            )
            for w in (20, 30, 45, 60)
        ],
        # 23-25. latest field features
        FeatureSpec(
            name="f.last_memo",
            metric="latest",
            event_types=_TRANSFER_ONLY,
            group_key="account_id",
            window_minutes=None,
            include_current=False,
            default=None,
            target_parts=("memo",),
        ),
        FeatureSpec(
            name="f.last_out_memo",
            metric="latest",
            event_types=_TRANSFER_OR_MFS,
            group_key="account_id",
            window_minutes=None,
            include_current=False,
            default=None,
            target_parts=("memo",),
        ),
        FeatureSpec(
            name="f.last_reset_method",
            metric="latest",
            event_types=_PASSWORD_RESET_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
            target_parts=("method",),
        ),
        # 26-31. mins_since_* features
        FeatureSpec(
            name="f.mins_since_device_change",
            metric="mins_since",
            event_types=_DEVICE_CHANGE_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_fail",
            metric="mins_since",
            event_types=_LOGIN_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
            event_filter=_filter_success_false,
        ),
        FeatureSpec(
            name="f.mins_since_login",
            metric="mins_since",
            event_types=_LOGIN_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
            event_filter=_filter_success_true,
        ),
        FeatureSpec(
            name="f.mins_since_out",
            metric="mins_since",
            event_types=_OUT_TYPES,
            group_key="account_id",
            window_minutes=None,
            include_current=False,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_reset",
            metric="mins_since",
            event_types=_PASSWORD_RESET_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
        ),
        FeatureSpec(
            name="f.mins_since_sim_swap",
            metric="mins_since",
            event_types=_SIM_SWAP_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
        ),
        # 32. f.new_device
        FeatureSpec(
            name="f.new_device",
            metric="latest",
            event_types=_DEVICE_CHANGE_ONLY,
            group_key="customer.id",
            window_minutes=None,
            include_current=False,
            default=None,
            target_parts=("new_device_id",),
        ),
        # 33-38. outgoing payment counts
        FeatureSpec(
            name="f.out_cnt_60m",
            metric="count",
            event_types=_OUT_TYPES,
            group_key="account_id",
            window_minutes=60,
            include_current=False,
            default=0,
        ),
        *[
            FeatureSpec(
                name=f"f.out_count_{w}m",
                metric="count",
                event_types=_OUT_TYPES,
                group_key="account_id",
                window_minutes=w,
                include_current=False,
                default=0,
            )
            for w in (10, 15, 20, 25, 30)
        ],
        # 39-44. outgoing payment sums
        FeatureSpec(
            name="f.out_new_sum_90m",
            metric="sum",
            event_types=_TRANSFER_ONLY,
            group_key="account_id",
            window_minutes=90,
            include_current=False,
            default=0,
            target_parts=("amount",),
            event_filter=_filter_cp_first_seen_null,
        ),
        FeatureSpec(
            name="f.out_sum_30m_inc",
            metric="sum",
            event_types=_OUT_TYPES,
            group_key="account_id",
            window_minutes=30,
            include_current=True,
            default=0,
            target_parts=("amount",),
        ),
        *[
            FeatureSpec(
                name=f"f.out_sum_{w}m",
                metric="sum",
                event_types=_OUT_TYPES,
                group_key="account_id",
                window_minutes=w,
                include_current=False,
                default=0,
                target_parts=("amount",),
            )
            for w in (15, 30, 60, 90)
        ],
        # 45-47. counterparty sender distinct counts
        FeatureSpec(
            name="f.payers_60m",
            metric="distinct",
            event_types=_TRANSFER_ONLY,
            group_key="counterparty.account_id",
            window_minutes=60,
            include_current=False,
            default=0,
            target_parts=("account_id",),
        ),
        FeatureSpec(
            name="f.senders_15m",
            metric="distinct",
            event_types=_TRANSFER_ONLY,
            group_key="counterparty.account_id",
            window_minutes=15,
            include_current=True,
            default=0,
            target_parts=("account_id",),
        ),
        FeatureSpec(
            name="f.senders_to_cp_60m",
            metric="distinct",
            event_types=_TRANSFER_ONLY,
            group_key="counterparty.account_id",
            window_minutes=60,
            include_current=True,
            default=0,
            target_parts=("account_id",),
        ),
        # 48. f.small_card_10m
        FeatureSpec(
            name="f.small_card_10m",
            metric="count",
            event_types=_CARD_ONLY,
            group_key="card_id",
            window_minutes=10,
            include_current=False,
            default=0,
            event_filter=_filter_amount_lte_100,
        ),
        # 49. f.tr_max_60m
        FeatureSpec(
            name="f.tr_max_60m",
            metric="max",
            event_types=_TRANSFER_ONLY,
            group_key="account_id",
            window_minutes=60,
            include_current=False,
            default=None,
            target_parts=("amount",),
        ),
    ]
    registry = {spec.name: spec for spec in specs}
    assert len(registry) == 49, f"Expected 49 features, got {len(registry)}"
    return registry


FEATURE_REGISTRY: dict[str, FeatureSpec] = _build_feature_registry()


# ---------------------------------------------------------------------------
# 5. EvalContext & build_response_facts
# ---------------------------------------------------------------------------


class EvalContext:
    """Memoized fact and feature evaluator for a single event before commit."""

    def __init__(
        self,
        event: dict[str, Any],
        history: EventHistory,
        account_balance: int | None = None,
        confirmed_fraud_payees: AbstractSet[str] | None = None,
        *,
        ts_dt: datetime | None = None,
        epoch_sec: int | None = None,
    ) -> None:
        self.event = event
        self.history = history
        self.account_balance = account_balance
        self.confirmed_fraud_payees: AbstractSet[str] = (
            confirmed_fraud_payees if confirmed_fraud_payees is not None else frozenset()
        )
        self.ts_dt = ts_dt if ts_dt is not None else parse_bd_timestamp(event["ts"])
        self.epoch_sec = (
            epoch_sec if epoch_sec is not None else _dt_to_epoch_sec(self.ts_dt)
        )
        self._cache: dict[str, Any] = {}

    def get_fact(self, keyword: str) -> Any:
        """Resolve an event.* field, built-in fact, or feature; unknown -> None."""
        if keyword in self._cache:
            return self._cache[keyword]

        if keyword in _EVENT_FIELD_PARTS:
            val = _extract_parts(self.event, _EVENT_FIELD_PARTS[keyword])
        elif keyword in BUILTIN_FACTS:
            val = self._compute_builtin(keyword)
        elif keyword in FEATURE_REGISTRY:
            val = self._compute_feature(FEATURE_REGISTRY[keyword])
        else:
            val = None

        self._cache[keyword] = val
        return val

    def _compute_builtin(self, keyword: str) -> Any:
        evt = self.event
        evt_type = evt.get("type")

        if keyword == "account.balance":
            if evt_type not in MONEY_OUT_TYPES:
                return None
            return self.account_balance

        if keyword == "txn.hour":
            if evt_type not in MONEY_OUT_TYPES:
                return None
            return self.ts_dt.hour

        if keyword == "txn.geo_is_home":
            if evt_type not in _GEO_MONEY_OUT_TYPES:
                return None
            geo = evt.get("geo")
            home_geo = _extract_parts(evt, ("customer", "home_geo"))
            if geo is None or home_geo is None:
                return None
            return geo == home_geo

        if keyword == "txn.amount_pct_of_monthly_avg":
            if evt_type not in MONEY_OUT_TYPES:
                return None
            amount = evt.get("amount")
            avg_monthly = _extract_parts(evt, ("customer", "avg_monthly_out"))
            if not is_strict_int(amount) or not is_strict_int(avg_monthly):
                return None
            denom = avg_monthly if avg_monthly > 1 else 1
            return (amount * 100) // denom

        if keyword == "counterparty.is_new":
            if evt_type != "TRANSFER":
                return None
            cp = evt.get("counterparty")
            if not isinstance(cp, dict):
                return None
            return cp.get("first_seen") is None

        if keyword == "counterparty.first_seen_days":
            if evt_type != "TRANSFER":
                return None
            first_seen = _extract_parts(evt, ("counterparty", "first_seen"))
            if first_seen is None:
                return None
            first_seen_date = parse_iso_date(first_seen)
            return (self.ts_dt.date() - first_seen_date).days

        if keyword == "counterparty.confirmed_fraud":
            if evt_type != "TRANSFER":
                return None
            cp_acct = _extract_parts(evt, ("counterparty", "account_id"))
            if cp_acct is None:
                return None
            return cp_acct in self.confirmed_fraud_payees

        if keyword == "counterparty.mins_since_beneficiary_add":
            if evt_type != "TRANSFER":
                return None
            cust_id = _extract_parts(evt, ("customer", "id"))
            cp_acct = _extract_parts(evt, ("counterparty", "account_id"))
            added_epoch = self.history.get_beneficiary_added_epoch(cust_id, cp_acct)
            if added_epoch is None:
                return None
            return (self.epoch_sec - added_epoch) // 60

        return None

    def _event_matches(self, spec: FeatureSpec, evt: dict[str, Any]) -> bool:
        if evt.get("type") not in spec.event_types:
            return False
        if spec.event_filter is not None and not spec.event_filter(evt):
            return False
        return True

    def _compute_feature(self, spec: FeatureSpec) -> Any:
        # Rule Language §1.6 item 3: missing current-event group key -> None (NOT 0)
        key_val = _extract_parts(self.event, _GROUP_KEY_PARTS[spec.group_key])
        if key_val is None:
            return None

        entries = self.history.get_indexed(spec.group_key, key_val)
        now_epoch = self.epoch_sec

        # Latest-field features: inspect ONLY the single latest earlier qualifying event
        if spec.metric == "latest":
            assert spec.target_parts is not None
            for entry in reversed(entries):
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    return _extract_parts(entry.event, spec.target_parts)
            return None

        # Minutes-since features: floor whole minutes from latest earlier qualifying event
        if spec.metric == "mins_since":
            for entry in reversed(entries):
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    return (now_epoch - entry.epoch_sec) // 60
            return None

        # Windowed aggregations: inclusive [t - W * 60, t]
        assert spec.window_minutes is not None
        window_start = now_epoch - spec.window_minutes * 60

        if spec.metric == "count":
            count = 0
            for entry in reversed(entries):
                if entry.epoch_sec < window_start:
                    break
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    count += 1
            if spec.include_current and self._event_matches(spec, self.event):
                count += 1
            return count

        if spec.metric == "sum":
            assert spec.target_parts is not None
            total = 0
            for entry in reversed(entries):
                if entry.epoch_sec < window_start:
                    break
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    amt = _extract_parts(entry.event, spec.target_parts)
                    if is_strict_int(amt):
                        total += amt
            if spec.include_current and self._event_matches(spec, self.event):
                amt = _extract_parts(self.event, spec.target_parts)
                if is_strict_int(amt):
                    total += amt
            return total

        if spec.metric == "max":
            assert spec.target_parts is not None
            best: int | None = None
            for entry in reversed(entries):
                if entry.epoch_sec < window_start:
                    break
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    amt = _extract_parts(entry.event, spec.target_parts)
                    if is_strict_int(amt) and (best is None or amt > best):
                        best = amt
            if spec.include_current and self._event_matches(spec, self.event):
                amt = _extract_parts(self.event, spec.target_parts)
                if is_strict_int(amt) and (best is None or amt > best):
                    best = amt
            return best

        if spec.metric == "distinct":
            assert spec.target_parts is not None
            distinct_vals: set[tuple[type, Any]] = set()
            for entry in reversed(entries):
                if entry.epoch_sec < window_start:
                    break
                if entry.epoch_sec > now_epoch:
                    continue
                if self._event_matches(spec, entry.event):
                    v = _extract_parts(entry.event, spec.target_parts)
                    if v is not None:
                        distinct_vals.add(_typed_key(v))
            if spec.include_current and self._event_matches(spec, self.event):
                v = _extract_parts(self.event, spec.target_parts)
                if v is not None:
                    distinct_vals.add(_typed_key(v))
            return len(distinct_vals)

        return spec.default


def build_response_facts(
    ctx: EvalContext, referenced_keywords: Iterable[str]
) -> dict[str, Any]:
    """Build the response `facts` dict for events that reached the rule engine.

    Includes ONLY known built-in facts and known features from `referenced_keywords`,
    preserving explicit `None` values while strictly excluding `event.*` and unknown keywords.
    """
    facts: dict[str, Any] = {}
    for kw in referenced_keywords:
        if kw in BUILTIN_FACTS or kw in FEATURE_REGISTRY:
            facts[kw] = ctx.get_fact(kw)
    return facts
