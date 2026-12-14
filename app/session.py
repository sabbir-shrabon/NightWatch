"""SessionManager, Single-Drainer Actor per session, gap timer, and Stage 2 validation."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from app.evaluator import CompiledRuleset
from app.ledger import (
    LedgerState,
    build_transition_plan,
    commit_transition_plan,
    verify_invariants,
)
from app.models import (
    MONEY_TYPES,
    ValidationError400,
    parse_bd_timestamp,
    raw_parse_and_envelope,
    validate_and_sanitize_event,
)

logger = logging.getLogger(__name__)

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
SESSION_START_COMPILE_DEADLINE_SEC = 6.8
RULES_UPDATE_COMPILE_DEADLINE_SEC = 6.5
MAX_TOTAL_COMPILE_BUDGET_SEC = 7.2

SessionStatus = Literal["UNINITIALIZED", "ACTIVE", "ACTIVE_NO_RULES", "ENDED"]


class CompilationError(Exception):
    """Raised by a rule compiler when a ruleset cannot be compiled (HTTP 422)."""


class RuleCompilerProtocol(Protocol):
    """Async interface implemented by rule compilers (Gemini compiler in Phase 5, mocks in tests)."""

    async def compile_ruleset(
        self, rules_payload: dict[str, Any], deadline_sec: float
    ) -> CompiledRuleset: ...

    async def warmup(self) -> None: ...

    async def close(self) -> None: ...


class NoopRuleCompiler:
    """Fallback compiler used when no concrete compiler is injected."""

    async def compile_ruleset(
        self, rules_payload: dict[str, Any], deadline_sec: float
    ) -> CompiledRuleset:
        raise CompilationError("No rule compiler configured")

    async def warmup(self) -> None:
        return None

    async def close(self) -> None:
        return None


def parse_dhaka_epoch(ts_str: str) -> int:
    """Parse a validated +06:00 Bangladesh timestamp string into exact integer Unix epoch seconds."""
    dt = parse_bd_timestamp(ts_str)
    delta = dt - _EPOCH_UTC
    return delta.days * 86400 + delta.seconds


@dataclass(slots=True)
class PendingEntry:
    """Buffered or in-flight event waiting to be committed by the session's single drainer."""

    seq: int
    sanitized_event: dict[str, Any]
    canonical: str
    shared_future: asyncio.Future[tuple[int, dict[str, Any]]]
    enqueued_at: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class SessionState:
    """Per-session actor state; mutated exclusively under state_lock / single drainer."""

    session_id: str
    status: SessionStatus = "UNINITIALIZED"
    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    next_seq: int = 1
    pending: dict[int, PendingEntry] = field(default_factory=dict)
    in_flight: PendingEntry | None = None
    processed: dict[int, tuple[str, int, dict[str, Any]]] = field(default_factory=dict)
    skipped_seqs: set[int] = field(default_factory=set)
    ended_seq: int | None = None
    gap_timeout_ms: int = 1500
    gap_gen: int = 0
    gap_task: asyncio.Task[None] | None = None
    drainer_task: asyncio.Task[None] | None = None
    last_committed_ts: int | None = None
    ledger: LedgerState | None = None


def _resolve_future(
    fut: asyncio.Future[tuple[int, dict[str, Any]]],
    result: tuple[int, dict[str, Any]],
) -> None:
    if not fut.done():
        fut.set_result(result)


class SessionManager:
    """Manages isolated Night Watch sessions with atomic creation and single-drainer ordering."""

    def __init__(self, compiler: RuleCompilerProtocol | None = None) -> None:
        self.compiler: RuleCompilerProtocol = (
            compiler if compiler is not None else NoopRuleCompiler()
        )
        self._manager_lock = asyncio.Lock()
        self._sessions: dict[str, SessionState] = {}

    def _check_idempotency_locked(
        self, session: SessionState, seq: int, canonical: str
    ) -> tuple[
        tuple[int, dict[str, Any]] | None,
        asyncio.Future[tuple[int, dict[str, Any]]] | None,
    ]:
        """Check processed / in_flight / pending while holding session.state_lock.

        Returns:
          - (direct_response, None) if processed match or PAYLOAD_MISMATCH
          - (None, shared_future) if in_flight or pending canonical match
          - (None, None) if seq is not currently known
        """
        if seq in session.processed:
            saved_canonical, saved_status, saved_body = session.processed[seq]
            if canonical == saved_canonical:
                return ((saved_status, saved_body), None)
            return ((409, {"error": "PAYLOAD_MISMATCH"}), None)

        if session.in_flight is not None and session.in_flight.seq == seq:
            if canonical == session.in_flight.canonical:
                return (None, session.in_flight.shared_future)
            return ((409, {"error": "PAYLOAD_MISMATCH"}), None)

        if seq in session.pending:
            existing = session.pending[seq]
            if canonical == existing.canonical:
                return (None, existing.shared_future)
            return ((409, {"error": "PAYLOAD_MISMATCH"}), None)

        return (None, None)

    async def handle_raw_request(self, raw_bytes: bytes) -> tuple[int, dict[str, Any]]:
        """Full POST /decide request precedence: raw parse -> idempotency -> Stage 1 -> enqueue."""
        # Step 1: Raw Parse & Minimal Envelope
        try:
            raw_data, session_id, seq, canonical = raw_parse_and_envelope(raw_bytes)
        except ValidationError400 as exc:
            return (400, {"error": exc.code})

        # Step 2: Existing-Session Idempotency Check (BEFORE Stage 1 full schema validation)
        session = self._sessions.get(session_id)
        if session is not None:
            shared_fut: asyncio.Future[tuple[int, dict[str, Any]]] | None = None
            async with session.state_lock:
                direct_resp, shared_fut = self._check_idempotency_locked(
                    session, seq, canonical
                )
                if direct_resp is not None:
                    return direct_resp
            if shared_fut is not None:
                return await asyncio.shield(shared_fut)

        # Step 3: Stage 1 Stateless Validation (BEFORE enqueueing; never consumes seq)
        try:
            sanitized_event = validate_and_sanitize_event(raw_data)
        except ValidationError400 as exc:
            return (400, {"error": exc.code})

        # Step 4: Atomic Session Lookup / Creation & Enqueue
        async with self._manager_lock:
            session = self._sessions.get(session_id)
            if session is None:
                if sanitized_event["type"] != "SESSION_START":
                    return (400, {"error": "UNKNOWN_SESSION"})
                session = SessionState(session_id=session_id)
                self._sessions[session_id] = session
                session.drainer_task = asyncio.create_task(
                    self._drainer_loop(session),
                    name=f"drainer:{session_id}",
                )

        shared_fut = None
        async with session.state_lock:
            # Race guard: re-check idempotency in case a concurrent duplicate/conflict won first
            direct_resp, shared_fut = self._check_idempotency_locked(
                session, seq, canonical
            )
            if direct_resp is not None:
                return direct_resp

            if shared_fut is None:
                if (
                    session.status == "ENDED"
                    or seq in session.skipped_seqs
                    or seq < session.next_seq
                ):
                    return (409, {"error": "STALE_SEQ"})

                loop = asyncio.get_running_loop()
                shared_fut = loop.create_future()
                session.pending[seq] = PendingEntry(
                    seq=seq,
                    sanitized_event=sanitized_event,
                    canonical=canonical,
                    shared_future=shared_fut,
                )
                session.wakeup.set()

        return await asyncio.shield(shared_fut)

    def _validate_stage2(
        self, session: SessionState, event: dict[str, Any], event_ts: int
    ) -> str | None:
        """Validate state-dependent constraints inside the drainer after prior seqs committed."""
        if (
            session.last_committed_ts is not None
            and event_ts <= session.last_committed_ts
        ):
            return "INVALID_FIELD"

        event_type = event["type"]
        if event_type in MONEY_TYPES:
            if session.ledger is None:
                return "UNKNOWN_ACCOUNT"
            acct_id: str = event["account_id"]
            if acct_id not in session.ledger.accounts:
                return "UNKNOWN_ACCOUNT"
            if session.ledger.accounts[acct_id].customer_id != event["customer"]["id"]:
                return "INVALID_FIELD"

            if event_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_id: str = event["counterparty"]["account_id"]
                if cp_id not in session.ledger.accounts:
                    return "UNKNOWN_ACCOUNT"
                if cp_id == acct_id:
                    return "INVALID_FIELD"

        return None

    async def _drainer_loop(self, session: SessionState) -> None:
        """Single-drainer actor loop for one session: strict seq order + atomic commit."""
        try:
            while True:
                entry: PendingEntry | None = None
                async with session.state_lock:
                    if session.status == "ENDED":
                        break
                    if session.next_seq in session.pending:
                        if session.gap_task is not None:
                            session.gap_task.cancel()
                            session.gap_task = None
                        session.gap_gen += 1
                        entry = session.pending.pop(session.next_seq)
                        session.in_flight = entry
                    else:
                        if (
                            session.pending
                            and session.gap_task is None
                            and session.status != "UNINITIALIZED"
                        ):
                            session.gap_task = asyncio.create_task(
                                self._gap_timer(
                                    session, session.next_seq, session.gap_gen
                                ),
                                name=f"gap:{session.session_id}:{session.next_seq}",
                            )
                        session.wakeup.clear()

                if entry is None:
                    await session.wakeup.wait()
                    continue

                await self._process_entry(session, entry)
        except asyncio.CancelledError:
            raise

    async def _process_entry(
        self, session: SessionState, entry: PendingEntry
    ) -> None:
        event = entry.sanitized_event
        event_type = event["type"]

        try:
            event_ts = parse_dhaka_epoch(event["ts"])

            # Stage 2 State-Dependent Validation (for seq > 1)
            if entry.seq > 1:
                stage2_err = self._validate_stage2(session, event, event_ts)
                if stage2_err is not None:
                    async with session.state_lock:
                        session.in_flight = None
                        _resolve_future(entry.shared_future, (400, {"error": stage2_err}))
                        if session.pending:
                            session.wakeup.set()
                    return

            # Compilation OUTSIDE state_lock while retaining in_flight ownership
            compiled_ruleset: CompiledRuleset | None = None
            compile_failed = False
            if event_type in ("SESSION_START", "RULES_UPDATE"):
                rules_payload = (
                    event["config"]["rules"]
                    if event_type == "SESSION_START"
                    else event["rules"]
                )
                waited = max(0.0, time.monotonic() - entry.enqueued_at)
                base_deadline = (
                    SESSION_START_COMPILE_DEADLINE_SEC
                    if event_type == "SESSION_START"
                    else RULES_UPDATE_COMPILE_DEADLINE_SEC
                )
                deadline = max(
                    1.5, min(base_deadline, MAX_TOTAL_COMPILE_BUDGET_SEC - waited)
                )
                try:
                    compiled_ruleset = await self.compiler.compile_ruleset(
                        rules_payload, deadline_sec=deadline
                    )
                except CompilationError:
                    compile_failed = True

            # Plan -> Verify (without mutating session)
            if event_type == "SESSION_START":
                candidate_ledger = LedgerState()
                new_gap_timeout_ms: int = event["config"]["gap_timeout_ms"]
                plan = build_transition_plan(
                    candidate_ledger,
                    event,
                    compiled_ruleset=compiled_ruleset,
                    compile_failed=compile_failed,
                )
                verify_invariants(candidate_ledger, plan)
            else:
                assert session.ledger is not None
                candidate_ledger = session.ledger
                new_gap_timeout_ms = session.gap_timeout_ms
                plan = build_transition_plan(
                    candidate_ledger,
                    event,
                    compiled_ruleset=compiled_ruleset,
                    compile_failed=compile_failed,
                )
                verify_invariants(candidate_ledger, plan)

            # Atomic Commit under state_lock — ZERO await calls!
            async with session.state_lock:
                if event_type == "SESSION_START":
                    session.ledger = candidate_ledger
                    session.gap_timeout_ms = new_gap_timeout_ms
                    session.status = (
                        "ACTIVE_NO_RULES" if compile_failed else "ACTIVE"
                    )
                elif event_type == "RULES_UPDATE" and not compile_failed:
                    session.status = "ACTIVE"

                assert session.ledger is not None
                commit_transition_plan(session.ledger, plan)

                session.last_committed_ts = event_ts
                session.processed[entry.seq] = (
                    entry.canonical,
                    plan.http_status,
                    plan.response_body,
                )
                session.in_flight = None
                session.next_seq += 1

                if event_type == "SESSION_END":
                    session.status = "ENDED"
                    session.ended_seq = entry.seq
                    if session.gap_task is not None:
                        session.gap_task.cancel()
                        session.gap_task = None
                    for leftover in session.pending.values():
                        _resolve_future(
                            leftover.shared_future, (409, {"error": "STALE_SEQ"})
                        )
                    session.pending.clear()

                _resolve_future(
                    entry.shared_future, (plan.http_status, plan.response_body)
                )

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Unhandled exception processing session=%s seq=%s type=%s",
                session.session_id,
                entry.seq,
                event_type,
            )
            async with session.state_lock:
                session.in_flight = None
                _resolve_future(
                    entry.shared_future, (500, {"error": "INTERNAL_ERROR"})
                )
                if session.pending:
                    session.wakeup.set()

    async def _gap_timer(
        self, session: SessionState, expected_seq: int, gen: int
    ) -> None:
        """Advance past a missing seq after gap_timeout_ms if it still has not arrived."""
        try:
            await asyncio.sleep(session.gap_timeout_ms / 1000.0)
            async with session.state_lock:
                if (
                    gen != session.gap_gen
                    or session.status == "ENDED"
                    or expected_seq != session.next_seq
                    or expected_seq in session.pending
                ):
                    return
                target_seq = min(session.pending) if session.pending else expected_seq + 1
                if target_seq <= expected_seq:
                    target_seq = expected_seq + 1
                for skipped in range(session.next_seq, target_seq):
                    session.skipped_seqs.add(skipped)
                session.next_seq = target_seq
                session.gap_gen += 1
                session.gap_task = None
                session.wakeup.set()
        except asyncio.CancelledError:
            return

    async def shutdown(self) -> None:
        """Cleanly cancel all running gap timers and drainer tasks across all sessions."""
        tasks: list[asyncio.Task[Any]] = []
        for session in list(self._sessions.values()):
            if session.gap_task is not None and not session.gap_task.done():
                session.gap_task.cancel()
                tasks.append(session.gap_task)
            if session.drainer_task is not None and not session.drainer_task.done():
                session.drainer_task.cancel()
                tasks.append(session.drainer_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
